//! Exact analytic core-coordinate response derivatives for `EA-EOM-CCSDT`.
//!
//! Computes both `gradient = ∂Φ(L_w, X, R_v)/∂X` and `apply_drive = ∂Φ(L_w, X, R_v)/∂L_w` for
//! ```text
//! Φ(L_w, X, R_v) = ⟨L_w | (H̄ - E_0) Q_EA (X^(K, π) R_v)⟩
//! ```
//! where `P_EA = 1p ⊕ 2p1h ⊕ active 3p2h` and `Q_EA = I - P_EA` (including `Q_3`, the inactive
//! `3p2h` complement, streamed with zero `v^4` storage).
//!
//! All 6 terms beyond `EaHProduct` (Terms 1, 2a, 2b, 3, 4, 5, 6a, 6b) reuse `RadialHBar`,
//! `Hbar3`, `SdtSector`, `EaHamiltonian`, and `Sector` directly, with exact Euclidean duality
//! `⟨L_w | apply_drive(X, R_v)⟩ = ⟨gradient(L_w, R_v) | X⟩`.

#![allow(clippy::type_complexity, clippy::too_many_arguments)]

use std::collections::HashSet;
use std::sync::Arc;

use anyhow::{ensure, Result};
use colmat::Mat;
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;

use super::action3::{canon_pair, pair_leg_count, pair_legs};
use super::basis::{ActiveTriplesSpace, Ea3p2hBasis, HolePair};
use super::ea::{EaSdtHamiltonian, EaSdtRoot};
use super::operator::EaSdtTensor;
use super::response::{
    core_drive_sdt, g_hhvo, g_ovvv, vv_pairs_for, DwOoKey, DwPhKey, IKey, PhKey, SdtSector,
    SdtSectorPlan,
};
use crate::angular::{wigner3j, wigner6j, wigner9j};
use crate::dcb::all_order::CoulombSpace;
use crate::dcb::bspline::{j_from_kappa, l_from_kappa};
use crate::dcb::cc::dea::FastMap;
use crate::dcb::cc::dea::FastMap as HashMap;
use crate::dcb::cc::ea::{CoreFieldRows, EaHProduct, EaHRows};
use crate::dcb::cc::hbar::RadialHBar;
use crate::dcb::cc::sector_2p2h::Sector;
use crate::dcb::cc::solver;
use crate::dcb::cc::tensor::{hat, lift, pair_norm, phase, triangle};
use crate::dcb::cc::triples::basis::{triples_max_j2, Triple};
use crate::linalg::{matmul, matmul_tr_a};

// ---------------------------------------------------------------------------
// Angular helpers matching `ea.rs` and the Fock-space oracle
// ---------------------------------------------------------------------------

#[inline]
pub(super) fn longitudinal(k: usize, jv: f64, jw: f64) -> f64 {
    phase(k as f64 - jv + 0.5) * hat(jw) * wigner3j(k as f64, jv, jw, 0.0, 0.5, -0.5)
}

#[inline]
pub(super) fn component_ea(k: usize, jw: f64, jv: f64) -> f64 {
    phase(k as f64 + jv - jw) * longitudinal(k, jv, jw) / hat(jw)
}

#[inline]
fn comp_v(k: usize, jw: f64, jv: f64) -> f64 {
    phase(jw - 0.5) * wigner3j(jw, jv, k as f64, -0.5, 0.5, 0.0)
}

#[inline]
fn recouple_ov_3_to_2(
    jp: f64,
    jr: f64,
    big_p: f64,
    jha: f64,
    jhs: f64,
    big_h: f64,
    jb: f64,
    jk: f64,
    k: f64,
) -> f64 {
    -phase(jha + jhs - big_h)
        * phase(jr - jha + k)
        * hat(big_p)
        * hat(big_h)
        * hat(jb)
        * hat(k)
        * wigner9j(jp, jr, big_p, jhs, jha, big_h, jb, k, jk)
}

#[inline]
fn ea2_index_map(ea: &EaSdtHamiltonian<'_>) -> HashMap<(usize, usize, usize, usize), usize> {
    ea.ea_sd.pairs.iter().enumerate().map(|(idx, p)| ((p.i, p.a, p.b, p.jp), idx)).collect()
}

/// Inactive hole pairs `(i <= j; jh)` over `cs.core_indices` excluded from `active_core_ids`.
fn inactive_hole_pairs(cs: &CoulombSpace, active_core_ids: &[usize]) -> Vec<HolePair> {
    let act: HashSet<usize> = active_core_ids.iter().copied().collect();
    let mut out = Vec::new();
    for (ii, &i) in cs.core_indices.iter().enumerate() {
        let oi = &cs.orbs[i];
        for &j in &cs.core_indices[ii..] {
            if act.contains(&i) && act.contains(&j) {
                continue;
            }
            let oj = &cs.orbs[j];
            let lo = (oi.j - oj.j).abs().round() as usize;
            let hi = (oi.j + oj.j).round() as usize;
            for jh in (lo..=hi).filter(|k| i != j || k.is_multiple_of(2)) {
                out.push(HolePair { i, j, jh });
            }
        }
    }
    out
}

struct BraPeelFlat {
    p_pairs: Vec<(usize, usize, usize)>,
    p_pair_map: HashMap<(usize, usize, usize), u32>,
    p_ang_list: Vec<(i32, usize, u8)>,
    p_j2_list: Vec<i32>,
    p_j2_id_by_p: Vec<u8>,
    // [p_idx] -> Vec<(pp_id, r_pos, p_ang_id, jp_u8, weight)>
    p_peels: Vec<Vec<(u32, u16, u16, u8, f64)>>,
    // unique (hp.jh, jhb2, jhs2)
    h_ang_list: Vec<(usize, u8, u8)>,
    // [h_idx] -> Vec<(hb1_pos, hs_pos, h_ang_id, whb)>
    h_legs: Vec<Vec<(u16, u16, u16, f64)>>,
    max_jp: usize,
    max_jh: usize,
}

fn flatten_bra_t3_peels(h: &RadialHBar<'_>, bra: &EaSdtHamiltonian<'_>) -> BraPeelFlat {
    let cs = h.cs;
    let j2_of = |orb: usize| (2.0 * cs.orbs[orb].j).round() as u8;
    let mut p_pair_map: HashMap<(usize, usize, usize), u32> = HashMap::default();
    let mut p_pairs: Vec<(usize, usize, usize)> = Vec::new();
    let mut p_ang_map: HashMap<(i32, usize, u8), u16> = HashMap::default();
    let mut p_ang_list: Vec<(i32, usize, u8)> = Vec::new();
    let mut p_j2_list: Vec<i32> = Vec::new();
    let mut p_j2_id_by_p: Vec<u8> = Vec::with_capacity(bra.t3_basis.particles.len());
    let mut p_peels: Vec<Vec<(u32, u16, u16, u8, f64)>> =
        Vec::with_capacity(bra.t3_basis.particles.len());
    let mut max_jp = 0usize;
    for p_b in bra.t3_basis.particles.iter() {
        let j2_id = match p_j2_list.iter().position(|&x| x == p_b.j2) {
            Some(i) => i as u8,
            None => {
                let i = p_j2_list.len() as u8;
                p_j2_list.push(p_b.j2);
                i
            }
        };
        p_j2_id_by_p.push(j2_id);
        let mut ids = Vec::with_capacity(p_b.peel.len());
        for pp in &p_b.peel {
            if pp.j > max_jp {
                max_jp = pp.j;
            }
            let pp_id = *p_pair_map.entry((pp.p, pp.q, pp.j)).or_insert_with(|| {
                let i = p_pairs.len() as u32;
                p_pairs.push((pp.p, pp.q, pp.j));
                i
            });
            let jrb2 = j2_of(pp.spectator);
            let p_ang_id = *p_ang_map.entry((p_b.j2, pp.j, jrb2)).or_insert_with(|| {
                let i = p_ang_list.len() as u16;
                p_ang_list.push((p_b.j2, pp.j, jrb2));
                i
            });
            ids.push((pp_id, h.pos[pp.spectator] as u16, p_ang_id, pp.j as u8, pp.weight));
        }
        p_peels.push(ids);
    }
    let mut h_ang_map: HashMap<(usize, u8, u8), u16> = HashMap::default();
    let mut h_ang_list: Vec<(usize, u8, u8)> = Vec::new();
    let mut h_legs: Vec<Vec<(u16, u16, u16, f64)>> =
        Vec::with_capacity(bra.t3_basis.hole_pairs.len());
    let mut max_jh = 0usize;
    for hp in &bra.t3_basis.hole_pairs {
        if hp.jh > max_jh {
            max_jh = hp.jh;
        }
        let legs = pair_legs(cs, hp.i, hp.j, hp.jh);
        let nh = pair_leg_count(hp.i, hp.j);
        let mut v = Vec::with_capacity(nh);
        for &(hb1, hs, whb) in &legs[..nh] {
            let key = (hp.jh, j2_of(hb1), j2_of(hs));
            let ha_id = *h_ang_map.entry(key).or_insert_with(|| {
                let i = h_ang_list.len() as u16;
                h_ang_list.push(key);
                i
            });
            v.push((h.pos[hb1] as u16, h.pos[hs] as u16, ha_id, whb));
        }
        h_legs.push(v);
    }
    BraPeelFlat {
        p_pairs,
        p_pair_map,
        p_ang_list,
        p_j2_list,
        p_j2_id_by_p,
        p_peels,
        h_ang_list,
        h_legs,
        max_jp,
        max_jh,
    }
}

/// Complementary `Q_3 = I - P_particles P_holes` `3p2h` manifold for an EA symmetry `jw`.
///
/// When `active.is_full_virt` (core-only projection), shares `bra_t3.particles` and stores only
/// inactive hole pairs. When `!active.is_full_virt`, enumerates all hole pairs and all particle
/// triples with `>= 1` orbital in `active.active_virt_ids` (exact for `Hbar_{3,3}` and `D'_{3,3}`
/// couplings to a bra in `V_3^3`, which destroy at most 2 particles).
pub(in crate::dcb::cc) struct InactiveEa3p2h {
    pub(super) particles: Arc<Vec<Triple>>,
    p_parity: Vec<u8>,
    p_is_active: Vec<bool>,
    p_n_inact: Vec<u8>,
    bra_p_to_p: Vec<Option<usize>>,
    pub(super) hole_pairs: Vec<HolePair>,
    hp_is_active: Vec<bool>,
    hp_n_inact: Vec<u8>,
    hp_to_bra_h: Vec<Option<usize>>,
    bra_h_to_ih: Vec<Option<usize>>,
}

impl InactiveEa3p2h {
    pub(super) fn empty() -> Self {
        Self {
            particles: Arc::new(Vec::new()),
            p_parity: Vec::new(),
            p_is_active: Vec::new(),
            p_n_inact: Vec::new(),
            bra_p_to_p: Vec::new(),
            hole_pairs: Vec::new(),
            hp_is_active: Vec::new(),
            hp_n_inact: Vec::new(),
            hp_to_bra_h: Vec::new(),
            bra_h_to_ih: Vec::new(),
        }
    }

    pub(super) fn new(
        cs: &CoulombSpace,
        active: &ActiveTriplesSpace,
        bra_t3: &Ea3p2hBasis,
        jw: f64,
    ) -> Self {
        if active.is_full() {
            return Self::empty();
        }
        if active.is_full_virt {
            let hole_pairs = inactive_hole_pairs(cs, &active.active_core_ids);
            let n_h = hole_pairs.len();
            let n_p = bra_t3.particles.len();
            if n_h == 0 || n_p == 0 {
                return Self::empty();
            }
            let act_core: HashSet<usize> = active.active_core_ids.iter().copied().collect();
            let hp_n_inact: Vec<u8> = hole_pairs
                .iter()
                .map(|hp| u8::from(!act_core.contains(&hp.i)) + u8::from(!act_core.contains(&hp.j)))
                .collect();
            return Self {
                particles: Arc::clone(&bra_t3.particles),
                p_parity: bra_t3.p_parity.clone(),
                p_is_active: vec![true; n_p],
                p_n_inact: vec![0; n_p],
                bra_p_to_p: (0..n_p).map(Some).collect(),
                hole_pairs,
                hp_is_active: vec![false; n_h],
                hp_n_inact,
                hp_to_bra_h: vec![None; n_h],
                bra_h_to_ih: vec![None; bra_t3.hole_pairs.len()],
            };
        }
        let act_core: HashSet<usize> = active.active_core_ids.iter().copied().collect();
        let act_virt: HashSet<usize> = active.active_virt_ids.iter().copied().collect();
        if act_virt.is_empty() {
            return Self::empty();
        }
        let bra_h_map: HashMap<HolePair, usize> =
            bra_t3.hole_pairs.iter().copied().enumerate().map(|(i, hp)| (hp, i)).collect();
        let mut hole_pairs = Vec::new();
        let mut hp_is_active = Vec::new();
        let mut hp_n_inact = Vec::new();
        let mut hp_to_bra_h = Vec::new();
        let mut bra_h_to_ih = vec![None; bra_t3.hole_pairs.len()];
        for (ii, &i) in cs.core_indices.iter().enumerate() {
            let oi = &cs.orbs[i];
            for &j in &cs.core_indices[ii..] {
                let oj = &cs.orbs[j];
                let lo = (oi.j - oj.j).abs().round() as usize;
                let hi = (oi.j + oj.j).round() as usize;
                let n_inact_ij =
                    u8::from(!act_core.contains(&i)) + u8::from(!act_core.contains(&j));
                let is_act = n_inact_ij == 0;
                for jh in (lo..=hi).filter(|k| i != j || k.is_multiple_of(2)) {
                    let hp = HolePair { i, j, jh };
                    let ih = hole_pairs.len();
                    let bh = bra_h_map.get(&hp).copied();
                    if let Some(b) = bh {
                        bra_h_to_ih[b] = Some(ih);
                    }
                    hole_pairs.push(hp);
                    hp_is_active.push(is_act);
                    hp_n_inact.push(n_inact_ij);
                    hp_to_bra_h.push(bh);
                }
            }
        }
        if hole_pairs.is_empty() {
            return Self::empty();
        }
        let max_jh = hole_pairs.iter().map(|hp| hp.jh).max().unwrap_or(0);
        let max_p_j2 = (2 * max_jh) as i32 + (2.0 * jw).round() as i32;
        let particles: Vec<Triple> = triples_max_j2(cs, &cs.virt_indices, max_p_j2)
            .into_iter()
            .filter(|t| t.shells.iter().any(|p| act_virt.contains(p)))
            .collect();
        if particles.is_empty() {
            return Self::empty();
        }
        let p_parity: Vec<u8> = particles
            .iter()
            .map(|t| (t.shells.iter().map(|&i| cs.orbs[i].l).sum::<usize>() % 2) as u8)
            .collect();
        let p_n_inact: Vec<u8> = particles
            .iter()
            .map(|t| t.shells.iter().filter(|p| !act_virt.contains(p)).count() as u8)
            .collect();
        let p_is_active: Vec<bool> = p_n_inact.iter().map(|&n| n == 0).collect();
        let p_map: HashMap<([usize; 3], i32, u32), usize> =
            particles.iter().enumerate().map(|(i, p)| ((p.shells, p.j2, p.mult), i)).collect();
        let bra_p_to_p: Vec<Option<usize>> = bra_t3
            .particles
            .iter()
            .map(|p| p_map.get(&(p.shells, p.j2, p.mult)).copied())
            .collect();
        Self {
            particles: Arc::new(particles),
            p_parity,
            p_is_active,
            p_n_inact,
            bra_p_to_p,
            hole_pairs,
            hp_is_active,
            hp_n_inact,
            hp_to_bra_h,
            bra_h_to_ih,
        }
    }

    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.particles.is_empty() || self.hole_pairs.is_empty()
    }

    #[inline]
    pub(super) fn is_inactive_state(&self, pi_k: usize, ih: usize) -> bool {
        !(self.p_is_active[pi_k] && self.hp_is_active[ih])
    }

    /// Exact filter for inactive `3p2h` states that can couple to `V_3^3` via `Hbar_{3,3}`
    /// (at most 2 particles + 1 hole in PPH or 1 particle + 2 holes in PHH, so `n_inact_p + n_inact_h <= 3`,
    /// excluding only `(n_inact_p == 2, n_inact_h == 2)`).
    #[inline]
    pub(super) fn is_coupled_inactive_state(&self, pi_k: usize, ih: usize) -> bool {
        let np = self.p_n_inact[pi_k];
        let nh = self.hp_n_inact[ih];
        (np > 0 || nh > 0) && !(np == 2 && nh == 2)
    }
}

struct ParticlePeelFlat {
    p_pairs: Vec<(usize, usize, usize)>,
    p_ang_list: Vec<(i32, usize, u8)>,
    // [p_idx] -> Vec<(pp_id, r_pos, p_ang_id, jp_u8, weight)>
    p_peels: Vec<Vec<(u32, u16, u16, u8, f64)>>,
    max_jp: usize,
}

fn flatten_particles(h: &RadialHBar<'_>, particles: &[Triple]) -> ParticlePeelFlat {
    let cs = h.cs;
    let j2_of = |orb: usize| (2.0 * cs.orbs[orb].j).round() as u8;
    let mut p_pair_map: HashMap<(usize, usize, usize), u32> = HashMap::default();
    let mut p_pairs: Vec<(usize, usize, usize)> = Vec::new();
    let mut p_ang_map: HashMap<(i32, usize, u8), u16> = HashMap::default();
    let mut p_ang_list: Vec<(i32, usize, u8)> = Vec::new();
    let mut p_peels: Vec<Vec<(u32, u16, u16, u8, f64)>> = Vec::with_capacity(particles.len());
    let mut max_jp = 0usize;
    for p_b in particles {
        let mut ids = Vec::with_capacity(p_b.peel.len());
        for pp in &p_b.peel {
            if pp.j > max_jp {
                max_jp = pp.j;
            }
            let pp_id = *p_pair_map.entry((pp.p, pp.q, pp.j)).or_insert_with(|| {
                let i = p_pairs.len() as u32;
                p_pairs.push((pp.p, pp.q, pp.j));
                i
            });
            let jrb2 = j2_of(pp.spectator);
            let p_ang_id = *p_ang_map.entry((p_b.j2, pp.j, jrb2)).or_insert_with(|| {
                let i = p_ang_list.len() as u16;
                p_ang_list.push((p_b.j2, pp.j, jrb2));
                i
            });
            ids.push((pp_id, h.pos[pp.spectator] as u16, p_ang_id, pp.j as u8, pp.weight));
        }
        p_peels.push(ids);
    }
    ParticlePeelFlat { p_pairs, p_ang_list, p_peels, max_jp }
}

/// Coupled `(pi_k, ih)` key indexing [`InactiveEa3p2h`] for streaming `Q_3` inactive `3p2h` states.
pub(super) type Q3Key = (usize, usize);
type MdKey = (usize, usize, usize, usize, usize, usize, usize, usize);

struct InactHpFlat {
    h_ang_list: Vec<(usize, u8, u8)>,       // unique (hp.jh, js2, jhs2)
    h_legs: Vec<Vec<(u16, u16, u16, f64)>>, // [ih] -> (s_pos, hs_pos, h_ang_id, wh)
    hp_par: Vec<u8>,                        // [ih] -> (l_i + l_j) % 2
    hp_jh: Vec<usize>,                      // [ih] -> hp.jh
    max_jh: usize,
}

fn flatten_inact_hp(h: &RadialHBar<'_>, inact_hp: &[HolePair]) -> InactHpFlat {
    let cs = h.cs;
    let j2_of = |orb: usize| (2.0 * cs.orbs[orb].j).round() as u8;
    let mut h_ang_map: HashMap<(usize, u8, u8), u16> = HashMap::default();
    let mut h_ang_list: Vec<(usize, u8, u8)> = Vec::new();
    let mut h_legs = Vec::with_capacity(inact_hp.len());
    let mut hp_par = Vec::with_capacity(inact_hp.len());
    let mut hp_jh = Vec::with_capacity(inact_hp.len());
    let mut max_jh = 0usize;
    for hp in inact_hp {
        max_jh = max_jh.max(hp.jh);
        hp_par.push(((cs.orbs[hp.i].l + cs.orbs[hp.j].l) % 2) as u8);
        hp_jh.push(hp.jh);
        let legs = pair_legs(cs, hp.i, hp.j, hp.jh);
        let nh = pair_leg_count(hp.i, hp.j);
        let mut v = Vec::with_capacity(nh);
        for &(s, hs, wh) in &legs[..nh] {
            let key = (hp.jh, j2_of(s), j2_of(hs));
            let ha_id = *h_ang_map.entry(key).or_insert_with(|| {
                let i = h_ang_list.len() as u16;
                h_ang_list.push(key);
                i
            });
            v.push((h.pos[s] as u16, h.pos[hs] as u16, ha_id, wh));
        }
        h_legs.push(v);
    }
    InactHpFlat { h_ang_list, h_legs, hp_par, hp_jh, max_jh }
}

struct PhCrossBlock {
    spec_slot: Vec<u32>, // [((pp_id * nc + hs_pos) * n_j0_slots) + j0_slot] -> col or u32::MAX
    row_map: Vec<u32>,   // ph row -> compact active bra row (empty on transpose path)
    mat: Mat<f64>, // prod (n_bra_rows x n_specs) for fwd, adj_prod (n_ph x n_specs) for transpose
}

struct KetVvvvBlock {
    jp_k: usize,
    mp_list: Vec<(usize, usize)>,
    mp_map: HashMap<(usize, usize), usize>,
    mn_list: Vec<(usize, usize)>,
    pk2_list: Vec<usize>,
    sl_flat: Vec<u32>,
    n_sl: usize,
    u_mat: colmat::Mat<f64>,
    z_mat: colmat::Mat<f64>,
}

fn build_ket_vvvv_for(
    h: &RadialHBar<'_>,
    ket: &EaSdtHamiltonian<'_>,
    ket_by_h: &[Vec<(usize, usize)>],
    r3: &[f64],
) -> Vec<KetVvvvBlock> {
    let cs = h.cs;
    let nv = cs.virt_indices.len();
    let n_hp_k = ket.t3_basis.hole_pairs.len();
    struct EaVvvvSliceGrp {
        cd_map: HashMap<(usize, usize), usize>,
        cd_list: Vec<(usize, usize)>,
        sl_entries: Vec<(usize, usize, usize, usize)>, // (h_idx, rc_pos, pk2, sl_i)
        n_sl: usize,
        entries: Vec<(usize, usize, f64)>,
    }
    let mut groups: HashMap<(usize, usize), EaVvvvSliceGrp> = HashMap::default();
    for (h_idx, k_list) in ket_by_h.iter().enumerate() {
        if k_list.is_empty() {
            continue;
        }
        let mut slices: HashMap<(usize, usize, usize), HashMap<(usize, usize), f64>> =
            HashMap::default();
        for &(pi_k, rk) in k_list {
            let rv = r3[rk];
            let p_k = &ket.t3_basis.particles[pi_k];
            let pk2 = p_k.j2 as usize;
            for pp in &p_k.peel {
                *slices
                    .entry((pp.spectator, pp.j, pk2))
                    .or_default()
                    .entry((pp.p, pp.q))
                    .or_insert(0.0) += rv * pp.weight;
            }
        }
        for ((rc, jp_k, pk2), sl) in slices {
            let Some(first) = sl.keys().next().copied() else { continue };
            let par_cd = (cs.orbs[first.0].l + cs.orbs[first.1].l) % 2;
            let grp = groups.entry((jp_k, par_cd)).or_insert_with(|| EaVvvvSliceGrp {
                cd_map: HashMap::default(),
                cd_list: Vec::new(),
                sl_entries: Vec::new(),
                n_sl: 0,
                entries: Vec::new(),
            });
            let sl_i = grp.n_sl;
            grp.n_sl += 1;
            grp.sl_entries.push((h_idx, h.pos[rc], pk2, sl_i));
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
    let build_one =
        |((jp_k, par_cd), grp): ((usize, usize), EaVvvvSliceGrp)| -> Option<KetVvvvBlock> {
            let n_cd = grp.cd_list.len();
            let n_sl = grp.n_sl;
            if n_cd == 0 || n_sl == 0 {
                return None;
            }
            let mut pk2_list: Vec<usize> = Vec::new();
            for &(_, _, pk2, _) in &grp.sl_entries {
                if !pk2_list.contains(&pk2) {
                    pk2_list.push(pk2);
                }
            }
            pk2_list.sort_unstable();
            let n_pk2 = pk2_list.len();
            let mut sl_flat = vec![u32::MAX; n_hp_k * nv * n_pk2];
            for (h_idx, rc_pos, pk2, sl_i) in grp.sl_entries {
                let pk2_i = pk2_list.binary_search(&pk2).unwrap();
                sl_flat[(h_idx * nv + rc_pos) * n_pk2 + pk2_i] = sl_i as u32;
            }
            let jpkf = jp_k as f64;
            let mut s_mat = colmat::Mat::zeros(n_cd, n_sl);
            for (cd_i, sl_i, v) in grp.entries {
                s_mat[(cd_i, sl_i)] += v;
            }
            let mut mp_list = Vec::new();
            for &m in &cs.core_indices {
                let jm = cs.orbs[m].j;
                let lm = cs.orbs[m].l;
                for &pb in &cs.virt_indices {
                    if (lm + cs.orbs[pb].l) % 2 == par_cd && triangle(jm, cs.orbs[pb].j, jpkf) {
                        mp_list.push((m, pb));
                    }
                }
            }
            let mp_map: HashMap<(usize, usize), usize> =
                mp_list.iter().enumerate().map(|(r, &k)| (k, r)).collect();
            let mut g_mat = colmat::Mat::zeros(mp_list.len(), n_cd);
            for (r, &(m, pb)) in mp_list.iter().enumerate() {
                for (c_i, &(c, d)) in grp.cd_list.iter().enumerate() {
                    g_mat[(r, c_i)] = g_ovvv(h, jp_k, m, pb, c, d);
                }
            }
            let u_mat = crate::linalg::matmul(&g_mat, &s_mat);

            let mut mn_list = Vec::new();
            for (im, &m) in cs.core_indices.iter().enumerate() {
                for &n in &cs.core_indices[im..] {
                    if (m == n && !jp_k.is_multiple_of(2))
                        || (cs.orbs[m].l + cs.orbs[n].l) % 2 != par_cd
                        || !triangle(cs.orbs[m].j, cs.orbs[n].j, jpkf)
                    {
                        continue;
                    }
                    mn_list.push((m, n));
                }
            }
            let mut o_mat = colmat::Mat::zeros(mn_list.len(), n_cd);
            for (r, &(m, n)) in mn_list.iter().enumerate() {
                for (c_i, &(c, d)) in grp.cd_list.iter().enumerate() {
                    o_mat[(r, c_i)] = h.ladders.oovv(jp_k, m, n, c, d);
                }
            }
            let z_mat = crate::linalg::matmul(&o_mat, &s_mat);
            Some(KetVvvvBlock {
                jp_k,
                mp_list,
                mp_map,
                mn_list,
                pk2_list,
                sl_flat,
                n_sl,
                u_mat,
                z_mat,
            })
        };
    #[cfg(not(target_arch = "wasm32"))]
    {
        groups.into_par_iter().filter_map(build_one).collect()
    }
    #[cfg(target_arch = "wasm32")]
    {
        groups.into_iter().filter_map(build_one).collect()
    }
}

fn build_ket_t3_m_raw_for(
    h: &RadialHBar<'_>,
    ket: &EaSdtHamiltonian<'_>,
    jv: f64,
    r3: &[f64],
) -> (HashMap<(usize, usize, usize, usize), f64>, HashMap<(usize, usize, usize, usize), f64>) {
    let cs = h.cs;
    let accum_row = |m_t3b: &mut HashMap<(usize, usize, usize, usize), f64>,
                     m_t3a: &mut HashMap<(usize, usize, usize, usize), f64>,
                     st: &super::basis::Ea3p2hState,
                     rv: f64| {
        let p_tr = &ket.t3_basis.particles[st.p_idx];
        let hp = ket.t3_basis.hole_pairs[st.h_idx];
        let big_p = 0.5 * f64::from(p_tr.j2);
        let big_h = hp.jh as f64;
        let h_legs = pair_legs(cs, hp.i, hp.j, hp.jh);
        let nh = pair_leg_count(hp.i, hp.j);
        for pp in &p_tr.peel {
            let jp = pp.j as f64;
            let jr = cs.orbs[pp.spectator].j;
            for &(ha, hs, wh) in &h_legs[..nh] {
                let (jha, jhs) = (cs.orbs[ha].j, cs.orbs[hs].j);
                for &ix in &cs.core_indices {
                    let jix = cs.orbs[ix].j;
                    if !triangle(jp, jha, jix) {
                        continue;
                    }
                    let v = h.ladders.oovv(pp.j, ha, ix, pp.p, pp.q) / pair_norm(ha, ix);
                    if v == 0.0 {
                        continue;
                    }
                    let j_in_lo = (jix - jr).abs().max((jv - jhs).abs()).round() as usize;
                    let j_in_hi = (jix + jr).min(jv + jhs).round() as usize;
                    let ea_v = -hat(jp) / hat(jix);
                    let base_pref = rv * pp.weight * wh * v * ea_v;
                    for j_in in j_in_lo..=j_in_hi {
                        let jinf = j_in as f64;
                        let rec_h = phase(big_p + jha + jhs + jv)
                            * hat(jinf)
                            * hat(big_h)
                            * wigner6j(big_p, jha, jinf, jhs, jv, big_h);
                        let rec_3 = phase(1.0 + jha + jinf - big_p)
                            * hat(big_p)
                            * hat(jix)
                            * wigner6j(jr, jp, big_p, jha, jinf, jix);
                        let pref = base_pref * rec_h * rec_3;
                        if pref != 0.0 {
                            *m_t3b.entry((pp.spectator, hs, ix, j_in)).or_insert(0.0) += pref;
                        }
                    }
                }
            }
            for &ax in &cs.virt_indices {
                let jax = cs.orbs[ax].j;
                if !triangle(jax, jr, big_h) || !triangle(jp, jax, jv) {
                    continue;
                }
                let v = h.ladders.oovv(hp.jh, hp.i, hp.j, pp.spectator, ax)
                    / pair_norm(pp.spectator, ax);
                if v == 0.0 {
                    continue;
                }
                let ch6 = phase(jp + jv + jax)
                    * hat(big_p)
                    * hat(big_h)
                    * wigner6j(jp, jr, big_p, big_h, jv, jax);
                let w = rv * pp.weight * v * ch6;
                if w != 0.0 {
                    *m_t3a.entry((pp.p, pp.q, pp.j, ax)).or_insert(0.0) += w;
                }
            }
        }
    };
    #[cfg(not(target_arch = "wasm32"))]
    {
        ket.t3_basis
            .states
            .par_iter()
            .enumerate()
            .fold(
                || (HashMap::default(), HashMap::default()),
                |(mut mb, mut ma), (row, st)| {
                    let rv = r3[row];
                    if rv != 0.0 {
                        accum_row(&mut mb, &mut ma, st, rv);
                    }
                    (mb, ma)
                },
            )
            .reduce(
                || (HashMap::default(), HashMap::default()),
                |(mut mb1, mut ma1), (mb2, ma2)| {
                    for (k, v) in mb2 {
                        *mb1.entry(k).or_insert(0.0) += v;
                    }
                    for (k, v) in ma2 {
                        *ma1.entry(k).or_insert(0.0) += v;
                    }
                    (mb1, ma1)
                },
            )
    }
    #[cfg(target_arch = "wasm32")]
    {
        let mut mb = HashMap::default();
        let mut ma = HashMap::default();
        for (row, st) in ket.t3_basis.states.iter().enumerate() {
            let rv = r3[row];
            if rv != 0.0 {
                accum_row(&mut mb, &mut ma, st, rv);
            }
        }
        (mb, ma)
    }
}

/// Reusable operator-independent ket-drive intermediates for a single `(ket, right)` state.
#[allow(clippy::type_complexity)]
pub(in crate::dcb::cc) struct EaKetDriveCache {
    r12_d: Vec<f64>,
    k_pph: HashMap<(usize, usize, usize, usize), f64>,
    k_phh: HashMap<(usize, usize, usize, usize), f64>,
    ket_by_h: Vec<Vec<(usize, usize)>>,
    ket_by_p: Vec<Vec<(usize, usize)>>,
    ket_vv_map: HashMap<(usize, usize, usize, usize), HashMap<(usize, usize), f64>>,
    ket_ph_map: HashMap<(usize, usize, usize, usize, usize), HashMap<(usize, usize, usize), f64>>,
    ket_vvvv: Vec<KetVvvvBlock>,
    m_t3b_raw: HashMap<(usize, usize, usize, usize), f64>,
    m_t3a_raw: HashMap<(usize, usize, usize, usize), f64>,
    r2_ph: HashMap<(usize, usize, usize, usize), f64>,
    d_1p2p: HashMap<(usize, usize, usize, usize), f64>,
    d_1h: HashMap<(usize, usize, usize, usize), f64>,
    w_hole: HashMap<usize, f64>,
    w_hh: HashMap<(usize, usize, usize, usize), f64>,
    m_ph: HashMap<(usize, usize, usize, usize), f64>,
}

impl EaKetDriveCache {
    pub(in crate::dcb::cc) fn new(
        core: &SdtSector<'_>,
        ket: &EaSdtHamiltonian<'_>,
        right: &[f64],
    ) -> Self {
        let h = core.hbar();
        let cs = h.cs;
        let jv = j_from_kappa(ket.ea_sd.kappa);
        let n_k1 = ket.ea_sd.singles.len();
        let n_k_sd = ket.sd_dim();
        let (r_sd, r3) = right.split_at(n_k_sd);
        let (r1, r2) = r_sd.split_at(n_k1);
        let ket_e2_idx = ea2_index_map(ket);

        let r12_d = if !ket.t3_basis.is_empty() {
            ket.h3.apply_12_from_3_ea(&ket.ea_sd.singles, &ket.ea_sd.pairs, &ket.t3_basis, r3)
        } else {
            Vec::new()
        };
        let (k_pph, k_phh) = if !ket.t3_basis.is_empty() {
            build_k_pph_phh_for(h, ket, jv, r3)
        } else {
            (HashMap::default(), HashMap::default())
        };
        let (ket_by_h, ket_by_p, ket_vv_map, ket_ph_map) = if !ket.t3_basis.is_empty() {
            build_ket_t3_indices_for(cs, ket, jv, r3)
        } else {
            (Vec::new(), Vec::new(), HashMap::default(), HashMap::default())
        };
        let ket_vvvv = if !ket.t3_basis.is_empty() {
            build_ket_vvvv_for(h, ket, &ket_by_h, r3)
        } else {
            Vec::new()
        };
        let (m_t3b_raw, m_t3a_raw) = if !ket.t3_basis.is_empty() {
            build_ket_t3_m_raw_for(h, ket, jv, r3)
        } else {
            (HashMap::default(), HashMap::default())
        };
        let r2_ph = build_r2_ph_for(cs, ket, jv, r2);
        let (d_1p2p, d_1h) = build_d_1p2p_and_1h_for(h, ket, jv, r2, &r2_ph);
        let active = core.active();
        let (w_hole, w_hh, m_ph) =
            if active.spin_orbital_count(cs) >= 3 && active.virt_spin_orbital_count(cs) >= 3 {
                build_kernels_r_for(h, ket, &ket_e2_idx, jv, r1, r2, &r2_ph)
            } else {
                (HashMap::default(), HashMap::default(), HashMap::default())
            };
        Self {
            r12_d,
            k_pph,
            k_phh,
            ket_by_h,
            ket_by_p,
            ket_vv_map,
            ket_ph_map,
            ket_vvvv,
            m_t3b_raw,
            m_t3a_raw,
            r2_ph,
            d_1p2p,
            d_1h,
            w_hole,
            w_hh,
            m_ph,
        }
    }
}

// ---------------------------------------------------------------------------
// Public internal API types
// ---------------------------------------------------------------------------

/// Diagonal reduced tensor moment for `EA-EOM-CCSDT`.
#[allow(dead_code)]
pub(in crate::dcb::cc) struct EaSdtMoment {
    pub(in crate::dcb::cc) fixed: f64,
    pub(in crate::dcb::cc) relaxed: f64,
    pub(in crate::dcb::cc) gradient: Vec<f64>,
    pub(in crate::dcb::cc) z: Vec<f64>,
}

/// Exact biorthogonal core-coordinate derivative `Φ(L_w, X, R_v) = ⟨L_w | (H̄ - E_0) Q_EA (X R_v)⟩`
/// across `1p + 2p1h + active 3p2h` and core `(1p1h, 2p2h, active 3p3h)`.
pub(in crate::dcb::cc) struct SdtStateCoreDerivative<'s, 'a> {
    bra: &'s EaSdtHamiltonian<'a>,
    core: &'s SdtSector<'a>,
    ket: &'s EaSdtHamiltonian<'a>,
    vertices: Arc<EaHRows>,
    bra_e2_idx: HashMap<(usize, usize, usize, usize), usize>,
    ket_e2_idx: HashMap<(usize, usize, usize, usize), usize>,
    ket_e1_idx: HashMap<usize, usize>,
    inact_q3: Arc<InactiveEa3p2h>,
}

impl<'s, 'a> SdtStateCoreDerivative<'s, 'a> {
    pub(in crate::dcb::cc) fn new(
        bra: &'s EaSdtHamiltonian<'a>,
        core: &'s SdtSector<'a>,
        ket: &'s EaSdtHamiltonian<'a>,
        vertices: Arc<EaHRows>,
    ) -> Self {
        let cs = core.hbar().cs;
        let inact_q3 = if bra.t3_basis.is_empty() {
            Arc::new(InactiveEa3p2h::empty())
        } else {
            Arc::new(InactiveEa3p2h::new(cs, core.active(), &bra.t3_basis, bra.t3_basis.jv))
        };
        Self::new_with_inact_q3(bra, core, ket, vertices, inact_q3)
    }

    pub(super) fn new_with_inact_q3(
        bra: &'s EaSdtHamiltonian<'a>,
        core: &'s SdtSector<'a>,
        ket: &'s EaSdtHamiltonian<'a>,
        vertices: Arc<EaHRows>,
        inact_q3: Arc<InactiveEa3p2h>,
    ) -> Self {
        let ket_e1_idx = ket.ea_sd.singles.iter().enumerate().map(|(i, &o)| (o, i)).collect();
        let bra_e2_idx = ea2_index_map(bra);
        let ket_e2_idx = ea2_index_map(ket);
        Self { bra, core, ket, vertices, bra_e2_idx, ket_e2_idx, ket_e1_idx, inact_q3 }
    }

    #[inline]
    fn k(&self) -> usize {
        self.core.k
    }

    #[inline]
    fn parity(&self) -> usize {
        usize::from(self.core.parity)
    }

    #[inline]
    fn jv(&self) -> f64 {
        self.ket.t3_basis.jv
    }

    #[inline]
    fn jw(&self) -> f64 {
        self.bra.t3_basis.jv
    }

    /// Compute `gradient = ∂Φ(L_w, X, R_v) / ∂X` in `core` coordinates.
    #[cfg(test)]
    pub(in crate::dcb::cc) fn gradient(&self, left: &[f64], right: &[f64]) -> Vec<f64> {
        self.gradient_cached(left, right, None)
    }

    pub(in crate::dcb::cc) fn gradient_cached(
        &self,
        left: &[f64],
        right: &[f64],
        ket_cache: Option<&EaKetDriveCache>,
    ) -> Vec<f64> {
        let n_s = self.core.sd.basis.singles.len();
        let n_sd = self.core.sd_dim();
        let n_core = self.core.dimension();
        let n_b1 = self.bra.ea_sd.singles.len();
        let n_b_sd = self.bra.sd_dim();
        let n_k1 = self.ket.ea_sd.singles.len();
        let n_k_sd = self.ket.sd_dim();
        assert_eq!(left.len(), self.bra.dimension());
        assert_eq!(right.len(), self.ket.dimension());

        let mut grad = vec![0.0; n_core];
        let k = self.k();
        let jv = self.jv();
        let jw = self.jw();
        if !triangle(jw, jv, k as f64)
            || (l_from_kappa(self.bra.ea_sd.kappa) + l_from_kappa(self.ket.ea_sd.kappa)) % 2
                != self.parity()
            || longitudinal(k, jv, jw).abs() == 0.0
        {
            return grad;
        }

        let (l_sd, l3) = left.split_at(n_b_sd);
        let (_l1, l2) = l_sd.split_at(n_b1);
        let (r_sd, r3) = right.split_at(n_k_sd);
        let (r1, r2) = r_sd.split_at(n_k1);

        // Term 0: existing `EaHProduct` on `SD`.
        let g0 = EaHProduct::with_rows(
            &self.bra.ea_sd,
            &self.core.sd,
            &self.ket.ea_sd,
            r_sd,
            self.vertices.clone(),
        )
        .gradient(l_sd);
        for (dst, v) in grad[..n_sd].iter_mut().zip(g0) {
            *dst += v;
        }

        let (x1_adj, rest) = grad.split_at_mut(n_s);
        let (x2_adj, x3_adj) = rest.split_at_mut(n_sd - n_s);

        // Term 1: `-⟨L_{1,2} | H̄_{12,3} | P_3(X_1 R_2 + X_2 R_1)⟩`.
        if !self.bra.t3_basis.is_empty() {
            let mut adj_p3 = self.bra.h3.apply_12_from_3_ea_transpose(
                &self.bra.ea_sd.singles,
                &self.bra.ea_sd.pairs,
                &self.bra.t3_basis,
                l_sd,
            );
            for v in &mut adj_p3 {
                *v = -*v;
            }
            self.p3_x1_r2_adj_x1(&adj_p3, r2, x1_adj);
            self.p3_x2_r1_adj_x2(&adj_p3, r1, x2_adj);
        }

        // Term 2a: `L_2` with `(X_1, R_3)`.
        if !self.ket.t3_basis.is_empty() && !l2.is_empty() {
            self.term2a_grad(l2, r3, x1_adj);
        }

        // Term 2b: `L_2` with `(X_3, R_1)`.
        if !self.core.t3_basis.is_empty() && !l2.is_empty() && !r1.is_empty() {
            self.term2b_grad(l2, r1, x3_adj);
        }

        // Term 3: `⟨L_3 | H_{3,3} Q_3 | P_3(X_1 R_2 + X_2 R_1)⟩`.
        if !self.bra.t3_basis.is_empty() && !self.inact_q3.is_empty() {
            let adj_q3 = self.apply_h33_cross_transpose(l3);
            if !adj_q3.is_empty() {
                self.p3_x1_r2_q3_adj_x1(&adj_q3, r2, x1_adj);
                self.p3_x2_r1_q3_adj_x2(&adj_q3, r1, x2_adj);
            }
        }

        if self.bra.t3_basis.is_empty() {
            return grad;
        }

        // Shared `adj_x2_ph` accumulator between Term 4 `dW_ph` and Term 5 `I_x2`.
        let mut adj_x2_ph: HashMap<PhKey, f64> = HashMap::default();

        // Term 4: `⟨L_3 | H̄ | (X_1 + X_2) R_3⟩`.
        if !self.ket.t3_basis.is_empty() {
            self.term4_grad(l3, r3, ket_cache, x1_adj, x2_adj, &mut adj_x2_ph);
        }

        // Term 5 + 6a + 6b: `⟨L_3 | H̄ | (X_2 + X_3) (R_1 + R_2)⟩`.
        self.term56_grad(l3, r1, r2, ket_cache, x1_adj, x2_adj, x3_adj, &mut adj_x2_ph);

        // Pull `adj_x2_ph` back into `x2_adj` once.
        self.core.build_x2_ph_adjoint(&adj_x2_ph, x2_adj);
        grad
    }

    /// Compute `apply_drive = ∂Φ(L_w, X, R_v) / ∂L_w` in `bra` coordinates.
    #[cfg(test)]
    pub(in crate::dcb::cc) fn apply_drive(&self, x: &[f64], right: &[f64]) -> Vec<f64> {
        self.apply_drive_with_precomp_and_plan(x, right, None, None, None)
    }

    #[cfg(test)]
    pub(in crate::dcb::cc) fn apply_drive_with_plan_and_cache(
        &self,
        x: &[f64],
        right: &[f64],
        plan: Option<&SdtSectorPlan>,
        ket_cache: Option<&EaKetDriveCache>,
    ) -> Vec<f64> {
        self.apply_drive_with_precomp_and_plan(x, right, None, plan, ket_cache)
    }

    pub(in crate::dcb::cc) fn apply_drive_with_precomp_and_plan(
        &self,
        x: &[f64],
        right: &[f64],
        pre: Option<&CoreFieldPrecomp>,
        plan: Option<&SdtSectorPlan>,
        ket_cache: Option<&EaKetDriveCache>,
    ) -> Vec<f64> {
        let n_s = self.core.sd.basis.singles.len();
        let n_sd = self.core.sd_dim();
        let n_b1 = self.bra.ea_sd.singles.len();
        let n_b_sd = self.bra.sd_dim();
        let n_k1 = self.ket.ea_sd.singles.len();
        let n_k_sd = self.ket.sd_dim();
        assert_eq!(x.len(), self.core.dimension());
        assert_eq!(right.len(), self.ket.dimension());

        let mut out = vec![0.0; self.bra.dimension()];
        let k = self.k();
        let jv = self.jv();
        let jw = self.jw();
        if !triangle(jw, jv, k as f64)
            || (l_from_kappa(self.bra.ea_sd.kappa) + l_from_kappa(self.ket.ea_sd.kappa)) % 2
                != self.parity()
            || longitudinal(k, jv, jw).abs() == 0.0
        {
            return out;
        }

        let (x_sd, x3) = x.split_at(n_sd);
        let (x1, x2) = x_sd.split_at(n_s);
        let (r_sd, r3) = right.split_at(n_k_sd);
        let (r1, r2) = r_sd.split_at(n_k1);

        let prof = super::sdt_prof();
        let tp_start = prof.then(std::time::Instant::now);
        // Term 0: direct `EaHProduct` on `SD` (avoids unweighted `core_rows` clone).
        let d0 = EaHProduct::apply_drive_direct(
            &self.bra.ea_sd,
            &self.core.sd,
            &self.ket.ea_sd,
            r_sd,
            x_sd,
            pre.map(|p| &p.x_rows),
            self.vertices.clone(),
        );
        for (dst, v) in out[..n_b_sd].iter_mut().zip(d0) {
            *dst += v;
        }
        let tp_t0 = prof.then(std::time::Instant::now);

        let (out_sd, out3) = out.split_at_mut(n_b_sd);

        let bra_flat = (!self.bra.t3_basis.is_empty())
            .then(|| flatten_bra_t3_peels(self.core.hbar(), self.bra));

        // Term 1: `-H̄_{12,3} P_3(X_1 R_2 + X_2 R_1)`.
        if let Some(bf) = bra_flat.as_ref() {
            let mut p3 = vec![0.0; self.bra.t3_basis.len()];
            self.p3_x1_r2_fwd_flat(x1, r2, bf, &mut p3);
            self.p3_x2_r1_fwd_flat(x2, r1, bf, &mut p3);
            let y12 = self.bra.h3.apply_12_from_3_ea(
                &self.bra.ea_sd.singles,
                &self.bra.ea_sd.pairs,
                &self.bra.t3_basis,
                &p3,
            );
            for (dst, v) in out_sd.iter_mut().zip(y12) {
                *dst -= v;
            }
        }
        let tp_t1 = prof.then(std::time::Instant::now);
        let (_out1, out2) = out_sd.split_at_mut(n_b1);

        // Precompute `H_{12,3} R_3` once (or reuse `ket_cache`), shared between Term 2a and Term 4.
        let owned_r12_d;
        let r12_d: Option<&[f64]> = if let Some(kc) = ket_cache {
            (!self.ket.t3_basis.is_empty()).then_some(kc.r12_d.as_slice())
        } else if !self.ket.t3_basis.is_empty()
            && ((!out2.is_empty()) || !self.bra.t3_basis.is_empty())
        {
            owned_r12_d = self.ket.h3.apply_12_from_3_ea(
                &self.ket.ea_sd.singles,
                &self.ket.ea_sd.pairs,
                &self.ket.t3_basis,
                r3,
            );
            Some(owned_r12_d.as_slice())
        } else {
            None
        };

        // Term 2a: `L_2` with `(X_1, R_3)`.
        if !self.ket.t3_basis.is_empty() && !out2.is_empty() {
            self.term2a_fwd(x1, r3, pre.map(|p| &p.df_ov), r12_d, ket_cache, out2);
        }

        // Term 2b: `L_2` with `(X_3, R_1)`.
        if !self.core.t3_basis.is_empty() && !out2.is_empty() && !r1.is_empty() {
            let n1 = self.core.sd.basis.singles.len();
            let pre_y1 = pre.and_then(|p| (!p.a_sd_x3.is_empty()).then_some(&p.a_sd_x3[..n1]));
            self.term2b_fwd(x3, r1, pre_y1, plan, out2);
        }
        let tp_t2 = prof.then(std::time::Instant::now);

        let Some(bra_flat) = bra_flat.as_ref() else {
            return out;
        };

        // Term 3: `H_{3,3} Q_3 (X_1 R_2 + X_2 R_1)` (zero-HashMap flat streaming).
        let tp_t3s = prof.then(std::time::Instant::now);
        if !self.inact_q3.is_empty() {
            let inact_flat = flatten_inact_hp(self.core.hbar(), &self.inact_q3.hole_pairs);
            let owned_ket_p;
            let (ket_p_pairs, ket_p_ang, ket_p_peels, ket_max_jp) =
                if Arc::ptr_eq(&self.inact_q3.particles, &self.bra.t3_basis.particles) {
                    (
                        &bra_flat.p_pairs[..],
                        &bra_flat.p_ang_list[..],
                        &bra_flat.p_peels[..],
                        bra_flat.max_jp,
                    )
                } else {
                    owned_ket_p = flatten_particles(self.core.hbar(), &self.inact_q3.particles);
                    (
                        &owned_ket_p.p_pairs[..],
                        &owned_ket_p.p_ang_list[..],
                        &owned_ket_p.p_peels[..],
                        owned_ket_p.max_jp,
                    )
                };
            let q3_flat = self.build_q3_12_flat(
                &self.inact_q3,
                x1,
                x2,
                r1,
                r2,
                ket_p_pairs,
                ket_p_ang,
                ket_p_peels,
                &inact_flat,
            );
            if q3_flat.iter().any(|&v| v != 0.0) {
                self.apply_h33_cross_fwd_flat(
                    &q3_flat,
                    bra_flat,
                    ket_p_pairs,
                    ket_p_ang,
                    ket_p_peels,
                    ket_max_jp,
                    &inact_flat,
                    out3,
                );
            }
        }
        let tp_t3e = prof.then(std::time::Instant::now);

        // Compute `x2_ph` once, shared between Term 4 `dW_ph` and Term 5 `I_x2`.
        let owned_x2_ph;
        let x2_ph = match pre {
            Some(p) => &p.x2_ph,
            None => {
                owned_x2_ph = self.core.build_x2_ph(x2);
                &owned_x2_ph
            }
        };

        // Term 4: `H̄ (X_1 + X_2) R_3`.
        let tp_t4s = prof.then(std::time::Instant::now);
        if !self.ket.t3_basis.is_empty() {
            self.term4_fwd(x1, x2, x2_ph, r3, pre, r12_d, ket_cache, bra_flat, out3);
        }
        let tp_t4e = prof.then(std::time::Instant::now);

        // Term 5 + 6a + 6b: `H̄ (X_2 + X_3) (R_1 + R_2)`.
        self.term56_fwd(x2, x2_ph, x3, r1, r2, pre, plan, ket_cache, bra_flat, out3);
        if let (
            Some(ts),
            Some(t0),
            Some(t1),
            Some(t2),
            Some(t3s),
            Some(t3e),
            Some(t4s),
            Some(t4e),
        ) = (tp_start, tp_t0, tp_t1, tp_t2, tp_t3s, tp_t3e, tp_t4s, tp_t4e)
        {
            let total_ms = ts.elapsed().as_secs_f64() * 1e3;
            if total_ms > 100.0 {
                eprintln!(
                    "[sdt-prof] apply_drive k={} par={} jw={jw:.1} jv={jv:.1} t0={:.1} t1={:.1} t2={:.1} t3={:.1} t4={:.1} t56={:.1} total={total_ms:.1}",
                    k,
                    self.parity(),
                    t0.duration_since(ts).as_secs_f64() * 1e3,
                    t1.duration_since(t0).as_secs_f64() * 1e3,
                    t2.duration_since(t1).as_secs_f64() * 1e3,
                    t3e.duration_since(t3s).as_secs_f64() * 1e3,
                    t4e.duration_since(t4s).as_secs_f64() * 1e3,
                    t4e.elapsed().as_secs_f64() * 1e3
                );
            }
        }
        out
    }

    /// Compute `apply_ket = ∂Φ(L_w, X, R_v) / ∂R_v` in `ket` coordinates (`1p + 2p1h + active 3p2h`),
    /// satisfying exact 3-way Euclidean duality:
    /// `⟨L_w | apply_drive(X, R_v)⟩ = ⟨gradient(L_w, R_v) | X⟩ = ⟨apply_ket(L_w, X) | R_v⟩`.
    #[allow(dead_code)]
    pub(in crate::dcb::cc) fn apply_ket(&self, left: &[f64], x: &[f64]) -> Vec<f64> {
        let n_s = self.core.sd.basis.singles.len();
        let n_sd = self.core.sd_dim();
        let n_b1 = self.bra.ea_sd.singles.len();
        let n_b_sd = self.bra.sd_dim();
        let n_k1 = self.ket.ea_sd.singles.len();
        let n_k_sd = self.ket.sd_dim();
        assert_eq!(left.len(), self.bra.dimension());
        assert_eq!(x.len(), self.core.dimension());

        let mut out = vec![0.0; self.ket.dimension()];
        let k = self.k();
        let jv = self.jv();
        let jw = self.jw();
        if !triangle(jw, jv, k as f64)
            || (l_from_kappa(self.bra.ea_sd.kappa) + l_from_kappa(self.ket.ea_sd.kappa)) % 2
                != self.parity()
            || longitudinal(k, jv, jw).abs() == 0.0
        {
            return out;
        }

        let (l_sd, l3) = left.split_at(n_b_sd);
        let (_l1, l2) = l_sd.split_at(n_b1);
        let (x_sd, x3) = x.split_at(n_sd);
        let (x1, x2) = x_sd.split_at(n_s);

        // Term 0: existing `EaHProduct` on `SD`.
        let r0 = EaHProduct::with_rows(
            &self.bra.ea_sd,
            &self.core.sd,
            &self.ket.ea_sd,
            &[],
            self.vertices.clone(),
        )
        .apply_ket(l_sd, x_sd);
        for (dst, v) in out[..n_k_sd].iter_mut().zip(r0) {
            *dst += v;
        }

        let (out_sd, out3) = out.split_at_mut(n_k_sd);
        let (out1, out2) = out_sd.split_at_mut(n_k1);

        // Term 1: `-⟨L_{1,2} | H̄_{12,3} | P_3(X_1 R_2 + X_2 R_1)⟩`.
        if !self.bra.t3_basis.is_empty() {
            let mut adj_p3 = self.bra.h3.apply_12_from_3_ea_transpose(
                &self.bra.ea_sd.singles,
                &self.bra.ea_sd.pairs,
                &self.bra.t3_basis,
                l_sd,
            );
            for v in &mut adj_p3 {
                *v = -*v;
            }
            for (row, st) in self.bra.t3_basis.states.iter().enumerate() {
                let p_tr = &self.bra.t3_basis.particles[st.p_idx];
                let hp = self.bra.t3_basis.hole_pairs[st.h_idx];
                let av = adj_p3[row];
                self.p3_x1_r2_adj_r2_pair(p_tr, hp, av, x1, out2);
                self.p3_x2_r1_adj_r1_pair(p_tr, hp, av, x2, out1);
            }
        }

        // Term 2a: `L_2` with `(X_1, R_3)` -> `out3`.
        if !self.ket.t3_basis.is_empty() && !l2.is_empty() {
            self.term2a_ket(l2, x1, out3);
        }

        // Term 2b: `L_2` with `(X_3, R_1)` -> `out1`.
        if !self.core.t3_basis.is_empty() && !l2.is_empty() && !out1.is_empty() {
            self.term2b_ket(l2, x3, out1);
        }

        if self.bra.t3_basis.is_empty() {
            return out;
        }

        // Term 3: `⟨L_3 | H_{3,3} Q_3 | P_3(X_1 R_2 + X_2 R_1)⟩` -> `(out1, out2)`.
        if !self.inact_q3.is_empty() {
            let adj_q3 = self.apply_h33_cross_transpose(l3);
            for (&(pi_k, ih), &av) in &adj_q3 {
                let p_tr = &self.inact_q3.particles[pi_k];
                let hp = self.inact_q3.hole_pairs[ih];
                self.p3_x1_r2_adj_r2_pair(p_tr, hp, av, x1, out2);
                self.p3_x2_r1_adj_r1_pair(p_tr, hp, av, x2, out1);
            }
        }

        let x2_ph = self.core.build_x2_ph(x2);

        // Term 4: `⟨L_3 | H̄ | (X_1 + X_2) R_3⟩` -> `out3`.
        if !self.ket.t3_basis.is_empty() {
            self.term4_ket(l3, x1, x2, &x2_ph, out3);
        }

        // Term 5 + 6a + 6b: `⟨L_3 | H̄ | (X_2 + X_3) (R_1 + R_2)⟩` -> `(out1, out2)`.
        self.term56_ket(l3, x2, &x2_ph, x3, out1, out2);
        out
    }

    fn p3_x1_r2_adj_r2_pair(
        &self,
        p_tr: &Triple,
        hp: HolePair,
        adj_v: f64,
        x1: &[f64],
        r2_adj: &mut [f64],
    ) {
        if adj_v == 0.0 {
            return;
        }
        let cs = self.core.hbar().cs;
        let k = self.k();
        let kf = k as f64;
        let jv = self.jv();
        let jw = self.jw();
        let lon = longitudinal(k, jv, jw);
        let big_p = 0.5 * f64::from(p_tr.j2);
        let big_h = hp.jh as f64;
        let h_legs = pair_legs(cs, hp.i, hp.j, hp.jh);
        let nh = pair_leg_count(hp.i, hp.j);
        let pref = adj_v * lon * phase(kf + jv - jw) * hat(big_p) * hat(big_h) * hat(jv) * hat(kf);
        for pp in &p_tr.peel {
            let jr = cs.orbs[pp.spectator].j;
            for &(ha, hs, wh) in &h_legs[..nh] {
                let Some(si) = self.core.s_idx(pp.spectator, ha) else {
                    continue;
                };
                let xv = x1[si];
                if xv == 0.0 {
                    continue;
                }
                let Some(&di) = self.ket_e2_idx.get(&(hs, pp.p, pp.q, pp.j)) else {
                    continue;
                };
                let (jha, jhs) = (cs.orbs[ha].j, cs.orbs[hs].j);
                let w9 = wigner9j(pp.j as f64, jr, big_p, jhs, jha, big_h, jv, kf, jw);
                r2_adj[di] += pref * pp.weight * wh * xv * phase(jha + jhs - big_h) * w9;
            }
        }
    }

    fn p3_x2_r1_adj_r1_pair(
        &self,
        p_tr: &Triple,
        hp: HolePair,
        adj_v: f64,
        x2: &[f64],
        r1_adj: &mut [f64],
    ) {
        if adj_v == 0.0 {
            return;
        }
        let k = self.k();
        let kf = k as f64;
        let jv = self.jv();
        let jw = self.jw();
        let lon = longitudinal(k, jv, jw);
        let big_p = 0.5 * f64::from(p_tr.j2);
        let big_h = hp.jh as f64;
        let pref = -adj_v * lon * phase(big_p + big_h + jv - kf) * hat(big_p) * hat(kf);
        for pp in &p_tr.peel {
            let Some(&ki) = self.ket_e1_idx.get(&pp.spectator) else {
                continue;
            };
            let Some(di) = self.core.d_idx(pp.p, pp.q, pp.j, hp.i, hp.j, hp.jh) else {
                continue;
            };
            let xv = x2[di];
            if xv == 0.0 {
                continue;
            }
            r1_adj[ki] += pref * pp.weight * wigner6j(big_h, pp.j as f64, kf, jv, jw, big_p) * xv;
        }
    }

    fn p2_x1_r1_adj_r1(&self, l2: &[f64], x1: &[f64], r1_adj: &mut [f64]) {
        let cs = self.core.hbar().cs;
        let k = self.k();
        let kf = k as f64;
        let jv = self.jv();
        let jw = self.jw();
        let lon = longitudinal(k, jv, jw);
        for (di, p) in self.bra.ea_sd.pairs.iter().enumerate() {
            let lv = l2[di];
            if lv == 0.0 {
                continue;
            }
            let ji = cs.orbs[p.i].j;
            let jp = p.jp as f64;
            let legs = pair_legs(cs, p.a, p.b, p.jp);
            let np = pair_leg_count(p.a, p.b);
            for &(pa, pb, wp) in &legs[..np] {
                let Some(si) = self.core.s_idx(pa, p.i) else {
                    continue;
                };
                let xv = x1[si];
                if xv == 0.0 {
                    continue;
                }
                let Some(&ki) = self.ket_e1_idx.get(&pb) else {
                    continue;
                };
                let (ja, jpb) = (cs.orbs[pa].j, cs.orbs[pb].j);
                let ang = -phase(kf + jpb - jw)
                    * phase(ja + jpb - jp)
                    * phase(jpb + ja + ji + jw)
                    * hat(jp)
                    * hat(kf)
                    * wigner6j(jpb, ja, jp, ji, jw, kf);
                r1_adj[ki] += lv * lon * wp * ang * xv;
            }
        }
    }

    fn term2a_ket(&self, l2: &[f64], x1: &[f64], r3_adj: &mut [f64]) {
        let h = self.core.hbar();
        let cs = h.cs;
        let k = self.k();
        let kf = k as f64;
        let hk = hat(kf);
        let jv = self.jv();
        let jw = self.jw();
        let comp = component_ea(k, jw, jv);
        let ph_k = phase(kf);
        let we = phase(jw - jv) * hat(jv) / hk;

        // t1: transpose of `H_{1,3}` on `p2_x1_r1_adj_r1(l2, x1)`.
        let nk1 = self.ket.ea_sd.singles.len();
        let mut adj_y12 = vec![0.0; self.ket.sd_dim()];
        self.p2_x1_r1_adj_r1(l2, x1, &mut adj_y12[..nk1]);
        let dr3_t1 = self.ket.h3.apply_12_from_3_ea_transpose(
            &self.ket.ea_sd.singles,
            &self.ket.ea_sd.pairs,
            &self.ket.t3_basis,
            &adj_y12,
        );
        for (dst, v) in r3_adj.iter_mut().zip(dr3_t1) {
            *dst += v;
        }

        let df_ov = self.core.build_df_ov(x1);
        for (row, st) in self.ket.t3_basis.states.iter().enumerate() {
            let p_tr = &self.ket.t3_basis.particles[st.p_idx];
            let hp = self.ket.t3_basis.hole_pairs[st.h_idx];
            let big_p = 0.5 * f64::from(p_tr.j2);
            let big_h = hp.jh as f64;
            let h_legs = pair_legs(cs, hp.i, hp.j, hp.jh);
            let nh = pair_leg_count(hp.i, hp.j);
            let mut acc = 0.0;
            for pp in &p_tr.peel {
                let jp = pp.j as f64;
                let jr = cs.orbs[pp.spectator].j;
                for &(ha, hs, wh) in &h_legs[..nh] {
                    let (jha, jhs) = (cs.orbs[ha].j, cs.orbs[hs].j);
                    // -phase(K) * t2
                    if let Some(&zv) = df_ov.get(&(ha, pp.spectator)) {
                        if let Some(&di) = self.bra_e2_idx.get(&(hs, pp.p, pp.q, pp.j)) {
                            let lv = l2[di];
                            if lv != 0.0 {
                                let ang =
                                    recouple_ov_3_to_2(jp, jr, big_p, jha, jhs, big_h, jw, jv, kf);
                                acc -= ph_k * comp * lv * pp.weight * wh * zv * ang * we;
                            }
                        }
                    }
                    // -t3b
                    for &ix in &cs.core_indices {
                        let jix = cs.orbs[ix].j;
                        if !triangle(jp, jha, jix) {
                            continue;
                        }
                        let v = h.ladders.oovv(pp.j, ha, ix, pp.p, pp.q) / pair_norm(ha, ix);
                        if v == 0.0 {
                            continue;
                        }
                        let j_in_lo = (jix - jr).abs().max((jv - jhs).abs()).round() as usize;
                        let j_in_hi = (jix + jr).min(jv + jhs).round() as usize;
                        let ea_v = -hat(jp) / hat(jix);
                        for j_in in j_in_lo..=j_in_hi {
                            let jinf = j_in as f64;
                            let rec_h = phase(big_p + jha + jhs + jv)
                                * hat(jinf)
                                * hat(big_h)
                                * wigner6j(big_p, jha, jinf, jhs, jv, big_h);
                            let rec_3 = phase(1.0 + jha + jinf - big_p)
                                * hat(big_p)
                                * hat(jix)
                                * wigner6j(jr, jp, big_p, jha, jinf, jix);
                            let pref = comp * pp.weight * wh * v * rec_h * rec_3 * ea_v;
                            for &ax in &cs.virt_indices {
                                let Some(si) = self.core.s_idx(ax, ix) else {
                                    continue;
                                };
                                let xv = x1[si];
                                if xv == 0.0 {
                                    continue;
                                }
                                let jax = cs.orbs[ax].j;
                                let jo_lo = (jax - jr)
                                    .abs()
                                    .max((jw - jhs).abs())
                                    .max((jinf - kf).abs())
                                    .round() as usize;
                                let jo_hi =
                                    (jax + jr).min(jw + jhs).min(jinf + kf).round() as usize;
                                for j_out in jo_lo..=jo_hi {
                                    if ax == pp.spectator && !j_out.is_multiple_of(2) {
                                        continue;
                                    }
                                    let (lo, hi, sgn_ar) = canon_pair(cs, pp.spectator, ax, j_out);
                                    let Some(&di) = self.bra_e2_idx.get(&(hs, lo, hi, j_out))
                                    else {
                                        continue;
                                    };
                                    let lv = l2[di];
                                    if lv == 0.0 {
                                        continue;
                                    }
                                    let jof = j_out as f64;
                                    let pw = if ax == pp.spectator {
                                        std::f64::consts::SQRT_2
                                    } else {
                                        sgn_ar
                                    };
                                    let sw = phase(jr + jax - jof + jr + jix - jinf);
                                    let cx = sw
                                        * lift(jax, jix, jr, jof, jinf, kf)
                                        * lift(jof, jinf, jhs, jw, jv, kf)
                                        * hk;
                                    acc -= pref * lv * xv * pw * cx;
                                }
                            }
                        }
                    }
                }
                // +t3a
                for &ax in &cs.virt_indices {
                    let jax = cs.orbs[ax].j;
                    if !triangle(jax, jr, big_h) || !triangle(jp, jax, jv) {
                        continue;
                    }
                    let v = h.ladders.oovv(hp.jh, hp.i, hp.j, pp.spectator, ax)
                        / pair_norm(pp.spectator, ax);
                    if v == 0.0 {
                        continue;
                    }
                    let ch6 = phase(jp + jv + jax)
                        * hat(big_p)
                        * hat(big_h)
                        * wigner6j(jp, jr, big_p, big_h, jv, jax);
                    for &ix in &cs.core_indices {
                        let Some(si) = self.core.s_idx(ax, ix) else {
                            continue;
                        };
                        let xv = x1[si];
                        if xv == 0.0 {
                            continue;
                        }
                        let Some(&di) = self.bra_e2_idx.get(&(ix, pp.p, pp.q, pp.j)) else {
                            continue;
                        };
                        let lv = l2[di];
                        if lv == 0.0 {
                            continue;
                        }
                        let jix = cs.orbs[ix].j;
                        let sw = phase(jp + jix - jw + jp + jax - jv);
                        let cx = sw * phase(jix - jax + kf) * lift(jix, jax, jp, jw, jv, kf) * hk;
                        acc += comp * lv * xv * pp.weight * v * ch6 * cx;
                    }
                }
            }
            r3_adj[row] += acc;
        }
    }

    fn term2b_ket(&self, l2: &[f64], x3: &[f64], r1_adj: &mut [f64]) {
        let h = self.core.hbar();
        let cs = h.cs;
        let k = self.k();
        let kf = k as f64;
        let jv = self.jv();
        let jw = self.jw();
        let lon = longitudinal(k, jv, jw);
        let mut y1 = vec![0.0; self.core.sd.basis.singles.len()];
        for (row, st) in self.core.t3_basis.states.iter().enumerate() {
            let xv = x3[row];
            if xv == 0.0 {
                continue;
            }
            let p_tr = &self.core.t3_basis.particles[st.p_idx];
            let h_tr = &self.core.t3_basis.holes[st.h_idx];
            let big_p = 0.5 * f64::from(p_tr.j2);
            let big_h = 0.5 * f64::from(h_tr.j2);
            for pp in &p_tr.peel {
                let jp = pp.j as f64;
                let jd = cs.orbs[pp.spectator].j;
                for hh in &h_tr.peel {
                    if hh.j == pp.j {
                        if let Some(si) = self.core.s_idx(pp.spectator, hh.spectator) {
                            let g = h.ladders.oovv(pp.j, hh.p, hh.q, pp.p, pp.q);
                            if g != 0.0 {
                                let jk = cs.orbs[hh.spectator].j;
                                let ang = phase(jp + jd - big_p + jp + jk - big_h)
                                    * lift(jd, jk, jp, big_p, big_h, kf);
                                y1[si] += xv * pp.weight * hh.weight * g * ang;
                            }
                        }
                    }
                    let Some(&di) = self.bra_e2_idx.get(&(hh.spectator, pp.p, pp.q, pp.j)) else {
                        continue;
                    };
                    let lv = l2[di];
                    if lv == 0.0 {
                        continue;
                    }
                    let jh = hh.j as f64;
                    let ji = cs.orbs[hh.spectator].j;
                    for (ki, &v_orb) in self.ket.ea_sd.singles.iter().enumerate() {
                        let g = h.ladders.oovv(hh.j, hh.p, hh.q, v_orb, pp.spectator)
                            / pair_norm(v_orb, pp.spectator);
                        if g == 0.0 {
                            continue;
                        }
                        let jc = cs.orbs[v_orb].j;
                        let c9 = phase(jh + ji - big_h)
                            * phase(kf + jc - jw)
                            * hat(big_p)
                            * hat(big_h)
                            * hat(kf)
                            * hat(jh)
                            * wigner9j(jp, jd, big_p, ji, jh, big_h, jw, jc, kf);
                        r1_adj[ki] += lon * lv * xv * pp.weight * hh.weight * g * c9;
                    }
                }
            }
        }
        self.p2_x1_r1_adj_r1(l2, &y1, r1_adj);
    }

    fn term4_ket(
        &self,
        l3: &[f64],
        x1: &[f64],
        x2: &[f64],
        x2_ph: &HashMap<PhKey, f64>,
        r3_adj: &mut [f64],
    ) {
        let h = self.core.hbar();
        let cs = h.cs;
        let k = self.k();
        let kf = k as f64;
        let hk = hat(kf);
        let par = self.parity();
        let jv = self.jv();
        let jw = self.jw();
        let comp = component_ea(k, jw, jv);

        // Disconnected `P_3(X_1 (H_{2,3} R_3) + X_2 (H_{1,3} R_3))` transposed w.r.t. `R_3`.
        let nk1 = self.ket.ea_sd.singles.len();
        let mut adj_r12 = vec![0.0; self.ket.sd_dim()];
        for (row, st) in self.bra.t3_basis.states.iter().enumerate() {
            let p_tr = &self.bra.t3_basis.particles[st.p_idx];
            let hp = self.bra.t3_basis.hole_pairs[st.h_idx];
            let lv = l3[row];
            self.p3_x1_r2_adj_r2_pair(p_tr, hp, lv, x1, &mut adj_r12[nk1..]);
            self.p3_x2_r1_adj_r1_pair(p_tr, hp, lv, x2, &mut adj_r12[..nk1]);
        }
        let dr3_d = self.ket.h3.apply_12_from_3_ea_transpose(
            &self.ket.ea_sd.singles,
            &self.ket.ea_sd.pairs,
            &self.ket.t3_basis,
            &adj_r12,
        );
        for (dst, v) in r3_adj.iter_mut().zip(dr3_d) {
            *dst += v;
        }

        // 0-body `dE_0`.
        if k == 0 && par == 0 && (jw - jv).abs() < 1e-12 {
            let mut de0 = 0.0;
            for (si, s) in self.core.sd.basis.singles.iter().enumerate() {
                de0 += hat(cs.orbs[s.i].j) * h.f(s.i, s.a) * x1[si];
            }
            for (di, d) in self.core.sd.basis.doubles.iter().enumerate() {
                if d.jp == d.jh {
                    de0 += hat(d.jp as f64) * h.ladders.oovv(d.jp, d.i, d.j, d.a, d.b) * x2[di];
                }
            }
            for (dst, &lv) in r3_adj.iter_mut().zip(l3) {
                *dst += de0 * lv;
            }
        }

        let (df_vv, df_hh) = self.core.build_df_1b(x1, x2);
        let dw_oo = self.core.build_dw_oooo(x1, x2);
        let dw_ph = self.core.build_dw_ph(x1, x2_ph);
        let (x_pph, x_phh) = self.build_x_pph_phh(x2);

        let mut bra_by_h: Vec<Vec<(usize, usize)>> =
            vec![Vec::new(); self.bra.t3_basis.hole_pairs.len()];
        let mut bra_by_p: Vec<Vec<(usize, usize)>> =
            vec![Vec::new(); self.bra.t3_basis.particles.len()];
        for (row, st) in self.bra.t3_basis.states.iter().enumerate() {
            if l3[row] != 0.0 {
                bra_by_h[st.h_idx].push((st.p_idx, row));
                bra_by_p[st.p_idx].push((st.h_idx, row));
            }
        }

        // Factorized `dW_vvvv` adjoint into `r3_adj` (zero `v^4` storage).
        let mut ket_by_h: Vec<Vec<(usize, usize)>> =
            vec![Vec::new(); self.ket.t3_basis.hole_pairs.len()];
        for (rk, st) in self.ket.t3_basis.states.iter().enumerate() {
            ket_by_h[st.h_idx].push((st.p_idx, rk));
        }
        for (h_idx, b_list) in bra_by_h.iter().enumerate() {
            if b_list.is_empty() || ket_by_h[h_idx].is_empty() {
                continue;
            }
            let hp = self.bra.t3_basis.hole_pairs[h_idx];
            let jh = hp.jh as f64;
            // Collect ket peels keyed by `(rc, jp_k) -> Vec<(rk, pk, c, d, wp_k)>`.
            let mut ket_peels: HashMap<(usize, usize), Vec<(usize, f64, usize, usize, f64)>> =
                HashMap::default();
            for &(pi_k, rk) in &ket_by_h[h_idx] {
                let p_k = &self.ket.t3_basis.particles[pi_k];
                let pk = 0.5 * f64::from(p_k.j2);
                for pp in &p_k.peel {
                    ket_peels
                        .entry((pp.spectator, pp.j))
                        .or_default()
                        .push((rk, pk, pp.p, pp.q, pp.weight));
                }
            }
            // Collect bra peels weighted by `l3[row]` keyed by `(rc, pb2, jp_b) -> (a, b) -> sum`.
            let mut bra_slices: HashMap<
                (usize, usize),
                HashMap<usize, HashMap<(usize, usize), f64>>,
            > = HashMap::default();
            for &(pi_b, row) in b_list {
                let lv = l3[row];
                let p_b = &self.bra.t3_basis.particles[pi_b];
                let pb2 = p_b.j2 as usize;
                for pp in &p_b.peel {
                    *bra_slices
                        .entry((pp.spectator, pp.j))
                        .or_default()
                        .entry(pb2)
                        .or_default()
                        .entry((pp.p, pp.q))
                        .or_insert(0.0) += lv * pp.weight;
                }
            }
            for ((rc, jp_b), by_pb) in &bra_slices {
                let jr = cs.orbs[*rc].j;
                let jp_bf = *jp_b as f64;
                let jp_k_lo = jp_b.abs_diff(k);
                let jp_k_hi = jp_b + k;
                for jp_k in jp_k_lo..=jp_k_hi {
                    let Some(k_list) = ket_peels.get(&(*rc, jp_k)) else {
                        continue;
                    };
                    let jp_kf = jp_k as f64;
                    for (&pb2, ab_map) in by_pb {
                        let pb = 0.5 * pb2 as f64;
                        let mut u_mp: HashMap<(usize, usize), f64> = HashMap::default();
                        let mut z_mn: HashMap<(usize, usize), f64> = HashMap::default();
                        for (&(a, b), &lv_ab) in ab_map {
                            let p_legs = pair_legs(cs, a, b, *jp_b);
                            let np = pair_leg_count(a, b);
                            for &(pa, pb_o, wleg) in &p_legs[..np] {
                                let (jpa, jpb_o) = (cs.orbs[pa].j, cs.orbs[pb_o].j);
                                for &m in &cs.core_indices {
                                    let Some(si) = self.core.s_idx(pa, m) else {
                                        continue;
                                    };
                                    let xv = x1[si];
                                    if xv == 0.0 {
                                        continue;
                                    }
                                    let w = -lv_ab
                                        * wleg
                                        * lift(jpa, cs.orbs[m].j, jpb_o, jp_bf, jp_kf, kf)
                                        * (hk * xv);
                                    if w != 0.0 {
                                        *u_mp.entry((m, pb_o)).or_insert(0.0) += w;
                                    }
                                }
                            }
                            for (im, &m) in cs.core_indices.iter().enumerate() {
                                for &n in &cs.core_indices[im..] {
                                    if m == n && !jp_k.is_multiple_of(2) {
                                        continue;
                                    }
                                    if let Some(di) = self.core.d_idx(a, b, *jp_b, m, n, jp_k) {
                                        let xv = x2[di];
                                        if xv != 0.0 {
                                            *z_mn.entry((m, n)).or_insert(0.0) += lv_ab * hk * xv;
                                        }
                                    }
                                }
                            }
                        }
                        if u_mp.is_empty() && z_mn.is_empty() {
                            continue;
                        }
                        let mut v_cd: HashMap<(usize, usize), f64> = HashMap::default();
                        for &(rk, pk, c, d, wpk) in k_list {
                            if !triangle(pb, pk, kf) {
                                continue;
                            }
                            let fac = comp
                                * lift(jp_bf, jp_kf, jr, pb, pk, kf)
                                * lift(pb, pk, jh, jw, jv, kf);
                            if fac == 0.0 {
                                continue;
                            }
                            let val = *v_cd.entry((c, d)).or_insert_with(|| {
                                let mut s = 0.0;
                                for (&(m, pb_o), &uv) in &u_mp {
                                    s += uv * g_ovvv(h, jp_k, m, pb_o, c, d);
                                }
                                for (&(m, n), &zv) in &z_mn {
                                    s += zv * h.ladders.oovv(jp_k, m, n, c, d);
                                }
                                s
                            });
                            if val != 0.0 {
                                r3_adj[rk] += wpk * fac * val;
                            }
                        }
                    }
                }
            }
        }

        // Accumulate `adj_k_pph`, `adj_k_phh`, `bra_vv_map`, and `bra_ph_map` for `dF_vv`/`dW_ph`.
        let mut adj_k_pph: HashMap<(usize, usize, usize, usize), f64> = HashMap::default();
        let mut adj_k_phh: HashMap<(usize, usize, usize, usize), f64> = HashMap::default();
        let mut bra_vv_map: HashMap<(usize, usize, usize, usize), HashMap<(usize, usize), f64>> =
            HashMap::default();
        let mut bra_ph_map: HashMap<
            (usize, usize, usize, usize, usize),
            HashMap<(usize, usize, usize), f64>,
        > = HashMap::default();
        for (row, st) in self.bra.t3_basis.states.iter().enumerate() {
            let lv = l3[row];
            if lv == 0.0 {
                continue;
            }
            let p_b = &self.bra.t3_basis.particles[st.p_idx];
            let hp_b = self.bra.t3_basis.hole_pairs[st.h_idx];
            let pb2 = p_b.j2 as usize;
            let pb = 0.5 * f64::from(p_b.j2);
            let hb = hp_b.jh as f64;
            let h_legs_b = pair_legs(cs, hp_b.i, hp_b.j, hp_b.jh);
            let nh_b = pair_leg_count(hp_b.i, hp_b.j);
            for pp_b in &p_b.peel {
                *bra_vv_map
                    .entry((st.h_idx, pp_b.p, pp_b.q, pp_b.j))
                    .or_default()
                    .entry((pb2, pp_b.spectator))
                    .or_insert(0.0) += lv * pp_b.weight;
                let jp = pp_b.j as f64;
                let jrb = cs.orbs[pp_b.spectator].j;
                let ph_b = phase(jp + jrb - pb) * hat(pb) * hat(hb);
                for &(hb1, hs_b, whb) in &h_legs_b[..nh_b] {
                    let (jhb, jhs) = (cs.orbs[hb1].j, cs.orbs[hs_b].j);
                    let j0_2_lo_ph = ((jp - jhs).abs() * 2.0).round() as usize;
                    let j0_2_hi_ph = ((jp + jhs) * 2.0).round() as usize;
                    let rb_lo = (jrb - jhb).abs().round() as usize;
                    let rb_hi = (jrb + jhb).round() as usize;
                    for j0_2 in (j0_2_lo_ph..=j0_2_hi_ph).step_by(2) {
                        let j0 = 0.5 * j0_2 as f64;
                        let base_b = lv * pp_b.weight * whb * ph_b * hat(j0);
                        for rb in rb_lo..=rb_hi {
                            if !triangle(j0, rb as f64, jw) {
                                continue;
                            }
                            let w9b = base_b
                                * hat(rb as f64)
                                * wigner9j(jrb, jp, pb, jhb, jhs, hb, rb as f64, j0, jw);
                            if w9b != 0.0 {
                                *bra_ph_map
                                    .entry((pp_b.p, pp_b.q, pp_b.j, hs_b, j0_2))
                                    .or_default()
                                    .entry((rb, pp_b.spectator, hb1))
                                    .or_insert(0.0) += w9b;
                            }
                        }
                    }
                    let jo2_lo = ((jp - jhb).abs() * 2.0).round() as usize;
                    let jo2_hi = ((jp + jhb) * 2.0).round() as usize;
                    let j0_lo = (jrb - jhs).abs().round() as usize;
                    let j0_hi = (jrb + jhs).round() as usize;
                    for j_out2 in (jo2_lo..=jo2_hi).step_by(2) {
                        let j_out = 0.5 * j_out2 as f64;
                        for &h_int in &cs.core_indices {
                            let Some(&xv) =
                                x_pph.get(&(pp_b.p, pp_b.q, pp_b.j, hb1, j_out2, h_int))
                            else {
                                continue;
                            };
                            let jhi = cs.orbs[h_int].j;
                            for j0 in j0_lo..=j0_hi {
                                let j0f = j0 as f64;
                                if triangle(j_out, j0f, jw) {
                                    let w9b = hat(pb)
                                        * hat(hb)
                                        * hat(j_out)
                                        * hat(j0f)
                                        * wigner9j(jp, jrb, pb, jhb, jhs, hb, j_out, j0f, jw);
                                    *adj_k_pph
                                        .entry((pp_b.spectator, hs_b, j0, h_int))
                                        .or_insert(0.0) += comp
                                        * lv
                                        * pp_b.weight
                                        * whb
                                        * w9b
                                        * lift(j_out, jhi, j0f, jw, jv, kf)
                                        * xv;
                                }
                            }
                        }
                    }
                }
                let jo2_lo = ((jrb - hb).abs() * 2.0).round() as usize;
                let jo2_hi = ((jrb + hb) * 2.0).round() as usize;
                for j_out2 in (jo2_lo..=jo2_hi).step_by(2) {
                    let j_out = 0.5 * j_out2 as f64;
                    if !triangle(jp, j_out, jw) {
                        continue;
                    }
                    for &e_int in &cs.virt_indices {
                        let Some(&xv) =
                            x_phh.get(&(pp_b.spectator, hp_b.i, hp_b.j, hp_b.jh, j_out2, e_int))
                        else {
                            continue;
                        };
                        let jei = cs.orbs[e_int].j;
                        let w6b = phase(jp + jrb + hb + jw)
                            * hat(pb)
                            * hat(j_out)
                            * wigner6j(jp, jrb, pb, hb, jw, j_out);
                        *adj_k_phh.entry((pp_b.p, pp_b.q, pp_b.j, e_int)).or_insert(0.0) += comp
                            * lv
                            * pp_b.weight
                            * w6b
                            * phase(jp + j_out - jw + jp + jei - jv)
                            * lift(j_out, jei, jp, jw, jv, kf)
                            * xv;
                    }
                }
            }
        }

        // Factorized `dW_ph` contraction on bra: `dw_bra_ph[(p,q,jp,hs,j0_2)][(rc, rc_k, hk1)]`.
        let mut dw_ph_by_bra: HashMap<(usize, usize, usize), Vec<(usize, usize, usize, f64)>> =
            HashMap::default();
        for (&(rb, rb_spec, hb1, rc, rc_k, hk1), &wpv) in &dw_ph {
            if wpv != 0.0 {
                dw_ph_by_bra.entry((rb, rb_spec, hb1)).or_default().push((rc, rc_k, hk1, wpv));
            }
        }
        let mut dw_bra_ph: HashMap<
            (usize, usize, usize, usize, usize),
            HashMap<(usize, usize, usize), f64>,
        > = HashMap::default();
        for (&key, bmap) in &bra_ph_map {
            let j0 = 0.5 * key.4 as f64;
            for (&(rb, rb_spec, hb1), &bv) in bmap {
                let Some(clist) = dw_ph_by_bra.get(&(rb, rb_spec, hb1)) else {
                    continue;
                };
                for &(rc, rc_k, hk1, wpv) in clist {
                    if rb.abs_diff(rc) > k || rb + rc < k || !triangle(j0, rc as f64, jv) {
                        continue;
                    }
                    let c = comp * bv * wpv * lift(rb as f64, rc as f64, j0, jw, jv, kf);
                    if c != 0.0 {
                        *dw_bra_ph.entry(key).or_default().entry((rc, rc_k, hk1)).or_insert(0.0) +=
                            c;
                    }
                }
            }
        }

        // Remaining ket-side contractions: `dF_vv`, `dW_oo`, `dF_hh`, `dW_ph`, `dW_3^{pp,h}`, `dW_3^{p,hh}`.
        for (rk, st) in self.ket.t3_basis.states.iter().enumerate() {
            let p_k = &self.ket.t3_basis.particles[st.p_idx];
            let hp_k = self.ket.t3_basis.hole_pairs[st.h_idx];
            let pk = 0.5 * f64::from(p_k.j2);
            let hk_j = hp_k.jh as f64;
            let mut acc = 0.0;

            for pp_k in &p_k.peel {
                let Some(bmap) = bra_vv_map.get(&(st.h_idx, pp_k.p, pp_k.q, pp_k.j)) else {
                    continue;
                };
                let jrk = cs.orbs[pp_k.spectator].j;
                let jpf = pp_k.j as f64;
                for (&(pb2, rb_spec), &bv) in bmap {
                    let pb = 0.5 * pb2 as f64;
                    if !triangle(pb, pk, kf) {
                        continue;
                    }
                    if let Some(&dv) = df_vv.get(&(rb_spec, pp_k.spectator)) {
                        let jrb = cs.orbs[rb_spec].j;
                        let l_pp = lift(pb, pk, hk_j, jw, jv, kf);
                        acc += comp
                            * bv
                            * pp_k.weight
                            * dv
                            * phase(jpf + jrb - pb + jpf + jrk - pk)
                            * lift(jrb, jrk, jpf, pb, pk, kf)
                            * l_pp;
                    }
                }
            }

            let h_legs_k = pair_legs(cs, hp_k.i, hp_k.j, hp_k.jh);
            let nh_k = pair_leg_count(hp_k.i, hp_k.j);
            for &(hi_b, row) in &bra_by_p[st.p_idx] {
                let lv = l3[row];
                let hp_b = self.bra.t3_basis.hole_pairs[hi_b];
                let hb = hp_b.jh as f64;
                if !triangle(hb, hk_j, kf) {
                    continue;
                }
                let l_hh = phase(pk + hb - jw + pk + hk_j - jv) * lift(hb, hk_j, pk, jw, jv, kf);
                if let Some(&dw) = dw_oo.get(&(hp_b.jh, hp_b.i, hp_b.j, hp_k.jh, hp_k.i, hp_k.j)) {
                    acc += comp * lv * dw * l_hh;
                }
                let h_legs_b = pair_legs(cs, hp_b.i, hp_b.j, hp_b.jh);
                let nh_b = pair_leg_count(hp_b.i, hp_b.j);
                for &(hb1, hs_b, whb) in &h_legs_b[..nh_b] {
                    for &(hk1, hs_k, whk) in &h_legs_k[..nh_k] {
                        if hs_b != hs_k {
                            continue;
                        }
                        if let Some(&dh) = df_hh.get(&(hk1, hb1)) {
                            let (jhb1, jhk1, jhs) =
                                (cs.orbs[hb1].j, cs.orbs[hk1].j, cs.orbs[hs_b].j);
                            acc -= comp
                                * lv
                                * whb
                                * whk
                                * dh
                                * phase(jhb1 - jhk1 + kf)
                                * lift(jhb1, jhk1, jhs, hb, hk_j, kf)
                                * l_hh;
                        }
                    }
                }
            }

            for pp_k in &p_k.peel {
                let jp = pp_k.j as f64;
                let jrk = cs.orbs[pp_k.spectator].j;
                let ph_k = phase(jp + jrk - pk) * hat(pk) * hat(hk_j);
                for &(hk1, hs_k, whk) in &h_legs_k[..nh_k] {
                    let (jhk, jhs) = (cs.orbs[hk1].j, cs.orbs[hs_k].j);
                    let j0_2_lo = ((jp - jhs).abs() * 2.0).round() as usize;
                    let j0_2_hi = ((jp + jhs) * 2.0).round() as usize;
                    let rc_lo = (jrk - jhk).abs().round() as usize;
                    let rc_hi = (jrk + jhk).round() as usize;
                    let base_k = pp_k.weight * whk * ph_k;
                    for j0_2 in (j0_2_lo..=j0_2_hi).step_by(2) {
                        let Some(kmap) = dw_bra_ph.get(&(pp_k.p, pp_k.q, pp_k.j, hs_k, j0_2))
                        else {
                            continue;
                        };
                        let j0 = 0.5 * j0_2 as f64;
                        let h_j0 = base_k * hat(j0);
                        for rc in rc_lo..=rc_hi {
                            let Some(&bv) = kmap.get(&(rc, pp_k.spectator, hk1)) else {
                                continue;
                            };
                            if !triangle(j0, rc as f64, jv) {
                                continue;
                            }
                            let w9k = h_j0
                                * hat(rc as f64)
                                * wigner9j(jrk, jp, pk, jhk, jhs, hk_j, rc as f64, j0, jv);
                            acc += w9k * bv;
                        }
                    }
                    // `k_pph` ket pull-back
                    for &h_int in &cs.core_indices {
                        let jhi = cs.orbs[h_int].j;
                        if !(cs.orbs[pp_k.p].l
                            + cs.orbs[pp_k.q].l
                            + cs.orbs[hk1].l
                            + cs.orbs[h_int].l)
                            .is_multiple_of(2)
                            || !triangle(jp, jhk, jhi)
                        {
                            continue;
                        }
                        let g = h.ladders.oovv(pp_k.j, h_int, hk1, pp_k.p, pp_k.q)
                            / pair_norm(h_int, hk1);
                        if g == 0.0 {
                            continue;
                        }
                        let gk = phase(jp + jhk - jhi + 1.0) * (hat(jp) / hat(jhi)) * g;
                        let j0_lo = (jrk - jhs).abs().round() as usize;
                        let j0_hi = (jrk + jhs).round() as usize;
                        for j0 in j0_lo..=j0_hi {
                            let Some(&ak) = adj_k_pph.get(&(pp_k.spectator, hs_k, j0, h_int))
                            else {
                                continue;
                            };
                            let j0f = j0 as f64;
                            if triangle(jhi, j0f, jv) {
                                let w9k = hat(pk)
                                    * hat(hk_j)
                                    * hat(jhi)
                                    * hat(j0f)
                                    * wigner9j(jp, jrk, pk, jhk, jhs, hk_j, jhi, j0f, jv);
                                acc += ak * pp_k.weight * whk * w9k * gk;
                            }
                        }
                    }
                }
                // `k_phh` ket pull-back
                for &e_int in &cs.virt_indices {
                    let Some(&ak) = adj_k_phh.get(&(pp_k.p, pp_k.q, pp_k.j, e_int)) else {
                        continue;
                    };
                    let jei = cs.orbs[e_int].j;
                    if !(cs.orbs[hp_k.i].l
                        + cs.orbs[hp_k.j].l
                        + cs.orbs[pp_k.spectator].l
                        + cs.orbs[e_int].l)
                        .is_multiple_of(2)
                        || !triangle(jrk, hk_j, jei)
                        || !triangle(jp, jei, jv)
                    {
                        continue;
                    }
                    let g = h.ladders.oovv(hp_k.jh, hp_k.i, hp_k.j, e_int, pp_k.spectator)
                        / pair_norm(e_int, pp_k.spectator);
                    if g == 0.0 {
                        continue;
                    }
                    let w6k = phase(jp + jrk + hk_j + jv)
                        * hat(pk)
                        * hat(jei)
                        * wigner6j(jp, jrk, pk, hk_j, jv, jei);
                    acc += ak * pp_k.weight * w6k * (hat(hk_j) / hat(jei)) * g;
                }
            }
            r3_adj[rk] += acc;
        }
    }

    fn term56_ket(
        &self,
        l3: &[f64],
        x2: &[f64],
        x2_ph: &HashMap<PhKey, f64>,
        x3: &[f64],
        r1_adj: &mut [f64],
        r2_adj: &mut [f64],
    ) {
        let h = self.core.hbar();
        let cs = h.cs;
        let k = self.k();
        let kf = k as f64;
        let hk = hat(kf);
        let jv = self.jv();
        let jw = self.jw();
        let comp = component_ea(k, jw, jv);
        let cv = comp_v(k, jw, jv);
        let lon = longitudinal(k, jv, jw);

        // Disconnected `P_3` pieces: T5_1, T5_2, T6a_0, T6b_0.
        let a12_x2 = self.core.sd.apply_1_from_2(x2);
        let mut adj_h12_r2 = vec![0.0; self.ket.ea_sd.singles.len()];
        for (row, st) in self.bra.t3_basis.states.iter().enumerate() {
            let p_tr = &self.bra.t3_basis.particles[st.p_idx];
            let hp = self.bra.t3_basis.hole_pairs[st.h_idx];
            let lv = l3[row];
            self.p3_x2_r1_adj_r1_pair(p_tr, hp, lv, x2, &mut adj_h12_r2);
            self.p3_x1_r2_adj_r2_pair(p_tr, hp, lv, &a12_x2, r2_adj);
        }
        let dr2_t51 = self.ket.ea_sd.apply_1_from_2_transpose(&adj_h12_r2);
        for (dst, v) in r2_adj.iter_mut().zip(dr2_t51) {
            *dst += v;
        }
        if !self.core.t3_basis.is_empty() {
            let n1 = self.core.sd.basis.singles.len();
            let a_sd_x3 =
                self.core.h3().apply_sd_from_3_core(&self.core.sd.basis, &self.core.t3_basis, x3);
            for (row, st) in self.bra.t3_basis.states.iter().enumerate() {
                let p_tr = &self.bra.t3_basis.particles[st.p_idx];
                let hp = self.bra.t3_basis.hole_pairs[st.h_idx];
                let lv = l3[row];
                self.p3_x2_r1_adj_r1_pair(p_tr, hp, lv, &a_sd_x3[n1..], r1_adj);
                self.p3_x1_r2_adj_r2_pair(p_tr, hp, lv, &a_sd_x3[..n1], r2_adj);
            }
        }

        // Combined `iv_tot` and `io_tot`.
        let (mut iv_tot, ivooo_x2) = self.core.build_i_intermediates_x2(x2, x2_ph);
        let mut io_tot: HashMap<IKey, f64> =
            ivooo_x2.into_iter().map(|(key, v)| (key, -v)).collect();
        self.add_iv_io_f_fwd(x2, &mut iv_tot, &mut io_tot);
        if !self.core.t3_basis.is_empty() {
            self.add_n_m_x3_fwd(x3, &mut iv_tot, &mut io_tot);
        }

        // Pull-back accumulators for `d_1p2p`, `d_1h`, `w_hole`, `w_hh`, `m_ph`.
        let mut adj_d_1p2p: HashMap<(usize, usize, usize, usize), f64> = HashMap::default();
        let mut adj_d_1h: HashMap<(usize, usize, usize, usize), f64> = HashMap::default();
        let mut adj_w_hole: HashMap<usize, f64> = HashMap::default();
        let mut adj_w_hh: HashMap<(usize, usize, usize, usize), f64> = HashMap::default();
        let mut adj_m_d: HashMap<MdKey, f64> = HashMap::default();

        let mut l3_by_p: Vec<Vec<(usize, f64)>> =
            vec![Vec::new(); self.bra.t3_basis.particles.len()];
        for (row, st) in self.bra.t3_basis.states.iter().enumerate() {
            if l3[row] != 0.0 {
                l3_by_p[st.p_idx].push((st.h_idx, l3[row]));
            }
        }

        for (row, st) in self.bra.t3_basis.states.iter().enumerate() {
            let lv = l3[row];
            if lv == 0.0 {
                continue;
            }
            let p_tr = &self.bra.t3_basis.particles[st.p_idx];
            let hp = self.bra.t3_basis.hole_pairs[st.h_idx];
            let big_p = 0.5 * f64::from(p_tr.j2);
            let big_h = hp.jh as f64;
            let h_legs = pair_legs(cs, hp.i, hp.j, hp.jh);
            let nh = pair_leg_count(hp.i, hp.j);

            for pp in &p_tr.peel {
                let jp = pp.j as f64;
                let jr = cs.orbs[pp.spectator].j;
                // `-comp * iv_tot * R_2` -> `r2_adj`
                for &(k_o, hs, wh) in &h_legs[..nh] {
                    let (jk, jhs) = (cs.orbs[k_o].j, cs.orbs[hs].j);
                    for &d in &cs.virt_indices {
                        let jd = cs.orbs[d].j;
                        let jkd_lo =
                            (jk - jd).abs().round().max((pp.j.abs_diff(k)) as f64) as usize;
                        let jkd_hi = (jk + jd).round().min((pp.j + k) as f64) as usize;
                        for jkd in jkd_lo..=jkd_hi {
                            let Some(&ivv) = iv_tot.get(&(pp.j, pp.p, pp.q, jkd, k_o, d)) else {
                                continue;
                            };
                            let jkdf = jkd as f64;
                            let jpin_lo = (jd - jr).abs().max((jv - jhs).abs()).round() as usize;
                            let jpin_hi = (jd + jr).min(jv + jhs).round() as usize;
                            for jp_in in jpin_lo..=jpin_hi {
                                if d == pp.spectator && !jp_in.is_multiple_of(2) {
                                    continue;
                                }
                                let (lo, hi, sgn) = canon_pair(cs, d, pp.spectator, jp_in);
                                let Some(&di) = self.ket_e2_idx.get(&(hs, lo, hi, jp_in)) else {
                                    continue;
                                };
                                let jpinf = jp_in as f64;
                                let jpk2_lo = ((jp - jk).abs() * 2.0).round() as usize;
                                let jpk2_hi = ((jp + jk) * 2.0).round() as usize;
                                let mut s_jpk = 0.0;
                                for jpk2 in (jpk2_lo..=jpk2_hi).step_by(2) {
                                    let jpk = 0.5 * jpk2 as f64;
                                    if !triangle(jpk, jd, kf) {
                                        continue;
                                    }
                                    let iv_pph = -phase(jp + jk + jd + kf)
                                        * hat(jkdf)
                                        * hat(jpk)
                                        * wigner6j(jp, jk, jpk, jd, kf, jkdf)
                                        * ivv;
                                    let jpr_lo = (jpk - jr)
                                        .abs()
                                        .max((jw - jhs).abs())
                                        .max((jpinf - kf).abs())
                                        .round()
                                        as usize;
                                    let jpr_hi =
                                        (jpk + jr).min(jw + jhs).min(jpinf + kf).round() as usize;
                                    for j_pr in jpr_lo..=jpr_hi {
                                        let jprf = j_pr as f64;
                                        let rec1 = phase(2.0 * jp + 3.0 * jk + jr + big_p - jpk)
                                            * hat(jpk)
                                            * hat(big_p)
                                            * wigner6j(jk, jp, jpk, jr, jprf, big_p);
                                        let rec2 = phase(big_p + jk + jhs + jw)
                                            * hat(jprf)
                                            * hat(big_h)
                                            * wigner6j(big_p, jk, jprf, jhs, jw, big_h);
                                        s_jpk += rec1
                                            * rec2
                                            * lift(jpk, jd, jr, jprf, jpinf, kf)
                                            * lift(jprf, jpinf, jhs, jw, jv, kf)
                                            * iv_pph;
                                    }
                                }
                                r2_adj[di] -= comp
                                    * lv
                                    * pp.weight
                                    * wh
                                    * (sgn / pair_norm(d, pp.spectator))
                                    * s_jpk;
                            }
                        }
                    }
                }
                // `-comp * io_tot * R_2` -> `r2_adj`
                for &l in &cs.core_indices {
                    let Some(&di) = self.ket_e2_idx.get(&(l, pp.p, pp.q, pp.j)) else {
                        continue;
                    };
                    let jl = cs.orbs[l].j;
                    let jcl_lo = (jr - jl).abs().round().max((hp.jh.abs_diff(k)) as f64) as usize;
                    let jcl_hi = (jr + jl).round().min((hp.jh + k) as f64) as usize;
                    let jch2_lo = ((jr - big_h).abs() * 2.0).round() as usize;
                    let jch2_hi = ((jr + big_h) * 2.0).round() as usize;
                    let mut s_jch = 0.0;
                    for jcl in jcl_lo..=jcl_hi {
                        let Some(&iov) = io_tot.get(&(hp.jh, hp.i, hp.j, jcl, pp.spectator, l))
                        else {
                            continue;
                        };
                        let jclf = jcl as f64;
                        for jch2 in (jch2_lo..=jch2_hi).step_by(2) {
                            let jch = 0.5 * jch2 as f64;
                            if !triangle(jch, jl, kf) || !triangle(jp, jch, jw) {
                                continue;
                            }
                            let io_phh = phase(jch - jl + big_h + jclf)
                                * hat(jclf)
                                * hat(jch)
                                * wigner6j(jl, jr, jclf, big_h, kf, jch)
                                * iov;
                            let rec = phase(jp + jr + big_h + jw)
                                * hat(big_p)
                                * hat(jch)
                                * wigner6j(jp, jr, big_p, big_h, jw, jch);
                            s_jch += rec
                                * phase(jp + jch - jw + jp + jl - jv)
                                * lift(jch, jl, jp, jw, jv, kf)
                                * io_phh;
                        }
                    }
                    r2_adj[di] -= comp * lv * pp.weight * s_jch;
                }
                // `-cv * D_1p2p * X_2`
                for &d in &cs.virt_indices {
                    let jd = cs.orbs[d].j;
                    let lo = (jd - jr).abs().max((big_h - kf).abs()).round() as usize;
                    let hi = (jd + jr).min(big_h + kf).round() as usize;
                    for jpx in lo..=hi {
                        if d == pp.spectator && !jpx.is_multiple_of(2) {
                            continue;
                        }
                        let (lo_o, hi_o, sgn) = canon_pair(cs, d, pp.spectator, jpx);
                        let Some(di) = self.core.d_idx(lo_o, hi_o, jpx, hp.i, hp.j, hp.jh) else {
                            continue;
                        };
                        let xv = x2[di];
                        if xv == 0.0 {
                            continue;
                        }
                        *adj_d_1p2p.entry((pp.j, pp.p, pp.q, d)).or_insert(0.0) -= cv
                            * lv
                            * pp.weight
                            * (sgn / pair_norm(d, pp.spectator))
                            * xv
                            * lift(jp, jd, jr, big_p, jpx as f64, jv)
                            * lift(big_p, jpx as f64, big_h, jw, kf, jv);
                    }
                }
                // `-cv * D_1h * X_2`
                for &(s, hx, wh_b) in &h_legs[..nh] {
                    let (js, jhx) = (cs.orbs[s].j, cs.orbs[hx].j);
                    for &n in &cs.core_indices {
                        let jn = cs.orbs[n].j;
                        let lo = (jn - jhx).abs().max((jp - kf).abs()).round() as usize;
                        let hi = (jn + jhx).min(jp + kf).round() as usize;
                        for jhx2 in lo..=hi {
                            if n == hx && !jhx2.is_multiple_of(2) {
                                continue;
                            }
                            let (lo_o, hi_o, sgn) = canon_pair(cs, n, hx, jhx2);
                            let Some(di) = self.core.d_idx(pp.p, pp.q, pp.j, lo_o, hi_o, jhx2)
                            else {
                                continue;
                            };
                            let xv = x2[di];
                            if xv == 0.0 {
                                continue;
                            }
                            let jrs_lo = (jr - js).abs().max((jn - jv).abs()).round() as usize;
                            let jrs_hi = (jr + js).min(jn + jv).round() as usize;
                            for jrs in jrs_lo..=jrs_hi {
                                let jrsf = jrs as f64;
                                let j2_lo = ((jrsf - jhx)
                                    .abs()
                                    .max((jr - big_h).abs())
                                    .max((jp - jw).abs())
                                    .max((jhx2 as f64 - jv).abs())
                                    * 2.0)
                                    .round() as usize;
                                let j2_hi = ((jrsf + jhx)
                                    .min(jr + big_h)
                                    .min(jp + jw)
                                    .min(jhx2 as f64 + jv)
                                    * 2.0)
                                    .round() as usize;
                                let mut s_t = 0.0;
                                for j_rsh2 in (j2_lo..=j2_hi).step_by(2) {
                                    let j_rsh = 0.5 * j_rsh2 as f64;
                                    let rec_h = phase(jr + js + jhx + j_rsh)
                                        * hat(jrsf)
                                        * hat(big_h)
                                        * wigner6j(jr, js, jrsf, jhx, j_rsh, big_h);
                                    let rec_p = phase(jp + jr + big_h + jw)
                                        * hat(big_p)
                                        * hat(j_rsh)
                                        * wigner6j(jp, jr, big_p, big_h, jw, j_rsh);
                                    let me = phase(jp + j_rsh - jw + jp + jhx2 as f64 - kf)
                                        * lift(jrsf, jn, jhx, j_rsh, jhx2 as f64, jv)
                                        * lift(j_rsh, jhx2 as f64, jp, jw, kf, jv);
                                    s_t += rec_h * rec_p * me;
                                }
                                if s_t != 0.0 {
                                    *adj_d_1h.entry((jrs, pp.spectator, s, n)).or_insert(0.0) -= cv
                                        * lv
                                        * pp.weight
                                        * wh_b
                                        * (sgn / pair_norm(n, hx))
                                        * xv
                                        * s_t;
                                }
                            }
                        }
                    }
                }
                // Kernel C bra-side into `adj_m_d`
                if !self.core.t3_basis.is_empty() {
                    let j0_lo = (jp - big_h).abs().max((jr - jw).abs()).round() as usize;
                    let j0_hi = (jp + big_h).min(jr + jw).round() as usize;
                    for j0 in j0_lo..=j0_hi {
                        let j0f = j0 as f64;
                        let c3 = -phase(jw + big_p + big_h)
                            * hat(j0f)
                            * hat(big_p)
                            * wigner6j(jp, jr, big_p, jw, big_h, j0f);
                        let c = -lon * lv * pp.weight * c3;
                        if c != 0.0 {
                            *adj_m_d
                                .entry((j0, pp.p, pp.q, pp.j, hp.i, hp.j, hp.jh, pp.spectator))
                                .or_insert(0.0) += c;
                        }
                    }
                }
            }
        }

        // Kernels A, B -> `adj_w_hole`, `adj_w_hh`, and Kernel C -> `adj_m_ph`.
        let mut adj_m_ph: HashMap<(usize, usize, usize, usize), f64> = HashMap::default();
        if !self.core.t3_basis.is_empty() {
            for (row, st) in self.core.t3_basis.states.iter().enumerate() {
                let xv = x3[row];
                if xv == 0.0 {
                    continue;
                }
                let p_tr = &self.core.t3_basis.particles[st.p_idx];
                let h_tr = &self.core.t3_basis.holes[st.h_idx];
                let px = 0.5 * f64::from(p_tr.j2);
                let hx = 0.5 * f64::from(h_tr.j2);
                for &(hi_b, lv) in &l3_by_p[st.p_idx] {
                    let hp = self.bra.t3_basis.hole_pairs[hi_b];
                    let big_h = hp.jh as f64;
                    let h_legs = pair_legs(cs, hp.i, hp.j, hp.jh);
                    let nh = pair_leg_count(hp.i, hp.j);
                    for hh in &h_tr.peel {
                        if (hh.p, hh.q, hh.j) == (hp.i, hp.j, hp.jh) {
                            *adj_w_hole.entry(hh.spectator).or_insert(0.0) += lon
                                * lv
                                * xv
                                * phase(px + big_h + jw)
                                * hat(hx)
                                * hat(kf)
                                * wigner6j(px, big_h, jw, jv, kf, hx)
                                * hh.weight;
                        }
                        let jhs = cs.orbs[hh.spectator].j;
                        for &(l_out, hs_b, wh_b) in &h_legs[..nh] {
                            if hs_b != hh.spectator {
                                continue;
                            }
                            let jl = cs.orbs[l_out].j;
                            let c1 = phase(px + hx + jv + jw)
                                * hat(kf)
                                * hat(big_h)
                                * wigner6j(px, hx, kf, jv, jw, big_h);
                            let c2 = phase(2.0 * hh.j as f64 + 3.0 * jhs + jv + jl - hx)
                                * hat(hx)
                                * wigner6j(jhs, hh.j as f64, hx, jv, big_h, jl);
                            *adj_w_hh.entry((hh.j, hh.p, hh.q, l_out)).or_insert(0.0) +=
                                lon * lv * xv * hh.weight * wh_b * c1 * c2;
                        }
                    }
                }
                if !adj_m_d.is_empty() {
                    for pp in &p_tr.peel {
                        let jpc = cs.orbs[pp.spectator].j;
                        for hh in &h_tr.peel {
                            let jha = cs.orbs[hh.spectator].j;
                            let j0_lo = pp.j.abs_diff(hh.j);
                            let j0_hi = pp.j + hh.j;
                            let kp_lo0 = (jpc - jha).abs().round() as usize;
                            let kp_hi0 = (jpc + jha).round() as usize;
                            for j0 in j0_lo..=j0_hi {
                                let j0f = j0 as f64;
                                let kp_lo = kp_lo0.max(j0.abs_diff(k));
                                let kp_hi = kp_hi0.min(j0 + k);
                                for &d in &cs.virt_indices {
                                    let Some(&am) =
                                        adj_m_d.get(&(j0, pp.p, pp.q, pp.j, hh.p, hh.q, hh.j, d))
                                    else {
                                        continue;
                                    };
                                    let jd = cs.orbs[d].j;
                                    if !triangle(j0f, jd, jw) {
                                        continue;
                                    }
                                    for kph in kp_lo..=kp_hi {
                                        if !triangle(kph as f64, jv, jd) {
                                            continue;
                                        }
                                        let w9 = hat(px)
                                            * hat(hx)
                                            * hat(j0f)
                                            * hat(kph as f64)
                                            * wigner9j(
                                                pp.j as f64,
                                                jpc,
                                                px,
                                                hh.j as f64,
                                                jha,
                                                hx,
                                                j0f,
                                                kph as f64,
                                                kf,
                                            );
                                        let c = am
                                            * xv
                                            * pp.weight
                                            * hh.weight
                                            * hk
                                            * wigner6j(j0f, kph as f64, kf, jv, jw, jd)
                                            * w9;
                                        if c != 0.0 {
                                            *adj_m_ph
                                                .entry((kph, d, pp.spectator, hh.spectator))
                                                .or_insert(0.0) += c;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Pull back `adj_d_1p2p`, `adj_d_1h`, `adj_w_hole`, `adj_w_hh`, `adj_m_ph` into `r1_adj, r2_adj`.
        let mut adj_m_p: HashMap<(usize, usize, usize, usize), f64> = HashMap::default();
        let mut adj_m_h: HashMap<(usize, usize, usize, usize), f64> = HashMap::default();
        let mut adj_r2_ph: HashMap<(usize, usize, usize, usize), f64> = HashMap::default();

        for (&(jab, a_lo, b_hi, d), &av) in &adj_d_1p2p {
            let jd = cs.orbs[d].j;
            let p_legs = pair_legs(cs, a_lo, b_hi, jab);
            let np = pair_leg_count(a_lo, b_hi);
            for &(a_out, r, wp) in &p_legs[..np] {
                let (ja, jr) = (cs.orbs[a_out].j, cs.orbs[r].j);
                let lo = (ja - jd).abs().max((jr - jv).abs()).round() as usize;
                let hi = (ja + jd).min(jr + jv).round() as usize;
                for kk in lo..=hi {
                    let c6 = -phase(2.0 * jr + 2.0 * ja + jd + jv - jab as f64)
                        * hat(kk as f64)
                        * hat(jab as f64)
                        * hat(jv)
                        * wigner6j(jr, ja, jab as f64, jd, jv, kk as f64);
                    if c6 != 0.0 {
                        *adj_m_p.entry((kk, r, a_out, d)).or_insert(0.0) += av * wp * c6;
                    }
                }
            }
        }
        for (&(jrs, r, s, n), &av) in &adj_d_1h {
            let (jr, js, jn) = (cs.orbs[r].j, cs.orbs[s].j, cs.orbs[n].j);
            let lo = (js - jn).abs().max((jr - jv).abs()).round() as usize;
            let hi = (js + jn).min(jr + jv).round() as usize;
            for kk in lo..=hi {
                let c6 = phase(jr + js + jn + jv)
                    * phase(js + jn - kk as f64)
                    * hat(kk as f64)
                    * hat(jrs as f64)
                    * hat(jv)
                    * wigner6j(jr, js, jrs as f64, jn, jv, kk as f64);
                if c6 != 0.0 {
                    *adj_m_h.entry((kk, r, s, n)).or_insert(0.0) += av * c6;
                }
            }
        }
        // Direct `d_1h` contribution to `r2_adj`
        for (di, p) in self.ket.ea_sd.pairs.iter().enumerate() {
            let js = cs.orbs[p.i].j;
            let mut acc = 0.0;
            for &n in &cs.core_indices {
                let jn = cs.orbs[n].j;
                for &r in &cs.virt_indices {
                    let g = g_ovvv(h, p.jp, n, r, p.a, p.b);
                    if g == 0.0 {
                        continue;
                    }
                    let jr = cs.orbs[r].j;
                    let lo = (jr - js).abs().max((jn - jv).abs()).round() as usize;
                    let hi = (jr + js).min(jn + jv).round() as usize;
                    for jrs in lo..=hi {
                        if let Some(&av) = adj_d_1h.get(&(jrs, r, p.i, n)) {
                            let c6 = -phase(jr + js + jrs as f64)
                                * hat(p.jp as f64)
                                * hat(jrs as f64)
                                * hat(jv)
                                * wigner6j(jn, jr, p.jp as f64, js, jv, jrs as f64);
                            acc += av * g * c6;
                        }
                    }
                }
            }
            r2_adj[di] += acc;
        }
        // `adj_m_p` -> `adj_r2_ph`
        for (&(kk, r, a_out, d), &av) in &adj_m_p {
            let (ja, jd) = (cs.orbs[a_out].j, cs.orbs[d].j);
            let par_ad = (cs.orbs[a_out].l + cs.orbs[d].l) % 2;
            for &e in &cs.virt_indices {
                let je = cs.orbs[e].j;
                let pned = pair_norm(e, d);
                for &m in &cs.core_indices {
                    let jm = cs.orbs[m].j;
                    if (cs.orbs[e].l + cs.orbs[m].l) % 2 != par_ad || !triangle(je, jm, kk as f64) {
                        continue;
                    }
                    let lo = (jm - ja).abs().max((je - jd).abs()).round() as usize;
                    let hi = (jm + ja).min(je + jd).round() as usize;
                    let mut vp = 0.0;
                    for jv2 in lo..=hi {
                        if e == d && !jv2.is_multiple_of(2) {
                            continue;
                        }
                        let g =
                            -phase(ja + jm - jv2 as f64) * g_ovvv(h, jv2, m, a_out, e, d) / pned;
                        if g != 0.0 {
                            vp += ((2 * jv2 + 1) as f64)
                                * wigner6j(ja, jm, jv2 as f64, je, jd, kk as f64)
                                * g;
                        }
                    }
                    if vp != 0.0 {
                        *adj_r2_ph.entry((kk, r, e, m)).or_insert(0.0) += av * vp;
                    }
                }
            }
        }
        // `adj_m_h` -> `adj_r2_ph`
        for (&(kk, r, s, n), &av) in &adj_m_h {
            let (js, jn) = (cs.orbs[s].j, cs.orbs[n].j);
            let par_sn = (cs.orbs[s].l + cs.orbs[n].l) % 2;
            for &e in &cs.virt_indices {
                let je = cs.orbs[e].j;
                for &m in &cs.core_indices {
                    let jm = cs.orbs[m].j;
                    if (cs.orbs[e].l + cs.orbs[m].l) % 2 != par_sn || !triangle(je, jm, kk as f64) {
                        continue;
                    }
                    let lo = (jn - jm).abs().max((je - js).abs()).round() as usize;
                    let hi = (jn + jm).min(je + js).round() as usize;
                    let pnnm = pair_norm(n, m);
                    let mut vp = 0.0;
                    for jv2 in lo..=hi {
                        if n == m && !jv2.is_multiple_of(2) {
                            continue;
                        }
                        let g = g_hhvo(h, jv2, n, m, e, s) / pnnm;
                        if g != 0.0 {
                            vp += ((2 * jv2 + 1) as f64)
                                * wigner6j(jn, jm, jv2 as f64, je, js, kk as f64)
                                * g;
                        }
                    }
                    if vp != 0.0 {
                        *adj_r2_ph.entry((kk, r, e, m)).or_insert(0.0) += av * vp;
                    }
                }
            }
        }
        // `adj_w_hole` -> `r1_adj`, `r2_adj`
        for (&l, &av) in &adj_w_hole {
            if cs.orbs[l].kappa != self.ket.ea_sd.kappa {
                continue;
            }
            for (ki, &v) in self.ket.ea_sd.singles.iter().enumerate() {
                r1_adj[ki] += av * h.f(l, v);
            }
            for (di, p) in self.ket.ea_sd.pairs.iter().enumerate() {
                let g = h.ladders.oovv(p.jp, l, p.i, p.a, p.b) / pair_norm(l, p.i);
                if g != 0.0 {
                    r2_adj[di] -=
                        av * g * phase(p.jp as f64 + cs.orbs[p.i].j - jv) * hat(p.jp as f64)
                            / hat(jv);
                }
            }
        }
        // `adj_w_hh` -> `r1_adj`, `r2_adj`
        for (&(jhc, ic, jc, l_out), &av) in &adj_w_hh {
            let hjh = hat(jhc as f64);
            for (ki, &v) in self.ket.ea_sd.singles.iter().enumerate() {
                r1_adj[ki] += av * hjh * g_hhvo(h, jhc, ic, jc, v, l_out);
            }
            for (ia, &a) in cs.virt_indices.iter().enumerate() {
                for &b in &cs.virt_indices[ia..] {
                    let Some(&di) = self.ket_e2_idx.get(&(l_out, a, b, jhc)) else {
                        continue;
                    };
                    let g = h.ladders.oovv(jhc, ic, jc, a, b);
                    if g != 0.0 {
                        r2_adj[di] += av * g * phase(jhc as f64 - cs.orbs[l_out].j - jv) * hat(jv);
                    }
                }
            }
        }
        // `adj_m_ph` -> `r1_adj` and `adj_r2_ph`
        let par_v = usize::from(self.ket.t3_basis.parity);
        for (&(kph, d_out, pc, ha), &av) in &adj_m_ph {
            let kphf = kph as f64;
            let (jd, jpc, jha) = (cs.orbs[d_out].j, cs.orbs[pc].j, cs.orbs[ha].j);
            let par_pch = (cs.orbs[pc].l + cs.orbs[ha].l) % 2;
            // `r1` part
            if triangle(kphf, jv, jd)
                && triangle(jpc, jha, kphf)
                && (cs.orbs[pc].l + cs.orbs[ha].l + cs.orbs[d_out].l + par_v).is_multiple_of(2)
            {
                for (ki, &v) in self.ket.ea_sd.singles.iter().enumerate() {
                    let lo = (jpc - jv).abs().max((jha - jd).abs()).round() as usize;
                    let hi = (jpc + jv).min(jha + jd).round() as usize;
                    let pnpv = pair_norm(pc, v);
                    let mut acc = 0.0;
                    for jpv in lo..=hi {
                        if pc == v && !jpv.is_multiple_of(2) {
                            continue;
                        }
                        let g = g_ovvv(h, jpv, ha, d_out, pc, v) / pnpv;
                        if g != 0.0 {
                            acc += g
                                * phase(jha + jd + jpv as f64)
                                * ((2 * jpv + 1) as f64)
                                * hat(kphf)
                                * wigner6j(jpc, jv, jpv as f64, jd, jha, kphf);
                        }
                    }
                    r1_adj[ki] += av * acc;
                }
            }
            // `r2_ph` part: `(kph, a=d_out, c=pc, l=ha)` -> `(kph, a, d, i_r)`
            for &d in &cs.virt_indices {
                let jd_r = cs.orbs[d].j;
                let pncd = pair_norm(pc, d);
                for &i_r in &cs.core_indices {
                    if (cs.orbs[i_r].l + cs.orbs[d].l) % 2 != par_pch {
                        continue;
                    }
                    let ji = cs.orbs[i_r].j;
                    if !triangle(jd_r, ji, kphf) {
                        continue;
                    }
                    let lo = (ji - jha).abs().max((jpc - jd_r).abs()).round() as usize;
                    let hi = (ji + jha).min(jpc + jd_r).round() as usize;
                    let pnil = pair_norm(i_r, ha);
                    let mut vp = 0.0;
                    for jv2 in lo..=hi {
                        if (i_r == ha || pc == d) && !jv2.is_multiple_of(2) {
                            continue;
                        }
                        let g = h.ladders.oovv(jv2, i_r, ha, pc, d) / (pnil * pncd);
                        if g != 0.0 {
                            vp += ((2 * jv2 + 1) as f64)
                                * (-phase(ji + jd_r + kphf))
                                * wigner6j(ji, jha, jv2 as f64, jpc, jd_r, kphf)
                                * g;
                        }
                    }
                    if vp != 0.0 {
                        *adj_r2_ph.entry((kph, d_out, d, i_r)).or_insert(0.0) +=
                            av * vp * phase(jd + jv + kphf) * hat(jv);
                    }
                }
            }
        }
        // Pull `adj_r2_ph` back into `r2_adj`.
        for (di, p) in self.ket.ea_sd.pairs.iter().enumerate() {
            let jm = cs.orbs[p.i].j;
            let jp_r = p.jp as f64;
            let legs = pair_legs(cs, p.a, p.b, p.jp);
            let np = pair_leg_count(p.a, p.b);
            let mut acc = 0.0;
            for &(r, e, wr) in &legs[..np] {
                let (jr, je) = (cs.orbs[r].j, cs.orbs[e].j);
                let lo = (je - jm).abs().max((jr - jv).abs()).round() as usize;
                let hi = (je + jm).min(jr + jv).round() as usize;
                for kk in lo..=hi {
                    if let Some(&av) = adj_r2_ph.get(&(kk, r, e, p.i)) {
                        let c6 = phase(jr + je + jm + jv)
                            * hat(jp_r)
                            * hat(kk as f64)
                            * wigner6j(jr, je, jp_r, jm, jv, kk as f64);
                        acc += av * wr * c6;
                    }
                }
            }
            r2_adj[di] += acc;
        }
    }

    /// Evaluate `⟨L_0 | (H̄ - E_0) Q_EA(Q_3^inact R_0)⟩` for an inactive scalar `(0+)` core
    /// triple vector `q3` (used by `EaSdtElectric::miracle_scalar` when `!active.is_full_core`).
    pub(super) fn eval_q3_core_inact(
        &self,
        left: &[f64],
        right: &[f64],
        q3_basis: &super::basis::CoreT3Basis,
        q3: &[f64],
    ) -> f64 {
        if q3_basis.is_empty() || q3.iter().all(|&v| v == 0.0) {
            return 0.0;
        }
        let h = self.core.hbar();
        let cs = h.cs;
        let n_b1 = self.bra.ea_sd.singles.len();
        let n_b_sd = self.bra.sd_dim();
        let n_k1 = self.ket.ea_sd.singles.len();
        let n_k_sd = self.ket.sd_dim();
        let (l_sd, l3) = left.split_at(n_b_sd);
        let l2 = &l_sd[n_b1..];
        let (r_sd, _r3) = right.split_at(n_k_sd);
        let (r1, r2) = r_sd.split_at(n_k1);
        let jv = self.jv();
        let jw = self.jw();
        let lon = longitudinal(0, jv, jw);
        let mut tot = 0.0;

        let prof = super::sdt_prof();
        let tq0 = prof.then(std::time::Instant::now);
        let j2_u8 = |orb: usize| (2.0 * cs.orbs[orb].j).round() as u8;
        let jv2 = (2.0 * jv).round() as u8;
        let jw2 = (2.0 * jw).round() as u8;
        let n_s_core = self.core.sd.basis.singles.len();
        // Term 2b: `L_2` with `(q3, R_1)` at `K = 0` (`lon = 1.0`, `big_p == big_h`).
        // Unfiltered because it couples to full `l2` and full `y1`.
        let eval_t2b_chunk =
            |(mut t_acc, mut y1_loc, mut w9_cache): (f64, Vec<f64>, FastMap<u64, f64>),
             (row, st): (usize, &super::basis::CoreT3State)| {
                let xv = q3[row];
                if xv == 0.0 {
                    return (t_acc, y1_loc, w9_cache);
                }
                let p_tr = &q3_basis.particles[st.p_idx];
                let h_tr = &q3_basis.holes[st.h_idx];
                let big_p = 0.5 * f64::from(p_tr.j2);
                let big_h = 0.5 * f64::from(h_tr.j2);
                for pp in &p_tr.peel {
                    let jp = pp.j as f64;
                    let jd = cs.orbs[pp.spectator].j;
                    let jd2 = j2_u8(pp.spectator);
                    for hh in &h_tr.peel {
                        if hh.j == pp.j {
                            if let Some(si) = self.core.s_idx(pp.spectator, hh.spectator) {
                                let g = h.ladders.oovv(pp.j, hh.p, hh.q, pp.p, pp.q);
                                if g != 0.0 {
                                    let jk = cs.orbs[hh.spectator].j;
                                    let ang = phase(jp + jd - big_p + jp + jk - big_h)
                                        * lift(jd, jk, jp, big_p, big_h, 0.0);
                                    y1_loc[si] += xv * pp.weight * hh.weight * g * ang;
                                }
                            }
                        }
                        if let Some(&di) = self.bra_e2_idx.get(&(hh.spectator, pp.p, pp.q, pp.j)) {
                            let lv = l2[di];
                            if lv != 0.0 {
                                let jh = hh.j as f64;
                                let ji = cs.orbs[hh.spectator].j;
                                let ji2 = j2_u8(hh.spectator);
                                let ph_h = phase(jh + ji - big_h);
                                for (ki, &v_orb) in self.ket.ea_sd.singles.iter().enumerate() {
                                    let rv = r1[ki];
                                    if rv == 0.0 {
                                        continue;
                                    }
                                    let g = h.ladders.oovv(hh.j, hh.p, hh.q, v_orb, pp.spectator)
                                        / pair_norm(v_orb, pp.spectator);
                                    if g == 0.0 {
                                        continue;
                                    }
                                    let jc = cs.orbs[v_orb].j;
                                    let key = u64::from_le_bytes([
                                        pp.j as u8,
                                        jd2,
                                        p_tr.j2 as u8,
                                        ji2,
                                        hh.j as u8,
                                        h_tr.j2 as u8,
                                        jw2,
                                        j2_u8(v_orb),
                                    ]);
                                    let c9 = *w9_cache.entry(key).or_insert_with(|| {
                                        ph_h * phase(jc - jw)
                                            * hat(big_p)
                                            * hat(big_h)
                                            * hat(jh)
                                            * wigner9j(jp, jd, big_p, ji, jh, big_h, jw, jc, 0.0)
                                    });
                                    t_acc += lon * lv * xv * rv * pp.weight * hh.weight * g * c9;
                                }
                            }
                        }
                    }
                }
                (t_acc, y1_loc, w9_cache)
            };
        #[cfg(not(target_arch = "wasm32"))]
        let (t2b_tot, y1) = {
            let (t_sum, y_sum, _) = q3_basis
                .states
                .par_iter()
                .enumerate()
                .fold(|| (0.0, vec![0.0; n_s_core], FastMap::default()), eval_t2b_chunk)
                .reduce(
                    || (0.0, vec![0.0; n_s_core], FastMap::default()),
                    |(t1, mut y1, c1), (t2, y2, _)| {
                        for (a, b) in y1.iter_mut().zip(y2) {
                            *a += b;
                        }
                        (t1 + t2, y1, c1)
                    },
                );
            (t_sum, y_sum)
        };
        #[cfg(target_arch = "wasm32")]
        let (t2b_tot, y1, _) = q3_basis
            .states
            .iter()
            .enumerate()
            .fold((0.0, vec![0.0; n_s_core], FastMap::default()), eval_t2b_chunk);
        tot += t2b_tot;
        let mut p2_out = vec![0.0; l2.len()];
        self.p2_x1_r1_fwd(&y1, r1, &mut p2_out);
        tot += solver::dot(l2, &p2_out);
        let tq_t2b = prof.then(std::time::Instant::now);

        if self.bra.t3_basis.is_empty() {
            return tot;
        }

        // Build tautological `bra` orbital/pair masks directly from `self.bra.t3_basis`.
        let n_orbs = cs.orbs.len();
        let mut bra_virt = vec![false; n_orbs];
        let mut bra_p_pairs: FastMap<(usize, usize, usize), ()> = FastMap::default();
        for p_tr in self.bra.t3_basis.particles.iter() {
            for &o in &p_tr.shells {
                bra_virt[o] = true;
            }
            for pp in &p_tr.peel {
                bra_p_pairs.insert((pp.p, pp.q, pp.j), ());
            }
        }
        let mut bra_core = vec![false; n_orbs];
        let mut bra_hole_pairs: FastMap<(usize, usize, usize), ()> = FastMap::default();
        for hp in &self.bra.t3_basis.hole_pairs {
            bra_core[hp.i] = true;
            bra_core[hp.j] = true;
            bra_hole_pairs.insert((hp.i, hp.j, hp.jh), ());
        }
        let p_act_cnt: Vec<u8> = q3_basis
            .particles
            .iter()
            .map(|t| t.shells.iter().filter(|&&o| bra_virt[o]).count() as u8)
            .collect();
        let h_act_cnt: Vec<u8> = q3_basis
            .holes
            .iter()
            .map(|t| t.shells.iter().filter(|&&o| bra_core[o]).count() as u8)
            .collect();

        // `A_{SD,3} q3` for disconnected `P_3(y2, R_1) + P_3(y1, R_2)` (Term 6a_0, 6b_0).
        // `y2` is ONLY consumed by `p3_x2_r1_fwd` over `bra_p_pairs x bra_hole_pairs`, and
        // `a_sd_q3[..n1_c]` is identical to `y1` from Term 2b above.
        let a_sd_q3 = self.core.h3().apply_sd_from_3_core_filtered(
            &self.core.sd.basis,
            q3_basis,
            q3,
            false,
            |d| {
                bra_p_pairs.contains_key(&(d.a, d.b, d.jp))
                    && bra_hole_pairs.contains_key(&(d.i, d.j, d.jh))
            },
            |st| {
                (p_act_cnt[st.p_idx] >= 1 && h_act_cnt[st.h_idx] >= 2)
                    || (p_act_cnt[st.p_idx] >= 2 && h_act_cnt[st.h_idx] >= 1)
            },
        );
        let n1_c = self.core.sd.basis.singles.len();
        let y2 = &a_sd_q3[n1_c..];
        let tq_asd3 = prof.then(std::time::Instant::now);

        let mut out3 = vec![0.0; l3.len()];
        self.p3_x2_r1_fwd(y2, r1, &mut out3);
        self.p3_x1_r2_fwd(&y1, r2, &mut out3);

        // Connected `Term 6a/6b` (`N/M(q3)` on `R_2` + Kernels `A, B, C` on `q3`) at `K = 0`.
        // Note: NEVER filter `c` in `iv_tot` or `kh` in `io_tot` (queried over full spaces by `ket_e2_idx`).
        let build_ivio_chunk =
            |(mut iv_loc, mut io_loc, mut w6_cache): (
                FastMap<IKey, f64>,
                FastMap<IKey, f64>,
                FastMap<u64, f64>,
            ),
             (row, st): (usize, &super::basis::CoreT3State)| {
                let xv = q3[row];
                if xv == 0.0 {
                    return (iv_loc, io_loc, w6_cache);
                }
                let pa = p_act_cnt[st.p_idx];
                let ha = h_act_cnt[st.h_idx];
                let do_iv = pa >= 2 && ha >= 1;
                let do_io = pa >= 1 && ha >= 2;
                if !do_iv && !do_io {
                    return (iv_loc, io_loc, w6_cache);
                }
                let p_tr = &q3_basis.particles[st.p_idx];
                let h_tr = &q3_basis.holes[st.h_idx];
                let big_p = 0.5 * f64::from(p_tr.j2);
                let big_h = 0.5 * f64::from(h_tr.j2);
                let h_ph = hat(big_p) * hat(big_h);
                for pp in &p_tr.peel {
                    let want_iv_p = do_iv && bra_p_pairs.contains_key(&(pp.p, pp.q, pp.j));
                    let want_io_p = do_io && bra_virt[pp.spectator];
                    if !want_iv_p && !want_io_p {
                        continue;
                    }
                    let jp = pp.j as f64;
                    let jd = cs.orbs[pp.spectator].j;
                    let jd2 = j2_u8(pp.spectator);
                    for hh in &h_tr.peel {
                        let jh = hh.j as f64;
                        let ji = cs.orbs[hh.spectator].j;
                        let ji2 = j2_u8(hh.spectator);
                        let wpwh = xv * pp.weight * hh.weight;
                        if want_iv_p && bra_core[hh.spectator] && triangle(jd, big_h, jp) {
                            let k0 = u64::from_le_bytes([
                                pp.j as u8,
                                jd2,
                                p_tr.j2 as u8,
                                h_tr.j2 as u8,
                                0,
                                pp.j as u8,
                                0,
                                0,
                            ]);
                            let w6_0 = *w6_cache
                                .entry(k0)
                                .or_insert_with(|| wigner6j(jp, jd, big_p, big_h, 0.0, jp));
                            let base_ang = -h_ph * hat(jh) * hat(jp) * w6_0;
                            for &c in &cs.virt_indices {
                                let jc = cs.orbs[c].j;
                                if !triangle(jh, jd, jc) || !triangle(ji, jc, jp) {
                                    continue;
                                }
                                let v = h.ladders.oovv(hh.j, hh.p, hh.q, c, pp.spectator)
                                    / pair_norm(c, pp.spectator);
                                if v == 0.0 {
                                    continue;
                                }
                                let k1 = u64::from_le_bytes([
                                    j2_u8(c),
                                    jd2,
                                    hh.j as u8,
                                    h_tr.j2 as u8,
                                    ji2,
                                    pp.j as u8,
                                    1,
                                    0,
                                ]);
                                let w6_1 = *w6_cache
                                    .entry(k1)
                                    .or_insert_with(|| wigner6j(jc, jd, jh, big_h, ji, jp));
                                let ang = phase(big_h + jc + jp + jh) * base_ang * w6_1;
                                *iv_loc
                                    .entry((pp.j, pp.p, pp.q, pp.j, hh.spectator, c))
                                    .or_insert(0.0) += wpwh * v * ang;
                            }
                        }
                        if want_io_p
                            && bra_hole_pairs.contains_key(&(hh.p, hh.q, hh.j))
                            && triangle(ji, big_p, jh)
                        {
                            let k0 = u64::from_le_bytes([
                                hh.j as u8,
                                ji2,
                                h_tr.j2 as u8,
                                p_tr.j2 as u8,
                                0,
                                hh.j as u8,
                                0,
                                0,
                            ]);
                            let w6_0 = *w6_cache
                                .entry(k0)
                                .or_insert_with(|| wigner6j(jh, ji, big_h, big_p, 0.0, jh));
                            let base_ang = -phase(big_p + big_h)
                                * phase(jh + jh)
                                * h_ph
                                * hat(jp)
                                * hat(jh)
                                * w6_0;
                            for &kh in &cs.core_indices {
                                let jkh = cs.orbs[kh].j;
                                if !triangle(jp, ji, jkh) || !triangle(jd, jkh, jh) {
                                    continue;
                                }
                                let v = h.ladders.oovv(pp.j, kh, hh.spectator, pp.p, pp.q)
                                    / pair_norm(kh, hh.spectator);
                                if v == 0.0 {
                                    continue;
                                }
                                let k1 = u64::from_le_bytes([
                                    j2_u8(kh),
                                    ji2,
                                    pp.j as u8,
                                    p_tr.j2 as u8,
                                    jd2,
                                    hh.j as u8,
                                    1,
                                    0,
                                ]);
                                let w6_1 = *w6_cache
                                    .entry(k1)
                                    .or_insert_with(|| wigner6j(jkh, ji, jp, big_p, jd, jh));
                                let ang = phase(big_p + jkh + jh + jp) * base_ang * w6_1;
                                *io_loc
                                    .entry((hh.j, hh.p, hh.q, hh.j, pp.spectator, kh))
                                    .or_insert(0.0) += wpwh * v * ang;
                            }
                        }
                    }
                }
                (iv_loc, io_loc, w6_cache)
            };
        #[cfg(not(target_arch = "wasm32"))]
        let (iv_tot, io_tot): (FastMap<IKey, f64>, FastMap<IKey, f64>) = q3_basis
            .states
            .par_iter()
            .enumerate()
            .fold(|| (FastMap::default(), FastMap::default(), FastMap::default()), build_ivio_chunk)
            .map(|(a, b, _)| (a, b))
            .reduce(
                || (FastMap::default(), FastMap::default()),
                |(mut iv1, mut io1), (iv2, io2)| {
                    for (k, v) in iv2 {
                        *iv1.entry(k).or_insert(0.0) += v;
                    }
                    for (k, v) in io2 {
                        *io1.entry(k).or_insert(0.0) += v;
                    }
                    (iv1, io1)
                },
            );
        #[cfg(target_arch = "wasm32")]
        let (iv_tot, io_tot): (FastMap<IKey, f64>, FastMap<IKey, f64>) = {
            let (a, b, _) = q3_basis.states.iter().enumerate().fold(
                (FastMap::default(), FastMap::default(), FastMap::default()),
                build_ivio_chunk,
            );
            (a, b)
        };
        let tq_ivio = prof.then(std::time::Instant::now);

        let mut iv_by_pqk: FastMap<(usize, usize, usize, usize), Vec<(usize, f64)>> =
            FastMap::default();
        for (&(jp, p, q, _jp2, k_o, d), &ivv) in &iv_tot {
            if ivv != 0.0 {
                iv_by_pqk.entry((jp, p, q, k_o)).or_default().push((d, ivv));
            }
        }
        drop(iv_tot);

        let comp = component_ea(0, jw, jv);
        let r2_ph = self.build_r2_ph(r2);
        let (w_hole, w_hh, m_ph) = self.build_kernels_r(r1, r2, &r2_ph);
        let mut m_ph_by_j0_rh: FastMap<(usize, usize, usize), Vec<(usize, f64)>> =
            FastMap::default();
        for (&(j0, d, r_orb, h_orb), &mv) in &m_ph {
            if mv != 0.0 && bra_virt[d] {
                m_ph_by_j0_rh.entry((j0, r_orb, h_orb)).or_default().push((d, mv));
            }
        }
        let m_d: FastMap<MdKey, f64> = if m_ph_by_j0_rh.is_empty() {
            FastMap::default()
        } else {
            let build_md_chunk =
                |(mut md_loc, mut w9_cache, mut w6_cache): (
                    FastMap<MdKey, f64>,
                    FastMap<u64, f64>,
                    FastMap<u64, f64>,
                ),
                 (row, st): (usize, &super::basis::CoreT3State)| {
                    let xv = q3[row];
                    if xv == 0.0 || p_act_cnt[st.p_idx] < 2 || h_act_cnt[st.h_idx] < 2 {
                        return (md_loc, w9_cache, w6_cache);
                    }
                    let p_tr = &q3_basis.particles[st.p_idx];
                    let h_tr = &q3_basis.holes[st.h_idx];
                    let px = 0.5 * f64::from(p_tr.j2);
                    let hx = 0.5 * f64::from(h_tr.j2);
                    let h_px_hx = hat(px) * hat(hx);
                    for pp in &p_tr.peel {
                        if !bra_p_pairs.contains_key(&(pp.p, pp.q, pp.j)) {
                            continue;
                        }
                        let jpc = cs.orbs[pp.spectator].j;
                        let jpc2 = j2_u8(pp.spectator);
                        for hh in &h_tr.peel {
                            if !bra_hole_pairs.contains_key(&(hh.p, hh.q, hh.j)) {
                                continue;
                            }
                            let jha = cs.orbs[hh.spectator].j;
                            let jha2 = j2_u8(hh.spectator);
                            let j0_lo = pp.j.abs_diff(hh.j).max((jpc - jha).abs().round() as usize);
                            let j0_hi = (pp.j + hh.j).min((jpc + jha).round() as usize);
                            for j0 in j0_lo..=j0_hi {
                                let Some(d_list) =
                                    m_ph_by_j0_rh.get(&(j0, pp.spectator, hh.spectator))
                                else {
                                    continue;
                                };
                                let j0f = j0 as f64;
                                let k9 = u64::from_le_bytes([
                                    pp.j as u8,
                                    jpc2,
                                    p_tr.j2 as u8,
                                    hh.j as u8,
                                    jha2,
                                    h_tr.j2 as u8,
                                    j0 as u8,
                                    0,
                                ]);
                                let w9 = *w9_cache.entry(k9).or_insert_with(|| {
                                    h_px_hx
                                        * hat(j0f)
                                        * hat(j0f)
                                        * wigner9j(
                                            pp.j as f64,
                                            jpc,
                                            px,
                                            hh.j as f64,
                                            jha,
                                            hx,
                                            j0f,
                                            j0f,
                                            0.0,
                                        )
                                });
                                if w9 == 0.0 {
                                    continue;
                                }
                                let xph = xv * pp.weight * hh.weight * w9;
                                for &(d, mv) in d_list {
                                    let jd = cs.orbs[d].j;
                                    if triangle(j0f, jd, jw) && triangle(j0f, jv, jd) {
                                        let k6 = u64::from_le_bytes([
                                            j0 as u8,
                                            jv2,
                                            jw2,
                                            j2_u8(d),
                                            0,
                                            0,
                                            0,
                                            0,
                                        ]);
                                        let w6 = *w6_cache
                                            .entry(k6)
                                            .or_insert_with(|| wigner6j(j0f, j0f, 0.0, jv, jw, jd));
                                        *md_loc
                                            .entry((j0, pp.p, pp.q, pp.j, hh.p, hh.q, hh.j, d))
                                            .or_insert(0.0) += xph * mv * w6;
                                    }
                                }
                            }
                        }
                    }
                    (md_loc, w9_cache, w6_cache)
                };
            #[cfg(not(target_arch = "wasm32"))]
            {
                q3_basis
                    .states
                    .par_iter()
                    .enumerate()
                    .fold(
                        || (FastMap::default(), FastMap::default(), FastMap::default()),
                        build_md_chunk,
                    )
                    .map(|(m, _, _)| m)
                    .reduce(FastMap::default, |mut a, b| {
                        for (k, v) in b {
                            *a.entry(k).or_insert(0.0) += v;
                        }
                        a
                    })
            }
            #[cfg(target_arch = "wasm32")]
            {
                q3_basis
                    .states
                    .iter()
                    .enumerate()
                    .fold(
                        (FastMap::default(), FastMap::default(), FastMap::default()),
                        build_md_chunk,
                    )
                    .0
            }
        };
        let q3_p_map: FastMap<([usize; 3], i32, u32), usize> = q3_basis
            .particles
            .iter()
            .enumerate()
            .map(|(i, p)| ((p.shells, p.j2, p.mult), i))
            .collect();
        let bra_p_to_q3_p: Vec<Option<usize>> = self
            .bra
            .t3_basis
            .particles
            .iter()
            .map(|p| q3_p_map.get(&(p.shells, p.j2, p.mult)).copied())
            .collect();
        let mut q3_by_p: Vec<Vec<(usize, f64)>> = vec![Vec::new(); q3_basis.particles.len()];
        for (row, st) in q3_basis.states.iter().enumerate() {
            if q3[row] != 0.0 {
                q3_by_p[st.p_idx].push((st.h_idx, q3[row]));
            }
        }
        let tq_md = prof.then(std::time::Instant::now);
        let eval_bra_row = |st: &super::basis::Ea3p2hState| -> f64 {
            let p_tr = &self.bra.t3_basis.particles[st.p_idx];
            let hp = self.bra.t3_basis.hole_pairs[st.h_idx];
            let big_p = 0.5 * f64::from(p_tr.j2);
            let big_h = hp.jh as f64;
            let h_legs = pair_legs(cs, hp.i, hp.j, hp.jh);
            let nh = pair_leg_count(hp.i, hp.j);
            let mut acc = 0.0;
            for pp in &p_tr.peel {
                let jp = pp.j as f64;
                let jr = cs.orbs[pp.spectator].j;
                for &(k_o, hs, wh) in &h_legs[..nh] {
                    let Some(iv_list) = iv_by_pqk.get(&(pp.j, pp.p, pp.q, k_o)) else {
                        continue;
                    };
                    let (jk, jhs) = (cs.orbs[k_o].j, cs.orbs[hs].j);
                    for &(d, ivv) in iv_list {
                        let jd = cs.orbs[d].j;
                        if !triangle(jp, jk, jd) {
                            continue;
                        }
                        let jpin_lo = (jd - jr).abs().max((jv - jhs).abs()).round() as usize;
                        let jpin_hi = (jd + jr).min(jv + jhs).round() as usize;
                        // `K = 0` delta: `triangle(jpk, jd, 0.0)` => `jpk == jd`.
                        let jpk = jd;
                        let iv_pph = -phase(jp + jk + jd)
                            * hat(jp)
                            * hat(jpk)
                            * wigner6j(jp, jk, jpk, jd, 0.0, jp)
                            * ivv;
                        for jp_in in jpin_lo..=jpin_hi {
                            if d == pp.spectator && !jp_in.is_multiple_of(2) {
                                continue;
                            }
                            let (lo, hi, sgn) = canon_pair(cs, d, pp.spectator, jp_in);
                            let Some(&di) = self.ket_e2_idx.get(&(hs, lo, hi, jp_in)) else {
                                continue;
                            };
                            let rv = r2[di];
                            if rv == 0.0 {
                                continue;
                            }
                            // `K = 0` delta: `lift(jpk, jd, jr, j_pr, jp_in, 0.0)` => `j_pr == jp_in`.
                            let jprf = jp_in as f64;
                            if !triangle(jpk, jr, jprf) || !triangle(jprf, jhs, jw) {
                                continue;
                            }
                            let jpinf = jp_in as f64;
                            let rec1 = phase(2.0 * jp + 3.0 * jk + jr + big_p - jpk)
                                * hat(jpk)
                                * hat(big_p)
                                * wigner6j(jk, jp, jpk, jr, jprf, big_p);
                            let rec2 = phase(big_p + jk + jhs + jw)
                                * hat(jprf)
                                * hat(big_h)
                                * wigner6j(big_p, jk, jprf, jhs, jw, big_h);
                            let s_jpk = rec1
                                * rec2
                                * lift(jpk, jd, jr, jprf, jpinf, 0.0)
                                * lift(jprf, jpinf, jhs, jw, jv, 0.0)
                                * iv_pph;
                            acc -= comp
                                * pp.weight
                                * wh
                                * (sgn / pair_norm(d, pp.spectator))
                                * rv
                                * s_jpk;
                        }
                    }
                }
                for &l in &cs.core_indices {
                    let Some(&di) = self.ket_e2_idx.get(&(l, pp.p, pp.q, pp.j)) else {
                        continue;
                    };
                    let rv = r2[di];
                    if rv == 0.0 {
                        continue;
                    }
                    let Some(&iov) = io_tot.get(&(hp.jh, hp.i, hp.j, hp.jh, pp.spectator, l))
                    else {
                        continue;
                    };
                    let jl = cs.orbs[l].j;
                    // `K = 0` delta: `triangle(jch, jl, 0.0)` => `jch == jl`.
                    let jch = jl;
                    let s_jch = if triangle(jr, big_h, jch) && triangle(jp, jch, jw) {
                        let io_phh = phase(jch - jl + 2.0 * big_h)
                            * hat(big_h)
                            * hat(jch)
                            * wigner6j(jl, jr, big_h, big_h, 0.0, jch)
                            * iov;
                        let rec = phase(jp + jr + big_h + jw)
                            * hat(big_p)
                            * hat(jch)
                            * wigner6j(jp, jr, big_p, big_h, jw, jch);
                        rec * phase(jp + jch - jw + jp + jl - jv)
                            * lift(jch, jl, jp, jw, jv, 0.0)
                            * io_phh
                    } else {
                        0.0
                    };
                    acc -= comp * pp.weight * rv * s_jch;
                }
                if !m_d.is_empty() {
                    let j0_lo = (jp - big_h).abs().max((jr - jw).abs()).round() as usize;
                    let j0_hi = (jp + big_h).min(jr + jw).round() as usize;
                    for j0 in j0_lo..=j0_hi {
                        if let Some(&mdv) =
                            m_d.get(&(j0, pp.p, pp.q, pp.j, hp.i, hp.j, hp.jh, pp.spectator))
                        {
                            let j0f = j0 as f64;
                            let c3 = -phase(jw + big_p + big_h)
                                * hat(j0f)
                                * hat(big_p)
                                * wigner6j(jp, jr, big_p, jw, big_h, j0f);
                            acc -= lon * pp.weight * mdv * c3;
                        }
                    }
                }
            }
            if let Some(q3_pi) = bra_p_to_q3_p[st.p_idx] {
                for &(hi, xv) in &q3_by_p[q3_pi] {
                    let h_tr = &q3_basis.holes[hi];
                    let hx = 0.5 * f64::from(h_tr.j2);
                    for hh in &h_tr.peel {
                        if (hh.p, hh.q, hh.j) == (hp.i, hp.j, hp.jh) {
                            if let Some(&wv) = w_hole.get(&hh.spectator) {
                                acc += lon
                                    * phase(big_p + big_h + jw)
                                    * hat(hx)
                                    * wigner6j(big_p, big_h, jw, jv, 0.0, hx)
                                    * xv
                                    * hh.weight
                                    * wv;
                            }
                        }
                        let jhs = cs.orbs[hh.spectator].j;
                        for &(l_out, hs_b, wh_b) in &h_legs[..nh] {
                            if hs_b != hh.spectator {
                                continue;
                            }
                            if let Some(&wv) = w_hh.get(&(hh.j, hh.p, hh.q, l_out)) {
                                let jl = cs.orbs[l_out].j;
                                let c1 = phase(big_p + hx + jv + jw)
                                    * hat(big_h)
                                    * wigner6j(big_p, hx, 0.0, jv, jw, big_h);
                                let c2 = phase(2.0 * hh.j as f64 + 3.0 * jhs + jv + jl - hx)
                                    * hat(hx)
                                    * wigner6j(jhs, hh.j as f64, hx, jv, big_h, jl);
                                acc += lon * xv * hh.weight * wh_b * wv * c1 * c2;
                            }
                        }
                    }
                }
            }
            acc
        };
        #[cfg(not(target_arch = "wasm32"))]
        out3.par_iter_mut()
            .zip(self.bra.t3_basis.states.par_iter())
            .for_each(|(dst, st)| *dst += eval_bra_row(st));
        #[cfg(target_arch = "wasm32")]
        for (dst, st) in out3.iter_mut().zip(self.bra.t3_basis.states.iter()) {
            *dst += eval_bra_row(st);
        }
        if let (Some(t0), Some(t2b), Some(tasd), Some(tiv), Some(tmd)) =
            (tq0, tq_t2b, tq_asd3, tq_ivio, tq_md)
        {
            eprintln!(
                "[sdt-prof] eval_q3 q3_len={} t2b={:.1} asd3={:.1} iv_io={:.1} md={:.1} bra_loop={:.1}",
                q3_basis.len(),
                t2b.duration_since(t0).as_secs_f64() * 1e3,
                tasd.duration_since(t2b).as_secs_f64() * 1e3,
                tiv.duration_since(tasd).as_secs_f64() * 1e3,
                tmd.duration_since(tiv).as_secs_f64() * 1e3,
                tmd.elapsed().as_secs_f64() * 1e3,
            );
        }
        tot + solver::dot(l3, &out3)
    }

    // -----------------------------------------------------------------------
    // `P_3(X_1 R_2)` and `P_3(X_2 R_1)` (active `bra.t3_basis` & inactive `Q_3`)
    // -----------------------------------------------------------------------

    fn p3_x1_r2_elem(&self, p_idx: usize, hp: HolePair, x1: &[f64], r2: &[f64]) -> f64 {
        let cs = self.core.hbar().cs;
        let k = self.k();
        let kf = k as f64;
        let jv = self.jv();
        let jw = self.jw();
        let lon = longitudinal(k, jv, jw);
        let p_tr = &self.bra.t3_basis.particles[p_idx];
        let big_p = 0.5 * f64::from(p_tr.j2);
        let big_h = hp.jh as f64;
        let h_legs = pair_legs(cs, hp.i, hp.j, hp.jh);
        let nh = pair_leg_count(hp.i, hp.j);
        let pref = lon * phase(kf + jv - jw) * hat(big_p) * hat(big_h) * hat(jv) * hat(kf);
        let mut acc = 0.0;
        for pp in &p_tr.peel {
            let jr = cs.orbs[pp.spectator].j;
            for &(ha, hs, wh) in &h_legs[..nh] {
                let Some(si) = self.core.s_idx(pp.spectator, ha) else {
                    continue;
                };
                let xv = x1[si];
                if xv == 0.0 {
                    continue;
                }
                let Some(&di) = self.ket_e2_idx.get(&(hs, pp.p, pp.q, pp.j)) else {
                    continue;
                };
                let rv = r2[di];
                if rv == 0.0 {
                    continue;
                }
                let (jha, jhs) = (cs.orbs[ha].j, cs.orbs[hs].j);
                let w9 = wigner9j(pp.j as f64, jr, big_p, jhs, jha, big_h, jv, kf, jw);
                acc += pref * pp.weight * wh * xv * rv * phase(jha + jhs - big_h) * w9;
            }
        }
        acc
    }

    fn p3_x1_r2_fwd_flat(&self, x1: &[f64], r2: &[f64], bra_flat: &BraPeelFlat, p3: &mut [f64]) {
        if self.bra.t3_basis.is_empty() {
            return;
        }
        let h = self.core.hbar();
        let cs = h.cs;
        let nv = cs.virt_indices.len();
        let nc = cs.core_indices.len();
        let n_p_pairs = bra_flat.p_pairs.len();
        let n_h_ang = bra_flat.h_ang_list.len();
        let k = self.k();
        let kf = k as f64;
        let jv = self.jv();
        let jw = self.jw();
        let lon = longitudinal(k, jv, jw);
        let pref_base = lon * phase(kf + jv - jw) * hat(jv) * hat(kf);

        let mut x1_mat = vec![0.0_f64; nv * nc];
        for (si, s) in self.core.sd.basis.singles.iter().enumerate() {
            let xv = x1[si];
            if xv != 0.0 {
                x1_mat[h.pos[s.a] * nc + h.pos[s.i]] = xv;
            }
        }
        let mut r2_flat = vec![0.0_f64; n_p_pairs * nc];
        for (pp_id, &(p, q, jp)) in bra_flat.p_pairs.iter().enumerate() {
            let base = pp_id * nc;
            for (hs_pos, &hs) in cs.core_indices.iter().enumerate() {
                if let Some(&di) = self.ket_e2_idx.get(&(hs, p, q, jp)) {
                    r2_flat[base + hs_pos] = r2[di];
                }
            }
        }
        let mut w9_table = vec![0.0_f64; bra_flat.p_ang_list.len() * n_h_ang];
        for (pa_id, &(p_j2, jp_i, jrb2)) in bra_flat.p_ang_list.iter().enumerate() {
            let big_p = 0.5 * f64::from(p_j2);
            let jp = jp_i as f64;
            let jr = 0.5 * f64::from(jrb2);
            let base = pa_id * n_h_ang;
            for (ha_id, &(hp_jh, jha2, jhs2)) in bra_flat.h_ang_list.iter().enumerate() {
                let big_h = hp_jh as f64;
                let jha = 0.5 * f64::from(jha2);
                let jhs = 0.5 * f64::from(jhs2);
                w9_table[base + ha_id] = pref_base
                    * hat(big_p)
                    * hat(big_h)
                    * phase(jha + jhs - big_h)
                    * wigner9j(jp, jr, big_p, jhs, jha, big_h, jv, kf, jw);
            }
        }
        let eval_row = |st: &super::basis::Ea3p2hState| -> f64 {
            let p_peels = &bra_flat.p_peels[st.p_idx];
            let h_legs = &bra_flat.h_legs[st.h_idx];
            let mut acc = 0.0;
            for &(pp_id, r_pos, p_ang_id, _, wp) in p_peels {
                let xr_base = r_pos as usize * nc;
                let r2_base = pp_id as usize * nc;
                let w9_base = p_ang_id as usize * n_h_ang;
                for &(ha_pos, hs_pos, ha_id, wh) in h_legs {
                    let xv = x1_mat[xr_base + ha_pos as usize];
                    if xv == 0.0 {
                        continue;
                    }
                    let rv = r2_flat[r2_base + hs_pos as usize];
                    if rv != 0.0 {
                        acc += wp * wh * xv * rv * w9_table[w9_base + ha_id as usize];
                    }
                }
            }
            acc
        };
        #[cfg(not(target_arch = "wasm32"))]
        self.bra.t3_basis.states.par_iter().zip(p3.par_iter_mut()).for_each(|(st, dst)| {
            *dst += eval_row(st);
        });
        #[cfg(target_arch = "wasm32")]
        for (st, dst) in self.bra.t3_basis.states.iter().zip(p3.iter_mut()) {
            *dst += eval_row(st);
        }
    }

    pub(super) fn p3_x1_r2_fwd(&self, x1: &[f64], r2: &[f64], p3: &mut [f64]) {
        for (row, st) in self.bra.t3_basis.states.iter().enumerate() {
            let hp = self.bra.t3_basis.hole_pairs[st.h_idx];
            p3[row] += self.p3_x1_r2_elem(st.p_idx, hp, x1, r2);
        }
    }

    fn p3_x1_r2_adj_pair(
        &self,
        p_tr: &Triple,
        hp: HolePair,
        adj_v: f64,
        r2: &[f64],
        x1_adj: &mut [f64],
    ) {
        if adj_v == 0.0 {
            return;
        }
        let cs = self.core.hbar().cs;
        let k = self.k();
        let kf = k as f64;
        let jv = self.jv();
        let jw = self.jw();
        let lon = longitudinal(k, jv, jw);
        let big_p = 0.5 * f64::from(p_tr.j2);
        let big_h = hp.jh as f64;
        let h_legs = pair_legs(cs, hp.i, hp.j, hp.jh);
        let nh = pair_leg_count(hp.i, hp.j);
        let pref = adj_v * lon * phase(kf + jv - jw) * hat(big_p) * hat(big_h) * hat(jv) * hat(kf);
        for pp in &p_tr.peel {
            let jr = cs.orbs[pp.spectator].j;
            for &(ha, hs, wh) in &h_legs[..nh] {
                let Some(si) = self.core.s_idx(pp.spectator, ha) else {
                    continue;
                };
                let Some(&di) = self.ket_e2_idx.get(&(hs, pp.p, pp.q, pp.j)) else {
                    continue;
                };
                let rv = r2[di];
                if rv == 0.0 {
                    continue;
                }
                let (jha, jhs) = (cs.orbs[ha].j, cs.orbs[hs].j);
                let w9 = wigner9j(pp.j as f64, jr, big_p, jhs, jha, big_h, jv, kf, jw);
                x1_adj[si] += pref * pp.weight * wh * rv * phase(jha + jhs - big_h) * w9;
            }
        }
    }

    fn p3_x1_r2_adj_x1(&self, adj_p3: &[f64], r2: &[f64], x1_adj: &mut [f64]) {
        for (row, st) in self.bra.t3_basis.states.iter().enumerate() {
            let p_tr = &self.bra.t3_basis.particles[st.p_idx];
            let hp = self.bra.t3_basis.hole_pairs[st.h_idx];
            self.p3_x1_r2_adj_pair(p_tr, hp, adj_p3[row], r2, x1_adj);
        }
    }

    fn p3_x1_r2_q3_adj_x1(&self, adj_q3: &HashMap<Q3Key, f64>, r2: &[f64], x1_adj: &mut [f64]) {
        for (&(pi_k, ih), &av) in adj_q3 {
            let p_tr = &self.inact_q3.particles[pi_k];
            let hp = self.inact_q3.hole_pairs[ih];
            self.p3_x1_r2_adj_pair(p_tr, hp, av, r2, x1_adj);
        }
    }

    fn p3_x2_r1_elem(&self, p_idx: usize, hp: HolePair, x2: &[f64], r1: &[f64]) -> f64 {
        let k = self.k();
        let kf = k as f64;
        let jv = self.jv();
        let jw = self.jw();
        let lon = longitudinal(k, jv, jw);
        let p_tr = &self.bra.t3_basis.particles[p_idx];
        let big_p = 0.5 * f64::from(p_tr.j2);
        let big_h = hp.jh as f64;
        let pref = -lon * phase(big_p + big_h + jv - kf) * hat(big_p) * hat(kf);
        let mut acc = 0.0;
        for pp in &p_tr.peel {
            let Some(&ki) = self.ket_e1_idx.get(&pp.spectator) else {
                continue;
            };
            let rv = r1[ki];
            if rv == 0.0 {
                continue;
            }
            let Some(di) = self.core.d_idx(pp.p, pp.q, pp.j, hp.i, hp.j, hp.jh) else {
                continue;
            };
            let xv = x2[di];
            if xv == 0.0 {
                continue;
            }
            acc += pref * pp.weight * wigner6j(big_h, pp.j as f64, kf, jv, jw, big_p) * xv * rv;
        }
        acc
    }

    fn p3_x2_r1_fwd_flat(&self, x2: &[f64], r1: &[f64], bra_flat: &BraPeelFlat, p3: &mut [f64]) {
        if self.bra.t3_basis.is_empty() {
            return;
        }
        let h = self.core.hbar();
        let cs = h.cs;
        let nv = cs.virt_indices.len();
        let n_hp = self.bra.t3_basis.hole_pairs.len();
        let n_jh = bra_flat.max_jh + 1;
        let k = self.k();
        let kf = k as f64;
        let jv = self.jv();
        let jw = self.jw();
        let lon = longitudinal(k, jv, jw);
        let pref_base = -lon * hat(kf);

        let mut r1_by_v = vec![0.0_f64; nv];
        for (r_pos, &r_orb) in cs.virt_indices.iter().enumerate() {
            if let Some(&ki) = self.ket_e1_idx.get(&r_orb) {
                r1_by_v[r_pos] = r1[ki];
            }
        }
        let mut x2_flat = vec![0.0_f64; bra_flat.p_pairs.len() * n_hp];
        for (pp_id, &(p, q, jp)) in bra_flat.p_pairs.iter().enumerate() {
            let base = pp_id * n_hp;
            for (h_idx, hp) in self.bra.t3_basis.hole_pairs.iter().enumerate() {
                if let Some(di) = self.core.d_idx(p, q, jp, hp.i, hp.j, hp.jh) {
                    x2_flat[base + h_idx] = x2[di];
                }
            }
        }
        let mut w6_table = vec![0.0_f64; bra_flat.p_ang_list.len() * n_jh];
        for (pa_id, &(p_j2, jp_i, _)) in bra_flat.p_ang_list.iter().enumerate() {
            let big_p = 0.5 * f64::from(p_j2);
            let jp = jp_i as f64;
            let base = pa_id * n_jh;
            for jh_i in 0..n_jh {
                let big_h = jh_i as f64;
                w6_table[base + jh_i] = pref_base
                    * phase(big_p + big_h + jv - kf)
                    * hat(big_p)
                    * wigner6j(big_h, jp, kf, jv, jw, big_p);
            }
        }
        let eval_row = |st: &super::basis::Ea3p2hState| -> f64 {
            let jh_i = self.bra.t3_basis.hole_pairs[st.h_idx].jh;
            let mut acc = 0.0;
            for &(pp_id, r_pos, p_ang_id, _, wp) in &bra_flat.p_peels[st.p_idx] {
                let rv = r1_by_v[r_pos as usize];
                if rv == 0.0 {
                    continue;
                }
                let xv = x2_flat[pp_id as usize * n_hp + st.h_idx];
                if xv != 0.0 {
                    acc += wp * xv * rv * w6_table[p_ang_id as usize * n_jh + jh_i];
                }
            }
            acc
        };
        #[cfg(not(target_arch = "wasm32"))]
        self.bra.t3_basis.states.par_iter().zip(p3.par_iter_mut()).for_each(|(st, dst)| {
            *dst += eval_row(st);
        });
        #[cfg(target_arch = "wasm32")]
        for (st, dst) in self.bra.t3_basis.states.iter().zip(p3.iter_mut()) {
            *dst += eval_row(st);
        }
    }

    pub(super) fn p3_x2_r1_fwd(&self, x2: &[f64], r1: &[f64], p3: &mut [f64]) {
        for (row, st) in self.bra.t3_basis.states.iter().enumerate() {
            let hp = self.bra.t3_basis.hole_pairs[st.h_idx];
            p3[row] += self.p3_x2_r1_elem(st.p_idx, hp, x2, r1);
        }
    }

    fn p3_x2_r1_adj_pair(
        &self,
        p_tr: &Triple,
        hp: HolePair,
        adj_v: f64,
        r1: &[f64],
        x2_adj: &mut [f64],
    ) {
        if adj_v == 0.0 {
            return;
        }
        let k = self.k();
        let kf = k as f64;
        let jv = self.jv();
        let jw = self.jw();
        let lon = longitudinal(k, jv, jw);
        let big_p = 0.5 * f64::from(p_tr.j2);
        let big_h = hp.jh as f64;
        let pref = -adj_v * lon * phase(big_p + big_h + jv - kf) * hat(big_p) * hat(kf);
        for pp in &p_tr.peel {
            let Some(&ki) = self.ket_e1_idx.get(&pp.spectator) else {
                continue;
            };
            let rv = r1[ki];
            if rv == 0.0 {
                continue;
            }
            let Some(di) = self.core.d_idx(pp.p, pp.q, pp.j, hp.i, hp.j, hp.jh) else {
                continue;
            };
            x2_adj[di] += pref * pp.weight * wigner6j(big_h, pp.j as f64, kf, jv, jw, big_p) * rv;
        }
    }

    pub(super) fn p3_x2_r1_adj_x2(&self, adj_p3: &[f64], r1: &[f64], x2_adj: &mut [f64]) {
        for (row, st) in self.bra.t3_basis.states.iter().enumerate() {
            let p_tr = &self.bra.t3_basis.particles[st.p_idx];
            let hp = self.bra.t3_basis.hole_pairs[st.h_idx];
            self.p3_x2_r1_adj_pair(p_tr, hp, adj_p3[row], r1, x2_adj);
        }
    }

    fn p3_x2_r1_q3_adj_x2(&self, adj_q3: &HashMap<Q3Key, f64>, r1: &[f64], x2_adj: &mut [f64]) {
        for (&(pi_k, ih), &av) in adj_q3 {
            let p_tr = &self.inact_q3.particles[pi_k];
            let hp = self.inact_q3.hole_pairs[ih];
            self.p3_x2_r1_adj_pair(p_tr, hp, av, r1, x2_adj);
        }
    }

    fn build_q3_12_flat(
        &self,
        inact: &InactiveEa3p2h,
        x1: &[f64],
        x2: &[f64],
        r1: &[f64],
        r2: &[f64],
        ket_p_pairs: &[(usize, usize, usize)],
        ket_p_ang: &[(i32, usize, u8)],
        ket_p_peels: &[Vec<(u32, u16, u16, u8, f64)>],
        inact_flat: &InactHpFlat,
    ) -> Vec<f64> {
        let h = self.core.hbar();
        let cs = h.cs;
        let nv = cs.virt_indices.len();
        let nc = cs.core_indices.len();
        let n_p = inact.particles.len();
        let n_inact = inact.hole_pairs.len();
        let n_pp = ket_p_pairs.len();
        let n_pa = ket_p_ang.len();
        let n_ha = inact_flat.h_ang_list.len();
        let n_jh = inact_flat.max_jh + 1;
        let mut q3_flat = vec![0.0_f64; n_p * n_inact];
        if n_p == 0 || n_inact == 0 {
            return q3_flat;
        }

        let k = self.k();
        let kf = k as f64;
        let jv = self.jv();
        let jw = self.jw();
        let lon = longitudinal(k, jv, jw);
        let par_w = usize::from(self.bra.t3_basis.parity);
        let pref1_base = lon * phase(kf + jv - jw) * hat(jv) * hat(kf);
        let pref2_base = -lon * hat(kf);

        let mut x1_mat = vec![0.0_f64; nv * nc];
        for (si, s) in self.core.sd.basis.singles.iter().enumerate() {
            let xv = x1[si];
            if xv != 0.0 {
                x1_mat[h.pos[s.a] * nc + h.pos[s.i]] = xv;
            }
        }
        let mut r2_flat = vec![0.0_f64; n_pp * nc];
        for (pp_id, &(p, q, jp)) in ket_p_pairs.iter().enumerate() {
            let base = pp_id * nc;
            for (hs_pos, &hs) in cs.core_indices.iter().enumerate() {
                if let Some(&di) = self.ket_e2_idx.get(&(hs, p, q, jp)) {
                    r2_flat[base + hs_pos] = r2[di];
                }
            }
        }
        let mut r1_flat = vec![0.0_f64; nv];
        for (&v_orb, &ki) in &self.ket_e1_idx {
            r1_flat[h.pos[v_orb]] = r1[ki];
        }
        let mut x2_flat = vec![0.0_f64; n_pp * n_inact];
        for (pp_id, &(p, q, jp)) in ket_p_pairs.iter().enumerate() {
            let base = pp_id * n_inact;
            for (ih, hp) in inact.hole_pairs.iter().enumerate() {
                if let Some(di) = self.core.d_idx(p, q, jp, hp.i, hp.j, hp.jh) {
                    x2_flat[base + ih] = x2[di];
                }
            }
        }

        let mut w9_table = vec![0.0_f64; n_pa * n_ha];
        let mut w6_table = vec![0.0_f64; n_pa * n_jh];
        for (pa_id, &(p_j2, jp_i, jrb2)) in ket_p_ang.iter().enumerate() {
            let big_p = 0.5 * f64::from(p_j2);
            let jp = jp_i as f64;
            let jr = 0.5 * f64::from(jrb2);
            let w9_base = pa_id * n_ha;
            for (ha_id, &(hp_jh, jha2, jhs2)) in inact_flat.h_ang_list.iter().enumerate() {
                let big_h = hp_jh as f64;
                if !triangle(big_p, big_h, jw) {
                    continue;
                }
                let jha = 0.5 * f64::from(jha2);
                let jhs = 0.5 * f64::from(jhs2);
                w9_table[w9_base + ha_id] = pref1_base
                    * hat(big_p)
                    * hat(big_h)
                    * phase(jha + jhs - big_h)
                    * wigner9j(jp, jr, big_p, jhs, jha, big_h, jv, kf, jw);
            }
            let w6_base = pa_id * n_jh;
            for jh in 0..n_jh {
                let big_h = jh as f64;
                if !triangle(big_p, big_h, jw) {
                    continue;
                }
                w6_table[w6_base + jh] = pref2_base
                    * phase(big_p + big_h + jv - kf)
                    * hat(big_p)
                    * wigner6j(big_h, jp, kf, jv, jw, big_p);
            }
        }

        let eval_p = |p_idx: usize, dst: &mut [f64]| {
            let p_par = usize::from(inact.p_parity[p_idx]);
            let big_p = 0.5 * f64::from(inact.particles[p_idx].j2);
            let p_peels = &ket_p_peels[p_idx];
            for ih in 0..n_inact {
                if !inact.is_coupled_inactive_state(p_idx, ih) {
                    continue;
                }
                if (p_par + usize::from(inact_flat.hp_par[ih])) % 2 != par_w {
                    continue;
                }
                let jh = inact_flat.hp_jh[ih];
                if !triangle(big_p, jh as f64, jw) {
                    continue;
                }
                let h_legs = &inact_flat.h_legs[ih];
                let mut acc = 0.0;
                for &(pp_id, r_pos, pa_id, _, wp) in p_peels {
                    let xr_base = r_pos as usize * nc;
                    let r2_base = pp_id as usize * nc;
                    let w9_base = pa_id as usize * n_ha;
                    for &(ha_pos, hs_pos, ha_id, wh) in h_legs {
                        let xv = x1_mat[xr_base + ha_pos as usize];
                        if xv == 0.0 {
                            continue;
                        }
                        let rv = r2_flat[r2_base + hs_pos as usize];
                        if rv != 0.0 {
                            acc += wp * wh * xv * rv * w9_table[w9_base + ha_id as usize];
                        }
                    }
                    let rv1 = r1_flat[r_pos as usize];
                    if rv1 != 0.0 {
                        let xv2 = x2_flat[pp_id as usize * n_inact + ih];
                        if xv2 != 0.0 {
                            acc += wp * xv2 * rv1 * w6_table[pa_id as usize * n_jh + jh];
                        }
                    }
                }
                dst[ih] = acc;
            }
        };

        #[cfg(not(target_arch = "wasm32"))]
        q3_flat.par_chunks_mut(n_inact).enumerate().for_each(|(p_idx, dst)| eval_p(p_idx, dst));
        #[cfg(target_arch = "wasm32")]
        for (p_idx, dst) in q3_flat.chunks_mut(n_inact).enumerate() {
            eval_p(p_idx, dst);
        }
        q3_flat
    }

    pub(super) fn build_q3_12_for(
        &self,
        inact: &InactiveEa3p2h,
        x1: &[f64],
        x2: &[f64],
        r1: &[f64],
        r2: &[f64],
    ) -> HashMap<Q3Key, f64> {
        let mut q3 = HashMap::default();
        if inact.is_empty() {
            return q3;
        }
        let h = self.core.hbar();
        let inact_flat = flatten_inact_hp(h, &inact.hole_pairs);
        let ket_p_flat = flatten_particles(h, &inact.particles);
        let q3_flat = self.build_q3_12_flat(
            inact,
            x1,
            x2,
            r1,
            r2,
            &ket_p_flat.p_pairs,
            &ket_p_flat.p_ang_list,
            &ket_p_flat.p_peels,
            &inact_flat,
        );
        let n_inact = inact.hole_pairs.len();
        for p_idx in 0..inact.particles.len() {
            let base = p_idx * n_inact;
            for ih in 0..n_inact {
                if !inact.is_coupled_inactive_state(p_idx, ih) {
                    continue;
                }
                let v = q3_flat[base + ih];
                if v != 0.0 {
                    q3.insert((p_idx, ih), v);
                }
            }
        }
        q3
    }

    // -----------------------------------------------------------------------
    // `P_2(X_1 R_1)` helper for Terms 2a & 2b
    // -----------------------------------------------------------------------

    fn p2_x1_r1_fwd(&self, x1: &[f64], r1: &[f64], out2: &mut [f64]) {
        let cs = self.core.hbar().cs;
        let k = self.k();
        let kf = k as f64;
        let jv = self.jv();
        let jw = self.jw();
        let lon = longitudinal(k, jv, jw);
        for (di, p) in self.bra.ea_sd.pairs.iter().enumerate() {
            let ji = cs.orbs[p.i].j;
            let jp = p.jp as f64;
            let legs = pair_legs(cs, p.a, p.b, p.jp);
            let np = pair_leg_count(p.a, p.b);
            let mut acc = 0.0;
            for &(pa, pb, wp) in &legs[..np] {
                let Some(si) = self.core.s_idx(pa, p.i) else {
                    continue;
                };
                let xv = x1[si];
                if xv == 0.0 {
                    continue;
                }
                let Some(&ki) = self.ket_e1_idx.get(&pb) else {
                    continue;
                };
                let rv = r1[ki];
                if rv == 0.0 {
                    continue;
                }
                let (ja, jpb) = (cs.orbs[pa].j, cs.orbs[pb].j);
                let ang = -phase(kf + jpb - jw)
                    * phase(ja + jpb - jp)
                    * phase(jpb + ja + ji + jw)
                    * hat(jp)
                    * hat(kf)
                    * wigner6j(jpb, ja, jp, ji, jw, kf);
                acc += lon * wp * ang * xv * rv;
            }
            out2[di] += acc;
        }
    }

    fn p2_x1_r1_adj(&self, l2: &[f64], r1: &[f64], x1_adj: &mut [f64]) {
        let cs = self.core.hbar().cs;
        let k = self.k();
        let kf = k as f64;
        let jv = self.jv();
        let jw = self.jw();
        let lon = longitudinal(k, jv, jw);
        for (di, p) in self.bra.ea_sd.pairs.iter().enumerate() {
            let lv = l2[di];
            if lv == 0.0 {
                continue;
            }
            let ji = cs.orbs[p.i].j;
            let jp = p.jp as f64;
            let legs = pair_legs(cs, p.a, p.b, p.jp);
            let np = pair_leg_count(p.a, p.b);
            for &(pa, pb, wp) in &legs[..np] {
                let Some(si) = self.core.s_idx(pa, p.i) else {
                    continue;
                };
                let Some(&ki) = self.ket_e1_idx.get(&pb) else {
                    continue;
                };
                let rv = r1[ki];
                if rv == 0.0 {
                    continue;
                }
                let (ja, jpb) = (cs.orbs[pa].j, cs.orbs[pb].j);
                let ang = -phase(kf + jpb - jw)
                    * phase(ja + jpb - jp)
                    * phase(jpb + ja + ji + jw)
                    * hat(jp)
                    * hat(kf)
                    * wigner6j(jpb, ja, jp, ji, jw, kf);
                x1_adj[si] += lv * lon * wp * ang * rv;
            }
        }
    }

    // -----------------------------------------------------------------------
    // Term 2a: `L_2` with `(X_1, R_3)` (`t1 - phase(K)*t2 + t3a - t3b`)
    // -----------------------------------------------------------------------

    fn term2a_fwd(
        &self,
        x1: &[f64],
        r3: &[f64],
        pre_df_ov: Option<&HashMap<(usize, usize), f64>>,
        pre_r12_d: Option<&[f64]>,
        ket_cache: Option<&EaKetDriveCache>,
        out2: &mut [f64],
    ) {
        let h = self.core.hbar();
        let cs = h.cs;
        let nv = cs.virt_indices.len();
        let nc = cs.core_indices.len();
        let k = self.k();
        let kf = k as f64;
        let hk = hat(kf);
        let jv = self.jv();
        let jw = self.jw();
        let comp = component_ea(k, jw, jv);
        let ph_k = phase(kf);
        let we = phase(jw - jv) * hat(jv) / hk;

        // t1: `P_2(X_1 * (H_{1,3} R_3))`
        let owned_y12;
        let y12_k = match pre_r12_d {
            Some(v) => v,
            None => {
                owned_y12 = self.ket.h3.apply_12_from_3_ea(
                    &self.ket.ea_sd.singles,
                    &self.ket.ea_sd.pairs,
                    &self.ket.t3_basis,
                    r3,
                );
                owned_y12.as_slice()
            }
        };
        self.p2_x1_r1_fwd(x1, &y12_k[..self.ket.ea_sd.singles.len()], out2);

        let owned_df_ov;
        let df_ov = match pre_df_ov {
            Some(m) => m,
            None => {
                owned_df_ov = self.core.build_df_ov(x1);
                &owned_df_ov
            }
        };
        let mut df_ov_mat = vec![0.0_f64; nc * nv];
        for (&(ha, r), &zv) in df_ov {
            df_ov_mat[h.pos[ha] * nv + h.pos[r]] = zv;
        }
        let need_m_raw = ket_cache.is_none();
        let accum_row = |dst: &mut [f64],
                         m_t3b: &mut HashMap<(usize, usize, usize, usize), f64>,
                         m_t3a: &mut HashMap<(usize, usize, usize, usize), f64>,
                         st: &super::basis::Ea3p2hState,
                         rv: f64| {
            let p_tr = &self.ket.t3_basis.particles[st.p_idx];
            let hp = self.ket.t3_basis.hole_pairs[st.h_idx];
            let big_p = 0.5 * f64::from(p_tr.j2);
            let big_h = hp.jh as f64;
            let h_legs = pair_legs(cs, hp.i, hp.j, hp.jh);
            let nh = pair_leg_count(hp.i, hp.j);
            for pp in &p_tr.peel {
                let jp = pp.j as f64;
                let jr = cs.orbs[pp.spectator].j;
                let r_pos = h.pos[pp.spectator];
                for &(ha, hs, wh) in &h_legs[..nh] {
                    let (jha, jhs) = (cs.orbs[ha].j, cs.orbs[hs].j);
                    // -phase(K) * t2 (flat lookup)
                    let zv = df_ov_mat[h.pos[ha] * nv + r_pos];
                    if zv != 0.0 {
                        if let Some(&di) = self.bra_e2_idx.get(&(hs, pp.p, pp.q, pp.j)) {
                            let ang =
                                recouple_ov_3_to_2(jp, jr, big_p, jha, jhs, big_h, jw, jv, kf);
                            dst[di] -= ph_k * comp * rv * pp.weight * wh * zv * ang * we;
                        }
                    }
                    if need_m_raw {
                        // -t3b (factorized into `m_t3b[(r_spec, hs, ix, j_in)]`)
                        for &ix in &cs.core_indices {
                            let jix = cs.orbs[ix].j;
                            if !triangle(jp, jha, jix) {
                                continue;
                            }
                            let v = h.ladders.oovv(pp.j, ha, ix, pp.p, pp.q) / pair_norm(ha, ix);
                            if v == 0.0 {
                                continue;
                            }
                            let j_in_lo = (jix - jr).abs().max((jv - jhs).abs()).round() as usize;
                            let j_in_hi = (jix + jr).min(jv + jhs).round() as usize;
                            let ea_v = -hat(jp) / hat(jix);
                            let base_pref = comp * rv * pp.weight * wh * v * ea_v;
                            for j_in in j_in_lo..=j_in_hi {
                                let jinf = j_in as f64;
                                let rec_h = phase(big_p + jha + jhs + jv)
                                    * hat(jinf)
                                    * hat(big_h)
                                    * wigner6j(big_p, jha, jinf, jhs, jv, big_h);
                                let rec_3 = phase(1.0 + jha + jinf - big_p)
                                    * hat(big_p)
                                    * hat(jix)
                                    * wigner6j(jr, jp, big_p, jha, jinf, jix);
                                let pref = base_pref * rec_h * rec_3;
                                if pref != 0.0 {
                                    *m_t3b.entry((pp.spectator, hs, ix, j_in)).or_insert(0.0) +=
                                        pref;
                                }
                            }
                        }
                    }
                }
                if need_m_raw {
                    // +t3a (factorized into `m_t3a[(p, q, jp, ax)]`)
                    for &ax in &cs.virt_indices {
                        let jax = cs.orbs[ax].j;
                        if !triangle(jax, jr, big_h) || !triangle(jp, jax, jv) {
                            continue;
                        }
                        let v = h.ladders.oovv(hp.jh, hp.i, hp.j, pp.spectator, ax)
                            / pair_norm(pp.spectator, ax);
                        if v == 0.0 {
                            continue;
                        }
                        let ch6 = phase(jp + jv + jax)
                            * hat(big_p)
                            * hat(big_h)
                            * wigner6j(jp, jr, big_p, big_h, jv, jax);
                        let w = comp * rv * pp.weight * v * ch6;
                        if w != 0.0 {
                            *m_t3a.entry((pp.p, pp.q, pp.j, ax)).or_insert(0.0) += w;
                        }
                    }
                }
            }
        };
        let n_out2 = out2.len();
        #[cfg(not(target_arch = "wasm32"))]
        let (delta, m_t3b_own, m_t3a_own) = self
            .ket
            .t3_basis
            .states
            .par_iter()
            .enumerate()
            .fold(
                || (vec![0.0_f64; n_out2], HashMap::default(), HashMap::default()),
                |(mut dst, mut mb, mut ma), (row, st)| {
                    let rv = r3[row];
                    if rv != 0.0 {
                        accum_row(&mut dst, &mut mb, &mut ma, st, rv);
                    }
                    (dst, mb, ma)
                },
            )
            .reduce(
                || (vec![0.0_f64; n_out2], HashMap::default(), HashMap::default()),
                |(mut a, mut mb1, mut ma1), (b, mb2, ma2)| {
                    for (d, s) in a.iter_mut().zip(b) {
                        *d += s;
                    }
                    for (k, v) in mb2 {
                        *mb1.entry(k).or_insert(0.0) += v;
                    }
                    for (k, v) in ma2 {
                        *ma1.entry(k).or_insert(0.0) += v;
                    }
                    (a, mb1, ma1)
                },
            );
        #[cfg(not(target_arch = "wasm32"))]
        for (d, s) in out2.iter_mut().zip(delta) {
            *d += s;
        }
        #[cfg(target_arch = "wasm32")]
        let (m_t3b_own, m_t3a_own) = {
            let mut mb = HashMap::default();
            let mut ma = HashMap::default();
            for (row, st) in self.ket.t3_basis.states.iter().enumerate() {
                let rv = r3[row];
                if rv != 0.0 {
                    accum_row(out2, &mut mb, &mut ma, st, rv);
                }
            }
            (mb, ma)
        };
        let (m_t3b, m_t3a, m_scale) = match ket_cache {
            Some(kc) => (&kc.m_t3b_raw, &kc.m_t3a_raw, comp),
            None => (&m_t3b_own, &m_t3a_own, 1.0),
        };
        for (&(r_spec, hs, ix, j_in), &pref_raw) in m_t3b {
            let pref = pref_raw * m_scale;
            if pref == 0.0 {
                continue;
            }
            let (jr, jhs, jix) = (cs.orbs[r_spec].j, cs.orbs[hs].j, cs.orbs[ix].j);
            let jinf = j_in as f64;
            for &ax in &cs.virt_indices {
                let Some(si) = self.core.s_idx(ax, ix) else { continue };
                let xv = x1[si];
                if xv == 0.0 {
                    continue;
                }
                let jax = cs.orbs[ax].j;
                let jo_lo =
                    (jax - jr).abs().max((jw - jhs).abs()).max((jinf - kf).abs()).round() as usize;
                let jo_hi = (jax + jr).min(jw + jhs).min(jinf + kf).round() as usize;
                for j_out in jo_lo..=jo_hi {
                    if ax == r_spec && !j_out.is_multiple_of(2) {
                        continue;
                    }
                    let (lo, hi, sgn_ar) = canon_pair(cs, r_spec, ax, j_out);
                    let Some(&di) = self.bra_e2_idx.get(&(hs, lo, hi, j_out)) else { continue };
                    let jof = j_out as f64;
                    let pw = if ax == r_spec { std::f64::consts::SQRT_2 } else { sgn_ar };
                    let sw = phase(jr + jax - jof + jr + jix - jinf);
                    let cx = sw
                        * lift(jax, jix, jr, jof, jinf, kf)
                        * lift(jof, jinf, jhs, jw, jv, kf)
                        * hk;
                    out2[di] -= pref * xv * pw * cx;
                }
            }
        }
        for (&(p, q, jp_i, ax), &w_raw) in m_t3a {
            let w = w_raw * m_scale;
            if w == 0.0 {
                continue;
            }
            let jp = jp_i as f64;
            let jax = cs.orbs[ax].j;
            for &ix in &cs.core_indices {
                let Some(si) = self.core.s_idx(ax, ix) else { continue };
                let xv = x1[si];
                if xv == 0.0 {
                    continue;
                }
                let Some(&di) = self.bra_e2_idx.get(&(ix, p, q, jp_i)) else { continue };
                let jix = cs.orbs[ix].j;
                let sw = phase(jp + jix - jw + jp + jax - jv);
                let cx = sw * phase(jix - jax + kf) * lift(jix, jax, jp, jw, jv, kf) * hk;
                out2[di] += w * xv * cx;
            }
        }
    }

    fn term2a_grad(&self, l2: &[f64], r3: &[f64], x1_adj: &mut [f64]) {
        let h = self.core.hbar();
        let cs = h.cs;
        let k = self.k();
        let kf = k as f64;
        let hk = hat(kf);
        let jv = self.jv();
        let jw = self.jw();
        let comp = component_ea(k, jw, jv);
        let ph_k = phase(kf);
        let we = phase(jw - jv) * hat(jv) / hk;

        // t1
        let y12_k = self.ket.h3.apply_12_from_3_ea(
            &self.ket.ea_sd.singles,
            &self.ket.ea_sd.pairs,
            &self.ket.t3_basis,
            r3,
        );
        self.p2_x1_r1_adj(l2, &y12_k[..self.ket.ea_sd.singles.len()], x1_adj);

        let mut adj_df_ov: HashMap<(usize, usize), f64> = HashMap::default();
        for (row, st) in self.ket.t3_basis.states.iter().enumerate() {
            let rv = r3[row];
            if rv == 0.0 {
                continue;
            }
            let p_tr = &self.ket.t3_basis.particles[st.p_idx];
            let hp = self.ket.t3_basis.hole_pairs[st.h_idx];
            let big_p = 0.5 * f64::from(p_tr.j2);
            let big_h = hp.jh as f64;
            let h_legs = pair_legs(cs, hp.i, hp.j, hp.jh);
            let nh = pair_leg_count(hp.i, hp.j);
            for pp in &p_tr.peel {
                let jp = pp.j as f64;
                let jr = cs.orbs[pp.spectator].j;
                for &(ha, hs, wh) in &h_legs[..nh] {
                    let (jha, jhs) = (cs.orbs[ha].j, cs.orbs[hs].j);
                    // -phase(K) * t2
                    if let Some(&di) = self.bra_e2_idx.get(&(hs, pp.p, pp.q, pp.j)) {
                        let lv = l2[di];
                        if lv != 0.0 {
                            let ang =
                                recouple_ov_3_to_2(jp, jr, big_p, jha, jhs, big_h, jw, jv, kf);
                            *adj_df_ov.entry((ha, pp.spectator)).or_insert(0.0) -=
                                ph_k * comp * lv * rv * pp.weight * wh * ang * we;
                        }
                    }
                    // -t3b
                    for &ix in &cs.core_indices {
                        let jix = cs.orbs[ix].j;
                        if !triangle(jp, jha, jix) {
                            continue;
                        }
                        let v = h.ladders.oovv(pp.j, ha, ix, pp.p, pp.q) / pair_norm(ha, ix);
                        if v == 0.0 {
                            continue;
                        }
                        let j_in_lo = (jix - jr).abs().max((jv - jhs).abs()).round() as usize;
                        let j_in_hi = (jix + jr).min(jv + jhs).round() as usize;
                        let ea_v = -hat(jp) / hat(jix);
                        for j_in in j_in_lo..=j_in_hi {
                            let jinf = j_in as f64;
                            let rec_h = phase(big_p + jha + jhs + jv)
                                * hat(jinf)
                                * hat(big_h)
                                * wigner6j(big_p, jha, jinf, jhs, jv, big_h);
                            let rec_3 = phase(1.0 + jha + jinf - big_p)
                                * hat(big_p)
                                * hat(jix)
                                * wigner6j(jr, jp, big_p, jha, jinf, jix);
                            let pref = comp * rv * pp.weight * wh * v * rec_h * rec_3 * ea_v;
                            for &ax in &cs.virt_indices {
                                let Some(si) = self.core.s_idx(ax, ix) else {
                                    continue;
                                };
                                let jax = cs.orbs[ax].j;
                                let jo_lo = (jax - jr)
                                    .abs()
                                    .max((jw - jhs).abs())
                                    .max((jinf - kf).abs())
                                    .round() as usize;
                                let jo_hi =
                                    (jax + jr).min(jw + jhs).min(jinf + kf).round() as usize;
                                for j_out in jo_lo..=jo_hi {
                                    if ax == pp.spectator && !j_out.is_multiple_of(2) {
                                        continue;
                                    }
                                    let (lo, hi, sgn_ar) = canon_pair(cs, pp.spectator, ax, j_out);
                                    let Some(&di) = self.bra_e2_idx.get(&(hs, lo, hi, j_out))
                                    else {
                                        continue;
                                    };
                                    let lv = l2[di];
                                    if lv == 0.0 {
                                        continue;
                                    }
                                    let jof = j_out as f64;
                                    let pw = if ax == pp.spectator {
                                        std::f64::consts::SQRT_2
                                    } else {
                                        sgn_ar
                                    };
                                    let sw = phase(jr + jax - jof + jr + jix - jinf);
                                    let cx = sw
                                        * lift(jax, jix, jr, jof, jinf, kf)
                                        * lift(jof, jinf, jhs, jw, jv, kf)
                                        * hk;
                                    x1_adj[si] -= pref * lv * pw * cx;
                                }
                            }
                        }
                    }
                }
                // +t3a
                for &ax in &cs.virt_indices {
                    let jax = cs.orbs[ax].j;
                    if !triangle(jax, jr, big_h) || !triangle(jp, jax, jv) {
                        continue;
                    }
                    let v = h.ladders.oovv(hp.jh, hp.i, hp.j, pp.spectator, ax)
                        / pair_norm(pp.spectator, ax);
                    if v == 0.0 {
                        continue;
                    }
                    let ch6 = phase(jp + jv + jax)
                        * hat(big_p)
                        * hat(big_h)
                        * wigner6j(jp, jr, big_p, big_h, jv, jax);
                    for &ix in &cs.core_indices {
                        let Some(si) = self.core.s_idx(ax, ix) else {
                            continue;
                        };
                        let Some(&di) = self.bra_e2_idx.get(&(ix, pp.p, pp.q, pp.j)) else {
                            continue;
                        };
                        let lv = l2[di];
                        if lv == 0.0 {
                            continue;
                        }
                        let jix = cs.orbs[ix].j;
                        let sw = phase(jp + jix - jw + jp + jax - jv);
                        let cx = sw * phase(jix - jax + kf) * lift(jix, jax, jp, jw, jv, kf) * hk;
                        x1_adj[si] += comp * lv * rv * pp.weight * v * ch6 * cx;
                    }
                }
            }
        }
        self.core.build_df_ov_adjoint(&adj_df_ov, x1_adj);
    }

    // -----------------------------------------------------------------------
    // Term 2b: `L_2` with `(X_3, R_1)`
    // -----------------------------------------------------------------------

    fn term2b_fwd(
        &self,
        x3: &[f64],
        r1: &[f64],
        pre_y1: Option<&[f64]>,
        plan: Option<&SdtSectorPlan>,
        out2: &mut [f64],
    ) {
        let h = self.core.hbar();
        let cs = h.cs;
        let nv = cs.virt_indices.len();
        let nc = cs.core_indices.len();
        let k = self.k();
        let kf = k as f64;
        let jv = self.jv();
        let jw = self.jw();
        let lon = longitudinal(k, jv, jw);
        let n_y1 = self.core.sd.basis.singles.len();
        let n_out2 = out2.len();
        let j2_of = |orb: usize| (2.0 * cs.orbs[orb].j).round() as u8;
        let jc2_v = (2.0 * jv).round() as u8;
        let ph_jc = phase(kf + jv - jw);

        let owned_asd;
        let y1_slice: &[f64] = match pre_y1 {
            Some(y) => y,
            None => {
                owned_asd = self.core.apply_sd_from_3_opt_plan(plan, x3);
                &owned_asd[..n_y1]
            }
        };

        // Flatten unique core `hh` pairs and precompute `r1_oovv[hh_id * nv + d_pos]`.
        let mut hh_map: HashMap<(usize, usize, usize), u32> = HashMap::default();
        let mut hh_list: Vec<(usize, usize, usize)> = Vec::new();
        let mut h_peels_flat: Vec<Vec<(u32, u16, u8, u8, f64)>> =
            Vec::with_capacity(self.core.t3_basis.holes.len());
        for h_tr in self.core.t3_basis.holes.iter() {
            let mut v = Vec::with_capacity(h_tr.peel.len());
            for hh in &h_tr.peel {
                let hh_id = *hh_map.entry((hh.j, hh.p, hh.q)).or_insert_with(|| {
                    let i = hh_list.len() as u32;
                    hh_list.push((hh.j, hh.p, hh.q));
                    i
                });
                v.push((
                    hh_id,
                    h.pos[hh.spectator] as u16,
                    hh.j as u8,
                    j2_of(hh.spectator),
                    hh.weight,
                ));
            }
            h_peels_flat.push(v);
        }
        let mut r1_oovv = vec![0.0_f64; hh_list.len() * nv];
        for (hh_id, &(jh_i, hp_o, hq_o)) in hh_list.iter().enumerate() {
            let base = hh_id * nv;
            for (d_pos, &d_orb) in cs.virt_indices.iter().enumerate() {
                let mut s = 0.0;
                for (ki, &v_orb) in self.ket.ea_sd.singles.iter().enumerate() {
                    let rv = r1[ki];
                    if rv == 0.0 {
                        continue;
                    }
                    let g =
                        h.ladders.oovv(jh_i, hp_o, hq_o, v_orb, d_orb) / pair_norm(v_orb, d_orb);
                    if g != 0.0 {
                        s += rv * g;
                    }
                }
                r1_oovv[base + d_pos] = s;
            }
        }

        // Flatten unique core `pp` pairs and precompute `bra_e2_flat[core_pp_id * nc + hs_pos]`.
        let mut core_pp_map: HashMap<(usize, usize, usize), u32> = HashMap::default();
        let mut core_pp_list: Vec<(usize, usize, usize)> = Vec::new();
        let mut p_peels_flat: Vec<Vec<(u32, u16, u8, u8, f64)>> =
            Vec::with_capacity(self.core.t3_basis.particles.len());
        for p_tr in self.core.t3_basis.particles.iter() {
            let mut v = Vec::with_capacity(p_tr.peel.len());
            for pp in &p_tr.peel {
                let pp_id = *core_pp_map.entry((pp.p, pp.q, pp.j)).or_insert_with(|| {
                    let i = core_pp_list.len() as u32;
                    core_pp_list.push((pp.p, pp.q, pp.j));
                    i
                });
                v.push((
                    pp_id,
                    h.pos[pp.spectator] as u16,
                    pp.j as u8,
                    j2_of(pp.spectator),
                    pp.weight,
                ));
            }
            p_peels_flat.push(v);
        }
        let mut bra_e2_flat = vec![u32::MAX; core_pp_list.len() * nc];
        for (pp_id, &(p, q, jp)) in core_pp_list.iter().enumerate() {
            let base = pp_id * nc;
            for (hs_pos, &hs) in cs.core_indices.iter().enumerate() {
                if let Some(&di) = self.bra_e2_idx.get(&(hs, p, q, jp)) {
                    bra_e2_flat[base + hs_pos] = di as u32;
                }
            }
        }

        let accum_row = |dst2: &mut [f64],
                         c9: &mut HashMap<u64, f64>,
                         st: &super::basis::CoreT3State,
                         xv: f64| {
            let p_j2 = self.core.t3_basis.particles[st.p_idx].j2;
            let h_j2 = self.core.t3_basis.holes[st.h_idx].j2;
            let big_p = 0.5 * f64::from(p_j2);
            let big_h = 0.5 * f64::from(h_j2);
            let h_ph = lon * xv * hat(big_p) * hat(big_h) * hat(kf);
            let h_peels = &h_peels_flat[st.h_idx];
            for &(pp_id, d_pos, jp_u, jd2, wp) in &p_peels_flat[st.p_idx] {
                let jp = jp_u as f64;
                let jd = 0.5 * f64::from(jd2);
                let e2_base = pp_id as usize * nc;
                let d_u = d_pos as usize;
                let base_p = h_ph * wp;
                for &(hh_id, hs_pos, jh_u, ji2, wh) in h_peels {
                    let di = bra_e2_flat[e2_base + hs_pos as usize];
                    if di == u32::MAX {
                        continue;
                    }
                    let rv_g = r1_oovv[hh_id as usize * nv + d_u];
                    if rv_g == 0.0 {
                        continue;
                    }
                    let jh = jh_u as f64;
                    let ji = 0.5 * f64::from(ji2);
                    let key = u64::from_ne_bytes([
                        jp_u, jd2, p_j2 as u8, ji2, jh_u, h_j2 as u8, jc2_v, 0,
                    ]);
                    let ang = *c9.entry(key).or_insert_with(|| {
                        ph_jc * wigner9j(jp, jd, big_p, ji, jh, big_h, jw, jv, kf)
                    });
                    if ang != 0.0 {
                        dst2[di as usize] +=
                            base_p * wh * rv_g * phase(jh + ji - big_h) * hat(jh) * ang;
                    }
                }
            }
        };
        #[cfg(not(target_arch = "wasm32"))]
        {
            let (delta2, _) = self
                .core
                .t3_basis
                .states
                .par_iter()
                .enumerate()
                .fold(
                    || (vec![0.0_f64; n_out2], HashMap::<u64, f64>::default()),
                    |(mut d2, mut c9), (row, st)| {
                        let xv = x3[row];
                        if xv != 0.0 {
                            accum_row(&mut d2, &mut c9, st, xv);
                        }
                        (d2, c9)
                    },
                )
                .reduce(
                    || (vec![0.0_f64; n_out2], HashMap::default()),
                    |(mut ad2, c9), (bd2, _)| {
                        for (d, s) in ad2.iter_mut().zip(bd2) {
                            *d += s;
                        }
                        (ad2, c9)
                    },
                );
            for (d, s) in out2.iter_mut().zip(delta2) {
                *d += s;
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            let mut c9 = HashMap::default();
            for (row, st) in self.core.t3_basis.states.iter().enumerate() {
                let xv = x3[row];
                if xv != 0.0 {
                    accum_row(out2, &mut c9, st, xv);
                }
            }
        }
        self.p2_x1_r1_fwd(y1_slice, r1, out2);
    }

    fn term2b_grad(&self, l2: &[f64], r1: &[f64], x3_adj: &mut [f64]) {
        let h = self.core.hbar();
        let cs = h.cs;
        let k = self.k();
        let kf = k as f64;
        let jv = self.jv();
        let jw = self.jw();
        let lon = longitudinal(k, jv, jw);
        let mut adj_y1 = vec![0.0; self.core.sd.basis.singles.len()];
        self.p2_x1_r1_adj(l2, r1, &mut adj_y1);

        for (row, st) in self.core.t3_basis.states.iter().enumerate() {
            let p_tr = &self.core.t3_basis.particles[st.p_idx];
            let h_tr = &self.core.t3_basis.holes[st.h_idx];
            let big_p = 0.5 * f64::from(p_tr.j2);
            let big_h = 0.5 * f64::from(h_tr.j2);
            let mut acc = 0.0;
            for pp in &p_tr.peel {
                let jp = pp.j as f64;
                let jd = cs.orbs[pp.spectator].j;
                for hh in &h_tr.peel {
                    if hh.j == pp.j {
                        if let Some(si) = self.core.s_idx(pp.spectator, hh.spectator) {
                            let ay = adj_y1[si];
                            if ay != 0.0 {
                                let g = h.ladders.oovv(pp.j, hh.p, hh.q, pp.p, pp.q);
                                if g != 0.0 {
                                    let jk = cs.orbs[hh.spectator].j;
                                    let ang = phase(jp + jd - big_p + jp + jk - big_h)
                                        * lift(jd, jk, jp, big_p, big_h, kf);
                                    acc += ay * pp.weight * hh.weight * g * ang;
                                }
                            }
                        }
                    }
                    let Some(&di) = self.bra_e2_idx.get(&(hh.spectator, pp.p, pp.q, pp.j)) else {
                        continue;
                    };
                    let lv = l2[di];
                    if lv == 0.0 {
                        continue;
                    }
                    let jh = hh.j as f64;
                    let ji = cs.orbs[hh.spectator].j;
                    for (ki, &v_orb) in self.ket.ea_sd.singles.iter().enumerate() {
                        let rv = r1[ki];
                        if rv == 0.0 {
                            continue;
                        }
                        let g = h.ladders.oovv(hh.j, hh.p, hh.q, v_orb, pp.spectator)
                            / pair_norm(v_orb, pp.spectator);
                        if g == 0.0 {
                            continue;
                        }
                        let jc = cs.orbs[v_orb].j;
                        let c9 = phase(jh + ji - big_h)
                            * phase(kf + jc - jw)
                            * hat(big_p)
                            * hat(big_h)
                            * hat(kf)
                            * hat(jh)
                            * wigner9j(jp, jd, big_p, ji, jh, big_h, jw, jc, kf);
                        acc += lon * lv * rv * pp.weight * hh.weight * g * c9;
                    }
                }
            }
            x3_adj[row] += acc;
        }
    }

    // -----------------------------------------------------------------------
    // Term 3: `⟨L_3 | H_{3,3} Q_3 | P_3(X_1 R_2 + X_2 R_1)⟩` (zero-`v^4` streaming)
    // -----------------------------------------------------------------------

    fn mat_oo_h33(&self, jh: usize, i: usize, j: usize, k: usize, l: usize) -> f64 {
        let h = self.core.hbar();
        let cs = h.cs;
        let v = self.core.get_w_oooo(jh, k, l, i, j);
        let ni = pair_norm(i, j);
        let nk = pair_norm(k, l);
        let ex_b = -phase(cs.orbs[i].j + cs.orbs[j].j - jh as f64);
        let fs = (if j == l { h.f(k, i) } else { 0.0 })
            + (if i == k { h.f(l, j) } else { 0.0 })
            + (if i == l { ex_b * h.f(k, j) } else { 0.0 })
            + (if j == k { ex_b * h.f(l, i) } else { 0.0 });
        v - ni * nk * fs
    }

    fn build_oo_rows(&self) -> Vec<Vec<(usize, f64)>> {
        let cs = self.core.hbar().cs;
        let n_hp_b = self.bra.t3_basis.hole_pairs.len();
        let build_one = |h_idx: usize| -> Vec<(usize, f64)> {
            let hp_b = self.bra.t3_basis.hole_pairs[h_idx];
            let par_ij = (cs.orbs[hp_b.i].l + cs.orbs[hp_b.j].l) % 2;
            let mut row = Vec::new();
            for (ih, &hp_k) in self.inact_q3.hole_pairs.iter().enumerate() {
                if self.inact_q3.hp_is_active[ih] {
                    continue;
                }
                if hp_k.jh == hp_b.jh && (cs.orbs[hp_k.i].l + cs.orbs[hp_k.j].l) % 2 == par_ij {
                    let m = self.mat_oo_h33(hp_b.jh, hp_b.i, hp_b.j, hp_k.i, hp_k.j);
                    if m != 0.0 {
                        row.push((ih, m));
                    }
                }
            }
            row
        };
        #[cfg(not(target_arch = "wasm32"))]
        {
            (0..n_hp_b).into_par_iter().map(build_one).collect()
        }
        #[cfg(target_arch = "wasm32")]
        {
            (0..n_hp_b).map(build_one).collect()
        }
    }

    fn apply_h33_cross_fwd_flat(
        &self,
        q3_flat: &[f64],
        bra_flat: &BraPeelFlat,
        ket_p_pairs: &[(usize, usize, usize)],
        ket_p_ang: &[(i32, usize, u8)],
        ket_p_peels: &[Vec<(u32, u16, u16, u8, f64)>],
        ket_max_jp: usize,
        inact_flat: &InactHpFlat,
        out3: &mut [f64],
    ) {
        let prof_t3 = super::sdt_prof();
        let tp_t3_0 = prof_t3.then(std::time::Instant::now);
        let h = self.core.hbar();
        let cs = h.cs;
        let nv = cs.virt_indices.len();
        let nc = cs.core_indices.len();
        let jw = self.jw();
        let inact = &self.inact_q3;
        let n_p_k = inact.particles.len();
        let n_inact = inact.hole_pairs.len();
        let n_hp_b = self.bra.t3_basis.hole_pairs.len();
        let n_bra_pp = bra_flat.p_pairs.len();
        let n_ket_pp = ket_p_pairs.len();
        let n_inact_ha = inact_flat.h_ang_list.len();
        let n_act_ha = bra_flat.h_ang_list.len();
        let max_jh_all = inact_flat.max_jh.max(bra_flat.max_jh);
        let n_jh_all = max_jh_all + 1;
        let ket_pp_to_bra_pp: Vec<Option<u32>> =
            ket_p_pairs.iter().map(|pp| bra_flat.p_pair_map.get(pp).copied()).collect();

        let j2_u8 = |orb: usize| (2.0 * cs.orbs[orb].j).round() as u8;
        let c_par: Vec<u8> = cs.core_indices.iter().map(|&c| (cs.orbs[c].l % 2) as u8).collect();
        let v_par: Vec<u8> = cs.virt_indices.iter().map(|&v| (cs.orbs[v].l % 2) as u8).collect();
        let c_j2: Vec<u8> = cs.core_indices.iter().map(|&c| j2_u8(c)).collect();
        let v_j2: Vec<u8> = cs.virt_indices.iter().map(|&v| j2_u8(v)).collect();
        let max_jc2 = c_j2.iter().copied().max().unwrap_or(0) as usize;
        let max_jv2 = v_j2.iter().copied().max().unwrap_or(0) as usize;
        let max_j0_2 = 2 * bra_flat.max_jp.max(ket_max_jp) + max_jc2;
        let n_j0_slots = max_j0_2 / 2 + 1;
        let max_j0_int = (max_jv2 + max_jc2) / 2;
        let n_j0_int = max_j0_int + 1;

        // Unique core/virt j2 tables for compact 3-body angular arrays.
        let mut jc_list: Vec<u8> = Vec::new();
        let mut orb_jc_id = vec![0u8; nc];
        for (i, &j2) in c_j2.iter().enumerate() {
            let id = match jc_list.iter().position(|&x| x == j2) {
                Some(p) => p,
                None => {
                    jc_list.push(j2);
                    jc_list.len() - 1
                }
            };
            orb_jc_id[i] = id as u8;
        }
        let n_jc = jc_list.len();
        let mut jv_list: Vec<u8> = Vec::new();
        let mut orb_jv_id = vec![0u8; nv];
        for (i, &j2) in v_j2.iter().enumerate() {
            let id = match jv_list.iter().position(|&x| x == j2) {
                Some(p) => p,
                None => {
                    jv_list.push(j2);
                    jv_list.len() - 1
                }
            };
            orb_jv_id[i] = id as u8;
        }
        let n_jv = jv_list.len();

        // Active (pi_k, ih) entries with nonzero q3 (exact: exclude only (np==2, nh==2)).
        let mut nz_by_p: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_p_k];
        let mut ih_active = vec![false; n_inact];
        for pi_k in 0..n_p_k {
            let base = pi_k * n_inact;
            for ih in 0..n_inact {
                if !inact.is_coupled_inactive_state(pi_k, ih) {
                    continue;
                }
                let yv = q3_flat[base + ih];
                if yv != 0.0 {
                    nz_by_p[pi_k].push((ih, yv));
                    ih_active[ih] = true;
                }
            }
        }

        // (a1) OO sub-term lookup rows (`p_b == p_k`, inactive holes only).
        let tp_t3_prep = prof_t3.then(std::time::Instant::now);
        let oo_rows = self.build_oo_rows();

        // (a2) Particle part: `(W_vvvv + F_vv(1) + F_vv(2) + T_2 g_oovv) - F_vv(r)` (`h_b == h_k`,
        // inactive particle triples only). Skipped when `active.is_full_virt`.
        if !self.core.active().is_full_virt {
            let mut act_virt_mask = vec![false; cs.orbs.len()];
            for &v in &self.core.active().active_virt_ids {
                act_virt_mask[v] = true;
            }
            let mut ch_cols: HashMap<usize, (usize, HashMap<(usize, usize, i32), usize>)> =
                HashMap::default();
            let mut ch_entries: HashMap<usize, Vec<(usize, usize, f64)>> = HashMap::default();
            let mut p_spec_ket: HashMap<(usize, usize, usize, usize, i32), HashMap<usize, f64>> =
                HashMap::default();
            for (pi_k, nz) in nz_by_p.iter().enumerate() {
                if nz.is_empty() || inact.p_is_active[pi_k] {
                    continue;
                }
                let p_k = &inact.particles[pi_k];
                for &(ih, qv) in nz {
                    let Some(hb_idx) = inact.hp_to_bra_h[ih] else {
                        continue;
                    };
                    for pp in &p_k.peel {
                        if act_virt_mask[pp.p] && act_virt_mask[pp.q] {
                            *p_spec_ket
                                .entry((hb_idx, pp.p, pp.q, pp.j, p_k.j2))
                                .or_default()
                                .entry(pp.spectator)
                                .or_insert(0.0) += pp.weight * qv;
                        }
                        if !act_virt_mask[pp.spectator] {
                            continue;
                        }
                        let (ch, row_k, rows) = h.ladders.particle_row(pp.j, pp.p, pp.q);
                        let entry = ch_cols.entry(ch).or_insert_with(|| (rows, HashMap::default()));
                        let next = entry.1.len();
                        let col = *entry.1.entry((hb_idx, pp.spectator, p_k.j2)).or_insert(next);
                        ch_entries.entry(ch).or_default().push((row_k, col, pp.weight * qv));
                    }
                }
            }
            if !ch_cols.is_empty() {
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
                let part_eval = |st: &super::basis::Ea3p2hState| -> f64 {
                    let p_b = &self.bra.t3_basis.particles[st.p_idx];
                    let mut acc = 0.0;
                    for pp_b in &p_b.peel {
                        let (ch, row_b, _) = h.ladders.particle_row(pp_b.j, pp_b.p, pp_b.q);
                        if let Some((col_map, y_mat)) = ch_out.get(&ch) {
                            if let Some(&col) = col_map.get(&(st.h_idx, pp_b.spectator, p_b.j2)) {
                                acc += pp_b.weight * y_mat[(row_b, col)];
                            }
                        }
                        if let Some(rmap) =
                            p_spec_ket.get(&(st.h_idx, pp_b.p, pp_b.q, pp_b.j, p_b.j2))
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
                out3.par_iter_mut()
                    .zip(self.bra.t3_basis.states.par_iter())
                    .for_each(|(dst, st)| *dst += part_eval(st));
                #[cfg(target_arch = "wasm32")]
                for (dst, st) in out3.iter_mut().zip(self.bra.t3_basis.states.iter()) {
                    *dst += part_eval(st);
                }
            }
        }

        // (b) PH ring sub-term: precompute bra active masks, compact w9_ket_nz, and sliced GEMM per (kph, par_rs).
        let tp_t3_part = prof_t3.then(std::time::Instant::now);
        // Build exact `bra_virt_pos` / `bra_core_pos` masks from `bra_flat` (`hi_pos` unfiltered!).
        let mut bra_virt_pos = vec![false; nv];
        for p_list in &bra_flat.p_peels {
            for &(_, r_pos, ..) in p_list {
                bra_virt_pos[r_pos as usize] = true;
            }
        }
        let mut bra_core_pos = vec![false; nc];
        for h_list in &bra_flat.h_legs {
            for &(_, hs_pos, ..) in h_list {
                bra_core_pos[hs_pos as usize] = true;
            }
        }
        let n_kph = cs.k_max + 1;
        let mut active_kph_par: Vec<(usize, usize)> = Vec::new();
        for kph in 0..n_kph {
            for par_rs in 0..2 {
                if h.core.hbar.w_ph_bar[kph][par_rs].mat().nrows() > 0 {
                    active_kph_par.push((kph, par_rs));
                }
            }
        }
        let build_w9_ph_table = |p_ang_list: &[(i32, usize, u8)],
                                 h_ang_list: &[(usize, u8, u8)],
                                 kph: usize|
         -> Vec<f64> {
            let n_pa = p_ang_list.len();
            let n_ha = h_ang_list.len();
            let mut tbl = vec![0.0_f64; n_pa * n_ha * n_j0_slots];
            let hkph = hat(kph as f64);
            for (pa_id, &(p_j2, jp_i, jrb2)) in p_ang_list.iter().enumerate() {
                let big_p = 0.5 * f64::from(p_j2);
                let jp = jp_i as f64;
                let jr = 0.5 * f64::from(jrb2);
                let pref = phase(jp + jr - big_p) * hat(big_p) * hkph;
                for (ha_id, &(hp_jh, js2, jhs2)) in h_ang_list.iter().enumerate() {
                    let big_h = hp_jh as f64;
                    let js = 0.5 * f64::from(js2);
                    let jhs = 0.5 * f64::from(jhs2);
                    let kph_lo = (jr - js).abs().round() as usize;
                    let kph_hi = (jr + js).round() as usize;
                    if kph < kph_lo || kph > kph_hi {
                        continue;
                    }
                    let j0_2_lo = ((jp - jhs).abs() * 2.0).round() as usize;
                    let j0_2_hi = ((jp + jhs) * 2.0).round() as usize;
                    let base = (pa_id * n_ha + ha_id) * n_j0_slots;
                    for j0_2 in (j0_2_lo..=j0_2_hi).step_by(2) {
                        let j0 = 0.5 * j0_2 as f64;
                        if !triangle(j0, kph as f64, jw) {
                            continue;
                        }
                        tbl[base + j0_2 / 2] = pref
                            * hat(big_h)
                            * hat(j0)
                            * wigner9j(jr, jp, big_p, js, jhs, big_h, kph as f64, j0, jw);
                    }
                }
            }
            tbl
        };
        let w9_ket_by_kph: Vec<Vec<f64>> = (0..n_kph)
            .map(|kph| build_w9_ph_table(ket_p_ang, &inact_flat.h_ang_list, kph))
            .collect();
        let n_ket_pa = ket_p_ang.len();
        let w9_ket_nz: Vec<Vec<Vec<(u8, f64)>>> = w9_ket_by_kph
            .iter()
            .map(|w9_k| {
                let mut per_pa_ha = vec![Vec::new(); n_ket_pa * n_inact_ha];
                for pa_id in 0..n_ket_pa {
                    for ha_id in 0..n_inact_ha {
                        let base = (pa_id * n_inact_ha + ha_id) * n_j0_slots;
                        let dst = &mut per_pa_ha[pa_id * n_inact_ha + ha_id];
                        for j0_slot in 0..n_j0_slots {
                            let c9 = w9_k[base + j0_slot];
                            if c9 != 0.0 {
                                dst.push((j0_slot as u8, c9));
                            }
                        }
                    }
                }
                per_pa_ha
            })
            .collect();
        let w9_bra_by_kph: Vec<Vec<f64>> = (0..n_kph)
            .map(|kph| build_w9_ph_table(&bra_flat.p_ang_list, &bra_flat.h_ang_list, kph))
            .collect();
        // Compact nonzero `(kph, j0_slot, c9)` lists per `(pa_id, ha_id)` for fast `bra_eval`.
        let n_bra_pa = bra_flat.p_ang_list.len();
        let mut w9_bra_nz: Vec<Vec<(u8, u8, f64)>> = vec![Vec::new(); n_bra_pa * n_act_ha];
        for (kph, w9_k) in w9_bra_by_kph.iter().enumerate() {
            for pa_id in 0..n_bra_pa {
                for ha_id in 0..n_act_ha {
                    let base = (pa_id * n_act_ha + ha_id) * n_j0_slots;
                    let slot = &mut w9_bra_nz[pa_id * n_act_ha + ha_id];
                    for j0_slot in 0..n_j0_slots {
                        let c9 = w9_k[base + j0_slot];
                        if c9 != 0.0 {
                            slot.push((kph as u8, j0_slot as u8, c9));
                        }
                    }
                }
            }
        }

        let raw_spec_len = n_bra_pp * nc * n_j0_slots;
        let build_ph_block = |(kph, par_rs): (usize, usize)| -> Option<PhCrossBlock> {
            let ph = &h.core.hbar.w_ph_bar[kph][par_rs];
            let n_rows = ph.mat().nrows();
            let n_ph = ph.mat().ncols();
            let row_of = ph.row_of();
            let mut row_map = vec![u32::MAX; n_rows];
            let mut bra_rows: Vec<usize> = Vec::new();
            for (s_pos, &s_act) in bra_core_pos.iter().enumerate() {
                if !s_act {
                    continue;
                }
                let s_base = s_pos * nv;
                for (r_pos, &r_act) in bra_virt_pos.iter().enumerate() {
                    if !r_act {
                        continue;
                    }
                    let row = row_of[s_base + r_pos];
                    if row != usize::MAX && row_map[row] == u32::MAX {
                        row_map[row] = bra_rows.len() as u32;
                        bra_rows.push(row);
                    }
                }
            }
            if bra_rows.is_empty() {
                return None;
            }
            let w9_nz = &w9_ket_nz[kph];
            let mut spec_slot = vec![u32::MAX; raw_spec_len];
            let mut n_specs = 0usize;
            let mut entries: Vec<(u32, u32, f64)> = Vec::new();
            for (pi_k, nz) in nz_by_p.iter().enumerate() {
                if nz.is_empty() {
                    continue;
                }
                for &(pp_id_k, r_pos, pa_id, _, wp) in &ket_p_peels[pi_k] {
                    let Some(pp_id_b) = ket_pp_to_bra_pp[pp_id_k as usize] else {
                        continue;
                    };
                    let lr = v_par[r_pos as usize];
                    let pp_base = pp_id_b as usize * nc;
                    let w9_pa = pa_id as usize * n_inact_ha;
                    for &(ih, yv) in nz {
                        let yp = yv * wp;
                        for &(s_pos, hs_pos, ha_id, wh) in &inact_flat.h_legs[ih] {
                            if !bra_core_pos[hs_pos as usize]
                                || usize::from(lr ^ c_par[s_pos as usize]) != par_rs
                            {
                                continue;
                            }
                            let col = row_of[s_pos as usize * nv + r_pos as usize];
                            if col == usize::MAX {
                                continue;
                            }
                            let c9_list = &w9_nz[w9_pa + ha_id as usize];
                            if c9_list.is_empty() {
                                continue;
                            }
                            let sp_base = (pp_base + hs_pos as usize) * n_j0_slots;
                            let ypw = yp * wh;
                            for &(j0_slot, c9) in c9_list {
                                let raw = sp_base + j0_slot as usize;
                                let si = if spec_slot[raw] == u32::MAX {
                                    let s = n_specs as u32;
                                    spec_slot[raw] = s;
                                    n_specs += 1;
                                    s
                                } else {
                                    spec_slot[raw]
                                };
                                entries.push((si, col as u32, ypw * c9));
                            }
                        }
                    }
                }
            }
            if n_specs == 0 {
                return None;
            }
            let mut ket_mat = Mat::<f64>::zeros(n_ph, n_specs);
            for (si, col, v) in entries {
                ket_mat[(col as usize, si as usize)] += v;
            }
            let ph_bra = Mat::from_fn(bra_rows.len(), n_ph, |r, c| ph.mat()[(bra_rows[r], c)]);
            let prod = matmul(&ph_bra, &ket_mat);
            Some(PhCrossBlock { spec_slot, row_map, mat: prod })
        };
        #[cfg(not(target_arch = "wasm32"))]
        let built_blocks: Vec<((usize, usize), Option<PhCrossBlock>)> =
            active_kph_par.par_iter().map(|&kp| (kp, build_ph_block(kp))).collect();
        #[cfg(target_arch = "wasm32")]
        let built_blocks: Vec<((usize, usize), Option<PhCrossBlock>)> =
            active_kph_par.iter().map(|&kp| (kp, build_ph_block(kp))).collect();
        let mut ph_blocks: Vec<Option<PhCrossBlock>> = (0..n_kph * 2).map(|_| None).collect();
        for ((kph, par_rs), blk) in built_blocks {
            ph_blocks[kph * 2 + par_rs] = blk;
        }

        // (c) PPH 3-body sub-term: sparse g (over ket_p_pairs) / t2 (over bra_p_pairs).
        let tp_t3_ph = prof_t3.then(std::time::Instant::now);
        let mut g_pph_sparse: Vec<Vec<(u16, u8, f64)>> = vec![Vec::new(); n_ket_pp * nc];
        for (pp_id, &(p, q, jp)) in ket_p_pairs.iter().enumerate() {
            let pp_par = (cs.orbs[p].l + cs.orbs[q].l) % 2;
            let jpf = jp as f64;
            let hjp = hat(jpf);
            for (s_pos, &s_orb) in cs.core_indices.iter().enumerate() {
                let js = cs.orbs[s_orb].j;
                let ls = cs.orbs[s_orb].l;
                let slot = pp_id * nc + s_pos;
                for (hi_pos, &h_int) in cs.core_indices.iter().enumerate() {
                    let jhi = cs.orbs[h_int].j;
                    if !(pp_par + ls + cs.orbs[h_int].l).is_multiple_of(2)
                        || !triangle(jpf, js, jhi)
                    {
                        continue;
                    }
                    let inv_n = 1.0 / pair_norm(h_int, s_orb);
                    let ph_f = phase(jpf + js - jhi + 1.0) * (hjp / hat(jhi)) * inv_n;
                    let g = h.ladders.oovv(jp, h_int, s_orb, p, q);
                    if g != 0.0 {
                        g_pph_sparse[slot].push((hi_pos as u16, orb_jc_id[hi_pos], ph_f * g));
                    }
                }
            }
        }
        let mut t2_pph_sparse: Vec<Vec<(u16, u8, f64)>> = vec![Vec::new(); n_bra_pp * nc];
        for (pp_id, &(p, q, jp)) in bra_flat.p_pairs.iter().enumerate() {
            let pp_par = (cs.orbs[p].l + cs.orbs[q].l) % 2;
            let jpf = jp as f64;
            let hjp = hat(jpf);
            for (s_pos, &s_orb) in cs.core_indices.iter().enumerate() {
                let js = cs.orbs[s_orb].j;
                let ls = cs.orbs[s_orb].l;
                let slot = pp_id * nc + s_pos;
                for (hi_pos, &h_int) in cs.core_indices.iter().enumerate() {
                    let jhi = cs.orbs[h_int].j;
                    if !(pp_par + ls + cs.orbs[h_int].l).is_multiple_of(2)
                        || !triangle(jpf, js, jhi)
                    {
                        continue;
                    }
                    let inv_n = 1.0 / pair_norm(h_int, s_orb);
                    let ph_f = phase(jpf + js - jhi + 1.0) * (hjp / hat(jhi)) * inv_n;
                    let t = h.ladders.t2(jp, p, q, h_int, s_orb);
                    if t != 0.0 {
                        t2_pph_sparse[slot].push((hi_pos as u16, orb_jc_id[hi_pos], ph_f * t));
                    }
                }
            }
        }
        let build_w9_pph =
            |p_ang_list: &[(i32, usize, u8)], h_ang_list: &[(usize, u8, u8)]| -> Vec<f64> {
                let n_pa = p_ang_list.len();
                let n_ha = h_ang_list.len();
                let mut tbl = vec![0.0_f64; n_pa * n_ha * n_jc * n_j0_int];
                for (pa_id, &(p_j2, jp_i, jrb2)) in p_ang_list.iter().enumerate() {
                    let big_p = 0.5 * f64::from(p_j2);
                    let jp = jp_i as f64;
                    let jr = 0.5 * f64::from(jrb2);
                    let h_p = hat(big_p);
                    for (ha_id, &(hp_jh, js2, jhs2)) in h_ang_list.iter().enumerate() {
                        let big_h = hp_jh as f64;
                        let js = 0.5 * f64::from(js2);
                        let jhs = 0.5 * f64::from(jhs2);
                        let h_ph = h_p * hat(big_h);
                        let j0_lo_base = (jr - jhs).abs().round() as usize;
                        let j0_hi_base = (jr + jhs).round() as usize;
                        for (jc_id, &jhi2) in jc_list.iter().enumerate() {
                            let jhi = 0.5 * f64::from(jhi2);
                            if !triangle(jp, js, jhi) {
                                continue;
                            }
                            let j0_lo = j0_lo_base.max((jhi - jw).abs().round() as usize);
                            let j0_hi = j0_hi_base.min((jhi + jw).round() as usize).min(max_j0_int);
                            let base = ((pa_id * n_ha + ha_id) * n_jc + jc_id) * n_j0_int;
                            let h_phi = h_ph * hat(jhi);
                            for j0 in j0_lo..=j0_hi {
                                let j0f = j0 as f64;
                                tbl[base + j0] = h_phi
                                    * hat(j0f)
                                    * wigner9j(jp, jr, big_p, js, jhs, big_h, jhi, j0f, jw);
                            }
                        }
                    }
                }
                tbl
            };
        let w9_pph_ket = build_w9_pph(ket_p_ang, &inact_flat.h_ang_list);
        let w9_pph_bra = build_w9_pph(&bra_flat.p_ang_list, &bra_flat.h_ang_list);
        let mut w9_pph_bra_nz: Vec<Vec<(u8, f64)>> = vec![Vec::new(); n_bra_pa * n_act_ha * n_jc];
        for idx in 0..(n_bra_pa * n_act_ha * n_jc) {
            let base = idx * n_j0_int;
            let dst = &mut w9_pph_bra_nz[idx];
            for j0 in 0..n_j0_int {
                let w9 = w9_pph_bra[base + j0];
                if w9 != 0.0 {
                    dst.push((j0 as u8, w9));
                }
            }
        }
        let pph_len = ((nv * nc) * n_j0_int) * nc;
        let eval_pph_p = |mut acc: Vec<f64>, (pi_k, nz): (usize, &Vec<(usize, f64)>)| {
            if nz.is_empty() {
                return acc;
            }
            for &(pp_id_k, r_pos, pa_id, _, wp) in &ket_p_peels[pi_k] {
                if !bra_virt_pos[r_pos as usize] {
                    continue;
                }
                let pp_base = pp_id_k as usize * nc;
                let r_base = r_pos as usize * nc;
                for &(ih, yv) in nz {
                    let yp = yv * wp;
                    for &(s_pos, hs_pos, ha_id, wh) in &inact_flat.h_legs[ih] {
                        if !bra_core_pos[hs_pos as usize] {
                            continue;
                        }
                        let g_list = &g_pph_sparse[pp_base + s_pos as usize];
                        if g_list.is_empty() {
                            continue;
                        }
                        let ypw = yp * wh;
                        let dst_base = (r_base + hs_pos as usize) * n_j0_int;
                        let w9_ha = (pa_id as usize * n_inact_ha + ha_id as usize) * n_jc;
                        for &(hi_pos, jhi_id, gw) in g_list {
                            let w9_base = (w9_ha + jhi_id as usize) * n_j0_int;
                            let ypwg = ypw * gw;
                            for j0 in 0..n_j0_int {
                                let w9 = w9_pph_ket[w9_base + j0];
                                if w9 != 0.0 {
                                    acc[(dst_base + j0) * nc + hi_pos as usize] += ypwg * w9;
                                }
                            }
                        }
                    }
                }
            }
            acc
        };
        let pph_ket = fold_bounded_scratch(pph_len, &nz_by_p, eval_pph_p);

        // (d) PHH 3-body sub-term: sparse g/t2 tables + flat phh_ket array.
        let tp_t3_pph = prof_t3.then(std::time::Instant::now);
        let mut r_pos_needed = vec![false; nv];
        for (pi_k, nz) in nz_by_p.iter().enumerate() {
            if nz.is_empty() {
                continue;
            }
            for &(pp_id_k, r_pos, ..) in &ket_p_peels[pi_k] {
                if ket_pp_to_bra_pp[pp_id_k as usize].is_some() {
                    r_pos_needed[r_pos as usize] = true;
                }
            }
        }
        let mut g_phh_sparse: Vec<Vec<(u16, u8, f64)>> = vec![Vec::new(); n_inact * nv];
        for (ih, &hp_k) in inact.hole_pairs.iter().enumerate() {
            if !ih_active[ih] {
                continue;
            }
            let big_hk = hp_k.jh as f64;
            let h_hk = hat(big_hk);
            let par_k = usize::from(inact_flat.hp_par[ih]);
            for (r_pos, &r_orb) in cs.virt_indices.iter().enumerate() {
                if !r_pos_needed[r_pos] {
                    continue;
                }
                let jr = cs.orbs[r_orb].j;
                let lr = cs.orbs[r_orb].l;
                let list = &mut g_phh_sparse[ih * nv + r_pos];
                for (e_pos, &e_int) in cs.virt_indices.iter().enumerate() {
                    let jei = cs.orbs[e_int].j;
                    if !(par_k + lr + cs.orbs[e_int].l).is_multiple_of(2)
                        || !triangle(big_hk, jr, jei)
                    {
                        continue;
                    }
                    let g = h.ladders.oovv(hp_k.jh, hp_k.i, hp_k.j, e_int, r_orb);
                    if g != 0.0 {
                        let gw = (h_hk / hat(jei)) * (g / pair_norm(e_int, r_orb));
                        list.push((e_pos as u16, orb_jv_id[e_pos], gw));
                    }
                }
            }
        }
        let mut t2_phh_sparse: Vec<Vec<(u16, u8, f64)>> = vec![Vec::new(); n_hp_b * nv];
        for (h_idx, &hp_b) in self.bra.t3_basis.hole_pairs.iter().enumerate() {
            let big_hb = hp_b.jh as f64;
            let h_hb = hat(big_hb);
            let par_b = (cs.orbs[hp_b.i].l + cs.orbs[hp_b.j].l) % 2;
            for (r_pos, &r_orb) in cs.virt_indices.iter().enumerate() {
                let jr = cs.orbs[r_orb].j;
                let lr = cs.orbs[r_orb].l;
                let list = &mut t2_phh_sparse[h_idx * nv + r_pos];
                for (e_pos, &e_int) in cs.virt_indices.iter().enumerate() {
                    let jei = cs.orbs[e_int].j;
                    if !(par_b + lr + cs.orbs[e_int].l).is_multiple_of(2)
                        || !triangle(big_hb, jr, jei)
                    {
                        continue;
                    }
                    let t = h.ladders.t2(hp_b.jh, e_int, r_orb, hp_b.i, hp_b.j);
                    if t != 0.0 {
                        let tw = (h_hb / hat(jei)) * (t / pair_norm(e_int, r_orb));
                        list.push((e_pos as u16, orb_jv_id[e_pos], tw));
                    }
                }
            }
        }
        let build_w6_phh = |p_ang_list: &[(i32, usize, u8)]| -> Vec<f64> {
            let mut tbl = vec![0.0_f64; p_ang_list.len() * n_jh_all * n_jv];
            for (pa_id, &(p_j2, jp_i, jrb2)) in p_ang_list.iter().enumerate() {
                let big_p = 0.5 * f64::from(p_j2);
                let jp = jp_i as f64;
                let jr = 0.5 * f64::from(jrb2);
                let h_p = hat(big_p);
                for jh in 0..n_jh_all {
                    let big_h = jh as f64;
                    let base = (pa_id * n_jh_all + jh) * n_jv;
                    for (jei_id, &jei2) in jv_list.iter().enumerate() {
                        let jei = 0.5 * f64::from(jei2);
                        if !triangle(big_h, jr, jei) || !triangle(jp, jei, jw) {
                            continue;
                        }
                        tbl[base + jei_id] = phase(jp + jr + big_h + jw)
                            * h_p
                            * hat(jei)
                            * wigner6j(jp, jr, big_p, big_h, jw, jei);
                    }
                }
            }
            tbl
        };
        let w6_phh_ket = build_w6_phh(ket_p_ang);
        let w6_phh_bra = build_w6_phh(&bra_flat.p_ang_list);
        let phh_len = n_bra_pp * nv;
        let eval_phh_p = |mut acc: Vec<f64>, (pi_k, nz): (usize, &Vec<(usize, f64)>)| {
            if nz.is_empty() {
                return acc;
            }
            for &(pp_id_k, r_pos, pa_id, _, wp) in &ket_p_peels[pi_k] {
                let Some(pp_id_b) = ket_pp_to_bra_pp[pp_id_k as usize] else {
                    continue;
                };
                let dst_base = pp_id_b as usize * nv;
                for &(ih, yv) in nz {
                    let g_list = &g_phh_sparse[ih * nv + r_pos as usize];
                    if g_list.is_empty() {
                        continue;
                    }
                    let ypw = yv * wp;
                    let w6_base = (pa_id as usize * n_jh_all + inact_flat.hp_jh[ih]) * n_jv;
                    for &(e_pos, jei_id, gw) in g_list {
                        let w6 = w6_phh_ket[w6_base + jei_id as usize];
                        if w6 != 0.0 {
                            acc[dst_base + e_pos as usize] += ypw * w6 * gw;
                        }
                    }
                }
            }
            acc
        };
        let phh_ket = fold_bounded_scratch(phh_len, &nz_by_p, eval_phh_p);
        let tp_t3_phh = prof_t3.then(std::time::Instant::now);

        // Parallel zero-HashMap bra gather loop.
        let bra_eval = |st: &super::basis::Ea3p2hState| -> f64 {
            let mut acc = 0.0;
            if let Some(pi_k) = inact.bra_p_to_p[st.p_idx] {
                let q3_p_base = pi_k * n_inact;
                for &(ih, m) in &oo_rows[st.h_idx] {
                    let yv = q3_flat[q3_p_base + ih];
                    if yv != 0.0 {
                        acc += m * yv;
                    }
                }
            }
            let h_legs = &bra_flat.h_legs[st.h_idx];
            let jh_b = self.bra.t3_basis.hole_pairs[st.h_idx].jh;
            for &(pp_id, r_pos, pa_id, _, wp) in &bra_flat.p_peels[st.p_idx] {
                let lr = v_par[r_pos as usize];
                let pp_nc = pp_id as usize * nc;
                let pp_nv = pp_id as usize * nv;
                let r_nc = r_pos as usize * nc;
                for &(s_pos, hs_pos, ha_id, wh) in h_legs {
                    let wph = wp * wh;
                    let par_rs = usize::from(lr ^ c_par[s_pos as usize]);
                    let pa_ha = pa_id as usize * n_act_ha + ha_id as usize;
                    let sp_base = (pp_nc + hs_pos as usize) * n_j0_slots;
                    let sr_idx = s_pos as usize * nv + r_pos as usize;
                    for &(kph_u, j0_slot_u, c9) in &w9_bra_nz[pa_ha] {
                        let kph = kph_u as usize;
                        let Some(blk) = &ph_blocks[kph * 2 + par_rs] else {
                            continue;
                        };
                        let row = h.core.hbar.w_ph_bar[kph][par_rs].row_of()[sr_idx];
                        if row == usize::MAX {
                            continue;
                        }
                        let si = blk.spec_slot[sp_base + j0_slot_u as usize];
                        if si != u32::MAX {
                            let b_row = blk.row_map[row];
                            if b_row != u32::MAX {
                                acc += wph * c9 * blk.mat[(b_row as usize, si as usize)];
                            }
                        }
                    }
                    let t_list = &t2_pph_sparse[pp_nc + s_pos as usize];
                    if !t_list.is_empty() {
                        let src_base = (r_nc + hs_pos as usize) * n_j0_int;
                        let w9_pph_ha = pa_ha * n_jc;
                        for &(hi_pos, jhi_id, tw) in t_list {
                            let nz = &w9_pph_bra_nz[w9_pph_ha + jhi_id as usize];
                            if !nz.is_empty() {
                                let wpht = wph * tw;
                                for &(j0_u, w9) in nz {
                                    let kv =
                                        pph_ket[(src_base + j0_u as usize) * nc + hi_pos as usize];
                                    if kv != 0.0 {
                                        acc -= wpht * w9 * kv;
                                    }
                                }
                            }
                        }
                    }
                }
                let t_phh = &t2_phh_sparse[st.h_idx * nv + r_pos as usize];
                if !t_phh.is_empty() {
                    let w6_base = (pa_id as usize * n_jh_all + jh_b) * n_jv;
                    for &(e_pos, jei_id, tw) in t_phh {
                        let kv = phh_ket[pp_nv + e_pos as usize];
                        if kv != 0.0 {
                            let w6 = w6_phh_bra[w6_base + jei_id as usize];
                            if w6 != 0.0 {
                                acc -= wp * w6 * tw * kv;
                            }
                        }
                    }
                }
            }
            acc
        };

        #[cfg(not(target_arch = "wasm32"))]
        out3.par_iter_mut()
            .zip(self.bra.t3_basis.states.par_iter())
            .for_each(|(dst, st)| *dst += bra_eval(st));
        #[cfg(target_arch = "wasm32")]
        for (dst, st) in out3.iter_mut().zip(self.bra.t3_basis.states.iter()) {
            *dst += bra_eval(st);
        }
        if let (Some(t0), Some(tp), Some(tpa), Some(tph), Some(tpph), Some(tphh)) =
            (tp_t3_0, tp_t3_prep, tp_t3_part, tp_t3_ph, tp_t3_pph, tp_t3_phh)
        {
            let tot = t0.elapsed().as_secs_f64() * 1e3;
            if tot > 100.0 {
                eprintln!(
                    "[sdt-prof] t3_sub prep={:.1} part={:.1} ph={:.1} pph={:.1} phh={:.1} bra={:.1} total={tot:.1}",
                    tp.duration_since(t0).as_secs_f64() * 1e3,
                    tpa.duration_since(tp).as_secs_f64() * 1e3,
                    tph.duration_since(tpa).as_secs_f64() * 1e3,
                    tpph.duration_since(tph).as_secs_f64() * 1e3,
                    tphh.duration_since(tpph).as_secs_f64() * 1e3,
                    tphh.elapsed().as_secs_f64() * 1e3,
                );
            }
        }
    }

    fn apply_h33_cross_transpose(&self, l3: &[f64]) -> HashMap<Q3Key, f64> {
        let mut adj_q3 = HashMap::default();
        let inact = &self.inact_q3;
        if inact.is_empty() || self.bra.t3_basis.is_empty() || l3.iter().all(|&v| v == 0.0) {
            return adj_q3;
        }
        let h = self.core.hbar();
        let cs = h.cs;
        let nv = cs.virt_indices.len();
        let nc = cs.core_indices.len();
        let jw = self.jw();
        let bra_flat = flatten_bra_t3_peels(h, self.bra);
        let inact_flat = flatten_inact_hp(h, &inact.hole_pairs);
        let owned_ket_p;
        let (ket_p_pairs, ket_p_ang, ket_p_peels, ket_max_jp) =
            if Arc::ptr_eq(&inact.particles, &self.bra.t3_basis.particles) {
                (
                    &bra_flat.p_pairs[..],
                    &bra_flat.p_ang_list[..],
                    &bra_flat.p_peels[..],
                    bra_flat.max_jp,
                )
            } else {
                owned_ket_p = flatten_particles(h, &inact.particles);
                (
                    &owned_ket_p.p_pairs[..],
                    &owned_ket_p.p_ang_list[..],
                    &owned_ket_p.p_peels[..],
                    owned_ket_p.max_jp,
                )
            };
        let n_p_k = inact.particles.len();
        let n_inact = inact.hole_pairs.len();
        let n_hp_b = self.bra.t3_basis.hole_pairs.len();
        let n_bra_pp = bra_flat.p_pairs.len();
        let n_ket_pp = ket_p_pairs.len();
        let n_inact_ha = inact_flat.h_ang_list.len();
        let n_act_ha = bra_flat.h_ang_list.len();
        let max_jh_all = inact_flat.max_jh.max(bra_flat.max_jh);
        let n_jh_all = max_jh_all + 1;
        let par_w = usize::from(self.bra.t3_basis.parity);
        let ket_pp_to_bra_pp: Vec<Option<u32>> =
            ket_p_pairs.iter().map(|pp| bra_flat.p_pair_map.get(pp).copied()).collect();

        let j2_u8 = |orb: usize| (2.0 * cs.orbs[orb].j).round() as u8;
        let c_par: Vec<u8> = cs.core_indices.iter().map(|&c| (cs.orbs[c].l % 2) as u8).collect();
        let v_par: Vec<u8> = cs.virt_indices.iter().map(|&v| (cs.orbs[v].l % 2) as u8).collect();
        let c_j2: Vec<u8> = cs.core_indices.iter().map(|&c| j2_u8(c)).collect();
        let v_j2: Vec<u8> = cs.virt_indices.iter().map(|&v| j2_u8(v)).collect();
        let max_jc2 = c_j2.iter().copied().max().unwrap_or(0) as usize;
        let max_jv2 = v_j2.iter().copied().max().unwrap_or(0) as usize;
        let max_j0_2 = 2 * bra_flat.max_jp.max(ket_max_jp) + max_jc2;
        let n_j0_slots = max_j0_2 / 2 + 1;
        let max_j0_int = (max_jv2 + max_jc2) / 2;
        let n_j0_int = max_j0_int + 1;

        let mut jc_list: Vec<u8> = Vec::new();
        let mut orb_jc_id = vec![0u8; nc];
        for (i, &j2) in c_j2.iter().enumerate() {
            let id = match jc_list.iter().position(|&x| x == j2) {
                Some(p) => p,
                None => {
                    jc_list.push(j2);
                    jc_list.len() - 1
                }
            };
            orb_jc_id[i] = id as u8;
        }
        let n_jc = jc_list.len();
        let mut jv_list: Vec<u8> = Vec::new();
        let mut orb_jv_id = vec![0u8; nv];
        for (i, &j2) in v_j2.iter().enumerate() {
            let id = match jv_list.iter().position(|&x| x == j2) {
                Some(p) => p,
                None => {
                    jv_list.push(j2);
                    jv_list.len() - 1
                }
            };
            orb_jv_id[i] = id as u8;
        }
        let n_jv = jv_list.len();

        let nz_states: Vec<(usize, f64)> =
            l3.iter().copied().enumerate().filter(|&(_, v)| v != 0.0).collect();

        // (a1) OO transpose into `adj_q3_flat` (`p_b == p_k`, inactive holes only).
        let oo_rows = self.build_oo_rows();
        let mut adj_q3_flat = vec![0.0_f64; n_p_k * n_inact];
        for &(row, lv) in &nz_states {
            let st = &self.bra.t3_basis.states[row];
            let Some(pi_k) = inact.bra_p_to_p[st.p_idx] else {
                continue;
            };
            let base = pi_k * n_inact;
            for &(ih, m) in &oo_rows[st.h_idx] {
                adj_q3_flat[base + ih] += lv * m;
            }
        }

        // (a2) Particle transpose: `((W_vvvv + F_vv(1) + F_vv(2) + T_2 g_oovv) - F_vv(r))^T`
        // (`h_b == h_k`, inactive particle triples only). Skipped when `active.is_full_virt`.
        if !self.core.active().is_full_virt {
            let mut ch_cols: HashMap<usize, (usize, HashMap<(usize, usize, i32), usize>)> =
                HashMap::default();
            let mut ch_entries: HashMap<usize, Vec<(usize, usize, f64)>> = HashMap::default();
            let mut p_spec_bra: HashMap<(usize, usize, usize, usize, i32), HashMap<usize, f64>> =
                HashMap::default();
            for &(st_row, lv) in &nz_states {
                let st = &self.bra.t3_basis.states[st_row];
                if inact.bra_h_to_ih[st.h_idx].is_none() {
                    continue;
                }
                let p_b = &self.bra.t3_basis.particles[st.p_idx];
                for pp_b in &p_b.peel {
                    let (ch, row_b, rows) = h.ladders.particle_row(pp_b.j, pp_b.p, pp_b.q);
                    let entry = ch_cols.entry(ch).or_insert_with(|| (rows, HashMap::default()));
                    let next = entry.1.len();
                    let col = *entry.1.entry((st.h_idx, pp_b.spectator, p_b.j2)).or_insert(next);
                    ch_entries.entry(ch).or_default().push((row_b, col, pp_b.weight * lv));
                    *p_spec_bra
                        .entry((st.h_idx, pp_b.p, pp_b.q, pp_b.j, p_b.j2))
                        .or_default()
                        .entry(pp_b.spectator)
                        .or_insert(0.0) += pp_b.weight * lv;
                }
            }
            if !ch_cols.is_empty() {
                let mut ch_out: HashMap<usize, (HashMap<(usize, usize, i32), usize>, Mat<f64>)> =
                    HashMap::with_capacity_and_hasher(ch_cols.len(), Default::default());
                for (ch, (rows, col_map)) in ch_cols {
                    let ncols = col_map.len();
                    let mut x_mat = Mat::<f64>::zeros(rows, ncols);
                    for (row_b, col, v) in ch_entries.remove(&ch).unwrap_or_default() {
                        x_mat[(row_b, col)] += v;
                    }
                    let mut y_mat = Mat::<f64>::zeros(rows, ncols);
                    h.ladders.particle_action(ch, &x_mat, &mut y_mat, true);
                    ch_out.insert(ch, (col_map, y_mat));
                }
                let active_bra_h: Vec<(usize, usize)> = inact
                    .bra_h_to_ih
                    .iter()
                    .enumerate()
                    .filter_map(|(hb, ih_opt)| ih_opt.map(|ih| (hb, ih)))
                    .collect();
                let pull_part = |pi_k: usize, dst: &mut [f64]| {
                    if inact.p_is_active[pi_k] {
                        return;
                    }
                    let p_k = &inact.particles[pi_k];
                    let p_par = usize::from(inact.p_parity[pi_k]);
                    let big_pk = 0.5 * f64::from(p_k.j2);
                    for &(hb_idx, ih) in &active_bra_h {
                        if (p_par + usize::from(inact_flat.hp_par[ih])) % 2 != par_w {
                            continue;
                        }
                        if !triangle(big_pk, inact_flat.hp_jh[ih] as f64, jw) {
                            continue;
                        }
                        let mut acc = 0.0;
                        for pp_k in &p_k.peel {
                            let (ch, row_k, _) = h.ladders.particle_row(pp_k.j, pp_k.p, pp_k.q);
                            if let Some((col_map, y_mat)) = ch_out.get(&ch) {
                                if let Some(&col) = col_map.get(&(hb_idx, pp_k.spectator, p_k.j2)) {
                                    acc += pp_k.weight * y_mat[(row_k, col)];
                                }
                            }
                            if let Some(rmap) =
                                p_spec_bra.get(&(hb_idx, pp_k.p, pp_k.q, pp_k.j, p_k.j2))
                            {
                                let kap_k = cs.orbs[pp_k.spectator].kappa;
                                for (&r_b, &bv) in rmap {
                                    if cs.orbs[r_b].kappa == kap_k {
                                        acc -= pp_k.weight * h.f(r_b, pp_k.spectator) * bv;
                                    }
                                }
                            }
                        }
                        dst[ih] += acc;
                    }
                };
                #[cfg(not(target_arch = "wasm32"))]
                adj_q3_flat
                    .par_chunks_mut(n_inact)
                    .enumerate()
                    .for_each(|(pi_k, dst)| pull_part(pi_k, dst));
                #[cfg(target_arch = "wasm32")]
                for (pi_k, dst) in adj_q3_flat.chunks_mut(n_inact).enumerate() {
                    pull_part(pi_k, dst);
                }
            }
        }

        // (b) PH transpose via `matmul_tr_a` per `(kph, par_rs)`.
        let n_kph = cs.k_max + 1;
        let mut active_kph_par: Vec<(usize, usize)> = Vec::new();
        for kph in 0..n_kph {
            for par_rs in 0..2 {
                if h.core.hbar.w_ph_bar[kph][par_rs].mat().nrows() > 0 {
                    active_kph_par.push((kph, par_rs));
                }
            }
        }
        let build_w9_ph_table = |p_ang_list: &[(i32, usize, u8)],
                                 h_ang_list: &[(usize, u8, u8)],
                                 kph: usize|
         -> Vec<f64> {
            let n_pa = p_ang_list.len();
            let n_ha = h_ang_list.len();
            let mut tbl = vec![0.0_f64; n_pa * n_ha * n_j0_slots];
            let hkph = hat(kph as f64);
            for (pa_id, &(p_j2, jp_i, jrb2)) in p_ang_list.iter().enumerate() {
                let big_p = 0.5 * f64::from(p_j2);
                let jp = jp_i as f64;
                let jr = 0.5 * f64::from(jrb2);
                let pref = phase(jp + jr - big_p) * hat(big_p) * hkph;
                for (ha_id, &(hp_jh, js2, jhs2)) in h_ang_list.iter().enumerate() {
                    let big_h = hp_jh as f64;
                    let js = 0.5 * f64::from(js2);
                    let jhs = 0.5 * f64::from(jhs2);
                    let kph_lo = (jr - js).abs().round() as usize;
                    let kph_hi = (jr + js).round() as usize;
                    if kph < kph_lo || kph > kph_hi {
                        continue;
                    }
                    let j0_2_lo = ((jp - jhs).abs() * 2.0).round() as usize;
                    let j0_2_hi = ((jp + jhs) * 2.0).round() as usize;
                    let base = (pa_id * n_ha + ha_id) * n_j0_slots;
                    for j0_2 in (j0_2_lo..=j0_2_hi).step_by(2) {
                        let j0 = 0.5 * j0_2 as f64;
                        if !triangle(j0, kph as f64, jw) {
                            continue;
                        }
                        tbl[base + j0_2 / 2] = pref
                            * hat(big_h)
                            * hat(j0)
                            * wigner9j(jr, jp, big_p, js, jhs, big_h, kph as f64, j0, jw);
                    }
                }
            }
            tbl
        };
        let w9_bra_by_kph: Vec<Vec<f64>> = (0..n_kph)
            .map(|kph| build_w9_ph_table(&bra_flat.p_ang_list, &bra_flat.h_ang_list, kph))
            .collect();
        let w9_ket_by_kph: Vec<Vec<f64>> = (0..n_kph)
            .map(|kph| build_w9_ph_table(ket_p_ang, &inact_flat.h_ang_list, kph))
            .collect();

        let raw_spec_len = n_bra_pp * nc * n_j0_slots;
        let build_adj_ph_block = |(kph, par_rs): (usize, usize)| -> Option<PhCrossBlock> {
            let ph = &h.core.hbar.w_ph_bar[kph][par_rs];
            let n_ph = ph.mat().nrows();
            let row_of = ph.row_of();
            let w9_b = &w9_bra_by_kph[kph];
            let mut spec_slot = vec![u32::MAX; raw_spec_len];
            let mut n_specs = 0usize;
            let mut entries: Vec<(u32, u32, f64)> = Vec::new();
            for &(st_row, lv) in &nz_states {
                let st = &self.bra.t3_basis.states[st_row];
                let h_legs = &bra_flat.h_legs[st.h_idx];
                for &(pp_id, r_pos, pa_id, _, wp) in &bra_flat.p_peels[st.p_idx] {
                    let lr = v_par[r_pos as usize];
                    let pp_base = pp_id as usize * nc;
                    let lvp = lv * wp;
                    for &(s_pos, hs_pos, ha_id, wh) in h_legs {
                        if usize::from(lr ^ c_par[s_pos as usize]) != par_rs {
                            continue;
                        }
                        let ph_row = row_of[s_pos as usize * nv + r_pos as usize];
                        if ph_row == usize::MAX {
                            continue;
                        }
                        let w9_base = (pa_id as usize * n_act_ha + ha_id as usize) * n_j0_slots;
                        let sp_base = (pp_base + hs_pos as usize) * n_j0_slots;
                        let lvpw = lvp * wh;
                        for j0_slot in 0..n_j0_slots {
                            let c9 = w9_b[w9_base + j0_slot];
                            if c9 == 0.0 {
                                continue;
                            }
                            let raw = sp_base + j0_slot;
                            let si = if spec_slot[raw] == u32::MAX {
                                let s = n_specs as u32;
                                spec_slot[raw] = s;
                                n_specs += 1;
                                s
                            } else {
                                spec_slot[raw]
                            };
                            entries.push((si, ph_row as u32, lvpw * c9));
                        }
                    }
                }
            }
            if n_specs == 0 {
                return None;
            }
            let mut bra_mat = Mat::<f64>::zeros(n_ph, n_specs);
            for (si, ph_row, v) in entries {
                bra_mat[(ph_row as usize, si as usize)] += v;
            }
            let adj_prod = matmul_tr_a(ph.mat(), &bra_mat);
            Some(PhCrossBlock { spec_slot, row_map: Vec::new(), mat: adj_prod })
        };
        #[cfg(not(target_arch = "wasm32"))]
        let built_blocks: Vec<((usize, usize), Option<PhCrossBlock>)> =
            active_kph_par.par_iter().map(|&kp| (kp, build_adj_ph_block(kp))).collect();
        #[cfg(target_arch = "wasm32")]
        let built_blocks: Vec<((usize, usize), Option<PhCrossBlock>)> =
            active_kph_par.iter().map(|&kp| (kp, build_adj_ph_block(kp))).collect();
        let mut adj_ph_blocks: Vec<Option<PhCrossBlock>> = (0..n_kph * 2).map(|_| None).collect();
        for ((kph, par_rs), blk) in built_blocks {
            adj_ph_blocks[kph * 2 + par_rs] = blk;
        }

        // (c) PPH 3-body sparse tables and `adj_pph_ket`.
        let mut g_pph_sparse: Vec<Vec<(u16, u8, f64)>> = vec![Vec::new(); n_ket_pp * nc];
        for (pp_id, &(p, q, jp)) in ket_p_pairs.iter().enumerate() {
            let pp_par = (cs.orbs[p].l + cs.orbs[q].l) % 2;
            let jpf = jp as f64;
            let hjp = hat(jpf);
            for (s_pos, &s_orb) in cs.core_indices.iter().enumerate() {
                let js = cs.orbs[s_orb].j;
                let ls = cs.orbs[s_orb].l;
                let slot = pp_id * nc + s_pos;
                for (hi_pos, &h_int) in cs.core_indices.iter().enumerate() {
                    let jhi = cs.orbs[h_int].j;
                    if !(pp_par + ls + cs.orbs[h_int].l).is_multiple_of(2)
                        || !triangle(jpf, js, jhi)
                    {
                        continue;
                    }
                    let inv_n = 1.0 / pair_norm(h_int, s_orb);
                    let ph_f = phase(jpf + js - jhi + 1.0) * (hjp / hat(jhi)) * inv_n;
                    let g = h.ladders.oovv(jp, h_int, s_orb, p, q);
                    if g != 0.0 {
                        g_pph_sparse[slot].push((hi_pos as u16, orb_jc_id[hi_pos], ph_f * g));
                    }
                }
            }
        }
        let mut t2_pph_sparse: Vec<Vec<(u16, u8, f64)>> = vec![Vec::new(); n_bra_pp * nc];
        for (pp_id, &(p, q, jp)) in bra_flat.p_pairs.iter().enumerate() {
            let pp_par = (cs.orbs[p].l + cs.orbs[q].l) % 2;
            let jpf = jp as f64;
            let hjp = hat(jpf);
            for (s_pos, &s_orb) in cs.core_indices.iter().enumerate() {
                let js = cs.orbs[s_orb].j;
                let ls = cs.orbs[s_orb].l;
                let slot = pp_id * nc + s_pos;
                for (hi_pos, &h_int) in cs.core_indices.iter().enumerate() {
                    let jhi = cs.orbs[h_int].j;
                    if !(pp_par + ls + cs.orbs[h_int].l).is_multiple_of(2)
                        || !triangle(jpf, js, jhi)
                    {
                        continue;
                    }
                    let inv_n = 1.0 / pair_norm(h_int, s_orb);
                    let ph_f = phase(jpf + js - jhi + 1.0) * (hjp / hat(jhi)) * inv_n;
                    let t = h.ladders.t2(jp, p, q, h_int, s_orb);
                    if t != 0.0 {
                        t2_pph_sparse[slot].push((hi_pos as u16, orb_jc_id[hi_pos], ph_f * t));
                    }
                }
            }
        }
        let build_w9_pph =
            |p_ang_list: &[(i32, usize, u8)], h_ang_list: &[(usize, u8, u8)]| -> Vec<f64> {
                let n_pa = p_ang_list.len();
                let n_ha = h_ang_list.len();
                let mut tbl = vec![0.0_f64; n_pa * n_ha * n_jc * n_j0_int];
                for (pa_id, &(p_j2, jp_i, jrb2)) in p_ang_list.iter().enumerate() {
                    let big_p = 0.5 * f64::from(p_j2);
                    let jp = jp_i as f64;
                    let jr = 0.5 * f64::from(jrb2);
                    let h_p = hat(big_p);
                    for (ha_id, &(hp_jh, js2, jhs2)) in h_ang_list.iter().enumerate() {
                        let big_h = hp_jh as f64;
                        let js = 0.5 * f64::from(js2);
                        let jhs = 0.5 * f64::from(jhs2);
                        let h_ph = h_p * hat(big_h);
                        let j0_lo_base = (jr - jhs).abs().round() as usize;
                        let j0_hi_base = (jr + jhs).round() as usize;
                        for (jc_id, &jhi2) in jc_list.iter().enumerate() {
                            let jhi = 0.5 * f64::from(jhi2);
                            if !triangle(jp, js, jhi) {
                                continue;
                            }
                            let j0_lo = j0_lo_base.max((jhi - jw).abs().round() as usize);
                            let j0_hi = j0_hi_base.min((jhi + jw).round() as usize).min(max_j0_int);
                            let base = ((pa_id * n_ha + ha_id) * n_jc + jc_id) * n_j0_int;
                            let h_phi = h_ph * hat(jhi);
                            for j0 in j0_lo..=j0_hi {
                                let j0f = j0 as f64;
                                tbl[base + j0] = h_phi
                                    * hat(j0f)
                                    * wigner9j(jp, jr, big_p, js, jhs, big_h, jhi, j0f, jw);
                            }
                        }
                    }
                }
                tbl
            };
        let w9_pph_bra = build_w9_pph(&bra_flat.p_ang_list, &bra_flat.h_ang_list);
        let w9_pph_ket = build_w9_pph(ket_p_ang, &inact_flat.h_ang_list);

        // (d) PHH 3-body sparse tables and `w6_phh`.
        let mut t2_phh_sparse: Vec<Vec<(u16, u8, f64)>> = vec![Vec::new(); n_hp_b * nv];
        for (h_idx, &hp_b) in self.bra.t3_basis.hole_pairs.iter().enumerate() {
            let big_hb = hp_b.jh as f64;
            let h_hb = hat(big_hb);
            let par_b = (cs.orbs[hp_b.i].l + cs.orbs[hp_b.j].l) % 2;
            for (r_pos, &r_orb) in cs.virt_indices.iter().enumerate() {
                let jr = cs.orbs[r_orb].j;
                let lr = cs.orbs[r_orb].l;
                let list = &mut t2_phh_sparse[h_idx * nv + r_pos];
                for (e_pos, &e_int) in cs.virt_indices.iter().enumerate() {
                    let jei = cs.orbs[e_int].j;
                    if !(par_b + lr + cs.orbs[e_int].l).is_multiple_of(2)
                        || !triangle(big_hb, jr, jei)
                    {
                        continue;
                    }
                    let t = h.ladders.t2(hp_b.jh, e_int, r_orb, hp_b.i, hp_b.j);
                    if t != 0.0 {
                        let tw = (h_hb / hat(jei)) * (t / pair_norm(e_int, r_orb));
                        list.push((e_pos as u16, orb_jv_id[e_pos], tw));
                    }
                }
            }
        }
        let mut g_phh_sparse: Vec<Vec<(u16, u8, f64)>> = vec![Vec::new(); n_inact * nv];
        for (ih, &hp_k) in inact.hole_pairs.iter().enumerate() {
            let big_hk = hp_k.jh as f64;
            let h_hk = hat(big_hk);
            let par_k = usize::from(inact_flat.hp_par[ih]);
            for (r_pos, &r_orb) in cs.virt_indices.iter().enumerate() {
                let jr = cs.orbs[r_orb].j;
                let lr = cs.orbs[r_orb].l;
                let list = &mut g_phh_sparse[ih * nv + r_pos];
                for (e_pos, &e_int) in cs.virt_indices.iter().enumerate() {
                    let jei = cs.orbs[e_int].j;
                    if !(par_k + lr + cs.orbs[e_int].l).is_multiple_of(2)
                        || !triangle(big_hk, jr, jei)
                    {
                        continue;
                    }
                    let g = h.ladders.oovv(hp_k.jh, hp_k.i, hp_k.j, e_int, r_orb);
                    if g != 0.0 {
                        let gw = (h_hk / hat(jei)) * (g / pair_norm(e_int, r_orb));
                        list.push((e_pos as u16, orb_jv_id[e_pos], gw));
                    }
                }
            }
        }
        let build_w6_phh = |p_ang_list: &[(i32, usize, u8)]| -> Vec<f64> {
            let mut tbl = vec![0.0_f64; p_ang_list.len() * n_jh_all * n_jv];
            for (pa_id, &(p_j2, jp_i, jrb2)) in p_ang_list.iter().enumerate() {
                let big_p = 0.5 * f64::from(p_j2);
                let jp = jp_i as f64;
                let jr = 0.5 * f64::from(jrb2);
                let h_p = hat(big_p);
                for jh in 0..n_jh_all {
                    let big_h = jh as f64;
                    let base = (pa_id * n_jh_all + jh) * n_jv;
                    for (jei_id, &jei2) in jv_list.iter().enumerate() {
                        let jei = 0.5 * f64::from(jei2);
                        if !triangle(big_h, jr, jei) || !triangle(jp, jei, jw) {
                            continue;
                        }
                        tbl[base + jei_id] = phase(jp + jr + big_h + jw)
                            * h_p
                            * hat(jei)
                            * wigner6j(jp, jr, big_p, big_h, jw, jei);
                    }
                }
            }
            tbl
        };
        let w6_phh_bra = build_w6_phh(&bra_flat.p_ang_list);
        let w6_phh_ket = build_w6_phh(ket_p_ang);

        let pph_len = ((nv * nc) * n_j0_int) * nc;
        let phh_len = n_bra_pp * nv;
        let accum_w3_bra = |(adj_pph, adj_phh): &mut (Vec<f64>, Vec<f64>),
                            st_row: usize,
                            lv: f64| {
            let st = &self.bra.t3_basis.states[st_row];
            let h_legs = &bra_flat.h_legs[st.h_idx];
            let jh_b = self.bra.t3_basis.hole_pairs[st.h_idx].jh;
            for &(pp_id, r_pos, pa_id, _, wp) in &bra_flat.p_peels[st.p_idx] {
                let lvp = lv * wp;
                let pp_nc = pp_id as usize * nc;
                let r_nc = r_pos as usize * nc;
                for &(s_pos, hs_pos, ha_id, wh) in h_legs {
                    let t_list = &t2_pph_sparse[pp_nc + s_pos as usize];
                    if !t_list.is_empty() {
                        let lvpw = lvp * wh;
                        let dst_base = (r_nc + hs_pos as usize) * n_j0_int;
                        let w9_ha = (pa_id as usize * n_act_ha + ha_id as usize) * n_jc;
                        for &(hi_pos, jhi_id, tw) in t_list {
                            let w9_base = (w9_ha + jhi_id as usize) * n_j0_int;
                            let lvpw_t = lvpw * tw;
                            for j0 in 0..n_j0_int {
                                let w9 = w9_pph_bra[w9_base + j0];
                                if w9 != 0.0 {
                                    adj_pph[(dst_base + j0) * nc + hi_pos as usize] -= lvpw_t * w9;
                                }
                            }
                        }
                    }
                }
                let t_phh = &t2_phh_sparse[st.h_idx * nv + r_pos as usize];
                if !t_phh.is_empty() {
                    let dst_base = pp_id as usize * nv;
                    let w6_base = (pa_id as usize * n_jh_all + jh_b) * n_jv;
                    for &(e_pos, jei_id, tw) in t_phh {
                        let w6 = w6_phh_bra[w6_base + jei_id as usize];
                        if w6 != 0.0 {
                            adj_phh[dst_base + e_pos as usize] -= lvp * w6 * tw;
                        }
                    }
                }
            }
        };
        #[cfg(not(target_arch = "wasm32"))]
        let (adj_pph_ket, adj_phh_ket) = nz_states
            .par_iter()
            .fold(
                || (vec![0.0_f64; pph_len], vec![0.0_f64; phh_len]),
                |mut acc, &(st_row, lv)| {
                    accum_w3_bra(&mut acc, st_row, lv);
                    acc
                },
            )
            .reduce(
                || (vec![0.0_f64; pph_len], vec![0.0_f64; phh_len]),
                |(mut a1, mut a2), (b1, b2)| {
                    for (d, s) in a1.iter_mut().zip(b1) {
                        *d += s;
                    }
                    for (d, s) in a2.iter_mut().zip(b2) {
                        *d += s;
                    }
                    (a1, a2)
                },
            );
        #[cfg(target_arch = "wasm32")]
        let (adj_pph_ket, adj_phh_ket) = {
            let mut acc = (vec![0.0_f64; pph_len], vec![0.0_f64; phh_len]);
            for &(st_row, lv) in &nz_states {
                accum_w3_bra(&mut acc, st_row, lv);
            }
            acc
        };

        // Parallel zero-HashMap ket pull into `adj_q3_flat`.
        let pull_p = |pi_k: usize, dst: &mut [f64]| {
            let p_par = usize::from(inact.p_parity[pi_k]);
            let big_pk = 0.5 * f64::from(inact.particles[pi_k].j2);
            let p_peels = &ket_p_peels[pi_k];
            for ih in 0..n_inact {
                if !inact.is_inactive_state(pi_k, ih) {
                    continue;
                }
                if (p_par + usize::from(inact_flat.hp_par[ih])) % 2 != par_w {
                    continue;
                }
                let jh_k = inact_flat.hp_jh[ih];
                if !triangle(big_pk, jh_k as f64, jw) {
                    continue;
                }
                let h_legs = &inact_flat.h_legs[ih];
                let mut acc = 0.0;
                for &(pp_id_k, r_pos, pa_id, _, wp) in p_peels {
                    let lr = v_par[r_pos as usize];
                    let pp_k_nc = pp_id_k as usize * nc;
                    let r_nc = r_pos as usize * nc;
                    let pp_b_opt = ket_pp_to_bra_pp[pp_id_k as usize];
                    for &(s_pos, hs_pos, ha_id, wh) in h_legs {
                        let wph = wp * wh;
                        if let Some(pp_id_b) = pp_b_opt {
                            let par_rs = usize::from(lr ^ c_par[s_pos as usize]);
                            let w9_ha = (pa_id as usize * n_inact_ha + ha_id as usize) * n_j0_slots;
                            let sp_base = (pp_id_b as usize * nc + hs_pos as usize) * n_j0_slots;
                            let sr_idx = s_pos as usize * nv + r_pos as usize;
                            for kph in 0..n_kph {
                                let Some(blk) = &adj_ph_blocks[kph * 2 + par_rs] else {
                                    continue;
                                };
                                let col = h.core.hbar.w_ph_bar[kph][par_rs].row_of()[sr_idx];
                                if col == usize::MAX {
                                    continue;
                                }
                                let w9_k = &w9_ket_by_kph[kph];
                                for j0_slot in 0..n_j0_slots {
                                    let c9 = w9_k[w9_ha + j0_slot];
                                    if c9 == 0.0 {
                                        continue;
                                    }
                                    let si = blk.spec_slot[sp_base + j0_slot];
                                    if si != u32::MAX {
                                        acc += blk.mat[(col, si as usize)] * wph * c9;
                                    }
                                }
                            }
                        }
                        let g_list = &g_pph_sparse[pp_k_nc + s_pos as usize];
                        if !g_list.is_empty() {
                            let src_base = (r_nc + hs_pos as usize) * n_j0_int;
                            let w9_pph_ha = (pa_id as usize * n_inact_ha + ha_id as usize) * n_jc;
                            for &(hi_pos, jhi_id, gw) in g_list {
                                let w9_base = (w9_pph_ha + jhi_id as usize) * n_j0_int;
                                let wphg = wph * gw;
                                for j0 in 0..n_j0_int {
                                    let w9 = w9_pph_ket[w9_base + j0];
                                    if w9 != 0.0 {
                                        let ap =
                                            adj_pph_ket[(src_base + j0) * nc + hi_pos as usize];
                                        if ap != 0.0 {
                                            acc += ap * wphg * w9;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if let Some(pp_id_b) = pp_b_opt {
                        let pp_nv = pp_id_b as usize * nv;
                        let g_phh = &g_phh_sparse[ih * nv + r_pos as usize];
                        if !g_phh.is_empty() {
                            let w6_base = (pa_id as usize * n_jh_all + jh_k) * n_jv;
                            for &(e_pos, jei_id, gw) in g_phh {
                                let ap = adj_phh_ket[pp_nv + e_pos as usize];
                                if ap != 0.0 {
                                    let w6 = w6_phh_ket[w6_base + jei_id as usize];
                                    if w6 != 0.0 {
                                        acc += ap * wp * w6 * gw;
                                    }
                                }
                            }
                        }
                    }
                }
                dst[ih] += acc;
            }
        };
        #[cfg(not(target_arch = "wasm32"))]
        adj_q3_flat.par_chunks_mut(n_inact).enumerate().for_each(|(pi_k, dst)| pull_p(pi_k, dst));
        #[cfg(target_arch = "wasm32")]
        for (pi_k, dst) in adj_q3_flat.chunks_mut(n_inact).enumerate() {
            pull_p(pi_k, dst);
        }

        for pi_k in 0..n_p_k {
            let base = pi_k * n_inact;
            for ih in 0..n_inact {
                if !inact.is_inactive_state(pi_k, ih) {
                    continue;
                }
                let v = adj_q3_flat[base + ih];
                if v != 0.0 {
                    adj_q3.insert((pi_k, ih), v);
                }
            }
        }
        adj_q3
    }

    // -----------------------------------------------------------------------
    // Term 4: `⟨L_3 | H̄ | (X_1 + X_2) R_3⟩ + ⟨L_3 | P_3(X_1 H_{2,3} R_3 + X_2 H_{1,3} R_3)⟩`
    // -----------------------------------------------------------------------

    fn build_k_pph_phh(
        &self,
        r3: &[f64],
    ) -> (HashMap<(usize, usize, usize, usize), f64>, HashMap<(usize, usize, usize, usize), f64>)
    {
        let h = self.core.hbar();
        let cs = h.cs;
        let jv = self.jv();
        let j2_of = |orb: usize| (2.0 * cs.orbs[orb].j).round() as u8;
        let accum = |k_pph: &mut HashMap<(usize, usize, usize, usize), f64>,
                     k_phh: &mut HashMap<(usize, usize, usize, usize), f64>,
                     c9: &mut HashMap<u64, f64>,
                     row: usize,
                     st: &super::basis::Ea3p2hState| {
            let rv = r3[row];
            if rv == 0.0 {
                return;
            }
            let p_tr = &self.ket.t3_basis.particles[st.p_idx];
            let hp = self.ket.t3_basis.hole_pairs[st.h_idx];
            let big_pk = 0.5 * f64::from(p_tr.j2);
            let big_hk = hp.jh as f64;
            let h_legs = pair_legs(cs, hp.i, hp.j, hp.jh);
            let nh = pair_leg_count(hp.i, hp.j);
            let h_pk_hk = hat(big_pk) * hat(big_hk);
            for pp in &p_tr.peel {
                let jp = pp.j as f64;
                let jr = cs.orbs[pp.spectator].j;
                let jr2 = j2_of(pp.spectator);
                for &(l, hs, wh) in &h_legs[..nh] {
                    let (jl, jhs) = (cs.orbs[l].j, cs.orbs[hs].j);
                    let (jl2, jhs2) = (j2_of(l), j2_of(hs));
                    let j0_lo = (jr - jhs).abs().round() as usize;
                    let j0_hi = (jr + jhs).round() as usize;
                    for &h_int in &cs.core_indices {
                        let jhi = cs.orbs[h_int].j;
                        if !(cs.orbs[pp.p].l + cs.orbs[pp.q].l + cs.orbs[l].l + cs.orbs[h_int].l)
                            .is_multiple_of(2)
                            || !triangle(jp, jl, jhi)
                        {
                            continue;
                        }
                        let g = h.ladders.oovv(pp.j, h_int, l, pp.p, pp.q) / pair_norm(h_int, l);
                        if g == 0.0 {
                            continue;
                        }
                        let jhi2 = j2_of(h_int);
                        let gk = phase(jp + jl - jhi + 1.0) * (hat(jp) / hat(jhi)) * g;
                        let base_w = rv * pp.weight * wh * h_pk_hk * hat(jhi) * gk;
                        for j0 in j0_lo..=j0_hi {
                            let j0f = j0 as f64;
                            if triangle(jhi, j0f, jv) {
                                let key = u64::from_ne_bytes([
                                    pp.j as u8,
                                    jr2,
                                    p_tr.j2 as u8,
                                    jl2,
                                    jhs2,
                                    hp.jh as u8,
                                    jhi2,
                                    j0 as u8,
                                ]);
                                let w9 = *c9.entry(key).or_insert_with(|| {
                                    hat(j0f)
                                        * wigner9j(jp, jr, big_pk, jl, jhs, big_hk, jhi, j0f, jv)
                                });
                                *k_pph.entry((pp.spectator, hs, j0, h_int)).or_insert(0.0) +=
                                    base_w * w9;
                            }
                        }
                    }
                }
                for &e_int in &cs.virt_indices {
                    let jei = cs.orbs[e_int].j;
                    if !(cs.orbs[hp.i].l
                        + cs.orbs[hp.j].l
                        + cs.orbs[pp.spectator].l
                        + cs.orbs[e_int].l)
                        .is_multiple_of(2)
                        || !triangle(jr, big_hk, jei)
                        || !triangle(jp, jei, jv)
                    {
                        continue;
                    }
                    let g = h.ladders.oovv(hp.jh, hp.i, hp.j, e_int, pp.spectator)
                        / pair_norm(e_int, pp.spectator);
                    if g == 0.0 {
                        continue;
                    }
                    let w6k = phase(jp + jr + big_hk + jv)
                        * hat(big_pk)
                        * hat(jei)
                        * wigner6j(jp, jr, big_pk, big_hk, jv, jei);
                    *k_phh.entry((pp.p, pp.q, pp.j, e_int)).or_insert(0.0) +=
                        rv * pp.weight * w6k * (hat(big_hk) / hat(jei)) * g;
                }
            }
        };
        #[cfg(not(target_arch = "wasm32"))]
        {
            let (kp, kh, _) = self
                .ket
                .t3_basis
                .states
                .par_iter()
                .enumerate()
                .fold(
                    || (HashMap::default(), HashMap::default(), HashMap::<u64, f64>::default()),
                    |(mut kp, mut kh, mut c9), (row, st)| {
                        accum(&mut kp, &mut kh, &mut c9, row, st);
                        (kp, kh, c9)
                    },
                )
                .reduce(
                    || (HashMap::default(), HashMap::default(), HashMap::default()),
                    |(mut kp1, mut kh1, c9), (kp2, kh2, _)| {
                        for (k, v) in kp2 {
                            *kp1.entry(k).or_insert(0.0) += v;
                        }
                        for (k, v) in kh2 {
                            *kh1.entry(k).or_insert(0.0) += v;
                        }
                        (kp1, kh1, c9)
                    },
                );
            (kp, kh)
        }
        #[cfg(target_arch = "wasm32")]
        {
            let mut kp = HashMap::default();
            let mut kh = HashMap::default();
            let mut c9 = HashMap::default();
            for (row, st) in self.ket.t3_basis.states.iter().enumerate() {
                accum(&mut kp, &mut kh, &mut c9, row, st);
            }
            (kp, kh)
        }
    }

    pub(super) fn build_x_pph_phh(
        &self,
        x2: &[f64],
    ) -> (
        HashMap<(usize, usize, usize, usize, usize, usize), f64>,
        HashMap<(usize, usize, usize, usize, usize, usize), f64>,
    ) {
        build_x_pph_phh_for(self.core, x2)
    }

    fn build_x_pph_phh_adj(
        &self,
        adj_x_pph: &HashMap<(usize, usize, usize, usize, usize, usize), f64>,
        adj_x_phh: &HashMap<(usize, usize, usize, usize, usize, usize), f64>,
        x2_adj: &mut [f64],
    ) {
        let cs = self.core.hbar().cs;
        let kf = self.k() as f64;
        let hk = hat(kf);
        for (di, d) in self.core.sd.basis.doubles.iter().enumerate() {
            let (jpb, jh2) = (d.jp as f64, d.jh as f64);
            let mut acc = 0.0;
            let h_legs = pair_legs(cs, d.i, d.j, d.jh);
            let nh = pair_leg_count(d.i, d.j);
            for &(h_int, s, wh) in &h_legs[..nh] {
                let (jhi, js) = (cs.orbs[h_int].j, cs.orbs[s].j);
                let lo2 = ((jpb - js).abs() * 2.0).round() as usize;
                let hi2 = ((jpb + js) * 2.0).round() as usize;
                for j_out2 in (lo2..=hi2).step_by(2) {
                    if let Some(&av) = adj_x_pph.get(&(d.a, d.b, d.jp, s, j_out2, h_int)) {
                        let j_out = 0.5 * j_out2 as f64;
                        let w = -phase(jpb + jh2 + kf)
                            * hk
                            * hat(jh2)
                            * hat(j_out)
                            * wigner6j(jpb, js, j_out, jhi, kf, jh2);
                        acc += av * wh * w;
                    }
                }
            }
            let p_legs = pair_legs(cs, d.a, d.b, d.jp);
            let np = pair_leg_count(d.a, d.b);
            for &(e_int, pa, wp) in &p_legs[..np] {
                let (jei, jpa) = (cs.orbs[e_int].j, cs.orbs[pa].j);
                let lo2 = ((jpa - jh2).abs() * 2.0).round() as usize;
                let hi2 = ((jpa + jh2) * 2.0).round() as usize;
                for j_out2 in (lo2..=hi2).step_by(2) {
                    if let Some(&av) = adj_x_phh.get(&(pa, d.i, d.j, d.jh, j_out2, e_int)) {
                        let j_out = 0.5 * j_out2 as f64;
                        let w = -phase(jpa + jh2 + j_out)
                            * hk
                            * hat(jpb)
                            * hat(j_out)
                            * wigner6j(jei, jpa, jpb, jh2, kf, j_out);
                        acc += av * wp * w;
                    }
                }
            }
            x2_adj[di] += acc;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn term4_fwd(
        &self,
        x1: &[f64],
        x2: &[f64],
        x2_ph: &HashMap<PhKey, f64>,
        r3: &[f64],
        pre: Option<&CoreFieldPrecomp>,
        pre_r12_d: Option<&[f64]>,
        ket_cache: Option<&EaKetDriveCache>,
        bra_flat: &BraPeelFlat,
        out3: &mut [f64],
    ) {
        let h = self.core.hbar();
        let cs = h.cs;
        let k = self.k();
        let kf = k as f64;
        let hk = hat(kf);
        let par = self.parity();
        let jv = self.jv();
        let jw = self.jw();
        let comp = component_ea(k, jw, jv);
        let nv = cs.virt_indices.len();
        let nc = cs.core_indices.len();

        // Disconnected `P_3(X_1 (H_{2,3} R_3) + X_2 (H_{1,3} R_3))`.
        let owned_r12;
        let r12_d = match pre_r12_d {
            Some(v) => v,
            None => {
                owned_r12 = self.ket.h3.apply_12_from_3_ea(
                    &self.ket.ea_sd.singles,
                    &self.ket.ea_sd.pairs,
                    &self.ket.t3_basis,
                    r3,
                );
                owned_r12.as_slice()
            }
        };
        let nk1 = self.ket.ea_sd.singles.len();
        self.p3_x1_r2_fwd_flat(x1, &r12_d[nk1..], bra_flat, out3);
        self.p3_x2_r1_fwd_flat(x2, &r12_d[..nk1], bra_flat, out3);

        // 0-body `dE_0` (only when `K=0, par=0, Jw==Jv`).
        if k == 0 && par == 0 && (jw - jv).abs() < 1e-12 {
            let mut de0 = 0.0;
            for (si, s) in self.core.sd.basis.singles.iter().enumerate() {
                de0 += hat(cs.orbs[s.i].j) * h.f(s.i, s.a) * x1[si];
            }
            for (di, d) in self.core.sd.basis.doubles.iter().enumerate() {
                if d.jp == d.jh {
                    de0 += hat(d.jp as f64) * h.ladders.oovv(d.jp, d.i, d.j, d.a, d.b) * x2[di];
                }
            }
            for (row, &rv) in r3.iter().enumerate() {
                out3[row] += de0 * rv;
            }
        }

        let owned_df_1b;
        let owned_dw_oo;
        let owned_x_pp;
        let ((df_vv, df_hh), dw_oo, dw_ph_opt, (x_pph, x_phh)) = match pre {
            Some(p) => ((&p.df_1b.0, &p.df_1b.1), &p.dw_oooo, Some(&p.dw_ph), (&p.x_pph, &p.x_phh)),
            None => {
                let n_orbs = cs.orbs.len();
                let mut keep_v = vec![false; n_orbs];
                let mut keep_c = vec![false; n_orbs];
                for p_tr in self.bra.t3_basis.particles.iter() {
                    for pp in &p_tr.peel {
                        keep_v[pp.p] = true;
                        keep_v[pp.q] = true;
                        keep_v[pp.spectator] = true;
                    }
                }
                for p_tr in self.ket.t3_basis.particles.iter() {
                    for pp in &p_tr.peel {
                        keep_v[pp.p] = true;
                        keep_v[pp.q] = true;
                        keep_v[pp.spectator] = true;
                    }
                }
                for hp in &self.bra.t3_basis.hole_pairs {
                    keep_c[hp.i] = true;
                    keep_c[hp.j] = true;
                }
                for hp in &self.ket.t3_basis.hole_pairs {
                    keep_c[hp.i] = true;
                    keep_c[hp.j] = true;
                }
                let mut keep_h_pair: HashMap<(usize, usize, usize), usize> =
                    HashMap::with_capacity_and_hasher(
                        self.bra.t3_basis.hole_pairs.len(),
                        Default::default(),
                    );
                for (i, hp) in self.bra.t3_basis.hole_pairs.iter().enumerate() {
                    keep_h_pair.insert((hp.jh, hp.i, hp.j), i);
                }
                #[cfg(not(target_arch = "wasm32"))]
                let ((df_1b, dw_oo), x_pp) = rayon::join(
                    || {
                        (
                            self.core.build_df_1b_filtered(x1, x2, Some(&keep_v), Some(&keep_c)),
                            self.core.build_dw_oooo(x1, x2),
                        )
                    },
                    || {
                        build_x_pph_phh_for_filtered(
                            self.core,
                            x2,
                            Some(&bra_flat.p_pair_map),
                            Some(&keep_h_pair),
                        )
                    },
                );
                #[cfg(target_arch = "wasm32")]
                let ((df_1b, dw_oo), x_pp) = (
                    (
                        self.core.build_df_1b_filtered(x1, x2, Some(&keep_v), Some(&keep_c)),
                        self.core.build_dw_oooo(x1, x2),
                    ),
                    build_x_pph_phh_for_filtered(
                        self.core,
                        x2,
                        Some(&bra_flat.p_pair_map),
                        Some(&keep_h_pair),
                    ),
                );
                owned_df_1b = df_1b;
                owned_dw_oo = dw_oo;
                owned_x_pp = x_pp;
                (
                    (&owned_df_1b.0, &owned_df_1b.1),
                    &owned_dw_oo,
                    None,
                    (&owned_x_pp.0, &owned_x_pp.1),
                )
            }
        };
        let prof = super::sdt_prof();
        let tp_start = prof.then(std::time::Instant::now);
        let owned_k_pp;
        let (k_pph, k_phh) = match ket_cache {
            Some(kc) => (&kc.k_pph, &kc.k_phh),
            None => {
                owned_k_pp = self.build_k_pph_phh(r3);
                (&owned_k_pp.0, &owned_k_pp.1)
            }
        };
        let tp_kpp = prof.then(std::time::Instant::now);

        let owned_ket_idx;
        let (ket_by_h, ket_by_p, ket_vv_map, ket_ph_map) = match ket_cache {
            Some(kc) => (&kc.ket_by_h, &kc.ket_by_p, &kc.ket_vv_map, &kc.ket_ph_map),
            None => {
                owned_ket_idx = build_ket_t3_indices_for(cs, self.ket, jv, r3);
                (&owned_ket_idx.0, &owned_ket_idx.1, &owned_ket_idx.2, &owned_ket_idx.3)
            }
        };

        // Pre-contract `dw_ph` with `ket_ph_map` via parallel per-`(rb, rc)` GEMMs into flat arrays.
        let tp_kph = prof.then(std::time::Instant::now);
        let mut s_key_map: HashMap<(usize, usize, usize, usize, usize), u32> =
            HashMap::with_capacity_and_hasher(ket_ph_map.len(), Default::default());
        let mut ket_by_rc: HashMap<usize, Vec<(u32, usize, usize, usize, f64)>> =
            HashMap::default();
        let mut max_j02 = 0usize;
        for (&key, kmap) in ket_ph_map {
            if key.4 > max_j02 {
                max_j02 = key.4;
            }
            let next_id = s_key_map.len() as u32;
            let s_id = *s_key_map.entry(key).or_insert(next_id);
            for (&(rc, rc_k, hk1), &kv) in kmap {
                if kv != 0.0 {
                    ket_by_rc.entry(rc).or_default().push((s_id, key.4, rc_k, hk1, kv));
                }
            }
        }
        struct DwKetProd {
            rb: usize,
            b_col: Vec<u32>,
            prod: colmat::Mat<f64>,
            s_ids: Vec<u32>,
        }
        let dw_prods: Vec<DwKetProd> = if let Some(dw_ph) = dw_ph_opt {
            let mut dw_by_rbrc: HashMap<(usize, usize), Vec<(usize, usize, usize, usize, f64)>> =
                HashMap::default();
            for (&(rb, rb_spec, hb1, rc, rc_k, hk1), &wpv) in dw_ph {
                if wpv != 0.0 && rb.abs_diff(rc) <= k && rb + rc >= k {
                    dw_by_rbrc.entry((rb, rc)).or_default().push((rc_k, hk1, rb_spec, hb1, wpv));
                }
            }
            let run_dw_ket = |((rb, rc), dw_list): (
                (usize, usize),
                Vec<(usize, usize, usize, usize, f64)>,
            )|
             -> Option<DwKetProd> {
                let k_list = ket_by_rc.get(&rc)?;
                let mut k_map: HashMap<(usize, usize), usize> = HashMap::default();
                let mut b_col = vec![u32::MAX; nv * nc];
                let mut n_b = 0usize;
                let mut dw_entries = Vec::with_capacity(dw_list.len());
                for (rc_k, hk1, rb_spec, hb1, wpv) in dw_list {
                    let next_k = k_map.len();
                    let kr = *k_map.entry((rc_k, hk1)).or_insert(next_k);
                    let flat = h.pos[hb1] * nv + h.pos[rb_spec];
                    let bc = if b_col[flat] == u32::MAX {
                        let i = n_b;
                        b_col[flat] = i as u32;
                        n_b += 1;
                        i
                    } else {
                        b_col[flat] as usize
                    };
                    dw_entries.push((kr, bc, wpv));
                }
                let rbf = rb as f64;
                let rcf = rc as f64;
                let mut s_map: HashMap<u32, usize> = HashMap::default();
                let mut s_ids: Vec<u32> = Vec::new();
                let mut s_j02: Vec<usize> = Vec::new();
                let mut k_entries = Vec::new();
                for &(s_id, j0_2, rc_k, hk1, kv) in k_list {
                    let Some(&kr) = k_map.get(&(rc_k, hk1)) else { continue };
                    if !triangle(0.5 * j0_2 as f64, rbf, jw) {
                        continue;
                    }
                    let sr = *s_map.entry(s_id).or_insert_with(|| {
                        let i = s_ids.len();
                        s_ids.push(s_id);
                        s_j02.push(j0_2);
                        i
                    });
                    k_entries.push((sr, kr, kv));
                }
                if k_entries.is_empty() {
                    return None;
                }
                let mut dw_mat = colmat::Mat::zeros(k_map.len(), n_b);
                for (kr, bc, wpv) in dw_entries {
                    dw_mat[(kr, bc)] += wpv;
                }
                let mut ket_mat = colmat::Mat::zeros(s_ids.len(), k_map.len());
                for (sr, kr, kv) in k_entries {
                    ket_mat[(sr, kr)] += kv;
                }
                let mut prod = crate::linalg::matmul(&ket_mat, &dw_mat);
                for (sr, &j0_2) in s_j02.iter().enumerate() {
                    let fac = comp * lift(rbf, rcf, 0.5 * j0_2 as f64, jw, jv, kf);
                    for bc in 0..n_b {
                        prod[(sr, bc)] *= fac;
                    }
                }
                Some(DwKetProd { rb, b_col, prod, s_ids })
            };
            #[cfg(not(target_arch = "wasm32"))]
            {
                dw_by_rbrc.into_par_iter().filter_map(run_dw_ket).collect()
            }
            #[cfg(target_arch = "wasm32")]
            {
                dw_by_rbrc.into_iter().filter_map(run_dw_ket).collect()
            }
        } else {
            // Direct `build_dw_ph_by_rbrc` path without intermediate `HashMap<DwPhKey, f64>`.
            let max_v = cs.virt_indices.iter().map(|&v| cs.orbs[v].j).fold(0.0_f64, f64::max);
            let max_c = cs.core_indices.iter().map(|&c| cs.orbs[c].j).fold(0.0_f64, f64::max);
            let max_ph_j = (max_v + max_c).round() as usize;
            let mut rbrc_list = Vec::new();
            let mut rbrc_index = vec![vec![u16::MAX; max_ph_j + 1]; max_ph_j + 1];
            for rb in 0..=max_ph_j {
                for rc in 0..=max_ph_j {
                    if rb.abs_diff(rc) <= k && rb + rc >= k {
                        rbrc_index[rb][rc] = rbrc_list.len() as u16;
                        rbrc_list.push((rb, rc));
                    }
                }
            }
            let dim = nv * nc;
            let mut keep_dm = vec![false; dim];
            for k_list in ket_by_rc.values() {
                for &(_, _, rc_k, hk1, _) in k_list {
                    keep_dm[h.pos[hk1] * nv + h.pos[rc_k]] = true;
                }
            }
            let mut bra_r_used = vec![false; nv];
            for p_list in &bra_flat.p_peels {
                for &(_, r_pos, ..) in p_list {
                    bra_r_used[r_pos as usize] = true;
                }
            }
            let mut bra_h_used = vec![false; nc];
            for h_list in &bra_flat.h_legs {
                for &(hb1_pos, ..) in h_list {
                    bra_h_used[hb1_pos as usize] = true;
                }
            }
            let mut keep_ak = vec![false; dim];
            for k_pos in 0..nc {
                if !bra_h_used[k_pos] {
                    continue;
                }
                let base = k_pos * nv;
                for a_pos in 0..nv {
                    if bra_r_used[a_pos] {
                        keep_ak[base + a_pos] = true;
                    }
                }
            }
            let mats = self.core.build_dw_ph_by_rbrc_filtered(
                x1,
                x2_ph,
                &rbrc_list,
                &rbrc_index,
                Some(&keep_dm),
                Some(&keep_ak),
            );
            let run_dw_mat =
                |(&(rb, rc), mat): (&(usize, usize), &colmat::Mat<f64>)| -> Option<DwKetProd> {
                    let k_list = ket_by_rc.get(&rc)?;
                    let rbf = rb as f64;
                    let rcf = rc as f64;
                    let mut dm_col = vec![u32::MAX; dim];
                    let mut dm_list: Vec<usize> = Vec::new();
                    let mut s_map: HashMap<u32, usize> = HashMap::default();
                    let mut s_ids: Vec<u32> = Vec::new();
                    let mut s_j02: Vec<usize> = Vec::new();
                    let mut k_entries = Vec::new();
                    for &(s_id, j0_2, rc_k, hk1, kv) in k_list {
                        if !triangle(0.5 * j0_2 as f64, rbf, jw) {
                            continue;
                        }
                        let dm_flat = h.pos[hk1] * nv + h.pos[rc_k];
                        let kr = if dm_col[dm_flat] == u32::MAX {
                            let i = dm_list.len();
                            dm_col[dm_flat] = i as u32;
                            dm_list.push(dm_flat);
                            i
                        } else {
                            dm_col[dm_flat] as usize
                        };
                        let sr = *s_map.entry(s_id).or_insert_with(|| {
                            let i = s_ids.len();
                            s_ids.push(s_id);
                            s_j02.push(j0_2);
                            i
                        });
                        k_entries.push((sr, kr, kv));
                    }
                    if k_entries.is_empty() {
                        return None;
                    }
                    let mut b_col = vec![u32::MAX; dim];
                    let mut nz_b: Vec<usize> = Vec::new();
                    for ak_flat in 0..dim {
                        let mut nz = false;
                        for &dm_flat in &dm_list {
                            if mat[(dm_flat, ak_flat)] != 0.0 {
                                nz = true;
                                break;
                            }
                        }
                        if nz {
                            b_col[ak_flat] = nz_b.len() as u32;
                            nz_b.push(ak_flat);
                        }
                    }
                    if nz_b.is_empty() {
                        return None;
                    }
                    let mut dw_mat = colmat::Mat::zeros(dm_list.len(), nz_b.len());
                    for (bc, &ak_flat) in nz_b.iter().enumerate() {
                        for (kr, &dm_flat) in dm_list.iter().enumerate() {
                            dw_mat[(kr, bc)] = mat[(dm_flat, ak_flat)];
                        }
                    }
                    let mut ket_mat = colmat::Mat::zeros(s_ids.len(), dm_list.len());
                    for (sr, kr, kv) in k_entries {
                        ket_mat[(sr, kr)] += kv;
                    }
                    let mut prod = crate::linalg::matmul(&ket_mat, &dw_mat);
                    for (sr, &j0_2) in s_j02.iter().enumerate() {
                        let fac = comp * lift(rbf, rcf, 0.5 * j0_2 as f64, jw, jv, kf);
                        for bc in 0..nz_b.len() {
                            prod[(sr, bc)] *= fac;
                        }
                    }
                    Some(DwKetProd { rb, b_col, prod, s_ids })
                };
            #[cfg(not(target_arch = "wasm32"))]
            {
                rbrc_list.par_iter().zip(mats.par_iter()).filter_map(run_dw_mat).collect()
            }
            #[cfg(target_arch = "wasm32")]
            {
                rbrc_list.iter().zip(mats.iter()).filter_map(run_dw_mat).collect()
            }
        };
        let mut s_to_prods: Vec<Vec<(u16, u32)>> = vec![Vec::new(); s_key_map.len()];
        for (p_idx, dp) in dw_prods.iter().enumerate() {
            for (sr, &s_id) in dp.s_ids.iter().enumerate() {
                s_to_prods[s_id as usize].push((p_idx as u16, sr as u32));
            }
        }

        // Factorized `dW_vvvv(X_1, X_2)` reusing cached `ket_vvvv` when available.
        let tp_dwk = prof.then(std::time::Instant::now);
        let n_p_pairs = bra_flat.p_pairs.len();
        {
            let owned_kvvvv;
            let ket_vvvv = match ket_cache {
                Some(kc) => kc.ket_vvvv.as_slice(),
                None => {
                    owned_kvvvv = build_ket_vvvv_for(h, self.ket, ket_by_h, r3);
                    owned_kvvvv.as_slice()
                }
            };
            struct EaVvvvBlock {
                blk_idx: usize,
                v_mat: colmat::Mat<f64>,
            }
            let mut ab_cache: HashMap<(usize, usize), (Vec<(usize, usize)>, Vec<u32>)> =
                HashMap::default();
            for blk in ket_vvvv {
                let first_cd = if !blk.mp_list.is_empty() {
                    let (m, pb) = blk.mp_list[0];
                    (cs.orbs[m].l + cs.orbs[pb].l) % 2
                } else if !blk.mn_list.is_empty() {
                    let (m, n) = blk.mn_list[0];
                    (cs.orbs[m].l + cs.orbs[n].l) % 2
                } else {
                    continue;
                };
                let par_ab = (par + first_cd) % 2;
                for jp_b in blk.jp_k.abs_diff(k)..=(blk.jp_k + k) {
                    ab_cache.entry((jp_b, par_ab)).or_insert_with(|| {
                        let pairs = vv_pairs_for(cs, jp_b, par_ab);
                        let mut ab_i_by_pp = vec![u32::MAX; n_p_pairs];
                        for (i, &(p, q)) in pairs.iter().enumerate() {
                            if let Some(&pp_id) = bra_flat.p_pair_map.get(&(p, q, jp_b)) {
                                ab_i_by_pp[pp_id as usize] = i as u32;
                            }
                        }
                        (pairs, ab_i_by_pp)
                    });
                }
            }
            let run_vvvv = |(blk_idx, blk): (usize, &KetVvvvBlock)| {
                let mut local_out: Vec<((usize, usize), EaVvvvBlock)> = Vec::new();
                let n_sl = blk.n_sl;
                if n_sl == 0 {
                    return local_out;
                }
                let par_cd = if !blk.mp_list.is_empty() {
                    let (m, pb) = blk.mp_list[0];
                    (cs.orbs[m].l + cs.orbs[pb].l) % 2
                } else if !blk.mn_list.is_empty() {
                    let (m, n) = blk.mn_list[0];
                    (cs.orbs[m].l + cs.orbs[n].l) % 2
                } else {
                    return local_out;
                };
                let jpkf = blk.jp_k as f64;
                let par_ab = (par + par_cd) % 2;
                for jp_b in blk.jp_k.abs_diff(k)..=(blk.jp_k + k) {
                    let Some((ab_pairs, _)) = ab_cache.get(&(jp_b, par_ab)) else { continue };
                    if ab_pairs.is_empty() {
                        continue;
                    }
                    let n_ab = ab_pairs.len();
                    let jpbf = jp_b as f64;
                    let mut v_mat = colmat::Mat::zeros(n_ab, n_sl);
                    let mut any_v = false;
                    if !blk.mp_list.is_empty() {
                        let mut c_u = colmat::Mat::zeros(n_ab, blk.mp_list.len());
                        let mut any_u = false;
                        for (ab_i, &(a, b)) in ab_pairs.iter().enumerate() {
                            let p_legs = pair_legs(cs, a, b, jp_b);
                            let np = pair_leg_count(a, b);
                            for &(pa, pb, wleg) in &p_legs[..np] {
                                let (jpa, jpb_o) = (cs.orbs[pa].j, cs.orbs[pb].j);
                                for &m in &cs.core_indices {
                                    let Some(si) = self.core.s_idx(pa, m) else { continue };
                                    let xv = x1[si];
                                    if xv == 0.0 {
                                        continue;
                                    }
                                    let Some(&ur) = blk.mp_map.get(&(m, pb)) else { continue };
                                    let coef = -wleg
                                        * lift(jpa, cs.orbs[m].j, jpb_o, jpbf, jpkf, kf)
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
                        let mut c_z = colmat::Mat::zeros(n_ab, blk.mn_list.len());
                        let mut any_z = false;
                        for (ab_i, &(a, b)) in ab_pairs.iter().enumerate() {
                            for (zr, &(m, n)) in blk.mn_list.iter().enumerate() {
                                if let Some(di) = self.core.d_idx(a, b, jp_b, m, n, blk.jp_k) {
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
                        local_out.push(((jp_b, par_ab), EaVvvvBlock { blk_idx, v_mat }));
                    }
                }
                local_out
            };
            #[cfg(not(target_arch = "wasm32"))]
            let vvvv_entries: Vec<((usize, usize), EaVvvvBlock)> =
                ket_vvvv.par_iter().enumerate().flat_map(run_vvvv).collect();
            #[cfg(target_arch = "wasm32")]
            let vvvv_entries: Vec<((usize, usize), EaVvvvBlock)> =
                ket_vvvv.iter().enumerate().flat_map(run_vvvv).collect();
            let mut v_by_jp_par: HashMap<(usize, usize), (&[u32], Vec<EaVvvvBlock>)> =
                HashMap::default();
            for (key, blk) in vvvv_entries {
                let ab_i_by_pp = ab_cache[&key].1.as_slice();
                v_by_jp_par.entry(key).or_insert_with(|| (ab_i_by_pp, Vec::new())).1.push(blk);
            }
            if !v_by_jp_par.is_empty() {
                let n_jp_v = bra_flat.max_jp + 1;
                let mut v_flat: Vec<Option<(&[u32], Vec<EaVvvvBlock>)>> =
                    (0..n_jp_v * 2).map(|_| None).collect();
                for ((jp_b, par_ab), entry) in v_by_jp_par {
                    if jp_b < n_jp_v {
                        v_flat[jp_b * 2 + par_ab] = Some(entry);
                    }
                }
                let mut pp_par = vec![0u8; n_p_pairs];
                for (pp_id, &(p, q, _)) in bra_flat.p_pairs.iter().enumerate() {
                    pp_par[pp_id] = ((cs.orbs[p].l + cs.orbs[q].l) % 2) as u8;
                }
                let n_hp_k_v = self.ket.t3_basis.hole_pairs.len();
                let n_p_ang_v = bra_flat.p_ang_list.len();
                let n_jh_v = bra_flat.max_jh + 1;
                // Precompute per-`KetVvvvBlock` lift tables so `eval_vv` has zero `wigner6j` and zero HashMap lookups.
                let v_lift_tables: Vec<Vec<f64>> = ket_vvvv
                    .iter()
                    .map(|blk| {
                        let n_pk2 = blk.pk2_list.len();
                        let jpkf = blk.jp_k as f64;
                        let mut tbl = vec![0.0_f64; n_p_ang_v * n_jh_v * n_pk2];
                        for (pa_id, &(p_j2, jp_i, jrb2)) in bra_flat.p_ang_list.iter().enumerate() {
                            let pb_j = 0.5 * f64::from(p_j2);
                            let jpbf = jp_i as f64;
                            let jr = 0.5 * f64::from(jrb2);
                            let pa_base = pa_id * n_jh_v;
                            for (pk2_i, &pk2) in blk.pk2_list.iter().enumerate() {
                                let pk = 0.5 * pk2 as f64;
                                if !triangle(pb_j, pk, kf) {
                                    continue;
                                }
                                let l1 = comp * lift(jpbf, jpkf, jr, pb_j, pk, kf);
                                if l1 == 0.0 {
                                    continue;
                                }
                                for jh_i in 0..n_jh_v {
                                    let l_pp = lift(pb_j, pk, jh_i as f64, jw, jv, kf);
                                    if l_pp != 0.0 {
                                        tbl[(pa_base + jh_i) * n_pk2 + pk2_i] = l1 * l_pp;
                                    }
                                }
                            }
                        }
                        tbl
                    })
                    .collect();
                let eval_vv = |st: &super::basis::Ea3p2hState| -> f64 {
                    if st.h_idx >= n_hp_k_v || ket_by_h[st.h_idx].is_empty() {
                        return 0.0;
                    }
                    let jh_i = self.bra.t3_basis.hole_pairs[st.h_idx].jh;
                    let h_nv_base = st.h_idx * nv;
                    let mut acc = 0.0;
                    for &(pp_id, rb_pos, p_ang_id, jp_u, wp) in &bra_flat.p_peels[st.p_idx] {
                        let par_ab = pp_par[pp_id as usize] as usize;
                        let Some((ab_i_by_pp, v_blks)) = &v_flat[jp_u as usize * 2 + par_ab] else {
                            continue;
                        };
                        let ab_i = ab_i_by_pp[pp_id as usize];
                        if ab_i == u32::MAX {
                            continue;
                        }
                        let ab_u = ab_i as usize;
                        let h_r_base = h_nv_base + rb_pos as usize;
                        let pa_jh = p_ang_id as usize * n_jh_v + jh_i;
                        for vb in v_blks {
                            let kblk = &ket_vvvv[vb.blk_idx];
                            let n_pk2 = kblk.pk2_list.len();
                            let sl_base = h_r_base * n_pk2;
                            let lt_base = pa_jh * n_pk2;
                            let ltbl = &v_lift_tables[vb.blk_idx];
                            for pk2_i in 0..n_pk2 {
                                let sl_i = kblk.sl_flat[sl_base + pk2_i];
                                if sl_i == u32::MAX {
                                    continue;
                                }
                                let lval = ltbl[lt_base + pk2_i];
                                if lval != 0.0 {
                                    acc += wp * vb.v_mat[(ab_u, sl_i as usize)] * lval;
                                }
                            }
                        }
                    }
                    acc
                };
                #[cfg(not(target_arch = "wasm32"))]
                self.bra.t3_basis.states.par_iter().zip(out3.par_iter_mut()).for_each(
                    |(st, dst)| {
                        *dst += eval_vv(st);
                    },
                );
                #[cfg(target_arch = "wasm32")]
                for (st, dst) in self.bra.t3_basis.states.iter().zip(out3.iter_mut()) {
                    *dst += eval_vv(st);
                }
            }
        }

        // Remaining Term 4 contractions: zero-HashMap flat tables + L1-resident factored products.
        let tp_vv = prof.then(std::time::Instant::now);
        let n_p_ang = bra_flat.p_ang_list.len();
        let n_h_ang = bra_flat.h_ang_list.len();
        let n_hp_b = self.bra.t3_basis.hole_pairs.len();
        let n_hp_k = self.ket.t3_basis.hole_pairs.len();
        let n_jh = bra_flat.max_jh + 1;

        // Flat `df_vv_mat`, `df_hh_mat`, `dw_oo_mat`, `ket_vv_flat`.
        let mut df_vv_mat = colmat::Mat::zeros(nv, nv);
        for (&(rb, rc), &v) in df_vv {
            df_vv_mat[(h.pos[rb], h.pos[rc])] = v;
        }
        let mut df_hh_mat = colmat::Mat::zeros(nc, nc);
        for (&(hk_o, hb_o), &v) in df_hh {
            df_hh_mat[(h.pos[hk_o], h.pos[hb_o])] = v;
        }
        let mut hp_b_map: HashMap<(usize, usize, usize), usize> =
            HashMap::with_capacity_and_hasher(n_hp_b, Default::default());
        for (i, hp) in self.bra.t3_basis.hole_pairs.iter().enumerate() {
            hp_b_map.insert((hp.jh, hp.i, hp.j), i);
        }
        let mut hp_k_map: HashMap<(usize, usize, usize), usize> =
            HashMap::with_capacity_and_hasher(n_hp_k, Default::default());
        for (i, hp) in self.ket.t3_basis.hole_pairs.iter().enumerate() {
            hp_k_map.insert((hp.jh, hp.i, hp.j), i);
        }
        let mut dw_oo_mat = colmat::Mat::zeros(n_hp_b, n_hp_k);
        for (&(jhb, ib, jb, jhk, ik, jk), &v) in dw_oo {
            if let (Some(&bi), Some(&ki)) =
                (hp_b_map.get(&(jhb, ib, jb)), hp_k_map.get(&(jhk, ik, jk)))
            {
                dw_oo_mat[(bi, ki)] = v;
            }
        }
        let mut ket_vv_flat: Vec<Vec<(u8, u16, f64)>> = vec![Vec::new(); n_hp_b * n_p_pairs];
        let mut vv_pk2_list: Vec<usize> = Vec::new();
        for (&(h_idx, p, q, jp), kmap) in ket_vv_map {
            if h_idx >= n_hp_b {
                continue;
            }
            let Some(&pp_id) = bra_flat.p_pair_map.get(&(p, q, jp)) else { continue };
            let slot = &mut ket_vv_flat[h_idx * n_p_pairs + pp_id as usize];
            for (&(pk2, rc_k), &kv) in kmap {
                if kv != 0.0 {
                    let pk2_i = match vv_pk2_list.iter().position(|&x| x == pk2) {
                        Some(i) => i as u8,
                        None => {
                            let i = vv_pk2_list.len() as u8;
                            vv_pk2_list.push(pk2);
                            i
                        }
                    };
                    slot.push((pk2_i, h.pos[rc_k] as u16, kv));
                }
            }
        }
        // Precompute `df_vv`, `dw_oo`, and `df_hh` angular lift tables (zero `wigner6j` in `eval_bra_row`).
        let n_vv_pk2 = vv_pk2_list.len();
        let mut jrk2_list: Vec<u8> = Vec::new();
        let orb_jrk_id: Vec<u8> = cs
            .virt_indices
            .iter()
            .map(|&v| {
                let j2 = (2.0 * cs.orbs[v].j).round() as u8;
                match jrk2_list.iter().position(|&x| x == j2) {
                    Some(i) => i as u8,
                    None => {
                        let i = jrk2_list.len() as u8;
                        jrk2_list.push(j2);
                        i
                    }
                }
            })
            .collect();
        let n_jrk = jrk2_list.len();
        let df_vv_lift_tbl = if n_vv_pk2 == 0 || n_jrk == 0 {
            Vec::new()
        } else {
            let mut tbl = vec![0.0_f64; n_p_ang * n_jh * n_vv_pk2 * n_jrk];
            for (pa_id, &(p_j2, jp_i, jrb2)) in bra_flat.p_ang_list.iter().enumerate() {
                let pb = 0.5 * f64::from(p_j2);
                let jpf = jp_i as f64;
                let jrb = 0.5 * f64::from(jrb2);
                let pa_base = pa_id * n_jh;
                for jh_i in 0..n_jh {
                    let hb = jh_i as f64;
                    let jh_base = (pa_base + jh_i) * n_vv_pk2;
                    for (pk2_i, &pk2) in vv_pk2_list.iter().enumerate() {
                        let pk = 0.5 * pk2 as f64;
                        if !triangle(pb, pk, kf) {
                            continue;
                        }
                        let l_pp = comp * lift(pb, pk, hb, jw, jv, kf);
                        if l_pp == 0.0 {
                            continue;
                        }
                        let pk_base = (jh_base + pk2_i) * n_jrk;
                        for (jrk_i, &jrk2) in jrk2_list.iter().enumerate() {
                            let jrk = 0.5 * f64::from(jrk2);
                            tbl[pk_base + jrk_i] = l_pp
                                * phase(jpf + jrb - pb + jpf + jrk - pk)
                                * lift(jrb, jrk, jpf, pb, pk, kf);
                        }
                    }
                }
            }
            tbl
        };
        let n_p_j2_t4 = bra_flat.p_j2_list.len();
        let max_jh_k = self.ket.t3_basis.hole_pairs.iter().map(|hp| hp.jh).max().unwrap_or(0);
        let n_jh_k = max_jh_k + 1;
        let dw_oo_lift_tbl = {
            let mut tbl = vec![0.0_f64; n_p_j2_t4 * n_jh * n_jh_k];
            for (pj_id, &p_j2) in bra_flat.p_j2_list.iter().enumerate() {
                let pb = 0.5 * f64::from(p_j2);
                let pj_base = pj_id * n_jh;
                for jh_b in 0..n_jh {
                    let hb = jh_b as f64;
                    let b_base = (pj_base + jh_b) * n_jh_k;
                    for jh_k in 0..n_jh_k {
                        let hk_j = jh_k as f64;
                        if triangle(hb, hk_j, kf) {
                            tbl[b_base + jh_k] = comp
                                * phase(pb + hb - jw + pb + hk_j - jv)
                                * lift(hb, hk_j, pb, jw, jv, kf);
                        }
                    }
                }
            }
            tbl
        };
        let mut jhk1_2_list: Vec<u8> = Vec::new();
        let orb_jhk1_id: Vec<u8> = cs
            .core_indices
            .iter()
            .map(|&c| {
                let j2 = (2.0 * cs.orbs[c].j).round() as u8;
                match jhk1_2_list.iter().position(|&x| x == j2) {
                    Some(i) => i as u8,
                    None => {
                        let i = jhk1_2_list.len() as u8;
                        jhk1_2_list.push(j2);
                        i
                    }
                }
            })
            .collect();
        let n_jhk1 = jhk1_2_list.len();
        let df_hh_lift_tbl = {
            let mut tbl = vec![0.0_f64; n_h_ang * n_jh_k * n_jhk1];
            for (ha_id, &(hp_jh, jhb1_2, jhs2)) in bra_flat.h_ang_list.iter().enumerate() {
                let hb = hp_jh as f64;
                let jhb1 = 0.5 * f64::from(jhb1_2);
                let jhs = 0.5 * f64::from(jhs2);
                let ha_base = ha_id * n_jh_k;
                for jh_k in 0..n_jh_k {
                    let hk_j = jh_k as f64;
                    if !triangle(hb, hk_j, kf) {
                        continue;
                    }
                    let hk_base = (ha_base + jh_k) * n_jhk1;
                    for (jhk1_i, &jhk1_2) in jhk1_2_list.iter().enumerate() {
                        let jhk1 = 0.5 * f64::from(jhk1_2);
                        tbl[hk_base + jhk1_i] =
                            phase(jhb1 - jhk1 + kf) * lift(jhb1, jhk1, jhs, hb, hk_j, kf);
                    }
                }
            }
            tbl
        };

        // Flat `s_key_flat` and parallelized `c9_ph_table` for `dW_ph`.
        let n_j02 = max_j02 + 1;
        let max_rb = dw_prods.iter().map(|dp| dp.rb).max().unwrap_or(0);
        let n_rb = max_rb + 1;
        let n_s_keys = s_key_map.len();
        let mut s_key_flat =
            if dw_prods.is_empty() { Vec::new() } else { vec![u32::MAX; n_p_pairs * nc * n_j02] };
        if !dw_prods.is_empty() {
            for (&(p, q, jp, hs, j0_2), &s_id) in &s_key_map {
                if s_to_prods[s_id as usize].is_empty() {
                    continue;
                }
                if let Some(&pp_id) = bra_flat.p_pair_map.get(&(p, q, jp)) {
                    s_key_flat[(pp_id as usize * nc + h.pos[hs]) * n_j02 + j0_2] = s_id;
                }
            }
        }
        // Merge `dw_prods` by `rb` into row-major flat buffers for sequential L1/L2 access.
        struct DwRbFlat {
            s_row: Vec<u32>,
            b_col: Vec<u32>,
            n_b: usize,
            data: Vec<f64>,
        }
        let mut dw_by_rb: Vec<Option<DwRbFlat>> = (0..n_rb).map(|_| None).collect();
        let mut s_active_rbs: Vec<Vec<u8>> =
            if dw_prods.is_empty() { Vec::new() } else { vec![Vec::new(); n_s_keys] };
        if !dw_prods.is_empty() {
            let dim_b = nv * nc;
            for rb in 0..n_rb {
                let mut dps: Vec<&DwKetProd> = Vec::new();
                for dp in &dw_prods {
                    if dp.rb == rb {
                        dps.push(dp);
                    }
                }
                if dps.is_empty() {
                    continue;
                }
                let mut s_row = vec![u32::MAX; n_s_keys];
                let mut n_sr = 0usize;
                let mut b_col = vec![u32::MAX; dim_b];
                let mut n_bc = 0usize;
                for dp in &dps {
                    for &s_id in &dp.s_ids {
                        let slot = s_id as usize;
                        if s_row[slot] == u32::MAX {
                            s_row[slot] = n_sr as u32;
                            s_active_rbs[slot].push(rb as u8);
                            n_sr += 1;
                        }
                    }
                    for (bf, &c) in dp.b_col.iter().enumerate() {
                        if c != u32::MAX && b_col[bf] == u32::MAX {
                            b_col[bf] = n_bc as u32;
                            n_bc += 1;
                        }
                    }
                }
                let mut data = vec![0.0_f64; n_sr * n_bc];
                for dp in &dps {
                    let mut col_remap = vec![u32::MAX; dp.prod.ncols()];
                    for (bf, &c) in dp.b_col.iter().enumerate() {
                        if c != u32::MAX {
                            col_remap[c as usize] = b_col[bf];
                        }
                    }
                    for (sr_old, &s_id) in dp.s_ids.iter().enumerate() {
                        let row_base = s_row[s_id as usize] as usize * n_bc;
                        for (bc_old, &bc_new) in col_remap.iter().enumerate() {
                            let v = dp.prod[(sr_old, bc_old)];
                            if v != 0.0 {
                                data[row_base + bc_new as usize] += v;
                            }
                        }
                    }
                }
                dw_by_rb[rb] = Some(DwRbFlat { s_row, b_col, n_b: n_bc, data });
            }
        }
        let c9_ph_table = if dw_prods.is_empty() {
            Vec::new()
        } else {
            let row_stride = n_h_ang * n_rb * n_j02;
            let mut tbl = vec![0.0_f64; n_p_ang * row_stride];
            let fill_pa = |(pa_id, chunk): (usize, &mut [f64])| {
                let (p_j2, jp_i, jrb2) = bra_flat.p_ang_list[pa_id];
                let pb = 0.5 * f64::from(p_j2);
                let jp = jp_i as f64;
                let jrb = 0.5 * f64::from(jrb2);
                let ph_p = phase(jp + jrb - pb) * hat(pb);
                for (ha_id, &(hp_jh, jhb2, jhs2)) in bra_flat.h_ang_list.iter().enumerate() {
                    let hb = hp_jh as f64;
                    let jhb = 0.5 * f64::from(jhb2);
                    let jhs = 0.5 * f64::from(jhs2);
                    let base_ph = ph_p * hat(hb);
                    let base_ang = ha_id * n_rb;
                    for rb in 0..n_rb {
                        let rbf = rb as f64;
                        let h_rb = base_ph * hat(rbf);
                        let base = (base_ang + rb) * n_j02;
                        for j0_2 in 0..n_j02 {
                            let j0 = 0.5 * j0_2 as f64;
                            if triangle(j0, rbf, jw) && triangle(jp, jhs, j0) {
                                chunk[base + j0_2] = h_rb
                                    * hat(j0)
                                    * wigner9j(jrb, jp, pb, jhb, jhs, hb, rbf, j0, jw);
                            }
                        }
                    }
                }
            };
            #[cfg(not(target_arch = "wasm32"))]
            if row_stride > 0 {
                tbl.par_chunks_mut(row_stride).enumerate().for_each(fill_pa);
            }
            #[cfg(target_arch = "wasm32")]
            if row_stride > 0 {
                tbl.chunks_mut(row_stride).enumerate().for_each(fill_pa);
            }
            tbl
        };

        // L1-resident factored `dW_3^{pp,h}` (avoids materializing huge `x_mat * k_mat` outer product).
        struct PphFactFlat {
            row_flat: Vec<u32>,
            x_rows: Vec<f64>,
            col_flat: Vec<Vec<(u16, u32)>>,
            k_cols: Vec<f64>,
        }
        let mut x_pph_by_jo2: HashMap<usize, Vec<(usize, usize, usize, usize, usize, f64)>> =
            HashMap::default();
        let mut max_pph_jo2 = 0usize;
        for (&(p, q, jp, hb1, j_out2, h_int), &xv) in x_pph {
            if xv != 0.0 {
                if j_out2 > max_pph_jo2 {
                    max_pph_jo2 = j_out2;
                }
                x_pph_by_jo2.entry(j_out2).or_default().push((p, q, jp, hb1, h_int, xv));
            }
        }
        let mut k_pph_by_rhsj0: HashMap<(usize, usize, usize), Vec<(usize, f64)>> =
            HashMap::default();
        let mut max_pph_j0 = 0usize;
        for (&(r_spec, hs, j0, h_int), &kv) in k_pph {
            if kv != 0.0 {
                if j0 > max_pph_j0 {
                    max_pph_j0 = j0;
                }
                k_pph_by_rhsj0.entry((r_spec, hs, j0)).or_default().push((h_int, kv));
            }
        }
        let k_pph_cols: Vec<((usize, usize, usize), Vec<(usize, f64)>)> =
            k_pph_by_rhsj0.into_iter().collect();
        let build_pph_blk = |(j_out2, x_list): (
            usize,
            Vec<(usize, usize, usize, usize, usize, f64)>,
        )|
         -> Option<(usize, PphFactFlat)> {
            let j_out = 0.5 * j_out2 as f64;
            let mut row_flat = vec![u32::MAX; n_p_pairs * nc];
            let mut n_rows = 0usize;
            let mut x_entries = Vec::with_capacity(x_list.len());
            for (p, q, jp, hb1, h_int, xv) in x_list {
                let Some(&pp_id) = bra_flat.p_pair_map.get(&(p, q, jp)) else { continue };
                let slot = pp_id as usize * nc + h.pos[hb1];
                let ri = if row_flat[slot] == u32::MAX {
                    let i = n_rows;
                    row_flat[slot] = i as u32;
                    n_rows += 1;
                    i
                } else {
                    row_flat[slot] as usize
                };
                x_entries.push((ri, h.pos[h_int], xv));
            }
            if n_rows == 0 {
                return None;
            }
            let mut col_flat = vec![Vec::new(); nv * nc];
            let mut n_cols = 0usize;
            for &((r_spec, hs, j0), _) in &k_pph_cols {
                if triangle(j_out, j0 as f64, jw) {
                    col_flat[h.pos[r_spec] * nc + h.pos[hs]].push((j0 as u16, n_cols as u32));
                    n_cols += 1;
                }
            }
            if n_cols == 0 {
                return None;
            }
            let mut x_rows = vec![0.0_f64; n_rows * nc];
            for (ri, hi_pos, xv) in x_entries {
                x_rows[ri * nc + hi_pos] += xv;
            }
            let mut k_cols = vec![0.0_f64; n_cols * nc];
            let mut c_idx = 0usize;
            for &((_r_spec, _hs, j0), ref h_list) in &k_pph_cols {
                if !triangle(j_out, j0 as f64, jw) {
                    continue;
                }
                let j0f = j0 as f64;
                let base = c_idx * nc;
                for &(h_int, kv) in h_list {
                    let jhi = cs.orbs[h_int].j;
                    k_cols[base + h.pos[h_int]] += kv * lift(j_out, jhi, j0f, jw, jv, kf);
                }
                c_idx += 1;
            }
            Some((j_out2, PphFactFlat { row_flat, x_rows, col_flat, k_cols }))
        };
        #[cfg(not(target_arch = "wasm32"))]
        let pph_entries: Vec<(usize, PphFactFlat)> =
            x_pph_by_jo2.into_par_iter().filter_map(build_pph_blk).collect();
        #[cfg(target_arch = "wasm32")]
        let pph_entries: Vec<(usize, PphFactFlat)> =
            x_pph_by_jo2.into_iter().filter_map(build_pph_blk).collect();
        let has_pph = !pph_entries.is_empty();
        let n_pph_jo2 = max_pph_jo2 + 1;
        let n_pph_j0 = max_pph_j0 + 1;
        let mut pph_fact: Vec<Option<PphFactFlat>> =
            if has_pph { (0..n_pph_jo2).map(|_| None).collect() } else { Vec::new() };
        for (jo2, blk) in pph_entries {
            pph_fact[jo2] = Some(blk);
        }
        let c9_pph_table = if has_pph {
            let row_stride = n_h_ang * n_pph_jo2 * n_pph_j0;
            let mut tbl = vec![0.0_f64; n_p_ang * row_stride];
            let fill_pa = |(pa_id, chunk): (usize, &mut [f64])| {
                let (p_j2, jp_i, jrb2) = bra_flat.p_ang_list[pa_id];
                let pb = 0.5 * f64::from(p_j2);
                let jp = jp_i as f64;
                let jrb = 0.5 * f64::from(jrb2);
                for (ha_id, &(hp_jh, jhb2, jhs2)) in bra_flat.h_ang_list.iter().enumerate() {
                    let hb = hp_jh as f64;
                    let jhb = 0.5 * f64::from(jhb2);
                    let jhs = 0.5 * f64::from(jhs2);
                    let base_ang = ha_id * n_pph_jo2;
                    let h_pb_hb = comp * hat(pb) * hat(hb);
                    for j_out2 in 0..n_pph_jo2 {
                        let j_out = 0.5 * j_out2 as f64;
                        if !triangle(jp, jhb, j_out) {
                            continue;
                        }
                        let base = (base_ang + j_out2) * n_pph_j0;
                        let h_jo = h_pb_hb * hat(j_out);
                        for j0 in 0..n_pph_j0 {
                            let j0f = j0 as f64;
                            if triangle(j_out, j0f, jw) && triangle(jrb, jhs, j0f) {
                                chunk[base + j0] = h_jo
                                    * hat(j0f)
                                    * wigner9j(jp, jrb, pb, jhb, jhs, hb, j_out, j0f, jw);
                            }
                        }
                    }
                }
            };
            #[cfg(not(target_arch = "wasm32"))]
            if row_stride > 0 {
                tbl.par_chunks_mut(row_stride).enumerate().for_each(fill_pa);
            }
            #[cfg(target_arch = "wasm32")]
            if row_stride > 0 {
                tbl.chunks_mut(row_stride).enumerate().for_each(fill_pa);
            }
            tbl
        } else {
            Vec::new()
        };

        // L1-resident sparse/factored `dW_3^{p,hh}` (avoids cloning `rh_flat` and dense `k_mat * x_mat`).
        struct PhhXFlat {
            rh_flat: Vec<u32>,
            x_cols: Vec<f64>,
        }
        let mut k_phh_by_jp: HashMap<usize, Vec<(usize, usize, f64)>> = HashMap::default();
        for (&(p, q, jp, e_int), &kv) in k_phh {
            if kv != 0.0 {
                let Some(&pp_id) = bra_flat.p_pair_map.get(&(p, q, jp)) else { continue };
                k_phh_by_jp.entry(jp).or_default().push((pp_id as usize, e_int, kv));
            }
        }
        let mut x_phh_by_jo2: HashMap<usize, (Vec<u32>, usize, Vec<(usize, usize, f64)>)> =
            HashMap::default();
        let mut max_phh_jo2 = 0usize;
        for (&(r_spec, hi, hj, jh, j_out2, e_int), &xv) in x_phh {
            if xv != 0.0 {
                let Some(&h_idx) = hp_b_map.get(&(jh, hi, hj)) else { continue };
                if j_out2 > max_phh_jo2 {
                    max_phh_jo2 = j_out2;
                }
                let (rh_flat, n_rh, entries) = x_phh_by_jo2
                    .entry(j_out2)
                    .or_insert_with(|| (vec![u32::MAX; n_hp_b * nv], 0, Vec::new()));
                let slot = h_idx * nv + h.pos[r_spec];
                let rh_i = if rh_flat[slot] == u32::MAX {
                    let i = *n_rh;
                    rh_flat[slot] = i as u32;
                    *n_rh += 1;
                    i
                } else {
                    rh_flat[slot] as usize
                };
                entries.push((rh_i, h.pos[e_int], xv));
            }
        }
        let has_phh = !k_phh_by_jp.is_empty() && !x_phh_by_jo2.is_empty();
        let n_phh_jo2 = max_phh_jo2 + 1;
        let n_jp = bra_flat.max_jp + 1;
        let mut phh_x_by_jo2: Vec<Option<PhhXFlat>> =
            if has_phh { (0..n_phh_jo2).map(|_| None).collect() } else { Vec::new() };
        let mut phh_k_by_jp_jo2: Vec<Option<Vec<Vec<(u16, f64)>>>> =
            if has_phh { (0..n_jp * n_phh_jo2).map(|_| None).collect() } else { Vec::new() };
        if has_phh {
            for (jo2, (rh_flat, n_rh, entries)) in x_phh_by_jo2 {
                let mut x_cols = vec![0.0_f64; n_rh * nv];
                for (rh_i, e_pos, xv) in entries {
                    x_cols[rh_i * nv + e_pos] += xv;
                }
                phh_x_by_jo2[jo2] = Some(PhhXFlat { rh_flat, x_cols });
            }
            for (jp, k_list) in k_phh_by_jp {
                if jp >= n_jp {
                    continue;
                }
                let jpf = jp as f64;
                for jo2 in 0..n_phh_jo2 {
                    if phh_x_by_jo2[jo2].is_none() || !triangle(jpf, 0.5 * jo2 as f64, jw) {
                        continue;
                    }
                    let j_out = 0.5 * jo2 as f64;
                    let mut by_pp: Vec<Vec<(u16, f64)>> = vec![Vec::new(); n_p_pairs];
                    let mut any_k = false;
                    for &(pp_id, e_int, kv) in &k_list {
                        let jei = cs.orbs[e_int].j;
                        let kw = kv * phase(jpf + jei - jv) * lift(j_out, jei, jpf, jw, jv, kf);
                        if kw != 0.0 {
                            by_pp[pp_id].push((h.pos[e_int] as u16, kw));
                            any_k = true;
                        }
                    }
                    if any_k {
                        phh_k_by_jp_jo2[jp * n_phh_jo2 + jo2] = Some(by_pp);
                    }
                }
            }
        }
        let w6_phh_table = if has_phh {
            let mut tbl = vec![0.0_f64; n_p_ang * n_jh * n_phh_jo2];
            for (pa_id, &(p_j2, jp_i, jrb2)) in bra_flat.p_ang_list.iter().enumerate() {
                let pb = 0.5 * f64::from(p_j2);
                let jp = jp_i as f64;
                let jrb = 0.5 * f64::from(jrb2);
                for jh_b in 0..n_jh {
                    let hb = jh_b as f64;
                    let base = (pa_id * n_jh + jh_b) * n_phh_jo2;
                    for j_out2 in 0..n_phh_jo2 {
                        let j_out = 0.5 * j_out2 as f64;
                        if triangle(jp, j_out, jw) && triangle(jrb, hb, j_out) {
                            let w6b = phase(jp + jrb + hb + jw)
                                * hat(pb)
                                * hat(j_out)
                                * wigner6j(jp, jrb, pb, hb, jw, j_out);
                            tbl[base + j_out2] = comp * w6b * phase(jp + j_out - jw);
                        }
                    }
                }
            }
            tbl
        } else {
            Vec::new()
        };

        let eval_bra_row = |st: &super::basis::Ea3p2hState| -> f64 {
            let hp_b = self.bra.t3_basis.hole_pairs[st.h_idx];
            let hb = hp_b.jh as f64;
            let p_peels = &bra_flat.p_peels[st.p_idx];
            let h_legs_flat = &bra_flat.h_legs[st.h_idx];
            let mut acc = 0.0;

            // `dF_vv` (zero-HashMap, zero-`wigner6j` flat lookup)
            let vv_base = st.h_idx * n_p_pairs;
            for &(pp_id, rb_pos, p_ang_id, _jp_u, wp) in p_peels {
                let klist = &ket_vv_flat[vv_base + pp_id as usize];
                if klist.is_empty() {
                    continue;
                }
                let rb_u = rb_pos as usize;
                let pa_jh_base = (p_ang_id as usize * n_jh + hp_b.jh) * n_vv_pk2;
                for &(pk2_i, rc_pos, kv) in klist {
                    let dv = df_vv_mat[(rb_u, rc_pos as usize)];
                    if dv == 0.0 {
                        continue;
                    }
                    let jrk_i = orb_jrk_id[rc_pos as usize] as usize;
                    let lv = df_vv_lift_tbl[(pa_jh_base + pk2_i as usize) * n_jrk + jrk_i];
                    if lv != 0.0 {
                        acc += kv * wp * dv * lv;
                    }
                }
            }

            // `dW_oo` and `dF_hh` (same `p_idx`, zero-HashMap, zero-`wigner6j` flat lookup)
            let pj_jh_base = (bra_flat.p_j2_id_by_p[st.p_idx] as usize * n_jh + hp_b.jh) * n_jh_k;
            for &(hi_k, rk) in &ket_by_p[st.p_idx] {
                let rv = r3[rk];
                let hp_k = self.ket.t3_basis.hole_pairs[hi_k];
                let l_hh = dw_oo_lift_tbl[pj_jh_base + hp_k.jh];
                if l_hh == 0.0 {
                    continue;
                }
                let r_lhh = rv * l_hh;
                let dw = dw_oo_mat[(st.h_idx, hi_k)];
                if dw != 0.0 {
                    acc += r_lhh * dw;
                }
                let h_legs_k = pair_legs(cs, hp_k.i, hp_k.j, hp_k.jh);
                let nh_k = pair_leg_count(hp_k.i, hp_k.j);
                for &(hb1_pos, hs_b_pos, ha_id, whb) in h_legs_flat {
                    let hh_base = (ha_id as usize * n_jh_k + hp_k.jh) * n_jhk1;
                    let w_hb = r_lhh * whb;
                    for &(hk1, hs_k, whk) in &h_legs_k[..nh_k] {
                        let hk1_pos = h.pos[hk1];
                        if hs_b_pos as usize != h.pos[hs_k] {
                            continue;
                        }
                        let dh = df_hh_mat[(hk1_pos, hb1_pos as usize)];
                        if dh != 0.0 {
                            let jhk1_i = orb_jhk1_id[hk1_pos] as usize;
                            acc -= w_hb * whk * dh * df_hh_lift_tbl[hh_base + jhk1_i];
                        }
                    }
                }
            }

            // `dW_ph`, `dW_3^{pp,h}`, `dW_3^{p,hh}` (zero HashMap lookups, L1-resident dot products)
            let has_dw = !dw_prods.is_empty();
            for &(pp_id, rb_spec_pos, p_ang_id, jp_u, wp) in p_peels {
                let jp = jp_u as f64;
                let pa_u = p_ang_id as usize;
                let rb_u = rb_spec_pos as usize;
                let jrb = 0.5 * f64::from(bra_flat.p_ang_list[pa_u].2);
                let pp_u = pp_id as usize;
                for &(hb1_pos, hs_pos, h_ang_id, whb) in h_legs_flat {
                    let ha_u = h_ang_id as usize;
                    let jhb = 0.5 * f64::from(bra_flat.h_ang_list[ha_u].1);
                    let jhs = 0.5 * f64::from(bra_flat.h_ang_list[ha_u].2);
                    if has_dw {
                        let b_flat = hb1_pos as usize * nv + rb_u;
                        let j0_2_lo = ((jp - jhs).abs() * 2.0).round() as usize;
                        let j0_2_hi = (((jp + jhs) * 2.0).round() as usize).min(max_j02);
                        let s_base = (pp_u * nc + hs_pos as usize) * n_j02;
                        let c9_ang_base = (pa_u * n_h_ang + ha_u) * n_rb;
                        let base_b = wp * whb;
                        for j0_2 in (j0_2_lo..=j0_2_hi).step_by(2) {
                            let s_id = s_key_flat[s_base + j0_2];
                            if s_id == u32::MAX {
                                continue;
                            }
                            for &rb_k in &s_active_rbs[s_id as usize] {
                                let rb_ku = rb_k as usize;
                                let Some(merged) = &dw_by_rb[rb_ku] else { continue };
                                let col = merged.b_col[b_flat];
                                if col == u32::MAX {
                                    continue;
                                }
                                let sr = merged.s_row[s_id as usize] as usize;
                                let kv = merged.data[sr * merged.n_b + col as usize];
                                if kv != 0.0 {
                                    acc += base_b
                                        * c9_ph_table[(c9_ang_base + rb_ku) * n_j02 + j0_2]
                                        * kv;
                                }
                            }
                        }
                    }
                    if has_pph {
                        let jo2_lo = ((jp - jhb).abs() * 2.0).round() as usize;
                        let jo2_hi = (((jp + jhb) * 2.0).round() as usize).min(max_pph_jo2);
                        let r_slot = pp_u * nc + hb1_pos as usize;
                        let c_slot = rb_u * nc + hs_pos as usize;
                        let c9_ang_base = (pa_u * n_h_ang + ha_u) * n_pph_jo2;
                        let wph = wp * whb;
                        for j_out2 in (jo2_lo..=jo2_hi).step_by(2) {
                            let Some(blk) = &pph_fact[j_out2] else { continue };
                            let row_i = blk.row_flat[r_slot];
                            if row_i == u32::MAX {
                                continue;
                            }
                            let col_list = &blk.col_flat[c_slot];
                            if col_list.is_empty() {
                                continue;
                            }
                            let x_row = &blk.x_rows[row_i as usize * nc..(row_i as usize + 1) * nc];
                            let c9_base = (c9_ang_base + j_out2) * n_pph_j0;
                            for &(j0, col_i) in col_list {
                                let k_col =
                                    &blk.k_cols[col_i as usize * nc..(col_i as usize + 1) * nc];
                                let mut dot = 0.0;
                                for hi in 0..nc {
                                    dot += x_row[hi] * k_col[hi];
                                }
                                if dot != 0.0 {
                                    acc += wph * c9_pph_table[c9_base + j0 as usize] * dot;
                                }
                            }
                        }
                    }
                }
                if has_phh {
                    let jo2_lo = ((jrb - hb).abs() * 2.0).round() as usize;
                    let jo2_hi = (((jrb + hb) * 2.0).round() as usize).min(max_phh_jo2);
                    let phh_jp_base = jp_u as usize * n_phh_jo2;
                    let rh_slot = st.h_idx * nv + rb_u;
                    let w6_base = (pa_u * n_jh + hp_b.jh) * n_phh_jo2;
                    for j_out2 in (jo2_lo..=jo2_hi).step_by(2) {
                        let (Some(x_blk), Some(k_by_pp)) =
                            (&phh_x_by_jo2[j_out2], &phh_k_by_jp_jo2[phh_jp_base + j_out2])
                        else {
                            continue;
                        };
                        let rh_i = x_blk.rh_flat[rh_slot];
                        if rh_i == u32::MAX {
                            continue;
                        }
                        let k_list = &k_by_pp[pp_u];
                        if k_list.is_empty() {
                            continue;
                        }
                        let x_col = &x_blk.x_cols[rh_i as usize * nv..(rh_i as usize + 1) * nv];
                        let mut dot = 0.0;
                        for &(e_pos, kw) in k_list {
                            dot += kw * x_col[e_pos as usize];
                        }
                        if dot != 0.0 {
                            acc += wp * w6_phh_table[w6_base + j_out2] * dot;
                        }
                    }
                }
            }
            acc
        };
        #[cfg(not(target_arch = "wasm32"))]
        self.bra.t3_basis.states.par_iter().zip(out3.par_iter_mut()).for_each(|(st, dst)| {
            *dst += eval_bra_row(st);
        });
        #[cfg(target_arch = "wasm32")]
        for (st, dst) in self.bra.t3_basis.states.iter().zip(out3.iter_mut()) {
            *dst += eval_bra_row(st);
        }
        if let (Some(ts), Some(t_kpp), Some(t_kph), Some(t_dwk), Some(t_vv)) =
            (tp_start, tp_kpp, tp_kph, tp_dwk, tp_vv)
        {
            let total_ms = ts.elapsed().as_secs_f64() * 1e3;
            if total_ms > 50.0 {
                eprintln!(
                    "[sdt-prof] term4_fwd k={k} jw={jw:.1} jv={jv:.1} k_pp={:.1} ket_ph={:.1} dw_ket={:.1} vvvv={:.1} bra={:.1} total={total_ms:.1}",
                    t_kpp.duration_since(ts).as_secs_f64() * 1e3,
                    t_kph.duration_since(t_kpp).as_secs_f64() * 1e3,
                    t_dwk.duration_since(t_kph).as_secs_f64() * 1e3,
                    t_vv.duration_since(t_dwk).as_secs_f64() * 1e3,
                    t_vv.elapsed().as_secs_f64() * 1e3
                );
            }
        }
    }

    fn term4_grad(
        &self,
        l3: &[f64],
        r3: &[f64],
        ket_cache: Option<&EaKetDriveCache>,
        x1_adj: &mut [f64],
        x2_adj: &mut [f64],
        adj_x2_ph: &mut HashMap<PhKey, f64>,
    ) {
        let h = self.core.hbar();
        let cs = h.cs;
        let k = self.k();
        let kf = k as f64;
        let hk = hat(kf);
        let par = self.parity();
        let jv = self.jv();
        let jw = self.jw();
        let comp = component_ea(k, jw, jv);

        // Disconnected `P_3(X_1 (H_{2,3} R_3) + X_2 (H_{1,3} R_3))`.
        let owned_r12;
        let r12_d: &[f64] = match ket_cache {
            Some(kc) => kc.r12_d.as_slice(),
            None => {
                owned_r12 = self.ket.h3.apply_12_from_3_ea(
                    &self.ket.ea_sd.singles,
                    &self.ket.ea_sd.pairs,
                    &self.ket.t3_basis,
                    r3,
                );
                owned_r12.as_slice()
            }
        };
        let nk1 = self.ket.ea_sd.singles.len();
        self.p3_x1_r2_adj_x1(l3, &r12_d[nk1..], x1_adj);
        self.p3_x2_r1_adj_x2(l3, &r12_d[..nk1], x2_adj);

        // 0-body `dE_0`.
        if k == 0 && par == 0 && (jw - jv).abs() < 1e-12 {
            let lr: f64 = l3.iter().zip(r3).map(|(a, b)| a * b).sum();
            if lr != 0.0 {
                for (si, s) in self.core.sd.basis.singles.iter().enumerate() {
                    x1_adj[si] += lr * hat(cs.orbs[s.i].j) * h.f(s.i, s.a);
                }
                for (di, d) in self.core.sd.basis.doubles.iter().enumerate() {
                    if d.jp == d.jh {
                        x2_adj[di] +=
                            lr * hat(d.jp as f64) * h.ladders.oovv(d.jp, d.i, d.j, d.a, d.b);
                    }
                }
            }
        }

        let owned_k_pp;
        let (k_pph, k_phh) = match ket_cache {
            Some(kc) => (&kc.k_pph, &kc.k_phh),
            None => {
                owned_k_pp = self.build_k_pph_phh(r3);
                (&owned_k_pp.0, &owned_k_pp.1)
            }
        };
        let owned_ket_idx;
        let (ket_by_h, ket_by_p, ket_vv_map, ket_ph_map) = match ket_cache {
            Some(kc) => (&kc.ket_by_h, &kc.ket_by_p, &kc.ket_vv_map, &kc.ket_ph_map),
            None => {
                owned_ket_idx = build_ket_t3_indices_for(cs, self.ket, jv, r3);
                (&owned_ket_idx.0, &owned_ket_idx.1, &owned_ket_idx.2, &owned_ket_idx.3)
            }
        };
        let owned_kvvvv;
        let ket_vvvv = match ket_cache {
            Some(kc) => kc.ket_vvvv.as_slice(),
            None => {
                owned_kvvvv = build_ket_vvvv_for(h, self.ket, ket_by_h, r3);
                owned_kvvvv.as_slice()
            }
        };

        // Factorized parallel `dW_vvvv` adjoint reusing cached `ket_vvvv` (`u_mat`, `z_mat`).
        let nv = cs.virt_indices.len();
        let n_hp_k = self.ket.t3_basis.hole_pairs.len();
        let mut bra_by_h_rc: Vec<HashMap<usize, Vec<(usize, usize, usize, f64, f64)>>> =
            vec![HashMap::default(); self.bra.t3_basis.hole_pairs.len()];
        for (row, st) in self.bra.t3_basis.states.iter().enumerate() {
            let lv = l3[row];
            if lv == 0.0 {
                continue;
            }
            let p_b = &self.bra.t3_basis.particles[st.p_idx];
            let pb_j = 0.5 * f64::from(p_b.j2);
            let m = &mut bra_by_h_rc[st.h_idx];
            for pp_b in &p_b.peel {
                m.entry(h.pos[pp_b.spectator]).or_default().push((
                    pp_b.j,
                    pp_b.p,
                    pp_b.q,
                    lv * pp_b.weight,
                    pb_j,
                ));
            }
        }
        let n_x1 = x1_adj.len();
        let n_x2 = x2_adj.len();
        let run_vvvv_grad = |blk: &KetVvvvBlock| -> (Vec<f64>, Vec<f64>) {
            let mut dx1 = vec![0.0_f64; n_x1];
            let mut dx2 = vec![0.0_f64; n_x2];
            if blk.n_sl == 0 {
                return (dx1, dx2);
            }
            let par_cd = if !blk.mp_list.is_empty() {
                let (m, pb) = blk.mp_list[0];
                (cs.orbs[m].l + cs.orbs[pb].l) % 2
            } else if !blk.mn_list.is_empty() {
                let (m, n) = blk.mn_list[0];
                (cs.orbs[m].l + cs.orbs[n].l) % 2
            } else {
                return (dx1, dx2);
            };
            let jpkf = blk.jp_k as f64;
            let par_ab = (par + par_cd) % 2;
            let n_pk2 = blk.pk2_list.len();
            for jp_b in blk.jp_k.abs_diff(k)..=(blk.jp_k + k) {
                let ab_pairs = vv_pairs_for(cs, jp_b, par_ab);
                if ab_pairs.is_empty() {
                    continue;
                }
                let ab_map: HashMap<(usize, usize), usize> =
                    ab_pairs.iter().enumerate().map(|(i, &p)| (p, i)).collect();
                let n_ab = ab_pairs.len();
                let mut adj_v = colmat::Mat::zeros(n_ab, blk.n_sl);
                let mut any_v = false;
                for (h_idx, b_map) in bra_by_h_rc.iter().enumerate() {
                    if h_idx >= n_hp_k || b_map.is_empty() {
                        continue;
                    }
                    let jh = self.bra.t3_basis.hole_pairs[h_idx].jh as f64;
                    let h_nv_base = h_idx * nv;
                    for (&rc_pos, b_list) in b_map {
                        let jr = cs.orbs[cs.virt_indices[rc_pos]].j;
                        let sl_base = (h_nv_base + rc_pos) * n_pk2;
                        for (pk2_i, &pk2) in blk.pk2_list.iter().enumerate() {
                            let sl_i = blk.sl_flat[sl_base + pk2_i];
                            if sl_i == u32::MAX {
                                continue;
                            }
                            let pk = 0.5 * pk2 as f64;
                            let sl_u = sl_i as usize;
                            for &(b_jp, b_p, b_q, lwp, pb_j) in b_list {
                                if b_jp != jp_b || !triangle(pb_j, pk, kf) {
                                    continue;
                                }
                                let Some(&ab_i) = ab_map.get(&(b_p, b_q)) else { continue };
                                let l_pp = lift(pb_j, pk, jh, jw, jv, kf);
                                if l_pp == 0.0 {
                                    continue;
                                }
                                let w =
                                    comp * lwp * lift(jp_b as f64, jpkf, jr, pb_j, pk, kf) * l_pp;
                                if w != 0.0 {
                                    adj_v[(ab_i, sl_u)] += w;
                                    any_v = true;
                                }
                            }
                        }
                    }
                }
                if !any_v {
                    continue;
                }
                let jpbf = jp_b as f64;
                if !blk.mp_list.is_empty() {
                    let adj_c_u = crate::linalg::matmul_tr_b(&adj_v, &blk.u_mat);
                    for (ab_i, &(a, b)) in ab_pairs.iter().enumerate() {
                        let p_legs = pair_legs(cs, a, b, jp_b);
                        let np = pair_leg_count(a, b);
                        for &(pa, pb, wleg) in &p_legs[..np] {
                            let (jpa, jpb_o) = (cs.orbs[pa].j, cs.orbs[pb].j);
                            for &m in &cs.core_indices {
                                let Some(si) = self.core.s_idx(pa, m) else { continue };
                                let Some(&ur) = blk.mp_map.get(&(m, pb)) else { continue };
                                let av = adj_c_u[(ab_i, ur)];
                                if av != 0.0 {
                                    dx1[si] -= av
                                        * wleg
                                        * lift(jpa, cs.orbs[m].j, jpb_o, jpbf, jpkf, kf)
                                        * hk;
                                }
                            }
                        }
                    }
                }
                if !blk.mn_list.is_empty() {
                    let adj_c_z = crate::linalg::matmul_tr_b(&adj_v, &blk.z_mat);
                    for (ab_i, &(a, b)) in ab_pairs.iter().enumerate() {
                        for (zr, &(m, n)) in blk.mn_list.iter().enumerate() {
                            let av = adj_c_z[(ab_i, zr)];
                            if av != 0.0 {
                                if let Some(di) = self.core.d_idx(a, b, jp_b, m, n, blk.jp_k) {
                                    dx2[di] += av * hk;
                                }
                            }
                        }
                    }
                }
            }
            (dx1, dx2)
        };
        #[cfg(not(target_arch = "wasm32"))]
        let (dx1_vv, dx2_vv) = ket_vvvv.par_iter().map(run_vvvv_grad).reduce(
            || (vec![0.0_f64; n_x1], vec![0.0_f64; n_x2]),
            |(mut a1, mut a2), (b1, b2)| {
                for (d, s) in a1.iter_mut().zip(b1) {
                    *d += s;
                }
                for (d, s) in a2.iter_mut().zip(b2) {
                    *d += s;
                }
                (a1, a2)
            },
        );
        #[cfg(target_arch = "wasm32")]
        let (dx1_vv, dx2_vv) = ket_vvvv.iter().fold(
            (vec![0.0_f64; n_x1], vec![0.0_f64; n_x2]),
            |(mut a1, mut a2), blk| {
                let (b1, b2) = run_vvvv_grad(blk);
                for (d, s) in a1.iter_mut().zip(b1) {
                    *d += s;
                }
                for (d, s) in a2.iter_mut().zip(b2) {
                    *d += s;
                }
                (a1, a2)
            },
        );
        for (d, s) in x1_adj.iter_mut().zip(dx1_vv) {
            *d += s;
        }
        for (d, s) in x2_adj.iter_mut().zip(dx2_vv) {
            *d += s;
        }

        // Parallel accumulation of adjoints of `dF_vv`, `dF_hh`, `dW_oo`, `dW_ph`, `x_pph`, `x_phh`.
        #[derive(Default)]
        struct Term4GradAcc {
            adj_df_vv: HashMap<(usize, usize), f64>,
            adj_df_hh: HashMap<(usize, usize), f64>,
            adj_dw_oo: HashMap<DwOoKey, f64>,
            bra_ph_map:
                HashMap<(usize, usize, usize, usize, usize), HashMap<(usize, usize, usize), f64>>,
            adj_x_pph: HashMap<(usize, usize, usize, usize, usize, usize), f64>,
            adj_x_phh: HashMap<(usize, usize, usize, usize, usize, usize), f64>,
        }
        let merge_t4 = |mut a: Term4GradAcc, b: Term4GradAcc| -> Term4GradAcc {
            for (k, v) in b.adj_df_vv {
                *a.adj_df_vv.entry(k).or_insert(0.0) += v;
            }
            for (k, v) in b.adj_df_hh {
                *a.adj_df_hh.entry(k).or_insert(0.0) += v;
            }
            for (k, v) in b.adj_dw_oo {
                *a.adj_dw_oo.entry(k).or_insert(0.0) += v;
            }
            for (k, bm) in b.bra_ph_map {
                let am = a.bra_ph_map.entry(k).or_default();
                for (sk, v) in bm {
                    *am.entry(sk).or_insert(0.0) += v;
                }
            }
            for (k, v) in b.adj_x_pph {
                *a.adj_x_pph.entry(k).or_insert(0.0) += v;
            }
            for (k, v) in b.adj_x_phh {
                *a.adj_x_phh.entry(k).or_insert(0.0) += v;
            }
            a
        };
        let eval_t4_row = |acc: &mut Term4GradAcc,
                           w9_cache: &mut HashMap<u128, f64>,
                           row: usize,
                           st: &super::basis::Ea3p2hState| {
            let lv = l3[row];
            if lv == 0.0 {
                return;
            }
            let p_b = &self.bra.t3_basis.particles[st.p_idx];
            let hp_b = self.bra.t3_basis.hole_pairs[st.h_idx];
            let pb = 0.5 * f64::from(p_b.j2);
            let hb = hp_b.jh as f64;
            let j2_of = |orb: usize| (2.0 * cs.orbs[orb].j).round() as u8;

            for pp_b in &p_b.peel {
                let Some(kmap) = ket_vv_map.get(&(st.h_idx, pp_b.p, pp_b.q, pp_b.j)) else {
                    continue;
                };
                let jrb = cs.orbs[pp_b.spectator].j;
                let jpf = pp_b.j as f64;
                for (&(pk2, rc_k), &kv) in kmap {
                    let pk = 0.5 * pk2 as f64;
                    if !triangle(pb, pk, kf) {
                        continue;
                    }
                    let l_pp = lift(pb, pk, hb, jw, jv, kf);
                    let jrk = cs.orbs[rc_k].j;
                    let c = comp
                        * lv
                        * kv
                        * pp_b.weight
                        * phase(jpf + jrb - pb + jpf + jrk - pk)
                        * lift(jrb, jrk, jpf, pb, pk, kf)
                        * l_pp;
                    if c != 0.0 {
                        *acc.adj_df_vv.entry((pp_b.spectator, rc_k)).or_insert(0.0) += c;
                    }
                }
            }

            let h_legs_b = pair_legs(cs, hp_b.i, hp_b.j, hp_b.jh);
            let nh_b = pair_leg_count(hp_b.i, hp_b.j);
            for &(hi_k, rk) in &ket_by_p[st.p_idx] {
                let rv = r3[rk];
                let hp_k = self.ket.t3_basis.hole_pairs[hi_k];
                let hk_j = hp_k.jh as f64;
                if !triangle(hb, hk_j, kf) {
                    continue;
                }
                let l_hh = phase(pb + hb - jw + pb + hk_j - jv) * lift(hb, hk_j, pb, jw, jv, kf);
                if l_hh != 0.0 {
                    *acc.adj_dw_oo
                        .entry((hp_b.jh, hp_b.i, hp_b.j, hp_k.jh, hp_k.i, hp_k.j))
                        .or_insert(0.0) += comp * lv * rv * l_hh;
                }
                let h_legs_k = pair_legs(cs, hp_k.i, hp_k.j, hp_k.jh);
                let nh_k = pair_leg_count(hp_k.i, hp_k.j);
                for &(hb1, hs_b, whb) in &h_legs_b[..nh_b] {
                    for &(hk1, hs_k, whk) in &h_legs_k[..nh_k] {
                        if hs_b != hs_k {
                            continue;
                        }
                        let (jhb1, jhk1, jhs) = (cs.orbs[hb1].j, cs.orbs[hk1].j, cs.orbs[hs_b].j);
                        let c = comp
                            * lv
                            * rv
                            * whb
                            * whk
                            * phase(jhb1 - jhk1 + kf)
                            * lift(jhb1, jhk1, jhs, hb, hk_j, kf)
                            * l_hh;
                        if c != 0.0 {
                            *acc.adj_df_hh.entry((hk1, hb1)).or_insert(0.0) -= c;
                        }
                    }
                }
            }

            for pp_b in &p_b.peel {
                let jp = pp_b.j as f64;
                let jrb = cs.orbs[pp_b.spectator].j;
                let jrb2 = j2_of(pp_b.spectator);
                for &(hb1, hs_b, whb) in &h_legs_b[..nh_b] {
                    let (jhb, jhs) = (cs.orbs[hb1].j, cs.orbs[hs_b].j);
                    let (jhb2, jhs2) = (j2_of(hb1), j2_of(hs_b));
                    let j0_2_lo = ((jp - jhs).abs() * 2.0).round() as usize;
                    let j0_2_hi = ((jp + jhs) * 2.0).round() as usize;
                    let rb_lo = (jrb - jhb).abs().round() as usize;
                    let rb_hi = (jrb + jhb).round() as usize;
                    let ph_b = phase(jp + jrb - pb) * hat(pb) * hat(hb);
                    for j0_2 in (j0_2_lo..=j0_2_hi).step_by(2) {
                        let key = (pp_b.p, pp_b.q, pp_b.j, hs_b, j0_2);
                        if !ket_ph_map.contains_key(&key) {
                            continue;
                        }
                        let j0 = 0.5 * j0_2 as f64;
                        let base_b = lv * pp_b.weight * whb * ph_b * hat(j0);
                        for rb in rb_lo..=rb_hi {
                            if !triangle(j0, rb as f64, jw) {
                                continue;
                            }
                            let c9_key = u128::from_le_bytes([
                                0,
                                jrb2,
                                pp_b.j as u8,
                                p_b.j2 as u8,
                                jhb2,
                                jhs2,
                                hp_b.jh as u8,
                                rb as u8,
                                j0_2 as u8,
                                0,
                                0,
                                0,
                                0,
                                0,
                                0,
                                0,
                            ]);
                            let w9 = *w9_cache.entry(c9_key).or_insert_with(|| {
                                hat(rb as f64)
                                    * wigner9j(jrb, jp, pb, jhb, jhs, hb, rb as f64, j0, jw)
                            });
                            let w9b = base_b * w9;
                            if w9b != 0.0 {
                                *acc.bra_ph_map
                                    .entry(key)
                                    .or_default()
                                    .entry((rb, pp_b.spectator, hb1))
                                    .or_insert(0.0) += w9b;
                            }
                        }
                    }
                    let jo2_lo = ((jp - jhb).abs() * 2.0).round() as usize;
                    let jo2_hi = ((jp + jhb) * 2.0).round() as usize;
                    let j0_lo = (jrb - jhs).abs().round() as usize;
                    let j0_hi = (jrb + jhs).round() as usize;
                    for j_out2 in (jo2_lo..=jo2_hi).step_by(2) {
                        let j_out = 0.5 * j_out2 as f64;
                        for &h_int in &cs.core_indices {
                            let jhi = cs.orbs[h_int].j;
                            let mut c = 0.0;
                            for j0 in j0_lo..=j0_hi {
                                let Some(&kv) = k_pph.get(&(pp_b.spectator, hs_b, j0, h_int))
                                else {
                                    continue;
                                };
                                let j0f = j0 as f64;
                                if triangle(j_out, j0f, jw) {
                                    let c9_key = u128::from_le_bytes([
                                        1,
                                        pp_b.j as u8,
                                        jrb2,
                                        p_b.j2 as u8,
                                        jhb2,
                                        jhs2,
                                        hp_b.jh as u8,
                                        j_out2 as u8,
                                        j0 as u8,
                                        0,
                                        0,
                                        0,
                                        0,
                                        0,
                                        0,
                                        0,
                                    ]);
                                    let w9b = *w9_cache.entry(c9_key).or_insert_with(|| {
                                        hat(pb)
                                            * hat(hb)
                                            * hat(j_out)
                                            * hat(j0f)
                                            * wigner9j(jp, jrb, pb, jhb, jhs, hb, j_out, j0f, jw)
                                    });
                                    c += w9b * lift(j_out, jhi, j0f, jw, jv, kf) * kv;
                                }
                            }
                            if c != 0.0 {
                                *acc.adj_x_pph
                                    .entry((pp_b.p, pp_b.q, pp_b.j, hb1, j_out2, h_int))
                                    .or_insert(0.0) += comp * lv * pp_b.weight * whb * c;
                            }
                        }
                    }
                }
                let jo2_lo = ((jrb - hb).abs() * 2.0).round() as usize;
                let jo2_hi = ((jrb + hb) * 2.0).round() as usize;
                for j_out2 in (jo2_lo..=jo2_hi).step_by(2) {
                    let j_out = 0.5 * j_out2 as f64;
                    if !triangle(jp, j_out, jw) {
                        continue;
                    }
                    for &e_int in &cs.virt_indices {
                        let Some(&kv) = k_phh.get(&(pp_b.p, pp_b.q, pp_b.j, e_int)) else {
                            continue;
                        };
                        let jei = cs.orbs[e_int].j;
                        let w6b = phase(jp + jrb + hb + jw)
                            * hat(pb)
                            * hat(j_out)
                            * wigner6j(jp, jrb, pb, hb, jw, j_out);
                        let c = comp
                            * lv
                            * pp_b.weight
                            * w6b
                            * phase(jp + j_out - jw + jp + jei - jv)
                            * lift(j_out, jei, jp, jw, jv, kf)
                            * kv;
                        if c != 0.0 {
                            *acc.adj_x_phh
                                .entry((pp_b.spectator, hp_b.i, hp_b.j, hp_b.jh, j_out2, e_int))
                                .or_insert(0.0) += c;
                        }
                    }
                }
            }
        };
        #[cfg(not(target_arch = "wasm32"))]
        let t4_acc = self
            .bra
            .t3_basis
            .states
            .par_iter()
            .enumerate()
            .fold(
                || (Term4GradAcc::default(), HashMap::<u128, f64>::default()),
                |(mut acc, mut w9c), (row, st)| {
                    eval_t4_row(&mut acc, &mut w9c, row, st);
                    (acc, w9c)
                },
            )
            .map(|(acc, _)| acc)
            .reduce(Term4GradAcc::default, merge_t4);
        #[cfg(target_arch = "wasm32")]
        let t4_acc = {
            let mut acc = Term4GradAcc::default();
            let mut w9c = HashMap::<u128, f64>::default();
            for (row, st) in self.bra.t3_basis.states.iter().enumerate() {
                eval_t4_row(&mut acc, &mut w9c, row, st);
            }
            acc
        };
        let _ = merge_t4;

        let mut adj_dw_ph: HashMap<DwPhKey, f64> = HashMap::default();
        for (key, bmap) in &t4_acc.bra_ph_map {
            let Some(kmap) = ket_ph_map.get(key) else {
                continue;
            };
            let j0 = 0.5 * key.4 as f64;
            for (&(rb, rc_b, hb1), &bv) in bmap {
                for (&(rc, rc_k, hk1), &kv) in kmap {
                    if rb.abs_diff(rc) > k || rb + rc < k {
                        continue;
                    }
                    let c = comp * bv * kv * lift(rb as f64, rc as f64, j0, jw, jv, kf);
                    if c != 0.0 {
                        *adj_dw_ph.entry((rb, rc_b, hb1, rc, rc_k, hk1)).or_insert(0.0) += c;
                    }
                }
            }
        }

        self.core.build_df_1b_adjoint(&t4_acc.adj_df_vv, &t4_acc.adj_df_hh, x1_adj, x2_adj);
        self.core.build_dw_oooo_adjoint(&t4_acc.adj_dw_oo, x1_adj, x2_adj);
        self.core.build_dw_ph_adjoint(&adj_dw_ph, x1_adj, adj_x2_ph);
        self.build_x_pph_phh_adj(&t4_acc.adj_x_pph, &t4_acc.adj_x_phh, x2_adj);
    }

    // -----------------------------------------------------------------------
    // Term 5 + 6a + 6b helpers (`iv_f`, `io_f`, `N(X_3)`, `M(X_3)`, `D_1p2p`, `D_1h`, `Kernels A/B/C`)
    // -----------------------------------------------------------------------

    fn add_iv_io_f_fwd(
        &self,
        x2: &[f64],
        iv_tot: &mut HashMap<IKey, f64>,
        io_tot: &mut HashMap<IKey, f64>,
    ) {
        add_iv_io_f_for(self.core, x2, iv_tot, io_tot);
    }

    fn add_iv_io_f_adj(
        &self,
        adj_iv_tot: &HashMap<IKey, f64>,
        adj_io_tot: &HashMap<IKey, f64>,
        x2_adj: &mut [f64],
    ) {
        let h = self.core.hbar();
        let cs = h.cs;
        let hk = hat(self.k() as f64);
        for (di, d) in self.core.sd.basis.doubles.iter().enumerate() {
            let mut acc = 0.0;
            let h_legs = pair_legs(cs, d.i, d.j, d.jh);
            let nh = pair_leg_count(d.i, d.j);
            for &(k_o, m, wh) in &h_legs[..nh] {
                for &d_o in &cs.virt_indices {
                    if let Some(&av) = adj_iv_tot.get(&(d.jp, d.a, d.b, d.jh, k_o, d_o)) {
                        let fv = h.f(m, d_o);
                        if fv != 0.0 {
                            acc -= av * hk * wh * fv;
                        }
                    }
                }
            }
            let p_legs = pair_legs(cs, d.a, d.b, d.jp);
            let np = pair_leg_count(d.a, d.b);
            for &(c, e, wp) in &p_legs[..np] {
                for &l in &cs.core_indices {
                    if let Some(&av) = adj_io_tot.get(&(d.jh, d.i, d.j, d.jp, c, l)) {
                        let fv = h.f(l, e);
                        if fv != 0.0 {
                            acc += av * hk * wp * fv;
                        }
                    }
                }
            }
            x2_adj[di] += acc;
        }
    }

    fn add_n_m_x3_fwd(
        &self,
        x3: &[f64],
        iv_tot: &mut HashMap<IKey, f64>,
        io_tot: &mut HashMap<IKey, f64>,
    ) {
        add_n_m_x3_for(self.core, x3, iv_tot, io_tot);
    }

    fn add_n_m_x3_adj(
        &self,
        adj_iv_tot: &HashMap<IKey, f64>,
        adj_io_tot: &HashMap<IKey, f64>,
        x3_adj: &mut [f64],
    ) {
        let h = self.core.hbar();
        let cs = h.cs;
        let k = self.k();
        let kf = k as f64;
        let hk = hat(kf);
        for (row, st) in self.core.t3_basis.states.iter().enumerate() {
            let p_tr = &self.core.t3_basis.particles[st.p_idx];
            let h_tr = &self.core.t3_basis.holes[st.h_idx];
            let big_p = 0.5 * f64::from(p_tr.j2);
            let big_h = 0.5 * f64::from(h_tr.j2);
            let mut acc = 0.0;
            for pp in &p_tr.peel {
                let jp = pp.j as f64;
                let jd = cs.orbs[pp.spectator].j;
                for hh in &h_tr.peel {
                    let jh = hh.j as f64;
                    let ji = cs.orbs[hh.spectator].j;
                    let wpwh = pp.weight * hh.weight;
                    for &c in &cs.virt_indices {
                        let jc = cs.orbs[c].j;
                        if !triangle(jh, jd, jc) {
                            continue;
                        }
                        let v = h.ladders.oovv(hh.j, hh.p, hh.q, c, pp.spectator)
                            / pair_norm(c, pp.spectator);
                        if v == 0.0 {
                            continue;
                        }
                        let lo = (ji - jc).abs().round().max((pp.j.abs_diff(k)) as f64) as usize;
                        let hi = (ji + jc).round().min((pp.j + k) as f64) as usize;
                        for jic in lo..=hi {
                            let Some(&av) =
                                adj_iv_tot.get(&(pp.j, pp.p, pp.q, jic, hh.spectator, c))
                            else {
                                continue;
                            };
                            let jicf = jic as f64;
                            if triangle(jd, big_h, jicf) {
                                let ang = -phase(big_h + jc + jp + jh + kf)
                                    * hk
                                    * hat(big_p)
                                    * hat(big_h)
                                    * hat(jh)
                                    * hat(jicf)
                                    * wigner6j(jp, jd, big_p, big_h, kf, jicf)
                                    * wigner6j(jc, jd, jh, big_h, ji, jicf);
                                acc += av * wpwh * v * ang;
                            }
                        }
                    }
                    for &kh in &cs.core_indices {
                        let jkh = cs.orbs[kh].j;
                        if !triangle(jp, ji, jkh) {
                            continue;
                        }
                        let v = h.ladders.oovv(pp.j, kh, hh.spectator, pp.p, pp.q)
                            / pair_norm(kh, hh.spectator);
                        if v == 0.0 {
                            continue;
                        }
                        let lo = (jd - jkh).abs().round().max((hh.j.abs_diff(k)) as f64) as usize;
                        let hi = (jd + jkh).round().min((hh.j + k) as f64) as usize;
                        for jek in lo..=hi {
                            let Some(&av) =
                                adj_io_tot.get(&(hh.j, hh.p, hh.q, jek, pp.spectator, kh))
                            else {
                                continue;
                            };
                            let jekf = jek as f64;
                            if triangle(ji, big_p, jekf) {
                                let ang = -phase(big_p + jkh + jh + jp + kf)
                                    * phase(big_p + big_h - kf)
                                    * phase(jh + jekf - kf)
                                    * hk
                                    * hat(big_h)
                                    * hat(big_p)
                                    * hat(jp)
                                    * hat(jekf)
                                    * wigner6j(jh, ji, big_h, big_p, kf, jekf)
                                    * wigner6j(jkh, ji, jp, big_p, jd, jekf);
                                acc += av * wpwh * v * ang;
                            }
                        }
                    }
                }
            }
            x3_adj[row] += acc;
        }
    }

    fn build_r2_ph(&self, r2: &[f64]) -> HashMap<(usize, usize, usize, usize), f64> {
        let cs = self.core.hbar().cs;
        let jv = self.jv();
        let mut r2_ph = HashMap::default();
        for (di, p) in self.ket.ea_sd.pairs.iter().enumerate() {
            let rv = r2[di];
            if rv == 0.0 {
                continue;
            }
            let jm = cs.orbs[p.i].j;
            let jp_r = p.jp as f64;
            let legs = pair_legs(cs, p.a, p.b, p.jp);
            let np = pair_leg_count(p.a, p.b);
            for &(r, e, wr) in &legs[..np] {
                let (jr, je) = (cs.orbs[r].j, cs.orbs[e].j);
                let lo = (je - jm).abs().max((jr - jv).abs()).round() as usize;
                let hi = (je + jm).min(jr + jv).round() as usize;
                for kk in lo..=hi {
                    let c6 = phase(jr + je + jm + jv)
                        * hat(jp_r)
                        * hat(kk as f64)
                        * wigner6j(jr, je, jp_r, jm, jv, kk as f64);
                    if c6 != 0.0 {
                        *r2_ph.entry((kk, r, e, p.i)).or_insert(0.0) += rv * wr * c6;
                    }
                }
            }
        }
        r2_ph
    }

    #[allow(clippy::type_complexity)]
    fn build_d_1p2p_and_1h(
        &self,
        r2: &[f64],
        r2_ph: &HashMap<(usize, usize, usize, usize), f64>,
    ) -> (HashMap<(usize, usize, usize, usize), f64>, HashMap<(usize, usize, usize, usize), f64>)
    {
        let h = self.core.hbar();
        let cs = h.cs;
        let jv = self.jv();
        let mut m_p: HashMap<(usize, usize, usize, usize), f64> = HashMap::default();
        let mut m_h: HashMap<(usize, usize, usize, usize), f64> = HashMap::default();
        let mut grouped: HashMap<(usize, usize, usize), Vec<(usize, f64)>> = HashMap::default();
        for (&(kk, r, e, m), &rph) in r2_ph {
            if rph != 0.0 {
                grouped.entry((kk, e, m)).or_default().push((r, rph));
            }
        }
        for (&(kk, e, m), list) in &grouped {
            let (je, jm) = (cs.orbs[e].j, cs.orbs[m].j);
            let par_em = (cs.orbs[e].l + cs.orbs[m].l) % 2;
            for &a_out in &cs.virt_indices {
                let ja = cs.orbs[a_out].j;
                for &d in &cs.virt_indices {
                    let jd = cs.orbs[d].j;
                    if (cs.orbs[a_out].l + cs.orbs[d].l) % 2 != par_em
                        || !triangle(ja, jd, kk as f64)
                    {
                        continue;
                    }
                    let lo = (jm - ja).abs().max((je - jd).abs()).round() as usize;
                    let hi = (jm + ja).min(je + jd).round() as usize;
                    let pned = pair_norm(e, d);
                    let mut vp = 0.0;
                    for jv2 in lo..=hi {
                        if e == d && !jv2.is_multiple_of(2) {
                            continue;
                        }
                        let g =
                            -phase(ja + jm - jv2 as f64) * g_ovvv(h, jv2, m, a_out, e, d) / pned;
                        if g != 0.0 {
                            vp += ((2 * jv2 + 1) as f64)
                                * wigner6j(ja, jm, jv2 as f64, je, jd, kk as f64)
                                * g;
                        }
                    }
                    if vp != 0.0 {
                        for &(r, rph) in list {
                            *m_p.entry((kk, r, a_out, d)).or_insert(0.0) += rph * vp;
                        }
                    }
                }
            }
            for &s in &cs.core_indices {
                let js = cs.orbs[s].j;
                for &n in &cs.core_indices {
                    let jn = cs.orbs[n].j;
                    if (cs.orbs[s].l + cs.orbs[n].l) % 2 != par_em || !triangle(js, jn, kk as f64) {
                        continue;
                    }
                    let lo = (jn - jm).abs().max((je - js).abs()).round() as usize;
                    let hi = (jn + jm).min(je + js).round() as usize;
                    let pnnm = pair_norm(n, m);
                    let mut vp = 0.0;
                    for jv2 in lo..=hi {
                        if n == m && !jv2.is_multiple_of(2) {
                            continue;
                        }
                        let g = g_hhvo(h, jv2, n, m, e, s) / pnnm;
                        if g != 0.0 {
                            vp += ((2 * jv2 + 1) as f64)
                                * wigner6j(jn, jm, jv2 as f64, je, js, kk as f64)
                                * g;
                        }
                    }
                    if vp != 0.0 {
                        for &(r, rph) in list {
                            *m_h.entry((kk, r, s, n)).or_insert(0.0) += rph * vp;
                        }
                    }
                }
            }
        }

        let mut d_1p2p = HashMap::default();
        let mut d_1h = HashMap::default();
        for (&(kk, r, a_out, d), &mv) in &m_p {
            let (jr, ja, jd) = (cs.orbs[r].j, cs.orbs[a_out].j, cs.orbs[d].j);
            let lo = (ja - jr).abs().max((jd - jv).abs()).round() as usize;
            let hi = (ja + jr).min(jd + jv).round() as usize;
            for jab in lo..=hi {
                if a_out == r && !jab.is_multiple_of(2) {
                    continue;
                }
                let (lo_o, hi_o, sgn) = canon_pair(cs, a_out, r, jab);
                let c6 = -phase(2.0 * jr + 2.0 * ja + jd + jv - jab as f64)
                    * hat(kk as f64)
                    * hat(jab as f64)
                    * hat(jv)
                    * wigner6j(jr, ja, jab as f64, jd, jv, kk as f64);
                *d_1p2p.entry((jab, lo_o, hi_o, d)).or_insert(0.0) +=
                    (sgn / pair_norm(a_out, r)) * c6 * mv;
            }
        }
        for (di, p) in self.ket.ea_sd.pairs.iter().enumerate() {
            let rv = r2[di];
            if rv == 0.0 {
                continue;
            }
            let js = cs.orbs[p.i].j;
            for &n in &cs.core_indices {
                let jn = cs.orbs[n].j;
                for &r in &cs.virt_indices {
                    let g = g_ovvv(h, p.jp, n, r, p.a, p.b);
                    if g == 0.0 {
                        continue;
                    }
                    let jr = cs.orbs[r].j;
                    let lo = (jr - js).abs().max((jn - jv).abs()).round() as usize;
                    let hi = (jr + js).min(jn + jv).round() as usize;
                    for jrs in lo..=hi {
                        let c6 = -phase(jr + js + jrs as f64)
                            * hat(p.jp as f64)
                            * hat(jrs as f64)
                            * hat(jv)
                            * wigner6j(jn, jr, p.jp as f64, js, jv, jrs as f64);
                        *d_1h.entry((jrs, r, p.i, n)).or_insert(0.0) += rv * g * c6;
                    }
                }
            }
        }
        for (&(kk, r, s, n), &mv) in &m_h {
            let (jr, js, jn) = (cs.orbs[r].j, cs.orbs[s].j, cs.orbs[n].j);
            let lo = (jr - js).abs().max((jn - jv).abs()).round() as usize;
            let hi = (jr + js).min(jn + jv).round() as usize;
            for jrs in lo..=hi {
                let c6 = phase(jr + js + jn + jv)
                    * phase(js + jn - kk as f64)
                    * hat(kk as f64)
                    * hat(jrs as f64)
                    * hat(jv)
                    * wigner6j(jr, js, jrs as f64, jn, jv, kk as f64);
                *d_1h.entry((jrs, r, s, n)).or_insert(0.0) += c6 * mv;
            }
        }
        (d_1p2p, d_1h)
    }

    #[allow(clippy::type_complexity)]
    fn build_kernels_r(
        &self,
        r1: &[f64],
        r2: &[f64],
        r2_ph: &HashMap<(usize, usize, usize, usize), f64>,
    ) -> (
        HashMap<usize, f64>,
        HashMap<(usize, usize, usize, usize), f64>,
        HashMap<(usize, usize, usize, usize), f64>,
    ) {
        let h = self.core.hbar();
        let cs = h.cs;
        let jv = self.jv();
        let par_v = usize::from(self.ket.t3_basis.parity);
        let mut w_hole = HashMap::default();
        for &l in &cs.core_indices {
            if cs.orbs[l].kappa != self.ket.ea_sd.kappa {
                continue;
            }
            let mut acc = 0.0;
            for (ki, &v) in self.ket.ea_sd.singles.iter().enumerate() {
                acc += h.f(l, v) * r1[ki];
            }
            for (di, p) in self.ket.ea_sd.pairs.iter().enumerate() {
                let rv = r2[di];
                if rv == 0.0 {
                    continue;
                }
                let g = h.ladders.oovv(p.jp, l, p.i, p.a, p.b) / pair_norm(l, p.i);
                if g != 0.0 {
                    acc -= rv * g * phase(p.jp as f64 + cs.orbs[p.i].j - jv) * hat(p.jp as f64)
                        / hat(jv);
                }
            }
            if acc != 0.0 {
                w_hole.insert(l, acc);
            }
        }

        let mut w_hh = HashMap::default();
        let max_jh = (2.0 * cs.core_indices.iter().map(|&i| cs.orbs[i].j).fold(0.0_f64, f64::max))
            .round() as usize;
        for (ii, &ic) in cs.core_indices.iter().enumerate() {
            for &jc in &cs.core_indices[ii..] {
                for jhc in 0..=max_jh {
                    if (ic == jc && !jhc.is_multiple_of(2))
                        || !triangle(cs.orbs[ic].j, cs.orbs[jc].j, jhc as f64)
                    {
                        continue;
                    }
                    for &l_out in &cs.core_indices {
                        let mut s = 0.0;
                        for (ki, &v) in self.ket.ea_sd.singles.iter().enumerate() {
                            s += g_hhvo(h, jhc, ic, jc, v, l_out) * r1[ki];
                        }
                        s *= hat(jhc as f64);
                        for (ia, &a) in cs.virt_indices.iter().enumerate() {
                            for &b in &cs.virt_indices[ia..] {
                                let Some(&di) = self.ket_e2_idx.get(&(l_out, a, b, jhc)) else {
                                    continue;
                                };
                                let rv = r2[di];
                                if rv == 0.0 {
                                    continue;
                                }
                                let g = h.ladders.oovv(jhc, ic, jc, a, b);
                                if g != 0.0 {
                                    s += rv
                                        * g
                                        * phase(jhc as f64 - cs.orbs[l_out].j - jv)
                                        * hat(jv);
                                }
                            }
                        }
                        if s != 0.0 {
                            w_hh.insert((jhc, ic, jc, l_out), s);
                        }
                    }
                }
            }
        }

        let mut m_ph: HashMap<(usize, usize, usize, usize), f64> = HashMap::default();
        let max_kph = (2.0
            * cs.virt_indices
                .iter()
                .map(|&v| cs.orbs[v].j)
                .chain(cs.core_indices.iter().map(|&v| cs.orbs[v].j))
                .fold(0.0_f64, f64::max))
        .round() as usize;
        for kph in 0..=max_kph {
            let kphf = kph as f64;
            for &d_out in &cs.virt_indices {
                let jd = cs.orbs[d_out].j;
                if !triangle(kphf, jv, jd) {
                    continue;
                }
                for &pc in &cs.virt_indices {
                    let jpc = cs.orbs[pc].j;
                    for &ha in &cs.core_indices {
                        let jha = cs.orbs[ha].j;
                        if !triangle(jpc, jha, kphf)
                            || !(cs.orbs[pc].l + cs.orbs[ha].l + cs.orbs[d_out].l + par_v)
                                .is_multiple_of(2)
                        {
                            continue;
                        }
                        let mut acc = 0.0;
                        for (ki, &v) in self.ket.ea_sd.singles.iter().enumerate() {
                            let rv = r1[ki];
                            if rv == 0.0 {
                                continue;
                            }
                            let lo = (jpc - jv).abs().max((jha - jd).abs()).round() as usize;
                            let hi = (jpc + jv).min(jha + jd).round() as usize;
                            let pnpv = pair_norm(pc, v);
                            for jpv in lo..=hi {
                                if pc == v && !jpv.is_multiple_of(2) {
                                    continue;
                                }
                                let g = g_ovvv(h, jpv, ha, d_out, pc, v) / pnpv;
                                if g != 0.0 {
                                    acc += rv
                                        * g
                                        * phase(jha + jd + jpv as f64)
                                        * ((2 * jpv + 1) as f64)
                                        * hat(kphf)
                                        * wigner6j(jpc, jv, jpv as f64, jd, jha, kphf);
                                }
                            }
                        }
                        if acc != 0.0 {
                            *m_ph.entry((kph, d_out, pc, ha)).or_insert(0.0) += acc;
                        }
                    }
                }
            }
        }
        let mut r2_ph_grouped: HashMap<(usize, usize, usize), Vec<(usize, f64)>> =
            HashMap::default();
        for (&(kph, a, d, i_r), &rval) in r2_ph {
            if rval != 0.0 {
                r2_ph_grouped.entry((kph, d, i_r)).or_default().push((a, rval));
            }
        }
        for (&(kph, d, i_r), list) in &r2_ph_grouped {
            let kphf = kph as f64;
            let (ji, jd) = (cs.orbs[i_r].j, cs.orbs[d].j);
            let par_id = (cs.orbs[i_r].l + cs.orbs[d].l) % 2;
            for &l in &cs.core_indices {
                let jl = cs.orbs[l].j;
                let pnil = pair_norm(i_r, l);
                for &c in &cs.virt_indices {
                    let jc = cs.orbs[c].j;
                    if (cs.orbs[l].l + cs.orbs[c].l) % 2 != par_id || !triangle(jl, jc, kphf) {
                        continue;
                    }
                    let lo = (ji - jl).abs().max((jc - jd).abs()).round() as usize;
                    let hi = (ji + jl).min(jc + jd).round() as usize;
                    let pncd = pair_norm(c, d);
                    let mut vp = 0.0;
                    for jv2 in lo..=hi {
                        if (i_r == l || c == d) && !jv2.is_multiple_of(2) {
                            continue;
                        }
                        let g = h.ladders.oovv(jv2, i_r, l, c, d) / (pnil * pncd);
                        if g != 0.0 {
                            vp += ((2 * jv2 + 1) as f64)
                                * (-phase(ji + jd + kphf))
                                * wigner6j(ji, jl, jv2 as f64, jc, jd, kphf)
                                * g;
                        }
                    }
                    if vp != 0.0 {
                        for &(a, rval) in list {
                            let ja = cs.orbs[a].j;
                            *m_ph.entry((kph, a, c, l)).or_insert(0.0) +=
                                rval * vp * phase(ja + jv + kphf) * hat(jv);
                        }
                    }
                }
            }
        }
        (w_hole, w_hh, m_ph)
    }

    #[allow(clippy::too_many_arguments)]
    fn term56_fwd(
        &self,
        x2: &[f64],
        x2_ph: &HashMap<PhKey, f64>,
        x3: &[f64],
        r1: &[f64],
        r2: &[f64],
        pre: Option<&CoreFieldPrecomp>,
        plan: Option<&SdtSectorPlan>,
        ket_cache: Option<&EaKetDriveCache>,
        bra_flat: &BraPeelFlat,
        out3: &mut [f64],
    ) {
        let h = self.core.hbar();
        let cs = h.cs;
        let nv = cs.virt_indices.len();
        let nc = cs.core_indices.len();
        let k = self.k();
        let kf = k as f64;
        let hk = hat(kf);
        let jv = self.jv();
        let jw = self.jw();
        let comp = component_ea(k, jw, jv);
        let cv = comp_v(k, jw, jv);
        let lon = longitudinal(k, jv, jw);
        let n_p_pairs = bra_flat.p_pairs.len();
        let n_p_ang = bra_flat.p_ang_list.len();
        let n_p_j2 = bra_flat.p_j2_list.len();
        let n_hp = self.bra.t3_basis.hole_pairs.len();
        let n_jp = bra_flat.max_jp + 1;
        let n_jh = bra_flat.max_jh + 1;

        // Disconnected `P_3` pieces: T5_1, T5_2, T6a_0, T6b_0.
        let h12_r2 = self.ket.ea_sd.apply_1_from_2(r2);
        let owned_a12;
        let a12_x2 = match pre {
            Some(p) => p.a12_x2.as_slice(),
            None => {
                owned_a12 = self.core.sd.apply_1_from_2(x2);
                owned_a12.as_slice()
            }
        };
        if h12_r2.iter().any(|&v| v != 0.0) && x2.iter().any(|&v| v != 0.0) {
            self.p3_x2_r1_fwd_flat(x2, &h12_r2, bra_flat, out3);
        }
        if a12_x2.iter().any(|&v| v != 0.0) && r2.iter().any(|&v| v != 0.0) {
            self.p3_x1_r2_fwd_flat(a12_x2, r2, bra_flat, out3);
        }
        if !self.core.t3_basis.is_empty() {
            let n1 = self.core.sd.basis.singles.len();
            let owned_asd;
            let a_sd_x3 = match pre {
                Some(p) => p.a_sd_x3.as_slice(),
                None => {
                    owned_asd = self.core.apply_sd_from_3_opt_plan(plan, x3);
                    owned_asd.as_slice()
                }
            };
            if r1.iter().any(|&v| v != 0.0) && a_sd_x3[n1..].iter().any(|&v| v != 0.0) {
                self.p3_x2_r1_fwd_flat(&a_sd_x3[n1..], r1, bra_flat, out3);
            }
            if r2.iter().any(|&v| v != 0.0) && a_sd_x3[..n1].iter().any(|&v| v != 0.0) {
                self.p3_x1_r2_fwd_flat(&a_sd_x3[..n1], r2, bra_flat, out3);
            }
        }

        // Combined flat `iv_tot_flat = iv_f + iv_x2 + N(X_3)`, `io_tot_flat = io_f - ivooo_x2 + M(X_3)`.
        let layout = self.core.i_flat_layout();
        let n_kd = layout.kd_list.len();
        let n_cl = layout.cl_list.len();
        let owned_iv;
        let owned_io;
        let (iv_tot_flat, io_tot_flat) = match pre {
            Some(p) => (p.iv_tot_flat.as_slice(), p.io_tot_flat.as_slice()),
            None => {
                let mut keep_ab = vec![false; layout.ab_list.len()];
                for &(p, q, jp) in &bra_flat.p_pairs {
                    let ab_id = layout.ab_flat[(jp * nv + h.pos[p]) * nv + h.pos[q]];
                    if ab_id != u32::MAX {
                        keep_ab[ab_id as usize] = true;
                    }
                }
                let mut keep_ij = vec![false; layout.ij_list.len()];
                for hp in &self.bra.t3_basis.hole_pairs {
                    let ij_id = layout.ij_flat[(hp.jh * nc + h.pos[hp.i]) * nc + h.pos[hp.j]];
                    if ij_id != u32::MAX {
                        keep_ij[ij_id as usize] = true;
                    }
                }
                let mut keep_k = vec![false; nc];
                for h_list in &bra_flat.h_legs {
                    for &(k_pos, ..) in h_list {
                        keep_k[k_pos as usize] = true;
                    }
                }
                let mut keep_c = vec![false; nv];
                for p_list in &bra_flat.p_peels {
                    for &(_, r_pos, ..) in p_list {
                        keep_c[r_pos as usize] = true;
                    }
                }
                let (mut iv, mut io) = self.core.build_i_intermediates_x2_flat_filtered(
                    x2,
                    x2_ph,
                    Some(&keep_ab),
                    Some(&keep_k),
                    Some(&keep_ij),
                    Some(&keep_c),
                );
                for v in &mut io {
                    *v = -*v;
                }
                add_iv_io_f_flat_filtered(
                    self.core,
                    x2,
                    &mut iv,
                    &mut io,
                    Some(&keep_ab),
                    Some(&keep_k),
                    Some(&keep_ij),
                    Some(&keep_c),
                );
                if !self.core.t3_basis.is_empty() {
                    add_n_m_x3_flat_filtered(
                        self.core,
                        x3,
                        &mut iv,
                        &mut io,
                        Some(&keep_ab),
                        Some(&keep_k),
                        Some(&keep_ij),
                        Some(&keep_c),
                    );
                }
                owned_iv = iv;
                owned_io = io;
                (owned_iv.as_slice(), owned_io.as_slice())
            }
        };

        // Precompute/reuse `(p, q)`-independent contractions.
        let owned_r2_ph;
        let owned_d1;
        let (r2_ph, d_1p2p, d_1h) = match ket_cache {
            Some(kc) => (&kc.r2_ph, &kc.d_1p2p, &kc.d_1h),
            None => {
                owned_r2_ph = build_r2_ph_for(cs, self.ket, jv, r2);
                owned_d1 = build_d_1p2p_and_1h_for(h, self.ket, jv, r2, &owned_r2_ph);
                (&owned_r2_ph, &owned_d1.0, &owned_d1.1)
            }
        };

        // Group nonzero `iv_tot_flat` entries directly via `IFlatLayout` (zero `HashMap<IKey, f64>`).
        let mut iv_groups: HashMap<(usize, usize), Vec<(usize, usize, usize, usize, f64)>> =
            HashMap::default();
        if n_kd > 0 {
            for (ab_id, &(jp, p, q)) in layout.ab_list.iter().enumerate() {
                let row = &iv_tot_flat[ab_id * n_kd..(ab_id + 1) * n_kd];
                for (kd_id, &ivv) in row.iter().enumerate() {
                    if ivv != 0.0 {
                        let (jkd, k_o, d) = layout.kd_list[kd_id];
                        iv_groups.entry((jp, k_o)).or_default().push((p, q, d, jkd, ivv));
                    }
                }
            }
        }
        let has_io_flat = n_cl > 0 && io_tot_flat.iter().any(|&v| v != 0.0);
        let mut d1_groups: HashMap<usize, Vec<(usize, usize, usize, f64)>> = HashMap::default();
        for (&(jp, p, q, d), &dv) in d_1p2p {
            if dv != 0.0 {
                d1_groups.entry(jp).or_default().push((p, q, d, dv));
            }
        }

        // Single combined scan over `bra.t3_basis.states` for all 3 `col_sets`.
        let mut iv_col_sets: HashMap<(usize, usize), HashMap<(i32, usize, usize, usize), usize>> =
            HashMap::default();
        let mut d1_col_sets: HashMap<usize, HashMap<(i32, usize, usize), usize>> =
            HashMap::default();
        let mut d1h_col_sets: HashMap<usize, HashMap<(i32, usize, usize, usize, usize), usize>> =
            HashMap::default();
        let has_d1h = !d_1h.is_empty();
        for st in &self.bra.t3_basis.states {
            let p_tr = &self.bra.t3_basis.particles[st.p_idx];
            let hp = self.bra.t3_basis.hole_pairs[st.h_idx];
            let h_legs = pair_legs(cs, hp.i, hp.j, hp.jh);
            let nh = pair_leg_count(hp.i, hp.j);
            for pp in &p_tr.peel {
                if d1_groups.contains_key(&pp.j) {
                    let cmap = d1_col_sets.entry(pp.j).or_default();
                    let next = cmap.len();
                    cmap.entry((p_tr.j2, st.h_idx, pp.spectator)).or_insert(next);
                }
                for &(k_o, hs, _) in &h_legs[..nh] {
                    if iv_groups.contains_key(&(pp.j, k_o)) {
                        let cmap = iv_col_sets.entry((pp.j, k_o)).or_default();
                        let next = cmap.len();
                        cmap.entry((p_tr.j2, hp.jh, pp.spectator, hs)).or_insert(next);
                    }
                    if has_d1h {
                        let cmap = d1h_col_sets.entry(pp.j).or_default();
                        let next = cmap.len();
                        cmap.entry((p_tr.j2, hp.jh, pp.spectator, k_o, hs)).or_insert(next);
                    }
                }
            }
        }

        // 1. `-comp * iv_tot * R_2` grouped by `(jp, k_o)` (parallel, flat lookup).
        struct IvR2Flat {
            pq_flat: Vec<u32>,
            col_flat: Vec<u32>,
            mat: colmat::Mat<f64>,
        }
        let iv_work: Vec<_> = iv_groups
            .into_iter()
            .filter_map(|(key, list)| {
                let col_map = iv_col_sets.remove(&key)?;
                (!col_map.is_empty()).then_some((key, list, col_map))
            })
            .collect();
        let p_j2_pos = |pj2: i32| bra_flat.p_j2_list.iter().position(|&x| x == pj2);
        let build_iv = |((jp_i, k_o), list, col_map): (
            (usize, usize),
            Vec<(usize, usize, usize, usize, f64)>,
            HashMap<(i32, usize, usize, usize), usize>,
        )| {
            let mut pq_flat = vec![u32::MAX; n_p_pairs];
            let mut n_pq = 0usize;
            let mut dk_map: HashMap<(usize, usize), usize> = HashMap::default();
            let mut dk_list: Vec<(usize, usize)> = Vec::new();
            let mut iv_entries = Vec::with_capacity(list.len());
            for (p, q, d, jkd, ivv) in list {
                let Some(&pp_id) = bra_flat.p_pair_map.get(&(p, q, jp_i)) else { continue };
                let pq_i = if pq_flat[pp_id as usize] == u32::MAX {
                    let i = n_pq;
                    pq_flat[pp_id as usize] = i as u32;
                    n_pq += 1;
                    i
                } else {
                    pq_flat[pp_id as usize] as usize
                };
                let dk_i = *dk_map.entry((d, jkd)).or_insert_with(|| {
                    let i = dk_list.len();
                    dk_list.push((d, jkd));
                    i
                });
                iv_entries.push((pq_i, dk_i, ivv));
            }
            let mut iv_mat = colmat::Mat::zeros(n_pq, dk_list.len());
            for (pq_i, dk_i, ivv) in iv_entries {
                iv_mat[(pq_i, dk_i)] += ivv;
            }
            let jp = jp_i as f64;
            let jk = cs.orbs[k_o].j;
            let jpk2_lo = ((jp - jk).abs() * 2.0).round() as usize;
            let jpk2_hi = ((jp + jk) * 2.0).round() as usize;
            let mut col_flat = vec![u32::MAX; n_p_j2 * n_jh * nv * nc];
            let mut c_mat = colmat::Mat::zeros(dk_list.len(), col_map.len());
            let mut ang_cache: HashMap<u128, f64> = HashMap::default();
            let jk2 = (2.0 * jk).round() as u8;
            for (&(p_j2, hp_jh, r_spec, hs), &col_i) in &col_map {
                if let Some(pj_id) = p_j2_pos(p_j2) {
                    col_flat[((pj_id * n_jh + hp_jh) * nv + h.pos[r_spec]) * nc + h.pos[hs]] =
                        col_i as u32;
                }
                let big_p = 0.5 * f64::from(p_j2);
                let big_h = hp_jh as f64;
                let jr = cs.orbs[r_spec].j;
                let jhs = cs.orbs[hs].j;
                let jr2 = (2.0 * jr).round() as u8;
                let jhs2 = (2.0 * jhs).round() as u8;
                for (dk_i, &(d, jkd)) in dk_list.iter().enumerate() {
                    let jd = cs.orbs[d].j;
                    let jd2 = (2.0 * jd).round() as u8;
                    let jkdf = jkd as f64;
                    let jpin_lo = (jd - jr).abs().max((jv - jhs).abs()).round() as usize;
                    let jpin_hi = (jd + jr).min(jv + jhs).round() as usize;
                    let pndr = pair_norm(d, r_spec);
                    let mut s_tot = 0.0;
                    for jp_in in jpin_lo..=jpin_hi {
                        if d == r_spec && !jp_in.is_multiple_of(2) {
                            continue;
                        }
                        let (lo, hi, sgn) = canon_pair(cs, d, r_spec, jp_in);
                        let Some(&di) = self.ket_e2_idx.get(&(hs, lo, hi, jp_in)) else {
                            continue;
                        };
                        let rv = r2[di];
                        if rv == 0.0 {
                            continue;
                        }
                        let akey = u128::from_le_bytes([
                            jp_i as u8,
                            jk2,
                            jd2,
                            jkd as u8,
                            jr2,
                            jhs2,
                            jp_in as u8,
                            p_j2 as u8,
                            hp_jh as u8,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                        ]);
                        let s_jpk = *ang_cache.entry(akey).or_insert_with(|| {
                            let jpinf = jp_in as f64;
                            let mut s_acc = 0.0;
                            for jpk2 in (jpk2_lo..=jpk2_hi).step_by(2) {
                                let jpk = 0.5 * jpk2 as f64;
                                if !triangle(jpk, jd, kf) {
                                    continue;
                                }
                                let iv_pph = -phase(jp + jk + jd + kf)
                                    * hat(jkdf)
                                    * hat(jpk)
                                    * wigner6j(jp, jk, jpk, jd, kf, jkdf);
                                let jpr_lo = (jpk - jr)
                                    .abs()
                                    .max((jw - jhs).abs())
                                    .max((jpinf - kf).abs())
                                    .round() as usize;
                                let jpr_hi =
                                    (jpk + jr).min(jw + jhs).min(jpinf + kf).round() as usize;
                                for j_pr in jpr_lo..=jpr_hi {
                                    let jprf = j_pr as f64;
                                    let rec1 = phase(2.0 * jp + 3.0 * jk + jr + big_p - jpk)
                                        * hat(jpk)
                                        * hat(big_p)
                                        * wigner6j(jk, jp, jpk, jr, jprf, big_p);
                                    let rec2 = phase(big_p + jk + jhs + jw)
                                        * hat(jprf)
                                        * hat(big_h)
                                        * wigner6j(big_p, jk, jprf, jhs, jw, big_h);
                                    s_acc += rec1
                                        * rec2
                                        * lift(jpk, jd, jr, jprf, jpinf, kf)
                                        * lift(jprf, jpinf, jhs, jw, jv, kf)
                                        * iv_pph;
                                }
                            }
                            s_acc
                        });
                        s_tot += (sgn / pndr) * rv * s_jpk;
                    }
                    c_mat[(dk_i, col_i)] = s_tot;
                }
            }
            let mat = crate::linalg::matmul(&iv_mat, &c_mat);
            ((jp_i, k_o), IvR2Flat { pq_flat, col_flat, mat })
        };
        #[cfg(not(target_arch = "wasm32"))]
        let iv_entries: Vec<_> = iv_work.into_par_iter().map(build_iv).collect();
        #[cfg(target_arch = "wasm32")]
        let iv_entries: Vec<_> = iv_work.into_iter().map(build_iv).collect();
        let mut iv_r2_flat: Vec<Option<IvR2Flat>> = (0..n_jp * nc).map(|_| None).collect();
        for ((jp_i, k_o), blk) in iv_entries {
            if jp_i < n_jp {
                iv_r2_flat[jp_i * nc + h.pos[k_o]] = Some(blk);
            }
        }

        // 1b. GEMM-factorized `-comp * io_tot * R_2` grouped by `jp` (parallel, flat lookup).
        struct IoR2Flat {
            pq_flat: Vec<u32>,
            col_flat: Vec<u32>,
            mat: colmat::Mat<f64>,
        }
        let mut pp_by_jp: Vec<Vec<usize>> = vec![Vec::new(); n_jp];
        for (pp_id, &(_p, _q, jp)) in bra_flat.p_pairs.iter().enumerate() {
            if jp < n_jp {
                pp_by_jp[jp].push(pp_id);
            }
        }
        let io_col_sets_ref = &d1_col_sets;
        let build_io = |jp_i: usize| -> Option<(usize, IoR2Flat)> {
            if !has_io_flat {
                return None;
            }
            let pp_ids = &pp_by_jp[jp_i];
            if pp_ids.is_empty() {
                return None;
            }
            let mut pq_flat = vec![u32::MAX; n_p_pairs];
            let mut n_pq = 0usize;
            let mut r2_entries: Vec<(usize, usize, f64)> = Vec::new();
            for &pp_id in pp_ids {
                let (p, q, jp) = bra_flat.p_pairs[pp_id];
                let mut row_opt = None;
                for (l_pos, &l) in cs.core_indices.iter().enumerate() {
                    let Some(&di) = self.ket_e2_idx.get(&(l, p, q, jp)) else { continue };
                    let rv = r2[di];
                    if rv == 0.0 {
                        continue;
                    }
                    let ri = *row_opt.get_or_insert_with(|| {
                        let i = n_pq;
                        pq_flat[pp_id] = i as u32;
                        n_pq += 1;
                        i
                    });
                    r2_entries.push((ri, l_pos, rv));
                }
            }
            if n_pq == 0 {
                return None;
            }
            let col_map = io_col_sets_ref.get(&jp_i)?;
            if col_map.is_empty() {
                return None;
            }
            let mut r2_mat = colmat::Mat::zeros(n_pq, nc);
            for (ri, l_pos, rv) in r2_entries {
                r2_mat[(ri, l_pos)] += rv;
            }
            let jp = jp_i as f64;
            let mut col_flat = vec![u32::MAX; n_p_j2 * n_hp * nv];
            let mut c_mat = colmat::Mat::zeros(nc, col_map.len());
            let mut ang_cache: HashMap<u64, f64> = HashMap::default();
            for (&(p_j2, h_idx, r_spec), &col_i) in col_map {
                let Some(pj_id) = p_j2_pos(p_j2) else { continue };
                col_flat[(pj_id * n_hp + h_idx) * nv + h.pos[r_spec]] = col_i as u32;
                let hp = self.bra.t3_basis.hole_pairs[h_idx];
                let big_p = 0.5 * f64::from(p_j2);
                let big_h = hp.jh as f64;
                let jr = cs.orbs[r_spec].j;
                let jr2 = (2.0 * jr).round() as u8;
                let jch2_lo = ((jr - big_h).abs() * 2.0).round() as usize;
                let jch2_hi = ((jr + big_h) * 2.0).round() as usize;
                let ij_id = layout.ij_flat[(hp.jh * nc + h.pos[hp.i]) * nc + h.pos[hp.j]];
                if ij_id == u32::MAX {
                    continue;
                }
                let io_row = &io_tot_flat[ij_id as usize * n_cl..];
                let r_pos = h.pos[r_spec];
                for (l_pos, &l) in cs.core_indices.iter().enumerate() {
                    let jl = cs.orbs[l].j;
                    let jl2 = (2.0 * jl).round() as u8;
                    let jcl_lo = (jr - jl).abs().round().max(hp.jh.abs_diff(k) as f64) as usize;
                    let jcl_hi = (jr + jl).round().min((hp.jh + k) as f64) as usize;
                    let mut acc_jch = 0.0;
                    for jcl in jcl_lo..=jcl_hi {
                        let cl_id = layout.cl_flat[(jcl * nv + r_pos) * nc + l_pos];
                        if cl_id == u32::MAX {
                            continue;
                        }
                        let iov = io_row[cl_id as usize];
                        if iov == 0.0 {
                            continue;
                        }
                        let akey = u64::from_le_bytes([
                            jp_i as u8,
                            p_j2 as u8,
                            hp.jh as u8,
                            jr2,
                            jl2,
                            jcl as u8,
                            0,
                            0,
                        ]);
                        let ang = *ang_cache.entry(akey).or_insert_with(|| {
                            let jclf = jcl as f64;
                            let mut s_acc = 0.0;
                            for jch2 in (jch2_lo..=jch2_hi).step_by(2) {
                                let jch = 0.5 * jch2 as f64;
                                if !triangle(jch, jl, kf) || !triangle(jp, jch, jw) {
                                    continue;
                                }
                                let io_phh = phase(jch - jl + big_h + jclf)
                                    * hat(jclf)
                                    * hat(jch)
                                    * wigner6j(jl, jr, jclf, big_h, kf, jch);
                                let rec = phase(jp + jr + big_h + jw)
                                    * hat(big_p)
                                    * hat(jch)
                                    * wigner6j(jp, jr, big_p, big_h, jw, jch);
                                s_acc += rec
                                    * phase(jp + jch - jw + jp + jl - jv)
                                    * lift(jch, jl, jp, jw, jv, kf)
                                    * io_phh;
                            }
                            s_acc
                        });
                        acc_jch += ang * iov;
                    }
                    c_mat[(l_pos, col_i)] = acc_jch;
                }
            }
            let mat = crate::linalg::matmul(&r2_mat, &c_mat);
            Some((jp_i, IoR2Flat { pq_flat, col_flat, mat }))
        };
        #[cfg(not(target_arch = "wasm32"))]
        let io_entries: Vec<_> = (0..n_jp).into_par_iter().filter_map(build_io).collect();
        #[cfg(target_arch = "wasm32")]
        let io_entries: Vec<_> = (0..n_jp).filter_map(build_io).collect();
        let mut io_r2_flat: Vec<Option<IoR2Flat>> = (0..n_jp).map(|_| None).collect();
        for (jp_i, blk) in io_entries {
            io_r2_flat[jp_i] = Some(blk);
        }

        // 2. `-cv * D_1p2p * X_2` grouped by `jp` (parallel, flat lookup).
        struct D1p2pFlat {
            pq_flat: Vec<u32>,
            col_flat: Vec<u32>,
            mat: colmat::Mat<f64>,
        }
        let d1_work: Vec<_> = d1_groups
            .into_iter()
            .filter_map(|(jp_i, list)| {
                let col_map = d1_col_sets.remove(&jp_i)?;
                (!col_map.is_empty()).then_some((jp_i, list, col_map))
            })
            .collect();
        let build_d1 = |(jp_i, list, col_map): (
            usize,
            Vec<(usize, usize, usize, f64)>,
            HashMap<(i32, usize, usize), usize>,
        )| {
            let mut pq_flat = vec![u32::MAX; n_p_pairs];
            let mut n_pq = 0usize;
            let mut d_map: HashMap<usize, usize> = HashMap::default();
            let mut d_list: Vec<usize> = Vec::new();
            let mut d1_entries = Vec::with_capacity(list.len());
            for (p, q, d, dv) in list {
                let Some(&pp_id) = bra_flat.p_pair_map.get(&(p, q, jp_i)) else { continue };
                let pq_i = if pq_flat[pp_id as usize] == u32::MAX {
                    let i = n_pq;
                    pq_flat[pp_id as usize] = i as u32;
                    n_pq += 1;
                    i
                } else {
                    pq_flat[pp_id as usize] as usize
                };
                let d_i = *d_map.entry(d).or_insert_with(|| {
                    let i = d_list.len();
                    d_list.push(d);
                    i
                });
                d1_entries.push((pq_i, d_i, dv));
            }
            let mut d1_mat = colmat::Mat::zeros(n_pq, d_list.len());
            for (pq_i, d_i, dv) in d1_entries {
                d1_mat[(pq_i, d_i)] += dv;
            }
            let jp = jp_i as f64;
            let mut col_flat = vec![u32::MAX; n_p_j2 * n_hp * nv];
            let mut c_mat = colmat::Mat::zeros(d_list.len(), col_map.len());
            for (&(p_j2, h_idx, r_spec), &col_i) in &col_map {
                if let Some(pj_id) = p_j2_pos(p_j2) {
                    col_flat[(pj_id * n_hp + h_idx) * nv + h.pos[r_spec]] = col_i as u32;
                }
                let big_p = 0.5 * f64::from(p_j2);
                let hp = self.bra.t3_basis.hole_pairs[h_idx];
                let big_h = hp.jh as f64;
                let jr = cs.orbs[r_spec].j;
                for (di_c, &d) in d_list.iter().enumerate() {
                    let jd = cs.orbs[d].j;
                    let lo = (jd - jr).abs().max((big_h - kf).abs()).round() as usize;
                    let hi = (jd + jr).min(big_h + kf).round() as usize;
                    let pndr = pair_norm(d, r_spec);
                    let mut s_tot = 0.0;
                    for jpx in lo..=hi {
                        if d == r_spec && !jpx.is_multiple_of(2) {
                            continue;
                        }
                        let (lo_o, hi_o, sgn) = canon_pair(cs, d, r_spec, jpx);
                        let Some(di) = self.core.d_idx(lo_o, hi_o, jpx, hp.i, hp.j, hp.jh) else {
                            continue;
                        };
                        let xv = x2[di];
                        if xv == 0.0 {
                            continue;
                        }
                        s_tot += (sgn / pndr)
                            * xv
                            * lift(jp, jd, jr, big_p, jpx as f64, jv)
                            * lift(big_p, jpx as f64, big_h, jw, kf, jv);
                    }
                    c_mat[(di_c, col_i)] = s_tot;
                }
            }
            let mat = crate::linalg::matmul(&d1_mat, &c_mat);
            (jp_i, D1p2pFlat { pq_flat, col_flat, mat })
        };
        #[cfg(not(target_arch = "wasm32"))]
        let d1_entries: Vec<_> = d1_work.into_par_iter().map(build_d1).collect();
        #[cfg(target_arch = "wasm32")]
        let d1_entries: Vec<_> = d1_work.into_iter().map(build_d1).collect();
        let mut d1_x2_flat: Vec<Option<D1p2pFlat>> = (0..n_jp).map(|_| None).collect();
        for (jp_i, blk) in d1_entries {
            if jp_i < n_jp {
                d1_x2_flat[jp_i] = Some(blk);
            }
        }

        // 3. `-cv * D_1h * X_2` grouped by `jp` (parallel, flat lookup).
        struct D1hFlat {
            pq_flat: Vec<u32>,
            col_flat: Vec<u32>,
            mat: colmat::Mat<f64>,
        }
        let d1h_work: Vec<_> = d1h_col_sets.into_iter().filter(|(_, cm)| !cm.is_empty()).collect();
        let build_d1h = |(jp_i, col_map): (
            usize,
            HashMap<(i32, usize, usize, usize, usize), usize>,
        )|
         -> Option<(usize, D1hFlat)> {
            let jp = jp_i as f64;
            let mut nhx_by_hx: HashMap<usize, Vec<(usize, usize, usize)>> = HashMap::default();
            for &(_, _, _, _, hx) in col_map.keys() {
                if nhx_by_hx.contains_key(&hx) {
                    continue;
                }
                let jhx = cs.orbs[hx].j;
                let mut list = Vec::new();
                for &n in &cs.core_indices {
                    let jn = cs.orbs[n].j;
                    let lo = (jn - jhx).abs().max((jp - kf).abs()).round() as usize;
                    let hi = (jn + jhx).min(jp + kf).round() as usize;
                    for jhx2 in lo..=hi {
                        if n == hx && !jhx2.is_multiple_of(2) {
                            continue;
                        }
                        list.push((n, hx, jhx2));
                    }
                }
                nhx_by_hx.insert(hx, list);
            }
            let mut pq_flat = vec![u32::MAX; n_p_pairs];
            let mut n_pq = 0usize;
            let mut row_map: HashMap<(usize, usize, usize), usize> = HashMap::default();
            let mut row_list: Vec<(usize, usize, usize)> = Vec::new();
            let mut x2_entries: Vec<(usize, usize, f64)> = Vec::new();
            for (di, d) in self.core.sd.basis.doubles.iter().enumerate() {
                if d.jp != jp_i {
                    continue;
                }
                let xv = x2[di];
                if xv == 0.0 {
                    continue;
                }
                let Some(&pp_id) = bra_flat.p_pair_map.get(&(d.a, d.b, jp_i)) else { continue };
                let h_legs = pair_legs(cs, d.i, d.j, d.jh);
                let nh = pair_leg_count(d.i, d.j);
                for &(n, hx, wh) in &h_legs[..nh] {
                    let jn = cs.orbs[n].j;
                    let jhx = cs.orbs[hx].j;
                    if (d.jh as f64) < (jp - kf).abs() || (d.jh as f64) > jp + kf {
                        continue;
                    }
                    if !triangle(jn, jhx, d.jh as f64) {
                        continue;
                    }
                    let pq_i = if pq_flat[pp_id as usize] == u32::MAX {
                        let i = n_pq;
                        pq_flat[pp_id as usize] = i as u32;
                        n_pq += 1;
                        i
                    } else {
                        pq_flat[pp_id as usize] as usize
                    };
                    let r_i = *row_map.entry((n, hx, d.jh)).or_insert_with(|| {
                        let i = row_list.len();
                        row_list.push((n, hx, d.jh));
                        i
                    });
                    x2_entries.push((pq_i, r_i, wh * xv));
                }
            }
            if x2_entries.is_empty() {
                return None;
            }
            let mut x2_mat = colmat::Mat::zeros(n_pq, row_list.len());
            for (pq_i, r_i, v) in x2_entries {
                x2_mat[(pq_i, r_i)] += v;
            }
            let mut col_flat = vec![u32::MAX; n_p_j2 * n_jh * nv * nc * nc];
            let mut c_mat = colmat::Mat::zeros(row_list.len(), col_map.len());
            let mut ang_cache: HashMap<u128, f64> = HashMap::default();
            for (&(p_j2, hp_jh, r_spec, s, hx), &col_i) in &col_map {
                if let Some(pj_id) = p_j2_pos(p_j2) {
                    col_flat[(((pj_id * n_jh + hp_jh) * nv + h.pos[r_spec]) * nc + h.pos[s])
                        * nc
                        + h.pos[hx]] = col_i as u32;
                }
                let big_p = 0.5 * f64::from(p_j2);
                let big_h = hp_jh as f64;
                let jr = cs.orbs[r_spec].j;
                let js = cs.orbs[s].j;
                let jhx = cs.orbs[hx].j;
                let jr2 = (2.0 * jr).round() as u8;
                let js2 = (2.0 * js).round() as u8;
                let jhx2_o = (2.0 * jhx).round() as u8;
                let Some(nhx_list) = nhx_by_hx.get(&hx) else { continue };
                for &(n, hx_k, jhx2) in nhx_list {
                    let Some(&r_i) = row_map.get(&(n, hx_k, jhx2)) else { continue };
                    let jn = cs.orbs[n].j;
                    let jn2 = (2.0 * jn).round() as u8;
                    let jrs_lo = (jr - js).abs().max((jn - jv).abs()).round() as usize;
                    let jrs_hi = (jr + js).min(jn + jv).round() as usize;
                    let mut acc_t = 0.0;
                    for jrs in jrs_lo..=jrs_hi {
                        let Some(&dv) = d_1h.get(&(jrs, r_spec, s, n)) else { continue };
                        let akey = u128::from_le_bytes([
                            jp_i as u8,
                            p_j2 as u8,
                            hp_jh as u8,
                            jr2,
                            js2,
                            jhx2_o,
                            jn2,
                            jhx2 as u8,
                            jrs as u8,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                        ]);
                        let ang = *ang_cache.entry(akey).or_insert_with(|| {
                            let jrsf = jrs as f64;
                            let j2_lo = ((jrsf - jhx)
                                .abs()
                                .max((jr - big_h).abs())
                                .max((jp - jw).abs())
                                .max((jhx2 as f64 - jv).abs())
                                * 2.0)
                                .round() as usize;
                            let j2_hi =
                                ((jrsf + jhx).min(jr + big_h).min(jp + jw).min(jhx2 as f64 + jv)
                                    * 2.0)
                                    .round() as usize;
                            let mut s_acc = 0.0;
                            for j_rsh2 in (j2_lo..=j2_hi).step_by(2) {
                                let j_rsh = 0.5 * j_rsh2 as f64;
                                let rec_h = phase(jr + js + jhx + j_rsh)
                                    * hat(jrsf)
                                    * hat(big_h)
                                    * wigner6j(jr, js, jrsf, jhx, j_rsh, big_h);
                                let rec_p = phase(jp + jr + big_h + jw)
                                    * hat(big_p)
                                    * hat(j_rsh)
                                    * wigner6j(jp, jr, big_p, big_h, jw, j_rsh);
                                let me = phase(jp + j_rsh - jw + jp + jhx2 as f64 - kf)
                                    * lift(jrsf, jn, jhx, j_rsh, jhx2 as f64, jv)
                                    * lift(j_rsh, jhx2 as f64, jp, jw, kf, jv);
                                s_acc += rec_h * rec_p * me;
                            }
                            s_acc
                        });
                        acc_t += dv * ang;
                    }
                    c_mat[(r_i, col_i)] = acc_t;
                }
            }
            let mat = crate::linalg::matmul(&x2_mat, &c_mat);
            Some((jp_i, D1hFlat { pq_flat, col_flat, mat }))
        };
        #[cfg(not(target_arch = "wasm32"))]
        let d1h_entries: Vec<_> = d1h_work.into_par_iter().filter_map(build_d1h).collect();
        #[cfg(target_arch = "wasm32")]
        let d1h_entries: Vec<_> = d1h_work.into_iter().filter_map(build_d1h).collect();
        let mut d1h_x2_flat: Vec<Option<D1hFlat>> = (0..n_jp).map(|_| None).collect();
        for (jp_i, blk) in d1h_entries {
            if jp_i < n_jp {
                d1h_x2_flat[jp_i] = Some(blk);
            }
        }

        let owned_kr;
        let (w_hole, w_hh, m_ph) = match ket_cache {
            Some(kc) => (&kc.w_hole, &kc.w_hh, &kc.m_ph),
            None => {
                owned_kr = if !self.core.t3_basis.is_empty() {
                    build_kernels_r_for(h, self.ket, &self.ket_e2_idx, jv, r1, r2, r2_ph)
                } else {
                    (HashMap::default(), HashMap::default(), HashMap::default())
                };
                (&owned_kr.0, &owned_kr.1, &owned_kr.2)
            }
        };

        // Kernel C direct per-`(jp, hh_j)` GEMM stored in flat `Vec`.
        struct MdFlat {
            spec_flat: Vec<u32>, // [pp_id * n_hp + h_idx]
            j0d_idx: Vec<u32>,
            prod: colmat::Mat<f64>,
        }
        let mut hp_b_map: HashMap<(usize, usize, usize), usize> =
            HashMap::with_capacity_and_hasher(n_hp, Default::default());
        for (h_idx, hp) in self.bra.t3_basis.hole_pairs.iter().enumerate() {
            hp_b_map.insert((hp.jh, hp.i, hp.j), h_idx);
        }
        let md_entries: Vec<((usize, usize), MdFlat)> =
            if !self.core.t3_basis.is_empty() && !m_ph.is_empty() {
                let mut m_ph_by_pcha: HashMap<(usize, usize), Vec<(usize, usize, f64)>> =
                    HashMap::default();
                for (&(kph, d, pc, ha), &mv) in m_ph {
                    if mv != 0.0 {
                        m_ph_by_pcha.entry((pc, ha)).or_default().push((kph, d, mv));
                    }
                }
                struct MdGrp {
                    spec_flat: Vec<u32>,
                    n_spec: usize,
                    col_map: HashMap<(i32, i32, usize, usize), u32>,
                    col_list: Vec<(i32, i32, usize, usize)>,
                    entries: Vec<(u32, u32, f64)>,
                }
                let mut md_grps: HashMap<(usize, usize), MdGrp> = HashMap::default();
                for (row, st) in self.core.t3_basis.states.iter().enumerate() {
                    let xv = x3[row];
                    if xv == 0.0 {
                        continue;
                    }
                    let p_tr = &self.core.t3_basis.particles[st.p_idx];
                    let h_tr = &self.core.t3_basis.holes[st.h_idx];
                    for pp in &p_tr.peel {
                        let Some(&pp_id) = bra_flat.p_pair_map.get(&(pp.p, pp.q, pp.j)) else {
                            continue;
                        };
                        for hh in &h_tr.peel {
                            if !m_ph_by_pcha.contains_key(&(pp.spectator, hh.spectator)) {
                                continue;
                            }
                            let Some(&h_idx) = hp_b_map.get(&(hh.j, hh.p, hh.q)) else { continue };
                            let grp = md_grps.entry((pp.j, hh.j)).or_insert_with(|| MdGrp {
                                spec_flat: vec![u32::MAX; n_p_pairs * n_hp],
                                n_spec: 0,
                                col_map: HashMap::default(),
                                col_list: Vec::new(),
                                entries: Vec::new(),
                            });
                            let slot = pp_id as usize * n_hp + h_idx;
                            let s_i = if grp.spec_flat[slot] == u32::MAX {
                                let i = grp.n_spec as u32;
                                grp.spec_flat[slot] = i;
                                grp.n_spec += 1;
                                i
                            } else {
                                grp.spec_flat[slot]
                            };
                            let col_key = (p_tr.j2, h_tr.j2, pp.spectator, hh.spectator);
                            let c_i = *grp.col_map.entry(col_key).or_insert_with(|| {
                                let i = grp.col_list.len() as u32;
                                grp.col_list.push(col_key);
                                i
                            });
                            grp.entries.push((s_i, c_i, xv * pp.weight * hh.weight));
                        }
                    }
                }
                let build_md = |((jp, hh_j), grp): ((usize, usize), MdGrp)| {
                    let mut x_mat = colmat::Mat::zeros(grp.n_spec, grp.col_list.len());
                    for (s_i, c_i, v) in grp.entries {
                        x_mat[(s_i as usize, c_i as usize)] += v;
                    }
                    let j0_min = jp.abs_diff(hh_j);
                    let j0_max = jp + hh_j;
                    let mut j0d_idx = vec![u32::MAX; (j0_max + 1) * nv];
                    let mut n_j0d = 0usize;
                    for j0 in j0_min..=j0_max {
                        let j0f = j0 as f64;
                        for (d_pos, &d) in cs.virt_indices.iter().enumerate() {
                            if triangle(j0f, cs.orbs[d].j, jw) {
                                j0d_idx[j0 * nv + d_pos] = n_j0d as u32;
                                n_j0d += 1;
                            }
                        }
                    }
                    if n_j0d == 0 {
                        return None;
                    }
                    let mut m_mat = colmat::Mat::zeros(grp.col_list.len(), n_j0d);
                    let mut ang_cache: HashMap<u128, f64> = HashMap::default();
                    for (c_i, &(px2, hx2, pc, ha)) in grp.col_list.iter().enumerate() {
                        let px = 0.5 * f64::from(px2);
                        let hx = 0.5 * f64::from(hx2);
                        let jpc = cs.orbs[pc].j;
                        let jha = cs.orbs[ha].j;
                        let jpc2 = (2.0 * jpc).round() as u8;
                        let jha2 = (2.0 * jha).round() as u8;
                        let h_px_hx = hat(px) * hat(hx);
                        for &(kph, d, mv) in &m_ph_by_pcha[&(pc, ha)] {
                            let jd = cs.orbs[d].j;
                            let jd2 = (2.0 * jd).round() as u8;
                            let kphf = kph as f64;
                            if !triangle(jpc, jha, kphf) || !triangle(kphf, jv, jd) {
                                continue;
                            }
                            let d_pos = h.pos[d];
                            let j0_lo = j0_min.max(kph.abs_diff(k));
                            let j0_hi = j0_max.min(kph + k);
                            let base_m = mv * h_px_hx * hat(kphf) * hk;
                            for j0 in j0_lo..=j0_hi {
                                let j0d_i = j0d_idx[j0 * nv + d_pos];
                                if j0d_i == u32::MAX {
                                    continue;
                                }
                                let akey = u128::from_le_bytes([
                                    jp as u8, hh_j as u8, px2 as u8, hx2 as u8, jpc2, jha2,
                                    kph as u8, jd2, j0 as u8, 0, 0, 0, 0, 0, 0, 0,
                                ]);
                                let w96 = *ang_cache.entry(akey).or_insert_with(|| {
                                    let j0f = j0 as f64;
                                    let w9 = wigner9j(
                                        jp as f64,
                                        jpc,
                                        px,
                                        hh_j as f64,
                                        jha,
                                        hx,
                                        j0f,
                                        kphf,
                                        kf,
                                    );
                                    if w9 != 0.0 {
                                        hat(j0f) * w9 * wigner6j(j0f, kphf, kf, jv, jw, jd)
                                    } else {
                                        0.0
                                    }
                                });
                                if w96 != 0.0 {
                                    m_mat[(c_i, j0d_i as usize)] += base_m * w96;
                                }
                            }
                        }
                    }
                    let prod = crate::linalg::matmul(&x_mat, &m_mat);
                    Some(((jp, hh_j), MdFlat { spec_flat: grp.spec_flat, j0d_idx, prod }))
                };
                #[cfg(not(target_arch = "wasm32"))]
                {
                    md_grps.into_par_iter().filter_map(build_md).collect()
                }
                #[cfg(target_arch = "wasm32")]
                {
                    md_grps.into_iter().filter_map(build_md).collect()
                }
            } else {
                Vec::new()
            };
        let has_md = !md_entries.is_empty();
        let mut md_flat: Vec<Option<MdFlat>> =
            if has_md { (0..n_jp * n_jh).map(|_| None).collect() } else { Vec::new() };
        for ((jp, hh_j), blk) in md_entries {
            if jp < n_jp && hh_j < n_jh {
                md_flat[jp * n_jh + hh_j] = Some(blk);
            }
        }
        let n_j0 = n_jp + n_jh;
        let c3_table = if has_md {
            let mut tbl = vec![0.0_f64; n_p_ang * n_jh * n_j0];
            for (pa_id, &(p_j2, jp_i, jrb2)) in bra_flat.p_ang_list.iter().enumerate() {
                let big_p = 0.5 * f64::from(p_j2);
                let jp = jp_i as f64;
                let jr = 0.5 * f64::from(jrb2);
                for jh_i in 0..n_jh {
                    let big_h = jh_i as f64;
                    let base = (pa_id * n_jh + jh_i) * n_j0;
                    let ph_c3 = -phase(jw + big_p + big_h) * hat(big_p);
                    for j0 in 0..n_j0 {
                        let j0f = j0 as f64;
                        if triangle(jp, big_h, j0f) && triangle(jr, jw, j0f) {
                            tbl[base + j0] =
                                ph_c3 * hat(j0f) * wigner6j(jp, jr, big_p, jw, big_h, j0f);
                        }
                    }
                }
            }
            tbl
        } else {
            Vec::new()
        };

        // GEMM-factorize Kernels A & B on `X_3` grouped by `p_j2_id`.
        let mut ab_p_loc: Vec<Option<(usize, usize)>> =
            vec![None; self.bra.t3_basis.particles.len()];
        let mut ab_prods: Vec<Option<colmat::Mat<f64>>> = (0..n_p_j2).map(|_| None).collect();
        if !self.core.t3_basis.is_empty() && (!w_hole.is_empty() || !w_hh.is_empty()) {
            let mut x3_by_p: Vec<Vec<(usize, f64)>> =
                vec![Vec::new(); self.core.t3_basis.particles.len()];
            for (row, st) in self.core.t3_basis.states.iter().enumerate() {
                if x3[row] != 0.0 {
                    x3_by_p[st.p_idx].push((st.h_idx, x3[row]));
                }
            }
            let n_core_h = self.core.t3_basis.holes.len();
            let mut p_groups: Vec<Vec<usize>> = vec![Vec::new(); n_p_j2];
            for p_idx in 0..self.bra.t3_basis.particles.len().min(x3_by_p.len()) {
                if !x3_by_p[p_idx].is_empty() {
                    p_groups[bra_flat.p_j2_id_by_p[p_idx] as usize].push(p_idx);
                }
            }
            let build_ab = |(g, p_list): (usize, Vec<usize>)| -> Option<(usize, Vec<usize>, colmat::Mat<f64>)> {
                if p_list.is_empty() {
                    return None;
                }
                let big_p = 0.5 * f64::from(bra_flat.p_j2_list[g]);
                let mut h_map = vec![u32::MAX; n_core_h];
                let mut h_list: Vec<usize> = Vec::new();
                let mut x_entries = Vec::new();
                for (p_loc, &p_idx) in p_list.iter().enumerate() {
                    for &(hi, xv) in &x3_by_p[p_idx] {
                        let hc = if h_map[hi] == u32::MAX {
                            let i = h_list.len();
                            h_map[hi] = i as u32;
                            h_list.push(hi);
                            i
                        } else {
                            h_map[hi] as usize
                        };
                        x_entries.push((p_loc, hc, xv));
                    }
                }
                let mut x_mat = colmat::Mat::zeros(p_list.len(), h_list.len());
                for (pr, hc, xv) in x_entries {
                    x_mat[(pr, hc)] += xv;
                }
                let mut w_mat = colmat::Mat::zeros(h_list.len(), n_hp);
                for (hc, &hi) in h_list.iter().enumerate() {
                    let h_tr = &self.core.t3_basis.holes[hi];
                    let hx = 0.5 * f64::from(h_tr.j2);
                    for (h_idx, hp) in self.bra.t3_basis.hole_pairs.iter().enumerate() {
                        let big_h = hp.jh as f64;
                        let h_legs = pair_legs(cs, hp.i, hp.j, hp.jh);
                        let nh = pair_leg_count(hp.i, hp.j);
                        let mut acc_w = 0.0;
                        for hh in &h_tr.peel {
                            if (hh.p, hh.q, hh.j) == (hp.i, hp.j, hp.jh) {
                                if let Some(&wv) = w_hole.get(&hh.spectator) {
                                    acc_w += lon
                                        * phase(big_p + big_h + jw)
                                        * hat(hx)
                                        * hat(kf)
                                        * wigner6j(big_p, big_h, jw, jv, kf, hx)
                                        * hh.weight
                                        * wv;
                                }
                            }
                            let jhs = cs.orbs[hh.spectator].j;
                            for &(l_out, hs_b, wh_b) in &h_legs[..nh] {
                                if hs_b != hh.spectator {
                                    continue;
                                }
                                if let Some(&wv) = w_hh.get(&(hh.j, hh.p, hh.q, l_out)) {
                                    let jl = cs.orbs[l_out].j;
                                    let c1 = phase(big_p + hx + jv + jw)
                                        * hat(kf)
                                        * hat(big_h)
                                        * wigner6j(big_p, hx, kf, jv, jw, big_h);
                                    let c2 = phase(2.0 * hh.j as f64 + 3.0 * jhs + jv + jl - hx)
                                        * hat(hx)
                                        * wigner6j(jhs, hh.j as f64, hx, jv, big_h, jl);
                                    acc_w += lon * hh.weight * wh_b * wv * c1 * c2;
                                }
                            }
                        }
                        if acc_w != 0.0 {
                            w_mat[(hc, h_idx)] = acc_w;
                        }
                    }
                }
                let prod = crate::linalg::matmul(&x_mat, &w_mat);
                Some((g, p_list, prod))
            };
            #[cfg(not(target_arch = "wasm32"))]
            let ab_res: Vec<_> = p_groups
                .into_iter()
                .enumerate()
                .collect::<Vec<_>>()
                .into_par_iter()
                .filter_map(build_ab)
                .collect();
            #[cfg(target_arch = "wasm32")]
            let ab_res: Vec<_> = p_groups.into_iter().enumerate().filter_map(build_ab).collect();
            for (g, p_list, prod) in ab_res {
                for (p_loc, p_idx) in p_list.into_iter().enumerate() {
                    ab_p_loc[p_idx] = Some((g, p_loc));
                }
                ab_prods[g] = Some(prod);
            }
        }

        // Zero-HashMap `eval_row`.
        let eval_row = |st: &super::basis::Ea3p2hState| -> f64 {
            let hp = self.bra.t3_basis.hole_pairs[st.h_idx];
            let pj_id = bra_flat.p_j2_id_by_p[st.p_idx] as usize;
            let p_peels = &bra_flat.p_peels[st.p_idx];
            let h_legs_flat = &bra_flat.h_legs[st.h_idx];
            let big_h = hp.jh as f64;
            let mut acc = 0.0;

            let pj_jh_iv = (pj_id * n_jh + hp.jh) * nv;
            let pj_h_d1 = (pj_id * n_hp + st.h_idx) * nv;
            let pj_jh_d1h = (pj_id * n_jh + hp.jh) * nv;

            for &(pp_id, r_pos, p_ang_id, jp_u, wp) in p_peels {
                let jp_i = jp_u as usize;
                let pp_u = pp_id as usize;
                let r_u = r_pos as usize;
                let iv_jp_base = jp_i * nc;
                let col_base_iv = (pj_jh_iv + r_u) * nc;
                let col_base_d1 = pj_h_d1 + r_u;
                // `-comp * iv_tot * R_2`
                for &(_k_pos, hs_pos, _, wh) in h_legs_flat {
                    if let Some(blk) = &iv_r2_flat[iv_jp_base + _k_pos as usize] {
                        let pq_i = blk.pq_flat[pp_u];
                        let col_i = blk.col_flat[col_base_iv + hs_pos as usize];
                        if pq_i != u32::MAX && col_i != u32::MAX {
                            acc -= comp * wp * wh * blk.mat[(pq_i as usize, col_i as usize)];
                        }
                    }
                }
                // `-comp * io_tot * R_2`
                if let Some(blk) = &io_r2_flat[jp_i] {
                    let pq_i = blk.pq_flat[pp_u];
                    let col_i = blk.col_flat[col_base_d1];
                    if pq_i != u32::MAX && col_i != u32::MAX {
                        acc -= comp * wp * blk.mat[(pq_i as usize, col_i as usize)];
                    }
                }
                // `-cv * D_1p2p * X_2`
                if let Some(blk) = &d1_x2_flat[jp_i] {
                    let pq_i = blk.pq_flat[pp_u];
                    let col_i = blk.col_flat[col_base_d1];
                    if pq_i != u32::MAX && col_i != u32::MAX {
                        acc -= cv * wp * blk.mat[(pq_i as usize, col_i as usize)];
                    }
                }
                // `-cv * D_1h * X_2`
                if let Some(blk) = &d1h_x2_flat[jp_i] {
                    let pq_i = blk.pq_flat[pp_u];
                    if pq_i != u32::MAX {
                        let pq_u = pq_i as usize;
                        let col_base_d1h = (pj_jh_d1h + r_u) * nc;
                        for &(s_pos, hx_pos, _, wh_b) in h_legs_flat {
                            let col_i = blk.col_flat
                                [(col_base_d1h + s_pos as usize) * nc + hx_pos as usize];
                            if col_i != u32::MAX {
                                acc -= cv * wp * wh_b * blk.mat[(pq_u, col_i as usize)];
                            }
                        }
                    }
                }
                // Kernel C (`-lon * wp * mdv * c3`)
                if has_md {
                    if let Some(blk) = &md_flat[jp_i * n_jh + hp.jh] {
                        let spec_r = blk.spec_flat[pp_u * n_hp + st.h_idx];
                        if spec_r != u32::MAX {
                            let pa_u = p_ang_id as usize;
                            let jp = jp_u as f64;
                            let jr = 0.5 * f64::from(bra_flat.p_ang_list[pa_u].2);
                            let j0_lo = (jp - big_h).abs().max((jr - jw).abs()).round() as usize;
                            let j0_hi = (jp + big_h).min(jr + jw).round() as usize;
                            let s_u = spec_r as usize;
                            let c3_base = (pa_u * n_jh + hp.jh) * n_j0;
                            for j0 in j0_lo..=j0_hi {
                                let j0d_i = blk.j0d_idx[j0 * nv + r_u];
                                if j0d_i == u32::MAX {
                                    continue;
                                }
                                let mdv = blk.prod[(s_u, j0d_i as usize)];
                                if mdv != 0.0 {
                                    acc -= lon * wp * mdv * c3_table[c3_base + j0];
                                }
                            }
                        }
                    }
                }
            }

            // Kernels A & B on `X_3` (O(1) GEMM lookup)
            if let Some((g, p_loc)) = ab_p_loc[st.p_idx] {
                if let Some(prod) = &ab_prods[g] {
                    acc += prod[(p_loc, st.h_idx)];
                }
            }
            acc
        };
        #[cfg(not(target_arch = "wasm32"))]
        self.bra.t3_basis.states.par_iter().zip(out3.par_iter_mut()).for_each(|(st, dst)| {
            *dst += eval_row(st);
        });
        #[cfg(target_arch = "wasm32")]
        for (st, dst) in self.bra.t3_basis.states.iter().zip(out3.iter_mut()) {
            *dst += eval_row(st);
        }
    }

    fn term56_grad(
        &self,
        l3: &[f64],
        r1: &[f64],
        r2: &[f64],
        ket_cache: Option<&EaKetDriveCache>,
        x1_adj: &mut [f64],
        x2_adj: &mut [f64],
        x3_adj: &mut [f64],
        adj_x2_ph: &mut HashMap<PhKey, f64>,
    ) {
        let cs = self.core.hbar().cs;
        let k = self.k();
        let kf = k as f64;
        let hk = hat(kf);
        let jv = self.jv();
        let jw = self.jw();
        let comp = component_ea(k, jw, jv);
        let cv = comp_v(k, jw, jv);
        let lon = longitudinal(k, jv, jw);

        // Disconnected `P_3` pieces: T5_1, T5_2, T6a_0, T6b_0.
        let h12_r2 = self.ket.ea_sd.apply_1_from_2(r2);
        self.p3_x2_r1_adj_x2(l3, &h12_r2, x2_adj);
        let mut adj_a1 = vec![0.0; self.core.sd.basis.singles.len()];
        self.p3_x1_r2_adj_x1(l3, r2, &mut adj_a1);
        let dx2_t52 = self.core.sd.apply_1_from_2_transpose(&adj_a1);
        for (dst, v) in x2_adj.iter_mut().zip(dx2_t52) {
            *dst += v;
        }
        if !self.core.t3_basis.is_empty() {
            let mut adj_a2 = vec![0.0; self.core.sd.basis.doubles.len()];
            self.p3_x2_r1_adj_x2(l3, r1, &mut adj_a2);
            let mut adj_sd = adj_a1;
            adj_sd.extend_from_slice(&adj_a2);
            let dx3 = self.core.h3().apply_3_from_sd_transpose_core(
                &self.core.sd.basis,
                &self.core.t3_basis,
                &adj_sd,
            );
            for (dst, v) in x3_adj.iter_mut().zip(dx3) {
                *dst += v;
            }
        }
        let _ = x1_adj;

        let owned_r2_ph;
        let owned_d1;
        let (_r2_ph, d_1p2p, d_1h) = match ket_cache {
            Some(kc) => (&kc.r2_ph, &kc.d_1p2p, &kc.d_1h),
            None => {
                owned_r2_ph = self.build_r2_ph(r2);
                owned_d1 = self.build_d_1p2p_and_1h(r2, &owned_r2_ph);
                (&owned_r2_ph, &owned_d1.0, &owned_d1.1)
            }
        };
        let owned_kr;
        let (w_hole, w_hh, m_ph) = match ket_cache {
            Some(kc) => (&kc.w_hole, &kc.w_hh, &kc.m_ph),
            None => {
                owned_kr = if !self.core.t3_basis.is_empty() {
                    build_kernels_r_for(
                        self.core.hbar(),
                        self.ket,
                        &self.ket_e2_idx,
                        jv,
                        r1,
                        r2,
                        _r2_ph,
                    )
                } else {
                    (HashMap::default(), HashMap::default(), HashMap::default())
                };
                (&owned_kr.0, &owned_kr.1, &owned_kr.2)
            }
        };

        let n_x2 = x2_adj.len();
        let n_bra_p = self.bra.t3_basis.particles.len();
        let j2_of = |orb: usize| (2.0 * cs.orbs[orb].j).round() as u8;
        struct T56GradAcc {
            adj_iv_tot: HashMap<IKey, f64>,
            adj_io_tot: HashMap<IKey, f64>,
            adj_m_d: HashMap<MdKey, f64>,
            dx2: Vec<f64>,
            l3_by_p: Vec<Vec<(usize, f64)>>,
        }
        let empty_acc = || T56GradAcc {
            adj_iv_tot: HashMap::default(),
            adj_io_tot: HashMap::default(),
            adj_m_d: HashMap::default(),
            dx2: vec![0.0_f64; n_x2],
            l3_by_p: vec![Vec::new(); n_bra_p],
        };
        let merge_t56 = |mut a: T56GradAcc, b: T56GradAcc| -> T56GradAcc {
            for (k, v) in b.adj_iv_tot {
                *a.adj_iv_tot.entry(k).or_insert(0.0) += v;
            }
            for (k, v) in b.adj_io_tot {
                *a.adj_io_tot.entry(k).or_insert(0.0) += v;
            }
            for (k, v) in b.adj_m_d {
                *a.adj_m_d.entry(k).or_insert(0.0) += v;
            }
            for (d, s) in a.dx2.iter_mut().zip(b.dx2) {
                *d += s;
            }
            for (dst, mut src) in a.l3_by_p.iter_mut().zip(b.l3_by_p) {
                dst.append(&mut src);
            }
            a
        };
        let eval_t56_row = |acc: &mut T56GradAcc,
                            ang_cache: &mut HashMap<u128, f64>,
                            row: usize,
                            st: &super::basis::Ea3p2hState| {
            let lv = l3[row];
            if lv == 0.0 {
                return;
            }
            acc.l3_by_p[st.p_idx].push((st.h_idx, lv));
            let p_tr = &self.bra.t3_basis.particles[st.p_idx];
            let hp = self.bra.t3_basis.hole_pairs[st.h_idx];
            let big_p = 0.5 * f64::from(p_tr.j2);
            let big_h = hp.jh as f64;
            let h_legs = pair_legs(cs, hp.i, hp.j, hp.jh);
            let nh = pair_leg_count(hp.i, hp.j);

            for pp in &p_tr.peel {
                let jp = pp.j as f64;
                let jr = cs.orbs[pp.spectator].j;
                let jr2 = j2_of(pp.spectator);
                // `-comp * iv_tot * R_2`
                for &(k_o, hs, wh) in &h_legs[..nh] {
                    let (jk, jhs) = (cs.orbs[k_o].j, cs.orbs[hs].j);
                    let (jk2, jhs2) = (j2_of(k_o), j2_of(hs));
                    for &d in &cs.virt_indices {
                        let jd = cs.orbs[d].j;
                        let jd2 = j2_of(d);
                        let jkd_lo =
                            (jk - jd).abs().round().max((pp.j.abs_diff(k)) as f64) as usize;
                        let jkd_hi = (jk + jd).round().min((pp.j + k) as f64) as usize;
                        let jpin_lo = (jd - jr).abs().max((jv - jhs).abs()).round() as usize;
                        let jpin_hi = (jd + jr).min(jv + jhs).round() as usize;
                        let jpk2_lo = ((jp - jk).abs() * 2.0).round() as usize;
                        let jpk2_hi = ((jp + jk) * 2.0).round() as usize;
                        for jkd in jkd_lo..=jkd_hi {
                            let jkdf = jkd as f64;
                            let mut c_iv = 0.0;
                            for jp_in in jpin_lo..=jpin_hi {
                                if d == pp.spectator && !jp_in.is_multiple_of(2) {
                                    continue;
                                }
                                let (lo, hi, sgn) = canon_pair(cs, d, pp.spectator, jp_in);
                                let Some(&di) = self.ket_e2_idx.get(&(hs, lo, hi, jp_in)) else {
                                    continue;
                                };
                                let rv = r2[di];
                                if rv == 0.0 {
                                    continue;
                                }
                                let akey = u128::from_le_bytes([
                                    0,
                                    pp.j as u8,
                                    jk2,
                                    jd2,
                                    jkd as u8,
                                    jr2,
                                    jhs2,
                                    jp_in as u8,
                                    p_tr.j2 as u8,
                                    hp.jh as u8,
                                    0,
                                    0,
                                    0,
                                    0,
                                    0,
                                    0,
                                ]);
                                let s_jpk = *ang_cache.entry(akey).or_insert_with(|| {
                                    let jpinf = jp_in as f64;
                                    let mut s_acc = 0.0;
                                    for jpk2 in (jpk2_lo..=jpk2_hi).step_by(2) {
                                        let jpk = 0.5 * jpk2 as f64;
                                        if !triangle(jpk, jd, kf) {
                                            continue;
                                        }
                                        let iv_pph = -phase(jp + jk + jd + kf)
                                            * hat(jkdf)
                                            * hat(jpk)
                                            * wigner6j(jp, jk, jpk, jd, kf, jkdf);
                                        let jpr_lo = (jpk - jr)
                                            .abs()
                                            .max((jw - jhs).abs())
                                            .max((jpinf - kf).abs())
                                            .round()
                                            as usize;
                                        let jpr_hi =
                                            (jpk + jr).min(jw + jhs).min(jpinf + kf).round()
                                                as usize;
                                        for j_pr in jpr_lo..=jpr_hi {
                                            let jprf = j_pr as f64;
                                            let rec1 =
                                                phase(2.0 * jp + 3.0 * jk + jr + big_p - jpk)
                                                    * hat(jpk)
                                                    * hat(big_p)
                                                    * wigner6j(jk, jp, jpk, jr, jprf, big_p);
                                            let rec2 = phase(big_p + jk + jhs + jw)
                                                * hat(jprf)
                                                * hat(big_h)
                                                * wigner6j(big_p, jk, jprf, jhs, jw, big_h);
                                            s_acc += rec1
                                                * rec2
                                                * lift(jpk, jd, jr, jprf, jpinf, kf)
                                                * lift(jprf, jpinf, jhs, jw, jv, kf)
                                                * iv_pph;
                                        }
                                    }
                                    s_acc
                                });
                                c_iv += (sgn / pair_norm(d, pp.spectator)) * rv * s_jpk;
                            }
                            if c_iv != 0.0 {
                                *acc.adj_iv_tot
                                    .entry((pp.j, pp.p, pp.q, jkd, k_o, d))
                                    .or_insert(0.0) -= comp * lv * pp.weight * wh * c_iv;
                            }
                        }
                    }
                }
                // `-comp * io_tot * R_2`
                for &l in &cs.core_indices {
                    let Some(&di) = self.ket_e2_idx.get(&(l, pp.p, pp.q, pp.j)) else {
                        continue;
                    };
                    let rv = r2[di];
                    if rv == 0.0 {
                        continue;
                    }
                    let jl = cs.orbs[l].j;
                    let jl2 = j2_of(l);
                    let jcl_lo = (jr - jl).abs().round().max((hp.jh.abs_diff(k)) as f64) as usize;
                    let jcl_hi = (jr + jl).round().min((hp.jh + k) as f64) as usize;
                    let jch2_lo = ((jr - big_h).abs() * 2.0).round() as usize;
                    let jch2_hi = ((jr + big_h) * 2.0).round() as usize;
                    for jcl in jcl_lo..=jcl_hi {
                        let akey = u128::from_le_bytes([
                            1,
                            pp.j as u8,
                            p_tr.j2 as u8,
                            hp.jh as u8,
                            jr2,
                            jl2,
                            jcl as u8,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                        ]);
                        let s_jch = *ang_cache.entry(akey).or_insert_with(|| {
                            let jclf = jcl as f64;
                            let mut s_acc = 0.0;
                            for jch2 in (jch2_lo..=jch2_hi).step_by(2) {
                                let jch = 0.5 * jch2 as f64;
                                if !triangle(jch, jl, kf) || !triangle(jp, jch, jw) {
                                    continue;
                                }
                                let io_phh = phase(jch - jl + big_h + jclf)
                                    * hat(jclf)
                                    * hat(jch)
                                    * wigner6j(jl, jr, jclf, big_h, kf, jch);
                                let rec = phase(jp + jr + big_h + jw)
                                    * hat(big_p)
                                    * hat(jch)
                                    * wigner6j(jp, jr, big_p, big_h, jw, jch);
                                s_acc += rec
                                    * phase(jp + jch - jw + jp + jl - jv)
                                    * lift(jch, jl, jp, jw, jv, kf)
                                    * io_phh;
                            }
                            s_acc
                        });
                        if s_jch != 0.0 {
                            *acc.adj_io_tot
                                .entry((hp.jh, hp.i, hp.j, jcl, pp.spectator, l))
                                .or_insert(0.0) -= comp * lv * pp.weight * rv * s_jch;
                        }
                    }
                }
                // `-cv * D_1p2p * X_2`
                for &d in &cs.virt_indices {
                    let Some(&dv) = d_1p2p.get(&(pp.j, pp.p, pp.q, d)) else {
                        continue;
                    };
                    let jd = cs.orbs[d].j;
                    let lo = (jd - jr).abs().max((big_h - kf).abs()).round() as usize;
                    let hi = (jd + jr).min(big_h + kf).round() as usize;
                    for jpx in lo..=hi {
                        if d == pp.spectator && !jpx.is_multiple_of(2) {
                            continue;
                        }
                        let (lo_o, hi_o, sgn) = canon_pair(cs, d, pp.spectator, jpx);
                        let Some(di) = self.core.d_idx(lo_o, hi_o, jpx, hp.i, hp.j, hp.jh) else {
                            continue;
                        };
                        acc.dx2[di] -= cv
                            * lv
                            * pp.weight
                            * (sgn / pair_norm(d, pp.spectator))
                            * dv
                            * lift(jp, jd, jr, big_p, jpx as f64, jv)
                            * lift(big_p, jpx as f64, big_h, jw, kf, jv);
                    }
                }
                // `-cv * D_1h * X_2`
                for &(s, hx, wh_b) in &h_legs[..nh] {
                    let (js, jhx) = (cs.orbs[s].j, cs.orbs[hx].j);
                    let (js2, jhx2_o) = (j2_of(s), j2_of(hx));
                    for &n in &cs.core_indices {
                        let jn = cs.orbs[n].j;
                        let jn2 = j2_of(n);
                        let lo = (jn - jhx).abs().max((jp - kf).abs()).round() as usize;
                        let hi = (jn + jhx).min(jp + kf).round() as usize;
                        for jhx2 in lo..=hi {
                            if n == hx && !jhx2.is_multiple_of(2) {
                                continue;
                            }
                            let (lo_o, hi_o, sgn) = canon_pair(cs, n, hx, jhx2);
                            let Some(di) = self.core.d_idx(pp.p, pp.q, pp.j, lo_o, hi_o, jhx2)
                            else {
                                continue;
                            };
                            let jrs_lo = (jr - js).abs().max((jn - jv).abs()).round() as usize;
                            let jrs_hi = (jr + js).min(jn + jv).round() as usize;
                            let mut s_t = 0.0;
                            for jrs in jrs_lo..=jrs_hi {
                                let Some(&dv) = d_1h.get(&(jrs, pp.spectator, s, n)) else {
                                    continue;
                                };
                                let akey = u128::from_le_bytes([
                                    2,
                                    pp.j as u8,
                                    p_tr.j2 as u8,
                                    hp.jh as u8,
                                    jr2,
                                    js2,
                                    jhx2_o,
                                    jn2,
                                    jhx2 as u8,
                                    jrs as u8,
                                    0,
                                    0,
                                    0,
                                    0,
                                    0,
                                    0,
                                ]);
                                let ang = *ang_cache.entry(akey).or_insert_with(|| {
                                    let jrsf = jrs as f64;
                                    let j2_lo = ((jrsf - jhx)
                                        .abs()
                                        .max((jr - big_h).abs())
                                        .max((jp - jw).abs())
                                        .max((jhx2 as f64 - jv).abs())
                                        * 2.0)
                                        .round()
                                        as usize;
                                    let j2_hi = ((jrsf + jhx)
                                        .min(jr + big_h)
                                        .min(jp + jw)
                                        .min(jhx2 as f64 + jv)
                                        * 2.0)
                                        .round()
                                        as usize;
                                    let mut s_acc = 0.0;
                                    for j_rsh2 in (j2_lo..=j2_hi).step_by(2) {
                                        let j_rsh = 0.5 * j_rsh2 as f64;
                                        let rec_h = phase(jr + js + jhx + j_rsh)
                                            * hat(jrsf)
                                            * hat(big_h)
                                            * wigner6j(jr, js, jrsf, jhx, j_rsh, big_h);
                                        let rec_p = phase(jp + jr + big_h + jw)
                                            * hat(big_p)
                                            * hat(j_rsh)
                                            * wigner6j(jp, jr, big_p, big_h, jw, j_rsh);
                                        let me = phase(jp + j_rsh - jw + jp + jhx2 as f64 - kf)
                                            * lift(jrsf, jn, jhx, j_rsh, jhx2 as f64, jv)
                                            * lift(j_rsh, jhx2 as f64, jp, jw, kf, jv);
                                        s_acc += rec_h * rec_p * me;
                                    }
                                    s_acc
                                });
                                s_t += dv * ang;
                            }
                            acc.dx2[di] -=
                                cv * lv * pp.weight * wh_b * (sgn / pair_norm(n, hx)) * s_t;
                        }
                    }
                }
                // Kernel C bra-side into `adj_m_d`
                if !m_ph.is_empty() {
                    let j0_lo = (jp - big_h).abs().max((jr - jw).abs()).round() as usize;
                    let j0_hi = (jp + big_h).min(jr + jw).round() as usize;
                    for j0 in j0_lo..=j0_hi {
                        let j0f = j0 as f64;
                        let c3 = -phase(jw + big_p + big_h)
                            * hat(j0f)
                            * hat(big_p)
                            * wigner6j(jp, jr, big_p, jw, big_h, j0f);
                        let c = -lon * lv * pp.weight * c3;
                        if c != 0.0 {
                            *acc.adj_m_d
                                .entry((j0, pp.p, pp.q, pp.j, hp.i, hp.j, hp.jh, pp.spectator))
                                .or_insert(0.0) += c;
                        }
                    }
                }
            }
        };
        #[cfg(not(target_arch = "wasm32"))]
        let t56_acc = self
            .bra
            .t3_basis
            .states
            .par_iter()
            .enumerate()
            .fold(
                || (empty_acc(), HashMap::<u128, f64>::default()),
                |(mut acc, mut ac), (row, st)| {
                    eval_t56_row(&mut acc, &mut ac, row, st);
                    (acc, ac)
                },
            )
            .map(|(acc, _)| acc)
            .reduce(empty_acc, merge_t56);
        #[cfg(target_arch = "wasm32")]
        let t56_acc = {
            let mut acc = empty_acc();
            let mut ac = HashMap::<u128, f64>::default();
            for (row, st) in self.bra.t3_basis.states.iter().enumerate() {
                eval_t56_row(&mut acc, &mut ac, row, st);
            }
            acc
        };
        let _ = merge_t56;
        for (d, s) in x2_adj.iter_mut().zip(t56_acc.dx2) {
            *d += s;
        }
        let adj_iv_tot = t56_acc.adj_iv_tot;
        let adj_io_tot = t56_acc.adj_io_tot;
        let adj_m_d = t56_acc.adj_m_d;
        let l3_by_p = t56_acc.l3_by_p;

        // Pull `adj_iv_tot` and `adj_io_tot` back to `x2_adj`, `adj_x2_ph`, and `x3_adj`.
        // CRITICAL: `sdt/response.rs::build_i_intermediates_x2_adjoint` uses `ivooo = -io_x2`.
        let neg_adj_io_tot: HashMap<IKey, f64> =
            adj_io_tot.iter().map(|(&key, &v)| (key, -v)).collect();
        self.core.build_i_intermediates_x2_adjoint(&adj_iv_tot, &neg_adj_io_tot, x2_adj, adj_x2_ph);
        self.add_iv_io_f_adj(&adj_iv_tot, &adj_io_tot, x2_adj);
        if !self.core.t3_basis.is_empty() {
            self.add_n_m_x3_adj(&adj_iv_tot, &adj_io_tot, x3_adj);
        }

        // Kernels A, B, C adjoint into `x3_adj`.
        if !self.core.t3_basis.is_empty() {
            for (row, st) in self.core.t3_basis.states.iter().enumerate() {
                let p_tr = &self.core.t3_basis.particles[st.p_idx];
                let h_tr = &self.core.t3_basis.holes[st.h_idx];
                let px = 0.5 * f64::from(p_tr.j2);
                let hx = 0.5 * f64::from(h_tr.j2);
                let mut acc = 0.0;

                // Kernels A & B
                for &(hi_b, lv) in &l3_by_p[st.p_idx] {
                    let hp = self.bra.t3_basis.hole_pairs[hi_b];
                    let big_h = hp.jh as f64;
                    let h_legs = pair_legs(cs, hp.i, hp.j, hp.jh);
                    let nh = pair_leg_count(hp.i, hp.j);
                    for hh in &h_tr.peel {
                        if (hh.p, hh.q, hh.j) == (hp.i, hp.j, hp.jh) {
                            if let Some(&wv) = w_hole.get(&hh.spectator) {
                                acc += lon
                                    * lv
                                    * phase(px + big_h + jw)
                                    * hat(hx)
                                    * hat(kf)
                                    * wigner6j(px, big_h, jw, jv, kf, hx)
                                    * hh.weight
                                    * wv;
                            }
                        }
                        let jhs = cs.orbs[hh.spectator].j;
                        for &(l_out, hs_b, wh_b) in &h_legs[..nh] {
                            if hs_b != hh.spectator {
                                continue;
                            }
                            if let Some(&wv) = w_hh.get(&(hh.j, hh.p, hh.q, l_out)) {
                                let jl = cs.orbs[l_out].j;
                                let c1 = phase(px + hx + jv + jw)
                                    * hat(kf)
                                    * hat(big_h)
                                    * wigner6j(px, hx, kf, jv, jw, big_h);
                                let c2 = phase(2.0 * hh.j as f64 + 3.0 * jhs + jv + jl - hx)
                                    * hat(hx)
                                    * wigner6j(jhs, hh.j as f64, hx, jv, big_h, jl);
                                acc += lon * lv * hh.weight * wh_b * wv * c1 * c2;
                            }
                        }
                    }
                }

                // Kernel C
                if !adj_m_d.is_empty() {
                    for pp in &p_tr.peel {
                        let jpc = cs.orbs[pp.spectator].j;
                        for hh in &h_tr.peel {
                            let jha = cs.orbs[hh.spectator].j;
                            let j0_lo = pp.j.abs_diff(hh.j);
                            let j0_hi = pp.j + hh.j;
                            let kp_lo0 = (jpc - jha).abs().round() as usize;
                            let kp_hi0 = (jpc + jha).round() as usize;
                            for j0 in j0_lo..=j0_hi {
                                let j0f = j0 as f64;
                                let mut s_d = 0.0;
                                let kp_lo = kp_lo0.max(j0.abs_diff(k));
                                let kp_hi = kp_hi0.min(j0 + k);
                                for &d in &cs.virt_indices {
                                    let Some(&am) =
                                        adj_m_d.get(&(j0, pp.p, pp.q, pp.j, hh.p, hh.q, hh.j, d))
                                    else {
                                        continue;
                                    };
                                    let jd = cs.orbs[d].j;
                                    if !triangle(j0f, jd, jw) {
                                        continue;
                                    }
                                    for kph in kp_lo..=kp_hi {
                                        let Some(&mv) =
                                            m_ph.get(&(kph, d, pp.spectator, hh.spectator))
                                        else {
                                            continue;
                                        };
                                        if !triangle(kph as f64, jv, jd) {
                                            continue;
                                        }
                                        let w9 = hat(px)
                                            * hat(hx)
                                            * hat(j0f)
                                            * hat(kph as f64)
                                            * wigner9j(
                                                pp.j as f64,
                                                jpc,
                                                px,
                                                hh.j as f64,
                                                jha,
                                                hx,
                                                j0f,
                                                kph as f64,
                                                kf,
                                            );
                                        s_d += am
                                            * mv
                                            * hk
                                            * wigner6j(j0f, kph as f64, kf, jv, jw, jd)
                                            * w9;
                                    }
                                }
                                acc += pp.weight * hh.weight * s_d;
                            }
                        }
                    }
                }
                x3_adj[row] += acc;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// High-level response drivers matching `ea.rs`
// ---------------------------------------------------------------------------

/// State-only core-adjoint response for a diagonal `EA-EOM-CCSDT` tensor moment.
#[cfg(test)]
pub(in crate::dcb::cc) struct EaSdtMomentResponse<'r, 'a> {
    state: &'r EaSdtHamiltonian<'a>,
    root: &'r EaSdtRoot,
    sector: &'r SdtSector<'a>,
    scalar_sd: &'r Sector<'a>,
    #[allow(dead_code)]
    gradient: Vec<f64>,
    z: Vec<f64>,
}

#[cfg(test)]
impl<'r, 'a> EaSdtMomentResponse<'r, 'a> {
    pub(in crate::dcb::cc) fn new(
        state: &'r EaSdtHamiltonian<'a>,
        root: &'r EaSdtRoot,
        sector: &'r SdtSector<'a>,
        scalar_sd: &'r Sector<'a>,
        vertices: Arc<EaHRows>,
    ) -> Result<Self> {
        state.check_root(root)?;
        let deriv = SdtStateCoreDerivative::new(state, sector, state, vertices);
        let gradient = deriv.gradient(&root.left, &root.right);
        let rhs: Vec<f64> = gradient.iter().map(|v| -v).collect();
        let z = sector.shifted_solve(&rhs, 0.0, true)?;
        let residual = sector
            .apply_transpose(&z)
            .iter()
            .zip(&gradient)
            .map(|(v, g)| (v + g).abs())
            .fold(0.0_f64, f64::max);
        let scale = rhs.iter().map(|v| v.abs()).fold(1.0_f64, f64::max);
        ensure!(residual <= 2e-12 * scale, "EA-CCSDT core-adjoint residual {residual:e} Ha");
        Ok(Self { state, root, sector, scalar_sd, gradient, z })
    }

    pub(in crate::dcb::cc) fn evaluate(&self, reduced: &[f64]) -> Result<EaSdtMoment> {
        let rank = self.sector.k;
        let op = EaSdtTensor::new(
            self.state,
            self.state,
            &self.state.core_t3_basis,
            &self.state.t3,
            rank,
            reduced,
        )?;
        let fixed = op.moment(&self.root.left, &self.root.right);
        let col = core_drive_sdt(self.scalar_sd, self.sector, reduced);
        let jv = j_from_kappa(self.state.ea_sd.kappa);
        let factor = component_ea(rank, jv, jv);
        ensure!(factor != 0.0, "symmetry-forbidden diagonal EA-CCSDT moment");
        let relaxed = fixed + solver::dot(&self.z, &col) / factor;
        Ok(EaSdtMoment { fixed, relaxed, gradient: self.gradient.clone(), z: self.z.clone() })
    }
}

fn build_x_pph_phh_for(
    core: &SdtSector<'_>,
    x2: &[f64],
) -> (
    HashMap<(usize, usize, usize, usize, usize, usize), f64>,
    HashMap<(usize, usize, usize, usize, usize, usize), f64>,
) {
    build_x_pph_phh_for_filtered(core, x2, None, None)
}

fn build_x_pph_phh_for_filtered(
    core: &SdtSector<'_>,
    x2: &[f64],
    keep_p_pair: Option<&HashMap<(usize, usize, usize), u32>>,
    keep_h_pair: Option<&HashMap<(usize, usize, usize), usize>>,
) -> (
    HashMap<(usize, usize, usize, usize, usize, usize), f64>,
    HashMap<(usize, usize, usize, usize, usize, usize), f64>,
) {
    build_x_pph_phh_for_orb_filtered(core, x2, keep_p_pair, keep_h_pair, None, None)
}

fn build_x_pph_phh_for_orb_filtered(
    core: &SdtSector<'_>,
    x2: &[f64],
    keep_p_pair: Option<&HashMap<(usize, usize, usize), u32>>,
    keep_h_pair: Option<&HashMap<(usize, usize, usize), usize>>,
    keep_v: Option<&[bool]>,
    keep_c: Option<&[bool]>,
) -> (
    HashMap<(usize, usize, usize, usize, usize, usize), f64>,
    HashMap<(usize, usize, usize, usize, usize, usize), f64>,
) {
    let cs = core.hbar().cs;
    let kf = core.k as f64;
    let hk = hat(kf);
    let mut x_pph = HashMap::default();
    let mut x_phh = HashMap::default();
    for (di, d) in core.sd.basis.doubles.iter().enumerate() {
        let xv = x2[di];
        if xv == 0.0 {
            continue;
        }
        let want_pph = keep_p_pair.is_none_or(|m| m.contains_key(&(d.a, d.b, d.jp)))
            && keep_v.is_none_or(|kv| kv[d.a] && kv[d.b]);
        let want_phh = keep_h_pair.is_none_or(|m| m.contains_key(&(d.jh, d.i, d.j)))
            && keep_c.is_none_or(|kc| kc[d.i] && kc[d.j]);
        if !want_pph && !want_phh {
            continue;
        }
        let (jpb, jh2) = (d.jp as f64, d.jh as f64);
        if want_pph {
            let h_legs = pair_legs(cs, d.i, d.j, d.jh);
            let nh = pair_leg_count(d.i, d.j);
            for &(h_int, s, wh) in &h_legs[..nh] {
                let (jhi, js) = (cs.orbs[h_int].j, cs.orbs[s].j);
                let lo2 = ((jpb - js).abs() * 2.0).round() as usize;
                let hi2 = ((jpb + js) * 2.0).round() as usize;
                for j_out2 in (lo2..=hi2).step_by(2) {
                    let j_out = 0.5 * j_out2 as f64;
                    if triangle(j_out, jhi, kf) {
                        let w = -phase(jpb + jh2 + kf)
                            * hk
                            * hat(jh2)
                            * hat(j_out)
                            * wigner6j(jpb, js, j_out, jhi, kf, jh2);
                        *x_pph.entry((d.a, d.b, d.jp, s, j_out2, h_int)).or_insert(0.0) +=
                            xv * wh * w;
                    }
                }
            }
        }
        if want_phh {
            let p_legs = pair_legs(cs, d.a, d.b, d.jp);
            let np = pair_leg_count(d.a, d.b);
            for &(e_int, pa, wp) in &p_legs[..np] {
                let (jei, jpa) = (cs.orbs[e_int].j, cs.orbs[pa].j);
                let lo2 = ((jpa - jh2).abs() * 2.0).round() as usize;
                let hi2 = ((jpa + jh2) * 2.0).round() as usize;
                for j_out2 in (lo2..=hi2).step_by(2) {
                    let j_out = 0.5 * j_out2 as f64;
                    if triangle(j_out, jei, kf) {
                        let w = -phase(jpa + jh2 + j_out)
                            * hk
                            * hat(jpb)
                            * hat(j_out)
                            * wigner6j(jei, jpa, jpb, jh2, kf, j_out);
                        *x_phh.entry((pa, d.i, d.j, d.jh, j_out2, e_int)).or_insert(0.0) +=
                            xv * wp * w;
                    }
                }
            }
        }
    }
    (x_pph, x_phh)
}

fn add_iv_io_f_flat_filtered(
    core: &SdtSector<'_>,
    x2: &[f64],
    iv_flat: &mut [f64],
    io_flat: &mut [f64],
    keep_ab: Option<&[bool]>,
    keep_k: Option<&[bool]>,
    keep_ij: Option<&[bool]>,
    keep_c: Option<&[bool]>,
) {
    let h = core.hbar();
    let cs = h.cs;
    let layout = core.i_flat_layout();
    let nv = layout.nv;
    let nc = layout.nc;
    let n_kd = layout.kd_list.len();
    let n_cl = layout.cl_list.len();
    let hk = hat(core.k as f64);
    for (di, d) in core.sd.basis.doubles.iter().enumerate() {
        let xv = x2[di];
        if xv == 0.0 {
            continue;
        }
        let ab_id = layout.ab_flat[(d.jp * nv + h.pos[d.a]) * nv + h.pos[d.b]];
        if ab_id != u32::MAX && n_kd > 0 && keep_ab.is_none_or(|ka| ka[ab_id as usize]) {
            let row = &mut iv_flat[ab_id as usize * n_kd..];
            let jh_base = d.jh * nc;
            let h_legs = pair_legs(cs, d.i, d.j, d.jh);
            let nh = pair_leg_count(d.i, d.j);
            for &(k_o, m, wh) in &h_legs[..nh] {
                let k_pos = h.pos[k_o];
                if keep_k.is_some_and(|kk| !kk[k_pos]) {
                    continue;
                }
                let kd_k_base = (jh_base + k_pos) * nv;
                let w = hk * wh * xv;
                for (d_pos, &d_o) in cs.virt_indices.iter().enumerate() {
                    let fv = h.f(m, d_o);
                    if fv != 0.0 {
                        let kd_id = layout.kd_flat[kd_k_base + d_pos];
                        if kd_id != u32::MAX {
                            row[kd_id as usize] -= w * fv;
                        }
                    }
                }
            }
        }
        let ij_id = layout.ij_flat[(d.jh * nc + h.pos[d.i]) * nc + h.pos[d.j]];
        if ij_id != u32::MAX && n_cl > 0 && keep_ij.is_none_or(|ki| ki[ij_id as usize]) {
            let row = &mut io_flat[ij_id as usize * n_cl..];
            let jp_base = d.jp * nv;
            let p_legs = pair_legs(cs, d.a, d.b, d.jp);
            let np = pair_leg_count(d.a, d.b);
            for &(c, e, wp) in &p_legs[..np] {
                let c_pos = h.pos[c];
                if keep_c.is_some_and(|kc| !kc[c_pos]) {
                    continue;
                }
                let cl_c_base = (jp_base + c_pos) * nc;
                let w = hk * wp * xv;
                for (l_pos, &l) in cs.core_indices.iter().enumerate() {
                    let fv = h.f(l, e);
                    if fv != 0.0 {
                        let cl_id = layout.cl_flat[cl_c_base + l_pos];
                        if cl_id != u32::MAX {
                            row[cl_id as usize] += w * fv;
                        }
                    }
                }
            }
        }
    }
}

fn add_n_m_x3_flat_filtered(
    core: &SdtSector<'_>,
    x3: &[f64],
    iv_flat: &mut [f64],
    io_flat: &mut [f64],
    keep_ab: Option<&[bool]>,
    keep_k: Option<&[bool]>,
    keep_ij: Option<&[bool]>,
    keep_c: Option<&[bool]>,
) {
    if core.t3_basis.is_empty() {
        return;
    }
    let h = core.hbar();
    let cs = h.cs;
    let layout = core.i_flat_layout();
    let nv = layout.nv;
    let nc = layout.nc;
    let n_ab = layout.ab_list.len();
    let n_ij = layout.ij_list.len();
    let n_kd = layout.kd_list.len();
    let n_cl = layout.cl_list.len();
    if n_kd == 0 && n_cl == 0 {
        return;
    }
    let n_p = core.t3_basis.particles.len();
    let n_h = core.t3_basis.holes.len();
    let k = core.k;
    let kf = k as f64;
    let hk = hat(kf);
    let j2_of = |orb: usize| (2.0 * cs.orbs[orb].j).round() as u8;
    let max_kd_j = layout.kd_flat.len().checked_div(nv * nc).unwrap_or(0);
    let max_cl_j = layout.cl_flat.len().checked_div(nv * nc).unwrap_or(0);

    let p_peels_flat: Vec<Vec<(u32, u16, u8, f64)>> = core
        .t3_basis
        .particles
        .iter()
        .map(|p_tr| {
            p_tr.peel
                .iter()
                .map(|pp| {
                    let ab_id = layout.ab_flat[(pp.j * nv + h.pos[pp.p]) * nv + h.pos[pp.q]];
                    (ab_id, h.pos[pp.spectator] as u16, pp.j as u8, pp.weight)
                })
                .collect()
        })
        .collect();
    let h_peels_flat: Vec<Vec<(u32, u16, u8, f64)>> = core
        .t3_basis
        .holes
        .iter()
        .map(|h_tr| {
            h_tr.peel
                .iter()
                .map(|hh| {
                    let ij_id = layout.ij_flat[(hh.j * nc + h.pos[hh.p]) * nc + h.pos[hh.q]];
                    (ij_id, h.pos[hh.spectator] as u16, hh.j as u8, hh.weight)
                })
                .collect()
        })
        .collect();

    let mut states_by_p: Vec<Vec<(u32, f64)>> = vec![Vec::new(); n_p];
    let mut active_h = vec![false; n_h];
    for (row, st) in core.t3_basis.states.iter().enumerate() {
        let xv = x3[row];
        if xv != 0.0 {
            states_by_p[st.p_idx].push((st.h_idx as u32, xv));
            active_h[st.h_idx] = true;
        }
    }

    // 1. Exact factored `N(X_3) -> iv_flat`:
    // `-phase(big_h + jc + jp + jh + kf) == (-phase(big_h + jc + jh)) * phase(jp + kf)`.
    if n_kd > 0 && nv > 0 && max_kd_j > 0 {
        let build_h_iv =
            |(acc, touched, w6_cache): &mut (Vec<f64>, Vec<u32>, HashMap<u64, f64>),
             idx: usize|
             -> Vec<(u32, u8, f64)> {
                let h_idx = idx / nv;
                if !active_h[h_idx] {
                    return Vec::new();
                }
                let d_pos = idx % nv;
                let h_j2 = core.t3_basis.holes[h_idx].j2;
                let big_h = 0.5 * f64::from(h_j2);
                let h_big = hat(big_h);
                let d = cs.virt_indices[d_pos];
                let jd = cs.orbs[d].j;
                let jd2 = j2_of(d);
                for &(ij_id, i_pos_u, hh_j_u, wh) in &h_peels_flat[h_idx] {
                    if ij_id == u32::MAX || wh == 0.0 {
                        continue;
                    }
                    let (_, hp_p, hp_q) = layout.ij_list[ij_id as usize];
                    let i_pos = i_pos_u as usize;
                    if keep_k.is_some_and(|kk| !kk[i_pos]) {
                        continue;
                    }
                    let i_orb = cs.core_indices[i_pos];
                    let ji = cs.orbs[i_orb].j;
                    let ji2 = j2_of(i_orb);
                    let hh_j = hh_j_u as usize;
                    let jh = f64::from(hh_j_u);
                    let wh_h = wh * h_big * hat(jh);
                    for (c_pos, &c) in cs.virt_indices.iter().enumerate() {
                        let jc = cs.orbs[c].j;
                        if !triangle(jh, jd, jc) {
                            continue;
                        }
                        let v = h.ladders.oovv(hh_j, hp_p, hp_q, c, d) / pair_norm(c, d);
                        if v == 0.0 {
                            continue;
                        }
                        let jc2 = j2_of(c);
                        let ph_h = -phase(big_h + jc + jh);
                        let coef = wh_h * v * ph_h;
                        let lo = (ji - jc).abs().round() as usize;
                        let hi = ((ji + jc).round() as usize).min(max_kd_j - 1);
                        for jic in lo..=hi {
                            let kd_id = layout.kd_flat[(jic * nc + i_pos) * nv + c_pos];
                            if kd_id == u32::MAX {
                                continue;
                            }
                            let jicf = jic as f64;
                            if !triangle(jd, big_h, jicf) {
                                continue;
                            }
                            let wkey = u64::from_le_bytes([
                                hh_j_u, jc2, jd2, h_j2 as u8, ji2, jic as u8, 0, 0,
                            ]);
                            let w6 = *w6_cache
                                .entry(wkey)
                                .or_insert_with(|| wigner6j(jc, jd, jh, big_h, ji, jicf));
                            let val = coef * w6;
                            if val != 0.0 {
                                if acc[kd_id as usize] == 0.0 {
                                    touched.push(kd_id);
                                }
                                acc[kd_id as usize] += val;
                            }
                        }
                    }
                }
                let mut out = Vec::with_capacity(touched.len());
                for &kd_id in touched.iter() {
                    let val = acc[kd_id as usize];
                    acc[kd_id as usize] = 0.0;
                    if val != 0.0 {
                        out.push((kd_id, layout.kd_list[kd_id as usize].0 as u8, val));
                    }
                }
                touched.clear();
                out
            };

        #[cfg(not(target_arch = "wasm32"))]
        let h_iv: Vec<Vec<(u32, u8, f64)>> = (0..(n_h * nv))
            .into_par_iter()
            .map_init(
                || (vec![0.0_f64; n_kd], Vec::<u32>::new(), HashMap::<u64, f64>::default()),
                build_h_iv,
            )
            .collect();
        #[cfg(target_arch = "wasm32")]
        let h_iv: Vec<Vec<(u32, u8, f64)>> = {
            let mut st = (vec![0.0_f64; n_kd], Vec::<u32>::new(), HashMap::<u64, f64>::default());
            (0..(n_h * nv)).map(|idx| build_h_iv(&mut st, idx)).collect()
        };

        let mut by_ab: Vec<Vec<(u32, u16, f64)>> = vec![Vec::new(); n_ab];
        for (p_idx, st_list) in states_by_p.iter().enumerate() {
            if st_list.is_empty() {
                continue;
            }
            for &(ab_id, d_pos, _pp_j, wp) in &p_peels_flat[p_idx] {
                if ab_id != u32::MAX && wp != 0.0 {
                    by_ab[ab_id as usize].push((p_idx as u32, d_pos, wp));
                }
            }
        }

        let scatter_iv = |pf_cache: &mut HashMap<u64, f64>, (ab_id, row): (usize, &mut [f64])| {
            if keep_ab.is_some_and(|ka| !ka[ab_id]) {
                return;
            }
            let entries = &by_ab[ab_id];
            if entries.is_empty() {
                return;
            }
            let pp_j = layout.ab_list[ab_id].0;
            let jp = pp_j as f64;
            let jic_lo = pp_j.abs_diff(k);
            let jic_hi = pp_j + k;
            let ph_pk = phase(jp + kf) * hk;
            for &(p_idx_u, d_pos_u, wp) in entries {
                let p_idx = p_idx_u as usize;
                let d_pos = d_pos_u as usize;
                let p_j2 = core.t3_basis.particles[p_idx].j2;
                let big_p = 0.5 * f64::from(p_j2);
                let hp = hat(big_p);
                let d_orb = cs.virt_indices[d_pos];
                let jd = cs.orbs[d_orb].j;
                let jd2 = j2_of(d_orb);
                for &(h_idx_u, xv) in &states_by_p[p_idx] {
                    let h_idx = h_idx_u as usize;
                    let list = &h_iv[h_idx * nv + d_pos];
                    if list.is_empty() {
                        continue;
                    }
                    let h_j2 = core.t3_basis.holes[h_idx].j2;
                    let big_h = 0.5 * f64::from(h_j2);
                    let xwp = xv * wp;
                    for &(kd_id, jic_u, h_val) in list {
                        let jic = jic_u as usize;
                        if jic < jic_lo || jic > jic_hi {
                            continue;
                        }
                        let pkey = u64::from_le_bytes([
                            pp_j as u8, jd2, p_j2 as u8, h_j2 as u8, jic_u, 0, 0, 0,
                        ]);
                        let pf = *pf_cache.entry(pkey).or_insert_with(|| {
                            let jicf = jic as f64;
                            ph_pk * hp * hat(jicf) * wigner6j(jp, jd, big_p, big_h, kf, jicf)
                        });
                        row[kd_id as usize] += xwp * pf * h_val;
                    }
                }
            }
        };

        #[cfg(not(target_arch = "wasm32"))]
        iv_flat
            .par_chunks_mut(n_kd)
            .enumerate()
            .for_each_init(HashMap::<u64, f64>::default, scatter_iv);
        #[cfg(target_arch = "wasm32")]
        {
            let mut pf_cache = HashMap::<u64, f64>::default();
            for item in iv_flat.chunks_mut(n_kd).enumerate() {
                scatter_iv(&mut pf_cache, item);
            }
        }
    }

    // 2. Exact factored `M(X_3) -> io_flat`:
    // `-phase(big_p + jkh + jh + jp + kf) * phase(big_p + big_h - kf) * phase(jh + jekf - kf)
    //  == (-phase(big_p + jkh + jp)) * phase(big_p + big_h - kf + jekf)`.
    if n_cl > 0 && nc > 0 && max_cl_j > 0 {
        let oovv_ab: Vec<Vec<(u16, u16, f64)>> = layout
            .ab_list
            .iter()
            .map(|&(pp_j, pp_p, pp_q)| {
                let jp = pp_j as f64;
                let mut out = Vec::new();
                for (i_pos, &ha) in cs.core_indices.iter().enumerate() {
                    let ji = cs.orbs[ha].j;
                    for (kh_pos, &kh) in cs.core_indices.iter().enumerate() {
                        let jkh = cs.orbs[kh].j;
                        if !triangle(jp, ji, jkh) {
                            continue;
                        }
                        let v = h.ladders.oovv(pp_j, kh, ha, pp_p, pp_q) / pair_norm(kh, ha);
                        if v != 0.0 {
                            out.push((i_pos as u16, kh_pos as u16, v));
                        }
                    }
                }
                out
            })
            .collect();

        let n_slots = nc * max_cl_j;
        struct IoScratch {
            io_local: Vec<f64>,
            hf_cache: HashMap<u64, f64>,
            pf_cache: HashMap<u64, f64>,
            y_by_ijek: Vec<Vec<(u32, f64)>>,
            touched: Vec<usize>,
        }
        let new_scratch = || IoScratch {
            io_local: vec![0.0_f64; n_ij * n_cl],
            hf_cache: HashMap::default(),
            pf_cache: HashMap::default(),
            y_by_ijek: vec![Vec::new(); n_slots],
            touched: Vec::new(),
        };
        let run_p = |sc: &mut IoScratch, p_idx: usize| {
            let st_list = &states_by_p[p_idx];
            if st_list.is_empty() {
                return;
            }
            let p_j2 = core.t3_basis.particles[p_idx].j2;
            let big_p = 0.5 * f64::from(p_j2);
            let hp = hat(big_p);
            for &(h_idx_u, xv) in st_list {
                let h_idx = h_idx_u as usize;
                let h_j2 = core.t3_basis.holes[h_idx].j2;
                let big_h = 0.5 * f64::from(h_j2);
                let h_big = hat(big_h);
                for &(ij_id, i_pos_u, hh_j_u, wh) in &h_peels_flat[h_idx] {
                    if ij_id == u32::MAX
                        || wh == 0.0
                        || keep_ij.is_some_and(|ki| !ki[ij_id as usize])
                    {
                        continue;
                    }
                    let i_pos = i_pos_u as usize;
                    let hh_j = hh_j_u as usize;
                    let i_orb = cs.core_indices[i_pos];
                    let ji = cs.orbs[i_orb].j;
                    let ji2 = j2_of(i_orb);
                    let jek_lo = hh_j.abs_diff(k);
                    let jek_hi = (hh_j + k).min(max_cl_j - 1);
                    let xwh = xv * wh;
                    for jek in jek_lo..=jek_hi {
                        let jekf = jek as f64;
                        if !triangle(ji, big_p, jekf) {
                            continue;
                        }
                        let hkey = u64::from_le_bytes([
                            hh_j_u, ji2, h_j2 as u8, p_j2 as u8, jek as u8, 0, 0, 0,
                        ]);
                        let hf = *sc.hf_cache.entry(hkey).or_insert_with(|| {
                            phase(big_p + big_h - kf + jekf)
                                * hk
                                * h_big
                                * hat(jekf)
                                * wigner6j(hh_j as f64, ji, big_h, big_p, kf, jekf)
                        });
                        let yv = xwh * hf;
                        if yv != 0.0 {
                            let slot = i_pos * max_cl_j + jek;
                            let ys = &mut sc.y_by_ijek[slot];
                            if ys.is_empty() {
                                sc.touched.push(slot);
                                ys.push((ij_id, yv));
                            } else if let Some(entry) = ys.iter_mut().find(|e| e.0 == ij_id) {
                                entry.1 += yv;
                            } else {
                                ys.push((ij_id, yv));
                            }
                        }
                    }
                }
            }
            if sc.touched.is_empty() {
                return;
            }
            for &(ab_id, d_pos_u, pp_j_u, wp) in &p_peels_flat[p_idx] {
                if ab_id == u32::MAX || wp == 0.0 {
                    continue;
                }
                let d_pos = d_pos_u as usize;
                if keep_c.is_some_and(|kc| !kc[d_pos]) {
                    continue;
                }
                let d_orb = cs.virt_indices[d_pos];
                let jd = cs.orbs[d_orb].j;
                let jd2 = j2_of(d_orb);
                let jp = f64::from(pp_j_u);
                let hp_jp = hp * hat(jp);
                for &(i_pos_u, kh_pos_u, v) in &oovv_ab[ab_id as usize] {
                    let i_pos = i_pos_u as usize;
                    let kh_pos = kh_pos_u as usize;
                    let i_orb = cs.core_indices[i_pos];
                    let kh_orb = cs.core_indices[kh_pos];
                    let ji = cs.orbs[i_orb].j;
                    let ji2 = j2_of(i_orb);
                    let jkh = cs.orbs[kh_orb].j;
                    let jkh2 = j2_of(kh_orb);
                    let lo = (jd - jkh).abs().round() as usize;
                    let hi = ((jd + jkh).round() as usize).min(max_cl_j - 1);
                    let ph_p = -phase(big_p + jkh + jp) * hp_jp;
                    let wv = wp * v;
                    for jek in lo..=hi {
                        let ys = &sc.y_by_ijek[i_pos * max_cl_j + jek];
                        if ys.is_empty() {
                            continue;
                        }
                        let cl_id = layout.cl_flat[(jek * nv + d_pos) * nc + kh_pos];
                        if cl_id == u32::MAX {
                            continue;
                        }
                        let pkey = u64::from_le_bytes([
                            pp_j_u, jkh2, ji2, p_j2 as u8, jd2, jek as u8, 0, 0,
                        ]);
                        let pf = wv
                            * *sc.pf_cache.entry(pkey).or_insert_with(|| {
                                ph_p * wigner6j(jkh, ji, jp, big_p, jd, jek as f64)
                            });
                        if pf == 0.0 {
                            continue;
                        }
                        let cl_u = cl_id as usize;
                        for &(ij_id, yv) in ys {
                            sc.io_local[ij_id as usize * n_cl + cl_u] += yv * pf;
                        }
                    }
                }
            }
            for &slot in &sc.touched {
                sc.y_by_ijek[slot].clear();
            }
            sc.touched.clear();
        };

        #[cfg(not(target_arch = "wasm32"))]
        let io_add = (0..n_p)
            .into_par_iter()
            .fold(new_scratch, |mut sc, p_idx| {
                run_p(&mut sc, p_idx);
                sc
            })
            .map(|sc| sc.io_local)
            .reduce(
                || vec![0.0_f64; n_ij * n_cl],
                |mut a, b| {
                    for (d, s) in a.iter_mut().zip(b) {
                        *d += s;
                    }
                    a
                },
            );
        #[cfg(target_arch = "wasm32")]
        let io_add = {
            let mut sc = new_scratch();
            for p_idx in 0..n_p {
                run_p(&mut sc, p_idx);
            }
            sc.io_local
        };
        for (d, s) in io_flat.iter_mut().zip(io_add) {
            *d += s;
        }
    }
}

fn add_iv_io_f_for(
    core: &SdtSector<'_>,
    x2: &[f64],
    iv_tot: &mut HashMap<IKey, f64>,
    io_tot: &mut HashMap<IKey, f64>,
) {
    let h = core.hbar();
    let cs = h.cs;
    let hk = hat(core.k as f64);
    for (di, d) in core.sd.basis.doubles.iter().enumerate() {
        let xv = x2[di];
        if xv == 0.0 {
            continue;
        }
        let h_legs = pair_legs(cs, d.i, d.j, d.jh);
        let nh = pair_leg_count(d.i, d.j);
        for &(k_o, m, wh) in &h_legs[..nh] {
            for &d_o in &cs.virt_indices {
                let fv = h.f(m, d_o);
                if fv != 0.0 {
                    *iv_tot.entry((d.jp, d.a, d.b, d.jh, k_o, d_o)).or_insert(0.0) -=
                        hk * wh * fv * xv;
                }
            }
        }
        let p_legs = pair_legs(cs, d.a, d.b, d.jp);
        let np = pair_leg_count(d.a, d.b);
        for &(c, e, wp) in &p_legs[..np] {
            for &l in &cs.core_indices {
                let fv = h.f(l, e);
                if fv != 0.0 {
                    *io_tot.entry((d.jh, d.i, d.j, d.jp, c, l)).or_insert(0.0) += hk * wp * fv * xv;
                }
            }
        }
    }
}

fn add_n_m_x3_for(
    core: &SdtSector<'_>,
    x3: &[f64],
    iv_tot: &mut HashMap<IKey, f64>,
    io_tot: &mut HashMap<IKey, f64>,
) {
    let h = core.hbar();
    let cs = h.cs;
    let k = core.k;
    let kf = k as f64;
    let hk = hat(kf);

    struct NmGrp {
        row_map: HashMap<(usize, usize), usize>,
        row_list: Vec<(usize, usize)>,
        mid_map: HashMap<(usize, usize, usize), usize>,
        mid_list: Vec<(usize, usize, usize)>,
        entries: Vec<(usize, usize, f64)>,
    }
    let mut iv_grps: HashMap<(usize, usize, i32, i32, usize), NmGrp> = HashMap::default();
    let mut io_grps: HashMap<(usize, usize, i32, i32, usize), NmGrp> = HashMap::default();

    for (row, st) in core.t3_basis.states.iter().enumerate() {
        let xv = x3[row];
        if xv == 0.0 {
            continue;
        }
        let p_tr = &core.t3_basis.particles[st.p_idx];
        let h_tr = &core.t3_basis.holes[st.h_idx];
        for pp in &p_tr.peel {
            for hh in &h_tr.peel {
                let w = xv * pp.weight * hh.weight;
                if w == 0.0 {
                    continue;
                }
                let g1 = iv_grps
                    .entry((pp.j, hh.j, p_tr.j2, h_tr.j2, hh.spectator))
                    .or_insert_with(|| NmGrp {
                        row_map: HashMap::default(),
                        row_list: Vec::new(),
                        mid_map: HashMap::default(),
                        mid_list: Vec::new(),
                        entries: Vec::new(),
                    });
                let r1 = *g1.row_map.entry((pp.p, pp.q)).or_insert_with(|| {
                    let i = g1.row_list.len();
                    g1.row_list.push((pp.p, pp.q));
                    i
                });
                let m1 = *g1.mid_map.entry((hh.p, hh.q, pp.spectator)).or_insert_with(|| {
                    let i = g1.mid_list.len();
                    g1.mid_list.push((hh.p, hh.q, pp.spectator));
                    i
                });
                g1.entries.push((r1, m1, w));

                let g2 = io_grps
                    .entry((pp.j, hh.j, p_tr.j2, h_tr.j2, pp.spectator))
                    .or_insert_with(|| NmGrp {
                        row_map: HashMap::default(),
                        row_list: Vec::new(),
                        mid_map: HashMap::default(),
                        mid_list: Vec::new(),
                        entries: Vec::new(),
                    });
                let r2 = *g2.row_map.entry((hh.p, hh.q)).or_insert_with(|| {
                    let i = g2.row_list.len();
                    g2.row_list.push((hh.p, hh.q));
                    i
                });
                let m2 = *g2.mid_map.entry((pp.p, pp.q, hh.spectator)).or_insert_with(|| {
                    let i = g2.mid_list.len();
                    g2.mid_list.push((pp.p, pp.q, hh.spectator));
                    i
                });
                g2.entries.push((r2, m2, w));
            }
        }
    }

    let run_iv = |((pp_j, hh_j, p_j2, h_j2, hi_spec), grp): (
        (usize, usize, i32, i32, usize),
        NmGrp,
    )|
     -> Vec<(IKey, f64)> {
        let mut out = Vec::new();
        let jp = pp_j as f64;
        let jh = hh_j as f64;
        let big_p = 0.5 * f64::from(p_j2);
        let big_h = 0.5 * f64::from(h_j2);
        let ji = cs.orbs[hi_spec].j;
        let jic_lo0 = pp_j.abs_diff(k);
        let jic_hi0 = pp_j + k;
        let mut col_map: HashMap<(usize, usize), usize> = HashMap::default();
        let mut col_list: Vec<(usize, usize)> = Vec::new();
        let mut o_entries: Vec<(usize, usize, f64)> = Vec::new();
        for (m_i, &(hp_p, hp_q, d)) in grp.mid_list.iter().enumerate() {
            let jd = cs.orbs[d].j;
            for &c in &cs.virt_indices {
                let jc = cs.orbs[c].j;
                if !triangle(jh, jd, jc) {
                    continue;
                }
                let v = h.ladders.oovv(hh_j, hp_p, hp_q, c, d) / pair_norm(c, d);
                if v == 0.0 {
                    continue;
                }
                let lo = ((ji - jc).abs().round() as usize).max(jic_lo0);
                let hi = ((ji + jc).round() as usize).min(jic_hi0);
                for jic in lo..=hi {
                    let jicf = jic as f64;
                    if triangle(jd, big_h, jicf) {
                        let ang = -phase(big_h + jc + jp + jh + kf)
                            * hk
                            * hat(big_p)
                            * hat(big_h)
                            * hat(jh)
                            * hat(jicf)
                            * wigner6j(jp, jd, big_p, big_h, kf, jicf)
                            * wigner6j(jc, jd, jh, big_h, ji, jicf);
                        let ov = v * ang;
                        if ov != 0.0 {
                            let c_i = *col_map.entry((c, jic)).or_insert_with(|| {
                                let i = col_list.len();
                                col_list.push((c, jic));
                                i
                            });
                            o_entries.push((m_i, c_i, ov));
                        }
                    }
                }
            }
        }
        if o_entries.is_empty() {
            return out;
        }
        let mut x_mat = colmat::Mat::zeros(grp.row_list.len(), grp.mid_list.len());
        for (r_i, m_i, w) in grp.entries {
            x_mat[(r_i, m_i)] += w;
        }
        let mut o_mat = colmat::Mat::zeros(grp.mid_list.len(), col_list.len());
        for (m_i, c_i, ov) in o_entries {
            o_mat[(m_i, c_i)] += ov;
        }
        let res = crate::linalg::matmul(&x_mat, &o_mat);
        for (r_i, &(pp_p, pp_q)) in grp.row_list.iter().enumerate() {
            for (c_i, &(c, jic)) in col_list.iter().enumerate() {
                let v = res[(r_i, c_i)];
                if v != 0.0 {
                    out.push(((pp_j, pp_p, pp_q, jic, hi_spec, c), v));
                }
            }
        }
        out
    };

    let run_io = |((pp_j, hh_j, p_j2, h_j2, pc_spec), grp): (
        (usize, usize, i32, i32, usize),
        NmGrp,
    )|
     -> Vec<(IKey, f64)> {
        let mut out = Vec::new();
        let jp = pp_j as f64;
        let jh = hh_j as f64;
        let big_p = 0.5 * f64::from(p_j2);
        let big_h = 0.5 * f64::from(h_j2);
        let jd = cs.orbs[pc_spec].j;
        let jek_lo0 = hh_j.abs_diff(k);
        let jek_hi0 = hh_j + k;
        let mut col_map: HashMap<(usize, usize), usize> = HashMap::default();
        let mut col_list: Vec<(usize, usize)> = Vec::new();
        let mut o_entries: Vec<(usize, usize, f64)> = Vec::new();
        for (m_i, &(pp_p, pp_q, ha)) in grp.mid_list.iter().enumerate() {
            let ji = cs.orbs[ha].j;
            for &kh in &cs.core_indices {
                let jkh = cs.orbs[kh].j;
                if !triangle(jp, ji, jkh) {
                    continue;
                }
                let v = h.ladders.oovv(pp_j, kh, ha, pp_p, pp_q) / pair_norm(kh, ha);
                if v == 0.0 {
                    continue;
                }
                let lo = ((jd - jkh).abs().round() as usize).max(jek_lo0);
                let hi = ((jd + jkh).round() as usize).min(jek_hi0);
                for jek in lo..=hi {
                    let jekf = jek as f64;
                    if triangle(ji, big_p, jekf) {
                        let ang = -phase(big_p + jkh + jh + jp + kf)
                            * phase(big_p + big_h - kf)
                            * phase(jh + jekf - kf)
                            * hk
                            * hat(big_h)
                            * hat(big_p)
                            * hat(jp)
                            * hat(jekf)
                            * wigner6j(jh, ji, big_h, big_p, kf, jekf)
                            * wigner6j(jkh, ji, jp, big_p, jd, jekf);
                        let ov = v * ang;
                        if ov != 0.0 {
                            let c_i = *col_map.entry((kh, jek)).or_insert_with(|| {
                                let i = col_list.len();
                                col_list.push((kh, jek));
                                i
                            });
                            o_entries.push((m_i, c_i, ov));
                        }
                    }
                }
            }
        }
        if o_entries.is_empty() {
            return out;
        }
        let mut x_mat = colmat::Mat::zeros(grp.row_list.len(), grp.mid_list.len());
        for (r_i, m_i, w) in grp.entries {
            x_mat[(r_i, m_i)] += w;
        }
        let mut o_mat = colmat::Mat::zeros(grp.mid_list.len(), col_list.len());
        for (m_i, c_i, ov) in o_entries {
            o_mat[(m_i, c_i)] += ov;
        }
        let res = crate::linalg::matmul(&x_mat, &o_mat);
        for (r_i, &(hh_p, hh_q)) in grp.row_list.iter().enumerate() {
            for (c_i, &(kh, jek)) in col_list.iter().enumerate() {
                let v = res[(r_i, c_i)];
                if v != 0.0 {
                    out.push(((hh_j, hh_p, hh_q, jek, pc_spec, kh), v));
                }
            }
        }
        out
    };

    #[cfg(not(target_arch = "wasm32"))]
    let iv_batches: Vec<Vec<(IKey, f64)>> =
        iv_grps.into_iter().collect::<Vec<_>>().into_par_iter().map(run_iv).collect();
    #[cfg(target_arch = "wasm32")]
    let iv_batches: Vec<Vec<(IKey, f64)>> = iv_grps.into_iter().map(run_iv).collect();
    for batch in iv_batches {
        for (key, v) in batch {
            *iv_tot.entry(key).or_insert(0.0) += v;
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    let io_batches: Vec<Vec<(IKey, f64)>> =
        io_grps.into_iter().collect::<Vec<_>>().into_par_iter().map(run_io).collect();
    #[cfg(target_arch = "wasm32")]
    let io_batches: Vec<Vec<(IKey, f64)>> = io_grps.into_iter().map(run_io).collect();
    for batch in io_batches {
        for (key, v) in batch {
            *io_tot.entry(key).or_insert(0.0) += v;
        }
    }
}

#[allow(clippy::type_complexity)]
fn build_k_pph_phh_for(
    h: &RadialHBar<'_>,
    ket: &EaSdtHamiltonian<'_>,
    jv: f64,
    r3: &[f64],
) -> (HashMap<(usize, usize, usize, usize), f64>, HashMap<(usize, usize, usize, usize), f64>) {
    let cs = h.cs;
    let j2_of = |orb: usize| (2.0 * cs.orbs[orb].j).round() as u8;
    let accum = |k_pph: &mut HashMap<(usize, usize, usize, usize), f64>,
                 k_phh: &mut HashMap<(usize, usize, usize, usize), f64>,
                 c9: &mut HashMap<u64, f64>,
                 row: usize,
                 st: &super::basis::Ea3p2hState| {
        let rv = r3[row];
        if rv == 0.0 {
            return;
        }
        let p_tr = &ket.t3_basis.particles[st.p_idx];
        let hp = ket.t3_basis.hole_pairs[st.h_idx];
        let big_pk = 0.5 * f64::from(p_tr.j2);
        let big_hk = hp.jh as f64;
        let h_legs = pair_legs(cs, hp.i, hp.j, hp.jh);
        let nh = pair_leg_count(hp.i, hp.j);
        let h_pk_hk = hat(big_pk) * hat(big_hk);
        for pp in &p_tr.peel {
            let jp = pp.j as f64;
            let jr = cs.orbs[pp.spectator].j;
            let jr2 = j2_of(pp.spectator);
            for &(l, hs, wh) in &h_legs[..nh] {
                let (jl, jhs) = (cs.orbs[l].j, cs.orbs[hs].j);
                let (jl2, jhs2) = (j2_of(l), j2_of(hs));
                let j0_lo = (jr - jhs).abs().round() as usize;
                let j0_hi = (jr + jhs).round() as usize;
                for &h_int in &cs.core_indices {
                    let jhi = cs.orbs[h_int].j;
                    if !(cs.orbs[pp.p].l + cs.orbs[pp.q].l + cs.orbs[l].l + cs.orbs[h_int].l)
                        .is_multiple_of(2)
                        || !triangle(jp, jl, jhi)
                    {
                        continue;
                    }
                    let g = h.ladders.oovv(pp.j, h_int, l, pp.p, pp.q) / pair_norm(h_int, l);
                    if g == 0.0 {
                        continue;
                    }
                    let jhi2 = j2_of(h_int);
                    let gk = phase(jp + jl - jhi + 1.0) * (hat(jp) / hat(jhi)) * g;
                    let base_w = rv * pp.weight * wh * h_pk_hk * hat(jhi) * gk;
                    for j0 in j0_lo..=j0_hi {
                        let j0f = j0 as f64;
                        if triangle(jhi, j0f, jv) {
                            let key = u64::from_ne_bytes([
                                pp.j as u8,
                                jr2,
                                p_tr.j2 as u8,
                                jl2,
                                jhs2,
                                hp.jh as u8,
                                jhi2,
                                j0 as u8,
                            ]);
                            let w9 = *c9.entry(key).or_insert_with(|| {
                                hat(j0f) * wigner9j(jp, jr, big_pk, jl, jhs, big_hk, jhi, j0f, jv)
                            });
                            *k_pph.entry((pp.spectator, hs, j0, h_int)).or_insert(0.0) +=
                                base_w * w9;
                        }
                    }
                }
            }
            for &e_int in &cs.virt_indices {
                let jei = cs.orbs[e_int].j;
                if !(cs.orbs[hp.i].l + cs.orbs[hp.j].l + cs.orbs[pp.spectator].l + cs.orbs[e_int].l)
                    .is_multiple_of(2)
                    || !triangle(jr, big_hk, jei)
                    || !triangle(jp, jei, jv)
                {
                    continue;
                }
                let g = h.ladders.oovv(hp.jh, hp.i, hp.j, e_int, pp.spectator)
                    / pair_norm(e_int, pp.spectator);
                if g == 0.0 {
                    continue;
                }
                let w6k = phase(jp + jr + big_hk + jv)
                    * hat(big_pk)
                    * hat(jei)
                    * wigner6j(jp, jr, big_pk, big_hk, jv, jei);
                *k_phh.entry((pp.p, pp.q, pp.j, e_int)).or_insert(0.0) +=
                    rv * pp.weight * w6k * (hat(big_hk) / hat(jei)) * g;
            }
        }
    };
    #[cfg(not(target_arch = "wasm32"))]
    {
        let (kp, kh, _) = ket
            .t3_basis
            .states
            .par_iter()
            .enumerate()
            .fold(
                || (HashMap::default(), HashMap::default(), HashMap::<u64, f64>::default()),
                |(mut kp, mut kh, mut c9), (row, st)| {
                    accum(&mut kp, &mut kh, &mut c9, row, st);
                    (kp, kh, c9)
                },
            )
            .reduce(
                || (HashMap::default(), HashMap::default(), HashMap::default()),
                |(mut kp1, mut kh1, c9), (kp2, kh2, _)| {
                    for (k, v) in kp2 {
                        *kp1.entry(k).or_insert(0.0) += v;
                    }
                    for (k, v) in kh2 {
                        *kh1.entry(k).or_insert(0.0) += v;
                    }
                    (kp1, kh1, c9)
                },
            );
        (kp, kh)
    }
    #[cfg(target_arch = "wasm32")]
    {
        let mut kp = HashMap::default();
        let mut kh = HashMap::default();
        let mut c9 = HashMap::default();
        for (row, st) in ket.t3_basis.states.iter().enumerate() {
            accum(&mut kp, &mut kh, &mut c9, row, st);
        }
        (kp, kh)
    }
}

#[allow(clippy::type_complexity)]
fn build_ket_t3_indices_for(
    cs: &CoulombSpace,
    ket: &EaSdtHamiltonian<'_>,
    jv: f64,
    r3: &[f64],
) -> (
    Vec<Vec<(usize, usize)>>,
    Vec<Vec<(usize, usize)>>,
    HashMap<(usize, usize, usize, usize), HashMap<(usize, usize), f64>>,
    HashMap<(usize, usize, usize, usize, usize), HashMap<(usize, usize, usize), f64>>,
) {
    let mut ket_by_h: Vec<Vec<(usize, usize)>> = vec![Vec::new(); ket.t3_basis.hole_pairs.len()];
    let mut ket_by_p: Vec<Vec<(usize, usize)>> = vec![Vec::new(); ket.t3_basis.particles.len()];
    let mut ket_vv_map: HashMap<(usize, usize, usize, usize), HashMap<(usize, usize), f64>> =
        HashMap::default();
    for (rk, st) in ket.t3_basis.states.iter().enumerate() {
        let rv = r3[rk];
        if rv == 0.0 {
            continue;
        }
        ket_by_h[st.h_idx].push((st.p_idx, rk));
        ket_by_p[st.p_idx].push((st.h_idx, rk));
        let p_k = &ket.t3_basis.particles[st.p_idx];
        let pk2 = p_k.j2 as usize;
        for pp in &p_k.peel {
            *ket_vv_map
                .entry((st.h_idx, pp.p, pp.q, pp.j))
                .or_default()
                .entry((pk2, pp.spectator))
                .or_insert(0.0) += rv * pp.weight;
        }
    }
    let j2_of = |orb: usize| (2.0 * cs.orbs[orb].j).round() as u8;
    let accum_ket_ph = |km: &mut HashMap<
        (usize, usize, usize, usize, usize),
        HashMap<(usize, usize, usize), f64>,
    >,
                        c9: &mut HashMap<u64, f64>,
                        rk: usize,
                        st: &super::basis::Ea3p2hState| {
        let rv = r3[rk];
        if rv == 0.0 {
            return;
        }
        let p_k = &ket.t3_basis.particles[st.p_idx];
        let hp_k = ket.t3_basis.hole_pairs[st.h_idx];
        let pk = 0.5 * f64::from(p_k.j2);
        let hk_j = hp_k.jh as f64;
        let h_legs = pair_legs(cs, hp_k.i, hp_k.j, hp_k.jh);
        let nh = pair_leg_count(hp_k.i, hp_k.j);
        for pp in &p_k.peel {
            let jp = pp.j as f64;
            let jrk = cs.orbs[pp.spectator].j;
            let jrk2 = j2_of(pp.spectator);
            let ph_p = phase(jp + jrk - pk) * hat(pk) * hat(hk_j);
            for &(hk1, hs, whk) in &h_legs[..nh] {
                let (jhk, jhs) = (cs.orbs[hk1].j, cs.orbs[hs].j);
                let (jhk2, jhs2) = (j2_of(hk1), j2_of(hs));
                let j0_2_lo = ((jp - jhs).abs() * 2.0).round() as usize;
                let j0_2_hi = ((jp + jhs) * 2.0).round() as usize;
                let rc_lo = (jrk - jhk).abs().round() as usize;
                let rc_hi = (jrk + jhk).round() as usize;
                let base_w = rv * pp.weight * whk * ph_p;
                for j0_2 in (j0_2_lo..=j0_2_hi).step_by(2) {
                    let j0 = 0.5 * j0_2 as f64;
                    let h_j0 = base_w * hat(j0);
                    for rc in rc_lo..=rc_hi {
                        if !triangle(j0, rc as f64, jv) {
                            continue;
                        }
                        let key = u64::from_ne_bytes([
                            jrk2,
                            pp.j as u8,
                            p_k.j2 as u8,
                            jhk2,
                            jhs2,
                            hp_k.jh as u8,
                            rc as u8,
                            j0_2 as u8,
                        ]);
                        let w9k = *c9.entry(key).or_insert_with(|| {
                            hat(rc as f64)
                                * wigner9j(jrk, jp, pk, jhk, jhs, hk_j, rc as f64, j0, jv)
                        });
                        if w9k != 0.0 {
                            *km.entry((pp.p, pp.q, pp.j, hs, j0_2))
                                .or_default()
                                .entry((rc, pp.spectator, hk1))
                                .or_insert(0.0) += h_j0 * w9k;
                        }
                    }
                }
            }
        }
    };
    #[cfg(not(target_arch = "wasm32"))]
    let ket_ph_map = ket
        .t3_basis
        .states
        .par_iter()
        .enumerate()
        .fold(
            || (HashMap::default(), HashMap::<u64, f64>::default()),
            |(mut km, mut c9), (rk, st)| {
                accum_ket_ph(&mut km, &mut c9, rk, st);
                (km, c9)
            },
        )
        .map(|(km, _)| km)
        .reduce(HashMap::default, |mut a, b| {
            for (k, inner_b) in b {
                let inner_a: &mut HashMap<(usize, usize, usize), f64> = a.entry(k).or_default();
                for (ik, v) in inner_b {
                    *inner_a.entry(ik).or_insert(0.0) += v;
                }
            }
            a
        });
    #[cfg(target_arch = "wasm32")]
    let ket_ph_map = {
        let mut km = HashMap::default();
        let mut c9 = HashMap::default();
        for (rk, st) in ket.t3_basis.states.iter().enumerate() {
            accum_ket_ph(&mut km, &mut c9, rk, st);
        }
        km
    };
    (ket_by_h, ket_by_p, ket_vv_map, ket_ph_map)
}

fn build_r2_ph_for(
    cs: &CoulombSpace,
    ket: &EaSdtHamiltonian<'_>,
    jv: f64,
    r2: &[f64],
) -> HashMap<(usize, usize, usize, usize), f64> {
    let mut r2_ph = HashMap::default();
    for (di, p) in ket.ea_sd.pairs.iter().enumerate() {
        let rv = r2[di];
        if rv == 0.0 {
            continue;
        }
        let jm = cs.orbs[p.i].j;
        let jp_r = p.jp as f64;
        let legs = pair_legs(cs, p.a, p.b, p.jp);
        let np = pair_leg_count(p.a, p.b);
        for &(r, e, wr) in &legs[..np] {
            let (jr, je) = (cs.orbs[r].j, cs.orbs[e].j);
            let lo = (je - jm).abs().max((jr - jv).abs()).round() as usize;
            let hi = (je + jm).min(jr + jv).round() as usize;
            for kk in lo..=hi {
                let c6 = phase(jr + je + jm + jv)
                    * hat(jp_r)
                    * hat(kk as f64)
                    * wigner6j(jr, je, jp_r, jm, jv, kk as f64);
                if c6 != 0.0 {
                    *r2_ph.entry((kk, r, e, p.i)).or_insert(0.0) += rv * wr * c6;
                }
            }
        }
    }
    r2_ph
}

#[allow(clippy::type_complexity)]
fn build_d_1p2p_and_1h_for(
    h: &RadialHBar<'_>,
    ket: &EaSdtHamiltonian<'_>,
    jv: f64,
    r2: &[f64],
    r2_ph: &HashMap<(usize, usize, usize, usize), f64>,
) -> (HashMap<(usize, usize, usize, usize), f64>, HashMap<(usize, usize, usize, usize), f64>) {
    let cs = h.cs;
    let mut m_p: HashMap<(usize, usize, usize, usize), f64> = HashMap::default();
    let mut m_h: HashMap<(usize, usize, usize, usize), f64> = HashMap::default();
    let mut grouped: HashMap<(usize, usize, usize), Vec<(usize, f64)>> = HashMap::default();
    for (&(kk, r, e, m), &rph) in r2_ph {
        if rph != 0.0 {
            grouped.entry((kk, e, m)).or_default().push((r, rph));
        }
    }
    for (&(kk, e, m), list) in &grouped {
        let (je, jm) = (cs.orbs[e].j, cs.orbs[m].j);
        let par_em = (cs.orbs[e].l + cs.orbs[m].l) % 2;
        for &a_out in &cs.virt_indices {
            let ja = cs.orbs[a_out].j;
            for &d in &cs.virt_indices {
                let jd = cs.orbs[d].j;
                if (cs.orbs[a_out].l + cs.orbs[d].l) % 2 != par_em || !triangle(ja, jd, kk as f64) {
                    continue;
                }
                let lo = (jm - ja).abs().max((je - jd).abs()).round() as usize;
                let hi = (jm + ja).min(je + jd).round() as usize;
                let pned = pair_norm(e, d);
                let mut vp = 0.0;
                for jv2 in lo..=hi {
                    if e == d && !jv2.is_multiple_of(2) {
                        continue;
                    }
                    let g = -phase(ja + jm - jv2 as f64) * g_ovvv(h, jv2, m, a_out, e, d) / pned;
                    if g != 0.0 {
                        vp += ((2 * jv2 + 1) as f64)
                            * wigner6j(ja, jm, jv2 as f64, je, jd, kk as f64)
                            * g;
                    }
                }
                if vp != 0.0 {
                    for &(r, rph) in list {
                        *m_p.entry((kk, r, a_out, d)).or_insert(0.0) += rph * vp;
                    }
                }
            }
        }
        for &s in &cs.core_indices {
            let js = cs.orbs[s].j;
            for &n in &cs.core_indices {
                let jn = cs.orbs[n].j;
                if (cs.orbs[s].l + cs.orbs[n].l) % 2 != par_em || !triangle(js, jn, kk as f64) {
                    continue;
                }
                let lo = (jn - jm).abs().max((je - js).abs()).round() as usize;
                let hi = (jn + jm).min(je + js).round() as usize;
                let pnnm = pair_norm(n, m);
                let mut vp = 0.0;
                for jv2 in lo..=hi {
                    if n == m && !jv2.is_multiple_of(2) {
                        continue;
                    }
                    let g = g_hhvo(h, jv2, n, m, e, s) / pnnm;
                    if g != 0.0 {
                        vp += ((2 * jv2 + 1) as f64)
                            * wigner6j(jn, jm, jv2 as f64, je, js, kk as f64)
                            * g;
                    }
                }
                if vp != 0.0 {
                    for &(r, rph) in list {
                        *m_h.entry((kk, r, s, n)).or_insert(0.0) += rph * vp;
                    }
                }
            }
        }
    }

    let mut d_1p2p = HashMap::default();
    let mut d_1h = HashMap::default();
    for (&(kk, r, a_out, d), &mv) in &m_p {
        let (jr, ja, jd) = (cs.orbs[r].j, cs.orbs[a_out].j, cs.orbs[d].j);
        let lo = (ja - jr).abs().max((jd - jv).abs()).round() as usize;
        let hi = (ja + jr).min(jd + jv).round() as usize;
        for jab in lo..=hi {
            if a_out == r && !jab.is_multiple_of(2) {
                continue;
            }
            let (lo_o, hi_o, sgn) = canon_pair(cs, a_out, r, jab);
            let c6 = -phase(2.0 * jr + 2.0 * ja + jd + jv - jab as f64)
                * hat(kk as f64)
                * hat(jab as f64)
                * hat(jv)
                * wigner6j(jr, ja, jab as f64, jd, jv, kk as f64);
            *d_1p2p.entry((jab, lo_o, hi_o, d)).or_insert(0.0) +=
                (sgn / pair_norm(a_out, r)) * c6 * mv;
        }
    }
    for (di, p) in ket.ea_sd.pairs.iter().enumerate() {
        let rv = r2[di];
        if rv == 0.0 {
            continue;
        }
        let js = cs.orbs[p.i].j;
        for &n in &cs.core_indices {
            let jn = cs.orbs[n].j;
            for &r in &cs.virt_indices {
                let g = g_ovvv(h, p.jp, n, r, p.a, p.b);
                if g == 0.0 {
                    continue;
                }
                let jr = cs.orbs[r].j;
                let lo = (jr - js).abs().max((jn - jv).abs()).round() as usize;
                let hi = (jr + js).min(jn + jv).round() as usize;
                for jrs in lo..=hi {
                    let c6 = -phase(jr + js + jrs as f64)
                        * hat(p.jp as f64)
                        * hat(jrs as f64)
                        * hat(jv)
                        * wigner6j(jn, jr, p.jp as f64, js, jv, jrs as f64);
                    *d_1h.entry((jrs, r, p.i, n)).or_insert(0.0) += rv * g * c6;
                }
            }
        }
    }
    for (&(kk, r, s, n), &mv) in &m_h {
        let (jr, js, jn) = (cs.orbs[r].j, cs.orbs[s].j, cs.orbs[n].j);
        let lo = (jr - js).abs().max((jn - jv).abs()).round() as usize;
        let hi = (jr + js).min(jn + jv).round() as usize;
        for jrs in lo..=hi {
            let c6 = phase(jr + js + jn + jv)
                * phase(js + jn - kk as f64)
                * hat(kk as f64)
                * hat(jrs as f64)
                * hat(jv)
                * wigner6j(jr, js, jrs as f64, jn, jv, kk as f64);
            *d_1h.entry((jrs, r, s, n)).or_insert(0.0) += c6 * mv;
        }
    }
    (d_1p2p, d_1h)
}

#[allow(clippy::type_complexity)]
fn build_kernels_r_for(
    h: &RadialHBar<'_>,
    ket: &EaSdtHamiltonian<'_>,
    ket_e2_idx: &HashMap<(usize, usize, usize, usize), usize>,
    jv: f64,
    r1: &[f64],
    r2: &[f64],
    r2_ph: &HashMap<(usize, usize, usize, usize), f64>,
) -> (
    HashMap<usize, f64>,
    HashMap<(usize, usize, usize, usize), f64>,
    HashMap<(usize, usize, usize, usize), f64>,
) {
    let cs = h.cs;
    let par_v = usize::from(ket.t3_basis.parity);
    let mut w_hole = HashMap::default();
    for &l in &cs.core_indices {
        if cs.orbs[l].kappa != ket.ea_sd.kappa {
            continue;
        }
        let mut acc = 0.0;
        for (ki, &v) in ket.ea_sd.singles.iter().enumerate() {
            acc += h.f(l, v) * r1[ki];
        }
        for (di, p) in ket.ea_sd.pairs.iter().enumerate() {
            let rv = r2[di];
            if rv == 0.0 {
                continue;
            }
            let g = h.ladders.oovv(p.jp, l, p.i, p.a, p.b) / pair_norm(l, p.i);
            if g != 0.0 {
                acc -=
                    rv * g * phase(p.jp as f64 + cs.orbs[p.i].j - jv) * hat(p.jp as f64) / hat(jv);
            }
        }
        if acc != 0.0 {
            w_hole.insert(l, acc);
        }
    }

    let mut w_hh = HashMap::default();
    let max_jh = (2.0 * cs.core_indices.iter().map(|&i| cs.orbs[i].j).fold(0.0_f64, f64::max))
        .round() as usize;
    for (ii, &ic) in cs.core_indices.iter().enumerate() {
        for &jc in &cs.core_indices[ii..] {
            for jhc in 0..=max_jh {
                if (ic == jc && !jhc.is_multiple_of(2))
                    || !triangle(cs.orbs[ic].j, cs.orbs[jc].j, jhc as f64)
                {
                    continue;
                }
                for &l_out in &cs.core_indices {
                    let mut s = 0.0;
                    for (ki, &v) in ket.ea_sd.singles.iter().enumerate() {
                        s += g_hhvo(h, jhc, ic, jc, v, l_out) * r1[ki];
                    }
                    s *= hat(jhc as f64);
                    for (ia, &a) in cs.virt_indices.iter().enumerate() {
                        for &b in &cs.virt_indices[ia..] {
                            let Some(&di) = ket_e2_idx.get(&(l_out, a, b, jhc)) else {
                                continue;
                            };
                            let rv = r2[di];
                            if rv == 0.0 {
                                continue;
                            }
                            let g = h.ladders.oovv(jhc, ic, jc, a, b);
                            if g != 0.0 {
                                s += rv * g * phase(jhc as f64 - cs.orbs[l_out].j - jv) * hat(jv);
                            }
                        }
                    }
                    if s != 0.0 {
                        w_hh.insert((jhc, ic, jc, l_out), s);
                    }
                }
            }
        }
    }

    let mut m_ph: HashMap<(usize, usize, usize, usize), f64> = HashMap::default();
    let max_kph = (2.0
        * cs.virt_indices
            .iter()
            .map(|&v| cs.orbs[v].j)
            .chain(cs.core_indices.iter().map(|&v| cs.orbs[v].j))
            .fold(0.0_f64, f64::max))
    .round() as usize;
    for kph in 0..=max_kph {
        let kphf = kph as f64;
        for &d_out in &cs.virt_indices {
            let jd = cs.orbs[d_out].j;
            if !triangle(kphf, jv, jd) {
                continue;
            }
            for &pc in &cs.virt_indices {
                let jpc = cs.orbs[pc].j;
                for &ha in &cs.core_indices {
                    let jha = cs.orbs[ha].j;
                    if !triangle(jpc, jha, kphf)
                        || !(cs.orbs[pc].l + cs.orbs[ha].l + cs.orbs[d_out].l + par_v)
                            .is_multiple_of(2)
                    {
                        continue;
                    }
                    let mut acc = 0.0;
                    for (ki, &v) in ket.ea_sd.singles.iter().enumerate() {
                        let rv = r1[ki];
                        if rv == 0.0 {
                            continue;
                        }
                        let lo = (jpc - jv).abs().max((jha - jd).abs()).round() as usize;
                        let hi = (jpc + jv).min(jha + jd).round() as usize;
                        let pnpv = pair_norm(pc, v);
                        for jpv in lo..=hi {
                            if pc == v && !jpv.is_multiple_of(2) {
                                continue;
                            }
                            let g = g_ovvv(h, jpv, ha, d_out, pc, v) / pnpv;
                            if g != 0.0 {
                                acc += rv
                                    * g
                                    * phase(jha + jd + jpv as f64)
                                    * ((2 * jpv + 1) as f64)
                                    * hat(kphf)
                                    * wigner6j(jpc, jv, jpv as f64, jd, jha, kphf);
                            }
                        }
                    }
                    if acc != 0.0 {
                        *m_ph.entry((kph, d_out, pc, ha)).or_insert(0.0) += acc;
                    }
                }
            }
        }
    }
    let mut r2_ph_grouped: HashMap<(usize, usize, usize), Vec<(usize, f64)>> = HashMap::default();
    for (&(kph, a, d, i_r), &rval) in r2_ph {
        if rval != 0.0 {
            r2_ph_grouped.entry((kph, d, i_r)).or_default().push((a, rval));
        }
    }
    for (&(kph, d, i_r), list) in &r2_ph_grouped {
        let kphf = kph as f64;
        let (ji, jd) = (cs.orbs[i_r].j, cs.orbs[d].j);
        let par_id = (cs.orbs[i_r].l + cs.orbs[d].l) % 2;
        for &l in &cs.core_indices {
            let jl = cs.orbs[l].j;
            let pnil = pair_norm(i_r, l);
            for &c in &cs.virt_indices {
                let jc = cs.orbs[c].j;
                if (cs.orbs[l].l + cs.orbs[c].l) % 2 != par_id || !triangle(jl, jc, kphf) {
                    continue;
                }
                let lo = (ji - jl).abs().max((jc - jd).abs()).round() as usize;
                let hi = (ji + jl).min(jc + jd).round() as usize;
                let pncd = pair_norm(c, d);
                let mut vp = 0.0;
                for jv2 in lo..=hi {
                    if (i_r == l || c == d) && !jv2.is_multiple_of(2) {
                        continue;
                    }
                    let g = h.ladders.oovv(jv2, i_r, l, c, d) / (pnil * pncd);
                    if g != 0.0 {
                        vp += ((2 * jv2 + 1) as f64)
                            * (-phase(ji + jd + kphf))
                            * wigner6j(ji, jl, jv2 as f64, jc, jd, kphf)
                            * g;
                    }
                }
                if vp != 0.0 {
                    for &(a, rval) in list {
                        let ja = cs.orbs[a].j;
                        *m_ph.entry((kph, a, c, l)).or_insert(0.0) +=
                            rval * vp * phase(ja + jv + kphf) * hat(jv);
                    }
                }
            }
        }
    }
    (w_hole, w_hh, m_ph)
}

/// Precomputed field-only (`X`-dependent, state-independent) intermediates shared across
/// all `EA-EOM-CCSDT` states evaluated against one `EaSdtCoreFieldResponse`.
pub(in crate::dcb::cc) struct CoreFieldPrecomp {
    x_rows: CoreFieldRows,
    x2_ph: HashMap<PhKey, f64>,
    df_ov: HashMap<(usize, usize), f64>,
    df_1b: (HashMap<(usize, usize), f64>, HashMap<(usize, usize), f64>),
    dw_oooo: HashMap<DwOoKey, f64>,
    dw_ph: HashMap<DwPhKey, f64>,
    x_pph: HashMap<(usize, usize, usize, usize, usize, usize), f64>,
    x_phh: HashMap<(usize, usize, usize, usize, usize, usize), f64>,
    iv_tot_flat: Vec<f64>,
    io_tot_flat: Vec<f64>,
    a12_x2: Vec<f64>,
    a_sd_x3: Vec<f64>,
}

impl CoreFieldPrecomp {
    pub(in crate::dcb::cc) fn new(
        core: &SdtSector<'_>,
        x: &[f64],
        plan: Option<&SdtSectorPlan>,
    ) -> Self {
        let h = core.hbar();
        let cs = h.cs;
        let n_orbs = cs.orbs.len();
        let nv = cs.virt_indices.len();
        let nc = cs.core_indices.len();
        let active = core.active();
        let n_s = core.sd.basis.singles.len();
        let n_sd = core.sd_dim();
        let (x_sd, x3) = x.split_at(n_sd);
        let (x1, x2) = x_sd.split_at(n_s);

        let keep_v_opt = (!active.is_full_virt).then(|| {
            let mut m = vec![false; n_orbs];
            for &o in &active.active_virt_ids {
                m[o] = true;
            }
            m
        });
        let keep_c_opt = (!active.is_full_core).then(|| {
            let mut m = vec![false; n_orbs];
            for &o in &active.active_core_ids {
                m[o] = true;
            }
            m
        });
        let kv = keep_v_opt.as_deref();
        let kc = keep_c_opt.as_deref();

        // External active masks for `iv_tot_flat` / `io_tot_flat` (internal `d`/`l` unfiltered).
        let layout = core.i_flat_layout();
        let keep_ab_opt = kv.map(|kv| {
            let mut m = vec![false; layout.ab_list.len()];
            for (id, &(_, a, b)) in layout.ab_list.iter().enumerate() {
                if kv[a] && kv[b] {
                    m[id] = true;
                }
            }
            m
        });
        let keep_ij_opt = kc.map(|kc| {
            let mut m = vec![false; layout.ij_list.len()];
            for (id, &(_, i, j)) in layout.ij_list.iter().enumerate() {
                if kc[i] && kc[j] {
                    m[id] = true;
                }
            }
            m
        });
        let keep_k_opt = kc.map(|kc| {
            let mut m = vec![false; nc];
            for (p, &o) in cs.core_indices.iter().enumerate() {
                if kc[o] {
                    m[p] = true;
                }
            }
            m
        });
        let keep_c_pos_opt = kv.map(|kv| {
            let mut m = vec![false; nv];
            for (p, &o) in cs.virt_indices.iter().enumerate() {
                if kv[o] {
                    m[p] = true;
                }
            }
            m
        });
        let kab = keep_ab_opt.as_deref();
        let kij = keep_ij_opt.as_deref();
        let kk = keep_k_opt.as_deref();
        let kcp = keep_c_pos_opt.as_deref();

        let x_rows = CoreFieldRows::new(&core.sd, x_sd);
        let x2_ph = core.build_x2_ph(x2);
        let build_left = || {
            let df_ov = core.build_df_ov(x1);
            let df_1b = core.build_df_1b_filtered(x1, x2, kv, kc);
            let dw_oooo = core.build_dw_oooo(x1, x2);
            let x_pp = build_x_pph_phh_for_orb_filtered(core, x2, None, None, kv, kc);
            (df_ov, df_1b, dw_oooo, x_pp)
        };
        let build_right = || {
            let dw_ph = core.build_dw_ph_filtered(x1, &x2_ph, kv, kc);
            let (mut iv_tot_flat, mut io_tot_flat) =
                core.build_i_intermediates_x2_flat_filtered(x2, &x2_ph, kab, kk, kij, kcp);
            for v in &mut io_tot_flat {
                *v = -*v;
            }
            add_iv_io_f_flat_filtered(
                core,
                x2,
                &mut iv_tot_flat,
                &mut io_tot_flat,
                kab,
                kk,
                kij,
                kcp,
            );
            let a_sd_x3 = if !core.t3_basis.is_empty() {
                add_n_m_x3_flat_filtered(
                    core,
                    x3,
                    &mut iv_tot_flat,
                    &mut io_tot_flat,
                    kab,
                    kk,
                    kij,
                    kcp,
                );
                core.apply_sd_from_3_opt_plan(plan, x3)
            } else {
                Vec::new()
            };
            let a12_x2 = core.sd.apply_1_from_2(x2);
            (dw_ph, iv_tot_flat, io_tot_flat, a_sd_x3, a12_x2)
        };
        #[cfg(not(target_arch = "wasm32"))]
        let (
            (df_ov, df_1b, dw_oooo, (x_pph, x_phh)),
            (dw_ph, iv_tot_flat, io_tot_flat, a_sd_x3, a12_x2),
        ) = rayon::join(build_left, build_right);
        #[cfg(target_arch = "wasm32")]
        let (
            (df_ov, df_1b, dw_oooo, (x_pph, x_phh)),
            (dw_ph, iv_tot_flat, io_tot_flat, a_sd_x3, a12_x2),
        ) = (build_left(), build_right());
        Self {
            x_rows,
            x2_ph,
            df_ov,
            df_1b,
            dw_oooo,
            dw_ph,
            x_pph,
            x_phh,
            iv_tot_flat,
            io_tot_flat,
            a12_x2,
            a_sd_x3,
        }
    }
}

/// Forward core-field response `A x = -Obar |0>` reusable across many `EA-EOM-CCSDT` states.
#[allow(dead_code)]
pub(in crate::dcb::cc) struct EaSdtCoreFieldResponse {
    rank: usize,
    x: Vec<f64>,
    pre: CoreFieldPrecomp,
}

#[allow(dead_code)]
impl EaSdtCoreFieldResponse {
    pub(in crate::dcb::cc) fn new(
        scalar_sd: &Sector<'_>,
        sector: &SdtSector<'_>,
        reduced: &[f64],
    ) -> Result<Self> {
        Self::new_with_plan_and_subspace(scalar_sd, sector, reduced, None, None)
    }

    pub(in crate::dcb::cc) fn new_with_plan(
        scalar_sd: &Sector<'_>,
        sector: &SdtSector<'_>,
        reduced: &[f64],
        plan: Option<&SdtSectorPlan>,
    ) -> Result<Self> {
        Self::new_with_plan_and_subspace(scalar_sd, sector, reduced, plan, None)
    }

    pub(in crate::dcb::cc) fn new_with_plan_and_subspace(
        scalar_sd: &Sector<'_>,
        sector: &SdtSector<'_>,
        reduced: &[f64],
        plan: Option<&SdtSectorPlan>,
        subspace: Option<&mut solver::ShiftedSubspace>,
    ) -> Result<Self> {
        let drive = core_drive_sdt(scalar_sd, sector, reduced);
        let rhs: Vec<f64> = drive.iter().map(|v| -v).collect();
        let owned_plan;
        let plan_ref = match plan {
            Some(p) => Some(p),
            None if !sector.t3_basis.is_empty() => {
                owned_plan = sector.build_plan();
                Some(&owned_plan)
            }
            None => None,
        };
        let x = sector
            .shifted_solve_with_plan_subspace_tol(&rhs, 0.0, false, plan_ref, subspace, 1e-11)?;
        ensure!(x.iter().all(|v| v.is_finite()), "nonfinite EA-CCSDT core-field response");
        let t_pre = super::sdt_prof().then(std::time::Instant::now);
        let pre = CoreFieldPrecomp::new(sector, &x, plan_ref);
        if let Some(tp) = t_pre {
            eprintln!(
                "[sdt-prof] precomp k={} par={} ms={:.1}",
                sector.k,
                sector.parity,
                tp.elapsed().as_secs_f64() * 1e3
            );
        }
        Ok(Self { rank: sector.k, x, pre })
    }

    #[cfg(test)]
    pub(in crate::dcb::cc) fn evaluate_with_gradient(
        &self,
        state: &EaSdtHamiltonian<'_>,
        root: &EaSdtRoot,
        reduced: &[f64],
        gradient: &[f64],
    ) -> Result<(f64, f64)> {
        state.check_root(root)?;
        let fixed = EaSdtTensor::moment_direct(
            state,
            state,
            &state.core_t3_basis,
            &state.t3,
            self.rank,
            reduced,
            &root.left,
            &root.right,
        )?;
        let jv = j_from_kappa(state.ea_sd.kappa);
        let factor = component_ea(self.rank, jv, jv);
        ensure!(factor != 0.0, "symmetry-forbidden diagonal EA-CCSDT moment");
        Ok((fixed, fixed + solver::dot(gradient, &self.x) / factor))
    }

    pub(in crate::dcb::cc) fn response(&self) -> &[f64] {
        &self.x
    }

    pub(in crate::dcb::cc) fn evaluate_with_drive(
        &self,
        state: &EaSdtHamiltonian<'_>,
        root: &EaSdtRoot,
        reduced: &[f64],
        deriv: &SdtStateCoreDerivative<'_, '_>,
    ) -> Result<(f64, f64)> {
        self.evaluate_with_drive_cached(state, root, reduced, deriv, None)
    }

    pub(in crate::dcb::cc) fn evaluate_with_drive_cached(
        &self,
        state: &EaSdtHamiltonian<'_>,
        root: &EaSdtRoot,
        reduced: &[f64],
        deriv: &SdtStateCoreDerivative<'_, '_>,
        ket_cache: Option<&EaKetDriveCache>,
    ) -> Result<(f64, f64)> {
        state.check_root(root)?;
        let fixed = EaSdtTensor::moment_direct(
            state,
            state,
            &state.core_t3_basis,
            &state.t3,
            self.rank,
            reduced,
            &root.left,
            &root.right,
        )?;
        let jv = j_from_kappa(state.ea_sd.kappa);
        let factor = component_ea(self.rank, jv, jv);
        ensure!(factor != 0.0, "symmetry-forbidden diagonal EA-CCSDT moment");
        let drive = deriv.apply_drive_with_precomp_and_plan(
            &self.x,
            &root.right,
            Some(&self.pre),
            None,
            ket_cache,
        );
        Ok((fixed, fixed + solver::dot(&root.left, &drive) / factor))
    }
}

/// Shared `Sync` cache of inactive `3p2h` complements keyed by EA channel `kappa`.
pub(in crate::dcb::cc) type EaInactCache = Arc<std::sync::Mutex<FastMap<i32, Arc<InactiveEa3p2h>>>>;

/// Bounds peak scratch memory across Rayon fold partitions when accumulating dense intermediates.
fn fold_bounded_scratch(
    len: usize,
    nz_by_p: &[Vec<(usize, f64)>],
    eval: impl Fn(Vec<f64>, (usize, &Vec<(usize, f64)>)) -> Vec<f64> + Sync,
) -> Vec<f64> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        const MAX_TERM3_SCRATCH_BYTES: usize = 32 * 1024 * 1024;
        let active: Vec<(usize, &Vec<(usize, f64)>)> =
            nz_by_p.iter().enumerate().filter(|(_, nz)| !nz.is_empty()).collect();
        let buf_bytes = len.saturating_mul(std::mem::size_of::<f64>());
        let max_parts = MAX_TERM3_SCRATCH_BYTES
            .checked_div(buf_bytes)
            .unwrap_or(1)
            .min(rayon::current_num_threads())
            .min(active.len());
        if max_parts <= 1 {
            return active.into_iter().fold(vec![0.0_f64; len], eval);
        }
        let chunk_size = active.len().div_ceil(max_parts);
        let mut partials: Vec<Vec<f64>> = active
            .par_chunks(chunk_size)
            .map(|ch| ch.iter().fold(vec![0.0_f64; len], |acc, &item| eval(acc, item)))
            .collect();
        let mut total = partials.pop().unwrap_or_else(|| vec![0.0_f64; len]);
        for part in partials {
            for (u, v) in total.iter_mut().zip(part) {
                *u += v;
            }
        }
        total
    }
    #[cfg(target_arch = "wasm32")]
    {
        nz_by_p.iter().enumerate().fold(vec![0.0_f64; len], eval)
    }
}

/// Core contribution to an on-shell `EA-EOM-CCSDT` transition (`v -> w`).
pub(in crate::dcb::cc) struct EaSdtTransitionResponse<'s, 'a> {
    sector: &'s SdtSector<'a>,
    drive: Vec<f64>,
    vertices: Arc<EaHRows>,
    inact_cache: EaInactCache,
}

impl<'s, 'a> EaSdtTransitionResponse<'s, 'a> {
    #[cfg(test)]
    pub(in crate::dcb::cc) fn new(
        scalar_sd: &Sector<'a>,
        sector: &'s SdtSector<'a>,
        reduced: &[f64],
        vertices: Arc<EaHRows>,
    ) -> Self {
        Self::new_with_cache(
            scalar_sd,
            sector,
            reduced,
            vertices,
            Arc::new(std::sync::Mutex::new(FastMap::default())),
        )
    }

    pub(in crate::dcb::cc) fn new_with_cache(
        scalar_sd: &Sector<'a>,
        sector: &'s SdtSector<'a>,
        reduced: &[f64],
        vertices: Arc<EaHRows>,
        inact_cache: EaInactCache,
    ) -> Self {
        Self { sector, drive: core_drive_sdt(scalar_sd, sector, reduced), vertices, inact_cache }
    }

    pub(in crate::dcb::cc) fn build_sector_plan(&self) -> Option<SdtSectorPlan> {
        (!self.sector.t3_basis.is_empty()).then(|| self.sector.build_plan())
    }

    pub(in crate::dcb::cc) fn drive(&self) -> &[f64] {
        &self.drive
    }

    /// Evaluates `-⟨grad | (A - (E_w - E_v))^{-1} Obar |0>⟩ / factor` matching `ea.rs`.
    #[cfg(test)]
    pub(in crate::dcb::cc) fn correction(
        &self,
        bra: &EaSdtHamiltonian<'a>,
        w: &EaSdtRoot,
        ket: &EaSdtHamiltonian<'a>,
        v: &EaSdtRoot,
    ) -> Result<f64> {
        self.correction_with_plan(bra, w, ket, v, None)
    }

    #[cfg(test)]
    pub(in crate::dcb::cc) fn correction_with_plan(
        &self,
        bra: &EaSdtHamiltonian<'a>,
        w: &EaSdtRoot,
        ket: &EaSdtHamiltonian<'a>,
        v: &EaSdtRoot,
        plan: Option<&SdtSectorPlan>,
    ) -> Result<f64> {
        self.correction_with_plan_and_subspace(bra, w, ket, v, plan, None, None)
    }

    pub(in crate::dcb::cc) fn correction_with_plan_and_subspace(
        &self,
        bra: &EaSdtHamiltonian<'a>,
        w: &EaSdtRoot,
        ket: &EaSdtHamiltonian<'a>,
        v: &EaSdtRoot,
        plan: Option<&SdtSectorPlan>,
        subspace: Option<&mut solver::ShiftedSubspace>,
        ket_cache: Option<&EaKetDriveCache>,
    ) -> Result<f64> {
        bra.check_root(w)?;
        ket.check_root(v)?;
        let factor = component_ea(
            self.sector.k,
            j_from_kappa(bra.ea_sd.kappa),
            j_from_kappa(ket.ea_sd.kappa),
        );
        ensure!(factor != 0.0, "forbidden longitudinal EA-CCSDT transition");
        let response = self.sector.shifted_solve_with_plan_subspace_tol(
            &self.drive,
            w.energy - v.energy,
            false,
            plan,
            subspace,
            1e-11,
        )?;
        let inact_q3 = if bra.t3_basis.is_empty() {
            Arc::new(InactiveEa3p2h::empty())
        } else {
            let mut cache = self.inact_cache.lock().unwrap_or_else(|e| e.into_inner());
            Arc::clone(cache.entry(bra.ea_sd.kappa).or_insert_with(|| {
                Arc::new(InactiveEa3p2h::new(
                    self.sector.hbar().cs,
                    self.sector.active(),
                    &bra.t3_basis,
                    bra.t3_basis.jv,
                ))
            }))
        };
        let drive = SdtStateCoreDerivative::new_with_inact_q3(
            bra,
            self.sector,
            ket,
            self.vertices.clone(),
            inact_q3,
        )
        .apply_drive_with_precomp_and_plan(&response, &v.right, None, plan, ket_cache);
        Ok(-solver::dot(&w.left, &drive) / factor)
    }
}

impl<'a> EaSdtHamiltonian<'a> {
    /// Batch-evaluate relaxed diagonal Hellmann-Feynman moments across multiple
    /// `EA-EOM-CCSDT` states and multiple even-parity rank-1 and rank-2 operators,
    /// sharing one `SdtSector` + `SdtSectorPlan` + Krylov subspace per rank, one `EaHRows`
    /// contraction cache, one `EaKetDriveCache` per state, and deduplicated `InactiveEa3p2h`
    /// complements per `kappa`.
    ///
    /// Returns `(rank1_relaxed, rank2_relaxed)` indexed as `[op_idx][state_idx]`.
    /// Symmetry-forbidden state/rank pairs evaluate to `0.0`.
    pub fn relaxed_moments_batch(
        &self,
        states: &[(&EaSdtHamiltonian<'a>, &EaSdtRoot)],
        rank1_ops: &[&[f64]],
        rank2_ops: &[&[f64]],
    ) -> Result<crate::dcb::cc::ea::RelaxedMomentBatch> {
        let cs = self.ea_sd.hbar.cs;
        let n = cs.orbs.len();
        for &(st, root) in states {
            ensure!(
                st.ea_sd.hbar.key == self.ea_sd.hbar.key
                    && (Arc::ptr_eq(&st.t3, &self.t3) || *st.t3 == *self.t3)
                    && st.active.active_core_ids == self.active.active_core_ids
                    && st.active.active_virt_ids == self.active.active_virt_ids,
                "mismatched EA-CCSDT Hamiltonian core reference"
            );
            st.check_root(root)?;
        }
        let validate_op = |rank: usize, reduced: &[f64]| -> Result<()> {
            ensure!(
                reduced.len() == n * n
                    && reduced.iter().enumerate().all(|(i, &v)| {
                        v.is_finite()
                            && (v == 0.0 || (cs.orbs[i / n].l + cs.orbs[i % n].l).is_multiple_of(2))
                    }),
                "invalid even-parity reduced operator for rank {rank}"
            );
            Ok(())
        };
        for &op in rank1_ops {
            validate_op(1, op)?;
        }
        for &op in rank2_ops {
            validate_op(2, op)?;
        }
        let mut out1 = vec![vec![0.0; states.len()]; rank1_ops.len()];
        let mut out2 = vec![vec![0.0; states.len()]; rank2_ops.len()];
        if states.is_empty() || (rank1_ops.is_empty() && rank2_ops.is_empty()) {
            return Ok((out1, out2));
        }
        let need_k1 = !rank1_ops.is_empty()
            && states.iter().any(|(st, _)| {
                let jv = j_from_kappa(st.ea_sd.kappa);
                component_ea(1, jv, jv) != 0.0
            });
        let need_k2 = !rank2_ops.is_empty()
            && states.iter().any(|(st, _)| {
                let jv = j_from_kappa(st.ea_sd.kappa);
                component_ea(2, jv, jv) != 0.0
            });
        if !need_k1 && !need_k2 {
            return Ok((out1, out2));
        }
        self.ea_sd.prepare_virtual_matrices();
        let even = SdtSector::from_shared_hbar3(
            self.ea_sd.hbar.clone(),
            self.h3.clone(),
            self.active.clone(),
            self.core_t3_basis.clone(),
            self.t3.clone(),
            self.t3_v.clone(),
            0,
            0,
        )?;
        let vertices = Arc::new(EaHRows::new(&self.ea_sd.hbar));
        let ket_caches: Vec<EaKetDriveCache> =
            states.iter().map(|&(st, root)| EaKetDriveCache::new(&even, st, &root.right)).collect();
        let mut inact_by_kap: FastMap<i32, Arc<InactiveEa3p2h>> = FastMap::default();
        let inact_q3: Vec<Arc<InactiveEa3p2h>> = states
            .iter()
            .map(|&(st, _)| {
                Arc::clone(inact_by_kap.entry(st.ea_sd.kappa).or_insert_with(|| {
                    if st.t3_basis.is_empty() {
                        Arc::new(InactiveEa3p2h::empty())
                    } else {
                        Arc::new(InactiveEa3p2h::new(
                            cs,
                            &self.active,
                            &st.t3_basis,
                            st.t3_basis.jv,
                        ))
                    }
                }))
            })
            .collect();

        let eval_rank = |rank: usize, ops: &[&[f64]], out: &mut [Vec<f64>]| -> Result<()> {
            let sector = even.with_symmetry(rank, 0)?;
            let plan = (!sector.t3_basis.is_empty()).then(|| sector.build_plan());
            let derivs: Vec<Option<SdtStateCoreDerivative<'_, 'a>>> = states
                .iter()
                .enumerate()
                .map(|(si, &(st, _))| {
                    let jv = j_from_kappa(st.ea_sd.kappa);
                    (component_ea(rank, jv, jv) != 0.0).then(|| {
                        SdtStateCoreDerivative::new_with_inact_q3(
                            st,
                            &sector,
                            st,
                            vertices.clone(),
                            Arc::clone(&inact_q3[si]),
                        )
                    })
                })
                .collect();
            let vec_bytes = sector.dimension().saturating_mul(std::mem::size_of::<f64>());
            let max_basis = (64_000_000 / (2 * vec_bytes.max(1))).clamp(4, 24);
            let mut subspace = solver::ShiftedSubspace::new(max_basis);
            for (oi, &op) in ops.iter().enumerate() {
                let resp = EaSdtCoreFieldResponse::new_with_plan_and_subspace(
                    &even.sd,
                    &sector,
                    op,
                    plan.as_ref(),
                    Some(&mut subspace),
                )?;
                for (si, &(st, root)) in states.iter().enumerate() {
                    if let Some(deriv) = derivs[si].as_ref() {
                        let (_, relaxed) = resp.evaluate_with_drive_cached(
                            st,
                            root,
                            op,
                            deriv,
                            Some(&ket_caches[si]),
                        )?;
                        out[oi][si] = relaxed;
                    }
                }
            }
            Ok(())
        };
        if need_k1 {
            eval_rank(1, rank1_ops, &mut out1)?;
        }
        if need_k2 {
            eval_rank(2, rank2_ops, &mut out2)?;
        }
        Ok((out1, out2))
    }
}
