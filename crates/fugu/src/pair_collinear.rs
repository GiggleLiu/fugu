//! Unified collinear `(E_z, B_z)` dense multi-multipole pair-interaction solver
//! shared across even divalent atoms (`DivalentAtom`) and nuclear-spin hyperfine
//! divalent isotopes (`HyperfineMqdtAtom`).

use std::collections::{BTreeMap, HashMap};

use anyhow::{ensure, Result};
use colmat::{Mat, Scale};

use crate::angular::{multipole_angular_weight, wigner3j};
use crate::constants::{
    l_letter, A0_UM, C3_AU_TO_GHZ_UM3, C5_AU_TO_GHZ_UM5, C6_AU_TO_GHZ_UM6, C8_AU_TO_GHZ_UM8,
    HA_TO_MHZ,
};
use crate::pair::{
    DressedPairState, ForsterChannel, PairCurvePoint, PairInteractionResult, PairSpectrumPoint,
};
use crate::par::*;
use crate::{AtomData, DivalentAtom, Method, StateSpec};

/// Reject a target outside the single-atom Rydberg basis used by the pair solvers.
///
/// Callers taking the field-free one-electron Casimir–Polder path bypass this check.
pub fn require_rydberg_pair_state(data: &AtomData, state: &StateSpec) -> Result<()> {
    // An effective-n label is resolved directly in the FJ Rydberg ladder.
    if state.nu_target.is_some() {
        return Ok(());
    }
    // The divalent ionization limit leaves one active electron on the ion.
    let core_charge = data.z_net.max(1) + u32::from(!data.is_one_valence());
    let n_base = state.l
        + 1
        + crate::constants::core_shells_by_l_znet(data.atomic_number(), core_charge, state.l);
    let is_ground = state.l == 0
        && state.n == n_base
        && (data.is_one_valence() || (state.s == 0.0 && state.j == 0.0));
    let outside_domain = if is_ground || state.n < n_base {
        true
    } else if data.is_one_valence() {
        let series = format!("{}{}/2", l_letter(state.l), (2.0 * state.j).round() as i32);
        data.n_min_for_series(&series).is_some_and(|n_min| state.n < n_min)
            || data
                .quantum_defects
                .as_ref()
                .is_some_and(|qd| qd.low_n_anchors.contains_key(&format!("{}{series}", state.n)))
    } else {
        let lsj = StateSpec { f: None, ..state.clone() };
        // A solved coupled ladder can take precedence over a catalog entry.
        data.mqdt
            .as_ref()
            .is_some_and(|mqdt| mqdt.low_n_levels_cm.contains_key(&lsj.display_label()))
            && DivalentAtom::new(data.clone())?
                .level(state.n, state.l, state.s.round() as usize, state.j)?
                .methods
                .contains(&Method::StoredCatalog)
    };
    ensure!(
        !outside_domain,
        "pair interaction not available for {} {}. This state is outside the Rydberg model domain, \
         and there is no applicable imaginary-frequency polarizability method for this pair.",
        data.species,
        state.display_label()
    );
    Ok(())
}

/// One bare single-atom basis state (`|u, j_or_f>`).
pub(crate) struct CollinearBareLevel<'a> {
    pub energy_methods: &'a [Method],
    pub energy_au: f64,
    pub l: usize,
    /// Total angular momentum (`J` for spin-free divalent, `F` for hyperfine `FJ`).
    pub j_or_f: f64,
    /// `2 * j_or_f` rounded to integer.
    pub j2: i32,
    pub open_channel_fraction: f64,
    pub label: String,
}

/// One collinear `m2 = 2 * m` single-atom block after optional `(E_z, B_z)` prediagonalization.
pub(crate) struct CollinearDressedBlock {
    pub m2: i32,
    pub m_val: f64,
    pub blk: Vec<usize>,
    /// Empty (`0x0`) when `has_fields == false`; otherwise `nb x nb` eigenvector matrix.
    pub evecs: Mat<f64>,
}

/// One dressed single-atom eigenstate inside a [`CollinearDressedBlock`].
#[derive(Clone)]
pub(crate) struct CollinearDressedSingle {
    pub energy_au: f64,
    pub m2: i32,
    pub dom_bare: usize,
    pub open_frac: f64,
    pub blk_idx: usize,
    pub local_idx: usize,
}

/// Output of single-atom collinear `(E_z, B_z)` block prediagonalization.
pub(crate) struct CollinearDressedSpace {
    pub dressed: Vec<CollinearDressedSingle>,
    pub blocks: Vec<CollinearDressedBlock>,
    pub target_a_dressed: usize,
    pub target_b_dressed: usize,
}

/// Complete species-agnostic input to [`solve_collinear_pair`].
pub(crate) struct CollinearPairInput<'a> {
    pub species: &'a str,
    pub bare_levels: &'a [CollinearBareLevel<'a>],
    pub bare_a_idx: usize,
    pub bare_b_idx: usize,
    pub target_a_label: String,
    pub target_b_label: String,
    pub m_a: f64,
    pub m_b: f64,
    pub m_half_int: bool,
    pub same_target: bool,
    pub has_fields: bool,
    pub d1_red: &'a [f64],
    pub d2_red: &'a [f64],
    pub dressed_space: &'a CollinearDressedSpace,
    pub r2_a_a02: f64,
    pub r2_b_a02: f64,
    pub theta_deg: f64,
    pub e_field_v_cm: f64,
    pub b_field_gauss: f64,
    pub multipole_order: usize,
    pub max_basis: usize,
    pub pair_window_ghz: f64,
    pub tier_b_frac: f64,
    pub r_min_um: f64,
    pub r_max_um: f64,
    pub steps: usize,
    pub omega_mhz: f64,
}

/// Prediagonalize bare single-atom states per active `m2 = 2 * m` block under collinear `(E_z, B_z)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prediagonalize_m2_blocks<F>(
    bare_levels: &[CollinearBareLevel<'_>],
    active_m2: &[i32],
    bare_a_idx: usize,
    bare_b_idx: usize,
    m_a2: i32,
    m_b2: i32,
    has_fields: bool,
    mut fill_h1: F,
) -> CollinearDressedSpace
where
    F: FnMut(i32, f64, &[usize], f64, &mut Mat<f64>),
{
    let n_bare = bare_levels.len();
    let e_ref_au = bare_levels[bare_a_idx].energy_au;
    let mut dressed = Vec::new();
    let mut blocks = Vec::new();
    let mut target_a_dressed = 0usize;
    let mut target_b_dressed = 0usize;
    let mut best_a_ov = -1.0_f64;
    let mut best_b_ov = -1.0_f64;

    for &m2_val in active_m2 {
        let m_val = 0.5 * (m2_val as f64);
        let blk: Vec<usize> =
            (0..n_bare).filter(|&u| bare_levels[u].j_or_f >= m_val.abs() - 1.0e-9).collect();
        let nb = blk.len();
        if nb == 0 {
            continue;
        }
        let blk_idx = blocks.len();
        if !has_fields {
            for (local_idx, &u) in blk.iter().enumerate() {
                let idx = dressed.len();
                let lv = &bare_levels[u];
                if u == bare_a_idx && m2_val == m_a2 {
                    target_a_dressed = idx;
                    best_a_ov = 1.0;
                }
                if u == bare_b_idx && m2_val == m_b2 {
                    target_b_dressed = idx;
                    best_b_ov = 1.0;
                }
                dressed.push(CollinearDressedSingle {
                    energy_au: lv.energy_au,
                    m2: m2_val,
                    dom_bare: u,
                    open_frac: lv.open_channel_fraction,
                    blk_idx,
                    local_idx,
                });
            }
            blocks.push(CollinearDressedBlock { m2: m2_val, m_val, blk, evecs: Mat::zeros(0, 0) });
            continue;
        }

        let mut h1 = Mat::<f64>::zeros(nb, nb);
        fill_h1(m2_val, m_val, &blk, e_ref_au, &mut h1);
        let (evals, evecs) = crate::linalg::symmetric_eigen(&h1);
        for col in 0..nb {
            let mut dom_u = blk[0];
            let mut dom_w = -1.0_f64;
            let mut open_f = 0.0_f64;
            let mut ov_a = 0.0_f64;
            let mut ov_b = 0.0_f64;
            for (row, &u) in blk.iter().enumerate() {
                let w = evecs[(row, col)].powi(2);
                open_f += w * bare_levels[u].open_channel_fraction;
                if w > dom_w {
                    dom_w = w;
                    dom_u = u;
                }
                if u == bare_a_idx {
                    ov_a = w;
                }
                if u == bare_b_idx {
                    ov_b = w;
                }
            }
            let idx = dressed.len();
            if m2_val == m_a2 && ov_a > best_a_ov {
                best_a_ov = ov_a;
                target_a_dressed = idx;
            }
            if m2_val == m_b2 && ov_b > best_b_ov {
                best_b_ov = ov_b;
                target_b_dressed = idx;
            }
            dressed.push(CollinearDressedSingle {
                energy_au: e_ref_au + evals[col],
                m2: m2_val,
                dom_bare: dom_u,
                open_frac: open_f,
                blk_idx,
                local_idx: col,
            });
        }
        blocks.push(CollinearDressedBlock { m2: m2_val, m_val, blk, evecs });
    }

    CollinearDressedSpace { dressed, blocks, target_a_dressed, target_b_dressed }
}

/// Wigner-Eckart phase `(-1)^(j - m)` computed from doubled integers `(j2, m2)`.
#[inline]
fn we_phase(j2: i32, m2: i32) -> f64 {
    if ((j2 - m2) / 2).rem_euclid(2) == 0 {
        1.0
    } else {
        -1.0
    }
}

struct DressedTensorTable<'a> {
    bare_levels: &'a [CollinearBareLevel<'a>],
    dressed: &'a [CollinearDressedSingle],
    d1_red: &'a [f64],
    d2_red: &'a [f64],
    has_fields: bool,
    t1_blocks: Vec<Vec<Option<Mat<f64>>>>,
    t2_blocks: Vec<Vec<Option<Mat<f64>>>>,
}

impl<'a> DressedTensorTable<'a> {
    fn new(input: &'a CollinearPairInput<'a>) -> Self {
        let blocks = &input.dressed_space.blocks;
        let t1_blocks =
            Self::build_blocks(1, input.d1_red, input.bare_levels, blocks, input.has_fields);
        let t2_blocks = if input.multipole_order >= 4 {
            Self::build_blocks(2, input.d2_red, input.bare_levels, blocks, input.has_fields)
        } else {
            Vec::new()
        };
        Self {
            bare_levels: input.bare_levels,
            dressed: &input.dressed_space.dressed,
            d1_red: input.d1_red,
            d2_red: input.d2_red,
            has_fields: input.has_fields,
            t1_blocks,
            t2_blocks,
        }
    }

    fn build_blocks(
        k: usize,
        d_table: &[f64],
        bare_levels: &[CollinearBareLevel<'_>],
        blocks: &[CollinearDressedBlock],
        has_fields: bool,
    ) -> Vec<Vec<Option<Mat<f64>>>> {
        if !has_fields || d_table.is_empty() {
            return Vec::new();
        }
        let n_bare = bare_levels.len();
        let n_blocks = blocks.len();
        let kf = k as f64;
        let mut tbl: Vec<Vec<Option<Mat<f64>>>> =
            (0..n_blocks).map(|_| (0..n_blocks).map(|_| None).collect()).collect();
        for bi in 0..n_blocks {
            let nb_i = blocks[bi].blk.len();
            let mi = blocks[bi].m_val;
            for bj in bi..n_blocks {
                let q = (blocks[bi].m2 - blocks[bj].m2) / 2;
                if q.abs() > k as i32 {
                    continue;
                }
                let nb_j = blocks[bj].blk.len();
                let mj = blocks[bj].m_val;
                let qf = q as f64;
                let mut d_bare = Mat::<f64>::zeros(nb_i, nb_j);
                let mut any_nz = false;
                for (p, &u) in blocks[bi].blk.iter().enumerate() {
                    let ju = bare_levels[u].j_or_f;
                    let sgn = we_phase(bare_levels[u].j2, blocks[bi].m2);
                    let row = u * n_bare;
                    for (r, &v) in blocks[bj].blk.iter().enumerate() {
                        let red = d_table[row + v];
                        if red.abs() < 1.0e-12 {
                            continue;
                        }
                        let jv = bare_levels[v].j_or_f;
                        let w3 = wigner3j(ju, kf, jv, -mi, qf, mj);
                        if w3.abs() > 1.0e-14 {
                            d_bare[(p, r)] = sgn * w3 * red;
                            any_nz = true;
                        }
                    }
                }
                if any_nz {
                    let tmp = crate::linalg::matmul(&d_bare, &blocks[bj].evecs);
                    let dressed_mat = crate::linalg::matmul_tr_a(&blocks[bi].evecs, &tmp);
                    tbl[bi][bj] = Some(dressed_mat);
                }
            }
        }
        tbl
    }

    #[inline]
    fn eval_tk(&self, alpha: usize, beta: usize, k: usize) -> (i32, f64) {
        let da = &self.dressed[alpha];
        let db = &self.dressed[beta];
        let q = (da.m2 - db.m2) / 2;
        if q.abs() > k as i32 {
            return (q, 0.0);
        }
        if self.has_fields {
            let tbl = if k == 1 { &self.t1_blocks } else { &self.t2_blocks };
            if tbl.is_empty() {
                return (q, 0.0);
            }
            if da.blk_idx <= db.blk_idx {
                let val = tbl[da.blk_idx][db.blk_idx]
                    .as_ref()
                    .map(|m| m[(da.local_idx, db.local_idx)])
                    .unwrap_or(0.0);
                (q, val)
            } else {
                let sgn = if q.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
                let val = tbl[db.blk_idx][da.blk_idx]
                    .as_ref()
                    .map(|m| sgn * m[(db.local_idx, da.local_idx)])
                    .unwrap_or(0.0);
                (q, val)
            }
        } else {
            let d_table = if k == 1 { self.d1_red } else { self.d2_red };
            if d_table.is_empty() {
                return (q, 0.0);
            }
            let n_bare = self.bare_levels.len();
            let red = d_table[da.dom_bare * n_bare + db.dom_bare];
            if red.abs() < 1.0e-12 {
                return (q, 0.0);
            }
            let bu = &self.bare_levels[da.dom_bare];
            let bv = &self.bare_levels[db.dom_bare];
            let sgn = we_phase(bu.j2, da.m2);
            let w3 = wigner3j(
                bu.j_or_f,
                k as f64,
                bv.j_or_f,
                -0.5 * (da.m2 as f64),
                q as f64,
                0.5 * (db.m2 as f64),
            );
            (q, sgn * w3 * red)
        }
    }

    fn collect_from_target(&self, target: usize, k: usize) -> Vec<(usize, i32, f64)> {
        let mut out = Vec::new();
        for g in 0..self.dressed.len() {
            let (q, val) = self.eval_tk(target, g, k);
            if val.abs() > 1.0e-10 {
                out.push((g, q, val));
            }
        }
        out
    }
}

struct AsymptoticSummary {
    c5_au: f64,
    c6_au: f64,
    c8_au: f64,
    top_forster: Vec<ForsterChannel>,
    tier_a_dd: Vec<(f64, usize, usize)>,
    tier_a_mp: Vec<(f64, usize, usize)>,
}

fn compute_asymptotic_and_tier_a(
    input: &CollinearPairInput<'_>,
    tensors: &DressedTensorTable<'_>,
    theta_rad: f64,
    conserve_mtot: bool,
    e_pair_0: f64,
    m2_tot_0: i32,
) -> AsymptoticSummary {
    let dressed = &input.dressed_space.dressed;
    let ta = input.dressed_space.target_a_dressed;
    let tb = input.dressed_space.target_b_dressed;
    let order = input.multipole_order;

    let t1_from_a = tensors.collect_from_target(ta, 1);
    let t2_from_a = if order >= 4 { tensors.collect_from_target(ta, 2) } else { Vec::new() };
    let (t1_from_b, t2_from_b) = if ta == tb {
        (t1_from_a.clone(), t2_from_a.clone())
    } else {
        (
            tensors.collect_from_target(tb, 1),
            if order >= 4 { tensors.collect_from_target(tb, 2) } else { Vec::new() },
        )
    };

    let mut c5_au = 0.0_f64;
    if order >= 5 {
        let (_, q2a0) = tensors.eval_tk(ta, ta, 2);
        let (_, q2b0) = tensors.eval_tk(tb, tb, 2);
        if q2a0.abs() > 1.0e-12 && q2b0.abs() > 1.0e-12 {
            c5_au = multipole_angular_weight(2, 2, 0, 0, theta_rad) * q2a0 * q2b0;
        }
    }

    let mut c6_au = 0.0_f64;
    let mut c8_au = 0.0_f64;
    let mut tier_a_dd = Vec::new();
    let mut tier_a_mp = Vec::new();
    let mut forster_acc: BTreeMap<(usize, usize), (f64, f64)> = BTreeMap::new();

    for &(ga, q1, v1) in &t1_from_a {
        let ea = dressed[ga].energy_au;
        let ba = dressed[ga].dom_bare;
        for &(gb, q2, v2) in &t1_from_b {
            if conserve_mtot && (dressed[ga].m2 + dressed[gb].m2) != m2_tot_0 {
                continue;
            }
            let w = multipole_angular_weight(1, 1, q1, q2, theta_rad);
            if w.abs() < 1.0e-12 {
                continue;
            }
            let v_dd = w * v1 * v2;
            let v2_val = v_dd * v_dd;
            if v2_val < 1.0e-16 {
                continue;
            }
            let de = (ea + dressed[gb].energy_au) - e_pair_0;
            if de.abs() > 1.0e-12 {
                c6_au -= v2_val / de;
            }
            let bb = dressed[gb].dom_bare;
            let fk = if ba <= bb { (ba, bb) } else { (bb, ba) };
            let entry = forster_acc.entry(fk).or_insert((0.0, 0.0));
            entry.0 += v2_val;
            if de.abs() > 1.0e-12 {
                entry.1 -= v2_val / de;
            }
            if (ga, gb) != (ta, tb) {
                tier_a_dd.push((v2_val / de.abs().max(1.0e-8), ga, gb));
            }
        }
    }

    if order >= 4 {
        let mut accum_mp = |k1: usize,
                            k2: usize,
                            l1: &[(usize, i32, f64)],
                            l2: &[(usize, i32, f64)],
                            acc_c8: bool| {
            for &(ga, q1, v1) in l1 {
                let ea = dressed[ga].energy_au;
                for &(gb, q2, v2) in l2 {
                    if conserve_mtot && (dressed[ga].m2 + dressed[gb].m2) != m2_tot_0 {
                        continue;
                    }
                    if (ga, gb) == (ta, tb) {
                        continue;
                    }
                    let w = multipole_angular_weight(k1, k2, q1, q2, theta_rad);
                    if w.abs() < 1.0e-12 {
                        continue;
                    }
                    let v_mp = w * v1 * v2;
                    let v2_val = v_mp * v_mp;
                    if v2_val < 1.0e-16 {
                        continue;
                    }
                    let de = (ea + dressed[gb].energy_au) - e_pair_0;
                    if acc_c8 && de.abs() > 1.0e-12 {
                        c8_au -= v2_val / de;
                    }
                    tier_a_mp.push((v2_val / de.abs().max(1.0e-8), ga, gb));
                }
            }
        };
        accum_mp(1, 2, &t1_from_a, &t2_from_b, true);
        accum_mp(2, 1, &t2_from_a, &t1_from_b, true);
        if order >= 5 {
            accum_mp(2, 2, &t2_from_a, &t2_from_b, false);
        }
    }

    let bare_e0 = input.bare_levels[input.bare_a_idx].energy_au
        + input.bare_levels[input.bare_b_idx].energy_au;
    let mut top_forster: Vec<ForsterChannel> = forster_acc
        .into_iter()
        .filter(|(_, (v2, _))| *v2 > 1.0e-8)
        .map(|((ba, bb), (v2, c6_part))| {
            let de0_mhz = (input.bare_levels[ba].energy_au + input.bare_levels[bb].energy_au
                - bare_e0)
                * HA_TO_MHZ;
            let c3_eff = if ba == bb { v2.sqrt() } else { (0.5 * v2).sqrt() };
            ForsterChannel {
                state_a: input.bare_levels[ba].label.clone(),
                state_b: input.bare_levels[bb].label.clone(),
                defect_mhz: de0_mhz,
                c3_ghz_um3: c3_eff * C3_AU_TO_GHZ_UM3,
                c6_contrib_ghz_um6: c6_part * C6_AU_TO_GHZ_UM6,
            }
        })
        .collect();
    top_forster.sort_by(|a, b| b.c6_contrib_ghz_um6.abs().total_cmp(&a.c6_contrib_ghz_um6.abs()));
    top_forster.truncate(10);

    AsymptoticSummary { c5_au, c6_au, c8_au, top_forster, tier_a_dd, tier_a_mp }
}

#[allow(clippy::too_many_arguments)]
fn select_three_tier_basis(
    input: &CollinearPairInput<'_>,
    tensors: &DressedTensorTable<'_>,
    asym: &mut AsymptoticSummary,
    theta_rad: f64,
    conserve_mtot: bool,
    use_sym: bool,
    e_pair_0: f64,
    m2_tot_0: i32,
) -> Vec<(usize, usize)> {
    let dressed = &input.dressed_space.dressed;
    let n_dressed = dressed.len();
    let max_basis = input.max_basis;
    let order = input.multipole_order;
    let same_target = input.same_target;
    let ta = input.dressed_space.target_a_dressed;
    let tb = input.dressed_space.target_b_dressed;
    let la_target = input.bare_levels[input.bare_a_idx].l;
    let lb_target = input.bare_levels[input.bare_b_idx].l;

    let canonical_pair = |a: usize, b: usize| -> (usize, usize) {
        if use_sym && a > b {
            (b, a)
        } else {
            (a, b)
        }
    };

    let mut basis_pairs: Vec<(usize, usize)> = Vec::with_capacity(max_basis);
    let mut in_basis: HashMap<(usize, usize), usize> = HashMap::with_capacity(max_basis * 2);
    let insert_pair = |pairs: &mut Vec<(usize, usize)>,
                       seen: &mut HashMap<(usize, usize), usize>,
                       a: usize,
                       b: usize,
                       cap: usize| {
        let p = canonical_pair(a, b);
        if seen.contains_key(&p) || pairs.len() >= cap {
            return false;
        }
        if !use_sym && same_target && a != b {
            if pairs.len() + 2 > cap {
                return false;
            }
            seen.insert((a, b), pairs.len());
            pairs.push((a, b));
            seen.insert((b, a), pairs.len());
            pairs.push((b, a));
            true
        } else {
            seen.insert(p, pairs.len());
            pairs.push(p);
            true
        }
    };

    let p0 = canonical_pair(ta, tb);
    in_basis.insert(p0, 0);
    basis_pairs.push(p0);

    // Tier A: 1-hop dipole and higher-multipole partners of the target pair.
    let cap_a_dd = ((max_basis as f64) * 0.45).round() as usize;
    let cap_a_mp = if order >= 4 { ((max_basis as f64) * 0.14).round() as usize } else { 0 };
    asym.tier_a_dd.sort_by(|x, y| y.0.total_cmp(&x.0));
    for &(_, ga, gb) in &asym.tier_a_dd {
        if basis_pairs.len() > cap_a_dd {
            break;
        }
        insert_pair(&mut basis_pairs, &mut in_basis, ga, gb, 1 + cap_a_dd);
    }
    if order >= 4 {
        asym.tier_a_mp.sort_by(|x, y| y.0.total_cmp(&x.0));
        let lim = basis_pairs.len() + cap_a_mp;
        for &(_, ga, gb) in &asym.tier_a_mp {
            if basis_pairs.len() >= lim {
                break;
            }
            insert_pair(&mut basis_pairs, &mut in_basis, ga, gb, lim);
        }
    }

    // Tier B: near-degenerate intruder pair states within |Delta E| <= pair_window_ghz.
    let win_au = (input.pair_window_ghz.max(0.2) * 1.0e3) / HA_TO_MHZ;
    let mut sorted_dressed: Vec<usize> = (0..n_dressed).collect();
    sorted_dressed.sort_by(|&i, &j| dressed[i].energy_au.total_cmp(&dressed[j].energy_au));

    let mut tier_b_cands: Vec<(f64, usize, usize)> = Vec::new();
    for &ga in &sorted_dressed {
        let ea = dressed[ga].energy_au;
        let lo_e = e_pair_0 - ea - win_au;
        let hi_e = e_pair_0 - ea + win_au;
        let start = sorted_dressed.partition_point(|&idx| dressed[idx].energy_au < lo_e);
        for &gb in &sorted_dressed[start..] {
            let eb = dressed[gb].energy_au;
            if eb > hi_e {
                break;
            }
            if use_sym && ga > gb {
                continue;
            }
            if conserve_mtot && (dressed[ga].m2 + dressed[gb].m2) != m2_tot_0 {
                continue;
            }
            if in_basis.contains_key(&canonical_pair(ga, gb)) {
                continue;
            }
            let de_abs = ((ea + eb) - e_pair_0).abs();
            let l_a = input.bare_levels[dressed[ga].dom_bare].l;
            let l_b = input.bare_levels[dressed[gb].dom_bare].l;
            let par_boost =
                if (l_a + l_b + la_target + lb_target).is_multiple_of(2) { 2.0 } else { 1.0 };
            tier_b_cands.push((par_boost / (de_abs * HA_TO_MHZ + 25.0), ga, gb));
        }
    }
    tier_b_cands.sort_by(|x, y| y.0.total_cmp(&x.0));
    let cap_b_end = (basis_pairs.len() + ((max_basis as f64) * input.tier_b_frac).round() as usize)
        .min(max_basis);
    let mut tier_b_added: Vec<(usize, usize)> = Vec::new();
    for &(_, ga, gb) in &tier_b_cands {
        if basis_pairs.len() >= cap_b_end {
            break;
        }
        if insert_pair(&mut basis_pairs, &mut in_basis, ga, gb, cap_b_end) {
            tier_b_added.push((ga, gb));
        }
    }

    // Tier C: strongest 1-hop V_dd partners of Tier B states (2-hop pushers).
    if basis_pairs.len() < max_basis && !tier_b_added.is_empty() {
        let mut t1_cache: HashMap<usize, Vec<(usize, i32, f64)>> = HashMap::new();
        let mut get_t1_top = |s_idx: usize| -> Vec<(usize, i32, f64)> {
            if let Some(v) = t1_cache.get(&s_idx) {
                return v.clone();
            }
            let mut row: Vec<(usize, i32, f64)> = (0..n_dressed)
                .filter_map(|g| {
                    let (q, val) = tensors.eval_tk(s_idx, g, 1);
                    (val.abs() > 1.0e-3).then_some((g, q, val))
                })
                .collect();
            row.sort_by(|x, y| y.2.abs().total_cmp(&x.2.abs()));
            row.truncate(14);
            t1_cache.insert(s_idx, row.clone());
            row
        };

        let mut tier_c_cands: Vec<(f64, usize, usize)> = Vec::new();
        for &(ba, bb) in tier_b_added.iter().take(40) {
            let e_b_pair = dressed[ba].energy_au + dressed[bb].energy_au;
            let na_l = get_t1_top(ba);
            let nb_l = get_t1_top(bb);
            for &(ga, q1, v1) in &na_l {
                let ea = dressed[ga].energy_au;
                for &(gb, q2, v2) in &nb_l {
                    if conserve_mtot && (dressed[ga].m2 + dressed[gb].m2) != m2_tot_0 {
                        continue;
                    }
                    if in_basis.contains_key(&canonical_pair(ga, gb)) {
                        continue;
                    }
                    let w = multipole_angular_weight(1, 1, q1, q2, theta_rad);
                    if w.abs() < 1.0e-12 {
                        continue;
                    }
                    let v_dd = w * v1 * v2;
                    let de = (ea + dressed[gb].energy_au) - e_b_pair;
                    let score = (v_dd * v_dd) / de.abs().max(1.0e-7);
                    if score > 1.0e-4 {
                        tier_c_cands.push((score, ga, gb));
                    }
                }
            }
        }
        tier_c_cands.sort_by(|x, y| y.0.total_cmp(&x.0));
        for &(_, ga, gb) in &tier_c_cands {
            if basis_pairs.len() >= max_basis {
                break;
            }
            insert_pair(&mut basis_pairs, &mut in_basis, ga, gb, max_basis);
        }
    }

    basis_pairs
}

struct AssembledPairOperators {
    m_dd: Mat<f64>,
    m_dq: Mat<f64>,
    m_qq: Mat<f64>,
    pair_defects: Vec<f64>,
    pair_open_fracs: Vec<f64>,
    pair_labels: Vec<String>,
}

fn assemble_pair_matrices(
    input: &CollinearPairInput<'_>,
    tensors: &DressedTensorTable<'_>,
    basis_pairs: &[(usize, usize)],
    theta_rad: f64,
    use_sym: bool,
    e_pair_0: f64,
) -> AssembledPairOperators {
    let dressed = &input.dressed_space.dressed;
    let order = input.multipole_order;
    let dim = basis_pairs.len();

    let mut active_single_map: HashMap<usize, usize> = HashMap::new();
    let mut active_singles: Vec<usize> = Vec::new();
    for &(a, b) in basis_pairs {
        for s in [a, b] {
            if let std::collections::hash_map::Entry::Vacant(e) = active_single_map.entry(s) {
                e.insert(active_singles.len());
                active_singles.push(s);
            }
        }
    }
    let n_act = active_singles.len();
    let mut t1_act = vec![0.0_f64; n_act * n_act];
    let mut t2_act = if order >= 4 { vec![0.0_f64; n_act * n_act] } else { Vec::new() };
    let act_m2: Vec<i32> = active_singles.iter().map(|&s| dressed[s].m2).collect();

    for i in 0..n_act {
        let si = active_singles[i];
        if order >= 4 {
            t2_act[i * n_act + i] = tensors.eval_tk(si, si, 2).1;
        }
        for j in (i + 1)..n_act {
            let sj = active_singles[j];
            let (q1, v1) = tensors.eval_tk(si, sj, 1);
            if v1.abs() > 1.0e-12 {
                t1_act[i * n_act + j] = v1;
                t1_act[j * n_act + i] = if q1.rem_euclid(2) == 0 { v1 } else { -v1 };
            }
            if order >= 4 {
                let (q2, v2) = tensors.eval_tk(si, sj, 2);
                if v2.abs() > 1.0e-12 {
                    t2_act[i * n_act + j] = v2;
                    t2_act[j * n_act + i] = if q2.rem_euclid(2) == 0 { v2 } else { -v2 };
                }
            }
        }
    }

    let compact_pairs: Vec<(usize, usize)> =
        basis_pairs.iter().map(|&(a, b)| (active_single_map[&a], active_single_map[&b])).collect();
    let pair_defects: Vec<f64> = basis_pairs
        .iter()
        .map(|&(a, b)| (dressed[a].energy_au + dressed[b].energy_au) - e_pair_0)
        .collect();
    let pair_open_fracs: Vec<f64> =
        basis_pairs.iter().map(|&(a, b)| dressed[a].open_frac * dressed[b].open_frac).collect();
    let fmt_m = |m2: i32| -> String {
        if input.m_half_int {
            format!("{:+.1}", 0.5 * (m2 as f64))
        } else {
            format!("{:+}", m2 / 2)
        }
    };
    let pair_labels: Vec<String> = basis_pairs
        .iter()
        .map(|&(a, b)| {
            format!(
                "{}(m={}) + {}(m={})",
                input.bare_levels[dressed[a].dom_bare].label,
                fmt_m(dressed[a].m2),
                input.bare_levels[dressed[b].dom_bare].label,
                fmt_m(dressed[b].m2)
            )
        })
        .collect();

    let eval_v_pair = |a: usize, b: usize, c: usize, d: usize, k1: usize, k2: usize| -> f64 {
        let q1 = (act_m2[a] - act_m2[c]) / 2;
        let q2 = (act_m2[b] - act_m2[d]) / 2;
        if q1.abs() > k1 as i32 || q2.abs() > k2 as i32 {
            return 0.0;
        }
        let m1 = if k1 == 1 { t1_act[a * n_act + c] } else { t2_act[a * n_act + c] };
        if m1.abs() < 1.0e-12 {
            return 0.0;
        }
        let m2 = if k2 == 1 { t1_act[b * n_act + d] } else { t2_act[b * n_act + d] };
        if m2.abs() < 1.0e-12 {
            return 0.0;
        }
        multipole_angular_weight(k1, k2, q1, q2, theta_rad) * m1 * m2
    };

    let mut m_dd = Mat::<f64>::zeros(dim, dim);
    let mut m_dq = if order >= 4 { Mat::<f64>::zeros(dim, dim) } else { Mat::<f64>::zeros(0, 0) };
    let mut m_qq = if order >= 5 { Mat::<f64>::zeros(dim, dim) } else { Mat::<f64>::zeros(0, 0) };
    let sqrt2 = 2.0_f64.sqrt();

    for i in 0..dim {
        let (a, b) = compact_pairs[i];
        if order >= 5 {
            m_qq[(i, i)] = eval_v_pair(a, b, a, b, 2, 2);
        }
        for j in (i + 1)..dim {
            let (c, d) = compact_pairs[j];
            let v_dd = if use_sym {
                match (a == b, c == d) {
                    (true, true) => eval_v_pair(a, a, c, c, 1, 1),
                    (true, false) => sqrt2 * eval_v_pair(a, a, c, d, 1, 1),
                    (false, true) => sqrt2 * eval_v_pair(a, b, c, c, 1, 1),
                    (false, false) => eval_v_pair(a, b, c, d, 1, 1) + eval_v_pair(a, b, d, c, 1, 1),
                }
            } else {
                eval_v_pair(a, b, c, d, 1, 1)
            };
            if v_dd.abs() > 1.0e-14 {
                m_dd[(i, j)] = v_dd;
                m_dd[(j, i)] = v_dd;
            }
            if order >= 4 {
                let v_dq = eval_v_pair(a, b, c, d, 1, 2) + eval_v_pair(a, b, c, d, 2, 1);
                if v_dq.abs() > 1.0e-14 {
                    m_dq[(i, j)] = v_dq;
                    m_dq[(j, i)] = v_dq;
                }
            }
            if order >= 5 {
                let v_qq = eval_v_pair(a, b, c, d, 2, 2);
                if v_qq.abs() > 1.0e-14 {
                    m_qq[(i, j)] = v_qq;
                    m_qq[(j, i)] = v_qq;
                }
            }
        }
    }

    AssembledPairOperators { m_dd, m_dq, m_qq, pair_defects, pair_open_fracs, pair_labels }
}

/// Standard short-range Le Roy, intruder, closed-channel, and Rydberg-spaghetti diagnostics.
pub(crate) fn collect_short_range_warnings(
    curve: &[PairCurvePoint],
    r_min_um: f64,
    le_roy_radius_um: f64,
    omega_mhz: f64,
    target_open0: f64,
) -> Vec<String> {
    let mut warnings = Vec::new();
    if r_min_um <= le_roy_radius_um {
        warnings.push(format!(
            "r_min ({:.3} um) <= Le Roy radius ({:.3} um): electron clouds overlap; multipole expansion breaks down.",
            r_min_um, le_roy_radius_um
        ));
    }
    let intruder_thresh_mhz = (2.0 * omega_mhz).max(10.0);
    if let Some(pt) = curve
        .iter()
        .filter(|p| !p.beyond_le_roy)
        .filter_map(|p| p.nearest_intruder_mhz.map(|e| (e.abs(), p)))
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .filter(|(abs_e, _)| *abs_e <= intruder_thresh_mhz)
        .map(|(_, p)| p)
    {
        warnings.push(format!(
            "Blockade-violating intruder state at {:.2} MHz detuning near R = {:.3} um.",
            pt.nearest_intruder_mhz.unwrap_or(0.0),
            pt.r_um
        ));
    }
    if let Some(pt) = curve
        .iter()
        .filter(|p| !p.beyond_le_roy)
        .min_by(|a, b| a.open_channel_fraction.total_cmp(&b.open_channel_fraction))
        .filter(|p| p.open_channel_fraction < 0.90 * target_open0)
    {
        warnings.push(format!(
            "Closed-channel / perturber admixture reaches {:.1}% at R = {:.3} um.",
            100.0 * (1.0 - pt.open_channel_fraction),
            pt.r_um
        ));
    }
    if let Some(pt) = curve
        .iter()
        .filter(|p| !p.beyond_le_roy)
        .min_by(|a, b| a.target_overlap_sq.total_cmp(&b.target_overlap_sq))
        .filter(|p| p.target_overlap_sq < 0.50)
    {
        warnings.push(format!(
            "Strong pair-state mixing (Rydberg spaghetti): target overlap drops to {:.1}% at R = {:.3} um.",
            100.0 * pt.target_overlap_sq,
            pt.r_um
        ));
    }
    warnings
}

fn collinear_energy_methods(input: &CollinearPairInput<'_>) -> Vec<Method> {
    let mut methods = Vec::new();
    for level in input.bare_levels {
        Method::extend(&mut methods, level.energy_methods.iter().copied());
    }
    if input.has_fields {
        Method::extend(&mut methods, [Method::FieldDiagonalisation]);
    }
    methods
}

/// Solve the collinear multi-multipole dense pair interaction from prediagonalized single-atom blocks.
pub(crate) fn solve_collinear_pair(input: &CollinearPairInput<'_>) -> PairInteractionResult {
    let mut c6_methods = collinear_energy_methods(input);
    Method::extend(&mut c6_methods, [Method::CoulombRadial, Method::PerturbativePair]);
    let diagonalisation_methods = Method::combine(&c6_methods, &[Method::PairDiagonalisation]);
    let theta_rad = input.theta_deg.to_radians();
    let conserve_mtot = theta_rad.sin().abs() < 1.0e-12;
    let order = input.multipole_order;
    let dressed = &input.dressed_space.dressed;
    let ta = input.dressed_space.target_a_dressed;
    let tb = input.dressed_space.target_b_dressed;
    let e0_a = dressed[ta].energy_au;
    let e0_b = dressed[tb].energy_au;
    let e_pair_0 = e0_a + e0_b;
    let m2_tot_0 = dressed[ta].m2 + dressed[tb].m2;
    let use_sym = input.same_target && order == 3;

    let tensors = DressedTensorTable::new(input);
    let mut asym = compute_asymptotic_and_tier_a(
        input,
        &tensors,
        theta_rad,
        conserve_mtot,
        e_pair_0,
        m2_tot_0,
    );
    let basis_pairs = select_three_tier_basis(
        input,
        &tensors,
        &mut asym,
        theta_rad,
        conserve_mtot,
        use_sym,
        e_pair_0,
        m2_tot_0,
    );
    let dim = basis_pairs.len();
    let ops = assemble_pair_matrices(input, &tensors, &basis_pairs, theta_rad, use_sym, e_pair_0);

    let c5_ghz_um5 = asym.c5_au * C5_AU_TO_GHZ_UM5;
    let c6_ghz_um6 = asym.c6_au * C6_AU_TO_GHZ_UM6;
    let c8_ghz_um8 = asym.c8_au * C8_AU_TO_GHZ_UM8;
    let omega_ghz = (input.omega_mhz * 1.0e-3).max(1.0e-9);
    let r_b = (c6_ghz_um6.abs() / omega_ghz).powf(1.0 / 6.0);
    let le_roy_radius_um =
        2.0 * (input.r2_a_a02.max(0.0).sqrt() + input.r2_b_a02.max(0.0).sqrt()) * A0_UM;

    let n_pts = input.steps.max(2);
    let r_grid: Vec<f64> = (0..n_pts)
        .map(|s_idx| {
            let t = (s_idx as f64) / ((n_pts - 1) as f64);
            input.r_min_um + t * (input.r_max_um - input.r_min_um)
        })
        .collect();

    let grid_results: Vec<(PairCurvePoint, PairSpectrumPoint)> = r_grid
        .into_par_iter()
        .map(|r_um| {
            let r_au = r_um / A0_UM;
            let inv_r3 = 1.0 / (r_au * r_au * r_au);
            let mut h = Scale(inv_r3) * &ops.m_dd;
            if order >= 4 {
                h += Scale(inv_r3 / r_au) * &ops.m_dq;
            }
            if order >= 5 {
                h += Scale(inv_r3 / (r_au * r_au)) * &ops.m_qq;
            }
            for (idx, &def) in ops.pair_defects.iter().enumerate() {
                h[(idx, idx)] += def;
            }

            let (eig_vals, eig_vecs) = crate::linalg::symmetric_eigen(&h);
            let mut best_col = 0usize;
            let mut best_ov = -1.0_f64;
            for c in 0..dim {
                let ov = eig_vecs[(0, c)].powi(2);
                if ov > best_ov {
                    best_ov = ov;
                    best_col = c;
                }
            }

            let mut top_adm = String::from("none");
            let mut top_adm_w = 0.0_f64;
            let mut open_frac_best = 0.0_f64;
            for idx in 0..dim {
                let w = eig_vecs[(idx, best_col)].powi(2);
                open_frac_best += w * ops.pair_open_fracs[idx];
                if idx > 0 && w > top_adm_w {
                    top_adm_w = w;
                    top_adm = format!("{} ({:.1}%)", ops.pair_labels[idx], 100.0 * w);
                }
            }

            let shift_mhz = eig_vals[best_col] * HA_TO_MHZ;
            let pert_c6_mhz = (c6_ghz_um6 * 1.0e3) / r_um.powi(6);
            let pert_tot_mhz = pert_c6_mhz
                + if order >= 5 { (c5_ghz_um5 * 1.0e3) / r_um.powi(5) } else { 0.0 }
                + if order >= 4 { (c8_ghz_um8 * 1.0e3) / r_um.powi(8) } else { 0.0 };

            let mut nearest_intruder: Option<f64> = None;
            let mut spec_states: Vec<DressedPairState> = Vec::new();
            for c in 0..dim {
                let e_mhz = eig_vals[c] * HA_TO_MHZ;
                let ov = eig_vecs[(0, c)].powi(2);
                if c != best_col && nearest_intruder.is_none_or(|cur| e_mhz.abs() < cur.abs()) {
                    nearest_intruder = Some(e_mhz);
                }
                if c == best_col || ov >= 1.0e-3 || e_mhz.abs() <= 600.0 {
                    let mut dom_idx = 0usize;
                    let mut dom_w = -1.0_f64;
                    let mut open_c = 0.0_f64;
                    for idx in 0..dim {
                        let w = eig_vecs[(idx, c)].powi(2);
                        open_c += w * ops.pair_open_fracs[idx];
                        if w > dom_w {
                            dom_w = w;
                            dom_idx = idx;
                        }
                    }
                    spec_states.push(DressedPairState {
                        energy_shift_mhz: e_mhz,
                        target_overlap_sq: ov,
                        open_channel_fraction: open_c,
                        dominant_basis_label: ops.pair_labels[dom_idx].clone(),
                    });
                }
            }
            spec_states
                .sort_by(|a, b| a.energy_shift_mhz.abs().total_cmp(&b.energy_shift_mhz.abs()));
            spec_states.truncate(24);

            (
                PairCurvePoint {
                    methods: diagonalisation_methods.clone(),
                    field_methods: crate::pair::pair_curve_field_methods(&c6_methods),
                    r_um,
                    energy_shift_mhz: shift_mhz,
                    perturbative_c6_mhz: pert_c6_mhz,
                    perturbative_total_mhz: pert_tot_mhz,
                    target_overlap_sq: best_ov,
                    dominant_admixture: top_adm,
                    open_channel_fraction: open_frac_best,
                    nearest_intruder_mhz: nearest_intruder,
                    beyond_le_roy: r_um <= le_roy_radius_um,
                },
                PairSpectrumPoint { r_um, states: spec_states },
            )
        })
        .collect();

    let (curve, spaghetti_spectrum): (Vec<_>, Vec<_>) = grid_results.into_iter().unzip();
    let short_range_warnings = collect_short_range_warnings(
        &curve,
        input.r_min_um,
        le_roy_radius_um,
        input.omega_mhz,
        ops.pair_open_fracs[0],
    );

    let shift_a_mhz = (e0_a - input.bare_levels[input.bare_a_idx].energy_au) * HA_TO_MHZ;
    let shift_b_mhz = (e0_b - input.bare_levels[input.bare_b_idx].energy_au) * HA_TO_MHZ;
    let forster_cancellation_factor = {
        let abs_sum: f64 = asym.top_forster.iter().map(|c| c.c6_contrib_ghz_um6.abs()).sum();
        if c6_ghz_um6.abs() > 1.0e-12 && abs_sum > 0.0 {
            (abs_sum / c6_ghz_um6.abs()).max(1.0)
        } else {
            1.0
        }
    };

    PairInteractionResult {
        methods: diagonalisation_methods,
        field_methods: crate::pair::pair_field_methods(&c6_methods),
        species: input.species.to_string(),
        state: input.target_a_label.clone(),
        mj: input.m_a,
        species2: input.species.to_string(),
        state2: input.target_b_label.clone(),
        mj2: input.m_b,
        theta_deg: input.theta_deg,
        phi_deg: None,
        e_field_v_cm: input.e_field_v_cm,
        b_field_gauss: input.b_field_gauss,
        e_vec_v_cm: None,
        b_vec_gauss: None,
        multipole_order: order,
        single_atom_shift_a_mhz: shift_a_mhz,
        single_atom_shift_b_mhz: shift_b_mhz,
        asymptotic_field_shift_mhz: shift_a_mhz + shift_b_mhz,
        c5_ghz_um5,
        c6_ghz_um6,
        c6_au: None,
        c8_ghz_um8,
        forster_cancellation_factor,
        blockade_radius_um: r_b,
        le_roy_radius_um,
        omega_mhz: input.omega_mhz,
        basis_size: dim,
        top_forster_channels: asym.top_forster,
        curve,
        spaghetti_spectrum,
        short_range_warnings,
        truncation_est_c6_ghz_um6: None,
        truncation_est_rel: None,
    }
}
