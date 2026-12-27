//! Exact spherical `J`-coupled `IP-EOM-CCSD(T)(a)*` (`3h2p` core-hole triples and
//! `CCSD(T)(a)` Routing 1 `y2_ip_core`).
//!
//! Hole-particle dual of `ea_spherical.rs`:
//! - Core triples relaxation `A dt = -Hbar_{SD,3} T_3^(2)` + IP Routing 1 `y2_ip_core`
//!   (`g_{oovv} . T_3^(2)` -> `2h1p <- 1h`). Routing 2 (`y1_core`) cancels `f_vo(T + dt)`
//!   identically and is therefore omitted.
//! - `3h2p` Schur complement `Delta Sigma_kappa^{(3h2p)}(eps) = L(eps) H_{SD,3} (eps - D_3)^{-1}
//!   H_{3,SD} R(eps)`, tabulated on 16 Chebyshev-Lobatto nodes on the Mobius map
//!   `t(eps) = S0 / (eps_max + S0 - eps) in (0, 1]`.

use std::collections::BTreeMap;
use std::sync::Arc;

use anyhow::{ensure, Result};
use colmat::Mat;
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;

use crate::angular::{hat, phase_f, wigner6j};
use crate::dcb::all_order::{CcsdCore, CoulombSpace};
use crate::dcb::bspline::{j_from_kappa, l_from_kappa};
use crate::dcb::cc::basis::Basis;
use crate::dcb::cc::hbar::RadialHBar;
use crate::dcb::cc::sector_2p2h::Sector;
use crate::dcb::cc::solver;
use crate::dcb::cc::tensor::{pair_norm, triangle};
use crate::dcb::ip_ccsd::{IpHoleSelfEnergy, PairState};

use super::ea_spherical::{
    build_hc_from_fn, build_pair_mat_from_fn, build_v_pp_from_fn, build_v_pp_linear_comb_gemm,
    c_cyc1, core_hole_recouplings, enumerate_hole_triples, eval_core_vt2_raw,
    expand_core_t3_permutations, prepack_b_vv, scatter_t3_all_perms, unnorm_bare, unnorm_down_hc,
    unnorm_down_pp, unnorm_g, unnorm_oovv, unnorm_t2, unnorm_up_hc, unnorm_up_pp, FlatHcVec,
    FlatPairMat, FlatTripleBlocks, FlatVpp,
};
use super::spin_orbitals;

#[inline]
fn phase_i(x: f64) -> f64 {
    let r = x.round();
    debug_assert!((x - r).abs() < 1e-6, "phase_i called with non-integer {x}");
    phase_f(r)
}

/// Core triples relaxation data for `IP-EOM-CCSD(T)(a)`: scalar `dt` amplitudes and
/// IP Routing 1 (`g_{oovv} . T_3^(2)` -> `2h1p <- 1h`).
pub(crate) struct IpCoreTriplesData {
    pub(crate) scalar_basis: Basis,
    pub(crate) dt: Vec<f64>,
    /// Keyed by `(i_orb, j_orb, K, p_orb, x_orb)` with `i_orb <= j_orb`, storing the un-normalized
    /// direct Routing 1 matrix element `<(i j)_K, p; x | [g_{oovv}, T_3^(2)] | x>` (so `IpMatrix`
    /// adds `val * s.norm`).
    y2_ip_core: BTreeMap<(usize, usize, usize, usize, usize), f64>,
}

impl IpCoreTriplesData {
    /// Add IP Routing 1 `<2h1p | [g_{oovv}, T_3^(2)] | 1h>` directly into the `2h1p <- 1h` block
    /// of `IpMatrix::h`.
    pub(crate) fn add_ip_direct_r1(
        &self,
        singles: &[usize],
        pairs: &[PairState],
        h: &mut Mat<f64>,
    ) {
        let n1 = singles.len();
        for (col, &x) in singles.iter().enumerate() {
            for (a, &s) in pairs.iter().enumerate() {
                if let Some(&v) = self.y2_ip_core.get(&(s.i, s.j, s.pair, s.p, x)) {
                    h[(n1 + a, col)] += v / s.norm;
                }
            }
        }
    }
}

/// Solve the closed-shell core triples equations `A dt = -Hbar_{SD,3} T_3^(2)` once and build
/// IP Routing 1 (`y2_ip_core`), skipping EA-only intermediates (`up_pp_a`, `up_hc_ab`, `b_vv_t1`).
pub(crate) fn solve_ip_core_triples(
    cs: &CoulombSpace,
    cc: &CcsdCore,
) -> Result<Option<IpCoreTriplesData>, String> {
    if spin_orbitals(cs, &cs.core_indices) < 3 {
        return Ok(None);
    }
    let h = Arc::new(RadialHBar::new(cs, cc));
    let nc = cs.core_indices.len();
    let kappas: Vec<i32> = cs.virt_by_kap.keys().copied().collect();
    let n_kap = kappas.len();
    let max_j_virt = kappas.iter().map(|&k| j_from_kappa(k)).fold(0.0_f64, f64::max);
    let max_j_core = cs.core_indices.iter().map(|&id| cs.orbs[id].j).fold(0.0_f64, f64::max);
    let j_pair_max = ((max_j_virt + max_j_virt).max(max_j_virt + max_j_core)).round() as usize;
    let kap_orbs: Vec<Vec<usize>> = kappas.iter().map(|k| cs.virt_by_kap[k].clone()).collect();
    let kap_energies: Vec<Vec<f64>> =
        kap_orbs.iter().map(|ids| ids.iter().map(|&id| cs.orbs[id].energy_au).collect()).collect();
    let kap_of_core: Vec<Option<usize>> = cs
        .core_indices
        .iter()
        .map(|&cid| kappas.iter().position(|&k| k == cs.orbs[cid].kappa))
        .collect();

    let t2_j = FlatPairMat::from_map(
        build_pair_mat_from_fn(cs, &kappas, |j, s, r, a, b| unnorm_t2(&h, j, s, r, a, b)),
        nc,
        j_pair_max,
        n_kap,
    );
    let oovv_j = FlatPairMat::from_map(
        build_pair_mat_from_fn(cs, &kappas, |j, m, n, a, b| unnorm_oovv(&h, j, a, b, m, n)),
        nc,
        j_pair_max,
        n_kap,
    );
    let down_pp_a: Vec<FlatVpp> = (0..nc)
        .map(|ia| {
            let a = cs.core_indices[ia];
            let m = build_v_pp_from_fn(cs, &kappas, j_pair_max, a, |j, m, n, s, ao| {
                unnorm_down_pp(&h, j, m, n, s, ao)
            });
            FlatVpp::from_map(m, j_pair_max, n_kap)
        })
        .collect();
    let down_hc_ab = FlatHcVec::from_map(
        build_hc_from_fn(cs, &kappas, |j, m, c, a, b| unnorm_down_hc(&h, j, m, c, a, b)),
        nc,
        j_pair_max,
        n_kap,
    );
    let b_vv_bare = prepack_b_vv(cs, None, &kappas);
    let v_pp_a: Vec<FlatVpp> = (0..nc)
        .map(|ia| {
            let m = build_v_pp_linear_comb_gemm(
                cs,
                None,
                &kappas,
                &b_vv_bare,
                j_pair_max,
                &[(cs.core_indices[ia], 1.0)],
                false,
            );
            FlatVpp::from_map(m, j_pair_max, n_kap)
        })
        .collect();
    let v_hc_ab = FlatHcVec::from_map(
        build_hc_from_fn(cs, &kappas, |j, m, c, a, b| unnorm_bare(&h, j, m, c, a, b)),
        nc,
        j_pair_max,
        n_kap,
    );

    let even = Sector::build(h.clone(), 0, 0);
    let ns = even.basis.singles.len();
    let mut single_idx = std::collections::HashMap::with_capacity(ns);
    for (idx, &s) in even.basis.singles.iter().enumerate() {
        single_idx.insert((s.i, s.a), idx);
    }
    let mut double_idx = std::collections::HashMap::with_capacity(even.basis.doubles.len());
    for (idx, &d) in even.basis.doubles.iter().enumerate() {
        if d.jp == d.jh {
            double_idx.insert((d.i, d.j, d.jh, d.a, d.b), ns + idx);
        }
    }
    let hole_triples = enumerate_hole_triples(cs);

    type LocalChunk = (Vec<f64>, BTreeMap<(usize, usize, usize, usize, usize), f64>);
    let eval_triple =
        |&(ia, ib, ic, j_h, jt2): &(usize, usize, usize, usize, usize)| -> Result<LocalChunk> {
            let mut loc_rhs = vec![0.0_f64; even.basis.diagonal.len()];
            let mut loc_y2: BTreeMap<(usize, usize, usize, usize, usize), f64> = BTreeMap::new();
            let oa = &cs.orbs[cs.core_indices[ia]];
            let ob = &cs.orbs[cs.core_indices[ib]];
            let oc = &cs.orbs[cs.core_indices[ic]];
            let j_tot = 0.5 * (jt2 as f64);
            let par_tot = (oa.l + ob.l + oc.l) % 2;
            let e_hole = oa.energy_au + ob.energy_au + oc.energy_au;
            let perm_h = if ia == ib && ib == ic {
                1.0
            } else if ia == ib || ib == ic {
                3.0
            } else {
                6.0
            };
            let sec_wt = perm_h * (jt2 as f64 + 1.0) / 36.0;
            let (b1_holes, b2_holes) = core_hole_recouplings(cs, ia, ib, ic, j_h, j_tot);
            let u_v = eval_core_vt2_raw(
                cs,
                kappas.as_slice(),
                &kap_energies,
                j_pair_max,
                &b1_holes,
                &b2_holes,
                par_tot,
                j_tot,
                &t2_j,
                &v_pp_a,
                &v_hc_ab,
            );
            if u_v.is_empty() {
                return Ok((loc_rhs, loc_y2));
            }
            let canon_t3 = expand_core_t3_permutations(
                &kappas,
                &kap_energies,
                par_tot,
                j_tot,
                e_hole,
                sec_wt,
                &u_v,
            )?;
            if canon_t3.is_empty() {
                return Ok((loc_rhs, loc_y2));
            }
            let mut t3_full = FlatTripleBlocks::new(n_kap, j_pair_max);
            for (ikm, ikn, j_p, ikr, blk) in &canon_t3 {
                scatter_t3_all_perms(
                    &kappas,
                    &kap_energies,
                    j_tot,
                    *ikm,
                    *ikn,
                    *ikr,
                    *j_p,
                    blk,
                    &mut t3_full,
                );
            }

            // `oovv * T3 -> Single { i, a }`
            for &(ih1, ih2, ih3, j2, w_h) in &b2_holes {
                let c_id = cs.core_indices[ih3];
                let oh3 = &cs.orbs[c_id];
                let Some(ik_c) = kap_of_core[ih3] else { continue };
                let nr = kap_orbs[ik_c].len();
                let s_wt = -3.0 * w_h / hat(oh3.j);
                for ikm in 0..n_kap {
                    let nm = kap_orbs[ikm].len();
                    for ikn in 0..n_kap {
                        let Some(oovv) = oovv_j.get(ih1, ih2, j2, ikm, ikn) else { continue };
                        let Some(t3) = t3_full.get(ikm, ikn, j2, ik_c) else { continue };
                        let nn = kap_orbs[ikn].len();
                        for (ir, &r_id) in kap_orbs[ik_c].iter().enumerate() {
                            let Some(&idx) = single_idx.get(&(c_id, r_id)) else { continue };
                            let mut acc = 0.0;
                            for im in 0..nm {
                                for in_ in 0..nn {
                                    acc += oovv[(im, in_)] * t3[(im * nn + in_) * nr + ir];
                                }
                            }
                            loc_rhs[idx] += s_wt * acc;
                        }
                    }
                }
            }

            // IP Routing 1 (`g_{oovv} . T_3^(2)` -> `2h1p <- 1h`):
            // `<(ih1 ih2)_K, p; x | [g_{oovv}, T_3^(2)] | x>` with `ih3 = d` spectator hole.
            for &(ih1, ih2, ih3, k_pair, w_h) in &b2_holes {
                let h1_id = cs.core_indices[ih1];
                let h2_id = cs.core_indices[ih2];
                let d_id = cs.core_indices[ih3];
                let od = &cs.orbs[d_id];
                let (i_id, j_id, sw_ij) = if ih1 <= ih2 {
                    (h1_id, h2_id, 1.0)
                } else {
                    (h2_id, h1_id, -phase_i(cs.orbs[h1_id].j + cs.orbs[h2_id].j - k_pair as f64))
                };
                let kf = k_pair as f64;
                for (ikm, ikn, j_p, ikp, t3) in t3_full.iter() {
                    if ikm > ikn {
                        continue;
                    }
                    let sym_mn = if ikm == ikn { 1.0 } else { 2.0 };
                    let jpf = j_p as f64;
                    let (nm, nn, np) =
                        (kap_orbs[ikm].len(), kap_orbs[ikn].len(), kap_orbs[ikp].len());
                    let jp_orb = j_from_kappa(kappas[ikp]);
                    let lp_orb = l_from_kappa(kappas[ikp]);
                    let par_mn = (l_from_kappa(kappas[ikm]) + l_from_kappa(kappas[ikn])) % 2;
                    let par_ij = (cs.orbs[i_id].l + cs.orbs[j_id].l) % 2;
                    for (ix, &x_id) in cs.core_indices.iter().enumerate() {
                        let ox = &cs.orbs[x_id];
                        if (od.l + ox.l) % 2 != par_mn
                            || (lp_orb + ox.l) % 2 != par_ij
                            || !triangle(od.j, ox.j, jpf)
                            || !triangle(jp_orb, ox.j, kf)
                        {
                            continue;
                        }
                        let Some(oovv) = oovv_j.get(ih3, ix, j_p, ikm, ikn) else { continue };
                        let w6 = wigner6j(od.j, ox.j, jpf, jp_orb, j_tot, kf);
                        if w6 == 0.0 {
                            continue;
                        }
                        let coef = 3.0 * sym_mn * sw_ij * w_h * hat(jpf) * hat(kf) * w6
                            / (2.0 * ox.j + 1.0);
                        if coef.abs() < 1.0e-18 {
                            continue;
                        }
                        for (ip, &p_id) in kap_orbs[ikp].iter().enumerate() {
                            let mut acc = 0.0;
                            for im in 0..nm {
                                for in_ in 0..nn {
                                    acc += oovv[(im, in_)] * t3[(im * nn + in_) * np + ip];
                                }
                            }
                            if acc != 0.0 {
                                *loc_y2.entry((i_id, j_id, k_pair, p_id, x_id)).or_insert(0.0) +=
                                    coef * acc;
                            }
                        }
                    }
                }
            }

            let mut add_double =
                |h1: usize, h2: usize, j_d: usize, p1: usize, p2: usize, val: f64| {
                    if val == 0.0 {
                        return;
                    }
                    let (di, dj, hs) = if h1 <= h2 {
                        (h1, h2, 1.0)
                    } else {
                        (h2, h1, -phase_i(cs.orbs[h1].j + cs.orbs[h2].j - j_d as f64))
                    };
                    let (da, db, ps) = if p1 <= p2 {
                        (p1, p2, 1.0)
                    } else {
                        (p2, p1, -phase_i(cs.orbs[p1].j + cs.orbs[p2].j - j_d as f64))
                    };
                    if let Some(&idx) = double_idx.get(&(di, dj, j_d, da, db)) {
                        let norm =
                            hs * ps * hat(j_d as f64) / (pair_norm(di, dj) * pair_norm(da, db));
                        loc_rhs[idx] += val * norm;
                    }
                };

            // `down_pp * T3 -> Double`
            for &(ih1, ih2, ih3, j2, w_h) in &b1_holes {
                let (h2_id, h3_id) = (cs.core_indices[ih2], cs.core_indices[ih3]);
                let jh1 = cs.orbs[cs.core_indices[ih1]].j;
                let j2f = j2 as f64;
                let inv_hat2 = 3.0 * w_h / hat(j2f).powi(2);
                let down_h1 = &down_pp_a[ih1];
                for (ikm, ikn, j_p, ikr, t3) in t3_full.iter() {
                    let (nm, nn, nr) =
                        (kap_orbs[ikm].len(), kap_orbs[ikn].len(), kap_orbs[ikr].len());
                    let jr = j_from_kappa(kappas[ikr]);
                    let jpf = j_p as f64;
                    for (iks, &ks) in kappas.iter().enumerate() {
                        let Some(v_mat) = down_h1.get(j_p, ikm, ikn, iks) else { continue };
                        let js = j_from_kappa(ks);
                        let c_p = phase_i(jh1 + js - jpf) * c_cyc1(jh1, js, jr, jpf, j2f, j_tot);
                        let coef = inv_hat2 * c_p;
                        if coef == 0.0 {
                            continue;
                        }
                        let ns_k = kap_orbs[iks].len();
                        for is_ in 0..ns_k {
                            let s_id = kap_orbs[iks][is_];
                            for ir in 0..nr {
                                let r_id = kap_orbs[ikr][ir];
                                let mut acc = 0.0;
                                for row in 0..nm * nn {
                                    acc += v_mat[(row, is_)] * t3[row * nr + ir];
                                }
                                add_double(h2_id, h3_id, j2, s_id, r_id, coef * acc);
                            }
                        }
                    }
                }
            }

            // `down_hc * T3 -> Double`
            for &(ih1, ih2, ih3, j2, w_h) in &b2_holes {
                let h3_id = cs.core_indices[ih3];
                let jh3 = cs.orbs[h3_id].j;
                let j2f = j2 as f64;
                for (ikm, ikn, j_p, ikr, t3) in t3_full.iter() {
                    let (nm, nn, nr) =
                        (kap_orbs[ikm].len(), kap_orbs[ikn].len(), kap_orbs[ikr].len());
                    let jr = j_from_kappa(kappas[ikr]);
                    let jpf = j_p as f64;
                    let inv_hatp = 3.0 * w_h / hat(jpf).powi(2);
                    for id in 0..nc {
                        let Some(v_vec) = down_hc_ab.get(ih1, ih2, j2, ikr, id) else { continue };
                        let d_id = cs.core_indices[id];
                        let jd = cs.orbs[d_id].j;
                        let c_p = c_cyc1(jr, jd, jh3, j2f, jpf, j_tot);
                        let coef = inv_hatp * c_p;
                        if coef == 0.0 {
                            continue;
                        }
                        for im in 0..nm {
                            let m_id = kap_orbs[ikm][im];
                            for in_ in 0..nn {
                                let n_id = kap_orbs[ikn][in_];
                                let base = (im * nn + in_) * nr;
                                let mut acc = 0.0;
                                for ir in 0..nr {
                                    acc += v_vec[ir] * t3[base + ir];
                                }
                                add_double(d_id, h3_id, j_p, m_id, n_id, coef * acc);
                            }
                        }
                    }
                }
            }

            // `f_ov * T3 -> Double`
            for &(ih1, ih2, ih3, j2, w_h) in &b2_holes {
                let (h1_id, h2_id, h3_id) =
                    (cs.core_indices[ih1], cs.core_indices[ih2], cs.core_indices[ih3]);
                let Some(ik_h3) = kap_of_core[ih3] else { continue };
                let nr = kap_orbs[ik_h3].len();
                let coef = -3.0 * w_h / hat(j2 as f64).powi(2);
                for (ikm, ikn, j_p, ikr, t3) in t3_full.iter() {
                    if j_p != j2 || ikr != ik_h3 {
                        continue;
                    }
                    let (nm, nn) = (kap_orbs[ikm].len(), kap_orbs[ikn].len());
                    for im in 0..nm {
                        let m_id = kap_orbs[ikm][im];
                        for in_ in 0..nn {
                            let n_id = kap_orbs[ikn][in_];
                            let base = (im * nn + in_) * nr;
                            let mut acc = 0.0;
                            for (ir, &r_id) in kap_orbs[ikr].iter().enumerate() {
                                let fv = h.f(h3_id, r_id);
                                if fv != 0.0 {
                                    acc += fv * t3[base + ir];
                                }
                            }
                            add_double(h1_id, h2_id, j2, m_id, n_id, coef * acc);
                        }
                    }
                }
            }
            Ok((loc_rhs, loc_y2))
        };

    let mut rhs = vec![0.0_f64; even.basis.diagonal.len()];
    let mut y2_ip_core: BTreeMap<(usize, usize, usize, usize, usize), f64> = BTreeMap::new();
    #[cfg(not(target_arch = "wasm32"))]
    let batch_size = rayon::current_num_threads().max(1);
    #[cfg(target_arch = "wasm32")]
    let batch_size = 1usize;
    for chunk in hole_triples.chunks(batch_size) {
        #[cfg(not(target_arch = "wasm32"))]
        let blocks: Vec<Result<LocalChunk>> = chunk.par_iter().map(eval_triple).collect();
        #[cfg(target_arch = "wasm32")]
        let blocks: Vec<Result<LocalChunk>> = chunk.iter().map(eval_triple).collect();
        for blk in blocks {
            let (r, y2) = blk.map_err(|e| e.to_string())?;
            for (dst, src) in rhs.iter_mut().zip(r) {
                *dst += src;
            }
            for (key, val) in y2 {
                if val != 0.0 {
                    *y2_ip_core.entry(key).or_insert(0.0) += val;
                }
            }
        }
    }
    let dt = if rhs.iter().all(|&x| x == 0.0) {
        vec![0.0; rhs.len()]
    } else {
        solver::linear(&even.basis.diagonal, &rhs, 1e-14, |x| even.apply(x))
            .map_err(|e| e.to_string())?
    };
    Ok(Some(IpCoreTriplesData { scalar_basis: even.basis, dt, y2_ip_core }))
}

// ============================================================================
// Exact spherical J-coupled IP-EOM-CCSD(T)* 3h2p engine
// ============================================================================

type PhRecoupledBuckets = Vec<Vec<Vec<(usize, usize, Mat<f64>)>>>;
type GppPhTable = Vec<Option<(Vec<(usize, usize, usize)>, Mat<f64>)>>;
type MatPairSlice = (Vec<Option<Mat<f64>>>, Vec<Option<Mat<f64>>>);
type VecPairSlice = (Vec<Option<Vec<f64>>>, Vec<Option<Vec<f64>>>);
type IpStarQuery<'a> = (f64, &'a [&'a [f64]], &'a [&'a [f64]]);

/// Packed, flat-indexed hole-pair `Hbar` and PH-recoupled vertices reused across all core
/// `kappa` channels and all Chebyshev-Lobatto energy nodes for `IP-EOM-CCSD(T)*` `3h2p`.
pub(crate) struct IpTriplesVertices<'a> {
    cs: &'a CoulombSpace,
    h: Arc<RadialHBar<'a>>,
    core_kappas: Vec<i32>,
    ckap_orbs: Vec<Vec<usize>>,
    ckap_energies: Vec<Vec<f64>>,
    ckap_of_orb: Vec<usize>,
    cpos_of_orb: Vec<usize>,
    core_pos_of_orb: Vec<usize>,
    core_off: Vec<usize>,
    n_core_total: usize,
    virt_kappas: Vec<i32>,
    vkap_ips: Vec<Vec<usize>>,
    virt_pos: Vec<usize>,
    nc: usize,
    nv: usize,
    n_ckap: usize,
    j_hole_max: usize,
    j_ph_max: usize,
    /// Un-normalized antisymmetrized `T_2(p, q; i, j)_{J_p}` (`Mat(ni, nj)`),
    /// indexed `(((ip * nv + iq) * (j_hole_max + 1) + j_p) * n_ckap + iki) * n_ckap + ikj`.
    t2_hh: Vec<Option<Mat<f64>>>,
    /// Un-normalized antisymmetrized `g_{oovv}(i, j; p, q)_{J_p}` (`Mat(ni, nj)`), same layout.
    oovv_hh: Vec<Option<Mat<f64>>>,
    /// Un-normalized `W_{vo,hh}(k, p; i, j)_{j_h}` = `<k p || W || i j>` (`D1`),
    /// indexed `(((ip * (j_hole_max + 1) + j_h) * n_ckap + iki) * n_ckap + ikj) * n_ckap + ikk`.
    up_hc_p: Vec<Option<Vec<f64>>>,
    /// Un-normalized `g_{hh,ov}(i, j; k, p)_{j_h}` = `<i j || g || k p>` (`L1`), same layout.
    down_hc_p: Vec<Option<Vec<f64>>>,
    /// Un-normalized `W_{vv,ov}(p, q; k, r)_{j_p}` = `<p q || W || k r>` (`D2`),
    /// indexed `((ip * nv + iq) * (j_ph_max + 1) + j_p) * n_ckap + ikk`.
    up_pp_pq: Vec<Option<Mat<f64>>>,
    /// Un-normalized `g_{ov,vv}(k, r; p, q)_{j_p}` = `<k r || g || p q>` (`L2`), same layout.
    down_pp_pq: Vec<Option<Mat<f64>>>,
    /// Un-normalized bare `g_{oooo}(x, l; i, j)_{j_h}` (`I_hh` term 1),
    /// indexed `(((j_h * n_ckap + iki) * n_ckap + ikj) * n_ckap + ikl) * nc + ix_core`.
    w_oooo: Vec<Option<Vec<f64>>>,
    /// Un-normalized bare `g_{ov,ov}(x, p; k, r)_{j_2}` (`I_ph` term 1),
    /// indexed `((ip * (j_ph_max + 1) + j_2) * n_ckap + ikk) * nc + ix_core`.
    w_ov_ov: Vec<Option<Mat<f64>>>,
    /// Precomputed PH-recoupled `down_hc_p` for `I_hh` Step 4, indexed
    /// `[k][iki * n_ckap + ikk]` -> `Vec<(ikl, ip, Mat(nk * ni, nl))>`.
    g_ph_hc: PhRecoupledBuckets,
    /// Precomputed PH-recoupled `down_pp_pq` for `I_ph` Step 6 (with `(2*k+1)` folded in),
    /// indexed `[k]` -> `(cols: Vec<(iq, ikk, ik)>, mat: Mat(nv * nv, cols.len()))`.
    gpp_ph: GppPhTable,
    /// Precomputed PH-recoupled `t2_hh` for `I_ph` Step 7, indexed
    /// `[k][ikl * nv + iq]` -> `Vec<(ip, iki, Mat(ni, nl))>`.
    t2_ph: PhRecoupledBuckets,
}

impl<'a> IpTriplesVertices<'a> {
    #[inline]
    fn t2_hh_idx(&self, ip: usize, iq: usize, j_p: usize, iki: usize, ikj: usize) -> usize {
        (((ip * self.nv + iq) * (self.j_hole_max + 1) + j_p) * self.n_ckap + iki) * self.n_ckap
            + ikj
    }

    #[inline]
    fn t2_hh(&self, ip: usize, iq: usize, j_p: usize, iki: usize, ikj: usize) -> Option<&Mat<f64>> {
        if j_p > self.j_hole_max {
            return None;
        }
        self.t2_hh[self.t2_hh_idx(ip, iq, j_p, iki, ikj)].as_ref()
    }

    #[inline]
    fn oovv_hh(
        &self,
        ip: usize,
        iq: usize,
        j_p: usize,
        iki: usize,
        ikj: usize,
    ) -> Option<&Mat<f64>> {
        if j_p > self.j_hole_max {
            return None;
        }
        self.oovv_hh[self.t2_hh_idx(ip, iq, j_p, iki, ikj)].as_ref()
    }

    #[inline]
    fn hc_idx(&self, ip: usize, j_h: usize, iki: usize, ikj: usize, ikk: usize) -> usize {
        (((ip * (self.j_hole_max + 1) + j_h) * self.n_ckap + iki) * self.n_ckap + ikj) * self.n_ckap
            + ikk
    }

    #[inline]
    fn up_hc_p(&self, ip: usize, j_h: usize, iki: usize, ikj: usize, ikk: usize) -> Option<&[f64]> {
        if j_h > self.j_hole_max {
            return None;
        }
        self.up_hc_p[self.hc_idx(ip, j_h, iki, ikj, ikk)].as_deref()
    }

    #[inline]
    fn down_hc_p(
        &self,
        ip: usize,
        j_h: usize,
        iki: usize,
        ikj: usize,
        ikk: usize,
    ) -> Option<&[f64]> {
        if j_h > self.j_hole_max {
            return None;
        }
        self.down_hc_p[self.hc_idx(ip, j_h, iki, ikj, ikk)].as_deref()
    }

    #[inline]
    fn pp_idx(&self, ip: usize, iq: usize, j_p: usize, ikk: usize) -> usize {
        ((ip * self.nv + iq) * (self.j_ph_max + 1) + j_p) * self.n_ckap + ikk
    }

    #[inline]
    fn up_pp_pq(&self, ip: usize, iq: usize, j_p: usize, ikk: usize) -> Option<&Mat<f64>> {
        if j_p > self.j_ph_max {
            return None;
        }
        self.up_pp_pq[self.pp_idx(ip, iq, j_p, ikk)].as_ref()
    }

    #[inline]
    fn down_pp_pq(&self, ip: usize, iq: usize, j_p: usize, ikk: usize) -> Option<&Mat<f64>> {
        if j_p > self.j_ph_max {
            return None;
        }
        self.down_pp_pq[self.pp_idx(ip, iq, j_p, ikk)].as_ref()
    }

    #[inline]
    fn w_oooo_idx(&self, j_h: usize, iki: usize, ikj: usize, ikl: usize, ix: usize) -> usize {
        (((j_h * self.n_ckap + iki) * self.n_ckap + ikj) * self.n_ckap + ikl) * self.nc + ix
    }

    #[inline]
    fn w_ov_ov_idx(&self, ip: usize, j_2: usize, ikk: usize, ix: usize) -> usize {
        ((ip * (self.j_ph_max + 1) + j_2) * self.n_ckap + ikk) * self.nc + ix
    }

    pub(crate) fn new(cs: &'a CoulombSpace, cc: &'a CcsdCore) -> Self {
        let h = Arc::new(RadialHBar::new(cs, cc));
        let core_kappas: Vec<i32> = cs.core_by_kap.keys().copied().collect();
        let n_ckap = core_kappas.len();
        let ckap_orbs: Vec<Vec<usize>> =
            core_kappas.iter().map(|k| cs.core_by_kap[k].clone()).collect();
        let ckap_energies: Vec<Vec<f64>> = ckap_orbs
            .iter()
            .map(|ids| ids.iter().map(|&id| cs.orbs[id].energy_au).collect())
            .collect();
        let mut ckap_of_orb = vec![usize::MAX; cs.orbs.len()];
        let mut cpos_of_orb = vec![usize::MAX; cs.orbs.len()];
        let mut core_off = Vec::with_capacity(n_ckap);
        let mut n_core_total = 0usize;
        for (ik, ids) in ckap_orbs.iter().enumerate() {
            core_off.push(n_core_total);
            for (pos, &orb) in ids.iter().enumerate() {
                ckap_of_orb[orb] = ik;
                cpos_of_orb[orb] = pos;
            }
            n_core_total += ids.len();
        }
        let nc = cs.core_indices.len();
        let mut core_pos_of_orb = vec![usize::MAX; cs.orbs.len()];
        for (ix, &orb) in cs.core_indices.iter().enumerate() {
            core_pos_of_orb[orb] = ix;
        }
        let nv = cs.virt_indices.len();
        let mut virt_pos = vec![usize::MAX; cs.orbs.len()];
        for (iv, &orb) in cs.virt_indices.iter().enumerate() {
            virt_pos[orb] = iv;
        }
        let virt_kappas: Vec<i32> = cs.virt_by_kap.keys().copied().collect();
        let vkap_ips: Vec<Vec<usize>> = virt_kappas
            .iter()
            .map(|k| cs.virt_by_kap[k].iter().map(|&orb| virt_pos[orb]).collect())
            .collect();

        let max_j_core = cs.core_indices.iter().map(|&id| cs.orbs[id].j).fold(0.0_f64, f64::max);
        let max_j_virt = cs.virt_indices.iter().map(|&id| cs.orbs[id].j).fold(0.0_f64, f64::max);
        let j_hole_max = (2.0 * max_j_core).round() as usize;
        let j_ph_max = ((max_j_core + max_j_virt).round() as usize).max(j_hole_max);
        let stride_jh = j_hole_max + 1;
        let stride_jph = j_ph_max + 1;

        // 1. `t2_hh` and `oovv_hh` (parallelized over `ip`)
        let hh_per_ip = nv * stride_jh * n_ckap * n_ckap;
        let build_hh_ip = |ip: usize| -> MatPairSlice {
            let p = cs.virt_indices[ip];
            let op = &cs.orbs[p];
            let mut t_slice = vec![None; hh_per_ip];
            let mut g_slice = vec![None; hh_per_ip];
            for (iq, &q) in cs.virt_indices.iter().enumerate() {
                let oq = &cs.orbs[q];
                let par_pq = (op.l + oq.l) % 2;
                let j_lo = (op.j - oq.j).abs().round() as usize;
                let j_hi = (op.j + oq.j).round().min(j_hole_max as f64) as usize;
                for j_p in j_lo..=j_hi {
                    if p == q && !j_p.is_multiple_of(2) {
                        continue;
                    }
                    let jf = j_p as f64;
                    for (iki, &ki) in core_kappas.iter().enumerate() {
                        let (li, ji) = (l_from_kappa(ki), j_from_kappa(ki));
                        let vi = &ckap_orbs[iki];
                        for (ikj, &kj) in core_kappas.iter().enumerate() {
                            let (lj, jj) = (l_from_kappa(kj), j_from_kappa(kj));
                            if (li + lj) % 2 != par_pq
                                || jf < (ji - jj).abs() - 1e-9
                                || jf > ji + jj + 1e-9
                            {
                                continue;
                            }
                            let vj = &ckap_orbs[ikj];
                            let mut tm = Mat::<f64>::zeros(vi.len(), vj.len());
                            let mut gm = Mat::<f64>::zeros(vi.len(), vj.len());
                            let (mut t_nz, mut g_nz) = (false, false);
                            for (ii, &i_id) in vi.iter().enumerate() {
                                for (ij, &j_id) in vj.iter().enumerate() {
                                    let tv = unnorm_t2(&h, j_p, p, q, i_id, j_id);
                                    if tv.abs() > 1e-18 {
                                        tm[(ii, ij)] = tv;
                                        t_nz = true;
                                    }
                                    let gv = unnorm_oovv(&h, j_p, i_id, j_id, p, q);
                                    if gv.abs() > 1e-18 {
                                        gm[(ii, ij)] = gv;
                                        g_nz = true;
                                    }
                                }
                            }
                            let off = ((iq * stride_jh + j_p) * n_ckap + iki) * n_ckap + ikj;
                            if t_nz {
                                t_slice[off] = Some(tm);
                            }
                            if g_nz {
                                g_slice[off] = Some(gm);
                            }
                        }
                    }
                }
            }
            (t_slice, g_slice)
        };
        #[cfg(not(target_arch = "wasm32"))]
        let hh_chunks: Vec<_> = (0..nv).into_par_iter().map(build_hh_ip).collect();
        #[cfg(target_arch = "wasm32")]
        let hh_chunks: Vec<_> = (0..nv).map(build_hh_ip).collect();
        let mut t2_hh = Vec::with_capacity(nv * hh_per_ip);
        let mut oovv_hh = Vec::with_capacity(nv * hh_per_ip);
        for (ts, gs) in hh_chunks {
            t2_hh.extend(ts);
            oovv_hh.extend(gs);
        }

        // 2. `up_hc_p` (`W_{vo,hh}`) and `down_hc_p` (`g_{hh,ov}`) (parallelized over `ip`)
        let hc_per_ip = stride_jh * n_ckap * n_ckap * n_ckap;
        let build_hc_ip = |ip: usize| -> VecPairSlice {
            let p = cs.virt_indices[ip];
            let op = &cs.orbs[p];
            let mut u_slice = vec![None; hc_per_ip];
            let mut d_slice = vec![None; hc_per_ip];
            for (ikk, &kk) in core_kappas.iter().enumerate() {
                let (lk, jk) = (l_from_kappa(kk), j_from_kappa(kk));
                let vk = &ckap_orbs[ikk];
                let par_pk = (op.l + lk) % 2;
                let j_lo = (op.j - jk).abs().round() as usize;
                let j_hi = (op.j + jk).round().min(j_hole_max as f64) as usize;
                for j_h in j_lo..=j_hi {
                    let jf = j_h as f64;
                    let sw_pk = phase_i(op.j + jk - jf);
                    for (iki, &ki) in core_kappas.iter().enumerate() {
                        let (li, ji) = (l_from_kappa(ki), j_from_kappa(ki));
                        let vi = &ckap_orbs[iki];
                        for (ikj, &kj) in core_kappas.iter().enumerate() {
                            let (lj, jj) = (l_from_kappa(kj), j_from_kappa(kj));
                            if (li + lj) % 2 != par_pk
                                || jf < (ji - jj).abs() - 1e-9
                                || jf > ji + jj + 1e-9
                            {
                                continue;
                            }
                            let vj = &ckap_orbs[ikj];
                            let (ni, nj, nk) = (vi.len(), vj.len(), vk.len());
                            let mut uv = vec![0.0_f64; ni * nj * nk];
                            let mut dv = vec![0.0_f64; ni * nj * nk];
                            let (mut u_nz, mut d_nz) = (false, false);
                            for (ii, &i_id) in vi.iter().enumerate() {
                                for (ij, &j_id) in vj.iter().enumerate() {
                                    let base = (ii * nj + ij) * nk;
                                    for (ik, &k_id) in vk.iter().enumerate() {
                                        let u = sw_pk * unnorm_up_hc(&h, j_h, p, k_id, i_id, j_id);
                                        if u.abs() > 1e-18 {
                                            uv[base + ik] = u;
                                            u_nz = true;
                                        }
                                        let d =
                                            sw_pk * unnorm_down_hc(&h, j_h, p, k_id, i_id, j_id);
                                        if d.abs() > 1e-18 {
                                            dv[base + ik] = d;
                                            d_nz = true;
                                        }
                                    }
                                }
                            }
                            let off = ((j_h * n_ckap + iki) * n_ckap + ikj) * n_ckap + ikk;
                            if u_nz {
                                u_slice[off] = Some(uv);
                            }
                            if d_nz {
                                d_slice[off] = Some(dv);
                            }
                        }
                    }
                }
            }
            (u_slice, d_slice)
        };
        #[cfg(not(target_arch = "wasm32"))]
        let hc_chunks: Vec<_> = (0..nv).into_par_iter().map(build_hc_ip).collect();
        #[cfg(target_arch = "wasm32")]
        let hc_chunks: Vec<_> = (0..nv).map(build_hc_ip).collect();
        let mut up_hc_p = Vec::with_capacity(nv * hc_per_ip);
        let mut down_hc_p = Vec::with_capacity(nv * hc_per_ip);
        for (us, ds) in hc_chunks {
            up_hc_p.extend(us);
            down_hc_p.extend(ds);
        }

        // 3. `up_pp_pq` (`W_{vv,ov}`) and `down_pp_pq` (`g_{ov,vv}`) (parallelized over `ip`)
        let pp_per_ip = nv * stride_jph * n_ckap;
        let build_pp_ip = |ip: usize| -> MatPairSlice {
            let p = cs.virt_indices[ip];
            let op = &cs.orbs[p];
            let mut u_slice = vec![None; pp_per_ip];
            let mut d_slice = vec![None; pp_per_ip];
            for (iq, &q) in cs.virt_indices.iter().enumerate() {
                let oq = &cs.orbs[q];
                let par_pq = (op.l + oq.l) % 2;
                let j_lo = (op.j - oq.j).abs().round() as usize;
                let j_hi = (op.j + oq.j).round().min(j_ph_max as f64) as usize;
                for j_p in j_lo..=j_hi {
                    if p == q && !j_p.is_multiple_of(2) {
                        continue;
                    }
                    let jf = j_p as f64;
                    for (ikk, &kk) in core_kappas.iter().enumerate() {
                        let (lk, jk) = (l_from_kappa(kk), j_from_kappa(kk));
                        let vk = &ckap_orbs[ikk];
                        let nk = vk.len();
                        let mut um = Mat::<f64>::zeros(nv, nk);
                        let mut dm = Mat::<f64>::zeros(nv, nk);
                        let (mut u_nz, mut d_nz) = (false, false);
                        for (ir, &r_id) in cs.virt_indices.iter().enumerate() {
                            let or = &cs.orbs[r_id];
                            if (or.l + lk) % 2 != par_pq
                                || jf < (or.j - jk).abs() - 1e-9
                                || jf > or.j + jk + 1e-9
                            {
                                continue;
                            }
                            let sw_rk = phase_i(or.j + jk - jf);
                            for (ik, &k_id) in vk.iter().enumerate() {
                                let u = sw_rk * unnorm_up_pp(&h, j_p, p, q, r_id, k_id);
                                if u.abs() > 1e-18 {
                                    um[(ir, ik)] = u;
                                    u_nz = true;
                                }
                                let d = sw_rk * unnorm_down_pp(&h, j_p, p, q, r_id, k_id);
                                if d.abs() > 1e-18 {
                                    dm[(ir, ik)] = d;
                                    d_nz = true;
                                }
                            }
                        }
                        let off = (iq * stride_jph + j_p) * n_ckap + ikk;
                        if u_nz {
                            u_slice[off] = Some(um);
                        }
                        if d_nz {
                            d_slice[off] = Some(dm);
                        }
                    }
                }
            }
            (u_slice, d_slice)
        };
        #[cfg(not(target_arch = "wasm32"))]
        let pp_chunks: Vec<_> = (0..nv).into_par_iter().map(build_pp_ip).collect();
        #[cfg(target_arch = "wasm32")]
        let pp_chunks: Vec<_> = (0..nv).map(build_pp_ip).collect();
        let mut up_pp_pq = Vec::with_capacity(nv * pp_per_ip);
        let mut down_pp_pq = Vec::with_capacity(nv * pp_per_ip);
        for (us, ds) in pp_chunks {
            up_pp_pq.extend(us);
            down_pp_pq.extend(ds);
        }

        // 4. `w_oooo` (bare `<x l || g || i j>_{j_h}`; T2 ladder is handled in Step 2)
        let mut w_oooo = vec![None; stride_jh * n_ckap * n_ckap * n_ckap * nc];
        for j_h in 0..=j_hole_max {
            let jf = j_h as f64;
            for (ix, &x_id) in cs.core_indices.iter().enumerate() {
                let ox = &cs.orbs[x_id];
                for (ikl, &kl) in core_kappas.iter().enumerate() {
                    let (ll, jl) = (l_from_kappa(kl), j_from_kappa(kl));
                    if jf < (jl - ox.j).abs() - 1e-9 || jf > jl + ox.j + 1e-9 {
                        continue;
                    }
                    let vl = &ckap_orbs[ikl];
                    let par_lx = (ll + ox.l) % 2;
                    for (iki, &ki) in core_kappas.iter().enumerate() {
                        let (li, ji) = (l_from_kappa(ki), j_from_kappa(ki));
                        let vi = &ckap_orbs[iki];
                        for (ikj, &kj) in core_kappas.iter().enumerate() {
                            let (lj, jj) = (l_from_kappa(kj), j_from_kappa(kj));
                            if (li + lj) % 2 != par_lx
                                || jf < (ji - jj).abs() - 1e-9
                                || jf > ji + jj + 1e-9
                            {
                                continue;
                            }
                            let vj = &ckap_orbs[ikj];
                            let (ni, nj, nl) = (vi.len(), vj.len(), vl.len());
                            let mut buf = vec![0.0_f64; ni * nj * nl];
                            let mut nz = false;
                            for (ii, &i_id) in vi.iter().enumerate() {
                                for (ij, &j_id) in vj.iter().enumerate() {
                                    let base = (ii * nj + ij) * nl;
                                    for (il, &l_id) in vl.iter().enumerate() {
                                        let v = unnorm_g(&h, j_h, x_id, l_id, i_id, j_id);
                                        if v.abs() > 1e-18 {
                                            buf[base + il] = v;
                                            nz = true;
                                        }
                                    }
                                }
                            }
                            if nz {
                                let idx = (((j_h * n_ckap + iki) * n_ckap + ikj) * n_ckap + ikl)
                                    * nc
                                    + ix;
                                w_oooo[idx] = Some(buf);
                            }
                        }
                    }
                }
            }
        }

        // 5. `w_ov_ov` (`<x p || W || k r>_{j_2}` for `I_ph` term 1)
        let mut w_ov_ov = vec![None; nv * stride_jph * n_ckap * nc];
        for (ip, &p) in cs.virt_indices.iter().enumerate() {
            let op = &cs.orbs[p];
            for (ix, &x_id) in cs.core_indices.iter().enumerate() {
                let ox = &cs.orbs[x_id];
                let par_xp = (ox.l + op.l) % 2;
                let j_lo = (ox.j - op.j).abs().round() as usize;
                let j_hi = (ox.j + op.j).round().min(j_ph_max as f64) as usize;
                for j_2 in j_lo..=j_hi {
                    let jf = j_2 as f64;
                    for (ikk, &kk) in core_kappas.iter().enumerate() {
                        let (lk, jk) = (l_from_kappa(kk), j_from_kappa(kk));
                        let vk = &ckap_orbs[ikk];
                        let nk = vk.len();
                        let mut mat = Mat::<f64>::zeros(nv, nk);
                        let mut nz = false;
                        for (ir, &r_id) in cs.virt_indices.iter().enumerate() {
                            let or = &cs.orbs[r_id];
                            if (or.l + lk) % 2 != par_xp
                                || jf < (or.j - jk).abs() - 1e-9
                                || jf > or.j + jk + 1e-9
                            {
                                continue;
                            }
                            for (ik, &k_id) in vk.iter().enumerate() {
                                let v = unnorm_g(&h, j_2, x_id, p, k_id, r_id);
                                if v.abs() > 1e-18 {
                                    mat[(ir, ik)] = v;
                                    nz = true;
                                }
                            }
                        }
                        if nz {
                            let idx = ((ip * stride_jph + j_2) * n_ckap + ikk) * nc + ix;
                            w_ov_ov[idx] = Some(mat);
                        }
                    }
                }
            }
        }

        // 6. Precompute `g_ph_hc`, `gpp_ph`, and `t2_ph` ONCE in parallel over `k in 0..=j_ph_max`.
        let build_k = |k: usize| {
            let kf = k as f64;
            let fac_k = (2 * k + 1) as f64;

            // (a) `g_ph_hc[iki * n_ckap + ikk]` -> `Vec<(ikl, ip, Mat(nk * ni, nl))>`
            let mut g_hc_k: Vec<Vec<(usize, usize, Mat<f64>)>> =
                (0..n_ckap * n_ckap).map(|_| Vec::new()).collect();
            for iki in 0..n_ckap {
                let ji = j_from_kappa(core_kappas[iki]);
                let ni = ckap_orbs[iki].len();
                for ikk in 0..n_ckap {
                    let jk = j_from_kappa(core_kappas[ikk]);
                    let nk = ckap_orbs[ikk].len();
                    if k < (ji - jk).abs().round() as usize || k > (ji + jk).round() as usize {
                        continue;
                    }
                    let bucket = &mut g_hc_k[iki * n_ckap + ikk];
                    for ip in 0..nv {
                        let jp = cs.orbs[cs.virt_indices[ip]].j;
                        for ikl in 0..n_ckap {
                            let jl = j_from_kappa(core_kappas[ikl]);
                            if k < (jp - jl).abs().round() as usize
                                || k > (jp + jl).round() as usize
                            {
                                continue;
                            }
                            let nl = ckap_orbs[ikl].len();
                            let mut acc = Mat::<f64>::zeros(nk * ni, nl);
                            let mut nz = false;
                            let j2_lo = (ji - jl).abs().max((jk - jp).abs()).round() as usize;
                            let j2_hi =
                                (ji + jl).min(jk + jp).round().min(j_hole_max as f64) as usize;
                            for j2 in j2_lo..=j2_hi {
                                let hc_i = (((ip * stride_jh + j2) * n_ckap + iki) * n_ckap + ikl)
                                    * n_ckap
                                    + ikk;
                                let Some(g_vec) = down_hc_p[hc_i].as_deref() else { continue };
                                let j2f = j2 as f64;
                                let w6 = wigner6j(jk, jp, j2f, jl, ji, kf);
                                if w6 == 0.0 {
                                    continue;
                                }
                                let wt = -phase_i(ji + jl + j2f + kf) * (2 * j2 + 1) as f64 * w6;
                                for ii in 0..ni {
                                    for il in 0..nl {
                                        let base = (ii * nl + il) * nk;
                                        for ik in 0..nk {
                                            let val = wt * g_vec[base + ik];
                                            if val != 0.0 {
                                                acc[(ik * ni + ii, il)] += val;
                                                nz = true;
                                            }
                                        }
                                    }
                                }
                            }
                            if nz {
                                bucket.push((ikl, ip, acc));
                            }
                        }
                    }
                }
            }

            // (b) `gpp_ph`: single dense matrix `Mat(nv * nv, cols.len())` with `fac_k` folded in.
            let mut cols_k: Vec<(usize, usize, usize)> = Vec::new();
            let mut col_data: Vec<Vec<(usize, f64)>> = Vec::new();
            for iq in 0..nv {
                let jq = cs.orbs[cs.virt_indices[iq]].j;
                for ikk in 0..n_ckap {
                    let jk = j_from_kappa(core_kappas[ikk]);
                    if k < (jq - jk).abs().round() as usize || k > (jq + jk).round() as usize {
                        continue;
                    }
                    let nk = ckap_orbs[ikk].len();
                    let mut per_ik: Vec<Vec<(usize, f64)>> = (0..nk).map(|_| Vec::new()).collect();
                    for ir in 0..nv {
                        let jr = cs.orbs[cs.virt_indices[ir]].j;
                        let j_lo = (jr - jq).abs().round() as usize;
                        let j_hi = (jr + jq).round().min(j_ph_max as f64) as usize;
                        let mut acc = vec![0.0_f64; nv * nk];
                        let mut any_ir = false;
                        for j_p in j_lo..=j_hi {
                            if ir == iq && !j_p.is_multiple_of(2) {
                                continue;
                            }
                            let pp_i = ((ir * nv + iq) * stride_jph + j_p) * n_ckap + ikk;
                            let Some(g_mat) = down_pp_pq[pp_i].as_ref() else { continue };
                            let jpf = j_p as f64;
                            for ip in 0..nv {
                                let jp = cs.orbs[cs.virt_indices[ip]].j;
                                if k < (jr - jp).abs().round() as usize
                                    || k > (jr + jp).round() as usize
                                {
                                    continue;
                                }
                                let w6 = wigner6j(jr, jq, jpf, jk, jp, kf);
                                if w6 == 0.0 {
                                    continue;
                                }
                                let wt = fac_k
                                    * (2 * j_p + 1) as f64
                                    * phase_i(jk + jp - jpf)
                                    * phase_i(jq + jp + jpf + kf)
                                    * phase_i(jk - jq)
                                    * w6;
                                let row = ip * nk;
                                for ik in 0..nk {
                                    let val = wt * g_mat[(ip, ik)];
                                    if val != 0.0 {
                                        acc[row + ik] += val;
                                        any_ir = true;
                                    }
                                }
                            }
                        }
                        if any_ir {
                            for ip in 0..nv {
                                let r_idx = ir * nv + ip;
                                let base = ip * nk;
                                for (ik, bucket) in per_ik.iter_mut().enumerate() {
                                    let v = acc[base + ik];
                                    if v.abs() > 1e-18 {
                                        bucket.push((r_idx, v));
                                    }
                                }
                            }
                        }
                    }
                    for (ik, entries) in per_ik.into_iter().enumerate() {
                        if !entries.is_empty() {
                            cols_k.push((iq, ikk, ik));
                            col_data.push(entries);
                        }
                    }
                }
            }
            let gpp_k = if cols_k.is_empty() {
                None
            } else {
                let mut mat = Mat::<f64>::zeros(nv * nv, cols_k.len());
                for (c, entries) in col_data.iter().enumerate() {
                    for &(r_idx, val) in entries {
                        mat[(r_idx, c)] = val;
                    }
                }
                Some((cols_k, mat))
            };

            // (c) `t2_ph[ikl * nv + iq]` -> `Vec<(ip, iki, Mat(ni, nl))>`
            let mut t2_ph_k: Vec<Vec<(usize, usize, Mat<f64>)>> =
                (0..n_ckap * nv).map(|_| Vec::new()).collect();
            for ikl in 0..n_ckap {
                let jl = j_from_kappa(core_kappas[ikl]);
                let nl = ckap_orbs[ikl].len();
                for iq in 0..nv {
                    let jq = cs.orbs[cs.virt_indices[iq]].j;
                    if k < (jq - jl).abs().round() as usize || k > (jq + jl).round() as usize {
                        continue;
                    }
                    let bucket = &mut t2_ph_k[ikl * nv + iq];
                    for ip in 0..nv {
                        let js = cs.orbs[cs.virt_indices[ip]].j;
                        let jr_lo = if ip == iq { 0 } else { (js - jq).abs().round() as usize };
                        let jr_hi = (js + jq).round().min(j_hole_max as f64) as usize;
                        for iki in 0..n_ckap {
                            let ji = j_from_kappa(core_kappas[iki]);
                            if k < (ji - js).abs().round() as usize
                                || k > (ji + js).round() as usize
                            {
                                continue;
                            }
                            let ni = ckap_orbs[iki].len();
                            let mut acc = Mat::<f64>::zeros(ni, nl);
                            let mut nz = false;
                            for j_r in jr_lo..=jr_hi {
                                if ip == iq && !j_r.is_multiple_of(2) {
                                    continue;
                                }
                                let hh_i = (((ip * nv + iq) * stride_jh + j_r) * n_ckap + iki)
                                    * n_ckap
                                    + ikl;
                                let Some(t_mat) = t2_hh[hh_i].as_ref() else { continue };
                                let jrf = j_r as f64;
                                let w6 = wigner6j(ji, jl, jrf, jq, js, kf);
                                if w6 == 0.0 {
                                    continue;
                                }
                                let wt = (2 * j_r + 1) as f64 * phase_i(jl + js + jrf + kf) * w6;
                                for c in 0..nl {
                                    for r in 0..ni {
                                        let val = wt * t_mat[(r, c)];
                                        if val != 0.0 {
                                            acc[(r, c)] += val;
                                            nz = true;
                                        }
                                    }
                                }
                            }
                            if nz {
                                bucket.push((ip, iki, acc));
                            }
                        }
                    }
                }
            }

            (g_hc_k, gpp_k, t2_ph_k)
        };
        #[cfg(not(target_arch = "wasm32"))]
        let ph_all: Vec<_> = (0..=j_ph_max).into_par_iter().map(build_k).collect();
        #[cfg(target_arch = "wasm32")]
        let ph_all: Vec<_> = (0..=j_ph_max).map(build_k).collect();
        let mut g_ph_hc = Vec::with_capacity(stride_jph);
        let mut gpp_ph = Vec::with_capacity(stride_jph);
        let mut t2_ph = Vec::with_capacity(stride_jph);
        for (a, b, c) in ph_all {
            g_ph_hc.push(a);
            gpp_ph.push(b);
            t2_ph.push(c);
        }

        Self {
            cs,
            h,
            core_kappas,
            ckap_orbs,
            ckap_energies,
            ckap_of_orb,
            cpos_of_orb,
            core_pos_of_orb,
            core_off,
            n_core_total,
            virt_kappas,
            vkap_ips,
            virt_pos,
            nc,
            nv,
            n_ckap,
            j_hole_max,
            j_ph_max,
            t2_hh,
            oovv_hh,
            up_hc_p,
            down_hc_p,
            up_pp_pq,
            down_pp_pq,
            w_oooo,
            w_ov_ov,
            g_ph_hc,
            gpp_ph,
            t2_ph,
        }
    }
}

/// Flat `2h1p` amplitudes keyed by `((ip_virt * stride_jh + j_h) * n_ckap + iki) * n_ckap + ikj`.
struct FlatIp2h1p {
    stride_jh: usize,
    n_ckap: usize,
    data: Vec<Option<Mat<f64>>>,
    active: Vec<(usize, usize, usize, usize)>,
}

impl FlatIp2h1p {
    #[inline]
    fn idx(&self, ip: usize, j_h: usize, iki: usize, ikj: usize) -> usize {
        ((ip * self.stride_jh + j_h) * self.n_ckap + iki) * self.n_ckap + ikj
    }

    #[inline]
    fn get(&self, ip: usize, j_h: usize, iki: usize, ikj: usize) -> Option<&Mat<f64>> {
        if j_h >= self.stride_jh {
            return None;
        }
        self.data[self.idx(ip, j_h, iki, ikj)].as_ref()
    }
}

/// Flat `I_hh` intermediate indexed by `((j_h * n_ckap + iki) * n_ckap + ikj) * n_ckap + ikl`.
struct FlatIhh {
    stride_jh: usize,
    n_ckap: usize,
    data: Vec<Option<Vec<f64>>>,
}

impl FlatIhh {
    fn new(v: &IpTriplesVertices<'_>) -> Self {
        let stride_jh = v.j_hole_max + 1;
        let n_ckap = v.n_ckap;
        Self { stride_jh, n_ckap, data: vec![None; stride_jh * n_ckap * n_ckap * n_ckap] }
    }

    #[inline]
    fn idx(&self, j_h: usize, iki: usize, ikj: usize, ikl: usize) -> usize {
        ((j_h * self.n_ckap + iki) * self.n_ckap + ikj) * self.n_ckap + ikl
    }

    #[inline]
    fn get(&self, j_h: usize, iki: usize, ikj: usize, ikl: usize) -> Option<&[f64]> {
        if j_h >= self.stride_jh {
            return None;
        }
        self.data[self.idx(j_h, iki, ikj, ikl)].as_deref()
    }

    #[inline]
    fn entry_mut(
        &mut self,
        j_h: usize,
        iki: usize,
        ikj: usize,
        ikl: usize,
        len: usize,
    ) -> &mut [f64] {
        let i = self.idx(j_h, iki, ikj, ikl);
        self.data[i].get_or_insert_with(|| vec![0.0; len]).as_mut_slice()
    }

    fn add_scaled(&mut self, scale: f64, other: &Self) {
        if scale == 0.0 {
            return;
        }
        for (dst_slot, src_slot) in self.data.iter_mut().zip(&other.data) {
            if let Some(src) = src_slot {
                let dst = dst_slot.get_or_insert_with(|| vec![0.0; src.len()]);
                for (d, &s) in dst.iter_mut().zip(src) {
                    *d += scale * s;
                }
            }
        }
    }
}

/// Flat `I_ph` intermediate indexed by `(ip * stride_jph + j_2) * n_ckap + ikk` -> `Mat(nv, nk)`.
struct FlatIph {
    stride_jph: usize,
    n_ckap: usize,
    nv: usize,
    data: Vec<Option<Mat<f64>>>,
}

impl FlatIph {
    fn new(v: &IpTriplesVertices<'_>) -> Self {
        let stride_jph = v.j_ph_max + 1;
        let n_ckap = v.n_ckap;
        Self { stride_jph, n_ckap, nv: v.nv, data: vec![None; v.nv * stride_jph * n_ckap] }
    }

    #[inline]
    fn idx(&self, ip: usize, j_2: usize, ikk: usize) -> usize {
        (ip * self.stride_jph + j_2) * self.n_ckap + ikk
    }

    #[inline]
    fn get(&self, ip: usize, j_2: usize, ikk: usize) -> Option<&Mat<f64>> {
        if j_2 >= self.stride_jph {
            return None;
        }
        self.data[self.idx(ip, j_2, ikk)].as_ref()
    }

    #[inline]
    fn entry_mut(&mut self, ip: usize, j_2: usize, ikk: usize, nk: usize) -> &mut Mat<f64> {
        let i = self.idx(ip, j_2, ikk);
        let nv = self.nv;
        self.data[i].get_or_insert_with(|| Mat::zeros(nv, nk))
    }

    fn add_scaled(&mut self, scale: f64, other: &Self) {
        if scale == 0.0 {
            return;
        }
        for (dst_slot, src_slot) in self.data.iter_mut().zip(&other.data) {
            if let Some(src) = src_slot {
                let (nr, nc) = (src.nrows(), src.ncols());
                let dst = dst_slot.get_or_insert_with(|| Mat::zeros(nr, nc));
                for c in 0..nc {
                    for r in 0..nr {
                        dst[(r, c)] += scale * src[(r, c)];
                    }
                }
            }
        }
    }
}

fn unpack_ip_vec(
    v: &IpTriplesVertices<'_>,
    kap_x: i32,
    singles: &[usize],
    pairs: &[PairState],
    amp: &[f64],
) -> (Vec<(usize, f64)>, FlatIp2h1p) {
    let cs = v.cs;
    let jx = j_from_kappa(kap_x);
    let hat_jx = hat(jx);
    let n1 = singles.len();
    let r1: Vec<(usize, f64)> = singles
        .iter()
        .zip(&amp[..n1])
        .filter_map(|(&orb, &val)| (val.abs() > 1e-18).then_some((orb, val)))
        .collect();
    let stride_jh = v.j_hole_max + 1;
    let n_ckap = v.n_ckap;
    let mut data = vec![None; v.nv * stride_jh * n_ckap * n_ckap];
    let mut active = Vec::new();
    for (s, &val) in pairs.iter().zip(&amp[n1..]) {
        if val.abs() <= 1e-18 {
            continue;
        }
        let jh = s.pair;
        let ip = v.virt_pos[s.p];
        let iki = v.ckap_of_orb[s.i];
        let ikj = v.ckap_of_orb[s.j];
        let ii = v.cpos_of_orb[s.i];
        let ij = v.cpos_of_orb[s.j];
        let ni = v.ckap_orbs[iki].len();
        let nj = v.ckap_orbs[ikj].len();
        // Match `IpMatrix::spin_amplitudes` (s.norm = hat(K) / (hat(j_x) * sqrt(1 + delta_ij)))
        let u = phase_i(cs.orbs[s.p].j + jx - jh as f64) * val * hat_jx
            / (hat(jh as f64) * pair_norm(s.i, s.j));
        let idx1 = ((ip * stride_jh + jh) * n_ckap + iki) * n_ckap + ikj;
        if data[idx1].is_none() {
            data[idx1] = Some(Mat::zeros(ni, nj));
            active.push((ip, jh, iki, ikj));
        }
        data[idx1].as_mut().unwrap()[(ii, ij)] = u;
        if s.i != s.j {
            let ex = -phase_i(cs.orbs[s.i].j + cs.orbs[s.j].j - jh as f64);
            let idx2 = ((ip * stride_jh + jh) * n_ckap + ikj) * n_ckap + iki;
            if data[idx2].is_none() {
                data[idx2] = Some(Mat::zeros(nj, ni));
                active.push((ip, jh, ikj, iki));
            }
            data[idx2].as_mut().unwrap()[(ij, ii)] = ex * u;
        }
    }
    (r1, FlatIp2h1p { stride_jh, n_ckap, data, active })
}

/// Build the `R1`-only intermediates (Steps 1, 2, 3, 7) once per active `1h` orbital `x_id`.
fn build_ip_r1_intermediates(
    v: &IpTriplesVertices<'_>,
    kap_x: i32,
    x_id: usize,
) -> (FlatIhh, FlatIph) {
    let cs = v.cs;
    let nv = v.nv;
    let n_ckap = v.n_ckap;
    let jx = j_from_kappa(kap_x);
    let lx = l_from_kappa(kap_x);
    let ix = v.core_pos_of_orb[x_id];
    let mut i_hh = FlatIhh::new(v);
    let mut i_ph = FlatIph::new(v);

    // 1. `I_hh`: `W_oooo * R1`
    for j_h in 0..=v.j_hole_max {
        for iki in 0..n_ckap {
            for ikj in 0..n_ckap {
                for ikl in 0..n_ckap {
                    let idx = v.w_oooo_idx(j_h, iki, ikj, ikl, ix);
                    if let Some(buf) = v.w_oooo[idx].as_deref() {
                        let dst = i_hh.entry_mut(j_h, iki, ikj, ikl, buf.len());
                        dst.copy_from_slice(buf);
                    }
                }
            }
        }
    }

    // 2. `I_hh`: `0.5 * sum_{p,q} (g_oovv(x, l; p, q) * R1(x)) * T2(p, q; i, j)`
    for ip in 0..nv {
        let op = &cs.orbs[cs.virt_indices[ip]];
        for iq in ip..nv {
            let oq = &cs.orbs[cs.virt_indices[iq]];
            let sym = if ip == iq { 0.5 } else { 1.0 };
            let j_lo = (op.j - oq.j).abs().round() as usize;
            let j_hi = (op.j + oq.j).round().min(v.j_hole_max as f64) as usize;
            for j_h in j_lo..=j_hi {
                if ip == iq && !j_h.is_multiple_of(2) {
                    continue;
                }
                let jf = j_h as f64;
                for (ikl, &kl) in v.core_kappas.iter().enumerate() {
                    let (ll, jl) = (l_from_kappa(kl), j_from_kappa(kl));
                    if (ll + lx) % 2 != (op.l + oq.l) % 2
                        || jf < (jl - jx).abs() - 1e-9
                        || jf > jl + jx + 1e-9
                    {
                        continue;
                    }
                    let nl = v.ckap_orbs[ikl].len();
                    let mut gr1 = vec![0.0_f64; nl];
                    let mut any = false;
                    for (il, &l_id) in v.ckap_orbs[ikl].iter().enumerate() {
                        let g = unnorm_oovv(
                            &v.h,
                            j_h,
                            x_id,
                            l_id,
                            cs.virt_indices[ip],
                            cs.virt_indices[iq],
                        );
                        if g.abs() > 1e-18 {
                            gr1[il] = sym * g;
                            any = true;
                        }
                    }
                    if !any {
                        continue;
                    }
                    for iki in 0..n_ckap {
                        let ni = v.ckap_orbs[iki].len();
                        for ikj in 0..n_ckap {
                            let Some(tm) = v.t2_hh(ip, iq, j_h, iki, ikj) else { continue };
                            let nj = v.ckap_orbs[ikj].len();
                            let dst = i_hh.entry_mut(j_h, iki, ikj, ikl, ni * nj * nl);
                            for ii in 0..ni {
                                for ij in 0..nj {
                                    let tv = tm[(ii, ij)];
                                    if tv != 0.0 {
                                        let base = (ii * nj + ij) * nl;
                                        for (il, &gv) in gr1.iter().enumerate() {
                                            dst[base + il] += tv * gv;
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

    // 3. `I_ph`: `W_ov_ov * R1`
    for ip in 0..nv {
        for j_2 in 0..=v.j_ph_max {
            for ikk in 0..n_ckap {
                let idx = v.w_ov_ov_idx(ip, j_2, ikk, ix);
                if let Some(mat) = v.w_ov_ov[idx].as_ref() {
                    let nk = mat.ncols();
                    let dst = i_ph.entry_mut(ip, j_2, ikk, nk);
                    for c in 0..nk {
                        for r in 0..nv {
                            dst[(r, c)] += mat[(r, c)];
                        }
                    }
                }
            }
        }
    }

    // 7. `I_ph`: `(g_oovv * R1) * T2` using precomputed `v.t2_ph`
    for ir in 0..nv {
        let or = &cs.orbs[cs.virt_indices[ir]];
        for iq in 0..nv {
            let oq = &cs.orbs[cs.virt_indices[iq]];
            let j_lo = (or.j - oq.j).abs().round() as usize;
            let j_hi = (or.j + oq.j).round().min(v.j_hole_max as f64) as usize;
            for (ikl, &kl) in v.core_kappas.iter().enumerate() {
                let (ll, jl) = (l_from_kappa(kl), j_from_kappa(kl));
                if (ll + lx) % 2 != (or.l + oq.l) % 2 {
                    continue;
                }
                let nl = v.ckap_orbs[ikl].len();
                let k_lo = ((or.j - jx).abs().max((oq.j - jl).abs())).round() as usize;
                let k_hi = ((or.j + jx).min(oq.j + jl)).round().min(v.j_ph_max as f64) as usize;
                if k_lo > k_hi {
                    continue;
                }
                let n_k = k_hi - k_lo + 1;
                let mut gr1_k = vec![0.0_f64; n_k * nl];
                let mut k_nz = vec![false; n_k];
                let mut any_k = false;
                for j_p in j_lo..=j_hi {
                    if ir == iq && !j_p.is_multiple_of(2) {
                        continue;
                    }
                    let jpf = j_p as f64;
                    let mut gr1_j = vec![0.0_f64; nl];
                    let mut any = false;
                    for (il, &l_id) in v.ckap_orbs[ikl].iter().enumerate() {
                        let g = unnorm_oovv(
                            &v.h,
                            j_p,
                            x_id,
                            l_id,
                            cs.virt_indices[ir],
                            cs.virt_indices[iq],
                        );
                        if g.abs() > 1e-18 {
                            gr1_j[il] = g;
                            any = true;
                        }
                    }
                    if !any {
                        continue;
                    }
                    for k in k_lo..=k_hi {
                        let w6 = wigner6j(or.j, oq.j, jpf, jl, jx, k as f64);
                        if w6 == 0.0 {
                            continue;
                        }
                        let wt = (2 * j_p + 1) as f64
                            * phase_i(oq.j + jx + jpf + k as f64)
                            * phase_i(jl - oq.j)
                            * w6;
                        let off = (k - k_lo) * nl;
                        for (il, &g) in gr1_j.iter().enumerate() {
                            gr1_k[off + il] += wt * g;
                        }
                        k_nz[k - k_lo] = true;
                        any_k = true;
                    }
                }
                if !any_k {
                    continue;
                }
                for k in k_lo..=k_hi {
                    if !k_nz[k - k_lo] {
                        continue;
                    }
                    let t_bucket = &v.t2_ph[k][ikl * nv + iq];
                    if t_bucket.is_empty() {
                        continue;
                    }
                    let gv = &gr1_k[(k - k_lo) * nl..(k - k_lo + 1) * nl];
                    let fac_k = (2 * k + 1) as f64;
                    let kf = k as f64;
                    for (ip, iki, tm) in t_bucket {
                        let jp = cs.orbs[cs.virt_indices[*ip]].j;
                        let ji = j_from_kappa(v.core_kappas[*iki]);
                        let j2_lo = (ji - or.j).abs().max((jx - jp).abs()).round() as usize;
                        let j2_hi =
                            (ji + or.j).min(jx + jp).round().min(v.j_ph_max as f64) as usize;
                        if j2_lo > j2_hi {
                            continue;
                        }
                        let ni = tm.nrows();
                        let mut m_k = vec![0.0_f64; ni];
                        for ii in 0..ni {
                            let mut dot = 0.0;
                            for (il, &g) in gv.iter().enumerate() {
                                dot += g * tm[(ii, il)];
                            }
                            m_k[ii] = fac_k * dot;
                        }
                        for j2 in j2_lo..=j2_hi {
                            let j2f = j2 as f64;
                            let w6 = wigner6j(or.j, ji, j2f, jp, jx, kf);
                            if w6 == 0.0 {
                                continue;
                            }
                            let wt = phase_i(ji + jp)
                                * phase_i(ji + or.j - j2f)
                                * phase_i(jx + jp - j2f)
                                * w6;
                            let dst = i_ph.entry_mut(*ip, j2, *iki, ni);
                            for (ii, &val) in m_k.iter().enumerate() {
                                dst[(ir, ii)] += wt * val;
                            }
                        }
                    }
                }
            }
        }
    }

    (i_hh, i_ph)
}

type R2PhTable = Vec<Option<Vec<Option<Mat<f64>>>>>;

/// Build the 1-destroy `R`-side intermediates `I_hh` and `I_ph` (Steps 1-5, 7) for one right `IP`
/// vector, returning `r2_ph` so Step 6 (`gpp_mat * r2_mat`) can be batched across all right vectors.
fn build_ip_intermediates_no_step6(
    v: &IpTriplesVertices<'_>,
    kap_x: i32,
    r1_active: &[(usize, f64)],
    r1_cache: &[(usize, FlatIhh, FlatIph)],
    r2_j: &FlatIp2h1p,
) -> (FlatIhh, FlatIph, Option<R2PhTable>) {
    let cs = v.cs;
    let nv = v.nv;
    let n_ckap = v.n_ckap;
    let jx = j_from_kappa(kap_x);
    let mut i_hh = FlatIhh::new(v);
    let mut i_ph = FlatIph::new(v);

    // Steps 1, 2, 3, 7 from hoisted `R1` intermediates.
    for &(x_id, rv) in r1_active {
        if let Some((_, r1_hh, r1_ph)) = r1_cache.iter().find(|(id, _, _)| *id == x_id) {
            i_hh.add_scaled(rv, r1_hh);
            i_ph.add_scaled(rv, r1_ph);
        }
    }

    if r2_j.active.is_empty() {
        return (i_hh, i_ph, None);
    }

    let k_max = ((jx + v.core_kappas.iter().map(|&k| j_from_kappa(k)).fold(0.0_f64, f64::max))
        .round() as usize)
        .max(v.j_hole_max)
        .min(v.j_ph_max);

    // Build flat `r2_ph[k]` indexed by `(ikj * n_ckap + ikl) * nv + ip` once for Steps 4 & 6.
    let r2_ph_stride = n_ckap * n_ckap * nv;
    let mut r2_ph: Vec<Option<Vec<Option<Mat<f64>>>>> = (0..=v.j_ph_max).map(|_| None).collect();
    for &(ip, j2, ikj, ikl) in &r2_j.active {
        let r_mat = r2_j.get(ip, j2, ikj, ikl).unwrap();
        let jp = cs.orbs[cs.virt_indices[ip]].j;
        let jj = j_from_kappa(v.core_kappas[ikj]);
        let jl = j_from_kappa(v.core_kappas[ikl]);
        let j2f = j2 as f64;
        let (nj, nl) = (r_mat.nrows(), r_mat.ncols());
        let k_lo = ((jj - jx).abs().max((jp - jl).abs())).round() as usize;
        let k_hi = ((jj + jx).min(jp + jl)).round().min(v.j_ph_max as f64) as usize;
        for k in k_lo..=k_hi {
            let w6 = wigner6j(jj, jl, j2f, jp, jx, k as f64);
            if w6 == 0.0 {
                continue;
            }
            let wt = phase_i(jx + jl + j2f + k as f64) * (2 * j2 + 1) as f64 * w6;
            let k_vec = r2_ph[k].get_or_insert_with(|| vec![None; r2_ph_stride]);
            let slot = (ikj * n_ckap + ikl) * nv + ip;
            let dst = k_vec[slot].get_or_insert_with(|| Mat::zeros(nj, nl));
            for c in 0..nl {
                for r in 0..nj {
                    dst[(r, c)] += wt * r_mat[(r, c)];
                }
            }
        }
    }

    // 4. `I_hh`: `down_hc * R2` using precomputed `v.g_ph_hc`
    for k in 0..=k_max {
        let Some(r2_ph_k) = r2_ph[k].as_deref() else { continue };
        let fac_k = (2 * k + 1) as f64;
        let kf = k as f64;
        let g_k = &v.g_ph_hc[k];
        for iki in 0..n_ckap {
            let ni = v.ckap_orbs[iki].len();
            let ji = j_from_kappa(v.core_kappas[iki]);
            for ikk in 0..n_ckap {
                let g_bucket = &g_k[iki * n_ckap + ikk];
                if g_bucket.is_empty() {
                    continue;
                }
                let nk = v.ckap_orbs[ikk].len();
                let jk = j_from_kappa(v.core_kappas[ikk]);
                for ikj in 0..n_ckap {
                    let nj = v.ckap_orbs[ikj].len();
                    let jj = j_from_kappa(v.core_kappas[ikj]);
                    let mut m_k = Mat::<f64>::zeros(nk * ni, nj);
                    let mut any = false;
                    for (ikl, ip, gm) in g_bucket {
                        let slot = (ikj * n_ckap + *ikl) * nv + *ip;
                        let Some(rm) = r2_ph_k[slot].as_ref() else { continue };
                        crate::linalg::matmul_tr_b_add(&mut m_k, fac_k, gm, rm);
                        any = true;
                    }
                    if !any {
                        continue;
                    }
                    let jh_lo = (jk - jj).abs().round() as usize;
                    let jh_hi = (jk + jj).round().min(v.j_hole_max as f64) as usize;
                    for j_h in jh_lo..=jh_hi {
                        let jhf = j_h as f64;
                        if jhf < (ji - jx).abs() - 1e-9 || jhf > ji + jx + 1e-9 {
                            continue;
                        }
                        let w6 = wigner6j(jk, jj, jhf, jx, ji, kf);
                        if w6 == 0.0 {
                            continue;
                        }
                        let wt = -phase_i(jj + jx) * w6;
                        let ex = -phase_i(jk + jj - jhf);
                        {
                            let d1 = i_hh.entry_mut(j_h, ikk, ikj, iki, nk * nj * ni);
                            for ik in 0..nk {
                                for ii in 0..ni {
                                    let r_ki = ik * ni + ii;
                                    for ij in 0..nj {
                                        d1[(ik * nj + ij) * ni + ii] += wt * m_k[(r_ki, ij)];
                                    }
                                }
                            }
                        }
                        {
                            let d2 = i_hh.entry_mut(j_h, ikj, ikk, iki, nj * nk * ni);
                            for ik in 0..nk {
                                for ii in 0..ni {
                                    let r_ki = ik * ni + ii;
                                    for ij in 0..nj {
                                        d2[(ij * nk + ik) * ni + ii] += ex * wt * m_k[(r_ki, ij)];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // 5. `I_ph`: `down_hc * R2` (`0.5 * sum_{i,j} r2_j(i,j; p) * down_hc_p(i,j; r, k)`)
    for &(ip, j_h, iki, ikj) in &r2_j.active {
        let r_mat = r2_j.get(ip, j_h, iki, ikj).unwrap();
        let (ni, nj) = (r_mat.nrows(), r_mat.ncols());
        for ir in 0..nv {
            for ikk in 0..n_ckap {
                let Some(g_vec) = v.down_hc_p(ir, j_h, iki, ikj, ikk) else { continue };
                let nk = v.ckap_orbs[ikk].len();
                let dst = i_ph.entry_mut(ip, j_h, ikk, nk);
                for ik in 0..nk {
                    let mut acc = 0.0;
                    for ii in 0..ni {
                        for ij in 0..nj {
                            acc += r_mat[(ii, ij)] * g_vec[(ii * nj + ij) * nk + ik];
                        }
                    }
                    dst[(ir, ik)] += 0.5 * acc;
                }
            }
        }
    }

    (i_hh, i_ph, Some(r2_ph))
}

/// Step 6 of `build_ip_intermediates`: apply `I_ph += down_pp * R2` batched across right vectors
/// per angular rank `k` so each `gpp_mat` is read once per chunk instead of once per vector.
fn apply_step6_batched(
    v: &IpTriplesVertices<'_>,
    kap_x: i32,
    r2_ph_all: &[Option<R2PhTable>],
    i_ph_all: &mut [FlatIph],
) {
    let total_r = r2_ph_all.len();
    if total_r == 0 || v.n_core_total == 0 {
        return;
    }
    let cs = v.cs;
    let nv = v.nv;
    let n_ckap = v.n_ckap;
    let jx = j_from_kappa(kap_x);
    let bytes_per_vec = (nv * nv).saturating_mul(v.n_core_total).saturating_mul(8).max(1);
    let batch_r = (32_000_000 / bytes_per_vec).clamp(1, total_r);

    for k in 0..=v.j_ph_max {
        let Some((cols_k, gpp_mat)) = v.gpp_ph[k].as_ref() else {
            continue;
        };
        let n_cols = cols_k.len();
        if n_cols == 0 {
            continue;
        }
        let kf = k as f64;
        for start in (0..total_r).step_by(batch_r) {
            let end = (start + batch_r).min(total_r);
            let chunk_len = end - start;
            let mut active_pos: Vec<Option<usize>> = vec![None; chunk_len];
            let mut active_vecs: Vec<(usize, &[Option<Mat<f64>>])> = Vec::new();
            for (local_idx, r2_opt) in r2_ph_all[start..end].iter().enumerate() {
                if let Some(r2_ph_k) = r2_opt.as_ref().and_then(|t| t[k].as_deref()) {
                    active_pos[local_idx] = Some(active_vecs.len());
                    active_vecs.push((local_idx, r2_ph_k));
                }
            }
            if active_vecs.is_empty() {
                continue;
            }
            let n_act = active_vecs.len();
            let mut r2_mat = Mat::<f64>::zeros(n_cols, n_act * v.n_core_total);
            let mut any_r = false;
            for (bi, &(_, r2_ph_k)) in active_vecs.iter().enumerate() {
                let col_base = bi * v.n_core_total;
                for (c, &(iq, ikk, ik)) in cols_k.iter().enumerate() {
                    for iki in 0..n_ckap {
                        let slot = (iki * n_ckap + ikk) * nv + iq;
                        if let Some(rm) = r2_ph_k[slot].as_ref() {
                            let off = col_base + v.core_off[iki];
                            for ii in 0..rm.nrows() {
                                let val = rm[(ii, ik)];
                                if val != 0.0 {
                                    r2_mat[(c, off + ii)] = val;
                                    any_r = true;
                                }
                            }
                        }
                    }
                }
            }
            if !any_r {
                continue;
            }
            let m_all = crate::linalg::matmul(gpp_mat, &r2_mat);
            let scatter_one = |local_idx: usize, i_ph: &mut FlatIph| {
                let Some(bi) = active_pos[local_idx] else { return };
                let col_base = bi * v.n_core_total;
                for ir in 0..nv {
                    let jr = cs.orbs[cs.virt_indices[ir]].j;
                    for ip in 0..nv {
                        let row = ir * nv + ip;
                        let jp = cs.orbs[cs.virt_indices[ip]].j;
                        let j2_p_lo = (jx - jp).abs().round() as usize;
                        let j2_p_hi = (jx + jp).round().min(v.j_ph_max as f64) as usize;
                        for iki in 0..n_ckap {
                            let ji = j_from_kappa(v.core_kappas[iki]);
                            let ni = v.ckap_orbs[iki].len();
                            let off = col_base + v.core_off[iki];
                            let mut row_nz = false;
                            for ii in 0..ni {
                                if m_all[(row, off + ii)].abs() > 1e-18 {
                                    row_nz = true;
                                    break;
                                }
                            }
                            if !row_nz {
                                continue;
                            }
                            let j2_lo = j2_p_lo.max((ji - jr).abs().round() as usize);
                            let j2_hi = j2_p_hi.min((ji + jr).round() as usize);
                            for j2 in j2_lo..=j2_hi {
                                let j2f = j2 as f64;
                                let w6 = wigner6j(jr, ji, j2f, jx, jp, kf);
                                if w6 == 0.0 {
                                    continue;
                                }
                                let wt = phase_i(ji + jx) * phase_i(ji + jr - j2f) * w6;
                                let dst = i_ph.entry_mut(ip, j2, iki, ni);
                                for ii in 0..ni {
                                    dst[(ir, ii)] += wt * m_all[(row, off + ii)];
                                }
                            }
                        }
                    }
                }
            };
            #[cfg(not(target_arch = "wasm32"))]
            i_ph_all[start..end]
                .par_iter_mut()
                .enumerate()
                .for_each(|(local_idx, i_ph)| scatter_one(local_idx, i_ph));
            #[cfg(target_arch = "wasm32")]
            for (local_idx, i_ph) in i_ph_all[start..end].iter_mut().enumerate() {
                scatter_one(local_idx, i_ph);
            }
        }
    }
}

/// Evaluate a batch of `IP-EOM-CCSD(T)*` `3h2p` Schur-complement matrices
/// `M_q[a, b] = <L_{q,a} | Hbar_{SD,3} (eps_q I - D_{3h2p})^{-1} Hbar_{3,SD} | R_{q,b}>`
/// in ONE pass over canonical virtual pairs `(ip <= iq, j_p)` and precomputed intermediates.
#[allow(clippy::type_complexity)]
pub(crate) fn eval_ip_triples_star_batch(
    v: &IpTriplesVertices<'_>,
    kap_x: i32,
    singles: &[usize],
    pairs: &[PairState],
    queries: &[(f64, &[&[f64]], &[&[f64]])],
) -> Result<Vec<Mat<f64>>> {
    let cs = v.cs;
    let nv = v.nv;
    let n_ckap = v.n_ckap;
    let jx = j_from_kappa(kap_x);
    let lx = l_from_kappa(kap_x);
    let two_jx_p1 = 2.0 * jx + 1.0;
    let n_q = queries.len();
    if n_q == 0 || n_ckap == 0 || nv == 0 {
        return Ok(queries.iter().map(|&(_, l, r)| Mat::zeros(l.len(), r.len())).collect());
    }
    let ik_x_opt = v.core_kappas.iter().position(|&k| k == kap_x);
    let nh_kx = ik_x_opt.map_or(0, |ik| v.ckap_orbs[ik].len());

    // Flatten queries into global left/right vector lists.
    let mut l_meta: Vec<(usize, usize)> = Vec::with_capacity(n_q);
    let mut r_meta: Vec<(usize, usize)> = Vec::with_capacity(n_q);
    let mut q_eps: Vec<f64> = Vec::with_capacity(n_q);
    let mut l1_all: Vec<Vec<f64>> = Vec::new();
    let mut l2_all: Vec<FlatIp2h1p> = Vec::new();
    let mut r1_pairs: Vec<Vec<(usize, f64)>> = Vec::new();
    let mut r2_all: Vec<FlatIp2h1p> = Vec::new();
    let mut unique_x: Vec<usize> = Vec::new();

    for &(eps, l_vecs, r_vecs) in queries {
        q_eps.push(eps);
        l_meta.push((l1_all.len(), l_vecs.len()));
        r_meta.push((r2_all.len(), r_vecs.len()));
        for &lv in l_vecs {
            let mut l1_kx = vec![0.0_f64; nh_kx];
            if let Some(ik_x) = ik_x_opt {
                for (&orb, &val) in singles.iter().zip(&lv[..singles.len()]) {
                    if let Some(pos) = v.ckap_orbs[ik_x].iter().position(|&o| o == orb) {
                        l1_kx[pos] = val;
                    }
                }
            }
            let (_, l2_j) = unpack_ip_vec(v, kap_x, singles, pairs, lv);
            l1_all.push(l1_kx);
            l2_all.push(l2_j);
        }
        for &rv in r_vecs {
            let (r1, r2_j) = unpack_ip_vec(v, kap_x, singles, pairs, rv);
            for &(x_id, _) in &r1 {
                if !unique_x.contains(&x_id) {
                    unique_x.push(x_id);
                }
            }
            r1_pairs.push(r1);
            r2_all.push(r2_j);
        }
    }
    let total_l = l1_all.len();
    let total_r = r2_all.len();
    if total_l == 0 || total_r == 0 {
        return Ok(queries.iter().map(|&(_, l, r)| Mat::zeros(l.len(), r.len())).collect());
    }

    // Build `R1` intermediates once per unique `x_id`, then build `i_hh`/`i_ph` in parallel
    // across right vectors and apply Step 6 (`gpp_mat * r2_mat`) batched across vectors.
    #[cfg(not(target_arch = "wasm32"))]
    let r1_cache: Vec<(usize, FlatIhh, FlatIph)> = unique_x
        .par_iter()
        .map(|&x_id| {
            let (hh, ph) = build_ip_r1_intermediates(v, kap_x, x_id);
            (x_id, hh, ph)
        })
        .collect();
    #[cfg(target_arch = "wasm32")]
    let r1_cache: Vec<(usize, FlatIhh, FlatIph)> = unique_x
        .iter()
        .map(|&x_id| {
            let (hh, ph) = build_ip_r1_intermediates(v, kap_x, x_id);
            (x_id, hh, ph)
        })
        .collect();
    #[cfg(not(target_arch = "wasm32"))]
    let built: Vec<(FlatIhh, FlatIph, Option<R2PhTable>)> = (0..total_r)
        .into_par_iter()
        .map(|i| build_ip_intermediates_no_step6(v, kap_x, &r1_pairs[i], &r1_cache, &r2_all[i]))
        .collect();
    #[cfg(target_arch = "wasm32")]
    let built: Vec<(FlatIhh, FlatIph, Option<R2PhTable>)> = (0..total_r)
        .map(|i| build_ip_intermediates_no_step6(v, kap_x, &r1_pairs[i], &r1_cache, &r2_all[i]))
        .collect();
    let mut i_hh_all = Vec::with_capacity(total_r);
    let mut i_ph_all = Vec::with_capacity(total_r);
    let mut r2_ph_all = Vec::with_capacity(total_r);
    for (i_hh, i_ph, r2_ph) in built {
        i_hh_all.push(i_hh);
        i_ph_all.push(i_ph);
        r2_ph_all.push(r2_ph);
    }
    apply_step6_batched(v, kap_x, &r2_ph_all, &mut i_ph_all);
    drop(r2_ph_all);

    // Precompute flat triple-block slot layout once across all `virt_groups`.
    let stride_jh = v.j_hole_max + 1;
    let n_slots = n_ckap * n_ckap * stride_jh * n_ckap;
    let mut slot_off = vec![0usize; n_slots];
    let mut slot_len = vec![0usize; n_slots];
    let mut total_elems = 0usize;
    for iki in 0..n_ckap {
        let ji = j_from_kappa(v.core_kappas[iki]);
        let ni = v.ckap_orbs[iki].len();
        for ikj in 0..n_ckap {
            let jj = j_from_kappa(v.core_kappas[ikj]);
            let nj = v.ckap_orbs[ikj].len();
            let jh_lo = (ji - jj).abs().round() as usize;
            let jh_hi = (ji + jj).round().min(v.j_hole_max as f64) as usize;
            for j_h in jh_lo..=jh_hi {
                for ikk in 0..n_ckap {
                    let nk = v.ckap_orbs[ikk].len();
                    let s = ((iki * n_ckap + ikj) * stride_jh + j_h) * n_ckap + ikk;
                    let bl = ni * nj * nk;
                    slot_off[s] = total_elems;
                    slot_len[s] = bl;
                    total_elems += bl;
                }
            }
        }
    }

    // Outer loop over canonical virtual pairs `(ip <= iq, j_p)`, tagging each pair with its
    // deduplicated angular key `(ikv_p, ikv_q, j_p, is_diag)`.
    let n_vkap = v.vkap_ips.len();
    let mut vkap_of_virt = vec![0usize; nv];
    for (ikv, ips) in v.vkap_ips.iter().enumerate() {
        for &ip in ips {
            vkap_of_virt[ip] = ikv;
        }
    }
    let mut virt_groups = Vec::new();
    let mut ang_keys: Vec<(usize, usize, usize, bool)> = Vec::new();
    let mut ang_key_map: std::collections::HashMap<(usize, usize, usize, bool), usize> =
        std::collections::HashMap::new();
    let mut max_n_jt = 0usize;
    for ip in 0..nv {
        let ikv_p = vkap_of_virt[ip];
        let op = &cs.orbs[cs.virt_indices[ip]];
        for iq in ip..nv {
            let ikv_q = vkap_of_virt[iq];
            let is_diag = ip == iq;
            let oq = &cs.orbs[cs.virt_indices[iq]];
            let jp_lo = (op.j - oq.j).abs().round() as usize;
            let jp_hi = (op.j + oq.j).round() as usize;
            for j_p in jp_lo..=jp_hi {
                if is_diag && !j_p.is_multiple_of(2) {
                    continue;
                }
                let jpf = j_p as f64;
                let jt2_lo = ((jpf - jx).abs() * 2.0).round() as usize;
                let jt2_hi = ((jpf + jx) * 2.0).round() as usize;
                max_n_jt = max_n_jt.max((jt2_hi - jt2_lo) / 2 + 1);
                let key = (ikv_p, ikv_q, j_p, is_diag);
                let ang_id = *ang_key_map.entry(key).or_insert_with(|| {
                    let id = ang_keys.len();
                    ang_keys.push(key);
                    id
                });
                virt_groups.push((ip, iq, j_p, ang_id));
            }
        }
    }
    // Precompute `iph_present[(ip1 * stride_jph + j2) * n_ckap + ikk]` once across all right vectors.
    let stride_jph = v.j_ph_max + 1;
    let mut iph_present = vec![false; nv * stride_jph * n_ckap];
    for ip1 in 0..nv {
        for j2 in 0..stride_jph {
            for ikk in 0..n_ckap {
                let any = i_ph_all.iter().any(|i_ph| i_ph.get(ip1, j2, ikk).is_some());
                iph_present[(ip1 * stride_jph + j2) * n_ckap + ikk] = any;
            }
        }
    }

    struct FlatU {
        n_slots: usize,
        total_elems: usize,
        n_vecs: usize,
        data: Vec<f64>,
        present: Vec<bool>,
        touched: Vec<usize>,
    }
    impl FlatU {
        fn new(max_n_jt: usize, n_slots: usize, total_elems: usize, n_vecs: usize) -> Self {
            Self {
                n_slots,
                total_elems,
                n_vecs,
                data: vec![0.0; max_n_jt * total_elems * n_vecs],
                present: vec![false; max_n_jt * n_slots],
                touched: Vec::new(),
            }
        }
        #[inline]
        fn is_present(&self, i_jt: usize, slot: usize) -> bool {
            self.present[i_jt * self.n_slots + slot]
        }
        #[inline]
        fn get(
            &self,
            i_jt: usize,
            slot: usize,
            slot_off: &[usize],
            v_idx: usize,
            blk_len: usize,
        ) -> Option<&[f64]> {
            if !self.present[i_jt * self.n_slots + slot] {
                return None;
            }
            let base = (i_jt * self.total_elems + slot_off[slot]) * self.n_vecs + v_idx * blk_len;
            Some(&self.data[base..base + blk_len])
        }
        #[inline]
        fn entry_mut(
            &mut self,
            i_jt: usize,
            slot: usize,
            slot_off: &[usize],
            v_idx: usize,
            blk_len: usize,
        ) -> &mut [f64] {
            let key = i_jt * self.n_slots + slot;
            if !self.present[key] {
                self.present[key] = true;
                self.touched.push(key);
            }
            let base = (i_jt * self.total_elems + slot_off[slot]) * self.n_vecs + v_idx * blk_len;
            &mut self.data[base..base + blk_len]
        }
        fn mirror_from(
            &mut self,
            i_jt: usize,
            slots: (usize, usize),
            slot_off: &[usize],
            dims: [usize; 3],
            ex: f64,
            tmp: &mut Vec<f64>,
        ) {
            let (src_slot, dst_slot) = slots;
            let [ni, nj, nk] = dims;
            if !self.is_present(i_jt, src_slot) {
                return;
            }
            let blk_len = ni * nj * nk;
            let dst_key = i_jt * self.n_slots + dst_slot;
            if !self.present[dst_key] {
                self.present[dst_key] = true;
                self.touched.push(dst_key);
            }
            let src_base = (i_jt * self.total_elems + slot_off[src_slot]) * self.n_vecs;
            let dst_base = (i_jt * self.total_elems + slot_off[dst_slot]) * self.n_vecs;
            tmp.resize(blk_len, 0.0);
            for v_idx in 0..self.n_vecs {
                let s_off = src_base + v_idx * blk_len;
                let d_off = dst_base + v_idx * blk_len;
                tmp.copy_from_slice(&self.data[s_off..s_off + blk_len]);
                for ii in 0..ni {
                    for ij in 0..nj {
                        let s0 = (ii * nj + ij) * nk;
                        let d0 = (ij * ni + ii) * nk;
                        for ik in 0..nk {
                            self.data[d_off + d0 + ik] = ex * tmp[s0 + ik];
                        }
                    }
                }
            }
        }
        fn clear(&mut self, slot_off: &[usize], slot_len: &[usize]) {
            for &key in &self.touched {
                self.present[key] = false;
                let i_jt = key / self.n_slots;
                let slot = key % self.n_slots;
                let bl = slot_len[slot];
                let base = (i_jt * self.total_elems + slot_off[slot]) * self.n_vecs;
                self.data[base..base + self.n_vecs * bl].fill(0.0);
            }
            self.touched.clear();
        }
    }

    struct AngPool {
        offs: Vec<usize>,
        lens: Vec<usize>,
        data: Vec<(usize, f64)>,
    }
    impl AngPool {
        fn new(n_keys: usize) -> Self {
            Self { offs: vec![0; n_keys], lens: vec![0; n_keys], data: Vec::new() }
        }
        #[inline]
        fn slice(&self, key: usize) -> &[(usize, f64)] {
            let len = self.lens[key];
            if len == 0 {
                &[]
            } else {
                let s = self.offs[key];
                &self.data[s..s + len]
            }
        }
        #[inline]
        fn begin(&mut self) -> usize {
            self.data.len()
        }
        #[inline]
        fn push(&mut self, i_jt: usize, c: f64) {
            self.data.push((i_jt, c));
        }
        #[inline]
        fn finish(&mut self, key: usize, start: usize) {
            self.offs[key] = start;
            self.lens[key] = self.data.len() - start;
        }
    }

    struct AngGroupTables {
        jt2_list: Vec<usize>,
        jtot_list: Vec<f64>,
        d1_ang: AngPool,
        d2_ang: AngPool,
        l4_ang: AngPool,
        d3_ang: AngPool,
        d4_ang: AngPool,
    }
    let build_ang_table = |&(ikv_p, ikv_q, j_p, is_diag): &(usize, usize, usize, bool)| {
        let jkp = j_from_kappa(v.virt_kappas[ikv_p]);
        let jkq = j_from_kappa(v.virt_kappas[ikv_q]);
        let jpf = j_p as f64;
        let perms: &[(f64, f64, f64)] = if is_diag {
            &[(jkp, jkp, 2.0)]
        } else {
            &[(jkp, jkq, 1.0), (jkq, jkp, -phase_i(jkp + jkq - jpf))]
        };
        let n_perms = perms.len();
        let jt2_lo = ((jpf - jx).abs() * 2.0).round() as usize;
        let jt2_hi = ((jpf + jx) * 2.0).round() as usize;
        let mut jt2_list = Vec::new();
        let mut jt2 = jt2_lo;
        while jt2 <= jt2_hi {
            jt2_list.push(jt2);
            jt2 += 2;
        }
        let n_jt = jt2_list.len();
        let jtot_list: Vec<f64> = jt2_list.iter().map(|&x| 0.5 * (x as f64)).collect();

        let mut d1_ang = AngPool::new(n_perms * n_ckap * n_ckap * stride_jh * stride_jh);
        let mut d2_ang = AngPool::new(n_ckap * stride_jh * n_vkap);
        let mut l4_ang = AngPool::new(n_perms * n_ckap * stride_jh);
        let mut d3_ang = AngPool::new(n_ckap * n_ckap * stride_jh);
        let mut d4_ang = AngPool::new(n_perms * n_ckap * stride_jh * n_jt * n_vkap);

        for (i_perm, &(jp1, jp2, ppq)) in perms.iter().enumerate() {
            let j2_lo = (jx - jp2).abs().round() as usize;
            let j2_hi = (jx + jp2).round().min(v.j_hole_max as f64) as usize;
            for ikk in 0..n_ckap {
                let jk = j_from_kappa(v.core_kappas[ikk]);
                for j_h in 0..=v.j_hole_max {
                    let jhf = j_h as f64;
                    let st_l4 = l4_ang.begin();
                    for (i_jt, &j_tot) in jtot_list.iter().enumerate() {
                        if j_tot < (jhf - jk).abs() - 1e-9 || j_tot > jhf + jk + 1e-9 {
                            continue;
                        }
                        let c =
                            -ppq * phase_i(jp2 + jx - jhf) * c_cyc1(jp1, jp2, jx, jpf, jhf, j_tot);
                        if c.abs() >= 1e-18 {
                            l4_ang.push(i_jt, c);
                        }
                    }
                    l4_ang.finish((i_perm * n_ckap + ikk) * stride_jh + j_h, st_l4);

                    for (ikl, &kl) in v.core_kappas.iter().enumerate() {
                        let jl = j_from_kappa(kl);
                        for j2 in j2_lo..=j2_hi {
                            let j2f = j2 as f64;
                            let st = d1_ang.begin();
                            for (i_jt, &j_tot) in jtot_list.iter().enumerate() {
                                if j_tot < (jhf - jk).abs() - 1e-9 || j_tot > jhf + jk + 1e-9 {
                                    continue;
                                }
                                let c = ppq
                                    * phase_i(jp2 + jx - j2f)
                                    * c_cyc1(jp1, jp2, jx, jpf, j2f, j_tot)
                                    * phase_i(jp1 + jl - jhf)
                                    * c_cyc1(jp1, jl, jk, jhf, j2f, j_tot);
                                if c.abs() >= 1e-18 {
                                    d1_ang.push(i_jt, c);
                                }
                            }
                            let key = (((i_perm * n_ckap + ikl) * n_ckap + ikk) * stride_jh + j_h)
                                * stride_jh
                                + j2;
                            d1_ang.finish(key, st);
                        }
                    }
                }
            }

            // Precompute `d4_ang` storing `(j2, c)` pairs for each `(ikk, j_h, i_jt, ikv_r)`.
            let d4_j2_lo = (jx - jp1).abs().round() as usize;
            let d4_j2_hi = (jx + jp1).round().min(v.j_ph_max as f64) as usize;
            let mut c1_buf = vec![0.0_f64; n_jt * (d4_j2_hi.saturating_sub(d4_j2_lo) + 1)];
            if d4_j2_lo <= d4_j2_hi {
                let n_j2 = d4_j2_hi - d4_j2_lo + 1;
                for (i_jt, &j_tot) in jtot_list.iter().enumerate() {
                    for j2 in d4_j2_lo..=d4_j2_hi {
                        c1_buf[i_jt * n_j2 + (j2 - d4_j2_lo)] =
                            -ppq * c_cyc1(jx, jp1, jp2, j2 as f64, jpf, j_tot);
                    }
                }
                for ikk in 0..n_ckap {
                    let jk = j_from_kappa(v.core_kappas[ikk]);
                    for j_h in 0..=v.j_hole_max {
                        let jhf = j_h as f64;
                        for (i_jt, &j_tot) in jtot_list.iter().enumerate() {
                            if j_tot < (jhf - jk).abs() - 1e-9 || j_tot > jhf + jk + 1e-9 {
                                continue;
                            }
                            let key_base = (((i_perm * n_ckap + ikk) * stride_jh + j_h) * n_jt
                                + i_jt)
                                * n_vkap;
                            let c1_row = &c1_buf[i_jt * n_j2..(i_jt + 1) * n_j2];
                            for ikv_r in 0..n_vkap {
                                let jr = j_from_kappa(v.virt_kappas[ikv_r]);
                                let st = d4_ang.begin();
                                for j2 in d4_j2_lo..=d4_j2_hi {
                                    let c1 = c1_row[j2 - d4_j2_lo];
                                    if c1.abs() < 1e-18 {
                                        continue;
                                    }
                                    let c = c1 * c_cyc1(jk, jr, jp2, j2 as f64, jhf, j_tot);
                                    if c.abs() >= 1e-18 {
                                        d4_ang.push(j2, c);
                                    }
                                }
                                d4_ang.finish(key_base + ikv_r, st);
                            }
                        }
                    }
                }
            }
        }

        for ikk in 0..n_ckap {
            let jk = j_from_kappa(v.core_kappas[ikk]);
            for j_h in 0..=v.j_hole_max {
                let jhf = j_h as f64;
                for ikv_r in 0..n_vkap {
                    let jr = j_from_kappa(v.virt_kappas[ikv_r]);
                    let ph = phase_i(jx + jr - jhf);
                    let st = d2_ang.begin();
                    for (i_jt, &j_tot) in jtot_list.iter().enumerate() {
                        if j_tot < (jhf - jk).abs() - 1e-9 || j_tot > jhf + jk + 1e-9 {
                            continue;
                        }
                        let c = ph * c_cyc1(jk, jr, jx, jpf, jhf, j_tot);
                        if c.abs() >= 1e-18 {
                            d2_ang.push(i_jt, c);
                        }
                    }
                    d2_ang.finish((ikk * stride_jh + j_h) * n_vkap + ikv_r, st);
                }
                for (ikl, &kl) in v.core_kappas.iter().enumerate() {
                    let jl = j_from_kappa(kl);
                    let st = d3_ang.begin();
                    for (i_jt, &j_tot) in jtot_list.iter().enumerate() {
                        if j_tot < (jhf - jk).abs() - 1e-9 || j_tot > jhf + jk + 1e-9 {
                            continue;
                        }
                        let c = c_cyc1(jx, jl, jk, jhf, jpf, j_tot);
                        if c.abs() >= 1e-18 {
                            d3_ang.push(i_jt, c);
                        }
                    }
                    d3_ang.finish((ikl * n_ckap + ikk) * stride_jh + j_h, st);
                }
            }
        }
        AngGroupTables { jt2_list, jtot_list, d1_ang, d2_ang, l4_ang, d3_ang, d4_ang }
    };
    #[cfg(not(target_arch = "wasm32"))]
    let ang_tables: Vec<AngGroupTables> = ang_keys.par_iter().map(build_ang_table).collect();
    #[cfg(target_arch = "wasm32")]
    let ang_tables: Vec<AngGroupTables> = ang_keys.iter().map(build_ang_table).collect();

    struct D4EffScratch {
        slots: Vec<Vec<(usize, usize)>>,
        touched_slots: Vec<usize>,
        buffers: Vec<Vec<f64>>,
        n_used: usize,
    }
    impl D4EffScratch {
        fn new(max_slots: usize) -> Self {
            Self {
                slots: (0..max_slots).map(|_| Vec::new()).collect(),
                touched_slots: Vec::new(),
                buffers: Vec::new(),
                n_used: 0,
            }
        }
        #[inline]
        fn clear(&mut self) {
            for &idx in &self.touched_slots {
                self.slots[idx].clear();
            }
            self.touched_slots.clear();
            self.n_used = 0;
        }
        #[inline]
        fn alloc_zeroed(&mut self, len: usize) -> usize {
            let id = self.n_used;
            self.n_used += 1;
            if id == self.buffers.len() {
                self.buffers.push(vec![0.0_f64; len]);
            } else {
                let buf = &mut self.buffers[id];
                buf.clear();
                buf.resize(len, 0.0);
            }
            id
        }
        #[inline]
        fn push_slot(&mut self, idx: usize, ikv_r: usize, buf_id: usize) {
            if self.slots[idx].is_empty() {
                self.touched_slots.push(idx);
            }
            self.slots[idx].push((ikv_r, buf_id));
        }
    }

    let max_d4_slots = 2 * n_ckap * stride_jh * max_n_jt;
    struct IpStarScratch {
        u_r: FlatU,
        u_l: FlatU,
        d4_eff: D4EffScratch,
        l_blks: Vec<Vec<f64>>,
        r_blks: Vec<Vec<f64>>,
        l_ok: Vec<bool>,
        r_ok: Vec<bool>,
        c1_ang: Vec<(usize, f64)>,
        c2_ang: Vec<(usize, f64)>,
        tmp: Vec<f64>,
    }
    let make_scratch = || IpStarScratch {
        u_r: FlatU::new(max_n_jt, n_slots, total_elems, total_r),
        u_l: FlatU::new(max_n_jt, n_slots, total_elems, total_l),
        d4_eff: D4EffScratch::new(max_d4_slots),
        l_blks: (0..total_l).map(|_| Vec::new()).collect(),
        r_blks: (0..total_r).map(|_| Vec::new()).collect(),
        l_ok: vec![false; total_l],
        r_ok: vec![false; total_r],
        c1_ang: Vec::new(),
        c2_ang: Vec::new(),
        tmp: Vec::new(),
    };

    let eval_group = |scratch: &mut IpStarScratch,
                      &(ip, iq, j_p, ang_id): &(usize, usize, usize, usize)|
     -> Result<Vec<Mat<f64>>> {
        scratch.u_r.clear(&slot_off, &slot_len);
        scratch.u_l.clear(&slot_off, &slot_len);
        scratch.d4_eff.clear();

        let ang = &ang_tables[ang_id];
        let jt2_list = &ang.jt2_list;
        let jtot_list = &ang.jtot_list;
        let n_jt = jt2_list.len();

        let mut locs: Vec<Mat<f64>> =
            (0..n_q).map(|q| Mat::zeros(l_meta[q].1, r_meta[q].1)).collect();
        let op = &cs.orbs[cs.virt_indices[ip]];
        let oq = &cs.orbs[cs.virt_indices[iq]];
        let par_tot = (op.l + oq.l + lx) % 2;
        let e_pq = op.energy_au + oq.energy_au;
        let sym_pq = if ip == iq { 1.0 } else { 2.0 };
        let pq_perms: &[(usize, usize)] =
            if ip == iq { &[(ip, ip)] } else { &[(ip, iq), (iq, ip)] };

        // Precompute `D4` `j2`-contracted effective `p_eff` with layout `(il_r * total_r + ir_v) * nk + ik`
        // reusing `scratch.d4_eff` buffers, cached `ang.d4_ang`, and `iph_present` skipping.
        for (i_perm, &(ip1, _ip2)) in pq_perms.iter().enumerate() {
            let iph_base = ip1 * stride_jph * n_ckap;
            for ikk in 0..n_ckap {
                let jk = j_from_kappa(v.core_kappas[ikk]);
                let nk = v.ckap_orbs[ikk].len();
                for j_h in 0..=v.j_hole_max {
                    let jhf = j_h as f64;
                    for (i_jt, &j_tot) in jtot_list.iter().enumerate() {
                        if j_tot < (jhf - jk).abs() - 1e-9 || j_tot > jhf + jk + 1e-9 {
                            continue;
                        }
                        let key_base =
                            (((i_perm * n_ckap + ikk) * stride_jh + j_h) * n_jt + i_jt) * n_vkap;
                        let idx = ((i_perm * n_ckap + ikk) * stride_jh + j_h) * n_jt + i_jt;
                        for (ikv_r, ips_r) in v.vkap_ips.iter().enumerate() {
                            let j2_slice = ang.d4_ang.slice(key_base + ikv_r);
                            if j2_slice.is_empty() {
                                continue;
                            }
                            let nr_k = ips_r.len();
                            let mut buf_id: Option<usize> = None;
                            for &(j2, c) in j2_slice {
                                if !iph_present[iph_base + j2 * n_ckap + ikk] {
                                    continue;
                                }
                                for (ir_v, i_ph) in i_ph_all.iter().enumerate() {
                                    let Some(p_mat) = i_ph.get(ip1, j2, ikk) else { continue };
                                    for (il_r, &ir) in ips_r.iter().enumerate() {
                                        for ik in 0..nk {
                                            let pv = p_mat[(ir, ik)];
                                            if pv != 0.0 {
                                                let bid = *buf_id.get_or_insert_with(|| {
                                                    scratch.d4_eff.alloc_zeroed(nr_k * total_r * nk)
                                                });
                                                scratch.d4_eff.buffers[bid]
                                                    [(il_r * total_r + ir_v) * nk + ik] += c * pv;
                                            }
                                        }
                                    }
                                }
                            }
                            if let Some(bid) = buf_id {
                                scratch.d4_eff.push_slot(idx, ikv_r, bid);
                            }
                        }
                    }
                }
            }
        }

        let mut active_jts = Vec::with_capacity(n_jt);

        for iki in 0..n_ckap {
            let ki = v.core_kappas[iki];
            let (li, ji) = (l_from_kappa(ki), j_from_kappa(ki));
            let ni = v.ckap_orbs[iki].len();
            for ikj in iki..n_ckap {
                let kj = v.core_kappas[ikj];
                let (lj, jj) = (l_from_kappa(kj), j_from_kappa(kj));
                let nj = v.ckap_orbs[ikj].len();
                let jh_lo = (ji - jj).abs().round() as usize;
                let jh_hi = (ji + jj).round().min(v.j_hole_max as f64) as usize;
                let n_rows = ni * nj;
                for ikk in 0..n_ckap {
                    let kk = v.core_kappas[ikk];
                    if (li + lj + l_from_kappa(kk)) % 2 != par_tot {
                        continue;
                    }
                    let jk = j_from_kappa(kk);
                    let nk = v.ckap_orbs[ikk].len();
                    let blk_len = n_rows * nk;
                    let u_pp_opt = v.up_pp_pq(ip, iq, j_p, ikk);
                    let d_pp_opt = v.down_pp_pq(ip, iq, j_p, ikk);
                    for j_h in jh_lo..=jh_hi {
                        let jhf = j_h as f64;
                        active_jts.clear();
                        for (i_jt, &j_tot) in jtot_list.iter().enumerate() {
                            if j_tot >= (jhf - jk).abs() - 1e-9 && j_tot <= jhf + jk + 1e-9 {
                                active_jts.push(i_jt);
                            }
                        }
                        if active_jts.is_empty() {
                            continue;
                        }
                        let slot_0 = ((iki * n_ckap + ikj) * stride_jh + j_h) * n_ckap + ikk;

                        // D1 / L1: `hc_p * s2_j`
                        for (i_perm, &(ip1, ip2)) in pq_perms.iter().enumerate() {
                            let jp2 = cs.orbs[cs.virt_indices[ip2]].j;
                            let j2_lo = (jx - jp2).abs().round() as usize;
                            let j2_hi = (jx + jp2).round().min(v.j_hole_max as f64) as usize;
                            for ikl in 0..n_ckap {
                                let nl = v.ckap_orbs[ikl].len();
                                let key_base =
                                    ((i_perm * n_ckap + ikl) * n_ckap + ikk) * stride_jh + j_h;
                                if let Some(u_vec) = v.up_hc_p(ip1, j_h, iki, ikj, ikl) {
                                    for j2 in j2_lo..=j2_hi {
                                        let c_jts = ang.d1_ang.slice(key_base * stride_jh + j2);
                                        if c_jts.is_empty() {
                                            continue;
                                        }
                                        for (ir_v, r2_map) in r2_all.iter().enumerate() {
                                            let Some(s_mat) = r2_map.get(ip2, j2, ikl, ikk) else {
                                                continue;
                                            };
                                            for &(i_jt, c) in c_jts {
                                                let dst = scratch.u_r.entry_mut(
                                                    i_jt, slot_0, &slot_off, ir_v, blk_len,
                                                );
                                                for row in 0..n_rows {
                                                    let u_base = row * nl;
                                                    let d_base = row * nk;
                                                    for il in 0..nl {
                                                        let cv = c * u_vec[u_base + il];
                                                        if cv != 0.0 {
                                                            for ik in 0..nk {
                                                                dst[d_base + ik] +=
                                                                    cv * s_mat[(il, ik)];
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                                if let Some(d_vec) = v.down_hc_p(ip1, j_h, iki, ikj, ikl) {
                                    for j2 in j2_lo..=j2_hi {
                                        let c_jts = ang.d1_ang.slice(key_base * stride_jh + j2);
                                        if c_jts.is_empty() {
                                            continue;
                                        }
                                        for (il_v, l2_map) in l2_all.iter().enumerate() {
                                            let Some(s_mat) = l2_map.get(ip2, j2, ikl, ikk) else {
                                                continue;
                                            };
                                            for &(i_jt, c) in c_jts {
                                                let dst = scratch.u_l.entry_mut(
                                                    i_jt, slot_0, &slot_off, il_v, blk_len,
                                                );
                                                for row in 0..n_rows {
                                                    let u_base = row * nl;
                                                    let d_base = row * nk;
                                                    for il in 0..nl {
                                                        let cv = c * d_vec[u_base + il];
                                                        if cv != 0.0 {
                                                            for ik in 0..nk {
                                                                dst[d_base + ik] +=
                                                                    cv * s_mat[(il, ik)];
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

                        // D2 / L2: `pp_pq * s2_j`
                        if u_pp_opt.is_some() || d_pp_opt.is_some() {
                            let d2_base = (ikk * stride_jh + j_h) * n_vkap;
                            for (ikv_r, ips_r) in v.vkap_ips.iter().enumerate() {
                                let c_jts = ang.d2_ang.slice(d2_base + ikv_r);
                                if c_jts.is_empty() {
                                    continue;
                                }
                                if let Some(u_mat) = u_pp_opt {
                                    for &ir in ips_r {
                                        for (ir_v, r2_map) in r2_all.iter().enumerate() {
                                            let Some(s_mat) = r2_map.get(ir, j_h, iki, ikj) else {
                                                continue;
                                            };
                                            for &(i_jt, c) in c_jts {
                                                let dst = scratch.u_r.entry_mut(
                                                    i_jt, slot_0, &slot_off, ir_v, blk_len,
                                                );
                                                for ii in 0..ni {
                                                    for ij in 0..nj {
                                                        let sv = c * s_mat[(ii, ij)];
                                                        if sv != 0.0 {
                                                            let base = (ii * nj + ij) * nk;
                                                            for ik in 0..nk {
                                                                dst[base + ik] +=
                                                                    sv * u_mat[(ir, ik)];
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                                if let Some(d_mat) = d_pp_opt {
                                    for &ir in ips_r {
                                        for (il_v, l2_map) in l2_all.iter().enumerate() {
                                            let Some(s_mat) = l2_map.get(ir, j_h, iki, ikj) else {
                                                continue;
                                            };
                                            for &(i_jt, c) in c_jts {
                                                let dst = scratch.u_l.entry_mut(
                                                    i_jt, slot_0, &slot_off, il_v, blk_len,
                                                );
                                                for ii in 0..ni {
                                                    for ij in 0..nj {
                                                        let sv = c * s_mat[(ii, ij)];
                                                        if sv != 0.0 {
                                                            let base = (ii * nj + ij) * nk;
                                                            for ik in 0..nk {
                                                                dst[base + ik] +=
                                                                    sv * d_mat[(ir, ik)];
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

                        // L3: `oovv * L1`
                        if j_h == j_p && ik_x_opt == Some(ikk) {
                            if let Some(g_mat) = v.oovv_hh(ip, iq, j_p, iki, ikj) {
                                for (il_v, l1_kx) in l1_all.iter().enumerate() {
                                    if l1_kx.iter().all(|&x| x == 0.0) {
                                        continue;
                                    }
                                    for &i_jt in &active_jts {
                                        let dst = scratch
                                            .u_l
                                            .entry_mut(i_jt, slot_0, &slot_off, il_v, blk_len);
                                        for ii in 0..ni {
                                            for ij in 0..nj {
                                                let gv = g_mat[(ii, ij)];
                                                if gv != 0.0 {
                                                    let base = (ii * nj + ij) * nk;
                                                    for (ik, &lv) in l1_kx.iter().enumerate() {
                                                        dst[base + ik] += gv * lv;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        // L4: `f_ov(k, p1) * L2_J(i, j; x, p2)`
                        for (i_perm, &(ip1, ip2)) in pq_perms.iter().enumerate() {
                            let p1_id = cs.virt_indices[ip1];
                            if cs.orbs[p1_id].kappa != kk {
                                continue;
                            }
                            let c_jts = ang.l4_ang.slice((i_perm * n_ckap + ikk) * stride_jh + j_h);
                            if c_jts.is_empty() {
                                continue;
                            }
                            for (il_v, l2_map) in l2_all.iter().enumerate() {
                                let Some(s_mat) = l2_map.get(ip2, j_h, iki, ikj) else {
                                    continue;
                                };
                                for &(i_jt, c) in c_jts {
                                    let dst = scratch
                                        .u_l
                                        .entry_mut(i_jt, slot_0, &slot_off, il_v, blk_len);
                                    for ii in 0..ni {
                                        for ij in 0..nj {
                                            let sv = c * s_mat[(ii, ij)];
                                            if sv != 0.0 {
                                                let base = (ii * nj + ij) * nk;
                                                for (ik, &k_id) in
                                                    v.ckap_orbs[ikk].iter().enumerate()
                                                {
                                                    let fv = v.h.f(k_id, p1_id);
                                                    if fv != 0.0 {
                                                        dst[base + ik] += sv * fv;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        // D3: `i_hh * T2`
                        for ikl in 0..n_ckap {
                            let Some(t_mat) = v.t2_hh(ip, iq, j_p, ikl, ikk) else {
                                continue;
                            };
                            let c_jts = ang.d3_ang.slice((ikl * n_ckap + ikk) * stride_jh + j_h);
                            if c_jts.is_empty() {
                                continue;
                            }
                            let nl = v.ckap_orbs[ikl].len();
                            for (ir_v, i_hh) in i_hh_all.iter().enumerate() {
                                let Some(h_vec) = i_hh.get(j_h, iki, ikj, ikl) else {
                                    continue;
                                };
                                for &(i_jt, c) in c_jts {
                                    let dst = scratch
                                        .u_r
                                        .entry_mut(i_jt, slot_0, &slot_off, ir_v, blk_len);
                                    for row in 0..n_rows {
                                        let h_base = row * nl;
                                        let d_base = row * nk;
                                        for il in 0..nl {
                                            let hv = c * h_vec[h_base + il];
                                            if hv != 0.0 {
                                                for ik in 0..nk {
                                                    dst[d_base + ik] += hv * t_mat[(il, ik)];
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        // D4: `i_ph * T2` using pre-contracted `scratch.d4_eff`
                        for (i_perm, &(_ip1, ip2)) in pq_perms.iter().enumerate() {
                            let base_idx = ((i_perm * n_ckap + ikk) * stride_jh + j_h) * n_jt;
                            for &i_jt in &active_jts {
                                let slot_list = &scratch.d4_eff.slots[base_idx + i_jt];
                                if slot_list.is_empty() {
                                    continue;
                                }
                                for &(ikv_r, bid) in slot_list {
                                    let buf = &scratch.d4_eff.buffers[bid];
                                    let ips_r = &v.vkap_ips[ikv_r];
                                    for (il_r, &ir) in ips_r.iter().enumerate() {
                                        let Some(t_mat) = v.t2_hh(ir, ip2, j_h, iki, ikj) else {
                                            continue;
                                        };
                                        let r_off = il_r * total_r * nk;
                                        for ir_v in 0..total_r {
                                            let kv =
                                                &buf[r_off + ir_v * nk..r_off + (ir_v + 1) * nk];
                                            if kv.iter().all(|&x| x == 0.0) {
                                                continue;
                                            }
                                            let dst = scratch
                                                .u_r
                                                .entry_mut(i_jt, slot_0, &slot_off, ir_v, blk_len);
                                            for ii in 0..ni {
                                                for ij in 0..nj {
                                                    let tv = t_mat[(ii, ij)];
                                                    if tv != 0.0 {
                                                        let d0 = (ii * nj + ij) * nk;
                                                        for ik in 0..nk {
                                                            dst[d0 + ik] += tv * kv[ik];
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        // Mirror `(iki, ikj)` -> `(ikj, iki)`
                        if iki != ikj {
                            let ex = -phase_i(ji + jj - jhf);
                            let slot_m = ((ikj * n_ckap + iki) * stride_jh + j_h) * n_ckap + ikk;
                            for &i_jt in &active_jts {
                                scratch.u_r.mirror_from(
                                    i_jt,
                                    (slot_0, slot_m),
                                    &slot_off,
                                    [ni, nj, nk],
                                    ex,
                                    &mut scratch.tmp,
                                );
                                scratch.u_l.mirror_from(
                                    i_jt,
                                    (slot_0, slot_m),
                                    &slot_off,
                                    [ni, nj, nk],
                                    ex,
                                    &mut scratch.tmp,
                                );
                            }
                        }
                    }
                }
            }
        }

        // Antisymmetrize over canonical `(iki <= ikj <= ikk, j_h)` & accumulate each query `q`.
        for (i_jt, &jt2) in jt2_list.iter().enumerate() {
            let j_tot = jtot_list[i_jt];
            let sec_wt = sym_pq * (jt2 as f64 + 1.0) / (12.0 * two_jx_p1);
            for iki in 0..n_ckap {
                let ki = v.core_kappas[iki];
                let (li, ji) = (l_from_kappa(ki), j_from_kappa(ki));
                let ei_v = &v.ckap_energies[iki];
                let ni = ei_v.len();
                for ikj in iki..n_ckap {
                    let kj = v.core_kappas[ikj];
                    let (lj, jj) = (l_from_kappa(kj), j_from_kappa(kj));
                    let ej_v = &v.ckap_energies[ikj];
                    let nj = ej_v.len();
                    let jh_lo = (ji - jj).abs().round() as usize;
                    let jh_hi = (ji + jj).round().min(v.j_hole_max as f64) as usize;
                    for ikk in ikj..n_ckap {
                        let kk = v.core_kappas[ikk];
                        if (li + lj + l_from_kappa(kk)) % 2 != par_tot {
                            continue;
                        }
                        let perm = if iki == ikj && ikj == ikk {
                            1.0
                        } else if iki == ikj || ikj == ikk {
                            3.0
                        } else {
                            6.0
                        };
                        let jk = j_from_kappa(kk);
                        let ek_v = &v.ckap_energies[ikk];
                        let nk = ek_v.len();
                        let j1_lo = (jj - jk).abs().round() as usize;
                        let j1_hi = (jj + jk).round().min(v.j_hole_max as f64) as usize;
                        let j2_lo = (jk - ji).abs().round() as usize;
                        let j2_hi = (jk + ji).round().min(v.j_hole_max as f64) as usize;
                        for j_h in jh_lo..=jh_hi {
                            let jhf = j_h as f64;
                            if j_tot < (jhf - jk).abs() - 1e-9 || j_tot > jhf + jk + 1e-9 {
                                continue;
                            }
                            let blk_len = ni * nj * nk;
                            let slot_0 = ((iki * n_ckap + ikj) * stride_jh + j_h) * n_ckap + ikk;
                            scratch.c1_ang.clear();
                            for j1 in j1_lo..=j1_hi {
                                let slot_1 = ((ikj * n_ckap + ikk) * stride_jh + j1) * n_ckap + iki;
                                if scratch.u_l.is_present(i_jt, slot_1)
                                    || scratch.u_r.is_present(i_jt, slot_1)
                                {
                                    let c = c_cyc1(ji, jj, jk, jhf, j1 as f64, j_tot);
                                    if c != 0.0 {
                                        scratch.c1_ang.push((slot_1, c));
                                    }
                                }
                            }
                            scratch.c2_ang.clear();
                            for j2 in j2_lo..=j2_hi {
                                let slot_2 = ((ikk * n_ckap + iki) * stride_jh + j2) * n_ckap + ikj;
                                if scratch.u_l.is_present(i_jt, slot_2)
                                    || scratch.u_r.is_present(i_jt, slot_2)
                                {
                                    let c = c_cyc1(jk, ji, jj, j2 as f64, jhf, j_tot);
                                    if c != 0.0 {
                                        scratch.c2_ang.push((slot_2, c));
                                    }
                                }
                            }
                            let has_l = scratch.u_l.is_present(i_jt, slot_0)
                                || scratch
                                    .c1_ang
                                    .iter()
                                    .any(|&(s, _)| scratch.u_l.is_present(i_jt, s))
                                || scratch
                                    .c2_ang
                                    .iter()
                                    .any(|&(s, _)| scratch.u_l.is_present(i_jt, s));
                            if !has_l {
                                continue;
                            }
                            let has_r = scratch.u_r.is_present(i_jt, slot_0)
                                || scratch
                                    .c1_ang
                                    .iter()
                                    .any(|&(s, _)| scratch.u_r.is_present(i_jt, s))
                                || scratch
                                    .c2_ang
                                    .iter()
                                    .any(|&(s, _)| scratch.u_r.is_present(i_jt, s));
                            if !has_r {
                                continue;
                            }
                            let gather = |u: &FlatU,
                                          v_idx: usize,
                                          c1: &[(usize, f64)],
                                          c2: &[(usize, f64)],
                                          out: &mut Vec<f64>|
                             -> bool {
                                let u0 = u.get(i_jt, slot_0, &slot_off, v_idx, blk_len);
                                let has_c1 = c1.iter().any(|&(s, _)| u.is_present(i_jt, s));
                                let has_c2 = c2.iter().any(|&(s, _)| u.is_present(i_jt, s));
                                if u0.is_none() && !has_c1 && !has_c2 {
                                    return false;
                                }
                                out.clear();
                                out.resize(blk_len, 0.0);
                                for ii in 0..ni {
                                    for ij in 0..nj {
                                        let base0 = (ii * nj + ij) * nk;
                                        for ik in 0..nk {
                                            let i0 = base0 + ik;
                                            let i1 = (ij * nk + ik) * ni + ii;
                                            let i2 = (ik * ni + ii) * nj + ij;
                                            let mut w = u0.map_or(0.0, |val| val[i0]);
                                            if has_c1 {
                                                for &(s, c) in c1 {
                                                    if let Some(val) =
                                                        u.get(i_jt, s, &slot_off, v_idx, blk_len)
                                                    {
                                                        w += c * val[i1];
                                                    }
                                                }
                                            }
                                            if has_c2 {
                                                for &(s, c) in c2 {
                                                    if let Some(val) =
                                                        u.get(i_jt, s, &slot_off, v_idx, blk_len)
                                                    {
                                                        w += c * val[i2];
                                                    }
                                                }
                                            }
                                            out[i0] = w;
                                        }
                                    }
                                }
                                true
                            };
                            for a in 0..total_l {
                                scratch.l_ok[a] = gather(
                                    &scratch.u_l,
                                    a,
                                    &scratch.c1_ang,
                                    &scratch.c2_ang,
                                    &mut scratch.l_blks[a],
                                );
                            }
                            for b in 0..total_r {
                                scratch.r_ok[b] = gather(
                                    &scratch.u_r,
                                    b,
                                    &scratch.c1_ang,
                                    &scratch.c2_ang,
                                    &mut scratch.r_blks[b],
                                );
                            }
                            let wt = sec_wt * perm;
                            for (ii, &ei) in ei_v.iter().enumerate() {
                                for (ij, &ej) in ej_v.iter().enumerate() {
                                    let base = (ii * nj + ij) * nk;
                                    let e_base = ei + ej - e_pq;
                                    for (ik, &ek) in ek_v.iter().enumerate() {
                                        let idx = base + ik;
                                        let e_ijk = e_base + ek;
                                        for q in 0..n_q {
                                            let (l0, nl) = l_meta[q];
                                            let (r0, nr) = r_meta[q];
                                            let d = q_eps[q] + e_ijk;
                                            ensure!(
                                                d != 0.0,
                                                "singular IP 3h2p triples denominator"
                                            );
                                            let inv = wt / d;
                                            let loc = &mut locs[q];
                                            for a in 0..nl {
                                                if !scratch.l_ok[l0 + a] {
                                                    continue;
                                                }
                                                let wl = scratch.l_blks[l0 + a][idx];
                                                if wl == 0.0 {
                                                    continue;
                                                }
                                                let wli = wl * inv;
                                                for b in 0..nr {
                                                    if scratch.r_ok[r0 + b] {
                                                        loc[(a, b)] +=
                                                            wli * scratch.r_blks[r0 + b][idx];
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
            }
        }
        Ok(locs)
    };

    #[cfg(not(target_arch = "wasm32"))]
    let groups: Vec<Result<Vec<Mat<f64>>>> =
        virt_groups.par_iter().map_init(make_scratch, |sc, g| eval_group(sc, g)).collect();
    #[cfg(target_arch = "wasm32")]
    let groups: Vec<Result<Vec<Mat<f64>>>> = {
        let mut sc = make_scratch();
        virt_groups.iter().map(|g| eval_group(&mut sc, g)).collect()
    };

    let mut totals: Vec<Mat<f64>> =
        (0..n_q).map(|q| Mat::zeros(l_meta[q].1, r_meta[q].1)).collect();
    for g in groups {
        for (dst, src) in totals.iter_mut().zip(g?) {
            *dst += &src;
        }
    }
    Ok(totals)
}

/// Evaluate the exact `n_l x n_r` `IP-EOM-CCSD(T)*` `3h2p` Schur-complement matrix
/// `M[a, b] = <L_a | Hbar_{SD,3} (eps I - D_{3h2p})^{-1} Hbar_{3,SD} | R_b>`
/// in channel `kap_x` at removal energy `eps`.
#[cfg(test)]
pub(crate) fn eval_ip_triples_star_mat(
    v: &IpTriplesVertices<'_>,
    kap_x: i32,
    singles: &[usize],
    pairs: &[PairState],
    l_vecs: &[&[f64]],
    r_vecs: &[&[f64]],
    eps: f64,
) -> Result<Mat<f64>> {
    let mut mats = eval_ip_triples_star_batch(v, kap_x, singles, pairs, &[(eps, l_vecs, r_vecs)])?;
    Ok(mats.pop().unwrap())
}

/// 16-node Chebyshev-Lobatto interpolant of the off-shell `IP-EOM-CCSD(T)*` `3h2p` self-energy
/// `Delta Sigma_kappa^{(3h2p)}(eps)` on the Mobius map `t(eps) = S0 / (eps_max + S0 - eps) in (0, 1]`.
pub(crate) struct IpTriples3h2pTable {
    eps_max: f64,
    n1: usize,
    coeffs: Vec<Mat<f64>>,
}

impl IpTriples3h2pTable {
    const N_NODES: usize = 16;
    const S0: f64 = 1.0;

    /// Build the Chebyshev-Lobatto table for channel `kap_x` from its converged `(B, C, D)`
    /// `IpHoleSelfEnergy` kernel in ONE batched `eval_ip_triples_star_batch` pass.
    pub(crate) fn build(
        verts: &IpTriplesVertices<'_>,
        kap_x: i32,
        tbl: &IpHoleSelfEnergy,
    ) -> Result<Self, String> {
        let n1 = tbl.singles.len();
        let n2 = tbl.pairs.len();
        let eps_max = tbl.eps_max;
        if n1 == 0 || !eps_max.is_finite() {
            return Ok(Self { eps_max, n1, coeffs: vec![Mat::zeros(n1, n1)] });
        }

        // Chebyshev-Lobatto nodes on `t in [0, 1]`: `t_k = 0.5 * (1 - cos(pi * k / (N - 1)))`,
        // with `k = 0 -> t = 0 -> Delta Sigma = 0` identically.
        let n = Self::N_NODES;
        let mut node_eps = Vec::with_capacity(n - 1);
        let mut all_l: Vec<Vec<Vec<f64>>> = Vec::with_capacity(n - 1);
        let mut all_r: Vec<Vec<Vec<f64>>> = Vec::with_capacity(n - 1);
        for k in 1..n {
            let theta = std::f64::consts::PI * (k as f64) / ((n - 1) as f64);
            let t = 0.5 * (1.0 - theta.cos());
            let eps_k = eps_max + Self::S0 * (1.0 - 1.0 / t);
            let (r_2h1p, _) = tbl.eval_right_resolvent(eps_k)?;
            let l_2h1p = tbl.eval_left_b_resolvent(eps_k)?;
            let mut l_vecs: Vec<Vec<f64>> = Vec::with_capacity(n1);
            let mut r_vecs: Vec<Vec<f64>> = Vec::with_capacity(n1);
            for a in 0..n1 {
                let mut lv = vec![0.0_f64; n1 + n2];
                lv[a] = 1.0;
                for c in 0..n2 {
                    lv[n1 + c] = l_2h1p[(a, c)];
                }
                l_vecs.push(lv);
                let mut rv = vec![0.0_f64; n1 + n2];
                rv[a] = 1.0;
                for r in 0..n2 {
                    rv[n1 + r] = r_2h1p[(r, a)];
                }
                r_vecs.push(rv);
            }
            node_eps.push(eps_k);
            all_l.push(l_vecs);
            all_r.push(r_vecs);
        }

        let l_refs: Vec<Vec<&[f64]>> =
            all_l.iter().map(|v| v.iter().map(Vec::as_slice).collect()).collect();
        let r_refs: Vec<Vec<&[f64]>> =
            all_r.iter().map(|v| v.iter().map(Vec::as_slice).collect()).collect();
        let queries: Vec<IpStarQuery<'_>> =
            (0..n - 1).map(|i| (node_eps[i], l_refs[i].as_slice(), r_refs[i].as_slice())).collect();

        let mut samples: Vec<Mat<f64>> = Vec::with_capacity(n);
        samples.push(Mat::zeros(n1, n1));
        samples.extend(
            eval_ip_triples_star_batch(verts, kap_x, &tbl.singles, &tbl.pairs, &queries)
                .map_err(|e| e.to_string())?,
        );

        // Standard discrete cosine transform for Chebyshev coefficients on `x = 2t - 1 in [-1, 1]`
        let mut coeffs: Vec<Mat<f64>> = Vec::with_capacity(n);
        let scale = 2.0 / ((n - 1) as f64);
        for j in 0..n {
            let mut cj = Mat::<f64>::zeros(n1, n1);
            for (k, sk) in samples.iter().enumerate() {
                let wk = if k == 0 || k == n - 1 { 0.5 } else { 1.0 };
                let x_angle = std::f64::consts::PI * ((n - 1 - k) as f64) / ((n - 1) as f64);
                let tk = wk * ((j as f64) * x_angle).cos();
                for c in 0..n1 {
                    for r in 0..n1 {
                        cj[(r, c)] += scale * tk * sk[(r, c)];
                    }
                }
            }
            if j == 0 || j == n - 1 {
                for c in 0..n1 {
                    for r in 0..n1 {
                        cj[(r, c)] *= 0.5;
                    }
                }
            }
            coeffs.push(cj);
        }
        Ok(Self { eps_max, n1, coeffs })
    }

    /// Evaluate the interpolated `n1 x n1` `3h2p` shift matrix at `eps.min(eps_max)` via Clenshaw.
    pub(crate) fn eval(&self, eps: f64) -> Mat<f64> {
        if self.n1 == 0 || !eps.is_finite() {
            return Mat::zeros(self.n1, self.n1);
        }
        let ec = eps.min(self.eps_max);
        let t = Self::S0 / (self.eps_max + Self::S0 - ec);
        let x = 2.0 * t - 1.0;
        let two_x = 2.0 * x;
        let m = self.coeffs.len();
        if m == 1 {
            return self.coeffs[0].clone();
        }
        let mut b0 = Mat::<f64>::zeros(self.n1, self.n1);
        let mut b1 = Mat::<f64>::zeros(self.n1, self.n1);
        let mut b2 = Mat::<f64>::zeros(self.n1, self.n1);
        for k in (1..m).rev() {
            let ck = &self.coeffs[k];
            for c in 0..self.n1 {
                for r in 0..self.n1 {
                    b0[(r, c)] = two_x * b1[(r, c)] - b2[(r, c)] + ck[(r, c)];
                }
            }
            std::mem::swap(&mut b2, &mut b1);
            std::mem::swap(&mut b1, &mut b0);
        }
        let c0 = &self.coeffs[0];
        for c in 0..self.n1 {
            for r in 0..self.n1 {
                b0[(r, c)] = x * b1[(r, c)] - b2[(r, c)] + c0[(r, c)];
            }
        }
        b0
    }
}
