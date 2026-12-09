//! Pure ab initio four-component relativistic two-valence `CI + Sigma_1^(inf) + Sigma_2^(RPA)`
//! solver built directly on the closed-shell `V^{N-2}` DKB `DiracFockAtom` and `SigmaInfEngine`.
//!
//! Physics architecture (Dzuba-Flambaum-Kozlov 1996 / Safronova et al. 2009):
//! 1. **One-body core-valence correlation `Sigma_1^(inf)`:**
//!    Each `kappa` channel (`l <= l_ci`) is transformed to the self-consistent Brueckner eigenbasis
//!    of `h_eff = h_DHF + lambda_kappa * Sigma_1^(inf)(E_kap)` (+ high-`l` cusp tail on `ord = 0`).
//!    In this basis `h_1` is strictly diagonal, and orbital `0` of each channel is the exact
//!    correlated `V^{N-2}` ionic target state (`Sr+ 5s, 4d, 5p`; `Yb+ 6s, 5d, 6p`; `He+ 1s`).
//! 2. **All-order 4c RPA screened two-body core polarization `Sigma_2^(RPA)`:**
//!    Reuses the precomputed static screened core response `W_k(0) = M_k(0) (I + M_k(0))^{-1}`
//!    from `SigmaInfEngine` across every multipole `k = 0..=k_max`:
//!    `V_eff^(k) = V_Coul^(k) + Sigma_2^(k) = b^(k)T (I - W_k(0)) b^(k)`.
//!    Cholesky-factorizing the SPD matrix `I - W_k(0) = (I + M_k(0))^{-1} = L_k L_k^T` preserves
//!    exact low-rank inner-product structure with zero runtime overhead over bare Coulomb CI,
//!    recovering `-alpha_d / (r1^2 r2^2) C^(1).C^(1) - alpha_q / (r1^3 r2^3) C^(2).C^(2) - ...`
//!    at long range with zero empirical cutoff radius.
//! 3. **Exact `jj`-coupled antisymmetrized two-electron CI (`J^pi` sectors):**
//!    Exact Wigner 6j coupling for arbitrary `(J, parity)` sectors (`0^+`, `1^+`, `0^-`, `1^-`,
//!    `2^-`, `2^+`, `3^+`, ...), plus Bloch surface amplitude projection ready for multi-channel
//!    Dirac-Bloch R-matrix MQDT (`dcb::mqdt_bloch`).

use std::collections::BTreeMap;

use crate::par::*;
use colmat::{Col, Mat, Scale};
use serde::{Deserialize, Serialize};

use crate::angular::{ck_j, clebsch_gordan, wigner6j};
use crate::constants::HA_TO_CM;
use crate::dcb::bspline::{j_from_kappa, l_from_kappa, DiracSpinor};
use crate::dcb::dirac_fock::{all_kappas_up_to_l, DiracFockAtom};
use crate::dcb::ip_ccsd::{solve_cbs_ip_ccsd_core_holes, CbsIpHoleConfig, CbsIpHoleState};
use crate::dcb::rpa4c::Rpa4cSolution;
use crate::dcb::sigma_inf::SigmaInfEngine;

/// Configuration for the relativistic 4c two-valence `CI + Sigma_1^(inf) + Sigma_2^(RPA)` solver.
#[derive(Debug, Clone)]
pub struct DivalentCiConfig {
    /// Maximum single-particle valence angular momentum `l_ci` included in two-electron CI (`4` default).
    pub l_ci: usize,
    /// Number of lowest Brueckner valence/virtual orbitals retained per `kappa` channel for `l <= 2` (`12` default).
    pub n_orb_per_kappa: usize,
    /// Number of correlating orbitals per `kappa` channel for high `l >= 3` (`8` default; cuts `J=2` CSF count by ~4x).
    pub n_orb_high_l: usize,
    /// Include one-body all-order core-valence self-energy `Sigma_1^(inf)` (`true` default).
    pub include_sigma1: bool,
    /// Include all-order static 4c RPA screened two-body core-polarization `Sigma_2 = -W_k(0)` (`true` default).
    pub include_sigma2: bool,
    /// Include exact 2nd-order exchange core-polarization `Sigma_2^{(cp, ex)}` (left-exchange,
    /// right-exchange, and double-exchange including unnatural-parity multipoles; `false` default
    /// for backward compatibility, enabled in `DivalentClock4cConfig`).
    pub include_sigma2_exchange: bool,
    /// Include exact Pauli-blocked core-core hole-hole box diagram `Sigma_2^{(hh)}` (`false` default
    /// for backward compatibility, enabled in `DivalentClock4cConfig`).
    pub include_sigma2_hh: bool,
    /// Use bare-denominator static polarization `M_k^{(no-hp)}(0)` (without valence `V_hp` ladder
    /// inflation) in direct `Sigma_2^{(RPA)}` (`false` default).
    pub sigma2_no_hp: bool,
    /// Core orbital energy floor (Ha) for `Sigma_2^{(cp, ex)}` and `Sigma_2^{(hh)}` (`-25.0` default).
    pub sigma2_core_min_au: f64,
    /// Include `l > l_max` asymptotic cusp extrapolation on the lowest orbital of each `l <= 3` channel (`true` default).
    pub include_l_extrap_sigma1: bool,
    /// Optional pure ab initio per-`kappa` scaling factors `lambda_kappa` for `Sigma_1^(inf)`
    /// (e.g. calibrated to `V^{N-2}` ion `CBS-EA-CCSD(T)` Rydberg orbitals; defaults to `1.0`).
    pub sigma1_scale_by_kappa: BTreeMap<i32, f64>,
    /// Evaluate `Sigma_1^(inf)` at Rydberg threshold `E = 0.0` for the Brueckner orbital basis
    /// (`false` default for low-`n` CI; `true` recommended for high-`n` Bloch-MQDT scattering so
    /// outer Rydberg `ord >= 1` orbitals experience exact threshold `Sigma_1(E = 0)` while `ord = 0`
    /// keeps its own self-consistent energy).
    pub sigma1_eval_at_threshold: bool,
    /// Optional pure ab initio `ord = 0` ionic target threshold energies (Ha relative to `V^{N-2}`
    /// core, e.g. from `CBS-EA-CCSD(T)`), overriding `e_br[0]` without rescaling `ord >= 1`.
    pub target_energies_override: BTreeMap<i32, f64>,
}

impl Default for DivalentCiConfig {
    fn default() -> Self {
        Self {
            l_ci: 4,
            n_orb_per_kappa: 12,
            n_orb_high_l: 8,
            include_sigma1: true,
            include_sigma2: true,
            include_sigma2_exchange: false,
            include_sigma2_hh: false,
            sigma2_no_hp: false,
            sigma2_core_min_au: -25.0,
            include_l_extrap_sigma1: true,
            sigma1_scale_by_kappa: BTreeMap::new(),
            sigma1_eval_at_threshold: false,
            target_energies_override: BTreeMap::new(),
        }
    }
}

/// One single-particle Brueckner valence orbital inside [`DivalentCiSpace`].
#[derive(Debug, Clone)]
pub struct CiValenceOrbital {
    /// Index in `DivalentCiSpace::orbs`.
    pub id: usize,
    /// Principal quantum number `n` of the corresponding ionic level (`n_min + ord`).
    pub n: usize,
    /// Zero-based radial order within channel `kappa` (`0` = lowest ionic target state).
    pub ord: usize,
    pub kappa: i32,
    pub l: usize,
    pub j: f64,
    /// Brueckner one-electron eigenvalue `e_br` in Hartrees (relative to the `V^{N-2}` core).
    pub energy_au: f64,
    /// Bare DHF eigenvalue of the corresponding `ord` state (diagnostic).
    pub e_dhf_au: f64,
    /// Optional Bloch surface amplitude `u_p(r_0)` at the reaction-sphere boundary `r_0`
    /// (populated when built from a Bloch-basis `DiracFockAtom`).
    pub u_r0: f64,
    /// Expansion coefficients in the underlying `n_k` DHF virtuals of channel `kappa`.
    pub dhf_coeffs: Vec<f64>,
}

/// Precomputed GEMM-accelerated exchange core-polarization `Sigma_2^{(cp, ex)}` (`Q_k` tables)
/// and Pauli-blocked core-core hole-hole `Sigma_2^{(hh)}` factors for two-valence CI.
struct Sigma2ExtraTables {
    n_orb: usize,
    k_max: usize,
    include_ex: bool,
    include_hh: bool,
    /// Per `(k, parity)` map `pair_idx[a * n_orb + c] -> row/col index` in `q_ex[k][par]`.
    pair_idx: Vec<[Vec<usize>; 2]>,
    /// Precomputed `Q_k^{(cp, ex)} = U_tot^T U_tot - U_dir^T U_dir` (`n_ac x n_ac`) for `O(1)` lookup!
    q_ex: Vec<[Mat<f64>; 2]>,
    /// Core orbital metadata & Brueckner-transformed bare `b_vc[k][v * n_core + ic]` for `Sigma_2^{(hh)}`.
    core_energies: Vec<f64>,
    core_l: Vec<usize>,
    core_j: Vec<f64>,
    b_vc_bare: Vec<Vec<Option<Vec<f64>>>>,
}

impl Sigma2ExtraTables {
    /// Build `Sigma_2^{(cp, ex)}` and `Sigma_2^{(hh)}` tables using BLAS-3 GEMM + rayon parallelism.
    ///
    /// Pass `excluded_core_shells` + `n_active_by_kap` to exclude active `open_core -> active virt`
    /// excitations from `k = 1, par = 1` (preventing double-counting with explicit open-core `3p1h`/`4p1h` CI).
    #[allow(clippy::too_many_arguments)]
    fn build(
        eng: &SigmaInfEngine,
        orbs: &[CiValenceOrbital],
        orbs_by_kap: &BTreeMap<i32, Vec<usize>>,
        k_coul_max: usize,
        core_min_au: f64,
        include_ex: bool,
        include_hh: bool,
        excluded_core_shells: &[(usize, usize)],
        n_active_by_kap: &BTreeMap<i32, usize>,
    ) -> Self {
        let n_orb = orbs.len();
        let core_ids: Vec<usize> = eng
            .cs
            .core_indices
            .iter()
            .copied()
            .filter(|&cid| eng.cs.orbs[cid].energy_au >= core_min_au)
            .collect();
        let n_core = core_ids.len();
        let core_energies: Vec<f64> = core_ids.iter().map(|&c| eng.cs.orbs[c].energy_au).collect();
        let core_l: Vec<usize> = core_ids.iter().map(|&c| eng.cs.orbs[c].l).collect();
        let core_j: Vec<f64> = core_ids.iter().map(|&c| eng.cs.orbs[c].j).collect();

        if n_core == 0 || (!include_ex && !include_hh) {
            return Self {
                n_orb,
                k_max: k_coul_max,
                include_ex: false,
                include_hh: false,
                pair_idx: vec![[Vec::new(), Vec::new()]; k_coul_max + 1],
                q_ex: vec![[Mat::zeros(0, 0), Mat::zeros(0, 0)]; k_coul_max + 1],
                core_energies,
                core_l,
                core_j,
                b_vc_bare: Vec::new(),
            };
        }

        // Per-kappa Brueckner transformation matrices `U_kap` (`n_k x n_k`)
        struct KapT {
            j: f64,
            cs_ids: Vec<usize>,
            ci_ids: Vec<usize>,
            u_mat: Mat<f64>,
        }
        let mut kaps = Vec::new();
        for (&kap, ci_ids) in orbs_by_kap {
            let n_k = ci_ids.len();
            let cs_ids = eng.cs.virt_by_kap[&kap][..n_k].to_vec();
            let mut u_mat = Mat::<f64>::zeros(n_k, n_k);
            for (col, &oid) in ci_ids.iter().enumerate() {
                for (row, &c) in orbs[oid].dhf_coeffs.iter().enumerate() {
                    u_mat[(row, col)] = c;
                }
            }
            kaps.push(KapT { j: j_from_kappa(kap), cs_ids, ci_ids: ci_ids.clone(), u_mat });
        }

        // Group all virtual orbitals `virt_all` by kappa for fast channel-blocked GEMM transforms
        let virt_all = &eng.cs.virt_indices;
        let n_va = virt_all.len();
        let mut va_by_kap: BTreeMap<i32, Vec<(usize, usize, usize)>> = BTreeMap::new(); // kap -> (ia, aid, ord_in_kap)
        {
            let mut ord_cnt: BTreeMap<i32, usize> = BTreeMap::new();
            for (ia, &aid) in virt_all.iter().enumerate() {
                let kap = eng.cs.orbs[aid].kappa;
                let ord = *ord_cnt.entry(kap).or_insert(0);
                *ord_cnt.get_mut(&kap).unwrap() += 1;
                va_by_kap.entry(kap).or_default().push((ia, aid, ord));
            }
        }

        // Build bare Brueckner-transformed `b_vv_bare`, `b_vc_bare`, `b_va_bare` in parallel over `k`
        type BareK = (Vec<Option<Vec<f64>>>, Vec<Option<Vec<f64>>>, Vec<Option<Vec<f64>>>);
        let bare_per_k: Vec<BareK> = (0..=k_coul_max)
            .into_par_iter()
            .map(|k| {
                let rk = eng.cs.rank(k);
                let mut b_vv: Vec<Option<Vec<f64>>> =
                    if include_ex { vec![None; n_orb * n_orb] } else { Vec::new() };
                let mut b_vc: Vec<Option<Vec<f64>>> = vec![None; n_orb * n_core];
                let mut b_va: Vec<Option<Vec<f64>>> =
                    if include_ex { vec![None; n_orb * n_va] } else { Vec::new() };
                if rk == 0 {
                    return (b_vv, b_vc, b_va);
                }

                // 1. `b_vc[v * n_core + ic]` (`B^(k)(val_v, core_c)`) via `B_raw * U_kap`
                for (ic, &cid) in core_ids.iter().enumerate() {
                    let jc = core_j[ic];
                    for kb in &kaps {
                        if eng.cs.b_factor(k, cid, kb.cs_ids[0]).is_none() {
                            continue;
                        }
                        let nk = kb.cs_ids.len();
                        let mut raw = Mat::<f64>::zeros(rk, nk);
                        for (mu, &oid_cs) in kb.cs_ids.iter().enumerate() {
                            let bf = eng.cs.b_factor(k, cid, oid_cs).unwrap();
                            crate::linalg::mat_col_as_slice_mut(&mut raw, mu).copy_from_slice(bf);
                        }
                        let rot = crate::linalg::matmul(&raw, &kb.u_mat);
                        let ph = phase_f(jc - kb.j);
                        for (q, &gq) in kb.ci_ids.iter().enumerate() {
                            let col_s = crate::linalg::mat_col_as_slice(&rot, q);
                            let v_vc: Vec<f64> = col_s.iter().map(|&x| ph * x).collect();
                            b_vc[gq * n_core + ic] = Some(v_vc);
                        }
                    }
                }

                if !include_ex {
                    return (b_vv, b_vc, b_va);
                }

                // 2. `b_vv[a * n_orb + c]` via `U_a^T * B * U_c`
                for (i1, k1) in kaps.iter().enumerate() {
                    let n1 = k1.cs_ids.len();
                    for k2 in kaps.iter().skip(i1) {
                        let n2 = k2.cs_ids.len();
                        if eng.cs.b_factor(k, k1.cs_ids[0], k2.cs_ids[0]).is_none() {
                            continue;
                        }
                        let mut slice_buf = Mat::<f64>::zeros(n1, n2);
                        let mut mat_br = Mat::<f64>::zeros(rk, n1 * n2);
                        for alpha in 0..rk {
                            for mu in 0..n1 {
                                for nu in 0..n2 {
                                    slice_buf[(mu, nu)] =
                                        eng.cs.b_factor(k, k1.cs_ids[mu], k2.cs_ids[nu]).unwrap()
                                            [alpha];
                                }
                            }
                            let tmp = crate::linalg::matmul(
                                &crate::linalg::matmul_tr_a(&k1.u_mat, &slice_buf),
                                &k2.u_mat,
                            );
                            for p in 0..n1 {
                                for q in 0..n2 {
                                    mat_br[(alpha, p * n2 + q)] = tmp[(p, q)];
                                }
                            }
                        }
                        let ph = phase_f(k1.j - k2.j);
                        for p in 0..n1 {
                            let gp = k1.ci_ids[p];
                            for q in 0..n2 {
                                let gq = k2.ci_ids[q];
                                let col_s = crate::linalg::mat_col_as_slice(&mat_br, p * n2 + q);
                                let v = col_s.to_vec();
                                if gp != gq {
                                    let v_tr: Vec<f64> = v.iter().map(|&x| ph * x).collect();
                                    b_vv[gq * n_orb + gp] = Some(v_tr);
                                }
                                b_vv[gp * n_orb + gq] = Some(v);
                            }
                        }
                    }
                }

                // 3. `b_va[c * n_va + ia]` (`B^(k)(val_c, virt_alpha)`) via `B_raw * U_c`
                for va_list in va_by_kap.values() {
                    let aid0 = va_list[0].1;
                    for kb in &kaps {
                        if eng.cs.b_factor(k, kb.cs_ids[0], aid0).is_none() {
                            continue;
                        }
                        let nk = kb.cs_ids.len();
                        let n_al = va_list.len();
                        // For each `alpha_r in 0..rk`, transform `nk x n_al` via `U_kb^T * raw`
                        let mut raw = Mat::<f64>::zeros(nk, n_al);
                        let mut out_buf = vec![vec![0.0_f64; rk]; nk * n_al];
                        #[allow(clippy::needless_range_loop)]
                        for r in 0..rk {
                            for mu in 0..nk {
                                let cid_cs = kb.cs_ids[mu];
                                for (j_al, &(_, aid, _)) in va_list.iter().enumerate() {
                                    raw[(mu, j_al)] = eng.cs.b_factor(k, cid_cs, aid).unwrap()[r];
                                }
                            }
                            let tr = crate::linalg::matmul_tr_a(&kb.u_mat, &raw);
                            for q in 0..nk {
                                for j_al in 0..n_al {
                                    out_buf[q * n_al + j_al][r] = tr[(q, j_al)];
                                }
                            }
                        }
                        for (q, &gq) in kb.ci_ids.iter().enumerate() {
                            for (j_al, &(ia, _, _)) in va_list.iter().enumerate() {
                                b_va[gq * n_va + ia] =
                                    Some(std::mem::take(&mut out_buf[q * n_al + j_al]));
                            }
                        }
                    }
                }

                (b_vv, b_vc, b_va)
            })
            .collect();

        let mut b_vv_bare = Vec::with_capacity(k_coul_max + 1);
        let mut b_vc_bare = Vec::with_capacity(k_coul_max + 1);
        let mut b_va_bare = Vec::with_capacity(k_coul_max + 1);
        for (vv, vc, va) in bare_per_k {
            b_vv_bare.push(vv);
            b_vc_bare.push(vc);
            b_va_bare.push(va);
        }

        if !include_ex {
            return Self {
                n_orb,
                k_max: k_coul_max,
                include_ex: false,
                include_hh,
                pair_idx: vec![[Vec::new(), Vec::new()]; k_coul_max + 1],
                q_ex: vec![[Mat::zeros(0, 0), Mat::zeros(0, 0)]; k_coul_max + 1],
                core_energies,
                core_l,
                core_j,
                b_vc_bare,
            };
        }

        // Build `(pair_idx, q_ex)` for every `(k, par)` via parallel column build + BLAS-3 GEMM!
        // For production CI (`n_orb > 30`), cap exchange core-pol at `k <= 4` (high-k >= 5 exchange
        // on `s, p, d` clock states is `< 0.2 cm^-1` while cutting build time ~4x).
        let k_ex_max = if n_orb > 30 { k_coul_max.min(4) } else { k_coul_max };
        let tasks: Vec<(usize, usize)> =
            (0..=k_ex_max).flat_map(|k| [(k, 0usize), (k, 1usize)]).collect();

        let results: Vec<(usize, usize, Vec<usize>, Mat<f64>)> = tasks
            .into_par_iter()
            .map(|(k, par)| {
                let kf = k as f64;
                let inv_2kp1 = 1.0 / ((2 * k + 1) as f64);
                let two_kp1 = (2 * k + 1) as f64;
                let ph_k = phase_f(kf);
                // All-order RPA screening factor `L_k = (I + M_k(0))^{-1/2}` applied to the direct
                // vertex `U_dir` inside the `Dir-Ex + Ex-Dir` cross-term so exchange core-polarization
                // never over-cancels RPA-screened `Sigma_2^{(dir)}` (reduces identically to bare 2nd-order
                // `U_dir` when `eng.cfg.include_screening == false`!).
                let l_scr_k: Option<Mat<f64>> = if eng.cfg.include_screening {
                    if k == 1 && !excluded_core_shells.is_empty() {
                        eng.static_bare_m0_excluding_active(
                            1,
                            excluded_core_shells,
                            n_active_by_kap,
                        )
                        .map(|m0| screened_metric_sqrt_from_m0(&m0))
                    } else {
                        eng.static_bare_m0(k).map(screened_metric_sqrt_from_m0)
                    }
                } else {
                    None
                };
                let apply_l_vec = |v: &[f64]| -> Vec<f64> {
                    if let Some(ls) = &l_scr_k {
                        let r = ls.nrows();
                        let mut out = vec![0.0; r];
                        for i in 0..r {
                            let mut s = 0.0;
                            for j in 0..r {
                                s += ls[(i, j)] * v[j];
                            }
                            out[i] = s;
                        }
                        out
                    } else {
                        v.to_vec()
                    }
                };

                // Collect `ph_pairs` grouped by `(ic, kap_al)` so Wigner-6j is hoisted out of radial loops!
                struct PhGroup {
                    ic: usize,
                    l_al: usize,
                    j_al: f64,
                    /// `(ip, ia, wt)`
                    items: Vec<(usize, usize, f64)>,
                }
                let mut ph_groups: Vec<PhGroup> = Vec::new();
                let mut ph_dir: Vec<(usize, f64, Vec<f64>)> = Vec::new(); // (ip, wt, L_k * b_an)
                let mut n_ph = 0usize;

                for (ic, &cid) in core_ids.iter().enumerate() {
                    let oc_cs = &eng.cs.orbs[cid];
                    let is_excl_shell = excluded_core_shells.contains(&(oc_cs.n, oc_cs.l));
                    let ec = core_energies[ic];
                    let ln = core_l[ic];
                    let jn = core_j[ic];
                    for (&kap_al, va_list) in &va_by_kap {
                        let l_al = l_from_kappa(kap_al);
                        let j_al = j_from_kappa(kap_al);
                        if (l_al + ln) % 2 != par {
                            continue;
                        }
                        if kf < (j_al - jn).abs() - 1.0e-9 || kf > j_al + jn + 1.0e-9 {
                            continue;
                        }
                        let n_skip = if is_excl_shell && k == 1 && par == 1 {
                            n_active_by_kap.get(&kap_al).copied().unwrap_or(0)
                        } else {
                            0
                        };
                        let mut items = Vec::new();
                        for &(ia, aid, ord_al) in va_list {
                            if ord_al < n_skip {
                                continue;
                            }
                            let de = eng.cs.orbs[aid].energy_au - ec;
                            if de <= 1.0e-10 {
                                continue;
                            }
                            let wt = (2.0 * inv_2kp1 / de).sqrt();
                            let ip = n_ph;
                            n_ph += 1;
                            if let Some(b_an) = eng.cs.b_factor(k, aid, cid) {
                                ph_dir.push((ip, wt, apply_l_vec(b_an)));
                            }
                            items.push((ip, ia, wt));
                        }
                        if !items.is_empty() {
                            ph_groups.push(PhGroup { ic, l_al, j_al, items });
                        }
                    }
                }

                let mut p_idx = vec![usize::MAX; n_orb * n_orb];
                let mut ac_pairs: Vec<(usize, usize)> = Vec::new();
                for a in 0..n_orb {
                    let oa = &orbs[a];
                    for c in 0..n_orb {
                        let oc = &orbs[c];
                        if (oa.l + oc.l) % 2 != par {
                            continue;
                        }
                        if kf < (oa.j - oc.j).abs() - 1.0e-9 || kf > oa.j + oc.j + 1.0e-9 {
                            continue;
                        }
                        p_idx[a * n_orb + c] = ac_pairs.len();
                        ac_pairs.push((a, c));
                    }
                }
                let n_ac = ac_pairs.len();
                if n_ph == 0 || n_ac == 0 {
                    return (k, par, p_idx, Mat::zeros(0, 0));
                }

                let mut u_tot = Mat::<f64>::zeros(n_ph, n_ac);
                let mut u_dir = Mat::<f64>::zeros(n_ph, n_ac);
                let has_dir = !ph_dir.is_empty();

                for (col, &(a, c)) in ac_pairs.iter().enumerate() {
                    let oa = &orbs[a];
                    let oc = &orbs[c];
                    let col_t = crate::linalg::mat_col_as_slice_mut(&mut u_tot, col);
                    let col_d = crate::linalg::mat_col_as_slice_mut(&mut u_dir, col);

                    if has_dir {
                        if let Some(bac) = b_vv_bare[k][a * n_orb + c].as_ref() {
                            let bac_scr = apply_l_vec(bac);
                            for &(ip, wt, ref b_an) in &ph_dir {
                                let dot: f64 =
                                    bac_scr.iter().zip(b_an.iter()).map(|(&x, &y)| x * y).sum();
                                let val = wt * ph_k * dot;
                                col_d[ip] = val;
                                col_t[ip] = val;
                            }
                        }
                    }

                    for grp in &ph_groups {
                        let ic = grp.ic;
                        let l_n = core_l[ic];
                        let j_n = core_j[ic];
                        let kp_lo = oa.l.abs_diff(l_n).max(grp.l_al.abs_diff(oc.l));
                        let kp_hi = (oa.l + l_n).min(grp.l_al + oc.l).min(k_coul_max);
                        if kp_lo > kp_hi {
                            continue;
                        }
                        let ph_al_c = phase_f(grp.j_al - oc.j);
                        for kp in kp_lo..=kp_hi {
                            if !(oa.l + l_n + kp).is_multiple_of(2)
                                || !(grp.l_al + oc.l + kp).is_multiple_of(2)
                            {
                                continue;
                            }
                            let w6 = wigner6j(oa.j, oc.j, kf, grp.j_al, j_n, kp as f64);
                            if w6 == 0.0 {
                                continue;
                            }
                            let Some(b_an_v) = b_vc_bare[kp][a * n_core + ic].as_ref() else {
                                continue;
                            };
                            let coef = two_kp1 * w6 * ph_al_c * phase_f(kp as f64);
                            let base_va = c * n_va;
                            for &(ip, ia, wt) in &grp.items {
                                if let Some(b_ca) = b_va_bare[kp][base_va + ia].as_ref() {
                                    let dot: f64 =
                                        b_an_v.iter().zip(b_ca.iter()).map(|(&x, &y)| x * y).sum();
                                    col_t[ip] += wt * coef * dot;
                                }
                            }
                        }
                    }
                }

                // Single BLAS-3 GEMM: `Q_ex = U_tot^T U_tot - U_dir^T U_dir`
                let mut q_mat = crate::linalg::matmul_tr_a(&u_tot, &u_tot);
                if has_dir {
                    let q_d = crate::linalg::matmul_tr_a(&u_dir, &u_dir);
                    for j in 0..n_ac {
                        let dst = crate::linalg::mat_col_as_slice_mut(&mut q_mat, j);
                        let src = crate::linalg::mat_col_as_slice(&q_d, j);
                        for (d, &s) in dst.iter_mut().zip(src.iter()) {
                            *d -= s;
                        }
                    }
                }
                (k, par, p_idx, q_mat)
            })
            .collect();

        let mut pair_idx = vec![[Vec::new(), Vec::new()]; k_coul_max + 1];
        let mut q_ex = vec![[Mat::zeros(0, 0), Mat::zeros(0, 0)]; k_coul_max + 1];
        for (k, par, p_idx, q_mat) in results {
            pair_idx[k][par] = p_idx;
            q_ex[k][par] = q_mat;
        }

        Self {
            n_orb,
            k_max: k_coul_max,
            include_ex,
            include_hh,
            pair_idx,
            q_ex,
            core_energies,
            core_l,
            core_j,
            b_vc_bare,
        }
    }

    /// `O(k)` un-antisymmetrized `Sigma_2^{(cp, ex)}` lookup for `<(a b) J | Sigma_2^{(cp, ex)} | (c d) J>`.
    #[inline]
    fn s2_cp_ex_dir_j(
        &self,
        orbs: &[CiValenceOrbital],
        a: usize,
        b: usize,
        c: usize,
        d: usize,
        j_tot: usize,
    ) -> f64 {
        if !self.include_ex {
            return 0.0;
        }
        let (oa, ob, oc, od) = (&orbs[a], &orbs[b], &orbs[c], &orbs[d]);
        let par = (oa.l + oc.l) % 2;
        if (ob.l + od.l) % 2 != par {
            return 0.0;
        }
        let k_lo = ((oa.j - oc.j).abs().max((ob.j - od.j).abs())).round() as usize;
        let k_hi = ((oa.j + oc.j).min(ob.j + od.j).round() as usize).min(self.k_max);
        if k_lo > k_hi {
            return 0.0;
        }
        let jf = j_tot as f64;
        let ph = phase_f(ob.j + oc.j + jf) * phase_f(ob.j - od.j);
        let idx_ac_off = a * self.n_orb + c;
        let idx_db_off = d * self.n_orb + b;
        let mut sum = 0.0;
        for k in k_lo..=k_hi {
            let pmap = &self.pair_idx[k][par];
            if pmap.is_empty() {
                continue;
            }
            let r = pmap[idx_ac_off];
            let col = pmap[idx_db_off];
            if r == usize::MAX || col == usize::MAX {
                continue;
            }
            let w6 = wigner6j(oa.j, ob.j, jf, od.j, oc.j, k as f64);
            if w6 == 0.0 {
                continue;
            }
            sum -= w6 * self.q_ex[k][par][(r, col)];
        }
        ph * sum
    }

    /// Exact antisymmetrized `Sigma_2^{(cp, ex)}` matrix element `<(a b) J |_A Sigma_2^{(cp, ex)} | (c d) J>_A`.
    #[inline]
    fn s2_cp_ex_anti_j(
        &self,
        orbs: &[CiValenceOrbital],
        a: usize,
        b: usize,
        c: usize,
        d: usize,
        j_tot: usize,
    ) -> f64 {
        if !self.include_ex {
            return 0.0;
        }
        let norm_ab = if a == b { std::f64::consts::FRAC_1_SQRT_2 } else { 1.0 };
        let norm_cd = if c == d { std::f64::consts::FRAC_1_SQRT_2 } else { 1.0 };
        let v1 = self.s2_cp_ex_dir_j(orbs, a, b, c, d, j_tot);
        let ex_sign = -phase_f(orbs[c].j + orbs[d].j - (j_tot as f64));
        let v2 = self.s2_cp_ex_dir_j(orbs, a, b, d, c, j_tot);
        norm_ab * norm_cd * (v1 + ex_sign * v2)
    }

    /// Exact antisymmetrized Pauli-blocked core-core hole-hole box diagram `Sigma_2^{(hh)}`.
    fn s2_hh_anti_j(
        &self,
        orbs: &[CiValenceOrbital],
        a: usize,
        b: usize,
        c: usize,
        d: usize,
        j_tot: usize,
    ) -> f64 {
        if !self.include_hh || self.core_energies.is_empty() {
            return 0.0;
        }
        let (oa, ob, oc, od) = (&orbs[a], &orbs[b], &orbs[c], &orbs[d]);
        let parity = (oa.l + ob.l) % 2;
        if (oc.l + od.l) % 2 != parity {
            return 0.0;
        }
        let jf = j_tot as f64;
        let eta_ab = if a == b { std::f64::consts::FRAC_1_SQRT_2 } else { 1.0 };
        let eta_cd = if c == d { std::f64::consts::FRAC_1_SQRT_2 } else { 1.0 };
        let n_core = self.core_energies.len();
        let v_val_cc_dir = |v1: usize, v2: usize, ic1: usize, ic2: usize| -> f64 {
            let ov1 = &orbs[v1];
            let ov2 = &orbs[v2];
            let k_lo = ov1.l.abs_diff(self.core_l[ic1]).max(ov2.l.abs_diff(self.core_l[ic2]));
            let k_hi = (ov1.l + self.core_l[ic1]).min(ov2.l + self.core_l[ic2]).min(self.k_max);
            if k_lo > k_hi {
                return 0.0;
            }
            let ph = phase_f(ov2.j + self.core_j[ic1] + jf);
            let mut sum = 0.0;
            for k in k_lo..=k_hi {
                if !(ov1.l + self.core_l[ic1] + k).is_multiple_of(2)
                    || !(ov2.l + self.core_l[ic2] + k).is_multiple_of(2)
                {
                    continue;
                }
                let (Some(b1), Some(b2)) = (
                    self.b_vc_bare[k][v1 * n_core + ic1].as_ref(),
                    self.b_vc_bare[k][v2 * n_core + ic2].as_ref(),
                ) else {
                    continue;
                };
                let w6 = wigner6j(ov1.j, ov2.j, jf, self.core_j[ic2], self.core_j[ic1], k as f64);
                if w6 == 0.0 {
                    continue;
                }
                let dot: f64 = b1.iter().zip(b2.iter()).map(|(&x, &y)| x * y).sum();
                sum += w6 * dot;
            }
            ph * sum
        };
        let v_val_cc_anti = |v1: usize, v2: usize, ic1: usize, ic2: usize| -> f64 {
            let eta_c = if ic1 == ic2 { std::f64::consts::FRAC_1_SQRT_2 } else { 1.0 };
            let v12 = v_val_cc_dir(v1, v2, ic1, ic2);
            let ex_s = -phase_f(self.core_j[ic1] + self.core_j[ic2] - jf);
            let v21 = v_val_cc_dir(v1, v2, ic2, ic1);
            eta_c * (v12 + ex_s * v21)
        };
        let e_avg = 0.5 * (oa.energy_au + ob.energy_au + oc.energy_au + od.energy_au);
        let mut sum = 0.0;
        for ic1 in 0..n_core {
            for ic2 in ic1..n_core {
                if (self.core_l[ic1] + self.core_l[ic2]) % 2 != parity {
                    continue;
                }
                if jf < (self.core_j[ic1] - self.core_j[ic2]).abs() - 1.0e-9
                    || jf > self.core_j[ic1] + self.core_j[ic2] + 1.0e-9
                {
                    continue;
                }
                if ic1 == ic2 && j_tot % 2 == 1 {
                    continue;
                }
                let de = e_avg - self.core_energies[ic1] - self.core_energies[ic2];
                if de <= 1.0e-10 {
                    continue;
                }
                let vl = v_val_cc_anti(a, b, ic1, ic2);
                let vr = v_val_cc_anti(c, d, ic1, ic2);
                sum += vl * vr / de;
            }
        }
        eta_ab * eta_cd * sum
    }
}

/// Precomputed Brueckner one-body basis and RPA-screened low-rank two-body Coulomb factors
/// for fast multi-sector two-valence `CI + Sigma_1^(inf) + Sigma_2^(RPA)` diagonalization.
pub struct DivalentCiSpace {
    pub z: u32,
    pub z_net_core: u32,
    pub cfg: DivalentCiConfig,
    /// All active single-particle valence orbitals in the Brueckner eigenbasis.
    pub orbs: Vec<CiValenceOrbital>,
    /// Orbital indices grouped by Dirac `kappa`.
    pub orbs_by_kap: BTreeMap<i32, Vec<usize>>,
    /// Maximum Coulomb multipole rank `k_coul_max` retained in `b_scr`.
    pub k_coul_max: usize,
    /// Low-rank screened factors `b_scr[k][p * n_orb + q]` such that
    /// `b_scr[k][a, c] . b_scr[k][b, d] == b_bare[k][a, c]^T (I - W_k(0)) b_bare[k][b, d]`.
    b_scr: Vec<Vec<Option<Vec<f64>>>>,
    /// Optional GEMM-precomputed exchange core-polarization `Sigma_2^{(cp, ex)}` & hole-hole `Sigma_2^{(hh)}`.
    sigma2_extra: Option<Sigma2ExtraTables>,
}

/// Resolved `J^pi` two-electron CI sector eigenspectrum.
#[derive(Debug, Clone)]
pub struct CiSectorSolution {
    pub j_tot: usize,
    /// Spatial parity: `0` for even (`+`), `1` for odd (`-`).
    pub parity: usize,
    /// Ordered `jj`-coupled antisymmetrized pair CSFs `(a, b)` with `a <= b`.
    pub csfs: Vec<(usize, usize)>,
    /// Total two-electron energies `E_k` in Hartrees (relative to the `V^{N-2}` closed-shell core).
    pub energies_au: Vec<f64>,
    /// Eigenvector columns `eigvecs[(i_csf, k)]` normalized to `sum_i |C_{i,k}|^2 = 1`.
    pub eigvecs: Mat<f64>,
}

impl CiSectorSolution {
    /// Dominant configuration `(a, b, weight)` of eigenstate `root`, or `None` if the sector is
    /// empty or `root` is out of range.
    pub fn dominant_config(&self, root: usize) -> Option<(usize, usize, f64)> {
        if self.csfs.is_empty() || root >= self.eigvecs.ncols() {
            return None;
        }
        let mut best_i = 0usize;
        let mut best_w = -1.0_f64;
        for i in 0..self.csfs.len() {
            let w = self.eigvecs[(i, root)].powi(2);
            if w > best_w {
                best_w = w;
                best_i = i;
            }
        }
        let (a, b) = self.csfs[best_i];
        Some((a, b, best_w))
    }

    /// Exact antisymmetrized projection `<(t, m) J |_A Psi_root>` for target orbital `t`
    /// and outer orbital `m` (returns `0.0` if `(t, m)` is not in this `(J, parity)` sector).
    pub fn pair_amplitude(&self, t: usize, m: usize, jt: f64, jm: f64, root: usize) -> f64 {
        let (a, b, sign) = if t <= m {
            (t, m, if t == m { std::f64::consts::SQRT_2 } else { 1.0 })
        } else {
            (m, t, -phase_f(jm + jt - (self.j_tot as f64)))
        };
        if let Ok(idx) = self.csfs.binary_search(&(a, b)) {
            sign * self.eigvecs[(idx, root)]
        } else {
            0.0
        }
    }
}

#[inline]
pub(crate) fn phase_f(x: f64) -> f64 {
    let n = x.round() as i32;
    if n.rem_euclid(2) == 0 {
        1.0
    } else {
        -1.0
    }
}

/// Compute a real square-root factor `L` (`n x n`) such that `L^T L = (I + M_k(0))^{-1} = I - W_k(0)`
/// directly from the PSD bare static polarization matrix `M_k(0)`.
///
/// Computing from `I + M_k(0)` directly guarantees strict positive-definiteness even if the caller's
/// `SigmaInfEngine` was built with `include_screening: false`, and avoids double-subtraction loss.
fn screened_metric_sqrt_from_m0(m0: &Mat<f64>) -> Mat<f64> {
    let n = m0.nrows();
    let mut a = crate::linalg::symmetrize(m0);
    for i in 0..n {
        a[(i, i)] += 1.0;
    }
    if let Some(l_mat) = crate::linalg::cholesky_lower(&a) {
        let eye = Mat::<f64>::identity(n, n);
        if let Some(l_inv) = crate::linalg::solve_lower_triangular_mat(&l_mat, &eye) {
            // `A = L L^T  =>  A^{-1} = (L^{-1})^T (L^{-1})`
            return l_inv;
        }
    }
    let (eig_vals, eig_vecs) = crate::linalg::symmetric_eigen(&a);
    let mut out = Mat::<f64>::zeros(n, n);
    for col in 0..n {
        let s = eig_vals[col].max(1.0e-12).recip().sqrt();
        for row in 0..n {
            out[(col, row)] = s * eig_vecs[(row, col)];
        }
    }
    out
}

impl DivalentCiSpace {
    /// Build the two-valence `CI + Sigma_1^(inf) + Sigma_2^(RPA)` space from a converged
    /// `V^{N-2}` `DiracFockAtom` and its `SigmaInfEngine`.
    ///
    /// Pass `u_r0_map = Some(&map)` when `df` is a Bloch-basis atom (`df_r0.to_bloch_basis()`)
    /// to populate exact reaction-sphere surface amplitudes `u_r0` on every Brueckner orbital.
    pub fn build(
        df: &DiracFockAtom,
        eng: &SigmaInfEngine,
        u_r0_map: Option<&BTreeMap<i32, Vec<f64>>>,
        mut cfg: DivalentCiConfig,
    ) -> Self {
        cfg.l_ci = cfg.l_ci.min(eng.cfg.l_max);
        let kappas = all_kappas_up_to_l(cfg.l_ci);
        let has_core = !df.core_orbitals.is_empty();

        // 1. Build per-kappa Brueckner eigenbasis `h_eff = h_DHF + lam * Sigma_1^(inf)(e_ref)`
        struct KapBrueckner {
            kappa: i32,
            cs_orb_ids: Vec<usize>,
            u_mat: Mat<f64>,
            orbs: Vec<CiValenceOrbital>,
        }

        let kap_blocks: Vec<KapBrueckner> = kappas
            .par_iter()
            .filter_map(|&kap| {
                let virt_ids = eng.cs.virt_by_kap.get(&kap)?;
                let l = l_from_kappa(kap);
                let lim = if l <= 2 { cfg.n_orb_per_kappa } else { cfg.n_orb_high_l };
                let n_k = lim.min(virt_ids.len());
                if n_k == 0 {
                    return None;
                }
                let orb_ids = &virt_ids[..n_k];
                let j = j_from_kappa(kap);
                let n_occ = *df.n_core_by_kappa.get(&kap).unwrap_or(&0);
                let spec = df.spectrum.get(&kap)?;
                let n_min = spec.get(n_occ).map(|s| s.n).unwrap_or(l + 1);

                // Bare DHF surface amplitudes `u_dhf[i]` at `r_0` if Bloch basis was supplied
                let u_dhf: Vec<f64> = if let Some(umap) = u_r0_map {
                    if let Some(u_raw) = umap.get(&kap) {
                        let u_vec = crate::linalg::col_from_slice(u_raw);
                        (0..n_k)
                            .map(|i| {
                                spec.get(n_occ + i)
                                    .map(|sp| {
                                        let c = crate::linalg::col_from_slice(&sp.coeffs);
                                        crate::linalg::dot(u_vec.as_ref(), c.as_ref())
                                    })
                                    .unwrap_or(0.0)
                            })
                            .collect()
                    } else {
                        vec![0.0; n_k]
                    }
                } else {
                    vec![0.0; n_k]
                };

                let e_dhf_vec: Vec<f64> =
                    orb_ids.iter().map(|&oid| eng.cs.orbs[oid].energy_au).collect();

                let (e_br, u_mat) = if cfg.include_sigma1 && has_core {
                    let v0 = orb_ids[0];
                    let e_dhf0 = e_dhf_vec[0];
                    let fks0 = eng.compute_state_screening_factors(v0, e_dhf0);
                    let lam = cfg.sigma1_scale_by_kappa.get(&kap).copied().unwrap_or(1.0);

                    let diag_sigma = |e_ev: f64, fks: &[f64], scale: f64| -> (Vec<f64>, Mat<f64>) {
                        let sig = eng.sigma_total_matrix_with_fk(orb_ids, e_ev, fks);
                        let mut h = Scale(scale) * crate::linalg::symmetrize(&sig);
                        for i in 0..n_k {
                            h[(i, i)] += e_dhf_vec[i];
                        }
                        let (evs, mut u) = crate::linalg::symmetric_eigen(&h);
                        for new_c in 0..n_k {
                            // Fix sign so diagonal overlap with the corresponding DHF orbital is positive
                            if u[(new_c, new_c)] < 0.0 {
                                for r in 0..n_k {
                                    u[(r, new_c)] = -u[(r, new_c)];
                                }
                            }
                        }
                        (evs, u)
                    };

                    // Self-consistent `ord = 0` ionic target energy (only needed if not overridden)
                    let mut e_eval = e_dhf0;
                    let mut evals = Vec::new();
                    let mut evecs = Mat::<f64>::identity(n_k, n_k);
                    if !cfg.sigma1_eval_at_threshold
                        || !cfg.target_energies_override.contains_key(&kap)
                    {
                        let lam0 = if cfg.sigma1_eval_at_threshold { 1.0 } else { lam };
                        for _iter in 0..3 {
                            let (evs, u) = diag_sigma(e_eval, &fks0, lam0);
                            evals = evs;
                            evecs = u;
                            if (evals[0] - e_eval).abs() < 1.0e-5 {
                                break;
                            }
                            e_eval = evals[0];
                        }
                        if cfg.include_l_extrap_sigma1
                            && l <= 3
                            && !cfg.target_energies_override.contains_key(&kap)
                        {
                            let de_lex = eng.high_l_extrapolation_shift(v0, evals[0]);
                            evals[0] += de_lex;
                        }
                    }

                    // In Rydberg Bloch-MQDT mode, build the orthonormal Brueckner scattering basis
                    // at threshold `E = 0.0` (so `ord >= 1` Rydberg/continuum orbitals experience
                    // exact threshold `Sigma_1(E = 0)`), while preserving the exact `ord = 0`
                    // ionic target threshold energy!
                    if cfg.sigma1_eval_at_threshold {
                        let e0_target = cfg
                            .target_energies_override
                            .get(&kap)
                            .copied()
                            .unwrap_or_else(|| evals[0]);
                        let v_ryd = orb_ids[1.min(n_k - 1)];
                        let e_ryd = e_dhf_vec[1.min(n_k - 1)];
                        let fks_ryd = eng.compute_state_screening_factors(v_ryd, e_ryd);
                        let (mut evs_thr, u_thr) = diag_sigma(0.0, &fks_ryd, lam);
                        evs_thr[0] = e0_target;
                        (evs_thr, u_thr)
                    } else {
                        if let Some(&e0_ov) = cfg.target_energies_override.get(&kap) {
                            evals[0] = e0_ov;
                        }
                        (evals, evecs)
                    }
                } else {
                    let mut evs = e_dhf_vec.clone();
                    if let Some(&e0_ov) = cfg.target_energies_override.get(&kap) {
                        evs[0] = e0_ov;
                    }
                    (evs, Mat::<f64>::identity(n_k, n_k))
                };

                let mut orbs = Vec::with_capacity(n_k);
                for ord in 0..n_k {
                    let mut u_r0 = 0.0;
                    let mut coeffs = Vec::with_capacity(n_k);
                    for r in 0..n_k {
                        let c = u_mat[(r, ord)];
                        coeffs.push(c);
                        u_r0 += c * u_dhf[r];
                    }
                    orbs.push(CiValenceOrbital {
                        id: 0,
                        n: n_min + ord,
                        ord,
                        kappa: kap,
                        l,
                        j,
                        energy_au: e_br[ord],
                        e_dhf_au: e_dhf_vec[ord],
                        u_r0,
                        dhf_coeffs: coeffs,
                    });
                }

                Some(KapBrueckner { kappa: kap, cs_orb_ids: orb_ids.to_vec(), u_mat, orbs })
            })
            .collect();

        // Flatten orbitals and assign contiguous IDs
        let mut orbs = Vec::new();
        let mut orbs_by_kap: BTreeMap<i32, Vec<usize>> = BTreeMap::new();
        let mut kap_offset: BTreeMap<i32, usize> = BTreeMap::new();
        for kb in &kap_blocks {
            let base = orbs.len();
            kap_offset.insert(kb.kappa, base);
            let mut ids = Vec::with_capacity(kb.orbs.len());
            for (loc, o) in kb.orbs.iter().enumerate() {
                let mut o_new = o.clone();
                o_new.id = base + loc;
                ids.push(o_new.id);
                orbs.push(o_new);
            }
            orbs_by_kap.insert(kb.kappa, ids);
        }
        let n_orb = orbs.len();
        let k_coul_max = (2 * cfg.l_ci).min(eng.k_coul_max);

        // 2. Transform low-rank Coulomb factors into the Brueckner eigenbasis and apply exact
        //    all-order static 4c RPA core-polarization screening `L_k^T L_k = I - W_k(0)`!
        let b_scr: Vec<Vec<Option<Vec<f64>>>> = (0..=k_coul_max)
            .into_par_iter()
            .map(|k| {
                let rk = eng.cs.rank(k);
                let mut table: Vec<Option<Vec<f64>>> = vec![None; n_orb * n_orb];
                if rk == 0 {
                    return table;
                }
                let l_scr: Option<Mat<f64>> = if cfg.include_sigma2 && has_core {
                    if cfg.sigma2_no_hp {
                        eng.static_bare_m0_no_hp(k, &[], &BTreeMap::new())
                            .map(|m0| screened_metric_sqrt_from_m0(&m0))
                    } else {
                        eng.static_bare_m0(k).map(screened_metric_sqrt_from_m0)
                    }
                } else {
                    None
                };

                for (ik1, kb1) in kap_blocks.iter().enumerate() {
                    let n1 = kb1.cs_orb_ids.len();
                    let off1 = kap_offset[&kb1.kappa];
                    let j1 = j_from_kappa(kb1.kappa);
                    for kb2 in kap_blocks.iter().skip(ik1) {
                        let n2 = kb2.cs_orb_ids.len();
                        let off2 = kap_offset[&kb2.kappa];
                        let j2 = j_from_kappa(kb2.kappa);

                        // Check if multipole `k` is angular-allowed between `kb1` and `kb2`
                        if eng.cs.b_factor(k, kb1.cs_orb_ids[0], kb2.cs_orb_ids[0]).is_none() {
                            continue;
                        }

                        // Transform `(mu, nu) -> (p, q)` for every low-rank component `alpha in 0..rk`:
                        // `B_br(p, q; alpha) = sum_{mu, nu} U1(mu, p) * B_bare(mu, nu; alpha) * U2(nu, q)`
                        // Stored as `mat_br` of shape `rk x (n1 * n2)` so screening is a single GEMM `L_scr * mat_br`!
                        let mut mat_br = Mat::<f64>::zeros(rk, n1 * n2);
                        let mut slice_buf = Mat::<f64>::zeros(n1, n2);
                        for alpha in 0..rk {
                            for mu in 0..n1 {
                                let id1 = kb1.cs_orb_ids[mu];
                                for nu in 0..n2 {
                                    let id2 = kb2.cs_orb_ids[nu];
                                    slice_buf[(mu, nu)] =
                                        eng.cs.b_factor(k, id1, id2).unwrap()[alpha];
                                }
                            }
                            let tmp = crate::linalg::matmul(
                                &crate::linalg::matmul_tr_a(&kb1.u_mat, &slice_buf),
                                &kb2.u_mat,
                            );
                            for p in 0..n1 {
                                for q in 0..n2 {
                                    mat_br[(alpha, p * n2 + q)] = tmp[(p, q)];
                                }
                            }
                        }

                        let mat_fin = if let Some(ls) = &l_scr {
                            crate::linalg::matmul(ls, &mat_br)
                        } else {
                            mat_br
                        };

                        let ph = phase_f(j1 - j2);
                        for p in 0..n1 {
                            for q in 0..n2 {
                                let gp = off1 + p;
                                let gq = off2 + q;
                                let mut v = Vec::with_capacity(rk);
                                for alpha in 0..rk {
                                    v.push(mat_fin[(alpha, p * n2 + q)]);
                                }
                                if gp != gq {
                                    let v_tr: Vec<f64> = v.iter().map(|&x| ph * x).collect();
                                    table[gq * n_orb + gp] = Some(v_tr);
                                }
                                table[gp * n_orb + gq] = Some(v);
                            }
                        }
                    }
                }
                table
            })
            .collect();

        let sigma2_extra = if cfg.include_sigma2
            && has_core
            && (cfg.include_sigma2_exchange || cfg.include_sigma2_hh)
        {
            Some(Sigma2ExtraTables::build(
                eng,
                &orbs,
                &orbs_by_kap,
                k_coul_max,
                cfg.sigma2_core_min_au,
                cfg.include_sigma2_exchange,
                cfg.include_sigma2_hh,
                &[],
                &BTreeMap::new(),
            ))
        } else {
            None
        };

        Self {
            z: df.cfg.z,
            z_net_core: df.cfg.z_net,
            cfg,
            orbs,
            orbs_by_kap,
            k_coul_max,
            b_scr,
            sigma2_extra,
        }
    }

    /// Evaluate the exact un-antisymmetrized `jj`-coupled two-body matrix element
    /// `<(a b) J | V_eff | (c d) J> = sum_k (-1)^{jb + jc + J} {ja jb J; jd jc k} (b_scr(k,a,c) . b_scr(k,b,d))`.
    #[inline]
    pub fn v_dir_j(&self, a: usize, b: usize, c: usize, d: usize, j_tot: usize) -> f64 {
        let oa = &self.orbs[a];
        let ob = &self.orbs[b];
        let oc = &self.orbs[c];
        let od = &self.orbs[d];
        let k_lo = oa.l.abs_diff(oc.l).max(ob.l.abs_diff(od.l));
        let k_hi = (oa.l + oc.l).min(ob.l + od.l).min(self.k_coul_max);
        if k_lo > k_hi {
            return 0.0;
        }
        let n_orb = self.orbs.len();
        let jf = j_tot as f64;
        let ph = phase_f(ob.j + oc.j + jf);
        let mut sum = 0.0;
        for (k, b_k) in self.b_scr.iter().enumerate().take(k_hi + 1).skip(k_lo) {
            if !(oa.l + oc.l + k).is_multiple_of(2) || !(ob.l + od.l + k).is_multiple_of(2) {
                continue;
            }
            let (Some(bac), Some(bbd)) = (&b_k[a * n_orb + c], &b_k[b * n_orb + d]) else {
                continue;
            };
            let w6 = wigner6j(oa.j, ob.j, jf, od.j, oc.j, k as f64);
            if w6 == 0.0 {
                continue;
            }
            let mut dot = 0.0;
            for (x, y) in bac.iter().zip(bbd.iter()) {
                dot += x * y;
            }
            sum += w6 * dot;
        }
        ph * sum
    }

    /// Exact antisymmetrized normalized `jj`-coupled two-body matrix element `<(ab)J|_A V_eff |(cd)J>_A`.
    #[inline]
    pub fn v_anti_j(&self, a: usize, b: usize, c: usize, d: usize, j_tot: usize) -> f64 {
        let norm_ab = if a == b { std::f64::consts::FRAC_1_SQRT_2 } else { 1.0 };
        let norm_cd = if c == d { std::f64::consts::FRAC_1_SQRT_2 } else { 1.0 };
        let v1 = self.v_dir_j(a, b, c, d, j_tot);
        let ex_sign = -phase_f(self.orbs[c].j + self.orbs[d].j - (j_tot as f64));
        let v2 = self.v_dir_j(a, b, d, c, j_tot);
        let mut total = norm_ab * norm_cd * (v1 + ex_sign * v2);
        if let Some(extra) = &self.sigma2_extra {
            total += extra.s2_cp_ex_anti_j(&self.orbs, a, b, c, d, j_tot);
            total += extra.s2_hh_anti_j(&self.orbs, a, b, c, d, j_tot);
        }
        total
    }

    /// Enumerate all normalized antisymmetrized `jj`-coupled pair CSFs `(a <= b)` for `(j_tot, parity)`.
    pub fn enumerate_csfs(&self, j_tot: usize, parity: usize) -> Vec<(usize, usize)> {
        let jf = j_tot as f64;
        let mut csfs = Vec::new();
        for (a, oa) in self.orbs.iter().enumerate() {
            for (b, ob) in self.orbs.iter().enumerate().skip(a) {
                if (oa.l + ob.l) % 2 != parity % 2 {
                    continue;
                }
                if jf < (oa.j - ob.j).abs() - 1.0e-9 || jf > oa.j + ob.j + 1.0e-9 {
                    continue;
                }
                if a == b && j_tot % 2 == 1 {
                    continue;
                }
                csfs.push((a, b));
            }
        }
        csfs
    }

    /// Assemble and diagonalize the full two-electron `CI + Sigma_1^(inf) + Sigma_2^(RPA)`
    /// Hamiltonian in symmetry sector `(j_tot, parity)`.
    ///
    /// Pass `include_v12 = false` for the non-interacting two-electron oracle (`V_12 = 0`).
    pub fn solve_sector_with_v12(
        &self,
        j_tot: usize,
        parity: usize,
        include_v12: bool,
    ) -> CiSectorSolution {
        let parity = parity % 2;
        let csfs = self.enumerate_csfs(j_tot, parity);
        let n = csfs.len();
        if n == 0 {
            return CiSectorSolution {
                j_tot,
                parity,
                csfs,
                energies_au: Vec::new(),
                eigvecs: Mat::zeros(0, 0),
            };
        }

        // Parallel upper-triangle Hamiltonian assembly
        let rows: Vec<Vec<f64>> = (0..n)
            .into_par_iter()
            .map(|i| {
                let (a, b) = csfs[i];
                let mut row = vec![0.0; n - i];
                let e_diag = self.orbs[a].energy_au + self.orbs[b].energy_au;
                if include_v12 {
                    row[0] = e_diag + self.v_anti_j(a, b, a, b, j_tot);
                    for (off, &(c, d)) in csfs.iter().enumerate().skip(i + 1) {
                        row[off - i] = self.v_anti_j(a, b, c, d, j_tot);
                    }
                } else {
                    row[0] = e_diag;
                }
                row
            })
            .collect();

        let mut h_mat = Mat::<f64>::zeros(n, n);
        for (i, row) in rows.into_iter().enumerate() {
            h_mat[(i, i)] = row[0];
            for (k, val) in row.into_iter().enumerate().skip(1) {
                let j = i + k;
                h_mat[(i, j)] = val;
                h_mat[(j, i)] = val;
            }
        }

        let (energies_au, eigvecs) = crate::linalg::symmetric_eigen(&h_mat);

        CiSectorSolution { j_tot, parity, csfs, energies_au, eigvecs }
    }

    /// Assemble and diagonalize the interacting two-electron `CI + Sigma_1^(inf) + Sigma_2^(RPA)`
    /// Hamiltonian in symmetry sector `(j_tot, parity)`.
    pub fn solve_sector(&self, j_tot: usize, parity: usize) -> CiSectorSolution {
        self.solve_sector_with_v12(j_tot, parity, true)
    }

    /// Look up the lowest Brueckner orbital (`ord = 0`) in channel `kappa`.
    pub fn target_orbital(&self, kappa: i32) -> Option<&CiValenceOrbital> {
        let id = *self.orbs_by_kap.get(&kappa)?.first()?;
        self.orbs.get(id)
    }

    /// Reconstruct the exact 4-component Brueckner Dirac spinor `(P, Q)` on `df.grid`
    /// for every active orbital in `self.orbs`.
    pub fn brueckner_spinors(&self, df: &DiracFockAtom) -> Vec<DiracSpinor> {
        let nq = df.grid.n_quad();
        self.orbs
            .iter()
            .map(|o| {
                let n_occ = *df.n_core_by_kappa.get(&o.kappa).unwrap_or(&0);
                let spec = &df.spectrum[&o.kappa];
                let mut p = vec![0.0; nq];
                let mut q = vec![0.0; nq];
                for (mu, &c) in o.dhf_coeffs.iter().enumerate() {
                    if c == 0.0 {
                        continue;
                    }
                    let sp = &spec[n_occ + mu];
                    for iq in 0..nq {
                        p[iq] += c * sp.p[iq];
                        q[iq] += c * sp.q[iq];
                    }
                }
                DiracSpinor {
                    n: o.n,
                    l: o.l,
                    j: o.j,
                    kappa: o.kappa,
                    energy_au: o.energy_au,
                    p,
                    q,
                    dp_plus: Vec::new(),
                    dq_minus: Vec::new(),
                    coeffs: Vec::new(),
                }
            })
            .collect()
    }
}

/// Configuration for four-component relativistic divalent clock polarizability, magic wavelength,
/// and open-core (`2v + 3p1h`) multireference CI calculations.
#[derive(Debug, Clone)]
pub struct DivalentClock4cConfig {
    /// Underlying two-valence `CI + Sigma_1^(inf) + Sigma_2^(RPA)` configuration.
    pub ci_cfg: DivalentCiConfig,
    /// Shallow closed core subshells `(n, l)` promoted into the explicit `3p1h` multireference
    /// CI space for the dipole-active `J = 1^-` sector (e.g., `vec![(4, 3)]` for open `4f^14`
    /// `174Yb`, `vec![(3, 2)]` for `64Zn`, `vec![(4, 2)]` for `114Cd`, `vec![(5, 2)]` for `200Hg`,
    /// or `vec![]` for standard frozen-core `88Sr`/`40Ca`/`24Mg`).
    pub open_core_shells: Vec<(usize, usize)>,
    /// Include leading scalar valence pairs in the odd open-core sector. Retains the lowest
    /// s, p and d orbital of each kappa and every other diagonal pair with |C_vv| >= 0.01
    /// in the ground-state CI. The default uses only the lowest s orbital.
    pub correlate_open_core_spectator: bool,
    /// Replace the open-core quasihole energies in both dipole sectors with CBS-IP-CCSD.
    /// The default uses the existing core-hole self-energy.
    pub use_ip_ccsd_core_holes: bool,
    /// Apply Brueckner self-energy derivative renormalization `Z = (I - dSigma_1/dE)^{-1/2}`
    /// to single-particle 4c RPA electric-dipole matrix elements (`true` default).
    pub include_brueckner_z_norm: bool,
    /// Solve open-core dipole manifolds (`1^-` `2v+3p1h` and `1^+` `2v+4p1h`) with exact
    /// Multireference RPA (`A` and `B` matrices, including `2p2h` ground-state correlation)
    /// instead of Tamm-Dancoff (`A` only), eliminating TDA polarizability overshoot (`true` default).
    pub use_mr_rpa_open_core: bool,
    /// Include explicit open-core `4p1h` (`|(p c^{-1})_{1^-} (ns np_{1/2})_{0^-}; 1^+>`)
    /// core-excited configurations in the upper clock dipole manifold `^3P_0 -> 1^+`
    /// whenever `open_core_shells` is non-empty (`true` default).
    pub include_4p1h_in_1e: bool,
    /// Compute dynamic clock magic wavelength (`1S0 - 3P0`) via `brentq` (`true` default).
    pub compute_magic: bool,
    /// Optional NIST excitation energies (`cm^-1`) for energy-calibrated clock magic wavelength
    /// alongside pure zero-shot ab initio output (zero empirical dipole parameters).
    pub low_n_levels_cm: Option<BTreeMap<String, f64>>,
}

impl Default for DivalentClock4cConfig {
    fn default() -> Self {
        Self {
            ci_cfg: DivalentCiConfig {
                include_sigma2_exchange: true,
                include_sigma2_hh: true,
                ..DivalentCiConfig::default()
            },
            open_core_shells: Vec::new(),
            correlate_open_core_spectator: false,
            use_ip_ccsd_core_holes: false,
            include_brueckner_z_norm: true,
            use_mr_rpa_open_core: true,
            include_4p1h_in_1e: true,
            compute_magic: true,
            low_n_levels_cm: None,
        }
    }
}

impl DivalentClock4cConfig {
    /// Return the physically motivated default open shallow-core shells `(n, l)` for atomic number `z`:
    /// - `Z = 30 (Zn)`: `3d`
    /// - `Z = 48 (Cd)`: `4d`
    /// - `Z = 70 (Yb)`: `4f`
    /// - `Z = 80 (Hg)`: `5d`
    /// - All other closed-core divalents (`He, Be, Mg, Ca, Sr, Ba, Ra`): frozen core `vec![]`.
    pub fn recommended_open_core_shells(z: u32) -> Vec<(usize, usize)> {
        match z {
            30 => vec![(3, 2)],
            48 => vec![(4, 2)],
            70 => vec![(4, 3)],
            80 => vec![(5, 2)],
            _ => Vec::new(),
        }
    }
}

/// One core-hole particle-hole `3p1h` CSF `|(p c^{-1})_{J=1^-} (v^2)_{J=0^+}; J=1^->`
/// coupled directly into the `J = 1^-` multireference CI sector.
#[derive(Debug, Clone, Copy)]
pub struct OpenCore3p1hCsf {
    /// Index of core hole `c` inside `eng.cs.orbs`.
    pub core_cs_idx: usize,
    /// Index of core hole `c` inside `df.core_orbitals`.
    pub core_df_idx: usize,
    /// Index of active excited particle `p` inside `ci.orbs`.
    pub p_ci_idx: usize,
    /// Paired valence orbital in the odd sector, or the s orbital of the even-sector sp pair.
    pub spec_pair_orb_id: usize,
    pub core_n: usize,
    pub core_l: usize,
    pub core_j: f64,
}

/// Complete four-component relativistic divalent clock spectrum, dipole, polarizability,
/// and magic-wavelength summary (supporting both frozen-core and open-core `2v + 3p1h` CI).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DivalentClock4cResult {
    pub z: u32,
    pub open_core_shells: Vec<(usize, usize)>,
    pub n_csf_2v_1o: usize,
    pub n_csf_3p1h_1o: usize,
    pub n_csf_4p1h_1e: usize,
    pub e_1s0_ha: f64,
    pub ip_cm: f64,
    pub e_3p0_cm: f64,
    pub e_3p1_cm: f64,
    pub e_1p1_cm: f64,
    /// Exact 4c RPA-dressed reduced E1 dipole `|<1S0 || D || 1P1>|` (`e a0`).
    pub d_1s0_1p1_au: f64,
    /// Total `3p1h` core-excited admixture probability `sum_{pc} |C_{pc}|^2` in physical `^1P_1`.
    pub intruder_weight_in_1p1: f64,
    /// Excitation energy (`cm^-1`) of the lowest dominant `3p1h` (`> 40%` core-hole) `J = 1^-`
    /// intruder root (e.g. `4f^13 5d 6s^2` in `174Yb`), if present.
    pub dominant_intruder_cm: Option<f64>,
    pub alpha0_1s0_au: f64,
    pub alpha0_3p0_au: f64,
    pub delta_alpha0_au: f64,
    pub alpha_core_0_au: f64,
    pub delta_alpha_vc_1s0_au: f64,
    pub delta_alpha_vc_3p0_au: f64,
    pub magic_wavelength_zero_shot_nm: Option<f64>,
    pub magic_wavelength_cal_nm: Option<f64>,
}

/// Low-rank bare Coulomb factors in the Brueckner valence + open-core basis, used for exact
/// `2v <-> 3p1h` and `3p1h <-> 3p1h` matrix elements (zero basis mismatch between Brueckner
/// valence orbitals and core holes!).
struct OpenCoreCoulombFactors {
    k_coul_max: usize,
    n_val: usize,
    /// `b_vv[k][a * n_val + b]` = bare `B^(k)(val_a, val_b)` in Brueckner basis.
    b_vv: Vec<Vec<Option<Vec<f64>>>>,
    /// `b_cv[k][ic_loc * n_val + v]` = bare `B^(k)(core_c, val_v)` in Brueckner basis.
    b_cv: Vec<Vec<Option<Vec<f64>>>>,
    /// `b_vc[k][v * n_open + ic_loc]` = bare `B^(k)(val_v, core_c)` = `(-1)^{j_v - j_c} b_cv`.
    b_vc: Vec<Vec<Option<Vec<f64>>>>,
    /// `b_cc[k][ic1 * n_open + ic2]` = bare `B^(k)(core_c1, core_c2)`.
    b_cc: Vec<Vec<Option<Vec<f64>>>>,
    /// Map `core_cs_idx -> ic_loc` in `0..n_open`.
    core_loc_by_cs: BTreeMap<usize, usize>,
    n_open: usize,
}

impl OpenCoreCoulombFactors {
    fn build(
        eng: &SigmaInfEngine,
        ci: &DivalentCiSpace,
        open_core_cs_ids: &[usize],
        open_core_shells: &[(usize, usize)],
        n_active_by_kap: &BTreeMap<i32, usize>,
        apply_sigma2: bool,
    ) -> Self {
        let n_val = ci.orbs.len();
        let n_open = open_core_cs_ids.len();
        let k_coul_max = ci.k_coul_max;
        let mut core_loc_by_cs = BTreeMap::new();
        for (loc, &cid) in open_core_cs_ids.iter().enumerate() {
            core_loc_by_cs.insert(cid, loc);
        }

        // Group Brueckner orbitals by kappa for vectorized transformation from DHF virtuals
        struct KapInfo {
            j: f64,
            cs_ids: Vec<usize>,
            ci_ids: Vec<usize>,
            u_mat: Mat<f64>,
        }
        let mut kap_infos = Vec::new();
        for (&kap, ci_ids) in &ci.orbs_by_kap {
            let n_k = ci_ids.len();
            let cs_virt = &eng.cs.virt_by_kap[&kap][..n_k];
            let mut u_mat = Mat::<f64>::zeros(n_k, n_k);
            for (col, &oid) in ci_ids.iter().enumerate() {
                for (row, &c) in ci.orbs[oid].dhf_coeffs.iter().enumerate() {
                    u_mat[(row, col)] = c;
                }
            }
            kap_infos.push(KapInfo {
                j: j_from_kappa(kap),
                cs_ids: cs_virt.to_vec(),
                ci_ids: ci_ids.clone(),
                u_mat,
            });
        }

        let per_k: Vec<_> = (0..=k_coul_max)
            .into_par_iter()
            .map(|k| {
                let rk = eng.cs.rank(k);
                let mut vv: Vec<Option<Vec<f64>>> = vec![None; n_val * n_val];
                let mut cv: Vec<Option<Vec<f64>>> = vec![None; n_open * n_val];
                let mut vc: Vec<Option<Vec<f64>>> = vec![None; n_val * n_open];
                let mut cc: Vec<Option<Vec<f64>>> = vec![None; n_open * n_open];
                if rk == 0 {
                    return (vv, cv, vc, cc);
                }

                // Consistent non-double-counted static RPA screening metric `L_k = (I + M_k)^{-1/2}`
                // across `2v-2v`, `2v-3p1h`, and `3p1h-3p1h` (excluding active `open_core -> active p`
                // from `k = 1` so explicit `3p1h` CI never double-counts dipole core polarization).
                let l_scr: Option<Mat<f64>> = if apply_sigma2 {
                    if ci.cfg.sigma2_no_hp {
                        let ex_sh = if k == 1 { open_core_shells } else { &[] };
                        eng.static_bare_m0_no_hp(k, ex_sh, n_active_by_kap)
                            .map(|m0| screened_metric_sqrt_from_m0(&m0))
                    } else if k == 1 {
                        eng.static_bare_m0_excluding_active(1, open_core_shells, n_active_by_kap)
                            .map(|m0| screened_metric_sqrt_from_m0(&m0))
                    } else {
                        eng.static_bare_m0(k).map(screened_metric_sqrt_from_m0)
                    }
                } else {
                    None
                };

                // 1. `B^(k)(val_a, val_b)` in Brueckner basis (reuse `ci.b_scr[k]` when `k != 1` or `!apply_sigma2`)
                if k != 1 || !apply_sigma2 {
                    vv = ci.b_scr[k].clone();
                } else {
                    for (i1, k1) in kap_infos.iter().enumerate() {
                        let n1 = k1.cs_ids.len();
                        for k2 in kap_infos.iter().skip(i1) {
                            let n2 = k2.cs_ids.len();
                            if eng.cs.b_factor(k, k1.cs_ids[0], k2.cs_ids[0]).is_none() {
                                continue;
                            }
                            let mut slice_buf = Mat::<f64>::zeros(n1, n2);
                            let mut mat_br = Mat::<f64>::zeros(rk, n1 * n2);
                            for alpha in 0..rk {
                                for mu in 0..n1 {
                                    for nu in 0..n2 {
                                        slice_buf[(mu, nu)] = eng
                                            .cs
                                            .b_factor(k, k1.cs_ids[mu], k2.cs_ids[nu])
                                            .unwrap()[alpha];
                                    }
                                }
                                let tmp = crate::linalg::matmul(
                                    &crate::linalg::matmul_tr_a(&k1.u_mat, &slice_buf),
                                    &k2.u_mat,
                                );
                                for p in 0..n1 {
                                    for q in 0..n2 {
                                        mat_br[(alpha, p * n2 + q)] = tmp[(p, q)];
                                    }
                                }
                            }
                            let mat_fin = if let Some(ls) = &l_scr {
                                crate::linalg::matmul(ls, &mat_br)
                            } else {
                                mat_br
                            };
                            let ph = phase_f(k1.j - k2.j);
                            for p in 0..n1 {
                                let gp = k1.ci_ids[p];
                                for q in 0..n2 {
                                    let gq = k2.ci_ids[q];
                                    let mut v = Vec::with_capacity(rk);
                                    for alpha in 0..rk {
                                        v.push(mat_fin[(alpha, p * n2 + q)]);
                                    }
                                    if gp != gq {
                                        let v_tr: Vec<f64> = v.iter().map(|&x| ph * x).collect();
                                        vv[gq * n_val + gp] = Some(v_tr);
                                    }
                                    vv[gp * n_val + gq] = Some(v);
                                }
                            }
                        }
                    }
                }

                // 2. `B^(k)(core_c, val_v)` and `B^(k)(val_v, core_c)` (screened with `L_k`)
                for (loc_c, &cid) in open_core_cs_ids.iter().enumerate() {
                    let jc = eng.cs.orbs[cid].j;
                    for kb in &kap_infos {
                        let nv_k = kb.cs_ids.len();
                        if eng.cs.b_factor(k, cid, kb.cs_ids[0]).is_none() {
                            continue;
                        }
                        let mut raw = Mat::<f64>::zeros(rk, nv_k);
                        for (mu, &oid_cs) in kb.cs_ids.iter().enumerate() {
                            let bf = eng.cs.b_factor(k, cid, oid_cs).unwrap();
                            crate::linalg::mat_col_as_slice_mut(&mut raw, mu).copy_from_slice(bf);
                        }
                        let rot_bare = crate::linalg::matmul(&raw, &kb.u_mat); // rk x nv_k
                        let rot = if let Some(ls) = &l_scr {
                            crate::linalg::matmul(ls, &rot_bare)
                        } else {
                            rot_bare
                        };
                        let ph = phase_f(jc - kb.j);
                        for (q, &gq) in kb.ci_ids.iter().enumerate() {
                            let v = crate::linalg::mat_col_as_slice(&rot, q).to_vec();
                            let v_tr: Vec<f64> = v.iter().map(|&x| ph * x).collect();
                            cv[loc_c * n_val + gq] = Some(v);
                            vc[gq * n_open + loc_c] = Some(v_tr);
                        }
                    }
                }

                // 3. `B^(k)(core_c1, core_c2)` (screened with `L_k`)
                for (loc1, &c1) in open_core_cs_ids.iter().enumerate() {
                    for (loc2, &c2) in open_core_cs_ids.iter().enumerate() {
                        if let Some(bf) = eng.cs.b_factor(k, c1, c2) {
                            let v = if let Some(ls) = &l_scr {
                                let mut out = vec![0.0; rk];
                                for r in 0..rk {
                                    let mut s = 0.0;
                                    for c_idx in 0..rk {
                                        s += ls[(r, c_idx)] * bf[c_idx];
                                    }
                                    out[r] = s;
                                }
                                out
                            } else {
                                bf.to_vec()
                            };
                            cc[loc1 * n_open + loc2] = Some(v);
                        }
                    }
                }

                (vv, cv, vc, cc)
            })
            .collect();

        let mut b_vv = Vec::with_capacity(per_k.len());
        let mut b_cv = Vec::with_capacity(per_k.len());
        let mut b_vc = Vec::with_capacity(per_k.len());
        let mut b_cc = Vec::with_capacity(per_k.len());
        for (vv, cv, vc, cc) in per_k {
            b_vv.push(vv);
            b_cv.push(cv);
            b_vc.push(vc);
            b_cc.push(cc);
        }
        Self { k_coul_max, n_val, b_vv, b_cv, b_vc, b_cc, core_loc_by_cs, n_open }
    }

    #[inline]
    fn dot_opt(a: Option<&Vec<f64>>, b: Option<&Vec<f64>>) -> f64 {
        let (Some(va), Some(vb)) = (a, b) else {
            return 0.0;
        };
        va.iter().zip(vb.iter()).map(|(&x, &y)| x * y).sum()
    }

    #[inline]
    fn b_vv(&self, k: usize, a: usize, b: usize) -> Option<&Vec<f64>> {
        self.b_vv.get(k)?.get(a * self.n_val + b)?.as_ref()
    }
    #[inline]
    fn b_cv(&self, k: usize, c_loc: usize, v: usize) -> Option<&Vec<f64>> {
        self.b_cv.get(k)?.get(c_loc * self.n_val + v)?.as_ref()
    }
    #[inline]
    fn b_vc(&self, k: usize, v: usize, c_loc: usize) -> Option<&Vec<f64>> {
        self.b_vc.get(k)?.get(v * self.n_open + c_loc)?.as_ref()
    }
    #[inline]
    fn b_cc(&self, k: usize, c1: usize, c2: usize) -> Option<&Vec<f64>> {
        self.b_cc.get(k)?.get(c1 * self.n_open + c2)?.as_ref()
    }

    /// Exact particle-hole interaction `<(p' c'^{-1}) J | V | (p c^{-1}) J>` (`3p1h <-> 3p1h`).
    #[allow(clippy::too_many_arguments)]
    fn v_ph_j(
        &self,
        eng: &SigmaInfEngine,
        ci: &DivalentCiSpace,
        p1: usize,
        c1_cs: usize,
        p2: usize,
        c2_cs: usize,
        j_tot: usize,
    ) -> f64 {
        let op1 = &ci.orbs[p1];
        let oc1 = &eng.cs.orbs[c1_cs];
        let op2 = &ci.orbs[p2];
        let oc2 = &eng.cs.orbs[c2_cs];
        let l1 = self.core_loc_by_cs[&c1_cs];
        let l2 = self.core_loc_by_cs[&c2_cs];
        let jf = j_tot as f64;

        // Direct (RPA annihilation) term at k = J: +(1/(2J+1)) * (-1)^{J} * (B_J(p1, c1) . B_J(p2, c2))
        // Wait: check sign `B_J(p1, c1) . B_J(c2, p2)` vs `B_J(p1, c1) . B_J(p2, c2)`:
        // Since `B_J(p2, c2) = (-1)^{j_p2 - j_c2} B_J(c2, p2)`, direct vertex product is
        // `+(1/(2J+1)) * (B_J(p1, c1) . B_J(p2, c2))` (strictly positive on diagonal p1=p2, c1=c2!).
        let dir = if j_tot <= self.k_coul_max {
            Self::dot_opt(self.b_vc(j_tot, p1, l1), self.b_vc(j_tot, p2, l2))
                / ((2 * j_tot + 1) as f64)
        } else {
            0.0
        };

        // Exchange (particle-hole Coulomb attraction) sum over k:
        // `- sum_k (-1)^{k + j_p2 + j_c2 + J} {j_p1 j_c1 J; j_c2 j_p2 k} (B_k(p1, p2) . B_k(c2, c1))`
        let k_lo = op1.l.abs_diff(op2.l).max(oc1.l.abs_diff(oc2.l));
        let k_hi = (op1.l + op2.l).min(oc1.l + oc2.l).min(self.k_coul_max);
        let mut ex = 0.0;
        for k in k_lo..=k_hi {
            if !(op1.l + op2.l + k).is_multiple_of(2) || !(oc1.l + oc2.l + k).is_multiple_of(2) {
                continue;
            }
            let w6 = wigner6j(op1.j, oc1.j, jf, oc2.j, op2.j, k as f64);
            if w6 == 0.0 {
                continue;
            }
            let dot = Self::dot_opt(self.b_vv(k, p1, p2), self.b_cc(k, l2, l1));
            let ph_k = if k.is_multiple_of(2) { 1.0 } else { -1.0 };
            ex -= ph_k * phase_f(op2.j + oc2.j + jf) * w6 * dot;
        }
        dir + ex
    }

    /// Exact coupling `<(a b) J |_A V | (p c^{-1})_J (v^2)_0; J>` (`2v <-> 3p1h`).
    #[allow(clippy::too_many_arguments)]
    fn v_2v_3p1h_j(
        &self,
        eng: &SigmaInfEngine,
        ci: &DivalentCiSpace,
        a: usize,
        b: usize,
        p: usize,
        c_cs: usize,
        v: usize,
        j_tot: usize,
    ) -> f64 {
        let oa = &ci.orbs[a];
        let op = &ci.orbs[p];
        let oc = &eng.cs.orbs[c_cs];
        let ov = &ci.orbs[v];
        let c_loc = self.core_loc_by_cs[&c_cs];
        let jf = j_tot as f64;
        let eta_ab = if a == b { std::f64::consts::FRAC_1_SQRT_2 } else { 1.0 };

        let mut total = 0.0;

        // Removing one electron from the normalized (v²)₀ pair gives the
        // time-reversed partner with amplitude sqrt(2 / (2j_v + 1)).
        let pair_amplitude = (2.0 / (2.0 * ov.j + 1.0)).sqrt();
        let eval_spec_v = |b_act: usize, sig_vb: f64| -> f64 {
            let ob_act = &ci.orbs[b_act];
            let ph_vb = phase_f(ov.j + ob_act.j - jf);
            let dir = if j_tot <= self.k_coul_max {
                Self::dot_opt(self.b_vv(j_tot, b_act, v), self.b_vc(j_tot, p, c_loc))
                    / ((2 * j_tot + 1) as f64)
            } else {
                0.0
            };
            let k_lo = ob_act.l.abs_diff(op.l).max(oc.l.abs_diff(ov.l));
            let k_hi = (ob_act.l + op.l).min(oc.l + ov.l).min(self.k_coul_max);
            let mut ex = 0.0;
            for k in k_lo..=k_hi {
                if !(ob_act.l + op.l + k).is_multiple_of(2) || !(oc.l + ov.l + k).is_multiple_of(2)
                {
                    continue;
                }
                let w6 = wigner6j(ob_act.j, ov.j, jf, oc.j, op.j, k as f64);
                if w6 == 0.0 {
                    continue;
                }
                let dot = Self::dot_opt(self.b_vv(k, b_act, p), self.b_cv(k, c_loc, v));
                let ph_k = if k.is_multiple_of(2) { 1.0 } else { -1.0 };
                ex -= ph_k * phase_f(op.j + oc.j + jf) * w6 * dot;
            }
            -sig_vb * ph_vb * (dir + ex)
        };

        if a == v {
            total += eval_spec_v(b, 1.0);
        }
        if b == v && a != b {
            total += eval_spec_v(a, -phase_f(oa.j + ov.j - jf));
        }

        // With p unchanged, transfer (v²)₀ to (b_act,c)₀. Coupling to
        // zero requires j_b = j_c, and parity requires l_b = l_c.
        let eval_spec_p = |b_act: usize, sig_pb: f64| -> f64 {
            let ob_act = &ci.orbs[b_act];
            if ob_act.kappa != oc.kappa {
                return 0.0;
            }
            let mut transfer = 0.0;
            for k in oc.l.abs_diff(ov.l)..=(oc.l + ov.l).min(self.k_coul_max) {
                if (oc.l + ov.l + k).is_multiple_of(2) {
                    let dot = Self::dot_opt(self.b_vv(k, b_act, v), self.b_cv(k, c_loc, v));
                    transfer += phase_f(k as f64) * dot;
                }
            }
            -sig_pb * transfer / (2.0 * oc.j + 1.0)
        };

        if a == p {
            total += eval_spec_p(b, 1.0);
        }
        if b == p && a != b {
            total += eval_spec_p(a, -phase_f(oa.j + op.j - jf));
        }

        eta_ab * pair_amplitude * total
    }

    /// Mean field of a normalized scalar pair. Each magnetic substate has occupation
    /// 2/(2j_q+1), including partially filled subshells with j_q > 1/2.
    fn v_pair_mean_field_val(&self, ci: &DivalentCiSpace, q_id: usize, u: usize, w: usize) -> f64 {
        let ou = &ci.orbs[u];
        let ow = &ci.orbs[w];
        let oq = &ci.orbs[q_id];
        if ou.kappa != ow.kappa {
            return 0.0;
        }
        let d0 = Self::dot_opt(self.b_vv(0, u, w), self.b_vv(0, q_id, q_id));
        let gq = 2.0 * oq.j + 1.0;
        let gu = 2.0 * ou.j + 1.0;
        let dir = 2.0 * d0 / (gq * gu).sqrt();
        let k_lo = ou.l.abs_diff(oq.l);
        let k_hi = (ou.l + oq.l).min(self.k_coul_max);
        let ph_ex = phase_f(ou.j - oq.j);
        let mut ex = 0.0;
        for k in k_lo..=k_hi {
            if !(ou.l + oq.l + k).is_multiple_of(2) {
                continue;
            }
            let dex = Self::dot_opt(self.b_vv(k, u, q_id), self.b_vv(k, q_id, w));
            ex -= 2.0 * ph_ex * dex / (gq * gu);
        }
        dir + ex
    }

    /// Scalar-pair mean-field potential `<c1 | V_{q^2} | c2>`
    /// between core orbitals `c1, c2` of identical `kappa`.
    fn v_pair_mean_field_core(
        &self,
        eng: &SigmaInfEngine,
        ci: &DivalentCiSpace,
        q_id: usize,
        c1_cs: usize,
        c2_cs: usize,
    ) -> f64 {
        let oc1 = &eng.cs.orbs[c1_cs];
        let oc2 = &eng.cs.orbs[c2_cs];
        let oq = &ci.orbs[q_id];
        if oc1.kappa != oc2.kappa {
            return 0.0;
        }
        let l1 = self.core_loc_by_cs[&c1_cs];
        let l2 = self.core_loc_by_cs[&c2_cs];
        let d0 = Self::dot_opt(self.b_cc(0, l1, l2), self.b_vv(0, q_id, q_id));
        let gq = 2.0 * oq.j + 1.0;
        let gu = 2.0 * oc1.j + 1.0;
        let dir = 2.0 * d0 / (gq * gu).sqrt();
        let k_lo = oc1.l.abs_diff(oq.l);
        let k_hi = (oc1.l + oq.l).min(self.k_coul_max);
        let ph_ex = phase_f(oc1.j - oq.j);
        let mut ex = 0.0;
        for k in k_lo..=k_hi {
            if !(oc1.l + oq.l + k).is_multiple_of(2) {
                continue;
            }
            let dex = Self::dot_opt(self.b_cv(k, l1, q_id), self.b_vc(k, q_id, l2));
            ex -= 2.0 * ph_ex * dex / (gq * gu);
        }
        dir + ex
    }

    /// Exact RPA backward (`2p2h` ground-state correlation) matrix element
    /// `B^{(J)}_{(p1 c1), (p2 c2)} = (1/(2J+1)) (B_J(p1,c1) . B_J(p2,c2))
    ///   - sum_k (-1)^{k + J + 1} {j_p1 J j_c1; j_p2 k j_c2} (B_k(p1,c2) . B_k(p2,c1))`.
    #[allow(clippy::too_many_arguments)]
    fn b_ph_j(
        &self,
        eng: &SigmaInfEngine,
        ci: &DivalentCiSpace,
        p1: usize,
        c1_cs: usize,
        p2: usize,
        c2_cs: usize,
        j_tot: usize,
    ) -> f64 {
        let op1 = &ci.orbs[p1];
        let oc1 = &eng.cs.orbs[c1_cs];
        let op2 = &ci.orbs[p2];
        let oc2 = &eng.cs.orbs[c2_cs];
        let l1 = self.core_loc_by_cs[&c1_cs];
        let l2 = self.core_loc_by_cs[&c2_cs];
        let jf = j_tot as f64;

        let dir = if j_tot <= self.k_coul_max {
            Self::dot_opt(self.b_vc(j_tot, p1, l1), self.b_vc(j_tot, p2, l2))
                / ((2 * j_tot + 1) as f64)
        } else {
            0.0
        };

        let k_lo = op1.l.abs_diff(oc2.l).max(op2.l.abs_diff(oc1.l));
        let k_hi = (op1.l + oc2.l).min(op2.l + oc1.l).min(self.k_coul_max);
        let mut ex = 0.0;
        for k in k_lo..=k_hi {
            if !(op1.l + oc2.l + k).is_multiple_of(2) || !(op2.l + oc1.l + k).is_multiple_of(2) {
                continue;
            }
            let w6 = wigner6j(op1.j, jf, oc1.j, op2.j, k as f64, oc2.j);
            if w6 == 0.0 {
                continue;
            }
            let dot = Self::dot_opt(self.b_vc(k, p1, l2), self.b_vc(k, p2, l1));
            let ph = if (k + j_tot + 1).is_multiple_of(2) { 1.0 } else { -1.0 };
            ex -= ph * w6 * dot;
        }
        dir + ex
    }

    /// Exact RPA backward coupling `B_{2v, 3p}` between a `2v` excitation `|(a, b) J>`
    /// (when `a == v` or `b == v`, representing `b_act v^{-1}` out of `(v^2)_{0^+}`) and
    /// a `3p1h` core excitation `|(p c^{-1})_J (v^2)_0; J>`.
    #[allow(clippy::too_many_arguments)]
    fn b_2v_3p1h_j(
        &self,
        eng: &SigmaInfEngine,
        ci: &DivalentCiSpace,
        a: usize,
        b: usize,
        p: usize,
        c_cs: usize,
        v: usize,
        j_tot: usize,
    ) -> f64 {
        let oa = &ci.orbs[a];
        let op = &ci.orbs[p];
        let oc = &eng.cs.orbs[c_cs];
        let ov = &ci.orbs[v];
        let c_loc = self.core_loc_by_cs[&c_cs];
        let jf = j_tot as f64;
        let eta_ab = if a == b { std::f64::consts::FRAC_1_SQRT_2 } else { 1.0 };

        let eval_spec_v = |b_act: usize, sig_vb: f64| -> f64 {
            let ob_act = &ci.orbs[b_act];
            let ph_vb = phase_f(ov.j + ob_act.j - jf);
            let dir = if j_tot <= self.k_coul_max {
                Self::dot_opt(self.b_vv(j_tot, b_act, v), self.b_vc(j_tot, p, c_loc))
                    / ((2 * j_tot + 1) as f64)
            } else {
                0.0
            };
            let k_lo = ob_act.l.abs_diff(oc.l).max(op.l.abs_diff(ov.l));
            let k_hi = (ob_act.l + oc.l).min(op.l + ov.l).min(self.k_coul_max);
            let mut ex = 0.0;
            for k in k_lo..=k_hi {
                if !(ob_act.l + oc.l + k).is_multiple_of(2) || !(op.l + ov.l + k).is_multiple_of(2)
                {
                    continue;
                }
                let w6 = wigner6j(ob_act.j, jf, ov.j, op.j, k as f64, oc.j);
                if w6 == 0.0 {
                    continue;
                }
                let dot = Self::dot_opt(self.b_vc(k, b_act, c_loc), self.b_vv(k, p, v));
                let ph = if (k + j_tot + 1).is_multiple_of(2) { 1.0 } else { -1.0 };
                ex -= ph * w6 * dot;
            }
            -sig_vb * ph_vb * (dir + ex)
        };

        let mut total = 0.0;
        if a == v {
            total += eval_spec_v(b, 1.0);
        }
        if b == v && a != b {
            total += eval_spec_v(a, -phase_f(oa.j + ov.j - jf));
        }
        let pair_amplitude = (2.0 / (2.0 * ov.j + 1.0)).sqrt();
        eta_ab * pair_amplitude * total
    }

    /// Exact `2v <-> 4p1h` coupling `<(a b) J |_A V | (p c^{-1})_J (s p_0)_{0^-}; J>` (`J = 1^+`),
    /// for `p != s` and `p != p_0`.
    #[allow(clippy::too_many_arguments)]
    fn v_2v_4p1h_j(
        &self,
        eng: &SigmaInfEngine,
        ci: &DivalentCiSpace,
        a: usize,
        b: usize,
        p: usize,
        c_cs: usize,
        s_id: usize,
        p0_id: usize,
        j_tot: usize,
    ) -> f64 {
        let oa = &ci.orbs[a];
        let op = &ci.orbs[p];
        let oc = &eng.cs.orbs[c_cs];
        let os = &ci.orbs[s_id];
        let op0 = &ci.orbs[p0_id];
        let c_loc = self.core_loc_by_cs[&c_cs];
        let jf = j_tot as f64;
        let eta_ab = if a == b { std::f64::consts::FRAC_1_SQRT_2 } else { 1.0 };
        let inv_sq2 = std::f64::consts::FRAC_1_SQRT_2;

        // Spectator `q_spec` (`s` or `p_0`) pulled to left of `(q_spec, q_act)_{0^-}`, leaving
        // `b_act` interacting with `q_act` and `(p c^{-1})_J`.
        let eval_spec_q = |b_act: usize, sig_qb: f64, q_act_id: usize| -> f64 {
            let ob_act = &ci.orbs[b_act];
            let oq = &ci.orbs[q_act_id];
            let ph_qb = phase_f(oq.j + ob_act.j - jf);
            let dir = if j_tot <= self.k_coul_max {
                Self::dot_opt(self.b_vv(j_tot, b_act, q_act_id), self.b_vc(j_tot, p, c_loc))
                    / ((2 * j_tot + 1) as f64)
            } else {
                0.0
            };
            let k_lo = ob_act.l.abs_diff(op.l).max(oc.l.abs_diff(oq.l));
            let k_hi = (ob_act.l + op.l).min(oc.l + oq.l).min(self.k_coul_max);
            let mut ex = 0.0;
            for k in k_lo..=k_hi {
                if !(ob_act.l + op.l + k).is_multiple_of(2) || !(oc.l + oq.l + k).is_multiple_of(2)
                {
                    continue;
                }
                let w6 = wigner6j(ob_act.j, oq.j, jf, oc.j, op.j, k as f64);
                if w6 == 0.0 {
                    continue;
                }
                let dot = Self::dot_opt(self.b_vv(k, b_act, p), self.b_cv(k, c_loc, q_act_id));
                let ph_k = if k.is_multiple_of(2) { 1.0 } else { -1.0 };
                ex -= ph_k * phase_f(op.j + oc.j + jf) * w6 * dot;
            }
            -inv_sq2 * sig_qb * ph_qb * (dir + ex)
        };

        let mut total = 0.0;
        // Case 1: spectator `s` -> active `p_0`
        if a == s_id {
            total += eval_spec_q(b, 1.0, p0_id);
        }
        if b == s_id && a != b {
            total += eval_spec_q(a, -phase_f(oa.j + os.j - jf), p0_id);
        }
        // Case 2: spectator `p_0` -> active `s` (`|(p_0, s)_0> = +|(s, p_0)_0>`)
        if a == p0_id {
            total += eval_spec_q(b, 1.0, s_id);
        }
        if b == p0_id && a != b {
            total += eval_spec_q(a, -phase_f(oa.j + op0.j - jf), s_id);
        }

        // Case 3: spectator `p` -> `J = 0^-` pair transfer `<(c, b_act) 0^- | V | (s, p_0) 0^->_A`
        let eval_spec_p = |b_act: usize, sig_pb: f64| -> f64 {
            let ob_act = &ci.orbs[b_act];
            if (ob_act.j - oc.j).abs() > 1.0e-9 || (ob_act.l + oc.l) % 2 != 1 {
                return 0.0;
            }
            let v_dir_0 = |q1_id: usize, q2_id: usize| -> f64 {
                let oq1 = &ci.orbs[q1_id];
                let oq2 = &ci.orbs[q2_id];
                let k_lo = oc.l.abs_diff(oq1.l).max(ob_act.l.abs_diff(oq2.l));
                let k_hi = (oc.l + oq1.l).min(ob_act.l + oq2.l).min(self.k_coul_max);
                if k_lo > k_hi {
                    return 0.0;
                }
                let ph = phase_f(ob_act.j + oq1.j);
                let mut s = 0.0;
                for k in k_lo..=k_hi {
                    if !(oc.l + oq1.l + k).is_multiple_of(2)
                        || !(ob_act.l + oq2.l + k).is_multiple_of(2)
                    {
                        continue;
                    }
                    let w6 = wigner6j(oc.j, ob_act.j, 0.0, oq2.j, oq1.j, k as f64);
                    if w6 == 0.0 {
                        continue;
                    }
                    let dot = Self::dot_opt(self.b_cv(k, c_loc, q1_id), self.b_vv(k, b_act, q2_id));
                    s += w6 * dot;
                }
                ph * s
            };
            // `-(-1)^{j_s + j_p0 - 0} = +1` -> direct and exchange add with `+` sign!
            let v_pair_0 = v_dir_0(s_id, p0_id) + v_dir_0(p0_id, s_id);
            -sig_pb * v_pair_0 / (2.0 * oc.j + 1.0).sqrt()
        };
        if a == p {
            total += eval_spec_p(b, 1.0);
        }
        if b == p && a != b {
            total += eval_spec_p(a, -phase_f(oa.j + op.j - jf));
        }

        eta_ab * total
    }

    /// Exact RPA backward coupling `B_{2v, 4p}` between a `2v` excitation `|(a, b) J>`
    /// (relative to `|(s, p_0)_{0^-}>`) and a `4p1h` core excitation `|(p c^{-1})_J (s p_0)_0; J>`.
    #[allow(clippy::too_many_arguments)]
    fn b_2v_4p1h_j(
        &self,
        eng: &SigmaInfEngine,
        ci: &DivalentCiSpace,
        a: usize,
        b: usize,
        p: usize,
        c_cs: usize,
        s_id: usize,
        p0_id: usize,
        j_tot: usize,
    ) -> f64 {
        let oa = &ci.orbs[a];
        let op = &ci.orbs[p];
        let oc = &eng.cs.orbs[c_cs];
        let os = &ci.orbs[s_id];
        let op0 = &ci.orbs[p0_id];
        let c_loc = self.core_loc_by_cs[&c_cs];
        let jf = j_tot as f64;
        let eta_ab = if a == b { std::f64::consts::FRAC_1_SQRT_2 } else { 1.0 };
        let inv_sq2 = std::f64::consts::FRAC_1_SQRT_2;

        let eval_spec_q = |b_act: usize, sig_qb: f64, q_act_id: usize| -> f64 {
            let ob_act = &ci.orbs[b_act];
            let oq = &ci.orbs[q_act_id];
            let ph_qb = phase_f(oq.j + ob_act.j - jf);
            let dir = if j_tot <= self.k_coul_max {
                Self::dot_opt(self.b_vv(j_tot, b_act, q_act_id), self.b_vc(j_tot, p, c_loc))
                    / ((2 * j_tot + 1) as f64)
            } else {
                0.0
            };
            let k_lo = ob_act.l.abs_diff(oc.l).max(op.l.abs_diff(oq.l));
            let k_hi = (ob_act.l + oc.l).min(op.l + oq.l).min(self.k_coul_max);
            let mut ex = 0.0;
            for k in k_lo..=k_hi {
                if !(ob_act.l + oc.l + k).is_multiple_of(2) || !(op.l + oq.l + k).is_multiple_of(2)
                {
                    continue;
                }
                let w6 = wigner6j(ob_act.j, jf, oq.j, op.j, k as f64, oc.j);
                if w6 == 0.0 {
                    continue;
                }
                let dot = Self::dot_opt(self.b_vc(k, b_act, c_loc), self.b_vv(k, p, q_act_id));
                let ph = if (k + j_tot + 1).is_multiple_of(2) { 1.0 } else { -1.0 };
                ex -= ph * w6 * dot;
            }
            -inv_sq2 * sig_qb * ph_qb * (dir + ex)
        };

        let mut total = 0.0;
        if a == s_id {
            total += eval_spec_q(b, 1.0, p0_id);
        }
        if b == s_id && a != b {
            total += eval_spec_q(a, -phase_f(oa.j + os.j - jf), p0_id);
        }
        if a == p0_id {
            total += eval_spec_q(b, 1.0, s_id);
        }
        if b == p0_id && a != b {
            total += eval_spec_q(a, -phase_f(oa.j + op0.j - jf), s_id);
        }
        eta_ab * total
    }
}

/// Build the per-orbital Brueckner self-energy derivative renormalization matrix
/// `Z = (I - dSigma_1^(inf)/dE)^{-1/2}` (block-diagonal in Dirac `kappa`, `n_orb x n_orb`).
pub(crate) fn build_brueckner_z_norm(
    df: &DiracFockAtom,
    eng: &SigmaInfEngine,
    ci: &DivalentCiSpace,
) -> Mat<f64> {
    let n_orb = ci.orbs.len();
    let mut z_full = Mat::<f64>::identity(n_orb, n_orb);
    if !ci.cfg.include_sigma1 || df.core_orbitals.is_empty() {
        return z_full;
    }

    let kap_list: Vec<(i32, Vec<usize>)> =
        ci.orbs_by_kap.iter().map(|(&k, v)| (k, v.clone())).collect();
    let delta_e = 0.002_f64;

    let z_blocks: Vec<(Vec<usize>, Mat<f64>)> = kap_list
        .into_par_iter()
        .map(|(kap, ci_ids)| {
            let n_k = ci_ids.len();
            let cs_ids = &eng.cs.virt_by_kap[&kap][..n_k];
            let v0 = cs_ids[0];
            let e_dhf0 = eng.cs.orbs[v0].energy_au;
            let e_ref = ci.orbs[ci_ids[0]].energy_au;
            let fks = eng.compute_state_screening_factors(v0, e_dhf0);
            let lam = ci.cfg.sigma1_scale_by_kappa.get(&kap).copied().unwrap_or(1.0);

            let s_plus = eng.sigma_total_matrix_with_fk(cs_ids, e_ref + delta_e, &fks);
            let s_minus = eng.sigma_total_matrix_with_fk(cs_ids, e_ref - delta_e, &fks);
            let dsig_dhf = Scale(lam / (2.0 * delta_e)) * (&s_plus - &s_minus);

            let mut u_mat = Mat::<f64>::zeros(n_k, n_k);
            for (col, &oid) in ci_ids.iter().enumerate() {
                for (row, &c) in ci.orbs[oid].dhf_coeffs.iter().enumerate() {
                    u_mat[(row, col)] = c;
                }
            }
            let dsig_br =
                crate::linalg::matmul(&crate::linalg::matmul_tr_a(&u_mat, &dsig_dhf), &u_mat);
            let m_mat = crate::linalg::symmetrize(&(Mat::<f64>::identity(n_k, n_k) - &dsig_br));
            let (evals, evecs) = crate::linalg::symmetric_eigen(&m_mat);
            let mut z_sub = Mat::<f64>::zeros(n_k, n_k);
            for k in 0..n_k {
                let s = 1.0 / evals[k].max(0.5).sqrt();
                for i in 0..n_k {
                    let ui = evecs[(i, k)] * s;
                    for j in 0..n_k {
                        z_sub[(i, j)] += ui * evecs[(j, k)];
                    }
                }
            }
            (ci_ids, z_sub)
        })
        .collect();

    for (ci_ids, z_sub) in z_blocks {
        for (i, &gi) in ci_ids.iter().enumerate() {
            for (j, &gj) in ci_ids.iter().enumerate() {
                z_full[(gi, gj)] = z_sub[(i, j)];
            }
        }
    }
    z_full
}

/// Precomputed static core-valence Coulomb potentials `w[r] * Y^k(core_b, val_v; r)` and
/// E1 pair metadata so evaluating the exact 4c RPA-dressed dipole matrix `D_1(omega)` at any
/// frequency `omega` executes zero `coulomb_potential_l` calls (bit-for-bit parity with
/// `Rpa4cSolution::reduced_matrix_element`, ~40x faster across `brentq` sweeps).
pub(crate) struct Rpa4cValenceDipoleCache {
    n_orb: usize,
    /// `(a, b, c_l, bare_val, w_c_l_rho_ab)` for all E1-allowed upper-triangle valence pairs.
    pairs: Vec<(usize, usize, f64, f64, Vec<f64>)>,
    /// `w_yk[(b_core, v_val, k)] = w[iq] * Y^k(core_b, val_v; r_iq)` for all allowed `(b, v, k)`.
    w_yk: BTreeMap<(usize, usize, usize), Vec<f64>>,
    k_max_g: usize,
}

impl Rpa4cValenceDipoleCache {
    pub(crate) fn build(df: &DiracFockAtom, spinors: &[DiracSpinor]) -> Self {
        let n_orb = spinors.len();
        let nq = df.grid.n_quad();
        let k_max_g = df.g_w.len() - 1;

        let mut pair_ids = Vec::new();
        for a in 0..n_orb {
            for b in a..n_orb {
                if spinors[a].l.abs_diff(spinors[b].l) == 1
                    && (spinors[a].j - spinors[b].j).abs() <= 1.0 + 1.0e-9
                {
                    let c_l = ck_j(spinors[a].l, spinors[a].j, spinors[b].l, spinors[b].j, 1);
                    if c_l.abs() >= 1.0e-14 {
                        pair_ids.push((a, b, c_l));
                    }
                }
            }
        }
        let pairs: Vec<(usize, usize, f64, f64, Vec<f64>)> = pair_ids
            .into_par_iter()
            .map(|(a, b, c_l)| {
                let va = &spinors[a];
                let vb = &spinors[b];
                let mut bare = 0.0;
                let mut wrho = vec![0.0; nq];
                for (iq, dst) in wrho.iter_mut().enumerate() {
                    let w_cl_rho =
                        df.grid.w[iq] * c_l * (va.p[iq] * vb.p[iq] + va.q[iq] * vb.q[iq]);
                    *dst = w_cl_rho;
                    bare += w_cl_rho * df.grid.r[iq];
                }
                (a, b, c_l, bare, wrho)
            })
            .collect();

        // Precompute `w * Y^k(core_b, val_v)` across all `(b, v, k)` in parallel
        let mut bv_jobs = Vec::new();
        for (b, ob) in df.core_orbitals.iter().enumerate() {
            for (v, ov) in spinors.iter().enumerate() {
                let k_lo = ob.l.abs_diff(ov.l);
                let k_hi = (ob.l + ov.l).min(k_max_g);
                if k_lo <= k_hi {
                    bv_jobs.push((b, v, k_lo, k_hi));
                }
            }
        }
        let yk_entries: Vec<((usize, usize, usize), Vec<f64>)> = bv_jobs
            .into_par_iter()
            .flat_map_iter(|(b, v, k_lo, k_hi)| {
                let ob = &df.core_orbitals[b];
                let ov = &spinors[v];
                let prod: Vec<f64> =
                    (0..nq).map(|iq| ob.p[iq] * ov.p[iq] + ob.q[iq] * ov.q[iq]).collect();
                let mut out = Vec::new();
                for k in k_lo..=k_hi {
                    if !(ob.l + ov.l + k).is_multiple_of(2) {
                        continue;
                    }
                    let mut yk = df.grid.coulomb_potential_l(k, &prod);
                    for (dst, &w) in yk.iter_mut().zip(df.grid.w.iter()) {
                        *dst *= w;
                    }
                    out.push(((b, v, k), yk));
                }
                out
            })
            .collect();
        let w_yk: BTreeMap<(usize, usize, usize), Vec<f64>> = yk_entries.into_iter().collect();

        Self { n_orb, pairs, w_yk, k_max_g }
    }

    /// Evaluate the exact 4c RPA-screened single-particle reduced E1 dipole matrix `D_1(omega)`.
    pub(crate) fn build_dipole_matrix(
        &self,
        df: &DiracFockAtom,
        rpa: &Rpa4cSolution,
        spinors: &[DiracSpinor],
        z_norm: Option<&Mat<f64>>,
    ) -> Mat<f64> {
        let nq = df.grid.n_quad();
        let vals: Vec<(usize, usize, f64)> = self
            .pairs
            .par_iter()
            .map(|(a, b, _c_l, bare, wrho)| {
                let v1 = &spinors[*a];
                let v2 = &spinors[*b];
                let mut total =
                    *bare + wrho.iter().zip(rpa.dv_dir.iter()).map(|(&x, &y)| x * y).sum::<f64>();
                for ch in &rpa.channels {
                    let ob = &df.core_orbitals[ch.core_idx];
                    // X block: uses static `w_yk[(ch.core_idx, b, k)]` dotted with `rho(v1, ch.u)`
                    let kx_lo = v1.l.abs_diff(ch.lp).max(v2.l.abs_diff(ob.l));
                    let kx_hi = (v1.l + ch.lp).min(v2.l + ob.l).min(self.k_max_g);
                    let mut x_acc_vec: Option<Vec<f64>> = None;
                    for k in kx_lo..=kx_hi {
                        if !(v1.l + ch.lp + k).is_multiple_of(2)
                            || !(v2.l + ob.l + k).is_multiple_of(2)
                        {
                            continue;
                        }
                        let w6 = wigner6j(v1.j, 1.0, v2.j, ob.j, k as f64, ch.jp);
                        if w6 == 0.0 {
                            continue;
                        }
                        let p_int = (ch.jp + ob.j + (k + 1) as f64).round() as i32;
                        let ph = if p_int.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
                        let coef = ph
                            * w6
                            * ck_j(v1.l, v1.j, ch.lp, ch.jp, k)
                            * ck_j(ob.l, ob.j, v2.l, v2.j, k);
                        if coef.abs() < 1.0e-15 {
                            continue;
                        }
                        if let Some(wyk) = self.w_yk.get(&(ch.core_idx, *b, k)) {
                            let acc = x_acc_vec.get_or_insert_with(|| vec![0.0; nq]);
                            for (dst, &val) in acc.iter_mut().zip(wyk.iter()) {
                                *dst += coef * val;
                            }
                        }
                    }
                    if let Some(wyk_sum) = x_acc_vec {
                        let mut acc = 0.0;
                        for (iq, &ws) in wyk_sum.iter().enumerate() {
                            acc += (v1.p[iq] * ch.u_p[iq] + v1.q[iq] * ch.u_q[iq]) * ws;
                        }
                        total -= acc;
                    }

                    // Y block: by symmetry of `G_k`, uses static `w_yk[(ch.core_idx, a, k)]` dotted with `rho(v2, ch.u)`
                    let ky_lo = v1.l.abs_diff(ob.l).max(v2.l.abs_diff(ch.lp));
                    let ky_hi = (v1.l + ob.l).min(v2.l + ch.lp).min(self.k_max_g);
                    let mut y_acc_vec: Option<Vec<f64>> = None;
                    for k in ky_lo..=ky_hi {
                        if !(v1.l + ob.l + k).is_multiple_of(2)
                            || !(v2.l + ch.lp + k).is_multiple_of(2)
                        {
                            continue;
                        }
                        let w6 = wigner6j(v1.j, 1.0, v2.j, ch.jp, k as f64, ob.j);
                        if w6 == 0.0 {
                            continue;
                        }
                        let ph = if (k + 2).is_multiple_of(2) { 1.0 } else { -1.0 };
                        let coef = ph
                            * w6
                            * ck_j(v1.l, v1.j, ob.l, ob.j, k)
                            * ck_j(ch.lp, ch.jp, v2.l, v2.j, k);
                        if coef.abs() < 1.0e-15 {
                            continue;
                        }
                        if let Some(wyk) = self.w_yk.get(&(ch.core_idx, *a, k)) {
                            let acc = y_acc_vec.get_or_insert_with(|| vec![0.0; nq]);
                            for (dst, &val) in acc.iter_mut().zip(wyk.iter()) {
                                *dst += coef * val;
                            }
                        }
                    }
                    if let Some(wyk_sum) = y_acc_vec {
                        let mut acc = 0.0;
                        for (iq, &ws) in wyk_sum.iter().enumerate() {
                            acc += (v2.p[iq] * ch.u_p[iq] + v2.q[iq] * ch.u_q[iq]) * ws;
                        }
                        total -= acc;
                    }
                }
                (*a, *b, total)
            })
            .collect();

        let mut d1 = Mat::<f64>::zeros(self.n_orb, self.n_orb);
        for (a, b, val) in vals {
            d1[(a, b)] = val;
            if a != b {
                d1[(b, a)] = phase_f(spinors[a].j - spinors[b].j) * val;
            }
        }
        if let Some(z) = z_norm {
            crate::linalg::matmul(&crate::linalg::matmul(z, &d1), z)
        } else {
            d1
        }
    }
}

/// Build the exact 4-component RPA-screened single-particle reduced E1 dipole matrix
/// `D_1(omega)[a, b] = <a || d_RPA(omega) || b>` on `spinors` (`n_orb x n_orb`), optionally
/// applying Brueckner derivative normalization `Z * D_1 * Z`.
#[cfg(test)]
fn build_4c_dipole_matrix(
    df: &DiracFockAtom,
    rpa: &Rpa4cSolution,
    spinors: &[DiracSpinor],
    z_norm: Option<&Mat<f64>>,
) -> Mat<f64> {
    let n_orb = spinors.len();
    let mut pairs = Vec::new();
    for a in 0..n_orb {
        for b in a..n_orb {
            if spinors[a].l.abs_diff(spinors[b].l) == 1
                && (spinors[a].j - spinors[b].j).abs() <= 1.0 + 1.0e-9
            {
                pairs.push((a, b));
            }
        }
    }
    let vals: Vec<(usize, usize, f64)> = pairs
        .into_par_iter()
        .map(|(a, b)| (a, b, rpa.reduced_matrix_element(df, &spinors[a], &spinors[b])))
        .collect();

    let mut d1 = Mat::<f64>::zeros(n_orb, n_orb);
    for (a, b, val) in vals {
        d1[(a, b)] = val;
        if a != b {
            d1[(b, a)] = phase_f(spinors[a].j - spinors[b].j) * val;
        }
    }
    if let Some(z) = z_norm {
        crate::linalg::matmul(&crate::linalg::matmul(z, &d1), z)
    } else {
        d1
    }
}

/// Exact two-electron reduced E1 dipole vector `<Phi_f(J=1) || D^{(1)} || Psi_i(J=0)>`
/// (matching `ci_rpa.rs` and verified to `< 1e-13` against bitmask Fock-space oracle).
pub(crate) fn build_two_elec_dipole_vec_4c(
    orbs: &[CiValenceOrbital],
    csfs_f: &[(usize, usize)],
    csfs_i: &[(usize, usize)],
    psi_i: &Col<f64>,
    d1: &Mat<f64>,
) -> Col<f64> {
    let n_orbs = orbs.len();
    let sq3 = 3.0_f64.sqrt();
    let mut by_orb_i: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_orbs];
    for (idx_i, &(c, d)) in csfs_i.iter().enumerate() {
        let ei = if c == d { std::f64::consts::FRAC_1_SQRT_2 } else { 1.0 };
        let ci_amp = psi_i[idx_i] * ei;
        if ci_amp.abs() < 1.0e-14 {
            continue;
        }
        let ex_i = -phase_f(orbs[c].j + orbs[d].j);
        by_orb_i[d].push((c, ci_amp));
        by_orb_i[c].push((d, ex_i * ci_amp));
    }

    let mut out = Col::<f64>::zeros(csfs_f.len());
    for (idx_f, &(a, b)) in csfs_f.iter().enumerate() {
        let ef = if a == b { std::f64::consts::FRAC_1_SQRT_2 } else { 1.0 };
        let ja = orbs[a].j;
        let jb = orbs[b].j;
        let ex_f = -phase_f(ja + jb - 1.0);
        let mut acc = 0.0;
        for &(c_act, amp) in &by_orb_i[b] {
            let d_ac = d1[(a, c_act)];
            if d_ac != 0.0 {
                let w6 = wigner6j(ja, 1.0, jb, 0.0, orbs[c_act].j, 1.0);
                if w6 != 0.0 {
                    acc += amp * phase_f(ja + jb + 1.0) * sq3 * w6 * d_ac;
                }
            }
        }
        for &(c_act, amp) in &by_orb_i[a] {
            let d_bc = d1[(b, c_act)];
            if d_bc != 0.0 {
                let w6 = wigner6j(jb, 1.0, ja, 0.0, orbs[c_act].j, 1.0);
                if w6 != 0.0 {
                    acc += ex_f * amp * phase_f(jb + ja + 1.0) * sq3 * w6 * d_bc;
                }
            }
        }
        out[idx_f] = ef * acc;
    }
    out
}

/// Build the extended `J = 1^-` reduced dipole vector `[2v | 3p1h]` from a `J = 0^+` state `psi_1s0`.
#[allow(clippy::too_many_arguments)]
fn build_extended_1o_dipole_vec_4c(
    df: &DiracFockAtom,
    rpa: &Rpa4cSolution,
    ci: &DivalentCiSpace,
    spinors: &[DiracSpinor],
    csfs_1o_2v: &[(usize, usize)],
    csfs_1o_3p1h: &[OpenCore3p1hCsf],
    csfs_0e: &[(usize, usize)],
    psi_1s0: &Col<f64>,
    d1: &Mat<f64>,
) -> Col<f64> {
    let v_2v = build_two_elec_dipole_vec_4c(&ci.orbs, csfs_1o_2v, csfs_0e, psi_1s0, d1);
    let n_2v = csfs_1o_2v.len();
    let n_3p = csfs_1o_3p1h.len();
    let mut out = Col::<f64>::zeros(n_2v + n_3p);
    for i in 0..n_2v {
        out[i] = v_2v[i];
    }
    if n_3p == 0 {
        return out;
    }
    // The action on a core spinor depends only on the target kappa. Each
    // spectator and radial excitation of that channel shares the result.
    let channels: std::collections::BTreeSet<_> =
        csfs_1o_3p1h.iter().map(|csf| (csf.core_df_idx, spinors[csf.p_ci_idx].kappa)).collect();
    let core_dipoles: BTreeMap<_, _> = channels
        .into_par_iter()
        .map(|(c, kappa)| {
            let eff = rpa.apply_to_spinor(
                df,
                l_from_kappa(kappa),
                j_from_kappa(kappa),
                &df.core_orbitals[c],
            );
            ((c, kappa), eff)
        })
        .collect();
    // Either D excites c to p on top of v², or it excites c to v on
    // (v,p)₀. In the latter contraction both initial and final pair
    // coefficients enter, giving -sqrt(2)/(2j_v+1).
    let d_pc: Vec<f64> = csfs_1o_3p1h
        .par_iter()
        .map(|csf| {
            let v = csf.spec_pair_orb_id;
            let p = csf.p_ci_idx;
            let (eff_p, eff_q) = &core_dipoles[&(csf.core_df_idx, spinors[p].kappa)];
            let dipole = |orb: &DiracSpinor| -> f64 {
                (0..df.grid.n_quad())
                    .map(|i| df.grid.w[i] * (orb.p[i] * eff_p[i] + orb.q[i] * eff_q[i]))
                    .sum()
            };
            let c_vv = csfs_0e.binary_search(&(v, v)).map(|i| psi_1s0[i]).unwrap_or(0.0);
            let mut val = c_vv * dipole(&spinors[p]);
            if spinors[p].kappa == spinors[v].kappa {
                if let Ok(i) = csfs_0e.binary_search(&(v.min(p), v.max(p))) {
                    val -= psi_1s0[i] * 2.0_f64.sqrt() / (2.0 * ci.orbs[v].j + 1.0)
                        * dipole(&spinors[v]);
                }
            }
            val
        })
        .collect();
    for (i, d_val) in d_pc.into_iter().enumerate() {
        out[n_2v + i] = d_val;
    }
    out
}

/// Build the extended `J = 1^+` reduced dipole vector `[2v | 4p1h]` from a `J = 0^-` (`^3P_0`)
/// state `psi_3p0`.
#[allow(clippy::too_many_arguments)]
fn build_extended_1e_dipole_vec_4c(
    df: &DiracFockAtom,
    rpa: &Rpa4cSolution,
    ci: &DivalentCiSpace,
    spinors: &[DiracSpinor],
    csfs_1e_2v: &[(usize, usize)],
    csfs_1e_4p1h: &[OpenCore3p1hCsf],
    csfs_0o: &[(usize, usize)],
    psi_3p0: &Col<f64>,
    d1: &Mat<f64>,
    s_id: usize,
    p0_id: usize,
) -> Col<f64> {
    let v_2v = build_two_elec_dipole_vec_4c(&ci.orbs, csfs_1e_2v, csfs_0o, psi_3p0, d1);
    let n_2v = csfs_1e_2v.len();
    let n_4p = csfs_1e_4p1h.len();
    let mut out = Col::<f64>::zeros(n_2v + n_4p);
    for i in 0..n_2v {
        out[i] = v_2v[i];
    }
    if n_4p == 0 {
        return out;
    }
    let (s_lo, s_hi) = if s_id < p0_id { (s_id, p0_id) } else { (p0_id, s_id) };
    let c_sp0 = csfs_0o.binary_search(&(s_lo, s_hi)).map(|idx| psi_3p0[idx]).unwrap_or(0.0);
    // Direct core-to-virtual E1 dipole `<(p c^{-1})_{1^-} (s p_0)_{0^-}; 1^+ || D^(1) || Psi_3P0>`:
    //   - From `|(s, p_0) 0^->`: `+C_{s,p0} * <p || d_RPA || c>`
    //   - From `|(s, p) 0^->` (`kappa_p == +1`, `p != p0`): `-0.5 * C_{s,p} * <p_0 || d_RPA || c>`
    //   - From `|(p_0, p) 0^->` (`kappa_p == -1`, `p != s`): `-0.5 * C_{p0,p} * <s || d_RPA || c>`
    let d_pc: Vec<f64> = csfs_1e_4p1h
        .par_iter()
        .map(|csf| {
            let oc = &df.core_orbitals[csf.core_df_idx];
            let op = &spinors[csf.p_ci_idx];
            let mut val = if c_sp0.abs() > 1.0e-14 {
                c_sp0 * rpa.reduced_matrix_element(df, op, oc)
            } else {
                0.0
            };
            if op.kappa == 1 && csf.p_ci_idx != p0_id {
                let (lo, hi) =
                    if s_id < csf.p_ci_idx { (s_id, csf.p_ci_idx) } else { (csf.p_ci_idx, s_id) };
                if let Ok(idx_sp) = csfs_0o.binary_search(&(lo, hi)) {
                    let c_sp = psi_3p0[idx_sp];
                    if c_sp.abs() > 1.0e-14 {
                        val -= 0.5 * c_sp * rpa.reduced_matrix_element(df, &spinors[p0_id], oc);
                    }
                }
            } else if op.kappa == -1 && csf.p_ci_idx != s_id {
                let (lo, hi) = if p0_id < csf.p_ci_idx {
                    (p0_id, csf.p_ci_idx)
                } else {
                    (csf.p_ci_idx, p0_id)
                };
                if let Ok(idx_pp) = csfs_0o.binary_search(&(lo, hi)) {
                    let c_pp = psi_3p0[idx_pp];
                    if c_pp.abs() > 1.0e-14 {
                        val -= 0.5 * c_pp * rpa.reduced_matrix_element(df, &spinors[s_id], oc);
                    }
                }
            }
            val
        })
        .collect();
    for (i, d_val) in d_pc.into_iter().enumerate() {
        out[n_2v + i] = d_val;
    }
    out
}

/// Solution of a multireference Random Phase Approximation (MR-RPA) excitation system
/// `(A + B)(X_k + Y_k) = omega_k (X_k - Y_k)`, `(A - B)(X_k - Y_k) = omega_k (X_k + Y_k)`
/// normalized to `(X_k + Y_k)^T (X_k - Y_k) = 1`.
struct MrRpaSolution {
    /// Excitation energies `omega_k` (Hartrees, sorted ascending).
    omega_au: Vec<f64>,
    /// Columns `k` are `X_k + Y_k` (`n x n`), giving exact RPA transition dipoles `d^T (X_k + Y_k)`.
    x_plus_y: Mat<f64>,
    /// Columns `k` are `X_k - Y_k` (`n x n`), giving exact RPA norm weights `(X_k + Y_k)_i (X_k - Y_k)_i`.
    x_minus_y: Mat<f64>,
}

/// Solve the symmetric MR-RPA eigenvalue problem for `(A, B)` via Cholesky + Inverse-SVD:
///   `P = A + B = L_P L_P^T`, `M = A - B = L_M L_M^T`, `K = L_M^{-1} L_P^{-T} = U diag(1/omega) V^T`,
///   `X_k + Y_k = sqrt(omega_k) L_P^{-T} V_k`, `X_k - Y_k = sqrt(omega_k) L_M^{-T} U_k`.
///
/// Putting `1/omega` as the TOP singular values of `K` avoids squaring B-spline condition numbers
/// (`omega_max^2 ~ 10^16`) and delivers full 15-digit accuracy on low-lying excitations and
/// static/dynamic polarizabilities. Falls back cleanly to Tamm-Dancoff (`B = 0`) if `B == 0`
/// or if `A + B` or `A - B` is not strictly positive definite.
fn solve_mr_rpa_system(a_mat: &Mat<f64>, b_mat: &Mat<f64>) -> MrRpaSolution {
    let n = a_mat.nrows();
    let mut max_b = 0.0_f64;
    for j in 0..n {
        for i in 0..n {
            max_b = max_b.max(b_mat[(i, j)].abs());
        }
    }
    if max_b < 1.0e-15 {
        let (evals, evecs) = crate::linalg::symmetric_eigen(a_mat);
        return MrRpaSolution { omega_au: evals, x_plus_y: evecs.clone(), x_minus_y: evecs };
    }

    let tda_fallback = || {
        let (evals, evecs) = crate::linalg::symmetric_eigen(a_mat);
        MrRpaSolution { omega_au: evals, x_plus_y: evecs.clone(), x_minus_y: evecs }
    };

    let p_mat = crate::linalg::symmetrize(&(a_mat + b_mat));
    let m_mat = crate::linalg::symmetrize(&(a_mat - b_mat));
    let (Some(l_p), Some(l_m)) =
        (crate::linalg::cholesky_lower(&p_mat), crate::linalg::cholesky_lower(&m_mat))
    else {
        return tda_fallback();
    };
    let eye = Mat::<f64>::identity(n, n);
    let (Some(inv_lp), Some(inv_lm)) = (
        crate::linalg::solve_lower_triangular_mat(&l_p, &eye),
        crate::linalg::solve_lower_triangular_mat(&l_m, &eye),
    ) else {
        return tda_fallback();
    };
    // `K = L_M^{-1} L_P^{-T}` has singular values `sigma_k = 1 / omega_k` (descending => `omega_k` ascending)
    let k_mat = crate::linalg::matmul_tr_b(&inv_lm, &inv_lp);
    let Some((sigmas, u_mat, v_mat)) = crate::linalg::thin_svd(&k_mat) else {
        return tda_fallback();
    };
    if sigmas.iter().any(|&s| !s.is_finite() || s <= 1.0e-15) {
        return tda_fallback();
    }

    let omega_au: Vec<f64> = sigmas.iter().map(|&s| 1.0 / s).collect();
    let mut x_plus_y = crate::linalg::matmul_tr_a(&inv_lp, &v_mat);
    let mut x_minus_y = crate::linalg::matmul_tr_a(&inv_lm, &u_mat);
    for (k, &wk) in omega_au.iter().enumerate() {
        let sq = wk.sqrt();
        for i in 0..n {
            x_plus_y[(i, k)] *= sq;
            x_minus_y[(i, k)] *= sq;
        }
    }
    MrRpaSolution { omega_au, x_plus_y, x_minus_y }
}

/// Shared open-core intermediates (`OpenCoreCoulombFactors`, correlated core-hole quasiparticle
/// energies, and non-double-counted `Sigma_2^(cp,ex)+hh`) reused across `1^-` (`2v+3p1h`) and
/// `1^+` (`2v+4p1h`) sectors.
struct OpenCoreWorkspace {
    open_core_cs_ids: Vec<usize>,
    open_core_df_map: BTreeMap<usize, usize>,
    core_hole_energies: BTreeMap<usize, f64>,
    ocf: OpenCoreCoulombFactors,
}

/// Return signed IP quasiholes indexed in the full correlation space. Both spin-orbit
/// partners of each requested closed subshell must be present in the active core.
fn clock_ip_core_holes(
    df: &DiracFockAtom,
    eng: &SigmaInfEngine,
    cfg: &DivalentClock4cConfig,
) -> Result<Option<BTreeMap<usize, CbsIpHoleState>>, String> {
    if !cfg.use_ip_ccsd_core_holes || cfg.open_core_shells.is_empty() {
        return Ok(None);
    }
    let ids: Vec<_> = eng
        .cs
        .core_indices
        .iter()
        .copied()
        .filter(|&id| {
            let o = &eng.cs.orbs[id];
            cfg.open_core_shells.contains(&(o.n, o.l))
        })
        .collect();
    for &(n, l) in &cfg.open_core_shells {
        let count = ids
            .iter()
            .filter(|&&id| {
                let o = &eng.cs.orbs[id];
                (o.n, o.l) == (n, l)
            })
            .count();
        let expected = if l == 0 { 1 } else { 2 };
        if count != expected {
            return Err(format!(
                "incomplete CBS-IP-CCSD clock shell n={n} l={l} in the active core"
            ));
        }
    }
    let mut ip = CbsIpHoleConfig::default();
    ip.l_ip = ip.l_ip.min(eng.cfg.l_max);
    ip.n_virt_ip = ip.n_virt_ip.min(eng.cfg.n_virt_per_kappa);
    solve_cbs_ip_ccsd_core_holes(df, eng, &ids, &ip).map(Some)
}

impl OpenCoreWorkspace {
    fn build(
        df: &DiracFockAtom,
        eng: &SigmaInfEngine,
        ci: &DivalentCiSpace,
        open_core_shells: &[(usize, usize)],
        ip_holes: Option<&BTreeMap<usize, CbsIpHoleState>>,
    ) -> Option<Self> {
        if open_core_shells.is_empty() {
            return None;
        }
        let mut open_core_cs_ids: Vec<usize> = Vec::new();
        let mut open_core_df_map: BTreeMap<usize, usize> = BTreeMap::new();
        for &cid in &eng.cs.core_indices {
            let oc = &eng.cs.orbs[cid];
            if open_core_shells.contains(&(oc.n, oc.l)) {
                if let Some(df_idx) = df
                    .core_orbitals
                    .iter()
                    .position(|o| o.n == oc.n && o.l == oc.l && o.kappa == oc.kappa)
                {
                    open_core_cs_ids.push(cid);
                    open_core_df_map.insert(cid, df_idx);
                }
            }
        }
        if open_core_cs_ids.is_empty() {
            return None;
        }
        let core_hole_energies: BTreeMap<usize, f64> = if let Some(ip_holes) = ip_holes {
            open_core_cs_ids.iter().map(|&c| (c, ip_holes[&c].e_hole_cbs_au)).collect()
        } else if ci.cfg.include_sigma1 {
            eng.solve_core_hole_energies(&open_core_cs_ids)
        } else {
            open_core_cs_ids.iter().map(|&cid| (cid, eng.cs.orbs[cid].energy_au)).collect()
        };
        let mut n_active_by_kap: BTreeMap<i32, usize> = BTreeMap::new();
        for (&kap, ids) in &ci.orbs_by_kap {
            n_active_by_kap.insert(kap, ids.len());
        }
        let apply_sigma2 = ci.cfg.include_sigma2 && !df.core_orbitals.is_empty();
        let ocf = OpenCoreCoulombFactors::build(
            eng,
            ci,
            &open_core_cs_ids,
            open_core_shells,
            &n_active_by_kap,
            apply_sigma2,
        );
        Some(Self { open_core_cs_ids, open_core_df_map, core_hole_energies, ocf })
    }

    /// Different pair parents can share a particle with the other side's pair.
    /// A single shared electron leaves a scalar pair transfer. Two shared electrons
    /// also leave an interacting particle and hole, recoupled over their rank K.
    fn crossed_pair_coupling(
        &self,
        eng: &SigmaInfEngine,
        ci: &DivalentCiSpace,
        left: OpenCore3p1hCsf,
        right: OpenCore3p1hCsf,
    ) -> f64 {
        let (p, c, v) = (left.p_ci_idx, left.core_cs_idx, left.spec_pair_orb_id);
        let (q, d, w) = (right.p_ci_idx, right.core_cs_idx, right.spec_pair_orb_id);
        let ov = &ci.orbs[v];
        let ow = &ci.orbs[w];
        let gv = 2.0 * ov.j + 1.0;
        let gw = 2.0 * ow.j + 1.0;
        let mut val = 0.0;
        if c == d {
            if p == w && ci.orbs[q].kappa == ow.kappa {
                val -= 2.0_f64.sqrt() / gw * ci.v_anti_j(v, v, q, w, 0);
            }
            if q == v && ci.orbs[p].kappa == ov.kappa {
                val -= 2.0_f64.sqrt() / gv * ci.v_anti_j(w, w, p, v, 0);
            }
        }
        if p != w || q != v {
            return val;
        }

        // At M=0 the original unpaired magnetic labels equal their hole labels.
        // Contract those two particles with the opposite pairs. This exchanges the
        // order of the common electrons once. The residual particles have -m2, -m1.
        let jc = eng.cs.orbs[c].j;
        let jd = eng.cs.orbs[d].j;
        let k_lo = (ov.j - jc).abs().max((ow.j - jd).abs()) as usize;
        let k_hi = (ov.j + jc).min(ow.j + jd) as usize;
        for k in k_lo..=k_hi {
            let vph = self.ocf.v_ph_j(eng, ci, v, c, w, d, k);
            if vph == 0.0 {
                continue;
            }
            let rank = k as f64;
            let m1_max = (2.0 * ow.j.min(jc)) as i32;
            let m2_max = (2.0 * ov.j.min(jd)) as i32;
            for m1_2 in (-m1_max..=m1_max).step_by(2) {
                let m1 = 0.5 * f64::from(m1_2);
                let cg1 = clebsch_gordan(ow.j, m1, jc, -m1, 1.0, 0.0);
                for m2_2 in (-m2_max..=m2_max).step_by(2) {
                    let m2 = 0.5 * f64::from(m2_2);
                    let m = -m1 - m2;
                    let cg2 = clebsch_gordan(ov.j, m2, jd, -m2, 1.0, 0.0);
                    let left_k = clebsch_gordan(ov.j, -m2, jc, -m1, rank, m);
                    let right_k = clebsch_gordan(ow.j, -m1, jd, -m2, rank, m);
                    let pair_amplitudes = 2.0 * phase_f(ov.j - m2 + ow.j - m1) / (gv * gw).sqrt();
                    val -= cg1 * cg2 * left_k * right_k * pair_amplitudes * vph;
                }
            }
        }
        val
    }

    fn v_2v_anti_j1(&self, ci: &DivalentCiSpace, a: usize, b: usize, c: usize, d: usize) -> f64 {
        let v_dir = |ia: usize, ib: usize, ic: usize, id: usize| -> f64 {
            let oa = &ci.orbs[ia];
            let ob = &ci.orbs[ib];
            let oc = &ci.orbs[ic];
            let od = &ci.orbs[id];
            let k_lo = oa.l.abs_diff(oc.l).max(ob.l.abs_diff(od.l));
            let k_hi = (oa.l + oc.l).min(ob.l + od.l).min(ci.k_coul_max);
            if k_lo > k_hi {
                return 0.0;
            }
            let ph = phase_f(ob.j + oc.j + 1.0);
            let mut sum = 0.0;
            for k in k_lo..=k_hi {
                if !(oa.l + oc.l + k).is_multiple_of(2) || !(ob.l + od.l + k).is_multiple_of(2) {
                    continue;
                }
                let (Some(bac), Some(bbd)) = (self.ocf.b_vv(k, ia, ic), self.ocf.b_vv(k, ib, id))
                else {
                    continue;
                };
                let w6 = wigner6j(oa.j, ob.j, 1.0, od.j, oc.j, k as f64);
                if w6 == 0.0 {
                    continue;
                }
                let dot: f64 = bac.iter().zip(bbd.iter()).map(|(&x, &y)| x * y).sum();
                sum += w6 * dot;
            }
            ph * sum
        };
        let norm_ab = if a == b { std::f64::consts::FRAC_1_SQRT_2 } else { 1.0 };
        let norm_cd = if c == d { std::f64::consts::FRAC_1_SQRT_2 } else { 1.0 };
        let v1 = v_dir(a, b, c, d);
        let ex_sign = -phase_f(ci.orbs[c].j + ci.orbs[d].j - 1.0);
        let v2 = v_dir(a, b, d, c);
        let mut total = norm_ab * norm_cd * (v1 + ex_sign * v2);
        if let Some(extra) = &ci.sigma2_extra {
            total += extra.s2_cp_ex_anti_j(&ci.orbs, a, b, c, d, 1);
            total += extra.s2_hh_anti_j(&ci.orbs, a, b, c, d, 1);
        }
        total
    }
}

fn open_core_spectator_ids(
    ci: &DivalentCiSpace,
    s0: &CiSectorSolution,
    correlate: bool,
) -> Vec<usize> {
    if !correlate {
        return vec![ci.target_orbital(-1).expect("missing lowest s1/2 orbital").id];
    }
    s0.csfs
        .iter()
        .enumerate()
        .filter_map(|(i, &(v, w))| {
            let o = &ci.orbs[v];
            (v == w && ((o.ord == 0 && o.l <= 2) || s0.eigvecs[(i, 0)].abs() >= 0.01)).then_some(v)
        })
        .collect()
}

/// Assemble the `J = 1^-` multireference `2v + 3p1h` Hamiltonian `H` and MR-RPA backward
/// (`2p2h` ground-state correlation) coupling matrix `B`.
///
/// For a Sigma_1 calculation with a reference energy, evaluate the static Schur
/// correction using the full pair-mixed (A33 ± B33 - E_ref) resolvents. The direct
/// rank-one vertex retains interference between pair parents. Its scalar one-body
/// trace connects equal spectators and equal active kappa.
#[allow(clippy::type_complexity)]
fn assemble_sector_1o_open_core_ab(
    eng: &SigmaInfEngine,
    ci: &DivalentCiSpace,
    ws: &OpenCoreWorkspace,
    spectator_ids: &[usize],
    dc_ref_energy_au: Option<f64>,
) -> (Vec<(usize, usize)>, Vec<OpenCore3p1hCsf>, Mat<f64>, Mat<f64>) {
    let csfs_2v = ci.enumerate_csfs(1, 1);
    let n_2v = csfs_2v.len();

    let mut csfs_3p1h: Vec<OpenCore3p1hCsf> = Vec::new();
    for &cid in &ws.open_core_cs_ids {
        let oc = &eng.cs.orbs[cid];
        let df_idx = ws.open_core_df_map[&cid];
        for op in &ci.orbs {
            if (oc.l + op.l) % 2 != 1 {
                continue;
            }
            if (oc.j - op.j).abs() > 1.0 + 1.0e-9 || oc.j + op.j < 1.0 - 1.0e-9 {
                continue;
            }
            for &v in spectator_ids.iter().filter(|&&v| v != op.id) {
                csfs_3p1h.push(OpenCore3p1hCsf {
                    core_cs_idx: cid,
                    core_df_idx: df_idx,
                    p_ci_idx: op.id,
                    spec_pair_orb_id: v,
                    core_n: oc.n,
                    core_l: oc.l,
                    core_j: oc.j,
                });
            }
        }
    }
    let n_3p = csfs_3p1h.len();
    let n_tot = n_2v + n_3p;
    let mut h_mat = Mat::<f64>::zeros(n_tot, n_tot);
    let mut b_mat = Mat::<f64>::zeros(n_tot, n_tot);

    // 1. `2v-2v` block (`H` only; `B_{2v,2v} = 0` since valence-valence `2p2h` is already in `0^+` FCI!)
    let rows_2v: Vec<Vec<f64>> = (0..n_2v)
        .into_par_iter()
        .map(|i| {
            let (a, b) = csfs_2v[i];
            let mut row = vec![0.0; n_2v - i];
            row[0] = ci.orbs[a].energy_au + ci.orbs[b].energy_au + ws.v_2v_anti_j1(ci, a, b, a, b);
            for (off, &(c, d)) in csfs_2v.iter().enumerate().skip(i + 1) {
                row[off - i] = ws.v_2v_anti_j1(ci, a, b, c, d);
            }
            row
        })
        .collect();
    for (i, row) in rows_2v.into_iter().enumerate() {
        h_mat[(i, i)] = row[0];
        for (k, val) in row.into_iter().enumerate().skip(1) {
            h_mat[(i, i + k)] = val;
            h_mat[(i + k, i)] = val;
        }
    }

    // 2. `2v-3p1h` forward (`H`) and backward (`B`) coupling blocks
    let blk_2v_3p: Vec<Vec<(f64, f64)>> = (0..n_2v)
        .into_par_iter()
        .map(|i| {
            let (a, b) = csfs_2v[i];
            csfs_3p1h
                .iter()
                .map(|csf| {
                    let va = ws.ocf.v_2v_3p1h_j(
                        eng,
                        ci,
                        a,
                        b,
                        csf.p_ci_idx,
                        csf.core_cs_idx,
                        csf.spec_pair_orb_id,
                        1,
                    );
                    let vb = ws.ocf.b_2v_3p1h_j(
                        eng,
                        ci,
                        a,
                        b,
                        csf.p_ci_idx,
                        csf.core_cs_idx,
                        csf.spec_pair_orb_id,
                        1,
                    );
                    (va, vb)
                })
                .collect()
        })
        .collect();
    for (i, row) in blk_2v_3p.into_iter().enumerate() {
        for (j, (va, vb)) in row.into_iter().enumerate() {
            h_mat[(i, n_2v + j)] = va;
            h_mat[(n_2v + j, i)] = va;
            b_mat[(i, n_2v + j)] = vb;
            b_mat[(n_2v + j, i)] = vb;
        }
    }

    // 3. `3p1h-3p1h` forward (`H`) and backward (`B`) blocks
    // Pair energies and transfers use the same scalar two-valence Hamiltonian as the ground state.
    let pair_v: BTreeMap<_, _> = spectator_ids
        .iter()
        .flat_map(|&v| spectator_ids.iter().map(move |&w| ((v, w), ci.v_anti_j(v, v, w, w, 0))))
        .collect();
    for (i, &left) in csfs_3p1h.iter().enumerate() {
        let (p, c, v) = (left.p_ci_idx, left.core_cs_idx, left.spec_pair_orb_id);
        for (j, &right) in csfs_3p1h.iter().enumerate().skip(i) {
            let (q, d, w) = (right.p_ci_idx, right.core_cs_idx, right.spec_pair_orb_id);
            let (mut val, mut back) = (0.0, 0.0);
            if v == w {
                val = ws.ocf.v_ph_j(eng, ci, p, c, q, d, 1);
                back = ws.ocf.b_ph_j(eng, ci, p, c, q, d, 1);
                if i == j {
                    val += 2.0 * ci.orbs[v].energy_au + ci.orbs[p].energy_au
                        - ws.core_hole_energies[&c]
                        + pair_v[&(v, v)];
                }
                if c == d {
                    val += ws.ocf.v_pair_mean_field_val(ci, v, p, q);
                }
                if p == q {
                    val -= ws.ocf.v_pair_mean_field_core(eng, ci, v, d, c);
                }
            } else if p == q && c == d {
                val = pair_v[&(v, w)];
            } else if p == w || q == v {
                val = ws.crossed_pair_coupling(eng, ci, left, right);
            }
            h_mat[(n_2v + i, n_2v + j)] = val;
            h_mat[(n_2v + j, n_2v + i)] = val;
            b_mat[(n_2v + i, n_2v + j)] = back;
            b_mat[(n_2v + j, n_2v + i)] = back;
        }
    }

    // 4. With P=A32+B32, M=A32-B32, direct vertex D and resolvents R±, add
    // (PᵀR+P + MᵀR-M - DᵀR+D)/2, then restore the common-spectator one-body trace.
    if let Some(e_ref) = dc_ref_energy_au {
        if ci.cfg.include_sigma1 && n_3p > 0 {
            let mut p33 = Mat::<f64>::zeros(n_3p, n_3p);
            let mut m33 = Mat::<f64>::zeros(n_3p, n_3p);
            for i in 0..n_3p {
                for j in i..n_3p {
                    let aij = h_mat[(n_2v + i, n_2v + j)] - if i == j { e_ref } else { 0.0 };
                    let bij = b_mat[(n_2v + i, n_2v + j)];
                    p33[(i, j)] = aij + bij;
                    p33[(j, i)] = aij + bij;
                    m33[(i, j)] = aij - bij;
                    m33[(j, i)] = aij - bij;
                }
            }
            let mut p_mat = Mat::<f64>::zeros(n_3p, n_2v);
            let mut m_mat = Mat::<f64>::zeros(n_3p, n_2v);
            let mut p_dir = Mat::<f64>::zeros(n_3p, n_2v);
            // Keep the direct vertices separately for tracing the repeated spectator
            // in the scalar one-body part. A two-valence CSF can have either leg in
            // the spectator set. The full direct response includes interference.
            let mut direct_columns = BTreeMap::<(usize, i32), Vec<usize>>::new();
            for (i, &(a, b)) in csfs_2v.iter().enumerate() {
                for (v, active) in [(a, b), (b, a)] {
                    if spectator_ids.contains(&v) {
                        direct_columns.entry((v, ci.orbs[active].kappa)).or_default().push(i);
                    }
                }
                for (q, csf) in csfs_3p1h.iter().enumerate() {
                    let va = h_mat[(i, n_2v + q)];
                    let vb = b_mat[(i, n_2v + q)];
                    p_mat[(q, i)] = va + vb;
                    m_mat[(q, i)] = va - vb;
                    let v = csf.spec_pair_orb_id;
                    let (active, phase) = if a == v {
                        (b, -phase_f(ci.orbs[a].j + ci.orbs[b].j - 1.0))
                    } else if b == v {
                        (a, 1.0)
                    } else {
                        continue;
                    };
                    let c_loc = ws.ocf.core_loc_by_cs[&csf.core_cs_idx];
                    let dot = OpenCoreCoulombFactors::dot_opt(
                        ws.ocf.b_vv(1, active, v),
                        ws.ocf.b_vc(1, csf.p_ci_idx, c_loc),
                    );
                    let pair_norm = (2.0 / (2.0 * ci.orbs[v].j + 1.0)).sqrt();
                    p_dir[(q, i)] = 2.0 * phase * pair_norm * dot / 3.0;
                }
            }
            let lu_p = crate::linalg::LuFactor::new(&p33);
            let lu_m = crate::linalg::LuFactor::new(&m33);
            if let (Some(xp), Some(xd), Some(xm)) =
                (lu_p.solve_mat(&p_mat), lu_p.solve_mat(&p_dir), lu_m.solve_mat(&m_mat))
            {
                let sp = crate::linalg::matmul_tr_a(&p_mat, &xp);
                let sd = crate::linalg::matmul_tr_a(&p_dir, &xd);
                let sm = crate::linalg::matmul_tr_a(&m_mat, &xm);
                for i in 0..n_2v {
                    for j in i..n_2v {
                        let dc = 0.5 * (sp[(i, j)] - sd[(i, j)] + sm[(i, j)]);
                        h_mat[(i, j)] += dc;
                        if i != j {
                            h_mat[(j, i)] += dc;
                        }
                    }
                }
                // Magnetic trace of the J=1 projector over a common spectator
                // gives 3/(2j_active+1) on the active subshell. Project both external
                // vertices onto that spectator, retaining the *full* mixed resolvent.
                for ((v, kappa), cols) in direct_columns {
                    let d = Mat::from_fn(n_3p, cols.len(), |q, j| {
                        if csfs_3p1h[q].spec_pair_orb_id == v {
                            p_dir[(q, cols[j])]
                        } else {
                            0.0
                        }
                    });
                    let x = lu_p.solve_mat(&d).expect("same nonsingular open-core resolvent");
                    let traced = crate::linalg::matmul_tr_a(&d, &x);
                    let factor = 1.5 / (2.0 * j_from_kappa(kappa) + 1.0);
                    for (ii, &i) in cols.iter().enumerate() {
                        for (jj, &j) in cols.iter().enumerate().skip(ii) {
                            let dc = factor * traced[(ii, jj)];
                            h_mat[(i, j)] += dc;
                            if i != j {
                                h_mat[(j, i)] += dc;
                            }
                        }
                    }
                }
            }
        }
    }

    (csfs_2v, csfs_3p1h, h_mat, b_mat)
}

/// Assemble the `J = 1^+` multireference `2v + 4p1h` Hamiltonian `H` and MR-RPA backward
/// (`2p2h` ground-state correlation) coupling matrix `B` on top of `^3P_0` (`|(s, p_0)_{0^-}>`).
#[allow(clippy::type_complexity)]
fn assemble_sector_1e_open_core_ab(
    eng: &SigmaInfEngine,
    ci: &DivalentCiSpace,
    ws: &OpenCoreWorkspace,
    dc_ref_energy_au: Option<f64>,
) -> (Vec<(usize, usize)>, Vec<OpenCore3p1hCsf>, Mat<f64>, Mat<f64>) {
    let csfs_2v = ci.enumerate_csfs(1, 0);
    let n_2v = csfs_2v.len();
    let s_id = ci.target_orbital(-1).expect("missing lowest s1/2 valence orbital").id;
    let Some(p0_orb) = ci.target_orbital(1) else {
        let sol = ci.solve_sector(1, 0);
        let h_fallback = Mat::<f64>::zeros(0, 0);
        return (sol.csfs, Vec::new(), h_fallback.clone(), h_fallback);
    };
    let p0_id = p0_orb.id;

    let mut csfs_4p1h: Vec<OpenCore3p1hCsf> = Vec::new();
    for &cid in &ws.open_core_cs_ids {
        let oc = &eng.cs.orbs[cid];
        let df_idx = ws.open_core_df_map[&cid];
        for op in &ci.orbs {
            if op.id == s_id || op.id == p0_id {
                continue;
            }
            if (oc.l + op.l) % 2 != 1 {
                continue;
            }
            if (oc.j - op.j).abs() > 1.0 + 1.0e-9 || oc.j + op.j < 1.0 - 1.0e-9 {
                continue;
            }
            csfs_4p1h.push(OpenCore3p1hCsf {
                spec_pair_orb_id: s_id,
                core_cs_idx: cid,
                core_df_idx: df_idx,
                p_ci_idx: op.id,
                core_n: oc.n,
                core_l: oc.l,
                core_j: oc.j,
            });
        }
    }
    let n_4p = csfs_4p1h.len();
    let n_tot = n_2v + n_4p;
    let mut h_mat = Mat::<f64>::zeros(n_tot, n_tot);
    let mut b_mat = Mat::<f64>::zeros(n_tot, n_tot);

    // 1. `2v-2v` block
    let rows_2v: Vec<Vec<f64>> = (0..n_2v)
        .into_par_iter()
        .map(|i| {
            let (a, b) = csfs_2v[i];
            let mut row = vec![0.0; n_2v - i];
            row[0] = ci.orbs[a].energy_au + ci.orbs[b].energy_au + ws.v_2v_anti_j1(ci, a, b, a, b);
            for (off, &(c, d)) in csfs_2v.iter().enumerate().skip(i + 1) {
                row[off - i] = ws.v_2v_anti_j1(ci, a, b, c, d);
            }
            row
        })
        .collect();
    for (i, row) in rows_2v.into_iter().enumerate() {
        h_mat[(i, i)] = row[0];
        for (k, val) in row.into_iter().enumerate().skip(1) {
            h_mat[(i, i + k)] = val;
            h_mat[(i + k, i)] = val;
        }
    }

    // 2. `2v-4p1h` forward (`H`) and backward (`B`) coupling blocks
    let blk_2v_4p: Vec<Vec<(f64, f64)>> = (0..n_2v)
        .into_par_iter()
        .map(|i| {
            let (a, b) = csfs_2v[i];
            csfs_4p1h
                .iter()
                .map(|csf| {
                    let va = ws.ocf.v_2v_4p1h_j(
                        eng,
                        ci,
                        a,
                        b,
                        csf.p_ci_idx,
                        csf.core_cs_idx,
                        s_id,
                        p0_id,
                        1,
                    );
                    let vb = ws.ocf.b_2v_4p1h_j(
                        eng,
                        ci,
                        a,
                        b,
                        csf.p_ci_idx,
                        csf.core_cs_idx,
                        s_id,
                        p0_id,
                        1,
                    );
                    (va, vb)
                })
                .collect()
        })
        .collect();
    for (i, row) in blk_2v_4p.into_iter().enumerate() {
        for (j, (va, vb)) in row.into_iter().enumerate() {
            h_mat[(i, n_2v + j)] = va;
            h_mat[(n_2v + j, i)] = va;
            b_mat[(i, n_2v + j)] = vb;
            b_mat[(n_2v + j, i)] = vb;
        }
    }

    // 3. `4p1h-4p1h` forward (`H`) and backward (`B`) blocks:
    //    `e_s + e_{p0} + e_p - e_c + V_{sp0}^{J=0} + 0.5*(V_{s^2}+V_{p0^2})(p1, p2)
    //     - 0.5*(V_{s^2}+V_{p0^2})(c2, c1) + V_{ph}^{(1)}`
    let e_s = ci.orbs[s_id].energy_au;
    let e_p0 = ci.orbs[p0_id].energy_au;
    let (s_lo, s_hi) = if s_id < p0_id { (s_id, p0_id) } else { (p0_id, s_id) };
    let v_sp0_0 = ci.v_anti_j(s_lo, s_hi, s_lo, s_hi, 0);
    for i in 0..n_4p {
        let ci_1 = csfs_4p1h[i];
        let p1 = ci_1.p_ci_idx;
        let c1 = ci_1.core_cs_idx;
        for j in i..n_4p {
            let ci_2 = csfs_4p1h[j];
            let p2 = ci_2.p_ci_idx;
            let c2 = ci_2.core_cs_idx;
            let mut val = ws.ocf.v_ph_j(eng, ci, p1, c1, p2, c2, 1);
            if i == j {
                val += e_s + e_p0 + ci.orbs[p1].energy_au - ws.core_hole_energies[&c1] + v_sp0_0;
            }
            if c1 == c2 {
                val += 0.5
                    * (ws.ocf.v_pair_mean_field_val(ci, s_id, p1, p2)
                        + ws.ocf.v_pair_mean_field_val(ci, p0_id, p1, p2));
            }
            if p1 == p2 {
                val -= 0.5
                    * (ws.ocf.v_pair_mean_field_core(eng, ci, s_id, c2, c1)
                        + ws.ocf.v_pair_mean_field_core(eng, ci, p0_id, c2, c1));
            }
            h_mat[(n_2v + i, n_2v + j)] = val;
            h_mat[(n_2v + j, n_2v + i)] = val;

            let bval = ws.ocf.b_ph_j(eng, ci, p1, c1, p2, c2, 1);
            b_mat[(n_2v + i, n_2v + j)] = bval;
            b_mat[(n_2v + j, n_2v + i)] = bval;
        }
    }

    // 4. Exact static `Sigma_1` double-counting counterterm on `2v-2v` of `1^+`:
    //    Because diagonal `k = 1` `Sigma_2` vanishes identically by parity on all even-parity
    //    `(s, s'/d)` and `(p_0, p'/f)` states, the static `(A + B)` and `(A - B)` Schur
    //    complements of `2v <-> 4p1h` double-count the `open_core` part of `Sigma_1^(inf)`.
    //    Adding `+0.5 * (P^T P_{44}^{-1} P + M^T M_{44}^{-1} M)` cancels 100% of static
    //    double-counting cleanly while keeping resonant `4p1h` mixing and full RPA screening!
    if let Some(e_ref) = dc_ref_energy_au {
        if ci.cfg.include_sigma1 && n_4p > 0 {
            let mut p44 = Mat::<f64>::zeros(n_4p, n_4p);
            let mut m44 = Mat::<f64>::zeros(n_4p, n_4p);
            for i in 0..n_4p {
                for j in i..n_4p {
                    let aij = h_mat[(n_2v + i, n_2v + j)] - if i == j { e_ref } else { 0.0 };
                    let bij = b_mat[(n_2v + i, n_2v + j)];
                    p44[(i, j)] = aij + bij;
                    p44[(j, i)] = aij + bij;
                    m44[(i, j)] = aij - bij;
                    m44[(j, i)] = aij - bij;
                }
            }
            let mut p_mat = Mat::<f64>::zeros(n_4p, n_2v);
            let mut m_mat = Mat::<f64>::zeros(n_4p, n_2v);
            for i in 0..n_2v {
                for q in 0..n_4p {
                    let va = h_mat[(i, n_2v + q)];
                    let vb = b_mat[(i, n_2v + q)];
                    p_mat[(q, i)] = va + vb;
                    m_mat[(q, i)] = va - vb;
                }
            }
            if let (Some(xp), Some(xm)) = (
                crate::linalg::lu_solve_mat(&p44, &p_mat),
                crate::linalg::lu_solve_mat(&m44, &m_mat),
            ) {
                let sp = crate::linalg::matmul_tr_a(&p_mat, &xp);
                let sm = crate::linalg::matmul_tr_a(&m_mat, &xm);
                for i in 0..n_2v {
                    for j in i..n_2v {
                        let dc = 0.5 * (sp[(i, j)] + sm[(i, j)]);
                        h_mat[(i, j)] += dc;
                        if i != j {
                            h_mat[(j, i)] += dc;
                        }
                    }
                }
            }
        }
    }

    (csfs_2v, csfs_4p1h, h_mat, b_mat)
}

/// Assemble and diagonalize the `J = 1^-` multireference `2v + 3p1h` Hamiltonian for `DivalentCiSpace`
/// with open shallow-core shells `open_core_shells` (`(n, l)` pairs).
///
/// Returns `(csfs_2v, csfs_3p1h, energies_au, eigvecs)`.
#[allow(clippy::type_complexity)]
pub fn solve_sector_1o_with_open_core(
    df: &DiracFockAtom,
    eng: &SigmaInfEngine,
    ci: &DivalentCiSpace,
    open_core_shells: &[(usize, usize)],
) -> (Vec<(usize, usize)>, Vec<OpenCore3p1hCsf>, Vec<f64>, Mat<f64>) {
    let Some(ws) = OpenCoreWorkspace::build(df, eng, ci, open_core_shells, None) else {
        let sol = ci.solve_sector(1, 1);
        return (sol.csfs, Vec::new(), sol.energies_au, sol.eigvecs);
    };
    let (csfs_2v, csfs_3p1h, h_mat, _b_mat) = assemble_sector_1o_open_core_ab(
        eng,
        ci,
        &ws,
        &[ci.target_orbital(-1).expect("missing lowest s1/2 orbital").id],
        None,
    );
    if csfs_3p1h.is_empty() {
        let sol = ci.solve_sector(1, 1);
        return (sol.csfs, Vec::new(), sol.energies_au, sol.eigvecs);
    }
    let (energies_au, eigvecs) = crate::linalg::symmetric_eigen(&h_mat);
    (csfs_2v, csfs_3p1h, energies_au, eigvecs)
}

fn brentq_clock<F: FnMut(f64) -> f64>(mut f: F, mut a: f64, mut b: f64, tol: f64) -> f64 {
    let mut fa = f(a);
    let mut fb = f(b);
    if fa.abs() < tol {
        return a;
    }
    if fb.abs() < tol {
        return b;
    }
    let mut c = a;
    let mut fc = fa;
    let mut d = b - a;
    let mut e = d;
    for _ in 0..80 {
        if (fb > 0.0 && fc > 0.0) || (fb < 0.0 && fc < 0.0) {
            c = a;
            fc = fa;
            d = b - a;
            e = d;
        }
        if fc.abs() < fb.abs() {
            a = b;
            b = c;
            c = a;
            fa = fb;
            fb = fc;
            fc = fa;
        }
        let tol1 = 2.0 * f64::EPSILON * b.abs() + 0.5 * tol;
        let xm = 0.5 * (c - b);
        if xm.abs() <= tol1 || fb == 0.0 {
            return b;
        }
        if e.abs() >= tol1 && fa.abs() > fb.abs() {
            let s = fb / fa;
            let (p, q) = if (a - c).abs() < 1.0e-15 {
                (2.0 * xm * s, 1.0 - s)
            } else {
                let q0 = fa / fc;
                let r = fb / fc;
                (
                    s * (2.0 * xm * q0 * (q0 - r) - (b - a) * (r - 1.0)),
                    (q0 - 1.0) * (r - 1.0) * (s - 1.0),
                )
            };
            let (p, q) = if p > 0.0 { (p, -q) } else { (-p, q) };
            if 2.0 * p < (3.0 * xm * q - (tol1 * q).abs()).min((e * q).abs()) {
                e = d;
                d = p / q;
            } else {
                d = xm;
                e = d;
            }
        } else {
            d = xm;
            e = d;
        }
        a = b;
        fa = fb;
        if d.abs() > tol1 {
            b += d;
        } else {
            b += if xm >= 0.0 { tol1 } else { -tol1 };
        }
        fb = f(b);
    }
    b
}

/// Solve pure ab initio four-component relativistic divalent clock structure, E1 dipoles,
/// static & dynamic polarizabilities `alpha_0(1S0)`, `alpha_0(3P0)`, `Delta alpha`, and
/// clock magic wavelength `lambda_magic` using `CI + Sigma_1^(inf) + Sigma_2^(RPA) + 4c RPA`,
/// with optional open-core `2v + 3p1h` multireference CI (`4f^13 5d 6s^2` in `174Yb`,
/// `(n-1)d^9 ns^2 np` in Group-12 `Zn`, `Cd`, `Hg`).
///
/// Panics if the requested CBS-IP-CCSD correction fails. Use
/// [`try_solve_divalent_clock_4c`] to handle these errors.
pub fn solve_divalent_clock_4c(
    df: &DiracFockAtom,
    eng: &SigmaInfEngine,
    cfg: &DivalentClock4cConfig,
) -> DivalentClock4cResult {
    try_solve_divalent_clock_4c(df, eng, cfg).expect("divalent clock calculation failed")
}

/// Solve the four-component clock and propagate errors from the optional IP core-hole model.
pub fn try_solve_divalent_clock_4c(
    df: &DiracFockAtom,
    eng: &SigmaInfEngine,
    cfg: &DivalentClock4cConfig,
) -> Result<DivalentClock4cResult, String> {
    let ip_holes = clock_ip_core_holes(df, eng, cfg)?;
    let ci = DivalentCiSpace::build(df, eng, None, cfg.ci_cfg.clone());
    let ws = OpenCoreWorkspace::build(df, eng, &ci, &cfg.open_core_shells, ip_holes.as_ref());
    Ok(solve_clock_with_workspace(df, eng, cfg, &ci, ws.as_ref()))
}

fn solve_clock_with_workspace(
    df: &DiracFockAtom,
    eng: &SigmaInfEngine,
    cfg: &DivalentClock4cConfig,
    ci: &DivalentCiSpace,
    ws_open: Option<&OpenCoreWorkspace>,
) -> DivalentClock4cResult {
    const NM_HA_CONV: f64 = 45.563_352_529_120;
    let spinors = ci.brueckner_spinors(df);
    let z_norm =
        if cfg.include_brueckner_z_norm { Some(build_brueckner_z_norm(df, eng, ci)) } else { None };

    // Solve `0^+`, `0^-` standard `2v` sectors, plus `1^-` (`2v + 3p1h`) and `1^+` (`2v + 4p1h`)
    // with optional MR-RPA (`2p2h` ground-state correlation `B`-matrix).
    let s0 = ci.solve_sector(0, 0);
    let p0 = ci.solve_sector(0, 1);

    let s_id = ci.target_orbital(-1).expect("missing lowest s1/2 orbital").id;
    let p0_id_opt = ci.target_orbital(1).map(|o| o.id);
    let e_ion = ci.orbs[s_id].energy_au;
    let e_1s0 = s0.energies_au[0];
    let psi_1s0 = s0.eigvecs.col(0).to_owned();
    let e_3p0 = p0.energies_au[0];
    let psi_3p0 = p0.eigvecs.col(0).to_owned();

    let spectator_ids = open_core_spectator_ids(ci, &s0, cfg.correlate_open_core_spectator);
    let (csf_1o_2v, csf_1o_3p1h, sol_1o) = if let Some(ws) = ws_open {
        let dc_1o = if cfg.use_mr_rpa_open_core { Some(e_1s0) } else { None };
        let (c2, c3, mut h_1o, b_1o) =
            assemble_sector_1o_open_core_ab(eng, ci, ws, &spectator_ids, dc_1o);
        if c3.is_empty() {
            let s1o = ci.solve_sector(1, 1);
            let de: Vec<f64> = s1o.energies_au.iter().map(|&e| e - e_1s0).collect();
            let sol = MrRpaSolution {
                omega_au: de,
                x_plus_y: s1o.eigvecs.clone(),
                x_minus_y: s1o.eigvecs,
            };
            (s1o.csfs, Vec::new(), sol)
        } else {
            for i in 0..h_1o.nrows() {
                h_1o[(i, i)] -= e_1s0;
            }
            let sol = if cfg.use_mr_rpa_open_core {
                solve_mr_rpa_system(&h_1o, &b_1o)
            } else {
                let (ev, evec) = crate::linalg::symmetric_eigen(&h_1o);
                MrRpaSolution { omega_au: ev, x_plus_y: evec.clone(), x_minus_y: evec }
            };
            (c2, c3, sol)
        }
    } else {
        let s1o = ci.solve_sector(1, 1);
        let de: Vec<f64> = s1o.energies_au.iter().map(|&e| e - e_1s0).collect();
        let sol =
            MrRpaSolution { omega_au: de, x_plus_y: s1o.eigvecs.clone(), x_minus_y: s1o.eigvecs };
        (s1o.csfs, Vec::new(), sol)
    };

    let (csf_1e_2v, csf_1e_4p1h, sol_1e) = if cfg.include_4p1h_in_1e {
        if let (Some(ws), Some(_p0_id)) = (ws_open, p0_id_opt) {
            let dc_1e = if cfg.use_mr_rpa_open_core { Some(e_3p0) } else { None };
            let (c2, c4, mut h_1e, b_1e) = assemble_sector_1e_open_core_ab(eng, ci, ws, dc_1e);
            if c4.is_empty() {
                let s1e = ci.solve_sector(1, 0);
                let de: Vec<f64> = s1e.energies_au.iter().map(|&e| e - e_3p0).collect();
                let sol = MrRpaSolution {
                    omega_au: de,
                    x_plus_y: s1e.eigvecs.clone(),
                    x_minus_y: s1e.eigvecs,
                };
                (s1e.csfs, Vec::new(), sol)
            } else {
                for i in 0..h_1e.nrows() {
                    h_1e[(i, i)] -= e_3p0;
                }
                let sol = if cfg.use_mr_rpa_open_core {
                    solve_mr_rpa_system(&h_1e, &b_1e)
                } else {
                    let (ev, evec) = crate::linalg::symmetric_eigen(&h_1e);
                    MrRpaSolution { omega_au: ev, x_plus_y: evec.clone(), x_minus_y: evec }
                };
                (c2, c4, sol)
            }
        } else {
            let s1e = ci.solve_sector(1, 0);
            let de: Vec<f64> = s1e.energies_au.iter().map(|&e| e - e_3p0).collect();
            let sol = MrRpaSolution {
                omega_au: de,
                x_plus_y: s1e.eigvecs.clone(),
                x_minus_y: s1e.eigvecs,
            };
            (s1e.csfs, Vec::new(), sol)
        }
    } else {
        let s1e = ci.solve_sector(1, 0);
        let de: Vec<f64> = s1e.energies_au.iter().map(|&e| e - e_3p0).collect();
        let sol =
            MrRpaSolution { omega_au: de, x_plus_y: s1e.eigvecs.clone(), x_minus_y: s1e.eigvecs };
        (s1e.csfs, Vec::new(), sol)
    };

    // Non-double-counted 4c TDHF-RPA setup:
    // - `^1S_0 -> 1^-` handles the active particle range explicitly for each
    //   retained parent, omitting the triply occupied configurations p=v.
    // - `^3P_0 -> 1^+` with `4p1h` excludes `0..n_active[kap]` EXCEPT keeping `p0_id` (`ord = 0` on
    //   `kap = +1`) in RPA because `p0_id` is omitted from `4p1h`; when `open_core_shells` do not
    //   E1-couple to `l = 1` (e.g. `174Yb 4f^14`), `rpa_3p` is identical to `rpa_1s` and reused!
    let has_open_core = !csf_1o_3p1h.is_empty();
    let has_4p1h = !csf_1e_4p1h.is_empty();
    let mut excl_ranges_1s: BTreeMap<i32, (usize, usize)> = BTreeMap::new();
    let mut excl_ranges_3p: BTreeMap<i32, (usize, usize)> = BTreeMap::new();
    for (&kap, ids) in &ci.orbs_by_kap {
        excl_ranges_1s.insert(kap, (0, ids.len()));
        if kap == 1 && p0_id_opt.is_some() {
            excl_ranges_3p.insert(kap, (1, ids.len()));
        } else {
            excl_ranges_3p.insert(kap, (0, ids.len()));
        }
    }
    let open_core_couples_to_p0 = cfg.open_core_shells.iter().any(|&(_, lc)| lc.abs_diff(1) == 1);
    let distinct_rpa_3p =
        has_open_core && (!has_4p1h || (open_core_couples_to_p0 && p0_id_opt.is_some()));

    let solve_rpa_pair_at = |omega_au: f64| -> (Rpa4cSolution, Option<Rpa4cSolution>) {
        if has_open_core {
            let r_1s = Rpa4cSolution::solve_excluding_ranges(
                df,
                1,
                omega_au,
                &cfg.open_core_shells,
                &excl_ranges_1s,
            );
            let r_3p = if !has_4p1h {
                Some(Rpa4cSolution::solve(df, 1, omega_au))
            } else if distinct_rpa_3p {
                Some(Rpa4cSolution::solve_excluding_ranges(
                    df,
                    1,
                    omega_au,
                    &cfg.open_core_shells,
                    &excl_ranges_3p,
                ))
            } else {
                None
            };
            (r_1s, r_3p)
        } else {
            (Rpa4cSolution::solve(df, 1, omega_au), None)
        }
    };
    let d1_cache = Rpa4cValenceDipoleCache::build(df, &spinors);

    let orbital_occupations = |csfs: &[(usize, usize)], psi: &Col<f64>| -> Vec<f64> {
        let mut occ = vec![0.0; ci.orbs.len()];
        for (idx, &(a, b)) in csfs.iter().enumerate() {
            let p2 = psi[idx] * psi[idx];
            occ[a] += p2;
            occ[b] += p2;
        }
        occ
    };
    let occ_1s0 = orbital_occupations(&s0.csfs, &psi_1s0);
    let occ_3p0 = orbital_occupations(&p0.csfs, &psi_3p0);

    // Pauli-blocking counterterm `Delta alpha_vc`: skip `open_core_shells` for any orbital `v`
    // whose `open_core -> v` transition was already excluded from `rpa`.
    let delta_alpha_vc =
        |occ: &[f64], rpa: &Rpa4cSolution, excl: Option<&BTreeMap<i32, (usize, usize)>>| -> f64 {
            let mut tot = 0.0;
            for (i, &oc) in occ.iter().enumerate() {
                if oc <= 1.0e-5 {
                    continue;
                }
                let orb = &ci.orbs[i];
                let is_excluded = excl
                    .and_then(|m| m.get(&orb.kappa))
                    .is_some_and(|&(lo, hi)| orb.ord >= lo && orb.ord < hi);
                let dvc_i = if is_excluded {
                    rpa.delta_alpha_vc_excluding_au(df, &spinors[i], &cfg.open_core_shells)
                } else {
                    rpa.delta_alpha_vc_au(df, &spinors[i])
                };
                tot += oc * dvc_i;
            }
            tot
        };

    let (rpa0_1s, rpa0_3p_opt) = solve_rpa_pair_at(0.0);
    let rpa0_3p = rpa0_3p_opt.as_ref().unwrap_or(&rpa0_1s);
    // The static completeness estimate weights the removed core response by the
    // ground-state CI probability outside the explicit spectator parents.
    let alpha_core_full_0 = if has_open_core && has_4p1h {
        Rpa4cSolution::solve(df, 1, 0.0).alpha_core_au
    } else {
        rpa0_3p.alpha_core_au
    };
    let pair_weight: f64 = spectator_ids
        .iter()
        .map(|&v| {
            let idx = s0.csfs.binary_search(&(v, v)).expect("scalar pair missing from CI");
            psi_1s0[idx].powi(2)
        })
        .sum();
    let c_sp0 = if let Some(p0_id) = p0_id_opt {
        let (lo, hi) = if s_id < p0_id { (s_id, p0_id) } else { (p0_id, s_id) };
        p0.csfs.binary_search(&(lo, hi)).map(|idx| psi_3p0[idx]).unwrap_or(0.0)
    } else {
        0.0
    };
    let spec_comp_1s0 = if has_open_core {
        (1.0 - pair_weight).max(0.0) * (alpha_core_full_0 - rpa0_1s.alpha_core_au).max(0.0)
    } else {
        0.0
    };
    let spec_comp_3p0 = if has_4p1h {
        (1.0 - c_sp0 * c_sp0).max(0.0) * (alpha_core_full_0 - rpa0_3p.alpha_core_au).max(0.0)
    } else {
        0.0
    };

    let d1_0_1s = d1_cache.build_dipole_matrix(df, &rpa0_1s, &spinors, z_norm.as_ref());
    let d1_0_3p = if distinct_rpa_3p {
        d1_cache.build_dipole_matrix(df, rpa0_3p, &spinors, z_norm.as_ref())
    } else {
        d1_0_1s.clone()
    };
    let d_1s0_csf_0 = build_extended_1o_dipole_vec_4c(
        df,
        &rpa0_1s,
        ci,
        &spinors,
        &csf_1o_2v,
        &csf_1o_3p1h,
        &s0.csfs,
        &psi_1s0,
        &d1_0_1s,
    );
    let dvec_1s0_0 = crate::linalg::matvec_tr(&sol_1o.x_plus_y, &d_1s0_csf_0);
    let de_1o = sol_1o.omega_au.clone();

    let d_3p0_csf_0 = if has_4p1h {
        build_extended_1e_dipole_vec_4c(
            df,
            rpa0_3p,
            ci,
            &spinors,
            &csf_1e_2v,
            &csf_1e_4p1h,
            &p0.csfs,
            &psi_3p0,
            &d1_0_3p,
            s_id,
            p0_id_opt.unwrap(),
        )
    } else {
        build_two_elec_dipole_vec_4c(&ci.orbs, &csf_1e_2v, &p0.csfs, &psi_3p0, &d1_0_3p)
    };
    let dvec_3p0_0 = crate::linalg::matvec_tr(&sol_1e.x_plus_y, &d_3p0_csf_0);
    let de_1e = sol_1e.omega_au.clone();

    let excl_1s_opt = if has_open_core { Some(&excl_ranges_1s) } else { None };
    let excl_3p_opt = if has_4p1h { Some(&excl_ranges_3p) } else { None };
    let dvc_1s0_0 = delta_alpha_vc(&occ_1s0, &rpa0_1s, excl_1s_opt);
    let dvc_3p0_0 = delta_alpha_vc(&occ_3p0, rpa0_3p, excl_3p_opt);

    let alpha0_1s0: f64 = (0..de_1o.len())
        .filter(|&k| de_1o[k] > 1.0e-5)
        .map(|k| (2.0 / 3.0) * dvec_1s0_0[k] * dvec_1s0_0[k] / de_1o[k])
        .sum::<f64>()
        + rpa0_1s.alpha_core_au
        + spec_comp_1s0
        + dvc_1s0_0;

    let alpha0_3p0: f64 = (0..de_1e.len())
        .filter(|&k| de_1e[k].abs() > 1.0e-5)
        .map(|k| (2.0 / 3.0) * dvec_3p0_0[k] * dvec_3p0_0[k] / de_1e[k])
        .sum::<f64>()
        + rpa0_3p.alpha_core_au
        + spec_comp_3p0
        + dvc_3p0_0;

    // Identify `^3P_1` (lowest odd `J = 1` root), physical `^1P_1` (strongest low-lying dipole
    // line from `^1S_0`), and lowest dominant `3p1h` intruder (`> 40%` RPA norm weight).
    let n_2v = csf_1o_2v.len();
    let w_3p1h_of_root = |root: usize| -> f64 {
        let mut w = 0.0;
        for row in n_2v..sol_1o.x_plus_y.nrows() {
            w += sol_1o.x_plus_y[(row, root)] * sol_1o.x_minus_y[(row, root)];
        }
        w
    };
    let idx_1p1 = (0..de_1o.len())
        .filter(|&k| de_1o[k] > 0.01 && de_1o[k] < 0.45 && w_3p1h_of_root(k) < 0.55)
        .max_by(|&a, &b| {
            (dvec_1s0_0[a] * dvec_1s0_0[a]).total_cmp(&(dvec_1s0_0[b] * dvec_1s0_0[b]))
        })
        .unwrap_or(1.min(de_1o.len().saturating_sub(1)));

    let dominant_intruder_cm = if !csf_1o_3p1h.is_empty() {
        (0..de_1o.len())
            .find(|&k| de_1o[k] > 0.01 && w_3p1h_of_root(k) > 0.40)
            .map(|k| de_1o[k] * HA_TO_CM)
    } else {
        None
    };

    let e_3p1_cm = de_1o.first().copied().unwrap_or(0.0) * HA_TO_CM;
    let e_1p1_cm = de_1o.get(idx_1p1).copied().unwrap_or(0.0) * HA_TO_CM;
    let d_1s0_1p1_au = if idx_1p1 < dvec_1s0_0.nrows() { dvec_1s0_0[idx_1p1].abs() } else { 0.0 };
    let intruder_weight_in_1p1 = w_3p1h_of_root(idx_1p1);

    let eval_diff_alpha = |omega_au: f64, de_1o_use: &[f64], de_1e_use: &[f64]| -> f64 {
        let (rpa_1s, rpa_3p_opt) = solve_rpa_pair_at(omega_au);
        let rpa_3p = rpa_3p_opt.as_ref().unwrap_or(&rpa_1s);
        let d1_1s = d1_cache.build_dipole_matrix(df, &rpa_1s, &spinors, z_norm.as_ref());
        let d1_3p = if distinct_rpa_3p {
            d1_cache.build_dipole_matrix(df, rpa_3p, &spinors, z_norm.as_ref())
        } else {
            d1_1s.clone()
        };
        let dv1s = crate::linalg::matvec_tr(
            &sol_1o.x_plus_y,
            &build_extended_1o_dipole_vec_4c(
                df,
                &rpa_1s,
                ci,
                &spinors,
                &csf_1o_2v,
                &csf_1o_3p1h,
                &s0.csfs,
                &psi_1s0,
                &d1_1s,
            ),
        );
        let d_3p_csf = if has_4p1h {
            build_extended_1e_dipole_vec_4c(
                df,
                rpa_3p,
                ci,
                &spinors,
                &csf_1e_2v,
                &csf_1e_4p1h,
                &p0.csfs,
                &psi_3p0,
                &d1_3p,
                s_id,
                p0_id_opt.unwrap(),
            )
        } else {
            build_two_elec_dipole_vec_4c(&ci.orbs, &csf_1e_2v, &p0.csfs, &psi_3p0, &d1_3p)
        };
        let dv3p = crate::linalg::matvec_tr(&sol_1e.x_plus_y, &d_3p_csf);
        let w2 = omega_au * omega_au;
        let a_1s: f64 = (0..de_1o_use.len())
            .filter(|&k| de_1o_use[k] > 1.0e-5)
            .map(|k| {
                (2.0 / 3.0) * de_1o_use[k] * dv1s[k] * dv1s[k] / (de_1o_use[k] * de_1o_use[k] - w2)
            })
            .sum::<f64>()
            + rpa_1s.alpha_core_au
            + spec_comp_1s0
            + delta_alpha_vc(&occ_1s0, &rpa_1s, excl_1s_opt);
        let a_3p: f64 = (0..de_1e_use.len())
            .filter(|&k| de_1e_use[k].abs() > 1.0e-5)
            .map(|k| {
                (2.0 / 3.0) * de_1e_use[k] * dv3p[k] * dv3p[k] / (de_1e_use[k] * de_1e_use[k] - w2)
            })
            .sum::<f64>()
            + rpa_3p.alpha_core_au
            + spec_comp_3p0
            + delta_alpha_vc(&occ_3p0, rpa_3p, excl_3p_opt);
        a_3p - a_1s
    };

    let find_clock_magic_nm = |de_1o_use: &[f64], de_1e_use: &[f64]| -> Option<f64> {
        let mut poles = Vec::new();
        for (k, &de) in de_1e_use.iter().enumerate() {
            if dvec_3p0_0[k] * dvec_3p0_0[k] > 0.05 && de > 0.015 {
                poles.push(de);
            }
        }
        for (k, &de) in de_1o_use.iter().enumerate() {
            if dvec_1s0_0[k] * dvec_1s0_0[k] > 0.05 && de > 0.015 {
                poles.push(de);
            }
        }
        poles.sort_by(|a, b| a.total_cmp(b));
        let mut merged = vec![0.02_f64];
        for p in poles {
            if p < 0.25 && p - *merged.last().unwrap() > 5.0e-4 {
                merged.push(p);
            }
        }
        merged.push(0.25);

        for win in merged.windows(2) {
            let w_lo = win[0] + 1.5e-3;
            let w_hi = win[1] - 1.5e-3;
            if w_hi <= w_lo {
                continue;
            }
            let mut prev_w = None;
            let mut prev_f = None;
            for step in 0..35 {
                let w = w_lo + (w_hi - w_lo) * (step as f64) / 34.0;
                let w2 = w * w;
                let a1: f64 = (0..de_1o_use.len())
                    .filter(|&k| de_1o_use[k] > 1.0e-5)
                    .map(|k| {
                        (2.0 / 3.0) * de_1o_use[k] * dvec_1s0_0[k] * dvec_1s0_0[k]
                            / (de_1o_use[k] * de_1o_use[k] - w2)
                    })
                    .sum::<f64>()
                    + rpa0_1s.alpha_core_au
                    + spec_comp_1s0
                    + dvc_1s0_0;
                let a3: f64 = (0..de_1e_use.len())
                    .filter(|&k| de_1e_use[k].abs() > 1.0e-5)
                    .map(|k| {
                        (2.0 / 3.0) * de_1e_use[k] * dvec_3p0_0[k] * dvec_3p0_0[k]
                            / (de_1e_use[k] * de_1e_use[k] - w2)
                    })
                    .sum::<f64>()
                    + rpa0_3p.alpha_core_au
                    + spec_comp_3p0
                    + dvc_3p0_0;
                let f = a3 - a1;
                if let (Some(pw), Some(pf)) = (prev_w, prev_f) {
                    if pf * f <= 0.0 && a1 > 10.0 && a3 > 10.0 {
                        let fa = eval_diff_alpha(pw, de_1o_use, de_1e_use);
                        let fb = eval_diff_alpha(w, de_1o_use, de_1e_use);
                        if fa * fb <= 0.0 {
                            let wf = brentq_clock(
                                |x| eval_diff_alpha(x, de_1o_use, de_1e_use),
                                pw,
                                w,
                                1.0e-7,
                            );
                            return Some(NM_HA_CONV / wf);
                        }
                        let wa = (pw - 0.005).max(w_lo);
                        let wb = (w + 0.005).min(w_hi);
                        let fa2 = eval_diff_alpha(wa, de_1o_use, de_1e_use);
                        let fb2 = eval_diff_alpha(wb, de_1o_use, de_1e_use);
                        if fa2 * fb2 <= 0.0 {
                            let wf = brentq_clock(
                                |x| eval_diff_alpha(x, de_1o_use, de_1e_use),
                                wa,
                                wb,
                                1.0e-7,
                            );
                            return Some(NM_HA_CONV / wf);
                        }
                    }
                }
                prev_w = Some(w);
                prev_f = Some(f);
            }
        }
        None
    };

    let (magic_zs, magic_cal) = if cfg.compute_magic {
        let m_zs = find_clock_magic_nm(&de_1o, &de_1e);
        let m_cal = if let Some(lvls) = &cfg.low_n_levels_cm {
            let mut de_1o_cal = de_1o.clone();
            let mut de_1e_cal = de_1e.clone();
            if let Some(&e1p) = lvls.iter().find(|(k, _)| k.ends_with("_1P1")).map(|(_, v)| v) {
                de_1o_cal[idx_1p1] = e1p / HA_TO_CM;
            }
            if let Some(&e3p) = lvls.iter().find(|(k, _)| k.ends_with("_3P0")).map(|(_, v)| v) {
                let e_3d1_exp = lvls.iter().find(|(k, _)| k.ends_with("_3D1")).map(|(_, &v)| v);
                let e_3s1_exp = lvls.iter().find(|(k, _)| k.ends_with("_3S1")).map(|(_, &v)| v);
                let mut best_3d1 = None;
                let mut best_3s1 = None;
                for k in 0..de_1e.len() {
                    if dvec_3p0_0[k] * dvec_3p0_0[k] < 0.25 || de_1e[k] < 0.005 {
                        continue;
                    }
                    let mut w_sd = 0.0;
                    let mut w_ss = 0.0;
                    for (idx, &(a, b)) in csf_1e_2v.iter().enumerate() {
                        let la = ci.orbs[a].l;
                        let lb = ci.orbs[b].l;
                        let p2 = sol_1e.x_plus_y[(idx, k)] * sol_1e.x_minus_y[(idx, k)];
                        if (la == 0 && lb == 2) || (la == 2 && lb == 0) {
                            w_sd += p2;
                        } else if la == 0 && lb == 0 {
                            w_ss += p2;
                        }
                    }
                    if best_3d1.is_none() && w_sd > 0.40 {
                        best_3d1 = Some(k);
                    }
                    if best_3s1.is_none() && w_ss > 0.40 {
                        best_3s1 = Some(k);
                    }
                    if best_3d1.is_some() && best_3s1.is_some() {
                        break;
                    }
                }
                if let (Some(k3d), Some(e3d)) = (best_3d1, e_3d1_exp) {
                    de_1e_cal[k3d] = (e3d - e3p) / HA_TO_CM;
                }
                if let (Some(k3s), Some(e3s)) = (best_3s1, e_3s1_exp) {
                    de_1e_cal[k3s] = (e3s - e3p) / HA_TO_CM;
                }
            }
            find_clock_magic_nm(&de_1o_cal, &de_1e_cal)
        } else {
            m_zs
        };
        (m_zs, m_cal)
    } else {
        (None, None)
    };

    DivalentClock4cResult {
        z: df.cfg.z,
        open_core_shells: cfg.open_core_shells.clone(),
        n_csf_2v_1o: csf_1o_2v.len(),
        n_csf_3p1h_1o: csf_1o_3p1h.len(),
        n_csf_4p1h_1e: csf_1e_4p1h.len(),
        e_1s0_ha: e_1s0,
        ip_cm: (e_ion - e_1s0) * HA_TO_CM,
        e_3p0_cm: (e_3p0 - e_1s0) * HA_TO_CM,
        e_3p1_cm,
        e_1p1_cm,
        d_1s0_1p1_au,
        intruder_weight_in_1p1,
        dominant_intruder_cm,
        alpha0_1s0_au: alpha0_1s0,
        alpha0_3p0_au: alpha0_3p0,
        delta_alpha0_au: alpha0_3p0 - alpha0_1s0,
        alpha_core_0_au: alpha_core_full_0,
        delta_alpha_vc_1s0_au: dvc_1s0_0,
        delta_alpha_vc_3p0_au: dvc_3p0_0,
        magic_wavelength_zero_shot_nm: magic_zs,
        magic_wavelength_cal_nm: magic_cal,
    }
}

#[cfg(test)]
mod spectator_benchmark;
#[cfg(test)]
mod spectator_dc_test;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constants::HA_TO_CM;
    use crate::dcb::dirac_fock::DcbConfig;
    use crate::dcb::sigma_inf::SigmaInfConfig;

    #[test]
    fn exact_4c_helium_two_electron_ci_oracle() {
        // Exact zero-core (`n_core = 0`) 4c relativistic FCI oracle on He (`Z = 2, Z_net = 2`):
        // verifies all Wigner 6j phases, antisymmetrization factors, and `J^pi` sector construction
        // across `1S0 (0+)`, `3S1 (1+)`, `3P0,1,2 (0-,1-,2-)`, and `1P1 (1-)`!
        let mut dcfg = DcbConfig::standard(2, Some(4), 2);
        dcfg.r_max = 26.0;
        dcfg.n_spans = 32;
        dcfg.order_k = 8;
        dcfg.n_gauss = 9;
        dcfg.l_max = 4;
        let df = DiracFockAtom::solve(dcfg);
        let scfg = SigmaInfConfig {
            l_max: 4,
            n_virt_per_kappa: 16,
            n_omega: 8,
            include_screening: false,
            include_hole_particle: false,
            include_exchange_screening: false,
            extrapolate_l_max: false,
            ..SigmaInfConfig::default()
        };
        let eng = SigmaInfEngine::build(&df, scfg);
        let ci_cfg = DivalentCiConfig {
            l_ci: 4,
            n_orb_per_kappa: 12,
            include_sigma1: false,
            include_sigma2: false,
            include_l_extrap_sigma1: false,
            ..DivalentCiConfig::default()
        };
        let ci = DivalentCiSpace::build(&df, &eng, None, ci_cfg);

        // Verify exact Hermiticity of `v_anti_j`
        let csfs0 = ci.enumerate_csfs(0, 0);
        for &(a, b) in csfs0.iter().take(12) {
            for &(c, d) in csfs0.iter().take(12) {
                let v1 = ci.v_anti_j(a, b, c, d, 0);
                let v2 = ci.v_anti_j(c, d, a, b, 0);
                assert!((v1 - v2).abs() < 1.0e-13, "v_anti_j asymmetry: {v1} vs {v2}");
            }
        }

        let s0 = ci.solve_sector(0, 0); // 1S0
        let s1 = ci.solve_sector(1, 0); // 3S1
        let p0 = ci.solve_sector(0, 1); // 3P0
        let p1 = ci.solve_sector(1, 1); // 3P1, 1P1
        let p2 = ci.solve_sector(2, 1); // 3P2

        let e_he_plus = ci.target_orbital(-1).unwrap().energy_au; // -2.000013 Ha
        let e_1s2 = s0.energies_au[0];
        let e_1s2s_3s1 = s1.energies_au[0];
        let e_1s2s_1s0 = s0.energies_au[1];
        let e_1s2p_3p0 = p0.energies_au[0];
        let e_1s2p_3p1 = p1.energies_au[0];
        let e_1s2p_3p2 = p2.energies_au[0];
        let e_1s2p_1p1 = p1.energies_au[1];

        let ip_cm = (e_he_plus - e_1s2) * HA_TO_CM;
        let d_3s1 = (e_1s2s_3s1 - e_1s2) * HA_TO_CM;
        let d_1s0 = (e_1s2s_1s0 - e_1s2) * HA_TO_CM;
        let d_3p1 = (e_1s2p_3p1 - e_1s2) * HA_TO_CM;
        let d_1p1 = (e_1s2p_1p1 - e_1s2) * HA_TO_CM;
        eprintln!(
            "He 4c FCI (l=4): E(1S0)={e_1s2:.6} Ha (exact -2.90372) | IP={ip_cm:.1} (NIST 198310.7) | 2^3S1={d_3s1:.1} (159856) 2^1S0={d_1s0:.1} (166277) 2^3P0/1/2={:.1}/{d_3p1:.1}/{:.1} (169087) 2^1P1={d_1p1:.1} (171135)",
            (e_1s2p_3p0 - e_1s2) * HA_TO_CM,
            (e_1s2p_3p2 - e_1s2) * HA_TO_CM,
        );
        // At `l_ci = 4` (standard cusp tail ~0.0006 Ha on 1s^2), He total energy matches exact to < 1.5e-3 Ha
        assert!((e_1s2 - (-2.903724)).abs() < 1.5e-3, "He 1S0 E={e_1s2:.6}");
        assert!((e_1s2s_3s1 - (-2.175229)).abs() < 5.0e-4, "He 2^3S1 E={e_1s2s_3s1:.6}");
        assert!((e_1s2s_1s0 - (-2.145974)).abs() < 5.0e-4, "He 2^1S0 E={e_1s2s_1s0:.6}");
        assert!((e_1s2p_3p1 - (-2.133164)).abs() < 5.0e-4, "He 2^3P1 E={e_1s2p_3p1:.6}");
        assert!((e_1s2p_1p1 - (-2.123843)).abs() < 5.0e-4, "He 2^1P1 E={e_1s2p_1p1:.6}");
        // Exact triplet ordering and fine-structure proximity (< 2 cm^-1)
        assert!(((e_1s2p_3p0 - e_1s2p_3p2) * HA_TO_CM).abs() < 2.5);
    }

    #[test]
    #[ignore = "heavy divalent CI+Sigma1+Sigma2 low-n benchmark across Mg, Ca, Sr, Yb"]
    fn divalent_ci_sigma_inf_low_n_benchmark_mg_ca_sr_yb() {
        // Pure ab initio 4c `CI + Sigma_1^(inf) + Sigma_2^(RPA)` low-`n` benchmark across
        // `24Mg`, `40Ca`, `88Sr`, and `174Yb` against NIST ASD!
        // Tuple: `(name, Z, A, exp_ip, exp_3p0, exp_3p1, exp_3p2, exp_1p1, exp_3d2_opt, exp_1d2_opt)`
        type DivCase<'a> = (&'a str, u32, u32, f64, f64, f64, f64, f64, Option<f64>, Option<f64>);
        let cases: &[DivCase<'_>] = &[
            ("24Mg", 12, 24, 61671.05, 21850.41, 21870.46, 21911.18, 35051.26, None, None),
            (
                "40Ca",
                20,
                40,
                49305.92,
                15157.90,
                15210.06,
                15315.94,
                23652.30,
                Some(20349.26),
                Some(21849.63),
            ),
            (
                "88Sr",
                38,
                88,
                45932.20,
                14317.51,
                14504.33,
                14898.55,
                21698.45,
                Some(18218.78),
                Some(20149.69),
            ),
            (
                "174Yb",
                70,
                174,
                50443.07,
                17288.44,
                17992.01,
                19710.39,
                25068.22,
                Some(24751.95),
                Some(27677.67),
            ),
        ];

        for &(name, z, a, exp_ip, exp_3p0, exp_3p1, exp_3p2, exp_1p1, exp_3d2, exp_1d2) in cases {
            let t0 = std::time::Instant::now();
            let mut dcfg = DcbConfig::standard(z, Some(a), 2);
            dcfg.r_max = 26.0;
            dcfg.n_spans = 36;
            dcfg.order_k = 8;
            dcfg.n_gauss = 9;
            dcfg.l_max = 6;
            let df = DiracFockAtom::solve(dcfg);
            let scfg = SigmaInfConfig {
                l_max: 6,
                n_virt_per_kappa: 30,
                n_omega: 14,
                core_min_energy_au: Some(-80.0),
                kernel_rank_tol: 1.0e-10,
                n_brueckner_orbs: 16,
                extrapolate_l_max: true,
                ..SigmaInfConfig::default()
            };
            let eng = SigmaInfEngine::build(&df, scfg);
            let ci = DivalentCiSpace::build(&df, &eng, None, DivalentCiConfig::default());

            let s0 = ci.solve_sector(0, 0);
            let p0 = ci.solve_sector(0, 1);
            let p1 = ci.solve_sector(1, 1);
            let p2 = ci.solve_sector(2, 1);
            let d2 = ci.solve_sector(2, 0);
            let dt = t0.elapsed().as_secs_f64();

            let e_ion_s = ci.target_orbital(-1).unwrap().energy_au;
            let e_gs = s0.energies_au[0];
            let ip_ab = (e_ion_s - e_gs) * HA_TO_CM;
            let e3p0 = (p0.energies_au[0] - e_gs) * HA_TO_CM;
            let e3p1 = (p1.energies_au[0] - e_gs) * HA_TO_CM;
            let e3p2 = (p2.energies_au[0] - e_gs) * HA_TO_CM;
            let e1p1 = (p1.energies_au[1] - e_gs) * HA_TO_CM;
            let e3d2 = (d2.energies_au[0] - e_gs) * HA_TO_CM;
            let e1d2 = (d2.energies_au[1] - e_gs) * HA_TO_CM;

            eprintln!(
                "\n=== {name} (Z={z}) 4c CI + Sigma_1^(inf) + Sigma_2^(RPA) ({dt:.1}s, n_orb={}) ===",
                ci.orbs.len()
            );
            eprintln!(
                "  IP   : ab={ip_ab:9.1} vs NIST={exp_ip:9.1} cm^-1 ({:+.2}%)",
                100.0 * (ip_ab - exp_ip) / exp_ip
            );
            eprintln!(
                "  3P0  : ab={e3p0:9.1} vs NIST={exp_3p0:9.1} cm^-1 ({:+.2}%)",
                100.0 * (e3p0 - exp_3p0) / exp_3p0
            );
            eprintln!(
                "  3P1  : ab={e3p1:9.1} vs NIST={exp_3p1:9.1} cm^-1 ({:+.2}%)",
                100.0 * (e3p1 - exp_3p1) / exp_3p1
            );
            eprintln!(
                "  3P2  : ab={e3p2:9.1} vs NIST={exp_3p2:9.1} cm^-1 ({:+.2}%)",
                100.0 * (e3p2 - exp_3p2) / exp_3p2
            );
            eprintln!(
                "  1P1  : ab={e1p1:9.1} vs NIST={exp_1p1:9.1} cm^-1 ({:+.2}%)",
                100.0 * (e1p1 - exp_1p1) / exp_1p1
            );
            if let (Some(r3d2), Some(r1d2)) = (exp_3d2, exp_1d2) {
                eprintln!(
                    "  3D2  : ab={e3d2:9.1} vs NIST={r3d2:9.1} cm^-1 ({:+.2}%)",
                    100.0 * (e3d2 - r3d2) / r3d2
                );
                eprintln!(
                    "  1D2  : ab={e1d2:9.1} vs NIST={r1d2:9.1} cm^-1 ({:+.2}%)",
                    100.0 * (e1d2 - r1d2) / r1d2
                );
            }
            let ip_lim = if z >= 70 { 0.035 } else { 0.015 };
            let p3_lim = if z >= 70 { 0.065 } else { 0.03 };
            let p1_lim = 0.03;
            let d2_lim = 0.04;
            assert!(((ip_ab - exp_ip) / exp_ip).abs() < ip_lim, "{name} IP error > {ip_lim}");
            assert!(((e3p0 - exp_3p0) / exp_3p0).abs() < p3_lim, "{name} 3P0 error > {p3_lim}");
            assert!(((e3p1 - exp_3p1) / exp_3p1).abs() < p3_lim, "{name} 3P1 error > {p3_lim}");
            assert!(((e3p2 - exp_3p2) / exp_3p2).abs() < p3_lim, "{name} 3P2 error > {p3_lim}");
            assert!(((e1p1 - exp_1p1) / exp_1p1).abs() < p1_lim, "{name} 1P1 error > {p1_lim}");
            if let (Some(r3d2), Some(r1d2)) = (exp_3d2, exp_1d2) {
                assert!(((e3d2 - r3d2) / r3d2).abs() < d2_lim, "{name} 3D2 error > {d2_lim}");
                assert!(((e1d2 - r1d2) / r1d2).abs() < d2_lim, "{name} 1D2 error > {d2_lim}");
            }
        }
    }

    #[test]
    fn be9_core_correlated_ci_sigma1_sigma2_and_screening_contract() {
        // Fast (~1.5s) non-ignored CI test covering closed-core `[He]` 9Be with `Sigma_1^(inf)`,
        // `Sigma_2^(RPA)` Cholesky screening, `static_screened_w0`/`static_bare_m0` contract,
        // `target_energies_override`, `sigma1_eval_at_threshold`, and `dominant_config` edge cases!
        let mut dcfg = DcbConfig::standard(4, Some(9), 2);
        dcfg.r_max = 22.0;
        dcfg.n_spans = 28;
        dcfg.order_k = 8;
        dcfg.n_gauss = 9;
        dcfg.l_max = 4;
        let df = DiracFockAtom::solve(dcfg);

        let scfg_scr = SigmaInfConfig {
            l_max: 4,
            n_virt_per_kappa: 16,
            n_omega: 10,
            include_screening: true,
            extrapolate_l_max: true,
            ..SigmaInfConfig::default()
        };
        let eng_scr = SigmaInfEngine::build(&df, scfg_scr.clone());
        let mut scfg_noscr = scfg_scr;
        scfg_noscr.include_screening = false;
        let eng_noscr = SigmaInfEngine::build(&df, scfg_noscr);

        // Contract: `static_screened_w0` returns `Some` iff `include_screening == true`, while
        // `static_bare_m0` is always available and satisfies `L^T L = (I + M_0)^{-1} = I - W_0`.
        assert!(eng_scr.static_screened_w0(1).is_some());
        assert!(eng_noscr.static_screened_w0(1).is_none());
        let m0 = eng_scr.static_bare_m0(1).expect("bare M_1(0) must exist");
        let w0 = eng_scr.static_screened_w0(1).expect("screened W_1(0) must exist");
        let l_scr = screened_metric_sqrt_from_m0(m0);
        let lhs = crate::linalg::matmul_tr_a(&l_scr, &l_scr);
        let n = w0.nrows();
        for i in 0..n {
            for j in 0..n {
                let rhs = (if i == j { 1.0 } else { 0.0 }) - w0[(i, j)];
                assert!(
                    (lhs[(i, j)] - rhs).abs() < 1.0e-11,
                    "Cholesky metric mismatch at ({i},{j}): {} vs {rhs}",
                    lhs[(i, j)]
                );
            }
        }

        // Verify `Sigma_2` is identical whether built from `eng_scr` or `eng_noscr` (with `Sigma_1` off)
        let cfg_s2_only = DivalentCiConfig {
            l_ci: 2,
            n_orb_per_kappa: 6,
            n_orb_high_l: 4,
            include_sigma1: false,
            include_sigma2: true,
            include_l_extrap_sigma1: false,
            ..DivalentCiConfig::default()
        };
        let ci_a = DivalentCiSpace::build(&df, &eng_scr, None, cfg_s2_only.clone());
        let ci_b = DivalentCiSpace::build(&df, &eng_noscr, None, cfg_s2_only);
        assert!(
            (ci_a.v_anti_j(0, 0, 0, 0, 0) - ci_b.v_anti_j(0, 0, 0, 0, 0)).abs() < 1.0e-12,
            "Sigma_2 must not depend on SigmaInfConfig::include_screening"
        );

        // Full `9Be` `CI + Sigma_1^(inf) + Sigma_2^(RPA)` accuracy vs NIST ASD:
        // IP = 75192.6 cm^-1, 2s2p 3P0 = 21978.3 cm^-1, 2s2p 1P1 = 42565.4 cm^-1
        let cfg_full = DivalentCiConfig {
            l_ci: 3,
            n_orb_per_kappa: 10,
            n_orb_high_l: 6,
            ..DivalentCiConfig::default()
        };
        let ci = DivalentCiSpace::build(&df, &eng_scr, None, cfg_full);
        let s0 = ci.solve_sector(0, 0);
        let p0 = ci.solve_sector(0, 1);
        let p1 = ci.solve_sector(1, 1);
        let e_ion = ci.target_orbital(-1).unwrap().energy_au;
        let e_gs = s0.energies_au[0];
        let ip_cm = (e_ion - e_gs) * HA_TO_CM;
        let e3p0_cm = (p0.energies_au[0] - e_gs) * HA_TO_CM;
        let e1p1_cm = (p1.energies_au[1] - e_gs) * HA_TO_CM;
        assert!(((ip_cm - 75192.6) / 75192.6).abs() < 0.015, "9Be IP={ip_cm:.1}");
        assert!(((e3p0_cm - 21978.3) / 21978.3).abs() < 0.025, "9Be 3P0={e3p0_cm:.1}");
        assert!(((e1p1_cm - 42565.4) / 42565.4).abs() < 0.025, "9Be 1P1={e1p1_cm:.1}");

        // Edge cases: `dominant_config` on valid root, out-of-range root, and empty sector
        let (da, db, dw) = s0.dominant_config(0).expect("9Be 0+ ground state must exist");
        assert_eq!(da, db, "9Be ground state must be dominated by 2s^2");
        assert!(dw > 0.85, "9Be 2s^2 weight={dw:.3}");
        assert!(s0.dominant_config(99999).is_none());
        let empty = ci.solve_sector(20, 0);
        assert!(empty.csfs.is_empty() && empty.dominant_config(0).is_none());
    }

    #[test]
    fn open_core_3p1h_matches_literal_bitmask_fock_space_oracle() {
        // Bare Mg with open 2s and 2p, two active radial functions per kappa, and the
        // lowest s1/2, p1/2, p3/2, d3/2, d5/2 pair spectators. Work at fixed M in
        // spin orbitals; the oracle uses only fermion signs, CGs and bare radial integrals.
        use crate::angular::{clebsch_gordan, wigner3j};

        let mut dcfg = DcbConfig::coulomb_only(12, Some(24), 2);
        dcfg.r_max = 22.0;
        dcfg.n_spans = 24;
        dcfg.order_k = 7;
        dcfg.n_gauss = 8;
        dcfg.l_max = 2;
        let df = DiracFockAtom::solve(dcfg);
        let scfg = SigmaInfConfig {
            l_max: 2,
            n_virt_per_kappa: 4,
            n_omega: 6,
            include_screening: false,
            include_hole_particle: false,
            include_exchange_screening: false,
            extrapolate_l_max: false,
            ..SigmaInfConfig::default()
        };
        let eng = SigmaInfEngine::build(&df, scfg);
        let ci_cfg = DivalentCiConfig {
            l_ci: 2,
            n_orb_per_kappa: 2,
            n_orb_high_l: 2,
            include_sigma1: false,
            include_sigma2: false,
            include_l_extrap_sigma1: false,
            ..DivalentCiConfig::default()
        };
        let ci = DivalentCiSpace::build(&df, &eng, None, ci_cfg);
        let open_shells = &[(2usize, 0usize), (2usize, 1usize)]; // open `2s1/2, 2p1/2, 2p3/2` (tests even & odd l_c)

        // Build spherical-tensor Hamiltonian & E1 dipole vector from `ci_mbpt`
        let s0 = ci.solve_sector(0, 0);
        let mut spectators = [-1, 1, -2, 2, -3].map(|k| ci.target_orbital(k).unwrap().id).to_vec();
        // The selection can retain two radial orbitals with the same kappa. Such
        // double-cross elements also receive two one-particle-spectator transfers.
        spectators.push(ci.orbs_by_kap[&-2][1]);
        let s_id = spectators[0];
        let ws = OpenCoreWorkspace::build(&df, &eng, &ci, open_shells, None).unwrap();
        let (csfs_2v, csfs_3p1h, h_sph, b_sph) =
            assemble_sector_1o_open_core_ab(&eng, &ci, &ws, &spectators, None);
        let n_tot = h_sph.nrows();
        assert!(csfs_3p1h.iter().any(|q| q.p_ci_idx == s_id));
        for &v in &spectators {
            assert!(csfs_3p1h.iter().any(|q| q.spec_pair_orb_id == v));
        }
        assert!(csfs_3p1h.iter().all(|q| q.spec_pair_orb_id != q.p_ci_idx));

        // The public single-spectator solver must still diagonalize the s² submatrix.
        let (legacy_2v, legacy_q, energies, vecs) =
            solve_sector_1o_with_open_core(&df, &eng, &ci, open_shells);
        assert_eq!(legacy_2v, csfs_2v);
        let indices: Vec<_> = (0..csfs_2v.len())
            .chain(legacy_q.iter().map(|old| {
                csfs_2v.len()
                    + csfs_3p1h
                        .iter()
                        .position(|q| {
                            q.spec_pair_orb_id == s_id
                                && q.p_ci_idx == old.p_ci_idx
                                && q.core_cs_idx == old.core_cs_idx
                        })
                        .unwrap()
            }))
            .collect();
        for (i, &ii) in indices.iter().enumerate() {
            for (j, &jj) in indices.iter().enumerate().skip(i) {
                let h_old: f64 = energies
                    .iter()
                    .enumerate()
                    .map(|(k, ek)| vecs[(i, k)] * ek * vecs[(j, k)])
                    .sum();
                assert!((h_old - h_sph[(ii, jj)]).abs() < 1.0e-11);
            }
        }

        // Bare E1 from the full, correlated valence CI ground state.
        let spinors = ci.brueckner_spinors(&df);
        let rpa_bare = Rpa4cSolution {
            residual_gaunt: false,
            rank_l: 1,
            omega_au: 0.0,
            is_imag: false,
            alpha_core_au: 0.0,
            beta_core_au: 0.0,
            dv_dir: vec![0.0; df.grid.n_quad()],
            channels: Vec::new(),
            converged: true,
            iterations: 0,
            final_residual: 0.0,
        };
        // Verify `Rpa4cValenceDipoleCache` matches direct `build_4c_dipole_matrix` to machine precision
        let rpa_chk = Rpa4cSolution::solve(&df, 1, 0.03);
        let d_direct = build_4c_dipole_matrix(&df, &rpa_chk, &spinors, None);
        let d_cache = Rpa4cValenceDipoleCache::build(&df, &spinors);
        let d_fast = d_cache.build_dipole_matrix(&df, &rpa_chk, &spinors, None);
        let mut max_d_cache = 0.0_f64;
        for i in 0..d_direct.nrows() {
            for j in 0..d_direct.ncols() {
                max_d_cache = max_d_cache.max((d_direct[(i, j)] - d_fast[(i, j)]).abs());
            }
        }
        assert!(max_d_cache < 1.0e-12, "Rpa4cValenceDipoleCache mismatch: {max_d_cache:.3e}");

        let d1_bare = build_4c_dipole_matrix(&df, &rpa_bare, &spinors, None);
        // --- Literal bitmask Fock-space oracle ---
        // Spin-orbitals: open core (`2p1/2, 2p3/2`) followed by all `ci.orbs` (bare DHF since sigma1=false)
        struct So {
            cs_idx: usize,
            is_open_core: bool,
            l: usize,
            j: f64,
            m: f64,
            energy: f64,
        }
        let mut sos: Vec<So> = Vec::new();
        let mut open_core_cs_ids = Vec::new();
        for &cid in &eng.cs.core_indices {
            let oc = &eng.cs.orbs[cid];
            if open_shells.contains(&(oc.n, oc.l)) {
                open_core_cs_ids.push(cid);
                let two_j = (2.0 * oc.j).round() as i32;
                let mut m2 = -two_j;
                while m2 <= two_j {
                    sos.push(So {
                        cs_idx: cid,
                        is_open_core: true,
                        l: oc.l,
                        j: oc.j,
                        m: 0.5 * (m2 as f64),
                        energy: oc.energy_au,
                    });
                    m2 += 2;
                }
            }
        }
        for o in &ci.orbs {
            let cid = eng.cs.virt_by_kap[&o.kappa][o.ord];
            let two_j = (2.0 * o.j).round() as i32;
            let mut m2 = -two_j;
            while m2 <= two_j {
                sos.push(So {
                    cs_idx: cid,
                    is_open_core: false,
                    l: o.l,
                    j: o.j,
                    m: 0.5 * (m2 as f64),
                    energy: o.energy_au,
                });
                m2 += 2;
            }
        }
        let n_so = sos.len();
        assert!(n_so <= 64, "bitmask needs <= 64 SOs, got {n_so}");
        let mut core_mask: u64 = 0;
        for (i, so) in sos.iter().enumerate() {
            if so.is_open_core {
                core_mask |= 1u64 << i;
            }
        }

        // Exact two-electron spin-orbital integral `<i j | v | k l>` (un-antisymmetrized)
        let v_so = |i: usize, j: usize, k: usize, l: usize| -> f64 {
            let (si, sj, sk, sl) = (&sos[i], &sos[j], &sos[k], &sos[l]);
            let q = si.m - sk.m;
            if ((sj.m - sl.m) + q).abs() > 1.0e-9 {
                return 0.0;
            }
            let k_lo = si.l.abs_diff(sk.l).max(sj.l.abs_diff(sl.l));
            let k_hi = (si.l + sk.l).min(sj.l + sl.l).min(ci.k_coul_max);
            let mut sum = 0.0;
            for rank in k_lo..=k_hi {
                if !(si.l + sk.l + rank).is_multiple_of(2)
                    || !(sj.l + sl.l + rank).is_multiple_of(2)
                {
                    continue;
                }
                let (Some(bik), Some(bjl)) = (
                    eng.cs.b_factor(rank, si.cs_idx, sk.cs_idx),
                    eng.cs.b_factor(rank, sj.cs_idx, sl.cs_idx),
                ) else {
                    continue;
                };
                let w1 = wigner3j(si.j, rank as f64, sk.j, -si.m, q, sk.m);
                let w2 = wigner3j(sj.j, rank as f64, sl.j, -sj.m, -q, sl.m);
                if w1 == 0.0 || w2 == 0.0 {
                    continue;
                }
                let dot: f64 = bik.iter().zip(bjl.iter()).map(|(&x, &y)| x * y).sum();
                let ph = phase_f(q + si.j - si.m + sj.j - sj.m);
                sum += ph * w1 * w2 * dot;
            }
            sum
        };

        // Exact single-particle dipole `<i | d_0 | j>` (`q = 0`)
        let d0_so = |i: usize, j: usize| -> f64 {
            let (si, sj) = (&sos[i], &sos[j]);
            if (si.m - sj.m).abs() > 1.0e-9 {
                return 0.0;
            }
            let d_red = eng.cs.z_e1[si.cs_idx * eng.cs.n_orb() + sj.cs_idx];
            if d_red == 0.0 {
                return 0.0;
            }
            phase_f(si.j - si.m) * wigner3j(si.j, 1.0, sj.j, -si.m, 0.0, sj.m) * d_red
        };

        // Fermion creation/annihilation on `u64` bitmask (canonical ascending bit order)
        let parity_below = |mask: u64, bit: usize| -> f64 {
            let below = mask & ((1u64 << bit) - 1);
            if below.count_ones().is_multiple_of(2) {
                1.0
            } else {
                -1.0
            }
        };
        let create = |mask: u64, bit: usize| -> Option<(f64, u64)> {
            if (mask >> bit) & 1 != 0 {
                None
            } else {
                Some((parity_below(mask, bit), mask | (1u64 << bit)))
            }
        };
        let annihilate = |mask: u64, bit: usize| -> Option<(f64, u64)> {
            if (mask >> bit) & 1 == 0 {
                None
            } else {
                Some((parity_below(mask, bit), mask & !(1u64 << bit)))
            }
        };

        // Helper: find SO index for `(cs_idx, m)`
        let find_so = |cs_idx: usize, m: f64| -> usize {
            sos.iter().position(|s| s.cs_idx == cs_idx && (s.m - m).abs() < 1.0e-9).unwrap()
        };

        // Reference core energy `E_ref` on `core_mask`: subtracting `E_ref` gives exact normal-ordered `H_N`!
        let mut h1_diag = vec![0.0; n_so];
        // For each SO `p`, its DF eigenvalue `eps_p` ALREADY includes the open-core `2p^6` Hartree-Fock
        // potential `sum_{c in open_core} <p c | v | p c>_A`. Subtracting that from `h1_bare` gives the
        // exact one-body operator `h1_bare(p) = eps_p - sum_{c in open_core} <p c | v | p c>_A` whose
        // full `H = sum h1_bare + V` matches DF eigenvalues `eps_p` identically!
        let open_core_so_ids: Vec<usize> = (0..n_so).filter(|&i| sos[i].is_open_core).collect();
        for p in 0..n_so {
            let mut v_hf = 0.0;
            for &c in &open_core_so_ids {
                v_hf += v_so(p, c, p, c) - v_so(p, c, c, p);
            }
            h1_diag[p] = sos[p].energy - v_hf;
        }
        let slater_h = |d1: u64, d2: u64| -> f64 {
            let diff = d1 ^ d2;
            let n_diff = diff.count_ones();
            if n_diff == 0 {
                let occ: Vec<usize> = (0..n_so).filter(|&i| (d1 >> i) & 1 != 0).collect();
                let mut e = 0.0;
                for (ii, &p) in occ.iter().enumerate() {
                    e += h1_diag[p];
                    for &q in occ.iter().skip(ii + 1) {
                        e += v_so(p, q, p, q) - v_so(p, q, q, p);
                    }
                }
                e
            } else if n_diff == 2 {
                // Single excitation: one bit in d1 not in d2 (`p`), one bit in d2 not in d1 (`q`)
                let p = (d1 & !d2).trailing_zeros() as usize;
                let q = (d2 & !d1).trailing_zeros() as usize;
                let (s1, m1) = annihilate(d2, q).unwrap();
                let (s2, m2) = create(m1, p).unwrap();
                assert_eq!(m2, d1);
                let mut val = 0.0;
                for r in 0..n_so {
                    if (m1 >> r) & 1 != 0 {
                        val += v_so(p, r, q, r) - v_so(p, r, r, q);
                    }
                }
                // `h1_diag` is diagonal in DF eigenbasis (`<p | h1 | q> = 0` for `p != q`, except
                // subtracting the open-core HF potential cancels `sum_{c in open_core} <p c|v|q c>_A`
                // ONLY if `p, q` had zero off-diagonal Fock; subtract off-diagonal `v_hf(p, q)` too!)
                let mut v_hf_pq = 0.0;
                for &c in &open_core_so_ids {
                    v_hf_pq += v_so(p, c, q, c) - v_so(p, c, c, q);
                }
                s1 * s2 * (val - v_hf_pq)
            } else if n_diff == 4 {
                let p_bits = d1 & !d2;
                let q_bits = d2 & !d1;
                let p1 = p_bits.trailing_zeros() as usize;
                let p2 = (p_bits & !(1u64 << p1)).trailing_zeros() as usize;
                let q1 = q_bits.trailing_zeros() as usize;
                let q2 = (q_bits & !(1u64 << q1)).trailing_zeros() as usize;
                let (s1, m1) = annihilate(d2, q1).unwrap();
                let (s2, m2) = annihilate(m1, q2).unwrap();
                let (s3, m3) = create(m2, p2).unwrap();
                let (s4, m4) = create(m3, p1).unwrap();
                assert_eq!(m4, d1);
                s1 * s2 * s3 * s4 * (v_so(p1, p2, q1, q2) - v_so(p1, p2, q2, q1))
            } else {
                0.0
            }
        };
        let e_core_ref = slater_h(core_mask, core_mask);

        // Build literal determinant expansions for ALL `J = 1, M = 0` CSFs (`2v` + `3p1h`)
        type DetVec = BTreeMap<u64, f64>;
        let pair = |a: usize, b: usize, j: f64, m: f64| -> DetVec {
            let (oa, ob) = (&ci.orbs[a], &ci.orbs[b]);
            let ca = eng.cs.virt_by_kap[&oa.kappa][oa.ord];
            let cb = eng.cs.virt_by_kap[&ob.kappa][ob.ord];
            let eta = if a == b { std::f64::consts::FRAC_1_SQRT_2 } else { 1.0 };
            let mut state = DetVec::new();
            let ja2 = (2.0 * oa.j) as i32;
            for ma2 in (-ja2..=ja2).step_by(2) {
                let ma = f64::from(ma2) / 2.0;
                let mb = m - ma;
                if mb.abs() > ob.j {
                    continue;
                }
                let cg = clebsch_gordan(oa.j, ma, ob.j, mb, j, m);
                let (s1, m1) = create(core_mask, find_so(cb, mb)).unwrap();
                if let Some((s2, d)) = create(m1, find_so(ca, ma)) {
                    *state.entry(d).or_default() += eta * cg * s1 * s2;
                }
            }
            state
        };
        let apply_ph = |base: &DetVec, q: &OpenCore3p1hCsf, m: f64| -> DetVec {
            let op = &ci.orbs[q.p_ci_idx];
            let oc = &eng.cs.orbs[q.core_cs_idx];
            let cp = eng.cs.virt_by_kap[&op.kappa][op.ord];
            let mut out = DetVec::new();
            let jc2 = (2.0 * oc.j) as i32;
            for mc2 in (-jc2..=jc2).step_by(2) {
                let mc = f64::from(mc2) / 2.0;
                let mp = mc + m;
                if mp.abs() > op.j {
                    continue;
                }
                let coef = clebsch_gordan(op.j, mp, oc.j, -mc, 1.0, m) * phase_f(oc.j - mc);
                let c = find_so(q.core_cs_idx, mc);
                let p = find_so(cp, mp);
                for (&det, &amp) in base {
                    if let Some((s1, m1)) = annihilate(det, c) {
                        if let Some((s2, d)) = create(m1, p) {
                            *out.entry(d).or_default() += amp * coef * s1 * s2;
                        }
                    }
                }
            }
            out
        };
        let det_pairs: BTreeMap<_, _> =
            spectators.iter().map(|&v| (v, pair(v, v, 0.0, 0.0))).collect();
        let det_csfs: Vec<_> = csfs_2v
            .iter()
            .map(|&(a, b)| pair(a, b, 1.0, 0.0))
            .chain(csfs_3p1h.iter().map(|q| apply_ph(&det_pairs[&q.spec_pair_orb_id], q, 0.0)))
            .collect();

        // Direct products with distinct occupations must form an orthonormal basis.
        for (i, bra) in det_csfs.iter().enumerate() {
            for (j, ket) in det_csfs.iter().enumerate().skip(i) {
                let overlap: f64 =
                    bra.iter().map(|(d, amp)| amp * ket.get(d).unwrap_or(&0.0)).sum();
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!((overlap - expected).abs() < 1.0e-13);
            }
        }

        // Verify ALL `n_tot x n_tot` Hamiltonian matrix elements (`2v-2v`, `2v-3p1h`, `3p1h-3p1h`)!
        let mut max_2v2v = 0.0_f64;
        let mut max_2v3p = 0.0_f64;
        let mut max_3p3p = 0.0_f64;
        let n_2v = csfs_2v.len();
        // Count nonzero Slater–Condon contractions so dropping a class of test CSFs fails.
        let (mut hops, mut single_cross, mut double_cross, mut cross_holes) = (0, 0, 0, 0);
        for i in 0..n_tot {
            for j in i..n_tot {
                let mut h_bit = 0.0;
                for (&d1, &c1) in &det_csfs[i] {
                    for (&d2, &c2) in &det_csfs[j] {
                        let me = slater_h(d1, d2) - if d1 == d2 { e_core_ref } else { 0.0 };
                        h_bit += c1 * c2 * me;
                    }
                }
                let err = (h_sph[(i, j)] - h_bit).abs();
                assert!(err.is_finite());
                if i < n_2v && j < n_2v {
                    max_2v2v = max_2v2v.max(err);
                } else if i < n_2v && j >= n_2v {
                    if err > 1.0e-10 {
                        eprintln!(
                            "  MISMATCH 2v-3p1h ({i},{j}) 2v={:?} 3p1h={:?}: sph={:+.12e} bit={:+.12e}",
                            csfs_2v[i], csfs_3p1h[j - n_2v], h_sph[(i, j)], h_bit
                        );
                    }
                    max_2v3p = max_2v3p.max(err);
                } else {
                    if err > 1.0e-10 {
                        eprintln!(
                            "  MISMATCH 3p1h-3p1h ({i},{j}) {:?} vs {:?}: sph={:+.12e} bit={:+.12e}",
                            csfs_3p1h[i - n_2v], csfs_3p1h[j - n_2v], h_sph[(i, j)], h_bit
                        );
                    }
                    let left = &csfs_3p1h[i - n_2v];
                    let right = &csfs_3p1h[j - n_2v];
                    if h_bit.abs() > 1.0e-10 && left.spec_pair_orb_id != right.spec_pair_orb_id {
                        let n_cross = usize::from(left.p_ci_idx == right.spec_pair_orb_id)
                            + usize::from(right.p_ci_idx == left.spec_pair_orb_id);
                        if (n_cross == 1 && single_cross == 0)
                            || (n_cross == 2 && double_cross == 0)
                        {
                            eprintln!(
                                "Mg crossed A33 ({i},{j}), shared labels={n_cross}: determinant={h_bit:+.9e} Ha, error={err:.2e}"
                            );
                        }
                        match n_cross {
                            0 if left.p_ci_idx == right.p_ci_idx => hops += 1,
                            1 => single_cross += 1,
                            2 => double_cross += 1,
                            _ => {}
                        }
                        if n_cross != 0 && left.core_cs_idx != right.core_cs_idx {
                            cross_holes += 1;
                        }
                    }
                    max_3p3p = max_3p3p.max(err);
                }
            }
        }

        assert!(hops > 0 && single_cross > 0 && double_cross > 0 && cross_holes > 0,
            "hops={hops}, single_cross={single_cross}, double_cross={double_cross}, cross_holes={cross_holes}");

        // Backward elements annihilate a pair of excitations. Only exact double
        // substitutions contribute between these determinants. Summing their three
        // magnetic components checks the convention independently of the 6j reduction.
        let overlap_v = |bra: &DetVec, ket: &DetVec| -> f64 {
            let mut sum = 0.0;
            for (&d1, &amp1) in bra {
                for (&d2, &amp2) in ket {
                    if (d1 ^ d2).count_ones() == 4 {
                        sum += amp1 * amp2 * slater_h(d1, d2);
                    }
                }
            }
            sum
        };
        let mut max_b23 = 0.0_f64;
        let mut max_b33 = 0.0_f64;
        for (j, q) in csfs_3p1h.iter().enumerate() {
            let base = &det_pairs[&q.spec_pair_orb_id];
            for (i, &(a, b)) in csfs_2v.iter().enumerate() {
                let mut b_bit = 0.0;
                for m in [-1.0, 0.0, 1.0] {
                    let excited = apply_ph(&pair(a, b, 1.0, m), q, -m);
                    b_bit += phase_f(m) * overlap_v(base, &excited) / 3.0;
                }
                let err = (b_bit - b_sph[(i, n_2v + j)]).abs();
                assert!(err.is_finite());
                if err > 1.0e-11 {
                    eprintln!(
                        "B23 ({a},{b}) {q:?}: bit={b_bit:.12e}, sph={:.12e}",
                        b_sph[(i, n_2v + j)]
                    );
                }
                max_b23 = max_b23.max(err);
            }
            for (i, r) in csfs_3p1h.iter().enumerate().take(j + 1) {
                let mut b_bit = 0.0;
                for m in [-1.0, 0.0, 1.0] {
                    let excited = apply_ph(&apply_ph(base, q, -m), r, m);
                    b_bit +=
                        phase_f(m) * overlap_v(&det_pairs[&r.spec_pair_orb_id], &excited) / 3.0;
                }
                let err = (b_bit - b_sph[(n_2v + i, n_2v + j)]).abs();
                assert!(err.is_finite());
                max_b33 = max_b33.max(err);
            }
        }
        for i in 0..n_2v {
            for j in 0..n_2v {
                assert_eq!(b_sph[(i, j)], 0.0);
            }
        }

        // Test each initial 0+ CSF separately, then the physical superposition. A
        // pure (3p3/2,4p3/2) pair isolates the exchange E1 path with C_vv = 0.
        let mut max_d_2v = 0.0_f64;
        let mut max_d_3p = 0.0_f64;
        let mut exchange_only = 0;
        for src in 0..=s0.csfs.len() {
            let mut psi = s0.eigvecs.col(0).to_owned();
            if src < s0.csfs.len() {
                psi = Col::<f64>::zeros(s0.csfs.len());
                psi[src] = 1.0;
            }
            let d_sph = build_extended_1o_dipole_vec_4c(
                &df, &rpa_bare, &ci, &spinors, &csfs_2v, &csfs_3p1h, &s0.csfs, &psi, &d1_bare,
            );
            let mut det_1s0 = DetVec::new();
            for (idx, &(a, b)) in s0.csfs.iter().enumerate() {
                if psi[idx] != 0.0 {
                    for (d, amp) in pair(a, b, 0.0, 0.0) {
                        *det_1s0.entry(d).or_default() += psi[idx] * amp;
                    }
                }
            }
            for (i, state) in det_csfs.iter().enumerate() {
                let mut d0_bit = 0.0;
                for (&d1, &c1) in state {
                    for (&d2, &c2) in &det_1s0 {
                        if (d1 ^ d2).count_ones() == 2 {
                            let p = (d1 & !d2).trailing_zeros() as usize;
                            let q = (d2 & !d1).trailing_zeros() as usize;
                            let (s1, m1) = annihilate(d2, q).unwrap();
                            let (s2, m2) = create(m1, p).unwrap();
                            assert_eq!(m2, d1);
                            d0_bit += c1 * c2 * s1 * s2 * d0_so(p, q);
                        }
                    }
                }
                let d_red_bit = 3.0_f64.sqrt() * d0_bit;
                let err = (d_sph[i] - d_red_bit).abs();
                assert!(err.is_finite());
                if i < n_2v {
                    max_d_2v = max_d_2v.max(err);
                } else {
                    if err > 1.0e-11 {
                        eprintln!(
                            "E1 src={src} Q={:?}: reduced={:.12e} bit={d_red_bit:.12e}",
                            csfs_3p1h[i - n_2v],
                            d_sph[i]
                        );
                    }
                    max_d_3p = max_d_3p.max(err);
                    if let Some(&(a, b)) = s0.csfs.get(src) {
                        if a != b && ci.orbs[a].kappa == -2 && d_red_bit.abs() > 1.0e-10 {
                            exchange_only += 1;
                        }
                    }
                }
            }
        }
        assert!(exchange_only > 0, "missing p3/2 exchange E1 test case");

        eprintln!(
            "[24Mg 2s,2p correlated spectator oracle, {n_tot} CSFs; hops={hops}, single_cross={single_cross}, double_cross={double_cross}, cross_holes={cross_holes}; B23={max_b23:.2e}, B33={max_b33:.2e}] max_2v2v={max_2v2v:.2e} max_2v3p={max_2v3p:.2e} max_3p3p={max_3p3p:.2e} | max_d_2v={max_d_2v:.2e} max_d_3p={max_d_3p:.2e}"
        );
        assert!(
            max_b23 < 1.0e-11 && max_b33 < 1.0e-11,
            "backward couplings: B23={max_b23:.2e}, B33={max_b33:.2e}"
        );
        assert!(max_2v2v < 1.0e-11, "2v-2v mismatch: {max_2v2v:.2e}");
        assert!(max_2v3p < 1.0e-11, "2v-3p1h mismatch: {max_2v3p:.2e}");
        assert!(max_3p3p < 1.0e-11, "3p1h-3p1h mismatch: {max_3p3p:.2e}");
        assert!(max_d_2v < 1.0e-11, "E1 2v mismatch: {max_d_2v:.2e}");
        assert!(max_d_3p < 1.0e-11, "E1 3p1h mismatch: {max_d_3p:.2e}");
    }

    #[test]
    fn mr_rpa_matches_exact_4c_tdhf_rpa_on_closed_core_mg() {
        // Exact closed-core RPA oracle on `24Mg^{2+}` (`1s^2 2s^2 2p^6`):
        // proves `v_ph_j`, `b_ph_j`, and `solve_mr_rpa_system` reproduce `Rpa4cSolution`
        // static (`omega = 0`) AND dynamic (`omega = 0.25 Ha`) core polarizability to `< 1e-11`!
        let mut dcfg = DcbConfig::coulomb_only(12, Some(24), 2);
        dcfg.r_max = 22.0;
        dcfg.n_spans = 24;
        dcfg.order_k = 7;
        dcfg.n_gauss = 9;
        dcfg.l_max = 2;
        let df = DiracFockAtom::solve(dcfg);

        // Keep ALL positive-energy virtuals per kappa so the particle-hole space is complete!
        let max_n_virt = df
            .spectrum
            .iter()
            .map(|(&k, spec)| spec.len() - *df.n_core_by_kappa.get(&k).unwrap_or(&0))
            .max()
            .unwrap();
        let scfg = SigmaInfConfig {
            l_max: 2,
            n_virt_per_kappa: max_n_virt,
            n_omega: 6,
            include_screening: false,
            include_hole_particle: false,
            include_exchange_screening: false,
            extrapolate_l_max: false,
            core_min_energy_au: None,
            kernel_rank_tol: 1.0e-14,
            ..SigmaInfConfig::default()
        };
        let eng = SigmaInfEngine::build(&df, scfg);
        let ci_cfg = DivalentCiConfig {
            l_ci: 2,
            n_orb_per_kappa: max_n_virt,
            include_sigma1: false,
            include_sigma2: false,
            include_sigma2_exchange: false,
            include_sigma2_hh: false,
            include_l_extrap_sigma1: false,
            ..DivalentCiConfig::default()
        };
        let ci = DivalentCiSpace::build(&df, &eng, None, ci_cfg);
        let spinors = ci.brueckner_spinors(&df);

        let all_core_shells = vec![(1, 0), (2, 0), (2, 1)];
        let ws = OpenCoreWorkspace::build(&df, &eng, &ci, &all_core_shells, None).unwrap();

        // Enumerate ALL `1^-` core-to-virtual particle-hole pairs `(p, c)` (including `3s`)
        let mut ph_pairs: Vec<(usize, usize, usize)> = Vec::new();
        for &cid in &ws.open_core_cs_ids {
            let oc = &eng.cs.orbs[cid];
            let df_idx = ws.open_core_df_map[&cid];
            for op in &ci.orbs {
                if (oc.l + op.l) % 2 == 1
                    && (oc.j - op.j).abs() <= 1.0 + 1.0e-9
                    && oc.j + op.j >= 1.0 - 1.0e-9
                {
                    ph_pairs.push((op.id, cid, df_idx));
                }
            }
        }
        let n_ph = ph_pairs.len();
        let mut a_mat = Mat::<f64>::zeros(n_ph, n_ph);
        let mut b_mat = Mat::<f64>::zeros(n_ph, n_ph);
        let mut d_vec = Col::<f64>::zeros(n_ph);
        for i in 0..n_ph {
            let (p1, c1, df1) = ph_pairs[i];
            d_vec[i] = df.reduced_e1_df(&spinors[p1], &df.core_orbitals[df1]);
            for j in i..n_ph {
                let (p2, c2, _) = ph_pairs[j];
                let mut av = ws.ocf.v_ph_j(&eng, &ci, p1, c1, p2, c2, 1);
                if i == j {
                    av += ci.orbs[p1].energy_au - eng.cs.orbs[c1].energy_au;
                }
                let bv = ws.ocf.b_ph_j(&eng, &ci, p1, c1, p2, c2, 1);
                a_mat[(i, j)] = av;
                a_mat[(j, i)] = av;
                b_mat[(i, j)] = bv;
                b_mat[(j, i)] = bv;
            }
        }

        let rpa_eig = solve_mr_rpa_system(&a_mat, &b_mat);
        let d_eig = crate::linalg::matvec_tr(&rpa_eig.x_plus_y, &d_vec);
        let apb = crate::linalg::symmetrize(&(&a_mat + &b_mat));
        let amb = crate::linalg::symmetrize(&(&a_mat - &b_mat));
        let inv_amb_id = crate::linalg::lu_solve_mat(&amb, &Mat::<f64>::identity(n_ph, n_ph))
            .expect("invert A-B");

        let rpa_ws = crate::dcb::rpa4c::Rpa4cWorkspace::new(&df, 1);
        for &(is_imag, freq) in &[
            (false, 0.0_f64),
            (false, 0.25_f64),
            (false, 0.50_f64),
            (true, 0.25_f64),
            (true, 0.50_f64),
            (true, 1.00_f64),
        ] {
            let w2 = if is_imag { -(freq * freq) } else { freq * freq };
            let alpha_mr: f64 = rpa_eig
                .omega_au
                .iter()
                .enumerate()
                .map(|(k, &wk)| (2.0 / 3.0) * wk * d_eig[k] * d_eig[k] / (wk * wk - w2))
                .sum();
            // Exact TDHF-RPA linear-response identity: `(2/3) d^T [(A+B) - w^2 (A-B)^{-1}]^{-1} d`
            let eff_mat = &apb - Scale(w2) * &inv_amb_id;
            let x_eff = crate::linalg::lu_solve_vec(&eff_mat, &d_vec).unwrap();
            let alpha_exact = (2.0 / 3.0) * crate::linalg::dot(d_vec.as_ref(), x_eff.as_ref());
            let exact_err = (alpha_mr - alpha_exact).abs() / alpha_exact.abs();
            assert!(
                exact_err < 1.0e-12,
                "MR-RPA linear-response identity mismatch at is_imag={is_imag} freq={freq}: {alpha_mr:.15} vs {alpha_exact:.15} (rel={exact_err:.2e})"
            );

            let rpa_sol = if is_imag {
                rpa_ws.solve_imag(freq, None)
            } else {
                Rpa4cSolution::solve(&df, 1, freq)
            };
            assert!(
                rpa_sol.converged,
                "4c TDHF-RPA did not converge at is_imag={is_imag} freq={freq}"
            );
            let alpha_tdhf = rpa_sol.alpha_core_au;
            let rel_err = (alpha_mr - alpha_tdhf).abs() / alpha_exact.abs();
            let tag = if is_imag { format!("i*{freq:.2}") } else { format!("{freq:.2}") };
            eprintln!(
                "[24Mg2+ MR-RPA vs 4c TDHF-RPA w={tag}] MR-RPA={alpha_mr:.12} TDHF={alpha_tdhf:.12} rel_err={rel_err:.2e}"
            );
            assert!(
                rel_err < 1.0e-7,
                "MR-RPA vs 4c TDHF-RPA mismatch at w={tag}: {alpha_mr:.12} vs {alpha_tdhf:.12} (rel={rel_err:.2e})"
            );
        }

        // Also check BOTH the frequency-even `d_+` and frequency-odd `d_-` dressed dipole operators
        // against the exact full-matrix `(A, B)` core response at real `w = 0.50` on core->virtual
        // transition `ph_pairs[0] = (p1, c1)`:
        //   u_+ = -[(A+B) - w^2 (A-B)^{-1}]^{-1} d,   v = w (A-B)^{-1} u_+
        //   d_+ = d + ((A - D) + B) u_+,              d_- = ((A - D) - B) v
        let freq_chk = 0.50_f64;
        let w2_chk = freq_chk * freq_chk;
        let eff_chk = &apb - Scale(w2_chk) * &inv_amb_id;
        let u_plus_mat = Scale(-1.0) * crate::linalg::lu_solve_vec(&eff_chk, &d_vec).unwrap();
        let v_mat = Scale(freq_chk) * crate::linalg::lu_solve_vec(&amb, &u_plus_mat).unwrap();
        let rpa_chk_w = Rpa4cSolution::solve(&df, 1, freq_chk);

        // 1. Exact core->virtual check against full `(A, B)` matrices for `ph_pairs`
        for idx_chk in [0usize, n_ph / 2, n_ph - 1] {
            let (p1, c1, df1) = ph_pairs[idx_chk];
            let vp_sp = &spinors[p1];
            let vc_sp = &df.core_orbitals[df1];
            let ((ep, eq), (op, oq)) =
                rpa_chk_w.apply_to_spinor_even_odd(&df, vp_sp.l, vp_sp.j, vc_sp);
            let mut d_even_4c = 0.0;
            let mut d_odd_4c = 0.0;
            for iq in 0..df.grid.n_quad() {
                d_even_4c += df.grid.w[iq] * (vp_sp.p[iq] * ep[iq] + vp_sp.q[iq] * eq[iq]);
                d_odd_4c += df.grid.w[iq] * (vp_sp.p[iq] * op[iq] + vp_sp.q[iq] * oq[iq]);
            }
            let de_i = ci.orbs[p1].energy_au - eng.cs.orbs[c1].energy_au;
            let mut d_even_mat = d_vec[idx_chk];
            let mut d_odd_mat = 0.0;
            for j in 0..n_ph {
                let va = a_mat[(idx_chk, j)] - if idx_chk == j { de_i } else { 0.0 };
                let vb = b_mat[(idx_chk, j)];
                d_even_mat += (va + vb) * u_plus_mat[j];
                d_odd_mat += (va - vb) * v_mat[j];
            }
            eprintln!(
                "[24Mg2+ ph[{idx_chk}] d_RPA(w=0.50)] d_+ 4c={d_even_4c:.12} mat={d_even_mat:.12} | d_- 4c={d_odd_4c:.12} mat={d_odd_mat:.12}"
            );
            assert!(
                (d_even_4c - d_even_mat).abs() < 1.0e-7,
                "d_+ mismatch vs full-matrix oracle at ph[{idx_chk}]: {d_even_4c} vs {d_even_mat}"
            );
            assert!(
                (d_odd_4c - d_odd_mat).abs() < 1.0e-7,
                "d_- mismatch vs full-matrix oracle at ph[{idx_chk}]: {d_odd_4c} vs {d_odd_mat}"
            );
        }

        // 2. Check exact Hermiticity of `d_+` and anti-Hermiticity of `d_-` on valence `3p1/2-3s1/2`
        let vs_id = ci.target_orbital(-1).unwrap().id;
        let vp_id = ci.target_orbital(1).unwrap().id;
        let vs_sp = &spinors[vs_id];
        let vp_sp = &spinors[vp_id];
        let ((ep, eq), (op, oq)) = rpa_chk_w.apply_to_spinor_even_odd(&df, vp_sp.l, vp_sp.j, vs_sp);
        let ((ep2, eq2), (op2, oq2)) =
            rpa_chk_w.apply_to_spinor_even_odd(&df, vs_sp.l, vs_sp.j, vp_sp);
        let (mut d_e1, mut d_o1, mut d_e2, mut d_o2) = (0.0, 0.0, 0.0, 0.0);
        for iq in 0..df.grid.n_quad() {
            d_e1 += df.grid.w[iq] * (vp_sp.p[iq] * ep[iq] + vp_sp.q[iq] * eq[iq]);
            d_o1 += df.grid.w[iq] * (vp_sp.p[iq] * op[iq] + vp_sp.q[iq] * oq[iq]);
            d_e2 += df.grid.w[iq] * (vs_sp.p[iq] * ep2[iq] + vs_sp.q[iq] * eq2[iq]);
            d_o2 += df.grid.w[iq] * (vs_sp.p[iq] * op2[iq] + vs_sp.q[iq] * oq2[iq]);
        }
        assert!(
            (d_e1 - d_e2).abs() < 1.0e-10,
            "d_+ Hermiticity failed for 3p1/2-3s1/2: {d_e1} vs {d_e2}"
        );
        assert!(
            (d_o1 + d_o2).abs() < 1.0e-10,
            "d_- anti-Hermiticity failed for 3p1/2-3s1/2: {d_o1} vs {d_o2}"
        );
    }

    #[test]
    fn open_core_4p1h_and_mr_rpa_b_match_literal_bitmask_fock_space_oracle() {
        // Exact zero-angular-reduction `u64`-bitmask Fock-space oracle on `24Mg` (`1s^2 2s^2 2p^6` + 2v):
        // Tests BOTH open `2p` (odd l_c) AND open `2s` (even l_c) on:
        //   1. `1^+` `2v-2v`, `2v-4p1h`, `4p1h-4p1h` Hamiltonian blocks
        //   2. `0^- -> 2v` and `0^- -> 4p1h` E1 reduced dipoles (all 3 contractions!)
        //   3. MR-RPA `B_{3p,3p}`, `B_{2v,3p}`, and `B_{2v,4p}` backward `2p2h` matrix elements!
        use crate::angular::{clebsch_gordan, wigner3j};

        let mut dcfg = DcbConfig::coulomb_only(12, Some(24), 2);
        dcfg.r_max = 22.0;
        dcfg.n_spans = 24;
        dcfg.order_k = 7;
        dcfg.n_gauss = 9;
        dcfg.l_max = 2;
        let df = DiracFockAtom::solve(dcfg);
        let scfg = SigmaInfConfig {
            l_max: 2,
            n_virt_per_kappa: 4,
            n_omega: 6,
            include_screening: false,
            include_hole_particle: false,
            include_exchange_screening: false,
            extrapolate_l_max: false,
            core_min_energy_au: None,
            ..SigmaInfConfig::default()
        };
        let eng = SigmaInfEngine::build(&df, scfg);
        let ci_cfg = DivalentCiConfig {
            l_ci: 2,
            n_orb_per_kappa: 3,
            include_sigma1: false,
            include_sigma2: false,
            include_sigma2_exchange: false,
            include_sigma2_hh: false,
            include_l_extrap_sigma1: false,
            ..DivalentCiConfig::default()
        };
        let ci = DivalentCiSpace::build(&df, &eng, None, ci_cfg);
        let spinors = ci.brueckner_spinors(&df);
        let p0 = ci.solve_sector(0, 1);
        let psi_3p0 = p0.eigvecs.col(0).to_owned();
        let s_id = ci.target_orbital(-1).unwrap().id;
        let p0_id = ci.target_orbital(1).unwrap().id;

        let nq = df.grid.n_quad();
        let rpa_bare = Rpa4cSolution {
            residual_gaunt: false,
            rank_l: 1,
            omega_au: 0.0,
            is_imag: false,
            alpha_core_au: 0.0,
            beta_core_au: 0.0,
            dv_dir: vec![0.0; nq],
            channels: Vec::new(),
            converged: true,
            iterations: 0,
            final_residual: 0.0,
        };
        let d1_bare = build_4c_dipole_matrix(&df, &rpa_bare, &spinors, None);

        for &(label, open_shell) in &[("2p", (2usize, 1usize)), ("2s", (2usize, 0usize))] {
            let open_shells = vec![open_shell];
            let ws = OpenCoreWorkspace::build(&df, &eng, &ci, &open_shells, None).unwrap();
            let (csfs_1o_2v, csfs_1o_3p1h, _h_1o, b_1o) =
                assemble_sector_1o_open_core_ab(&eng, &ci, &ws, &[s_id], None);
            let (csfs_1e_2v, csfs_1e_4p1h, h_1e, b_1e) =
                assemble_sector_1e_open_core_ab(&eng, &ci, &ws, None);
            let d_1e_sph = build_extended_1e_dipole_vec_4c(
                &df,
                &rpa_bare,
                &ci,
                &spinors,
                &csfs_1e_2v,
                &csfs_1e_4p1h,
                &p0.csfs,
                &psi_3p0,
                &d1_bare,
                s_id,
                p0_id,
            );

            // Build literal spin-orbital basis (`open_core` + all active valence SOs, <= 64 bits)
            #[derive(Clone, Copy)]
            struct So {
                cs_idx: usize,
                l: usize,
                j: f64,
                m: f64,
                energy: f64,
                is_open_core: bool,
            }
            let mut sos: Vec<So> = Vec::new();
            let mut core_mask: u64 = 0;
            for &cid in &ws.open_core_cs_ids {
                let o = &eng.cs.orbs[cid];
                let two_j = (2.0 * o.j).round() as i32;
                let mut m2 = -two_j;
                while m2 <= two_j {
                    core_mask |= 1u64 << sos.len();
                    sos.push(So {
                        cs_idx: cid,
                        l: o.l,
                        j: o.j,
                        m: 0.5 * (m2 as f64),
                        energy: o.energy_au,
                        is_open_core: true,
                    });
                    m2 += 2;
                }
            }
            for ov in &ci.orbs {
                let cid = eng.cs.virt_by_kap[&ov.kappa][ov.ord];
                let two_j = (2.0 * ov.j).round() as i32;
                let mut m2 = -two_j;
                while m2 <= two_j {
                    sos.push(So {
                        cs_idx: cid,
                        l: ov.l,
                        j: ov.j,
                        m: 0.5 * (m2 as f64),
                        energy: ov.energy_au,
                        is_open_core: false,
                    });
                    m2 += 2;
                }
            }
            let n_so = sos.len();
            assert!(n_so <= 64, "bitmask oracle needs <= 64 SOs, got {n_so}");

            let v_so = |i: usize, j: usize, a: usize, b: usize| -> f64 {
                let (si, sj, sa, sb) = (sos[i], sos[j], sos[a], sos[b]);
                if ((si.m + sj.m) - (sa.m + sb.m)).abs() > 1.0e-9 {
                    return 0.0;
                }
                let q = si.m - sa.m;
                let k_lo = si.l.abs_diff(sa.l).max(sj.l.abs_diff(sb.l));
                let k_hi = (si.l + sa.l).min(sj.l + sb.l).min(ci.k_coul_max);
                let mut acc = 0.0;
                for k in k_lo..=k_hi {
                    if !(si.l + sa.l + k).is_multiple_of(2) || !(sj.l + sb.l + k).is_multiple_of(2)
                    {
                        continue;
                    }
                    let (Some(bia), Some(bjb)) = (
                        eng.cs.b_factor(k, si.cs_idx, sa.cs_idx),
                        eng.cs.b_factor(k, sj.cs_idx, sb.cs_idx),
                    ) else {
                        continue;
                    };
                    let w1 = wigner3j(si.j, k as f64, sa.j, -si.m, q, sa.m);
                    let w2 = wigner3j(sj.j, k as f64, sb.j, -sj.m, -q, sb.m);
                    if w1 == 0.0 || w2 == 0.0 {
                        continue;
                    }
                    let ph = phase_f(si.j - si.m + sj.j - sj.m + q);
                    let dot: f64 = bia.iter().zip(bjb.iter()).map(|(&x, &y)| x * y).sum();
                    acc += ph * w1 * w2 * dot;
                }
                acc
            };
            let d0_so = |i: usize, j: usize| -> f64 {
                let (si, sj) = (sos[i], sos[j]);
                if (si.m - sj.m).abs() > 1.0e-9 || si.l.abs_diff(sj.l) != 1 {
                    return 0.0;
                }
                let sp_i = if si.is_open_core {
                    &df.core_orbitals[ws.open_core_df_map[&si.cs_idx]]
                } else {
                    let cid_val = ci
                        .orbs
                        .iter()
                        .position(|o| eng.cs.virt_by_kap[&o.kappa][o.ord] == si.cs_idx)
                        .unwrap();
                    &spinors[cid_val]
                };
                let sp_j = if sj.is_open_core {
                    &df.core_orbitals[ws.open_core_df_map[&sj.cs_idx]]
                } else {
                    let cid_val = ci
                        .orbs
                        .iter()
                        .position(|o| eng.cs.virt_by_kap[&o.kappa][o.ord] == sj.cs_idx)
                        .unwrap();
                    &spinors[cid_val]
                };
                let d_red = df.reduced_e1_df(sp_i, sp_j);
                phase_f(si.j - si.m) * wigner3j(si.j, 1.0, sj.j, -si.m, 0.0, sj.m) * d_red
            };

            let parity_below = |mask: u64, bit: usize| -> f64 {
                let below = mask & ((1u64 << bit) - 1);
                if below.count_ones().is_multiple_of(2) {
                    1.0
                } else {
                    -1.0
                }
            };
            let create = |mask: u64, bit: usize| -> Option<(f64, u64)> {
                if (mask >> bit) & 1 != 0 {
                    None
                } else {
                    Some((parity_below(mask, bit), mask | (1u64 << bit)))
                }
            };
            let annihilate = |mask: u64, bit: usize| -> Option<(f64, u64)> {
                if (mask >> bit) & 1 == 0 {
                    None
                } else {
                    Some((parity_below(mask, bit), mask & !(1u64 << bit)))
                }
            };
            let find_so = |cs_idx: usize, m: f64| -> usize {
                sos.iter().position(|s| s.cs_idx == cs_idx && (s.m - m).abs() < 1.0e-9).unwrap()
            };

            let open_core_so_ids: Vec<usize> = (0..n_so).filter(|&i| sos[i].is_open_core).collect();
            let mut h1_diag = vec![0.0; n_so];
            for p in 0..n_so {
                let mut v_hf = 0.0;
                for &c in &open_core_so_ids {
                    v_hf += v_so(p, c, p, c) - v_so(p, c, c, p);
                }
                h1_diag[p] = sos[p].energy - v_hf;
            }
            let slater_h = |d1: u64, d2: u64| -> f64 {
                let n_diff = (d1 ^ d2).count_ones();
                if n_diff == 0 {
                    let occ: Vec<usize> = (0..n_so).filter(|&i| (d1 >> i) & 1 != 0).collect();
                    let mut e = 0.0;
                    for (ii, &p) in occ.iter().enumerate() {
                        e += h1_diag[p];
                        for &q in occ.iter().skip(ii + 1) {
                            e += v_so(p, q, p, q) - v_so(p, q, q, p);
                        }
                    }
                    e
                } else if n_diff == 2 {
                    let p = (d1 & !d2).trailing_zeros() as usize;
                    let q = (d2 & !d1).trailing_zeros() as usize;
                    let (s1, m1) = annihilate(d2, q).unwrap();
                    let (s2, m2) = create(m1, p).unwrap();
                    assert_eq!(m2, d1);
                    let mut val = 0.0;
                    for r in 0..n_so {
                        if (m1 >> r) & 1 != 0 {
                            val += v_so(p, r, q, r) - v_so(p, r, r, q);
                        }
                    }
                    let mut v_hf_pq = 0.0;
                    for &c in &open_core_so_ids {
                        v_hf_pq += v_so(p, c, q, c) - v_so(p, c, c, q);
                    }
                    s1 * s2 * (val - v_hf_pq)
                } else if n_diff == 4 {
                    let p_bits = d1 & !d2;
                    let q_bits = d2 & !d1;
                    let p1 = p_bits.trailing_zeros() as usize;
                    let p2 = (p_bits & !(1u64 << p1)).trailing_zeros() as usize;
                    let q1 = q_bits.trailing_zeros() as usize;
                    let q2 = (q_bits & !(1u64 << q1)).trailing_zeros() as usize;
                    let (s1, m1) = annihilate(d2, q1).unwrap();
                    let (s2, m2) = annihilate(m1, q2).unwrap();
                    let (s3, m3) = create(m2, p2).unwrap();
                    let (s4, m4) = create(m3, p1).unwrap();
                    assert_eq!(m4, d1);
                    s1 * s2 * s3 * s4 * (v_so(p1, p2, q1, q2) - v_so(p1, p2, q2, q1))
                } else {
                    0.0
                }
            };
            let e_core_ref = slater_h(core_mask, core_mask);

            type DetVec = BTreeMap<u64, f64>;
            // Helper to apply `B^\dagger_{pc}(1, M)` to an arbitrary state `base: &DetVec`
            let apply_ph = |base: &DetVec, p_ci: usize, c_cs: usize, m_big: f64| -> DetVec {
                let op = &ci.orbs[p_ci];
                let oc = &eng.cs.orbs[c_cs];
                let cp = eng.cs.virt_by_kap[&op.kappa][op.ord];
                let mut out = DetVec::new();
                let two_jc = (2.0 * oc.j).round() as i32;
                let mut mc2 = -two_jc;
                while mc2 <= two_jc {
                    let mc = 0.5 * (mc2 as f64);
                    let mp = mc + m_big;
                    if mp.abs() <= op.j + 1.0e-9 {
                        let cg = clebsch_gordan(op.j, mp, oc.j, -mc, 1.0, m_big);
                        if cg.abs() > 1.0e-15 {
                            let ic = find_so(c_cs, mc);
                            let ip = find_so(cp, mp);
                            let ph = phase_f(oc.j - mc);
                            for (&d0, &c0) in base {
                                if let Some((s1, m1)) = annihilate(d0, ic) {
                                    if let Some((s2, m2)) = create(m1, ip) {
                                        *out.entry(m2).or_insert(0.0) += c0 * cg * ph * s1 * s2;
                                    }
                                }
                            }
                        }
                    }
                    mc2 += 2;
                }
                out
            };

            // Build `|(s, p_0)_{0^-}>`
            let s_cs = eng.cs.virt_by_kap[&-1][ci.orbs[s_id].ord];
            let p0_cs = eng.cs.virt_by_kap[&1][ci.orbs[p0_id].ord];
            let mut ref_sp0 = DetVec::new();
            for &ms in &[-0.5_f64, 0.5_f64] {
                let cg = clebsch_gordan(0.5, ms, 0.5, -ms, 0.0, 0.0);
                let is_ = find_so(s_cs, ms);
                let ip0 = find_so(p0_cs, -ms);
                let (s1, m1) = create(core_mask, ip0).unwrap();
                let (s2, m2) = create(m1, is_).unwrap();
                *ref_sp0.entry(m2).or_insert(0.0) += cg * s1 * s2;
            }

            // Build `1^+` (`M = 0`) determinant expansions for `2v` + `4p1h`
            let n_2v_1e = csfs_1e_2v.len();
            let n_tot_1e = n_2v_1e + csfs_1e_4p1h.len();
            let mut det_1e: Vec<DetVec> = Vec::with_capacity(n_tot_1e);
            for &(a, b) in &csfs_1e_2v {
                let oa = &ci.orbs[a];
                let ob = &ci.orbs[b];
                let ca = eng.cs.virt_by_kap[&oa.kappa][oa.ord];
                let cb = eng.cs.virt_by_kap[&ob.kappa][ob.ord];
                let eta = if a == b { std::f64::consts::FRAC_1_SQRT_2 } else { 1.0 };
                let mut state = DetVec::new();
                let two_ja = (2.0 * oa.j).round() as i32;
                let mut ma2 = -two_ja;
                while ma2 <= two_ja {
                    let ma = 0.5 * (ma2 as f64);
                    let mb = -ma;
                    if mb.abs() <= ob.j + 1.0e-9 {
                        let cg = clebsch_gordan(oa.j, ma, ob.j, mb, 1.0, 0.0);
                        if cg.abs() > 1.0e-15 {
                            let ib = find_so(cb, mb);
                            let ia = find_so(ca, ma);
                            if let Some((s1, m1)) = create(core_mask, ib) {
                                if let Some((s2, m2)) = create(m1, ia) {
                                    *state.entry(m2).or_insert(0.0) += eta * cg * s1 * s2;
                                }
                            }
                        }
                    }
                    ma2 += 2;
                }
                det_1e.push(state);
            }
            for csf in &csfs_1e_4p1h {
                det_1e.push(apply_ph(&ref_sp0, csf.p_ci_idx, csf.core_cs_idx, 0.0));
            }

            // 1. Verify ALL `1^+` `2v-2v`, `2v-4p1h`, `4p1h-4p1h` Hamiltonian elements
            let (mut max_2v2v, mut max_2v4p, mut max_4p4p) = (0.0_f64, 0.0_f64, 0.0_f64);
            for i in 0..n_tot_1e {
                for j in i..n_tot_1e {
                    let mut h_bit = 0.0;
                    for (&d1, &c1) in &det_1e[i] {
                        for (&d2, &c2) in &det_1e[j] {
                            let me = slater_h(d1, d2) - if d1 == d2 { e_core_ref } else { 0.0 };
                            h_bit += c1 * c2 * me;
                        }
                    }
                    let err = (h_1e[(i, j)] - h_bit).abs();
                    if i < n_2v_1e && j < n_2v_1e {
                        max_2v2v = max_2v2v.max(err);
                    } else if i < n_2v_1e {
                        if err > 1.0e-10 {
                            eprintln!(
                                "  [{label}] MISMATCH 2v-4p1h ({i},{j}) 2v={:?} 4p={:?}: sph={:+.12e} bit={:+.12e}",
                                csfs_1e_2v[i], csfs_1e_4p1h[j - n_2v_1e], h_1e[(i, j)], h_bit
                            );
                        }
                        max_2v4p = max_2v4p.max(err);
                    } else {
                        if err > 1.0e-10 {
                            eprintln!(
                                "  [{label}] MISMATCH 4p1h-4p1h ({i},{j}) {:?} vs {:?}: sph={:+.12e} bit={:+.12e}",
                                csfs_1e_4p1h[i - n_2v_1e], csfs_1e_4p1h[j - n_2v_1e], h_1e[(i, j)], h_bit
                            );
                        }
                        max_4p4p = max_4p4p.max(err);
                    }
                }
            }

            // 2. Verify ALL `0^- -> 2v` and `0^- -> 4p1h` E1 dipoles
            let mut det_3p0 = DetVec::new();
            for (idx, &(a, b)) in p0.csfs.iter().enumerate() {
                let coef = psi_3p0[idx];
                if coef.abs() < 1.0e-15 {
                    continue;
                }
                let oa = &ci.orbs[a];
                let ob = &ci.orbs[b];
                let ca = eng.cs.virt_by_kap[&oa.kappa][oa.ord];
                let cb = eng.cs.virt_by_kap[&ob.kappa][ob.ord];
                let two_ja = (2.0 * oa.j).round() as i32;
                let mut ma2 = -two_ja;
                while ma2 <= two_ja {
                    let ma = 0.5 * (ma2 as f64);
                    let mb = -ma;
                    let cg = clebsch_gordan(oa.j, ma, ob.j, mb, 0.0, 0.0);
                    if cg.abs() > 1.0e-15 {
                        let ib = find_so(cb, mb);
                        let ia = find_so(ca, ma);
                        if let Some((s1, m1)) = create(core_mask, ib) {
                            if let Some((s2, m2)) = create(m1, ia) {
                                *det_3p0.entry(m2).or_insert(0.0) += coef * cg * s1 * s2;
                            }
                        }
                    }
                    ma2 += 2;
                }
            }
            let (mut max_d_2v, mut max_d_4p) = (0.0_f64, 0.0_f64);
            for i in 0..n_tot_1e {
                let mut d0_bit = 0.0;
                for (&d1, &c1) in &det_1e[i] {
                    for (&d2, &c2) in &det_3p0 {
                        if (d1 ^ d2).count_ones() == 2 {
                            let p = (d1 & !d2).trailing_zeros() as usize;
                            let q = (d2 & !d1).trailing_zeros() as usize;
                            let (s1, m1) = annihilate(d2, q).unwrap();
                            let (s2, m2) = create(m1, p).unwrap();
                            assert_eq!(m2, d1);
                            d0_bit += c1 * c2 * s1 * s2 * d0_so(p, q);
                        }
                    }
                }
                let d_red_bit = 3.0_f64.sqrt() * d0_bit;
                let err = (d_1e_sph[i] - d_red_bit).abs();
                if i < n_2v_1e {
                    max_d_2v = max_d_2v.max(err);
                } else {
                    if err > 1.0e-10 {
                        eprintln!(
                            "  [{label}] MISMATCH E1 4p1h ({i}) {:?}: sph={:+.12e} bit={:+.12e}",
                            csfs_1e_4p1h[i - n_2v_1e],
                            d_1e_sph[i],
                            d_red_bit
                        );
                    }
                    max_d_4p = max_d_4p.max(err);
                }
            }

            // 3. Verify MR-RPA backward `2p2h` couplings `B_{3p,3p}`, `B_{2v,3p}`, `B_{2v,4p}`
            //    via exact identity `B_{ij} = <Psi_ref | V | sum_M (-1)^M O^\dagger_{i,1,M} O^\dagger_{j,1,-M} | Psi_ref>`!
            let build_2v_m = |a: usize, b: usize, m_big: f64| -> DetVec {
                let oa = &ci.orbs[a];
                let ob = &ci.orbs[b];
                let ca = eng.cs.virt_by_kap[&oa.kappa][oa.ord];
                let cb = eng.cs.virt_by_kap[&ob.kappa][ob.ord];
                let eta = if a == b { std::f64::consts::FRAC_1_SQRT_2 } else { 1.0 };
                let mut state = DetVec::new();
                let two_ja = (2.0 * oa.j).round() as i32;
                let mut ma2 = -two_ja;
                while ma2 <= two_ja {
                    let ma = 0.5 * (ma2 as f64);
                    let mb = m_big - ma;
                    if mb.abs() <= ob.j + 1.0e-9 {
                        let cg = clebsch_gordan(oa.j, ma, ob.j, mb, 1.0, m_big);
                        if cg.abs() > 1.0e-15 {
                            let ib = find_so(cb, mb);
                            let ia = find_so(ca, ma);
                            if let Some((s1, m1)) = create(core_mask, ib) {
                                if let Some((s2, m2)) = create(m1, ia) {
                                    *state.entry(m2).or_insert(0.0) += eta * cg * s1 * s2;
                                }
                            }
                        }
                    }
                    ma2 += 2;
                }
                state
            };
            let overlap_v = |bra: &DetVec, ket: &DetVec| -> f64 {
                let mut s = 0.0;
                for (&d1, &c1) in bra {
                    for (&d2, &c2) in ket {
                        if (d1 ^ d2).count_ones() == 4 {
                            s += c1 * c2 * slater_h(d1, d2);
                        }
                    }
                }
                s
            };
            // `|(s^2)_{0^+}>` reference
            let mut ref_s2 = DetVec::new();
            let (sg1, m_s1) = create(core_mask, find_so(s_cs, -0.5)).unwrap();
            let (sg2, s2_mask) = create(m_s1, find_so(s_cs, 0.5)).unwrap();
            ref_s2.insert(s2_mask, sg1 * sg2);

            let n_2v_1o = csfs_1o_2v.len();
            let mut max_b_3p3p = 0.0_f64;
            for (i, c1) in csfs_1o_3p1h.iter().enumerate() {
                for (j, c2) in csfs_1o_3p1h.iter().enumerate().skip(i) {
                    let mut b_bit = 0.0;
                    for &m in &[-1.0_f64, 0.0, 1.0] {
                        let s1 = apply_ph(&ref_s2, c2.p_ci_idx, c2.core_cs_idx, -m);
                        let s2 = apply_ph(&s1, c1.p_ci_idx, c1.core_cs_idx, m);
                        let sgn = if (m.round() as i32).rem_euclid(2) == 0 { 1.0 } else { -1.0 };
                        b_bit += sgn * overlap_v(&ref_s2, &s2);
                    }
                    let err = (b_1o[(n_2v_1o + i, n_2v_1o + j)] - (b_bit / 3.0)).abs();
                    if err > 1.0e-10 {
                        eprintln!(
                            "  [{label}] MISMATCH B_3p3p ({i},{j}) {:?} vs {:?}: sph={:+.12e} bit={:+.12e}",
                            c1, c2, b_1o[(n_2v_1o + i, n_2v_1o + j)], b_bit / 3.0
                        );
                    }
                    max_b_3p3p = max_b_3p3p.max(err);
                }
            }
            let mut max_b_2v3p = 0.0_f64;
            for (i, &(a, b)) in csfs_1o_2v.iter().enumerate() {
                for (j, c2) in csfs_1o_3p1h.iter().enumerate() {
                    let mut b_bit = 0.0;
                    for &m in &[-1.0_f64, 0.0, 1.0] {
                        let v2 = build_2v_m(a, b, m);
                        let s2 = apply_ph(&v2, c2.p_ci_idx, c2.core_cs_idx, -m);
                        let sgn = if (m.round() as i32).rem_euclid(2) == 0 { 1.0 } else { -1.0 };
                        b_bit += sgn * overlap_v(&ref_s2, &s2);
                    }
                    let err = (b_1o[(i, n_2v_1o + j)] - (b_bit / 3.0)).abs();
                    if err > 1.0e-10 {
                        eprintln!(
                            "  [{label}] MISMATCH B_2v3p ({i},{j}) 2v=({a},{b}) 3p={:?}: sph={:+.12e} bit={:+.12e}",
                            c2, b_1o[(i, n_2v_1o + j)], b_bit / 3.0
                        );
                    }
                    max_b_2v3p = max_b_2v3p.max(err);
                }
            }
            let mut max_b_2v4p = 0.0_f64;
            for (i, &(a, b)) in csfs_1e_2v.iter().enumerate() {
                for (j, c2) in csfs_1e_4p1h.iter().enumerate() {
                    let mut b_bit = 0.0;
                    for &m in &[-1.0_f64, 0.0, 1.0] {
                        let v2 = build_2v_m(a, b, m);
                        let s2 = apply_ph(&v2, c2.p_ci_idx, c2.core_cs_idx, -m);
                        let sgn = if (m.round() as i32).rem_euclid(2) == 0 { 1.0 } else { -1.0 };
                        b_bit += sgn * overlap_v(&ref_sp0, &s2);
                    }
                    let err = (b_1e[(i, n_2v_1e + j)] - (b_bit / 3.0)).abs();
                    if err > 1.0e-10 {
                        eprintln!(
                            "  [{label}] MISMATCH B_2v4p ({i},{j}) 2v=({a},{b}) 4p={:?}: sph={:+.12e} bit={:+.12e}",
                            c2, b_1e[(i, n_2v_1e + j)], b_bit / 3.0
                        );
                    }
                    max_b_2v4p = max_b_2v4p.max(err);
                }
            }

            eprintln!(
                "[24Mg open-{label} 4p1h+MR-RPA oracle] 2v2v={max_2v2v:.2e} 2v4p={max_2v4p:.2e} 4p4p={max_4p4p:.2e} | d2v={max_d_2v:.2e} d4p={max_d_4p:.2e} | B3p={max_b_3p3p:.2e} B2v3p={max_b_2v3p:.2e} B2v4p={max_b_2v4p:.2e}"
            );
            assert!(max_2v2v < 1.0e-11, "[{label}] 2v-2v mismatch: {max_2v2v:.2e}");
            assert!(max_2v4p < 1.0e-11, "[{label}] 2v-4p1h mismatch: {max_2v4p:.2e}");
            assert!(max_4p4p < 1.0e-11, "[{label}] 4p1h-4p1h mismatch: {max_4p4p:.2e}");
            assert!(max_d_2v < 1.0e-11, "[{label}] E1 2v mismatch: {max_d_2v:.2e}");
            assert!(max_d_4p < 1.0e-11, "[{label}] E1 4p1h mismatch: {max_d_4p:.2e}");
            assert!(max_b_3p3p < 1.0e-11, "[{label}] B_3p3p mismatch: {max_b_3p3p:.2e}");
            assert!(max_b_2v3p < 1.0e-11, "[{label}] B_2v3p mismatch: {max_b_2v3p:.2e}");
            assert!(max_b_2v4p < 1.0e-11, "[{label}] B_2v4p mismatch: {max_b_2v4p:.2e}");
        }
    }
}
