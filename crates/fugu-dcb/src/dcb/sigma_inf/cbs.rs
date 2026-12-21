//! Bare Goldstone `Sigma^(2)` high-`l` partial-wave tails and focal `CBS-EA-CCSD(T)` states.

use super::*;

/// Exact fast bare Goldstone `Sigma^(2)(v, E)` on a `CoulombSpace` restricted consistently
/// to BOTH `l_m <= l_cap` and `l_n <= l_cap` (used for `(l + 1/2)^{-4}` tail extrapolation
/// and focal `CBS-SDpT`).
pub fn bare_sigma2_diag_cs(cs: &CoulombSpace, v_idx: usize, energy_au: f64, l_cap: usize) -> f64 {
    let ov = &cs.orbs[v_idx];
    let jv = ov.j;
    let lv = ov.l;
    let inv_2jv1 = 1.0 / (2.0 * jv + 1.0);
    let max_l = cs.orbs.iter().map(|o| o.l).max().unwrap_or(0);
    let k_lim = (2 * l_cap).min(2 * max_l).min(cs.k_max);
    let virt_kaps: Vec<i32> =
        cs.virt_by_kap.keys().copied().filter(|&kap| l_from_kappa(kap) <= l_cap).collect();

    let sum_2p1h: f64 = cs
        .core_indices
        .par_iter()
        .map(|&a| {
            let oa = &cs.orbs[a];
            let mut acc = 0.0;
            for &kn in &virt_kaps {
                let vn = &cs.virt_by_kap[&kn];
                let ln = l_from_kappa(kn);
                let jn = j_from_kappa(kn);
                let nn = vn.len();
                for &km in &virt_kaps {
                    let vm = &cs.virt_by_kap[&km];
                    let lm = l_from_kappa(km);
                    let jm = j_from_kappa(km);
                    let nm = vm.len();
                    if !(lv + oa.l + ln + lm).is_multiple_of(2) {
                        continue;
                    }
                    let k_lo = lv.abs_diff(ln).max(oa.l.abs_diff(lm));
                    let k_hi = (lv + ln).min(oa.l + lm).min(k_lim);
                    if k_lo > k_hi {
                        continue;
                    }
                    let mut inv_den = Mat::<f64>::zeros(nn, nm);
                    for (in_, &n_id) in vn.iter().enumerate() {
                        let en = cs.orbs[n_id].energy_au;
                        for (im, &m_id) in vm.iter().enumerate() {
                            inv_den[(in_, im)] =
                                1.0 / (energy_au + oa.energy_au - en - cs.orbs[m_id].energy_au);
                        }
                    }
                    let mut x_by_k: Vec<(usize, Mat<f64>)> = Vec::new();
                    for k in k_lo..=k_hi {
                        if !(lv + ln + k).is_multiple_of(2) || !(oa.l + lm + k).is_multiple_of(2) {
                            continue;
                        }
                        let rk = cs.rank(k);
                        if rk == 0
                            || cs.b_factor(k, v_idx, vn[0]).is_none()
                            || cs.b_factor(k, a, vm[0]).is_none()
                        {
                            continue;
                        }
                        let mut b_vn = Mat::<f64>::zeros(rk, nn);
                        for (in_, &n_id) in vn.iter().enumerate() {
                            let bf = cs.b_factor(k, v_idx, n_id).unwrap();
                            for r in 0..rk {
                                b_vn[(r, in_)] = bf[r];
                            }
                        }
                        let mut b_am = Mat::<f64>::zeros(rk, nm);
                        for (im, &m_id) in vm.iter().enumerate() {
                            let bf = cs.b_factor(k, a, m_id).unwrap();
                            for r in 0..rk {
                                b_am[(r, im)] = bf[r];
                            }
                        }
                        let xk = crate::linalg::matmul_tr_a(&b_vn, &b_am);
                        let pref_d = inv_2jv1 / ((2 * k + 1) as f64);
                        let mut sd = 0.0;
                        for im in 0..nm {
                            let xk_c = crate::linalg::mat_col_as_slice(&xk, im);
                            let id_c = crate::linalg::mat_col_as_slice(&inv_den, im);
                            for in_ in 0..nn {
                                let v = xk_c[in_];
                                sd += v * v * id_c[in_];
                            }
                        }
                        acc += pref_d * sd;
                        x_by_k.push((k, xk));
                    }
                    let kp_lo = lv.abs_diff(lm).max(oa.l.abs_diff(ln));
                    let kp_hi = (lv + lm).min(oa.l + ln).min(k_lim);
                    if !x_by_k.is_empty() && kp_lo <= kp_hi {
                        for kp in kp_lo..=kp_hi {
                            if !(lv + lm + kp).is_multiple_of(2)
                                || !(oa.l + ln + kp).is_multiple_of(2)
                            {
                                continue;
                            }
                            let rkp = cs.rank(kp);
                            if rkp == 0
                                || cs.b_factor(kp, v_idx, vm[0]).is_none()
                                || cs.b_factor(kp, a, vn[0]).is_none()
                            {
                                continue;
                            }
                            let mut b_an = Mat::<f64>::zeros(rkp, nn);
                            for (in_, &n_id) in vn.iter().enumerate() {
                                let bf = cs.b_factor(kp, a, n_id).unwrap();
                                for r in 0..rkp {
                                    b_an[(r, in_)] = bf[r];
                                }
                            }
                            let mut b_vm = Mat::<f64>::zeros(rkp, nm);
                            for (im, &m_id) in vm.iter().enumerate() {
                                let bf = cs.b_factor(kp, v_idx, m_id).unwrap();
                                for r in 0..rkp {
                                    b_vm[(r, im)] = bf[r];
                                }
                            }
                            let ykp = crate::linalg::matmul_tr_a(&b_an, &b_vm);
                            let ph_kp = if kp.is_multiple_of(2) { 1.0 } else { -1.0 };
                            for (k, xk) in &x_by_k {
                                let w6 = wigner6j(jv, jn, *k as f64, oa.j, jm, kp as f64);
                                if w6.abs() < 1.0e-15 {
                                    continue;
                                }
                                let ph_k = if k.is_multiple_of(2) { 1.0 } else { -1.0 };
                                let mut se = 0.0;
                                for im in 0..nm {
                                    let xk_c = crate::linalg::mat_col_as_slice(xk, im);
                                    let ykp_c = crate::linalg::mat_col_as_slice(&ykp, im);
                                    let id_c = crate::linalg::mat_col_as_slice(&inv_den, im);
                                    for in_ in 0..nn {
                                        se += xk_c[in_] * ykp_c[in_] * id_c[in_];
                                    }
                                }
                                acc += inv_2jv1 * w6 * ph_k * ph_kp * se;
                            }
                        }
                    }
                }
            }
            acc
        })
        .sum();

    let sum_2h1p: f64 = cs
        .core_indices
        .iter()
        .map(|&a| {
            let oa = &cs.orbs[a];
            let mut acc = 0.0;
            for &b in &cs.core_indices {
                let ob = &cs.orbs[b];
                for &km in &virt_kaps {
                    let vm = &cs.virt_by_kap[&km];
                    let lm = l_from_kappa(km);
                    if !(lv + lm + oa.l + ob.l).is_multiple_of(2) {
                        continue;
                    }
                    for &m_id in vm {
                        let denom =
                            energy_au + cs.orbs[m_id].energy_au - oa.energy_au - ob.energy_au;
                        for k in 0..=k_lim {
                            let xk = cs.x_k(k, v_idx, m_id, b, a);
                            if xk == 0.0 {
                                continue;
                            }
                            let xt = cs.x_tilde_k(k, v_idx, m_id, b, a);
                            acc += inv_2jv1 * xk * xt / (((2 * k + 1) as f64) * denom);
                        }
                    }
                }
            }
            acc
        })
        .sum();

    sum_2p1h + sum_2h1p
}

/// Exact `(l + 1/2)^{-4}` high-`l` (`l > l_hi`) partial-wave cusp extrapolation on a `CoulombSpace`.
pub fn high_l_extrapolation_shift_cs(
    cs: &CoulombSpace,
    v_idx: usize,
    energy_au: f64,
    l_hi: usize,
) -> f64 {
    if l_hi < 4 {
        return 0.0;
    }
    let e_l = bare_sigma2_diag_cs(cs, v_idx, energy_au, l_hi);
    let e_lm1 = bare_sigma2_diag_cs(cs, v_idx, energy_au, l_hi - 1);
    let inc_l = e_l - e_lm1;
    let scale = (l_hi as f64 + 0.5).powi(4);
    let mut tail_ratio = 0.0;
    for l in (l_hi + 1)..=(l_hi + 50) {
        tail_ratio += scale / (l as f64 + 0.5).powi(4);
    }
    inc_l * tail_ratio
}

/// Exact `n_b x n_b` symmetric bare second-order MBPT(2) boundary-shell self-energy matrix
/// (`max(l_n, l_m) == l_shell`) on same-`kappa` orbitals `orb_ids` at energy `energy_au`.
pub fn bare_sigma2_shell_matrix_cs(
    cs: &CoulombSpace,
    orb_ids: &[usize],
    energy_au: f64,
    l_shell: usize,
) -> Mat<f64> {
    let n_b = orb_ids.len();
    if n_b == 0 {
        return Mat::<f64>::zeros(0, 0);
    }
    let ov0 = &cs.orbs[orb_ids[0]];
    let lv = ov0.l;
    let jv = ov0.j;
    let inv_2jv1 = 1.0 / (2.0 * jv + 1.0);
    let k_lim = cs.k_max;

    let virt_kaps: Vec<i32> =
        cs.virt_by_kap.keys().copied().filter(|&kap| l_from_kappa(kap) <= l_shell).collect();

    // 1. 2p1h shell `max(l_n, l_m) == l_shell` in parallel over core orbitals `a`
    let parts_2p1h: Vec<Mat<f64>> = cs
        .core_indices
        .par_iter()
        .map(|&a| {
            let oa = &cs.orbs[a];
            let mut acc = Mat::<f64>::zeros(n_b, n_b);
            for &kn in &virt_kaps {
                let vn = &cs.virt_by_kap[&kn];
                let ln = l_from_kappa(kn);
                let jn = j_from_kappa(kn);
                let nn = vn.len();
                for &km in &virt_kaps {
                    let lm = l_from_kappa(km);
                    if ln.max(lm) != l_shell {
                        continue;
                    }
                    if !(lv + oa.l + ln + lm).is_multiple_of(2) {
                        continue;
                    }
                    let vm = &cs.virt_by_kap[&km];
                    let jm = j_from_kappa(km);
                    let nm = vm.len();
                    let k_lo = lv.abs_diff(ln).max(oa.l.abs_diff(lm));
                    let k_hi = (lv + ln).min(oa.l + lm).min(k_lim);
                    if k_lo > k_hi {
                        continue;
                    }
                    let n_mn = nn * nm;
                    let mut inv_den = vec![0.0_f64; n_mn];
                    for (im, &m_id) in vm.iter().enumerate() {
                        let em = cs.orbs[m_id].energy_au;
                        let base = im * nn;
                        for (in_, &n_id) in vn.iter().enumerate() {
                            inv_den[base + in_] =
                                1.0 / (energy_au + oa.energy_au - cs.orbs[n_id].energy_au - em);
                        }
                    }

                    let mut xw_by_k: Vec<(usize, Mat<f64>)> = Vec::new();
                    for k in k_lo..=k_hi {
                        if !(lv + ln + k).is_multiple_of(2) || !(oa.l + lm + k).is_multiple_of(2) {
                            continue;
                        }
                        let rk = cs.rank(k);
                        if rk == 0
                            || cs.b_factor(k, orb_ids[0], vn[0]).is_none()
                            || cs.b_factor(k, a, vm[0]).is_none()
                        {
                            continue;
                        }
                        let mut b_am = Mat::<f64>::zeros(rk, nm);
                        for (im, &m_id) in vm.iter().enumerate() {
                            let bf = cs.b_factor(k, a, m_id).unwrap();
                            crate::linalg::mat_col_as_slice_mut(&mut b_am, im)
                                .copy_from_slice(&bf[..rk]);
                        }
                        let mut x_mat = Mat::<f64>::zeros(n_mn, n_b);
                        let mut x_w = Mat::<f64>::zeros(n_mn, n_b);
                        for (col_i, &v_id) in orb_ids.iter().enumerate() {
                            let mut b_vn = Mat::<f64>::zeros(rk, nn);
                            for (in_, &n_id) in vn.iter().enumerate() {
                                let bf = cs.b_factor(k, v_id, n_id).unwrap();
                                crate::linalg::mat_col_as_slice_mut(&mut b_vn, in_)
                                    .copy_from_slice(&bf[..rk]);
                            }
                            let xi = crate::linalg::matmul_tr_a(&b_vn, &b_am); // nn x nm
                            let x_sl = crate::linalg::mat_col_as_slice_mut(&mut x_mat, col_i);
                            let xw_sl = crate::linalg::mat_col_as_slice_mut(&mut x_w, col_i);
                            for im in 0..nm {
                                let xi_c = crate::linalg::mat_col_as_slice(&xi, im);
                                let base = im * nn;
                                for in_ in 0..nn {
                                    let val = xi_c[in_];
                                    x_sl[base + in_] = val;
                                    xw_sl[base + in_] = val * inv_den[base + in_];
                                }
                            }
                        }
                        let pref_d = inv_2jv1 / ((2 * k + 1) as f64);
                        crate::linalg::matmul_tr_a_add(&mut acc, pref_d, &x_w, &x_mat);
                        xw_by_k.push((k, x_w));
                    }

                    let kp_lo = lv.abs_diff(lm).max(oa.l.abs_diff(ln));
                    let kp_hi = (lv + lm).min(oa.l + ln).min(k_lim);
                    if !xw_by_k.is_empty() && kp_lo <= kp_hi {
                        for kp in kp_lo..=kp_hi {
                            if !(lv + lm + kp).is_multiple_of(2)
                                || !(oa.l + ln + kp).is_multiple_of(2)
                            {
                                continue;
                            }
                            let rkp = cs.rank(kp);
                            if rkp == 0
                                || cs.b_factor(kp, orb_ids[0], vm[0]).is_none()
                                || cs.b_factor(kp, a, vn[0]).is_none()
                            {
                                continue;
                            }
                            let mut b_an = Mat::<f64>::zeros(rkp, nn);
                            for (in_, &n_id) in vn.iter().enumerate() {
                                let bf = cs.b_factor(kp, a, n_id).unwrap();
                                crate::linalg::mat_col_as_slice_mut(&mut b_an, in_)
                                    .copy_from_slice(&bf[..rkp]);
                            }
                            let mut y_mat = Mat::<f64>::zeros(n_mn, n_b);
                            for (col_j, &w_id) in orb_ids.iter().enumerate() {
                                let mut b_wm = Mat::<f64>::zeros(rkp, nm);
                                for (im, &m_id) in vm.iter().enumerate() {
                                    let bf = cs.b_factor(kp, w_id, m_id).unwrap();
                                    crate::linalg::mat_col_as_slice_mut(&mut b_wm, im)
                                        .copy_from_slice(&bf[..rkp]);
                                }
                                let yj = crate::linalg::matmul_tr_a(&b_an, &b_wm); // nn x nm
                                let y_sl = crate::linalg::mat_col_as_slice_mut(&mut y_mat, col_j);
                                for im in 0..nm {
                                    let yj_c = crate::linalg::mat_col_as_slice(&yj, im);
                                    let base = im * nn;
                                    y_sl[base..base + nn].copy_from_slice(yj_c);
                                }
                            }
                            let ph_kp = if kp.is_multiple_of(2) { 1.0 } else { -1.0 };
                            for (k, x_w) in &xw_by_k {
                                let w6 = wigner6j(jv, jn, *k as f64, oa.j, jm, kp as f64);
                                if w6.abs() < 1.0e-15 {
                                    continue;
                                }
                                let ph_k = if k.is_multiple_of(2) { 1.0 } else { -1.0 };
                                crate::linalg::matmul_tr_a_add(
                                    &mut acc,
                                    inv_2jv1 * w6 * ph_k * ph_kp,
                                    x_w,
                                    &y_mat,
                                );
                            }
                        }
                    }
                }
            }
            acc
        })
        .collect();

    let mut total = Mat::<f64>::zeros(n_b, n_b);
    for p in parts_2p1h {
        total += &p;
    }

    // 2. 2h1p shell `l_m == l_shell`
    let hi_kaps: Vec<i32> =
        virt_kaps.iter().copied().filter(|&kap| l_from_kappa(kap) == l_shell).collect();
    for &a in &cs.core_indices {
        let oa = &cs.orbs[a];
        for &b in &cs.core_indices {
            let ob = &cs.orbs[b];
            for &km in &hi_kaps {
                if !(lv + l_shell + oa.l + ob.l).is_multiple_of(2) {
                    continue;
                }
                let vm = &cs.virt_by_kap[&km];
                for &m_id in vm {
                    let denom = energy_au + cs.orbs[m_id].energy_au - oa.energy_au - ob.energy_au;
                    for k in 0..=k_lim {
                        let pref = inv_2jv1 / (((2 * k + 1) as f64) * denom);
                        let mut xk_v = vec![0.0; n_b];
                        let mut xt_v = vec![0.0; n_b];
                        let mut any_nz = false;
                        for i in 0..n_b {
                            let xk = cs.x_k(k, orb_ids[i], m_id, b, a);
                            if xk != 0.0 {
                                xk_v[i] = xk;
                                any_nz = true;
                            }
                            xt_v[i] = cs.x_tilde_k(k, orb_ids[i], m_id, b, a);
                        }
                        if !any_nz {
                            continue;
                        }
                        for i in 0..n_b {
                            let xi = pref * xk_v[i];
                            if xi == 0.0 {
                                continue;
                            }
                            for j in 0..n_b {
                                total[(i, j)] += xi * xt_v[j];
                            }
                        }
                    }
                }
            }
        }
    }

    crate::linalg::symmetrize(&total)
}

/// Two-point Richardson `(l + 1/2)^{-4} + (l + 1/2)^{-6}` high-`l` (`l > l_hi`) partial-wave
/// self-energy matrix extrapolation on same-`kappa` orbitals `orb_ids` at energy `energy_au`.
///
/// Fits the monotonic `l^{-6}` subleading weight `w_6 in [0, 1]` from the consecutive shells
/// `l_hi - 1` and `l_hi`, eliminating `+5..20 cm^-1` over-extrapolation of pure `l^{-4}` tails
/// on collapsed `d` states and non-penetrating `f` states while guaranteeing positive-definite
/// scaling.
pub fn high_l_extrapolation_matrix_cs_2pt(
    cs: &CoulombSpace,
    orb_ids: &[usize],
    energy_au: f64,
    l_hi: usize,
) -> Mat<f64> {
    let n_b = orb_ids.len();
    if n_b == 0 || l_hi < 4 {
        return Mat::<f64>::zeros(n_b, n_b);
    }
    let m_hi = bare_sigma2_shell_matrix_cs(cs, orb_ids, energy_au, l_hi);
    let d_hi = m_hi[(0, 0)];
    let d_prev = bare_sigma2_shell_matrix_cs(cs, &[orb_ids[0]], energy_au, l_hi - 1)[(0, 0)];
    let x_hi = l_hi as f64 + 0.5;
    let x_prev = (l_hi - 1) as f64 + 0.5;
    let r4 = (x_hi / x_prev).powi(4);
    let r6 = (x_hi / x_prev).powi(6);
    let w6 = if d_hi.abs() > 1.0e-14 && d_prev * d_hi > 0.0 {
        let ratio = d_prev / d_hi;
        if ratio > r4 {
            ((ratio - r4) / (r6 - r4)).clamp(0.0, 1.0)
        } else {
            0.0
        }
    } else {
        0.0
    };
    let s4 = x_hi.powi(4);
    let s6 = x_hi.powi(6);
    let mut tail4 = 0.0;
    let mut tail6 = 0.0;
    for l in (l_hi + 1)..=(l_hi + 50) {
        let xl = l as f64 + 0.5;
        tail4 += s4 / xl.powi(4);
        tail6 += s6 / xl.powi(6);
    }
    let tail_ratio = (1.0 - w6) * tail4 + w6 * tail6;
    Scale(tail_ratio) * m_hi
}

/// Focal pure ab initio `CBS-SDpT` / `CBS-EA-CCSD(T)` valence state result.
#[derive(Debug, Clone, Serialize)]
pub struct CbsSdptState {
    pub n: usize,
    pub kappa: i32,
    pub l: usize,
    pub j: f64,
    pub e_dhf_au: f64,
    pub de_sd_au: f64,
    pub de_pt_au: f64,
    pub de_b33_au: f64,
    pub de_t4_proj_au: f64,
    pub de_t4_var_au: f64,
    pub de_t_blk_au: f64,
    pub de_cbs_tail_au: f64,
    pub e_final_au: f64,
    pub iterations: usize,
    pub final_residual: f64,
    pub converged: bool,
}

/// Solve pure ab initio focal nonlinear `CBS-EA-CCSD(T)` binding energies for arbitrary
/// `(kappa, val_order)` valence states in parallel, sharing one `CoulombSpace`, one full
/// nonlinear closed-core `CCSD` solve (`solve_ccsd_core`), and one `T4CoreCache`:
///   `E_CBS = E_DHF + (dE_CCSD + dE_pT + dE_B33 + dE_T4_proj + dE_T_blk)_{outer, l_cc}`
///          `+ [Sigma^(inf)(all-core, l_max) - Sigma^(inf)(outer, l_cc) + dE_extrap(l > l_max)]`
///
/// Includes all nonlinear $T_1^2, T_1 T_2, T_2^2, T_1 S_1, T_2 S_1, T_1 S_2, T_2 S_2$, and
/// 3-body $\bar{H}$ contractions via $e^{-T} H_N e^T$ (`solve_ccsd_valence`), perturbative 3rd-order
/// (`pT`) and spectator (`B33`) terms, and exact 4th-order valence (`T4_proj`) plus Pauli-blocked
/// (`T_blk`) triples. Zero empirical parameters.
pub fn solve_cbs_ccsdpt_states(
    df: &DiracFockAtom,
    states: &[(i32, usize)],
    l_cc: usize,
    n_virt_cc: usize,
    max_outer_shells: usize,
) -> BTreeMap<(i32, usize), CbsSdptState> {
    let l_full = df.cfg.l_max;
    let scfg_full = SigmaInfConfig {
        l_max: l_full,
        n_virt_per_kappa: 34.min(df.grid.n_spans * 2),
        n_omega: 16,
        core_min_energy_au: Some(-80.0),
        kernel_rank_tol: 1.0e-10,
        n_brueckner_orbs: n_virt_cc.min(18),
        extrapolate_l_max: false,
        ..SigmaInfConfig::default()
    };
    let eng_full = SigmaInfEngine::build(df, scfg_full);
    solve_cbs_ccsdpt_states_with_eng(df, &eng_full, states, l_cc, n_virt_cc, max_outer_shells)
}

/// Same as `solve_cbs_ccsdpt_states`, reusing a prebuilt full-core `SigmaInfEngine` (`eng_full`)
/// so callers (such as compact-box QDT Ritz extraction) avoid building the full `CoulombSpace`
/// and `SigmaInfEngine` twice!
pub fn solve_cbs_ccsdpt_states_with_eng(
    df: &DiracFockAtom,
    eng_full: &SigmaInfEngine,
    states: &[(i32, usize)],
    l_cc: usize,
    n_virt_cc: usize,
    max_outer_shells: usize,
) -> BTreeMap<(i32, usize), CbsSdptState> {
    let (_, _, _, map) = solve_cbs_ccsdpt_states_detailed(
        df,
        eng_full,
        states,
        l_cc,
        n_virt_cc,
        max_outer_shells,
        24,
        1.0e-5,
        false,
        None,
    )
    .expect("solve_cbs_ccsdpt_states_with_eng non-strict mode should not error");
    map
}

/// Solve pure ab initio focal nonlinear `CBS-EA-CCSD(T)` binding energies using semi-canonical
/// MP2 Frozen Natural Orbitals (FNO) per `kappa` constructed directly from `eng_full.cs`.
pub fn solve_cbs_ccsdpt_states_fno_with_eng(
    df: &DiracFockAtom,
    eng_full: &SigmaInfEngine,
    states: &[(i32, usize)],
    fno_cfg: &crate::dcb::fno::FnoConfig,
    max_outer_shells: usize,
) -> BTreeMap<(i32, usize), CbsSdptState> {
    let (_, _, _, map) = solve_cbs_ccsdpt_states_detailed(
        df,
        eng_full,
        states,
        fno_cfg.l_max,
        fno_cfg.n_virt_keep_per_kappa,
        max_outer_shells,
        24,
        1.0e-5,
        false,
        Some(fno_cfg),
    )
    .expect("solve_cbs_ccsdpt_states_fno_with_eng non-strict mode should not error");
    map
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(super) fn solve_cbs_ccsdpt_states_detailed(
    df: &DiracFockAtom,
    eng_full: &SigmaInfEngine,
    states: &[(i32, usize)],
    l_cc: usize,
    n_virt_cc: usize,
    max_outer_shells: usize,
    max_cc_iters: usize,
    cc_tol: f64,
    strict_missing: bool,
    fno_cfg: Option<&crate::dcb::fno::FnoConfig>,
) -> Result<(usize, f64, bool, BTreeMap<(i32, usize), CbsSdptState>)> {
    let l_full = eng_full.cfg.l_max;
    let cs_full = &eng_full.cs;

    let core_cut = outer_core_energy_cutoff(df, max_outer_shells);
    let l_eff = l_cc.min(l_full);
    let lcc_cc_cfg = LccsdConfig {
        breit_mode: crate::dcb::breit::BreitMode::None,
        l_max: l_eff,
        n_virt_per_kappa: n_virt_cc,
        k_max: 2 * l_eff,
        kernel_rank_tol: 1.0e-10,
        max_iters: max_cc_iters,
        tol: cc_tol,
        mixing: 0.60,
        core_min_energy_au: core_cut,
        ..Default::default()
    };
    let cs_cc = if let Some(fc) = fno_cfg {
        let mut fc_eff = fc.clone();
        fc_eff.l_max = l_eff;
        fc_eff.compute_fno_mp2_diagnostics = false;
        if fc_eff.core_min_energy_au.is_none() {
            fc_eff.core_min_energy_au = core_cut;
        }
        crate::dcb::fno::build_fno_coulomb_space_from_full(df, cs_full, &fc_eff).cs_fno
    } else {
        CoulombSpace::build(df, &lcc_cc_cfg)
    };
    let core_cc = solve_ccsd_core(&cs_cc, &lcc_cc_cfg);
    let core_iters = core_cc.core.iterations;
    let core_res = core_cc.core.final_residual;
    let core_conv = residual_converged(core_res, cc_tol);
    // Keep 3rd-order `pT` and 4th-order `T4 + T_blk` strictly balanced on the exact same virtual space!
    let t4_cache = T4CoreCache::build(&cs_cc, &core_cc.core);

    struct ValPrep {
        kap: i32,
        ord: usize,
        v_full: usize,
        v_cc: usize,
        n: usize,
        l: usize,
        j: f64,
        e0: f64,
        de_sd: f64,
        de_pt: f64,
        de_b33: f64,
        de_t4_proj: f64,
        de_t4_var: f64,
        de_t_blk: f64,
        de_extrap: f64,
        iterations: usize,
        final_residual: f64,
        converged: bool,
    }
    let mut resolved_targets = Vec::with_capacity(states.len());
    for &(kap, ord) in states {
        let v_full = cs_full.virt_by_kap.get(&kap).and_then(|v| v.get(ord)).copied();
        let v_cc = cs_cc.virt_by_kap.get(&kap).and_then(|v| v.get(ord)).copied();
        match (v_full, v_cc) {
            (Some(vf), Some(vc)) => resolved_targets.push((kap, ord, vf, vc)),
            _ if strict_missing => {
                bail!("missing active valence orbital (kappa={kap}, ord={ord}) in CBS-EA-CCSD(T) space");
            }
            _ => {}
        }
    }
    let preps: Vec<ValPrep> = resolved_targets
        .par_iter()
        .map(|&(kap, ord, v_full, v_cc)| {
            let ov = &cs_full.orbs[v_full];
            let e0 = ov.energy_au;
            let val = solve_ccsd_valence(&cs_cc, &core_cc, v_cc, &lcc_cc_cfg);
            let (_b33_unb, b33_ex) = eval_b33_core_relaxation(&cs_cc, &core_cc.core, v_cc);
            let (t4_proj, t4_var) = eval_ea_ccsd_t4_cached(&cs_cc, &t4_cache, &val);
            let t_blk = eval_ea_ccsd_t_block(&cs_cc, &t4_cache, v_cc);
            let de_extrap = high_l_extrapolation_shift_cs(cs_full, v_full, e0, l_full);
            let val_conv =
                residual_converged(val.final_residual, cc_tol) && val.delta_e_au.is_finite();
            ValPrep {
                kap,
                ord,
                v_full,
                v_cc,
                n: ov.n,
                l: ov.l,
                j: ov.j,
                e0,
                de_sd: val.delta_e_au,
                de_pt: val.delta_e_pt_au,
                de_b33: b33_ex,
                de_t4_proj: t4_proj,
                de_t4_var: t4_var,
                de_t_blk: t_blk,
                de_extrap,
                iterations: val.iterations,
                final_residual: val.final_residual,
                converged: val_conv,
            }
        })
        .collect();

    let n_br = n_virt_cc.min(18);
    let scfg_cc = SigmaInfConfig {
        l_max: l_eff,
        n_virt_per_kappa: n_virt_cc,
        n_omega: eng_full.cfg.n_omega,
        core_min_energy_au: core_cut,
        kernel_rank_tol: lcc_cc_cfg.kernel_rank_tol,
        n_brueckner_orbs: n_br,
        extrapolate_l_max: false,
        ..SigmaInfConfig::default()
    };
    let eng_cc = SigmaInfEngine::build_from_cs(df, cs_cc, scfg_cc);

    let entries: Vec<((i32, usize), CbsSdptState)> = preps
        .into_par_iter()
        .map(|p| {
            let s_inf_full = eng_full.sigma_total_matrix(&[p.v_full], p.e0)[(0, 0)];
            let s_inf_cc = eng_cc.sigma_total_matrix(&[p.v_cc], p.e0)[(0, 0)];
            let de_tail = (s_inf_full - s_inf_cc) + p.de_extrap;

            let e_final = p.e0 + p.de_sd + p.de_pt + p.de_b33 + p.de_t4_proj + p.de_t_blk + de_tail;
            (
                (p.kap, p.ord),
                CbsSdptState {
                    n: p.n,
                    kappa: p.kap,
                    l: p.l,
                    j: p.j,
                    e_dhf_au: p.e0,
                    de_sd_au: p.de_sd,
                    de_pt_au: p.de_pt,
                    de_b33_au: p.de_b33,
                    de_t4_proj_au: p.de_t4_proj,
                    de_t4_var_au: p.de_t4_var,
                    de_t_blk_au: p.de_t_blk,
                    de_cbs_tail_au: de_tail,
                    e_final_au: e_final,
                    iterations: p.iterations,
                    final_residual: p.final_residual,
                    converged: p.converged && e_final.is_finite(),
                },
            )
        })
        .collect();

    Ok((core_iters, core_res, core_conv, entries.into_iter().collect()))
}

/// Solve pure ab initio focal nonlinear `CBS-CCSDvT` binding energies for the lowest valence state
/// (`ord = 0`) in each requested channel `kappas` in parallel.
pub fn solve_cbs_ccsdpt_channels(
    df: &DiracFockAtom,
    kappas: &[i32],
    l_cc: usize,
    n_virt_cc: usize,
    max_outer_shells: usize,
) -> BTreeMap<i32, CbsSdptState> {
    let states: Vec<(i32, usize)> = kappas.iter().map(|&k| (k, 0)).collect();
    solve_cbs_ccsdpt_states(df, &states, l_cc, n_virt_cc, max_outer_shells)
        .into_iter()
        .map(|((k, _), st)| (k, st))
        .collect()
}

/// Compute intruder-safe pure ab initio `CBS-EA-CCSD(T)` Brueckner scaling factors `lambda_kappa`
/// for the lowest `s1/2, p1/2, p3/2, d3/2, d5/2` states of a `V^{N-2}` divalent-ion core
/// (`Sr+, Yb+, Zn+, Cd+, Hg+, ...`), reusing a prebuilt `SigmaInfEngine`.
///
/// If an excited ion `d`-channel hits a `2p1h` core-excited intruder pole in single-reference
/// `EA-CCSD` (e.g., `5d^9 6s^2` near `6d3/2` in `Hg+`), the channel automatically inherits its
/// converged spin-orbit partner's `lambda_kappa` (or `1.0`).
pub fn compute_divalent_ion_ccsdpt_lambdas(
    df: &DiracFockAtom,
    eng: &SigmaInfEngine,
    l_cc: usize,
    n_virt_cc: usize,
    max_outer_shells: usize,
) -> BTreeMap<i32, f64> {
    if df.core_orbitals.is_empty() {
        return BTreeMap::new();
    }
    let kappas: Vec<i32> =
        [-1i32, 1, -2, 2, -3].into_iter().filter(|k| eng.cs.virt_by_kap.contains_key(k)).collect();
    let states: Vec<(i32, usize)> = kappas.iter().map(|&k| (k, 0)).collect();
    let cbs = solve_cbs_ccsdpt_states_with_eng(df, eng, &states, l_cc, n_virt_cc, max_outer_shells);

    let mut lam_map = BTreeMap::new();
    let mut bad_kaps = Vec::new();
    for &kap in &kappas {
        let Some(st) = cbs.get(&(kap, 0)) else { continue };
        let Some(br_raw) = eng.solve_brueckner_state(df, kap, 0) else { continue };
        let e_sig = br_raw.spinor.energy_au;
        let rel_jump = ((st.e_final_au - e_sig) / e_sig.abs().max(1.0e-4)).abs();
        if !st.e_final_au.is_finite() || st.iterations >= 24 || rel_jump > 0.12 {
            bad_kaps.push(kap);
            continue;
        }
        if let Some((_, lam)) = eng.solve_brueckner_state_to_target(df, kap, 0, st.e_final_au) {
            if lam.is_finite() && (0.6..=1.48).contains(&lam) {
                lam_map.insert(kap, lam);
            } else {
                bad_kaps.push(kap);
            }
        }
    }
    // Inherit converged spin-orbit partner `lambda` for any intruder-polluted channel (e.g. `Hg+ 6d3/2 <- 6d5/2`)
    for kap in bad_kaps {
        let partner = match kap {
            1 => Some(-2),
            -2 => Some(1),
            2 => Some(-3),
            -3 => Some(2),
            _ => None,
        };
        let fallback = partner.and_then(|pk| lam_map.get(&pk).copied()).unwrap_or(1.0);
        lam_map.insert(kap, fallback);
    }
    lam_map
}
