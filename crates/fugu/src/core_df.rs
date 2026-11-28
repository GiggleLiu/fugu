//! Ab initio frozen-core relativistic ZORA Dirac-Fock solver and relativistic
//! `j`-subshell RPA (TDHF) core response on the compact FE-DVR cavity, with disk caching.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::Result;
use nalgebra::{DMatrix, DVector};
use serde::{Deserialize, Serialize};

use crate::angular::{c_rel_exchange, ck_j};
use crate::constants::core_config_for_z_net;
use crate::fedvr::FeDvr;

fn default_z_net() -> u32 {
    1
}

/// A single occupied closed-shell relativistic core orbital `(n, l, j)`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CoreOrbital {
    pub n: usize,
    pub l: usize,
    pub j: f64,
    pub kappa: i32,
    pub energy_au: f64,
    pub psi: Vec<f64>,
}

/// Converged frozen-core ZORA Dirac-Fock potential, orbitals, and static RPA core response.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RelativisticCoreData {
    pub z: u32,
    #[serde(default = "default_z_net")]
    pub z_net: u32,
    pub n_grid: usize,
    pub r_max: f64,
    pub v_dir: Vec<f64>,
    pub orbitals: Vec<CoreOrbital>,
    pub alpha_d_rpa_0: f64,
    pub beta_rpa_0: f64,
    #[serde(default)]
    pub alpha_q_rpa_0: f64,
    pub dv_rpa_0: Vec<f64>,
}

fn kappa_for(l: usize, j: f64) -> i32 {
    if j > l as f64 {
        -((l + 1) as i32)
    } else {
        l as i32
    }
}

fn rel_core_subshells(z: u32, z_net: u32) -> Vec<(usize, usize, f64, i32)> {
    let mut out = Vec::new();
    for (n, l) in core_config_for_z_net(z, z_net) {
        if l == 0 {
            out.push((n, 0, 0.5, -1));
        } else {
            out.push((n, l, l as f64 - 0.5, l as i32));
            out.push((n, l, l as f64 + 0.5, -((l + 1) as i32)));
        }
    }
    out
}

/// Build the exact nonlocal Fock exchange matrix `K_{lj}` acting on a valence orbital `(lv, jv)`
/// from converged relativistic core orbitals on the FE-DVR grid.
pub fn build_fock_exchange(
    lv: usize,
    jv: f64,
    orbitals: &[CoreOrbital],
    g_k: &[DMatrix<f64>],
) -> DMatrix<f64> {
    let n = g_k[0].nrows();
    let mut k_mat = DMatrix::<f64>::zeros(n, n);
    let k_max = g_k.len() - 1;

    for orb in orbitals {
        let lc = orb.l;
        let jc = orb.j;
        let k_lo = lv.abs_diff(lc);
        let k_hi = (lv + lc).min(k_max);
        let mut k = k_lo;
        while k <= k_hi {
            let ck = c_rel_exchange(lv, jv, lc, jc, k);
            if ck > 1.0e-15 {
                let gk = &g_k[k];
                for i in 0..n {
                    let pi = orb.psi[i];
                    if pi == 0.0 {
                        continue;
                    }
                    let fac_i = -ck * pi;
                    for j in 0..n {
                        k_mat[(i, j)] += fac_i * gk[(i, j)] * orb.psi[j];
                    }
                }
            }
            k += 2;
        }
    }
    k_mat
}

/// Solve the self-consistent frozen-core relativistic ZORA Dirac-Fock equations for any
/// closed-shell ionic core `(z, z_net)` (`N_core = z - z_net` core electrons) on the FE-DVR grid.
pub fn solve_frozen_core_rel_hf_znet(
    z: u32,
    z_net: u32,
    grid: &FeDvr,
    g_k: &[DMatrix<f64>],
) -> (Vec<f64>, Vec<CoreOrbital>) {
    let n = grid.n();
    let zf = z as f64;
    let subshells = rel_core_subshells(z, z_net);
    if subshells.is_empty() {
        return (vec![0.0; n], Vec::new());
    }

    // Group subshells by (l, j, kappa) so each unique channel is diagonalized once per SCF iteration
    let mut by_lj: BTreeMap<(usize, i32), Vec<(usize, f64)>> = BTreeMap::new();
    for &(nc, lc, jc, kap) in &subshells {
        by_lj.entry((lc, kap)).or_default().push((nc, jc));
    }
    for v in by_lj.values_mut() {
        v.sort_by_key(|&(nc, _)| nc);
    }

    // Smooth Thomas-Fermi screened initial guess for V_loc(r) = -Z/r + V_dir(r)
    let n_core_f = z.saturating_sub(z_net) as f64;
    let mut v_dir: Vec<f64> = grid
        .r
        .iter()
        .map(|&r| {
            let eta = 1.15 * n_core_f.max(1.0).powf(1.0 / 3.0);
            (n_core_f / r) * (1.0 - (-eta * r).exp())
        })
        .collect();

    let mut orbitals: Vec<CoreOrbital> = Vec::new();
    let mix = 0.45;

    for iter in 0..45 {
        let v_loc: Vec<f64> = grid.r.iter().enumerate().map(|(i, &r)| -zf / r + v_dir[i]).collect();
        let m_r = FeDvr::zora_mass_factor(&v_loc);

        let mut next_orbs = Vec::with_capacity(subshells.len());
        let mut rho = DVector::<f64>::zeros(n);

        for (&(lc, kap), list) in &by_lj {
            let jc = list[0].1;
            let mut h = grid.build_zora_t(kap, &m_r);
            for i in 0..n {
                h[(i, i)] += v_loc[i];
            }
            if !orbitals.is_empty() {
                let k_ex = build_fock_exchange(lc, jc, &orbitals, g_k);
                h += k_ex;
            }
            let eig = h.symmetric_eigen();
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by(|&a, &b| eig.eigenvalues[a].total_cmp(&eig.eigenvalues[b]));

            for (idx_shell, &(nc, jv)) in list.iter().enumerate() {
                let col = order[idx_shell];
                let e_val = eig.eigenvalues[col];
                let mut psi: Vec<f64> = eig.eigenvectors.column(col).iter().copied().collect();
                // Fix sign so inner lobe is positive
                if let Some(&first_sig) = psi.iter().find(|&&v| v.abs() > 1.0e-4) {
                    if first_sig < 0.0 {
                        for v in &mut psi {
                            *v = -*v;
                        }
                    }
                }
                let occ = 2.0 * jv + 1.0;
                for i in 0..n {
                    rho[i] += occ * psi[i] * psi[i];
                }
                next_orbs.push(CoreOrbital {
                    n: nc,
                    l: lc,
                    j: jv,
                    kappa: kap,
                    energy_au: e_val,
                    psi,
                });
            }
        }

        let v_dir_new = &g_k[0] * &rho;
        let mut max_diff = 0.0f64;
        for i in 0..n {
            let vn = v_dir_new[i];
            max_diff = max_diff.max((vn - v_dir[i]).abs());
            v_dir[i] = (1.0 - mix) * v_dir[i] + mix * vn;
        }
        orbitals = next_orbs;
        if iter >= 5 && max_diff < 1.0e-8 {
            break;
        }
    }

    (v_dir, orbitals)
}

/// Solve the self-consistent frozen-core relativistic ZORA Dirac-Fock equations for a neutral
/// alkali ionic core (`z_net = 1`).
pub fn solve_frozen_core_rel_hf(
    z: u32,
    grid: &FeDvr,
    g_k: &[DMatrix<f64>],
) -> (Vec<f64>, Vec<CoreOrbital>) {
    solve_frozen_core_rel_hf_znet(z, 1, grid, g_k)
}

/// Solve the coupled relativistic `j`-subshell Random Phase Approximation (RPA / TDHF)
/// dipole response of the closed-shell ionic core at frequency `omega_au`.
///
/// Uses the exact Wigner-Eckart exchange phases `(-1)^(j_p' + j_b + k + 1)` on X and
/// `(-1)^k` on Y in the symmetrized `u = (X + Y)/2` representation so core spin-orbit
/// screening asymmetries (`4p3/2 - 4p1/2`, etc.) are preserved to machine precision.
///
/// Returns `(alpha_d(omega), beta_core, dV_dir_rpa)` where `dV_dir_rpa` is the induced
/// direct dipole screening potential `delta V_dir(r)` added to bare `r`.
pub fn solve_rel_rpa_core(
    z: u32,
    grid: &FeDvr,
    g_k: &[DMatrix<f64>],
    v_dir: &[f64],
    orbitals: &[CoreOrbital],
    omega_au: f64,
) -> (f64, f64, Vec<f64>) {
    let n = grid.n();
    if orbitals.is_empty() {
        return (0.0, 0.0, vec![0.0; n]);
    }
    let zf = z as f64;
    let v_loc: Vec<f64> = grid.r.iter().enumerate().map(|(i, &r)| -zf / r + v_dir[i]).collect();
    let m_r = FeDvr::zora_mass_factor(&v_loc);

    // Virtual eigenspectra for every dipole-accessible (l', j', kappa') channel
    type VirtSpec = (f64, Vec<f64>, DMatrix<f64>);
    let mut spec: BTreeMap<(usize, i32), VirtSpec> = BTreeMap::new();
    let mut chan_keys: Vec<(usize, i32, f64)> = Vec::new();
    for orb in orbitals {
        for dl in [-1i32, 1i32] {
            let lp_i = orb.l as i32 + dl;
            if lp_i < 0 {
                continue;
            }
            let lp = lp_i as usize;
            let js: Vec<f64> =
                if lp == 0 { vec![0.5] } else { vec![lp as f64 - 0.5, lp as f64 + 0.5] };
            for jp in js {
                if (jp - orb.j).abs() <= 1.0 + 1.0e-9 {
                    let kap = kappa_for(lp, jp);
                    if !chan_keys.iter().any(|&(l0, k0, _)| l0 == lp && k0 == kap) {
                        chan_keys.push((lp, kap, jp));
                    }
                }
            }
        }
    }

    for &(lp, kap, jp) in &chan_keys {
        let mut h = grid.build_zora_t(kap, &m_r);
        for i in 0..n {
            h[(i, i)] += v_loc[i];
        }
        h += build_fock_exchange(lp, jp, orbitals, g_k);
        let eig = h.symmetric_eigen();
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| eig.eigenvalues[a].total_cmp(&eig.eigenvalues[b]));
        let n_occ = orbitals.iter().filter(|o| o.l == lp && o.kappa == kap).count();
        let n_virt = n.saturating_sub(n_occ);
        let mut ev_v = Vec::with_capacity(n_virt);
        let mut vc_v = DMatrix::<f64>::zeros(n, n_virt);
        for (col_new, &col_old) in order.iter().skip(n_occ).enumerate() {
            ev_v.push(eig.eigenvalues[col_old]);
            vc_v.set_column(col_new, &eig.eigenvectors.column(col_old));
        }
        spec.insert((lp, kap), (jp, ev_v, vc_v));
    }

    // Active excitation channels (orb_idx, lp, kap, jp, c1)
    struct PairChannel {
        orb_idx: usize,
        lp: usize,
        kap: i32,
        jp: f64,
        c1: f64,
    }
    let mut pairs = Vec::new();
    for (oi, orb) in orbitals.iter().enumerate() {
        for &(lp, kap, jp) in &chan_keys {
            if orb.l.abs_diff(lp) == 1 && (orb.j - jp).abs() <= 1.0 + 1.0e-9 {
                let c1 = ck_j(lp, jp, orb.l, orb.j, 1);
                if c1.abs() > 1.0e-12 {
                    pairs.push(PairChannel { orb_idx: oi, lp, kap, jp, c1 });
                }
            }
        }
    }

    // Precompute core-pair potentials y_k(a, b) = G^(k) * (psi_a .* psi_b)
    let k_max = g_k.len() - 1;
    let mut pair_yk: BTreeMap<(usize, usize, usize), DVector<f64>> = BTreeMap::new();
    for (ia, oa) in orbitals.iter().enumerate() {
        for (ib, ob) in orbitals.iter().enumerate() {
            if ib < ia {
                continue;
            }
            let mut k = oa.l.abs_diff(ob.l);
            let k_hi = (oa.l + ob.l).min(k_max);
            while k <= k_hi {
                let mut prod = DVector::<f64>::zeros(n);
                for i in 0..n {
                    prod[i] = oa.psi[i] * ob.psi[i];
                }
                let yk = &g_k[k] * &prod;
                pair_yk.insert((ia, ib, k), yk.clone());
                pair_yk.insert((ib, ia, k), yk);
                k += 2;
            }
        }
    }

    let mut u_vecs: Vec<DVector<f64>> = vec![DVector::zeros(n); pairs.len()];
    let w2 = omega_au * omega_au;

    for _iter in 0..60 {
        let mut drho1 = DVector::<f64>::zeros(n);
        for (idx, pc) in pairs.iter().enumerate() {
            let ca = &orbitals[pc.orb_idx].psi;
            for i in 0..n {
                drho1[i] += pc.c1 * ca[i] * u_vecs[idx][i];
            }
        }
        let dv_dir_vec = (&g_k[1] * &drho1) * (2.0 / 3.0);

        let mut new_u = Vec::with_capacity(pairs.len());
        let mut max_du = 0.0f64;

        for (idx, pc) in pairs.iter().enumerate() {
            let oa = &orbitals[pc.orb_idx];
            let mut rhs = DVector::<f64>::zeros(n);
            for i in 0..n {
                rhs[i] = -pc.c1 * (grid.r[i] + dv_dir_vec[i]) * oa.psi[i];
            }

            for (jdx, pc2) in pairs.iter().enumerate() {
                let ob = &orbitals[pc2.orb_idx];
                let u_b = &u_vecs[jdx];
                if u_b.norm() == 0.0 {
                    continue;
                }

                // Direct-order exchange X block
                let kx_lo = pc.lp.abs_diff(pc2.lp).max(oa.l.abs_diff(ob.l));
                let kx_hi = (pc.lp + pc2.lp).min(oa.l + ob.l).min(k_max);
                for k in kx_lo..=kx_hi {
                    if !(pc.lp + pc2.lp + k).is_multiple_of(2)
                        || !(oa.l + ob.l + k).is_multiple_of(2)
                    {
                        continue;
                    }
                    let w6 = crate::angular::wigner6j(pc.jp, 1.0, oa.j, ob.j, k as f64, pc2.jp);
                    if w6 == 0.0 {
                        continue;
                    }
                    let ph = {
                        let p = (pc2.jp + ob.j + k as f64 + 1.0).round() as i32;
                        if p.rem_euclid(2) == 0 {
                            1.0
                        } else {
                            -1.0
                        }
                    };
                    let coef_x = ph
                        * w6
                        * ck_j(pc.lp, pc.jp, pc2.lp, pc2.jp, k)
                        * ck_j(ob.l, ob.j, oa.l, oa.j, k);
                    if let Some(yk) = pair_yk.get(&(pc.orb_idx, pc2.orb_idx, k)) {
                        for i in 0..n {
                            rhs[i] += coef_x * yk[i] * u_b[i];
                        }
                    }
                }

                // Crossed-order exchange Y block
                let ky_lo = pc.lp.abs_diff(ob.l).max(oa.l.abs_diff(pc2.lp));
                let ky_hi = (pc.lp + ob.l).min(oa.l + pc2.lp).min(k_max);
                for (k, gk_mat) in g_k.iter().enumerate().take(ky_hi + 1).skip(ky_lo) {
                    if !(pc.lp + ob.l + k).is_multiple_of(2)
                        || !(oa.l + pc2.lp + k).is_multiple_of(2)
                    {
                        continue;
                    }
                    let w6 = crate::angular::wigner6j(pc.jp, 1.0, oa.j, pc2.jp, k as f64, ob.j);
                    if w6 == 0.0 {
                        continue;
                    }
                    let ph = if k.is_multiple_of(2) { 1.0 } else { -1.0 };
                    let coef_y = ph
                        * w6
                        * ck_j(pc.lp, pc.jp, ob.l, ob.j, k)
                        * ck_j(pc2.lp, pc2.jp, oa.l, oa.j, k);
                    let mut prod = DVector::<f64>::zeros(n);
                    for i in 0..n {
                        prod[i] = u_b[i] * oa.psi[i];
                    }
                    let gk_p = gk_mat * &prod;
                    for i in 0..n {
                        rhs[i] += coef_y * gk_p[i] * ob.psi[i];
                    }
                }
            }

            let (_, ev_v, vc_v) = &spec[&(pc.lp, pc.kap)];
            let mut coeff = vc_v.transpose() * &rhs;
            for (m, &ev) in ev_v.iter().enumerate() {
                let de = ev - oa.energy_au;
                coeff[m] *= de / (de * de - w2);
            }
            let u_sol = vc_v * &coeff;
            let diff = (&u_sol - &u_vecs[idx]).norm();
            if diff > max_du {
                max_du = diff;
            }
            new_u.push(&u_vecs[idx] * 0.4 + &u_sol * 0.6);
        }

        u_vecs = new_u;
        if max_du < 1.0e-9 {
            break;
        }
    }

    let mut drho1 = DVector::<f64>::zeros(n);
    for (idx, pc) in pairs.iter().enumerate() {
        let ca = &orbitals[pc.orb_idx].psi;
        for i in 0..n {
            drho1[i] += pc.c1 * ca[i] * u_vecs[idx][i];
        }
    }
    let dv_dir_vec = (&g_k[1] * &drho1) * (2.0 / 3.0);
    let mut alpha_d = 0.0;
    for i in 0..n {
        alpha_d -= (2.0 / 3.0) * grid.r[i] * drho1[i];
    }
    let mut beta_core = 0.0;
    for uv in &u_vecs {
        beta_core += (1.0 / 3.0) * uv.dot(uv);
    }

    (alpha_d, beta_core, dv_dir_vec.iter().copied().collect())
}

/// Solve the static coupled relativistic `j`-subshell RPA electric-quadrupole (`L = 2`)
/// polarizability `alpha_q(0)` in `a0^5` of a closed-shell ionic core.
///
/// Uses the exact `2 / (2L + 1) = 2/5` spherical normalization (`V_pol = -alpha_q / (2 r^6)`)
/// with direct `G^(2)` Hartree screening and exact Wigner-Eckart exchange on the FE-DVR grid.
pub fn solve_rel_rpa_quadrupole(
    z: u32,
    grid: &FeDvr,
    g_k: &[DMatrix<f64>],
    v_dir: &[f64],
    orbitals: &[CoreOrbital],
) -> f64 {
    let n = grid.n();
    if orbitals.is_empty() || g_k.len() < 3 {
        return 0.0;
    }
    let zf = z as f64;
    let v_loc: Vec<f64> = grid.r.iter().enumerate().map(|(i, &r)| -zf / r + v_dir[i]).collect();
    let m_r = FeDvr::zora_mass_factor(&v_loc);

    type VirtSpec = (f64, Vec<f64>, DMatrix<f64>);
    let mut spec: BTreeMap<(usize, i32), VirtSpec> = BTreeMap::new();
    let mut chan_keys: Vec<(usize, i32, f64)> = Vec::new();
    for orb in orbitals {
        for dl in [-2i32, 0i32, 2i32] {
            let lp_i = orb.l as i32 + dl;
            if lp_i < 0 {
                continue;
            }
            let lp = lp_i as usize;
            if orb.l + lp < 2 {
                continue;
            }
            let js: Vec<f64> =
                if lp == 0 { vec![0.5] } else { vec![lp as f64 - 0.5, lp as f64 + 0.5] };
            for jp in js {
                if (jp - orb.j).abs() <= 2.0 + 1.0e-9 && (jp + orb.j) >= 2.0 - 1.0e-9 {
                    let kap = kappa_for(lp, jp);
                    if !chan_keys.iter().any(|&(l0, k0, _)| l0 == lp && k0 == kap) {
                        chan_keys.push((lp, kap, jp));
                    }
                }
            }
        }
    }

    for &(lp, kap, jp) in &chan_keys {
        let mut h = grid.build_zora_t(kap, &m_r);
        for i in 0..n {
            h[(i, i)] += v_loc[i];
        }
        h += build_fock_exchange(lp, jp, orbitals, g_k);
        let eig = h.symmetric_eigen();
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| eig.eigenvalues[a].total_cmp(&eig.eigenvalues[b]));
        let n_occ = orbitals.iter().filter(|o| o.l == lp && o.kappa == kap).count();
        let n_virt = n.saturating_sub(n_occ);
        let mut ev_v = Vec::with_capacity(n_virt);
        let mut vc_v = DMatrix::<f64>::zeros(n, n_virt);
        for (col_new, &col_old) in order.iter().skip(n_occ).enumerate() {
            ev_v.push(eig.eigenvalues[col_old]);
            vc_v.set_column(col_new, &eig.eigenvectors.column(col_old));
        }
        spec.insert((lp, kap), (jp, ev_v, vc_v));
    }

    struct QuadPair {
        orb_idx: usize,
        lp: usize,
        kap: i32,
        jp: f64,
        c2: f64,
    }
    let mut pairs = Vec::new();
    for (oi, orb) in orbitals.iter().enumerate() {
        for &(lp, kap, jp) in &chan_keys {
            let dl = orb.l.abs_diff(lp);
            if (dl == 0 || dl == 2)
                && orb.l + lp >= 2
                && (orb.j - jp).abs() <= 2.0 + 1.0e-9
                && (orb.j + jp) >= 2.0 - 1.0e-9
            {
                let c2 = ck_j(lp, jp, orb.l, orb.j, 2);
                if c2.abs() > 1.0e-12 {
                    pairs.push(QuadPair { orb_idx: oi, lp, kap, jp, c2 });
                }
            }
        }
    }

    let k_max = g_k.len() - 1;
    let mut pair_yk: BTreeMap<(usize, usize, usize), DVector<f64>> = BTreeMap::new();
    for (ia, oa) in orbitals.iter().enumerate() {
        for (ib, ob) in orbitals.iter().enumerate() {
            if ib < ia {
                continue;
            }
            let mut k = oa.l.abs_diff(ob.l);
            let k_hi = (oa.l + ob.l).min(k_max);
            while k <= k_hi {
                let mut prod = DVector::<f64>::zeros(n);
                for i in 0..n {
                    prod[i] = oa.psi[i] * ob.psi[i];
                }
                let yk = &g_k[k] * &prod;
                pair_yk.insert((ia, ib, k), yk.clone());
                pair_yk.insert((ib, ia, k), yk);
                k += 2;
            }
        }
    }

    let r2: Vec<f64> = grid.r.iter().map(|&r| r * r).collect();
    let mut u_vecs: Vec<DVector<f64>> = vec![DVector::zeros(n); pairs.len()];

    for _iter in 0..45 {
        let mut drho2 = DVector::<f64>::zeros(n);
        for (idx, pc) in pairs.iter().enumerate() {
            let ca = &orbitals[pc.orb_idx].psi;
            for i in 0..n {
                drho2[i] += pc.c2 * ca[i] * u_vecs[idx][i];
            }
        }
        let dv2_dir = (&g_k[2] * &drho2) * (2.0 / 5.0);

        let mut new_u = Vec::with_capacity(pairs.len());
        let mut max_du = 0.0f64;

        for (idx, pc) in pairs.iter().enumerate() {
            let oa = &orbitals[pc.orb_idx];
            let mut rhs = DVector::<f64>::zeros(n);
            for i in 0..n {
                rhs[i] = -pc.c2 * (r2[i] + dv2_dir[i]) * oa.psi[i];
            }

            for (jdx, pc2) in pairs.iter().enumerate() {
                let ob = &orbitals[pc2.orb_idx];
                let u_b = &u_vecs[jdx];
                if u_b.norm() == 0.0 {
                    continue;
                }
                // Direct-order exchange X (L = 2)
                let kx_lo = pc.lp.abs_diff(pc2.lp).max(oa.l.abs_diff(ob.l));
                let kx_hi = (pc.lp + pc2.lp).min(oa.l + ob.l).min(k_max);
                for k in kx_lo..=kx_hi {
                    if !(pc.lp + pc2.lp + k).is_multiple_of(2)
                        || !(oa.l + ob.l + k).is_multiple_of(2)
                    {
                        continue;
                    }
                    let w6 = crate::angular::wigner6j(pc.jp, 2.0, oa.j, ob.j, k as f64, pc2.jp);
                    if w6 == 0.0 {
                        continue;
                    }
                    let ph = {
                        let p = (pc2.jp + ob.j + k as f64 + 2.0).round() as i32;
                        if p.rem_euclid(2) == 0 {
                            1.0
                        } else {
                            -1.0
                        }
                    };
                    let coef_x = ph
                        * w6
                        * ck_j(pc.lp, pc.jp, pc2.lp, pc2.jp, k)
                        * ck_j(ob.l, ob.j, oa.l, oa.j, k);
                    if let Some(yk) = pair_yk.get(&(pc.orb_idx, pc2.orb_idx, k)) {
                        for i in 0..n {
                            rhs[i] += coef_x * yk[i] * u_b[i];
                        }
                    }
                }
                // Crossed-order exchange Y (L = 2)
                let ky_lo = pc.lp.abs_diff(ob.l).max(oa.l.abs_diff(pc2.lp));
                let ky_hi = (pc.lp + ob.l).min(oa.l + pc2.lp).min(k_max);
                for (k, gk_mat) in g_k.iter().enumerate().take(ky_hi + 1).skip(ky_lo) {
                    if !(pc.lp + ob.l + k).is_multiple_of(2)
                        || !(oa.l + pc2.lp + k).is_multiple_of(2)
                    {
                        continue;
                    }
                    let w6 = crate::angular::wigner6j(pc.jp, 2.0, oa.j, pc2.jp, k as f64, ob.j);
                    if w6 == 0.0 {
                        continue;
                    }
                    let ph = if (k + 1).is_multiple_of(2) { 1.0 } else { -1.0 };
                    let coef_y = ph
                        * w6
                        * ck_j(pc.lp, pc.jp, ob.l, ob.j, k)
                        * ck_j(pc2.lp, pc2.jp, oa.l, oa.j, k);
                    let mut prod = DVector::<f64>::zeros(n);
                    for i in 0..n {
                        prod[i] = u_b[i] * oa.psi[i];
                    }
                    let gk_p = gk_mat * &prod;
                    for i in 0..n {
                        rhs[i] += coef_y * gk_p[i] * ob.psi[i];
                    }
                }
            }

            let (_, ev_v, vc_v) = &spec[&(pc.lp, pc.kap)];
            let mut coeff = vc_v.transpose() * &rhs;
            for (m, &ev) in ev_v.iter().enumerate() {
                coeff[m] /= ev - oa.energy_au;
            }
            let u_sol = vc_v * &coeff;
            let diff = (&u_sol - &u_vecs[idx]).norm();
            if diff > max_du {
                max_du = diff;
            }
            new_u.push(&u_vecs[idx] * 0.4 + &u_sol * 0.6);
        }
        u_vecs = new_u;
        if max_du < 1.0e-8 {
            break;
        }
    }

    let mut alpha_q = 0.0;
    for (idx, pc) in pairs.iter().enumerate() {
        let ca = &orbitals[pc.orb_idx].psi;
        for i in 0..n {
            alpha_q -= (2.0 / 5.0) * r2[i] * pc.c2 * ca[i] * u_vecs[idx][i];
        }
    }
    alpha_q.max(0.0)
}

/// Default cache directory (`$FUGU_CACHE_DIR` or `~/.cache/fugu`).
pub fn default_cache_dir() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("FUGU_CACHE_DIR") {
        return Some(PathBuf::from(p));
    }
    std::env::var("HOME").ok().map(|h| PathBuf::from(h).join(".cache").join("fugu"))
}

/// Load a cached relativistic core (`z_net = 1`) or solve and persist it to disk.
pub fn load_or_solve_core(
    z: u32,
    grid: &FeDvr,
    g_k: &[DMatrix<f64>],
    cache_dir: Option<&Path>,
) -> Result<RelativisticCoreData> {
    load_or_solve_core_znet(z, 1, grid, g_k, cache_dir)
}

/// Load a cached relativistic core for `(z, z_net)` or solve and persist it to disk.
pub fn load_or_solve_core_znet(
    z: u32,
    z_net: u32,
    grid: &FeDvr,
    g_k: &[DMatrix<f64>],
    cache_dir: Option<&Path>,
) -> Result<RelativisticCoreData> {
    let z_net = z_net.max(1);
    let cache_path = cache_dir.map(|d| {
        if z_net == 1 {
            d.join(format!("core_z{}_n{}_r{:.0}.json", z, grid.n(), grid.r_max))
        } else {
            d.join(format!("core_z{}_zn{}_n{}_r{:.0}.json", z, z_net, grid.n(), grid.r_max))
        }
    });
    if let Some(ref p) = cache_path {
        if let Ok(raw) = std::fs::read_to_string(p) {
            if let Ok(data) = serde_json::from_str::<RelativisticCoreData>(&raw) {
                if data.z == z
                    && data.z_net == z_net
                    && data.n_grid == grid.n()
                    && (data.r_max - grid.r_max).abs() < 1.0e-6
                    && (data.orbitals.is_empty() || data.alpha_q_rpa_0 > 0.0)
                {
                    return Ok(data);
                }
            }
        }
    }

    let (v_dir, orbitals) = solve_frozen_core_rel_hf_znet(z, z_net, grid, g_k);
    let (alpha_d_rpa_0, beta_rpa_0, dv_rpa_0) =
        solve_rel_rpa_core(z, grid, g_k, &v_dir, &orbitals, 0.0);
    let alpha_q_rpa_0 = solve_rel_rpa_quadrupole(z, grid, g_k, &v_dir, &orbitals);

    let data = RelativisticCoreData {
        z,
        z_net,
        n_grid: grid.n(),
        r_max: grid.r_max,
        v_dir,
        orbitals,
        alpha_d_rpa_0,
        beta_rpa_0,
        alpha_q_rpa_0,
        dv_rpa_0,
    };

    if let Some(ref p) = cache_path {
        if let Some(parent) = p.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let _ = std::fs::write(p, serde_json::to_string(&data)?);
    }
    Ok(data)
}
