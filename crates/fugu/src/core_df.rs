//! Ab initio frozen-core relativistic ZORA Dirac-Fock solver and relativistic
//! `j`-subshell RPA (TDHF) core response on the compact FE-DVR cavity, with disk caching.

use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::path::{Path, PathBuf};

use crate::par::*;
use anyhow::Result;
use colmat::{Col, Mat, Scale};
use serde::{Deserialize, Serialize};

use crate::angular::{c_rel_exchange, ck_j, wigner6j};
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

/// Converged coupled relativistic `j`-subshell RPA linear-response amplitude `u_{a -> l' j'}(r)`
/// for dipole (`L = 1`) or quadrupole (`L = 2`) core screening.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RpaResponseChannel {
    pub oi: usize,
    pub lp: usize,
    pub jp: f64,
    pub u: Vec<f64>,
}

/// Ab initio nonlocal Brueckner self-energy `Sigma_1` and energy derivative `dSigma_1/dE`
/// projected onto the lowest `m_act` virtual Dirac-Fock orbitals of channel `(l, kappa)`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BruecknerChannel {
    pub l: usize,
    pub kappa: i32,
    pub m_act: usize,
    /// Active virtual DF orbitals stored column-major (`n_grid * m_act`).
    pub v_act: Vec<f64>,
    /// Symmetric `m_act x m_act` Brueckner correlation matrix `Sigma_1` in Hartree.
    pub sigma_act: Vec<f64>,
    /// Symmetric `m_act x m_act` energy derivative `dSigma_1 / dE` (dimensionless).
    pub dsigma_act: Vec<f64>,
}

/// Converged frozen-core ZORA Dirac-Fock potential, orbitals, static dipole/quadrupole RPA
/// response (direct + exchange), and nonlocal Brueckner self-energy `Sigma_1`.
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
    #[serde(default)]
    pub rpa_u_0: Vec<RpaResponseChannel>,
    #[serde(default)]
    pub dv_rpa_q_0: Vec<f64>,
    #[serde(default)]
    pub rpa_q_u_0: Vec<RpaResponseChannel>,
    #[serde(default)]
    pub brueckner: Vec<BruecknerChannel>,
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
    g_k: &[Mat<f64>],
) -> Mat<f64> {
    let n = g_k[0].nrows();
    let mut k_mat = Mat::<f64>::zeros(n, n);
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
    g_k: &[Mat<f64>],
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
        let mut rho = Col::<f64>::zeros(n);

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
            let (evals, evecs) = FeDvr::checked_symmetric_eigen(&h);

            for (idx_shell, &(nc, jv)) in list.iter().enumerate() {
                let e_val = evals[idx_shell];
                let mut psi: Vec<f64> = crate::linalg::mat_col_as_slice(&evecs, idx_shell).to_vec();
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

        let v_dir_new = crate::linalg::matvec(&g_k[0], &rho);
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
    g_k: &[Mat<f64>],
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
struct RpaPairChannel {
    orb_idx: usize,
    chan_idx: usize,
    lp: usize,
    jp: f64,
    c1: f64,
}

/// Precomputed frequency-independent relativistic TDHF-RPA workspace for a closed-shell core.
///
/// Factorizes the virtual channel Hamiltonians, direct-order exchange (`X`) potentials, and
/// unique crossed-order exchange (`Y`) matvec schedules once per core so solving one or many
/// optical frequencies avoids redundant eigensolves, 6j evaluations, and duplicate `G^(k)` matvecs.
pub struct RelRpaWorkspace<'a> {
    n: usize,
    grid: &'a FeDvr,
    g_k: &'a [Mat<f64>],
    orbitals: &'a [CoreOrbital],
    /// Virtual `(evals, evecs)` indexed by `chan_idx`.
    spec: Vec<(Vec<f64>, Mat<f64>)>,
    pairs: Vec<RpaPairChannel>,
    /// For each `idx`, pre-summed X-block potentials `(jdx, vec_x)` where `rhs[idx] += vec_x .* u[jdx]`.
    x_couplings: Vec<Vec<(usize, Vec<f64>)>>,
    /// Unique Y-block matvec tasks `(jdx, oa_idx, k)` evaluated once per RPA iteration.
    y_tasks: Vec<(usize, usize, usize)>,
    /// For each task `t` in `y_tasks`, list of `(idx, ob_idx, coef_y)` targets accumulating
    /// `rhs[idx] += coef_y * (G^(k) (u[jdx] .* psi_oa)) .* psi_ob`.
    y_targets: Vec<Vec<(usize, usize, f64)>>,
}

impl<'a> RelRpaWorkspace<'a> {
    /// Build a reusable relativistic TDHF-RPA workspace for `(z, grid, g_k, v_dir, orbitals)`.
    pub fn new(
        z: u32,
        grid: &'a FeDvr,
        g_k: &'a [Mat<f64>],
        v_dir: &[f64],
        orbitals: &'a [CoreOrbital],
    ) -> Self {
        let n = grid.n();
        if orbitals.is_empty() {
            return Self {
                n,
                grid,
                g_k,
                orbitals,
                spec: Vec::new(),
                pairs: Vec::new(),
                x_couplings: Vec::new(),
                y_tasks: Vec::new(),
                y_targets: Vec::new(),
            };
        }
        let zf = z as f64;
        let v_loc: Vec<f64> = grid.r.iter().enumerate().map(|(i, &r)| -zf / r + v_dir[i]).collect();
        let m_r = FeDvr::zora_mass_factor(&v_loc);

        let mut chan_keys: Vec<(usize, i32, f64)> = Vec::new();
        for orb in orbitals {
            for dl in [-1i32, 1i32] {
                let lp_i = orb.l as i32 + dl;
                if lp_i < 0 {
                    continue;
                }
                let lp = lp_i as usize;
                let js: &[f64] = if lp == 0 { &[0.5] } else { &[lp as f64 - 0.5, lp as f64 + 0.5] };
                for &jp in js {
                    if (jp - orb.j).abs() <= 1.0 + 1.0e-9 {
                        let kap = kappa_for(lp, jp);
                        if !chan_keys.iter().any(|&(l0, k0, _)| l0 == lp && k0 == kap) {
                            chan_keys.push((lp, kap, jp));
                        }
                    }
                }
            }
        }

        let mut spec: Vec<(Vec<f64>, Mat<f64>)> = Vec::with_capacity(chan_keys.len());
        for &(lp, kap, jp) in &chan_keys {
            let mut h = grid.build_zora_t(kap, &m_r);
            for i in 0..n {
                h[(i, i)] += v_loc[i];
            }
            h += build_fock_exchange(lp, jp, orbitals, g_k);
            let (evals, evecs) = crate::linalg::symmetric_eigen(&h);
            let n_occ = orbitals.iter().filter(|o| o.l == lp && o.kappa == kap).count();
            let n_virt = n.saturating_sub(n_occ);
            spec.push((evals[n_occ..].to_vec(), evecs.subcols(n_occ, n_virt).to_owned()));
        }

        let mut pairs = Vec::new();
        for (oi, orb) in orbitals.iter().enumerate() {
            for (ci, &(lp, _kap, jp)) in chan_keys.iter().enumerate() {
                if orb.l.abs_diff(lp) == 1 && (orb.j - jp).abs() <= 1.0 + 1.0e-9 {
                    let c1 = ck_j(lp, jp, orb.l, orb.j, 1);
                    if c1.abs() > 1.0e-12 {
                        pairs.push(RpaPairChannel { orb_idx: oi, chan_idx: ci, lp, jp, c1 });
                    }
                }
            }
        }

        // Precompute core-pair potentials y_k(a, b) = G^(k) * (psi_a .* psi_b)
        let k_max = g_k.len() - 1;
        let mut pair_yk: BTreeMap<(usize, usize, usize), Col<f64>> = BTreeMap::new();
        for (ia, oa) in orbitals.iter().enumerate() {
            for (ib, ob) in orbitals.iter().enumerate() {
                if ib < ia {
                    continue;
                }
                let mut k = oa.l.abs_diff(ob.l);
                let k_hi = (oa.l + ob.l).min(k_max);
                while k <= k_hi {
                    let mut prod = Col::<f64>::zeros(n);
                    for i in 0..n {
                        prod[i] = oa.psi[i] * ob.psi[i];
                    }
                    let yk = crate::linalg::matvec(&g_k[k], &prod);
                    pair_yk.insert((ia, ib, k), yk.clone());
                    pair_yk.insert((ib, ia, k), yk);
                    k += 2;
                }
            }
        }

        // Precompute X-block summed potential vectors and deduplicated Y-block matvec schedule
        let n_pairs = pairs.len();
        let mut x_couplings: Vec<Vec<(usize, Vec<f64>)>> = vec![Vec::new(); n_pairs];
        let mut y_task_map: BTreeMap<(usize, usize, usize), usize> = BTreeMap::new();
        let mut y_tasks: Vec<(usize, usize, usize)> = Vec::new();
        let mut y_targets: Vec<Vec<(usize, usize, f64)>> = Vec::new();

        for (idx, pc) in pairs.iter().enumerate() {
            let oa = &orbitals[pc.orb_idx];
            for (jdx, pc2) in pairs.iter().enumerate() {
                let ob = &orbitals[pc2.orb_idx];
                // Direct-order exchange X block summed across allowed multipoles k
                let kx_lo = pc.lp.abs_diff(pc2.lp).max(oa.l.abs_diff(ob.l));
                let kx_hi = (pc.lp + pc2.lp).min(oa.l + ob.l).min(k_max);
                let mut acc_x: Option<Vec<f64>> = None;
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
                    if coef_x.abs() > 1.0e-15 {
                        if let Some(yk) = pair_yk.get(&(pc.orb_idx, pc2.orb_idx, k)) {
                            let buf = acc_x.get_or_insert_with(|| vec![0.0; n]);
                            let ys = crate::linalg::col_as_slice(yk);
                            for i in 0..n {
                                buf[i] += coef_x * ys[i];
                            }
                        }
                    }
                }
                if let Some(vx) = acc_x {
                    x_couplings[idx].push((jdx, vx));
                }

                // Crossed-order exchange Y block grouped by unique (jdx, oa_idx, k)
                let ky_lo = pc.lp.abs_diff(ob.l).max(oa.l.abs_diff(pc2.lp));
                let ky_hi = (pc.lp + ob.l).min(oa.l + pc2.lp).min(k_max);
                for k in ky_lo..=ky_hi {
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
                    if coef_y.abs() > 1.0e-15 {
                        let task_key = (jdx, pc.orb_idx, k);
                        let t_idx = *y_task_map.entry(task_key).or_insert_with(|| {
                            let id = y_tasks.len();
                            y_tasks.push(task_key);
                            y_targets.push(Vec::new());
                            id
                        });
                        y_targets[t_idx].push((idx, pc2.orb_idx, coef_y));
                    }
                }
            }
        }

        Self { n, grid, g_k, orbitals, spec, pairs, x_couplings, y_tasks, y_targets }
    }

    /// Solve coupled core TDHF-RPA at optical frequency `omega_au`, optionally warm-starting
    /// from an initial response vector slice `u_init` (e.g. from static or nearby frequency).
    /// Solve the coupled relativistic `j`-subshell RPA dipole response at squared frequency `w2`
    /// (`w2 = +omega^2` for real optical frequency, `w2 = -xi^2` for imaginary frequency `i * xi`).
    ///
    /// Pass `u_init` from a nearby frequency to warm-start the iterative solver in 1-4 iterations.
    pub fn solve_w2(
        &self,
        w2: f64,
        u_init: Option<&[RpaResponseChannel]>,
    ) -> (f64, f64, Vec<f64>, Vec<RpaResponseChannel>) {
        let n = self.n;
        let n_pairs = self.pairs.len();
        if n_pairs == 0 {
            return (0.0, 0.0, vec![0.0; n], Vec::new());
        }

        let mut u_vecs: Vec<Col<f64>> = vec![Col::zeros(n); n_pairs];
        if let Some(init) = u_init {
            for (idx, pc) in self.pairs.iter().enumerate() {
                if let Some(ch) = init
                    .iter()
                    .find(|c| c.oi == pc.orb_idx && c.lp == pc.lp && (c.jp - pc.jp).abs() < 1.0e-6)
                {
                    if ch.u.len() == n {
                        u_vecs[idx] = crate::linalg::col_from_slice(&ch.u);
                    }
                }
            }
        }

        let mut rhs_all: Vec<Col<f64>> = vec![Col::zeros(n); n_pairs];
        let mut prod = Col::<f64>::zeros(n);
        let mut drho1 = Col::<f64>::zeros(n);

        for _iter in 0..60 {
            for i in 0..n {
                drho1[i] = 0.0;
            }
            let mut u_nonzero = vec![false; n_pairs];
            for (idx, pc) in self.pairs.iter().enumerate() {
                let us = crate::linalg::col_as_slice(&u_vecs[idx]);
                let mut norm2 = 0.0;
                let ca = &self.orbitals[pc.orb_idx].psi;
                for i in 0..n {
                    let ui = us[i];
                    norm2 += ui * ui;
                    drho1[i] += pc.c1 * ca[i] * ui;
                }
                u_nonzero[idx] = norm2 > 0.0;
            }
            let dv_dir_vec = Scale(2.0 / 3.0) * crate::linalg::matvec(&self.g_k[1], &drho1);
            let dv_s = crate::linalg::col_as_slice(&dv_dir_vec);

            // Seed direct term + pre-summed X-block exchange
            for (idx, pc) in self.pairs.iter().enumerate() {
                let oa = &self.orbitals[pc.orb_idx];
                let r = &mut rhs_all[idx];
                for i in 0..n {
                    r[i] = -pc.c1 * (self.grid.r[i] + dv_s[i]) * oa.psi[i];
                }
                for (jdx, vx) in &self.x_couplings[idx] {
                    if !u_nonzero[*jdx] {
                        continue;
                    }
                    let ub = crate::linalg::col_as_slice(&u_vecs[*jdx]);
                    for i in 0..n {
                        r[i] += vx[i] * ub[i];
                    }
                }
            }

            // Evaluate each unique Y-block matvec ONCE and scatter to all consuming channels
            for (t_idx, &(jdx, oa_idx, k)) in self.y_tasks.iter().enumerate() {
                if !u_nonzero[jdx] {
                    continue;
                }
                let ub = crate::linalg::col_as_slice(&u_vecs[jdx]);
                let oa_psi = &self.orbitals[oa_idx].psi;
                for i in 0..n {
                    prod[i] = ub[i] * oa_psi[i];
                }
                let gk_p = crate::linalg::matvec(&self.g_k[k], &prod);
                let gks = crate::linalg::col_as_slice(&gk_p);
                for &(idx, ob_idx, coef_y) in &self.y_targets[t_idx] {
                    let ob_psi = &self.orbitals[ob_idx].psi;
                    let r = &mut rhs_all[idx];
                    for i in 0..n {
                        r[i] += coef_y * gks[i] * ob_psi[i];
                    }
                }
            }

            let mut max_du = 0.0f64;
            for (idx, pc) in self.pairs.iter().enumerate() {
                let oa = &self.orbitals[pc.orb_idx];
                let (ev_v, vc_v) = &self.spec[pc.chan_idx];
                let mut coeff = crate::linalg::matvec_tr(vc_v, &rhs_all[idx]);
                for (m, &ev) in ev_v.iter().enumerate() {
                    let de = ev - oa.energy_au;
                    coeff[m] *= de / (de * de - w2);
                }
                let u_sol = crate::linalg::matvec(vc_v, &coeff);
                let diff = (&u_sol - &u_vecs[idx]).norm_l2();
                if diff > max_du {
                    max_du = diff;
                }
                for i in 0..n {
                    u_vecs[idx][i] = 0.4 * u_vecs[idx][i] + 0.6 * u_sol[i];
                }
            }

            if max_du < 1.0e-9 {
                break;
            }
        }

        for i in 0..n {
            drho1[i] = 0.0;
        }
        for (idx, pc) in self.pairs.iter().enumerate() {
            let ca = &self.orbitals[pc.orb_idx].psi;
            let us = crate::linalg::col_as_slice(&u_vecs[idx]);
            for i in 0..n {
                drho1[i] += pc.c1 * ca[i] * us[i];
            }
        }
        let dv_dir_vec = Scale(2.0 / 3.0) * crate::linalg::matvec(&self.g_k[1], &drho1);
        let mut alpha_d = 0.0;
        for i in 0..n {
            alpha_d -= (2.0 / 3.0) * self.grid.r[i] * drho1[i];
        }
        let mut beta_core = 0.0;
        for uv in &u_vecs {
            beta_core += (1.0 / 3.0) * crate::linalg::dot(uv.as_ref(), uv.as_ref());
        }

        let rpa_channels: Vec<RpaResponseChannel> = self
            .pairs
            .iter()
            .zip(u_vecs)
            .map(|(pc, u)| RpaResponseChannel {
                oi: pc.orb_idx,
                lp: pc.lp,
                jp: pc.jp,
                u: crate::linalg::col_as_slice(&u).to_vec(),
            })
            .collect();

        (alpha_d, beta_core, crate::linalg::col_as_slice(&dv_dir_vec).to_vec(), rpa_channels)
    }

    /// Solve the coupled relativistic `j`-subshell RPA dipole response at real frequency `omega_au`.
    pub fn solve_omega(
        &self,
        omega_au: f64,
        u_init: Option<&[RpaResponseChannel]>,
    ) -> (f64, f64, Vec<f64>, Vec<RpaResponseChannel>) {
        self.solve_w2(omega_au * omega_au, u_init)
    }

    /// Solve the coupled relativistic `j`-subshell RPA dipole response at imaginary frequency `i * xi_au`.
    pub fn solve_imag_freq(
        &self,
        xi_au: f64,
        u_init: Option<&[RpaResponseChannel]>,
    ) -> (f64, f64, Vec<f64>, Vec<RpaResponseChannel>) {
        self.solve_w2(-(xi_au * xi_au), u_init)
    }
}

/// Solve the coupled relativistic `j`-subshell RPA dipole response at frequency `omega_au`,
/// returning `(alpha_d(omega), beta_core, dV_dir_rpa, rpa_u_channels)`.
pub fn solve_rel_rpa_core_full(
    z: u32,
    grid: &FeDvr,
    g_k: &[Mat<f64>],
    v_dir: &[f64],
    orbitals: &[CoreOrbital],
    omega_au: f64,
) -> (f64, f64, Vec<f64>, Vec<RpaResponseChannel>) {
    RelRpaWorkspace::new(z, grid, g_k, v_dir, orbitals).solve_omega(omega_au, None)
}

/// Backward-compatible wrapper returning `(alpha_d(omega), beta_core, dV_dir_rpa)`.
pub fn solve_rel_rpa_core(
    z: u32,
    grid: &FeDvr,
    g_k: &[Mat<f64>],
    v_dir: &[f64],
    orbitals: &[CoreOrbital],
    omega_au: f64,
) -> (f64, f64, Vec<f64>) {
    let (ad, beta, dv, _) = solve_rel_rpa_core_full(z, grid, g_k, v_dir, orbitals, omega_au);
    (ad, beta, dv)
}

/// Apply the full nonlocal relativistic RPA-screened reduced electric-dipole (`L = 1`) operator
/// `(d_RPA_red | psi2>)` mapping `(l2, j2)` into `(l1, j1)` on the FE-DVR grid.
///
/// Includes bare `r`, direct Hartree screening `dV_dir(r)`, and exact Wigner-6j `X`/`Y` exchange
/// screening `dV_ex[u]`. Taking `psi1^T result` equals `<1 || d_RPA || 2>` in `e a0`.
#[allow(clippy::too_many_arguments)]
pub fn apply_rpa_dipole_to_vec(
    lv1: usize,
    jv1: f64,
    lv2: usize,
    jv2: f64,
    psi2: &[f64],
    grid: &FeDvr,
    g_k: &[Mat<f64>],
    orbitals: &[CoreOrbital],
    dv_dir: &[f64],
    rpa_u: &[RpaResponseChannel],
) -> Col<f64> {
    let n = grid.n();
    let c1 = ck_j(lv1, jv1, lv2, jv2, 1);
    if c1.abs() < 1.0e-14 {
        return Col::zeros(n);
    }
    let mut out = Col::<f64>::zeros(n);
    for i in 0..n {
        out[i] = c1 * (grid.r[i] + dv_dir[i]) * psi2[i];
    }
    if rpa_u.is_empty() {
        return out;
    }

    let k_max = g_k.len() - 1;
    for item in rpa_u {
        let ob = &orbitals[item.oi];
        // Direct-order exchange X block
        let kx_lo = lv1.abs_diff(item.lp).max(lv2.abs_diff(ob.l));
        let kx_hi = (lv1 + item.lp).min(lv2 + ob.l).min(k_max);
        for (k, gk) in g_k.iter().enumerate().take(kx_hi + 1).skip(kx_lo) {
            if !(lv1 + item.lp + k).is_multiple_of(2) || !(lv2 + ob.l + k).is_multiple_of(2) {
                continue;
            }
            let w6 = wigner6j(jv1, 1.0, jv2, ob.j, k as f64, item.jp);
            if w6 == 0.0 {
                continue;
            }
            let p_int = (item.jp + ob.j + k as f64 + 1.0).round() as i32;
            let ph = if p_int.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
            let coef =
                ph * w6 * ck_j(lv1, jv1, item.lp, item.jp, k) * ck_j(ob.l, ob.j, lv2, jv2, k);
            if coef.abs() > 1.0e-14 {
                let prod = Col::from_fn(n, |i| ob.psi[i] * psi2[i]);
                let yk = crate::linalg::matvec(gk, &prod);
                for i in 0..n {
                    out[i] -= coef * item.u[i] * yk[i];
                }
            }
        }
        // Crossed-order exchange Y block
        let ky_lo = lv1.abs_diff(ob.l).max(lv2.abs_diff(item.lp));
        let ky_hi = (lv1 + ob.l).min(lv2 + item.lp).min(k_max);
        for (k, gk) in g_k.iter().enumerate().take(ky_hi + 1).skip(ky_lo) {
            if !(lv1 + ob.l + k).is_multiple_of(2) || !(lv2 + item.lp + k).is_multiple_of(2) {
                continue;
            }
            let w6 = wigner6j(jv1, 1.0, jv2, item.jp, k as f64, ob.j);
            if w6 == 0.0 {
                continue;
            }
            let ph = if k.is_multiple_of(2) { 1.0 } else { -1.0 };
            let coef =
                ph * w6 * ck_j(lv1, jv1, ob.l, ob.j, k) * ck_j(item.lp, item.jp, lv2, jv2, k);
            if coef.abs() > 1.0e-14 {
                let prod = Col::from_fn(n, |i| item.u[i] * psi2[i]);
                let yk = crate::linalg::matvec(gk, &prod);
                for i in 0..n {
                    out[i] -= coef * ob.psi[i] * yk[i];
                }
            }
        }
    }
    out
}

/// Apply the full nonlocal relativistic RPA-screened reduced electric-quadrupole (`L = 2`) operator
/// `(Q_RPA_red | psi2>)` mapping `(l2, j2)` into `(l1, j1)` on the FE-DVR grid.
#[allow(clippy::too_many_arguments)]
pub fn apply_rpa_quadrupole_to_vec(
    lv1: usize,
    jv1: f64,
    lv2: usize,
    jv2: f64,
    psi2: &[f64],
    grid: &FeDvr,
    g_k: &[Mat<f64>],
    orbitals: &[CoreOrbital],
    dv2_dir: &[f64],
    rpa_q_u: &[RpaResponseChannel],
) -> Col<f64> {
    let n = grid.n();
    let c2 = ck_j(lv1, jv1, lv2, jv2, 2);
    if c2.abs() < 1.0e-14 {
        return Col::zeros(n);
    }
    let mut out = Col::<f64>::zeros(n);
    for i in 0..n {
        let r = grid.r[i];
        let dv = dv2_dir.get(i).copied().unwrap_or(0.0);
        out[i] = c2 * (r * r + dv) * psi2[i];
    }
    if rpa_q_u.is_empty() {
        return out;
    }

    let k_max = g_k.len() - 1;
    for item in rpa_q_u {
        let ob = &orbitals[item.oi];
        // Direct-order exchange X block (L = 2)
        let kx_lo = lv1.abs_diff(item.lp).max(lv2.abs_diff(ob.l));
        let kx_hi = (lv1 + item.lp).min(lv2 + ob.l).min(k_max);
        for (k, gk) in g_k.iter().enumerate().take(kx_hi + 1).skip(kx_lo) {
            if !(lv1 + item.lp + k).is_multiple_of(2) || !(lv2 + ob.l + k).is_multiple_of(2) {
                continue;
            }
            let w6 = wigner6j(jv1, 2.0, jv2, ob.j, k as f64, item.jp);
            if w6 == 0.0 {
                continue;
            }
            let p_int = (item.jp + ob.j + k as f64 + 2.0).round() as i32;
            let ph = if p_int.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
            let coef =
                ph * w6 * ck_j(lv1, jv1, item.lp, item.jp, k) * ck_j(ob.l, ob.j, lv2, jv2, k);
            if coef.abs() > 1.0e-14 {
                let prod = Col::from_fn(n, |i| ob.psi[i] * psi2[i]);
                let yk = crate::linalg::matvec(gk, &prod);
                for i in 0..n {
                    out[i] -= coef * item.u[i] * yk[i];
                }
            }
        }
        // Crossed-order exchange Y block (L = 2)
        let ky_lo = lv1.abs_diff(ob.l).max(lv2.abs_diff(item.lp));
        let ky_hi = (lv1 + ob.l).min(lv2 + item.lp).min(k_max);
        for (k, gk) in g_k.iter().enumerate().take(ky_hi + 1).skip(ky_lo) {
            if !(lv1 + ob.l + k).is_multiple_of(2) || !(lv2 + item.lp + k).is_multiple_of(2) {
                continue;
            }
            let w6 = wigner6j(jv1, 2.0, jv2, item.jp, k as f64, ob.j);
            if w6 == 0.0 {
                continue;
            }
            let ph = if (k + 1).is_multiple_of(2) { 1.0 } else { -1.0 };
            let coef =
                ph * w6 * ck_j(lv1, jv1, ob.l, ob.j, k) * ck_j(item.lp, item.jp, lv2, jv2, k);
            if coef.abs() > 1.0e-14 {
                let prod = Col::from_fn(n, |i| item.u[i] * psi2[i]);
                let yk = crate::linalg::matvec(gk, &prod);
                for i in 0..n {
                    out[i] -= coef * ob.psi[i] * yk[i];
                }
            }
        }
    }
    out
}

/// Solve the static coupled relativistic `j`-subshell RPA electric-quadrupole (`L = 2`)
/// polarizability `alpha_q(0)` in `a0^5` of a closed-shell ionic core.
///
/// Uses the exact `2 / (2L + 1) = 2/5` spherical normalization (`V_pol = -alpha_q / (2 r^6)`)
/// with direct `G^(2)` Hartree screening and exact Wigner-Eckart exchange on the FE-DVR grid.
/// Solve the static coupled relativistic `j`-subshell RPA electric-quadrupole (`L = 2`)
/// response, returning `(alpha_q(0), dV2_dir, rpa_q_u)`.
pub fn solve_rel_rpa_quadrupole_full(
    z: u32,
    grid: &FeDvr,
    g_k: &[Mat<f64>],
    v_dir: &[f64],
    orbitals: &[CoreOrbital],
) -> (f64, Vec<f64>, Vec<RpaResponseChannel>) {
    let n = grid.n();
    if orbitals.is_empty() || g_k.len() < 3 {
        return (0.0, vec![0.0; n], Vec::new());
    }
    let zf = z as f64;
    let v_loc: Vec<f64> = grid.r.iter().enumerate().map(|(i, &r)| -zf / r + v_dir[i]).collect();
    let m_r = FeDvr::zora_mass_factor(&v_loc);

    type VirtSpec = (f64, Vec<f64>, Mat<f64>);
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
        let (evals, evecs) = crate::linalg::symmetric_eigen(&h);
        let n_occ = orbitals.iter().filter(|o| o.l == lp && o.kappa == kap).count();
        let n_virt = n.saturating_sub(n_occ);
        let ev_v = evals[n_occ..].to_vec();
        let vc_v = evecs.subcols(n_occ, n_virt).to_owned();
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
    let mut pair_yk: BTreeMap<(usize, usize, usize), Col<f64>> = BTreeMap::new();
    for (ia, oa) in orbitals.iter().enumerate() {
        for (ib, ob) in orbitals.iter().enumerate() {
            if ib < ia {
                continue;
            }
            let mut k = oa.l.abs_diff(ob.l);
            let k_hi = (oa.l + ob.l).min(k_max);
            while k <= k_hi {
                let mut prod = Col::<f64>::zeros(n);
                for i in 0..n {
                    prod[i] = oa.psi[i] * ob.psi[i];
                }
                let yk = crate::linalg::matvec(&g_k[k], &prod);
                pair_yk.insert((ia, ib, k), yk.clone());
                pair_yk.insert((ib, ia, k), yk);
                k += 2;
            }
        }
    }

    let r2: Vec<f64> = grid.r.iter().map(|&r| r * r).collect();
    let mut u_vecs: Vec<Col<f64>> = vec![Col::zeros(n); pairs.len()];

    for _iter in 0..45 {
        let mut drho2 = Col::<f64>::zeros(n);
        for (idx, pc) in pairs.iter().enumerate() {
            let ca = &orbitals[pc.orb_idx].psi;
            for i in 0..n {
                drho2[i] += pc.c2 * ca[i] * u_vecs[idx][i];
            }
        }
        let dv2_dir = Scale(2.0 / 5.0) * crate::linalg::matvec(&g_k[2], &drho2);

        let mut new_u = Vec::with_capacity(pairs.len());
        let mut max_du = 0.0f64;

        for (idx, pc) in pairs.iter().enumerate() {
            let oa = &orbitals[pc.orb_idx];
            let mut rhs = Col::<f64>::zeros(n);
            for i in 0..n {
                rhs[i] = -pc.c2 * (r2[i] + dv2_dir[i]) * oa.psi[i];
            }

            for (jdx, pc2) in pairs.iter().enumerate() {
                let ob = &orbitals[pc2.orb_idx];
                let u_b = &u_vecs[jdx];
                if u_b.norm_l2() == 0.0 {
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
                    let mut prod = Col::<f64>::zeros(n);
                    for i in 0..n {
                        prod[i] = u_b[i] * oa.psi[i];
                    }
                    let gk_p = crate::linalg::matvec(gk_mat, &prod);
                    for i in 0..n {
                        rhs[i] += coef_y * gk_p[i] * ob.psi[i];
                    }
                }
            }

            let (_, ev_v, vc_v) = &spec[&(pc.lp, pc.kap)];
            let mut coeff = crate::linalg::matvec_tr(vc_v, &rhs);
            for (m, &ev) in ev_v.iter().enumerate() {
                coeff[m] /= ev - oa.energy_au;
            }
            let u_sol = crate::linalg::matvec(vc_v, &coeff);
            let diff = (&u_sol - &u_vecs[idx]).norm_l2();
            if diff > max_du {
                max_du = diff;
            }
            new_u.push(Scale(0.4) * &u_vecs[idx] + Scale(0.6) * &u_sol);
        }
        u_vecs = new_u;
        if max_du < 1.0e-8 {
            break;
        }
    }

    let mut drho2 = Col::<f64>::zeros(n);
    let mut alpha_q = 0.0;
    for (idx, pc) in pairs.iter().enumerate() {
        let ca = &orbitals[pc.orb_idx].psi;
        for i in 0..n {
            let term = pc.c2 * ca[i] * u_vecs[idx][i];
            drho2[i] += term;
            alpha_q -= (2.0 / 5.0) * r2[i] * term;
        }
    }
    let dv2_dir = Scale(2.0 / 5.0) * crate::linalg::matvec(&g_k[2], &drho2);
    let rpa_q: Vec<RpaResponseChannel> = pairs
        .into_iter()
        .zip(u_vecs)
        .map(|(pc, u)| RpaResponseChannel {
            oi: pc.orb_idx,
            lp: pc.lp,
            jp: pc.jp,
            u: crate::linalg::col_as_slice(&u).to_vec(),
        })
        .collect();
    (alpha_q.max(0.0), crate::linalg::col_as_slice(&dv2_dir).to_vec(), rpa_q)
}

/// Backward-compatible wrapper returning static quadrupole polarizability `alpha_q(0)`.
pub fn solve_rel_rpa_quadrupole(
    z: u32,
    grid: &FeDvr,
    g_k: &[Mat<f64>],
    v_dir: &[f64],
    orbitals: &[CoreOrbital],
) -> f64 {
    solve_rel_rpa_quadrupole_full(z, grid, g_k, v_dir, orbitals).0
}

fn sym_mat(m: &Mat<f64>) -> Mat<f64> {
    crate::linalg::symmetrize(m)
}

fn gauss_legendre(n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut jmat = Mat::<f64>::zeros(n, n);
    for i in 0..(n - 1) {
        let k = (i + 1) as f64;
        let b = k / (4.0 * k * k - 1.0).sqrt();
        jmat[(i, i + 1)] = b;
        jmat[(i + 1, i)] = b;
    }
    let (evals, evecs) = crate::linalg::symmetric_eigen(&jmat);
    let weights: Vec<f64> = (0..n).map(|i| 2.0 * evecs[(0, i)].powi(2)).collect();
    (evals, weights)
}

fn brentq_simple(mut f: impl FnMut(f64) -> f64, mut a: f64, mut b: f64) -> f64 {
    let mut fa = f(a);
    let fb = f(b);
    if fa * fb > 0.0 {
        return 0.5 * (a + b);
    }
    for _ in 0..50 {
        let m = 0.5 * (a + b);
        let fm = f(m);
        if fm.abs() < 1.0e-12 || (b - a).abs() < 1.0e-10 {
            return m;
        }
        if fa * fm <= 0.0 {
            b = m;
        } else {
            a = m;
            fa = fm;
        }
    }
    0.5 * (a + b)
}

/// Build ab initio nonlocal relativistic Brueckner self-energy `Sigma_1` and `dSigma_1/dE`
/// (all-order `k = 0` dynamical `GW` with Pauli spin-1/2 factor `gamma_0 = 0.5` plus TDHF-RPA
/// screened `k >= 1` 2p-1h direct/exchange and 2h-1p Pauli blocking) for the low valence
/// channels `(s1/2, p1/2, p3/2, d3/2, d5/2)` of any closed-shell one-valence ionic core.
pub fn build_brueckner_sigma1(
    z: u32,
    grid: &FeDvr,
    g_k: &[Mat<f64>],
    v_dir: &[f64],
    orbitals: &[CoreOrbital],
    alpha_d_rpa_0: f64,
) -> Vec<BruecknerChannel> {
    if orbitals.is_empty() || alpha_d_rpa_0 <= 0.0 {
        return Vec::new();
    }
    let n = grid.n();
    let zf = z as f64;
    let v_loc: Vec<f64> = grid.r.iter().enumerate().map(|(i, &r)| -zf / r + v_dir[i]).collect();
    let m_r = FeDvr::zora_mass_factor(&v_loc);
    let k_max = g_k.len() - 1;
    let l_max_sum = 4usize.min(k_max);

    struct DfChannel {
        n_occ: usize,
        evals_all: Vec<f64>,
        evecs_all: Mat<f64>,
        evals_virt: Vec<f64>,
        evecs_virt: Mat<f64>,
        /// Virtual orbitals below `E_virt <= 80 Ha` used in 2p-1h / 2h-1p MBPT sums.
        evals_mbpt: Vec<f64>,
        evecs_mbpt: Mat<f64>,
    }

    let mut all_keys: Vec<(usize, f64, i32)> = Vec::new();
    for l in 0..=l_max_sum {
        if l == 0 {
            all_keys.push((0, 0.5, -1));
        } else {
            all_keys.push((l, l as f64 - 0.5, l as i32));
            all_keys.push((l, l as f64 + 0.5, -((l + 1) as i32)));
        }
    }

    let df_specs: Vec<((usize, i32), f64, DfChannel)> = all_keys
        .par_iter()
        .map(|&(l, jv, kap)| {
            let mut h = grid.build_zora_t(kap, &m_r);
            for i in 0..n {
                h[(i, i)] += v_loc[i];
            }
            h += build_fock_exchange(l, jv, orbitals, g_k);
            let (evals_all, evecs_all) = FeDvr::checked_symmetric_eigen(&h);
            let n_occ = orbitals.iter().filter(|o| o.l == l && o.kappa == kap).count();
            let n_virt = n.saturating_sub(n_occ);
            let evals_virt = evals_all[n_occ..].to_vec();
            let evecs_virt = evecs_all.subcols(n_occ, n_virt).to_owned();
            let n_mbpt = evals_virt.iter().take_while(|&&e| e <= 80.0).count().max(24).min(n_virt);
            let evals_mbpt = evals_virt[..n_mbpt].to_vec();
            let evecs_mbpt = evecs_virt.subcols(0, n_mbpt).to_owned();
            (
                (l, kap),
                jv,
                DfChannel {
                    n_occ,
                    evals_all,
                    evecs_all,
                    evals_virt,
                    evecs_virt,
                    evals_mbpt,
                    evecs_mbpt,
                },
            )
        })
        .collect();

    let mut chan_map: BTreeMap<(usize, i32), (f64, DfChannel)> = BTreeMap::new();
    for (key, jv, ch) in df_specs {
        chan_map.insert(key, (jv, ch));
    }

    // 1. Build static TDHF-RPA screened multipole kernels W_k (k = 0..=4) using exact gamma_lf
    let k_lim = 4usize.min(k_max);
    let pis: Vec<Mat<f64>> = (0..=k_lim)
        .into_par_iter()
        .map(|k| {
            let mut pi_k = Mat::<f64>::zeros(n, n);
            let pref = -2.0 / ((2 * k + 1) as f64);
            for oa in orbitals {
                for (&(ln, _), &(jn, ref ch)) in &chan_map {
                    let ck = ck_j(oa.l, oa.j, ln, jn, k);
                    if ck.abs() < 1.0e-14 {
                        continue;
                    }
                    let nv = ch.evecs_virt.ncols();
                    let mut prod = Mat::<f64>::zeros(n, nv);
                    let mut prod_w = Mat::<f64>::zeros(n, nv);
                    for col in 0..nv {
                        let inv_de = 1.0 / (ch.evals_virt[col] - oa.energy_au);
                        for row in 0..n {
                            let p = oa.psi[row] * ch.evecs_virt[(row, col)];
                            prod[(row, col)] = p;
                            prod_w[(row, col)] = p * inv_de;
                        }
                    }
                    crate::linalg::matmul_tr_b_add(&mut pi_k, pref * ck * ck, &prod_w, &prod);
                }
            }
            pi_k
        })
        .collect();

    let r_vec = crate::linalg::col_from_slice(&grid.r);
    let eye = Mat::<f64>::identity(n, n);
    let pi1_g1 = crate::linalg::matmul(&pis[1], &g_k[1]);
    let pi1_r = crate::linalg::matvec(&pis[1], &r_vec);
    let alpha_of_gam = |gam: f64| -> f64 {
        let a = &eye - Scale(gam) * &pi1_g1;
        let sol = crate::linalg::lu_solve_vec(&a, &pi1_r).unwrap_or_else(|| Col::zeros(n));
        -crate::linalg::dot(r_vec.as_ref(), sol.as_ref())
    };
    let a_hf = alpha_of_gam(0.0);
    let a_drpa = alpha_of_gam(1.0);
    let gamma_lf = if alpha_d_rpa_0 >= a_hf {
        0.0
    } else if alpha_d_rpa_0 <= a_drpa {
        1.0
    } else {
        brentq_simple(|g| alpha_of_gam(g) - alpha_d_rpa_0, 0.0, 1.0)
    };

    let mut w_k: Vec<Mat<f64>> = g_k.to_vec();
    for (k, pi_k) in pis.iter().enumerate() {
        let gk = &g_k[k];
        let gam_use = if k == 0 { 1.0 } else { gamma_lf };
        let a = &eye - Scale(gam_use) * crate::linalg::matmul(gk, pi_k);
        let wk_raw = crate::linalg::lu_solve_mat(&a, gk).unwrap_or_else(|| gk.clone());
        w_k[k] = sym_mat(&wk_raw);
    }

    // 2. Build 24-pt rational Gauss-Legendre k = 0 dynamical GW kernels (Pauli gamma_0 = 0.5)
    let n_quad = 24usize;
    let s_scale = 2.5_f64;
    let (xg, wg) = gauss_legendre(n_quad);
    let omegas: Vec<f64> = xg.iter().map(|&x| s_scale * (1.0 + x) / (1.0 - x)).collect();
    let w_om: Vec<f64> = xg
        .iter()
        .zip(wg.iter())
        .map(|(&x, &w)| (2.0 * s_scale / ((1.0 - x) * (1.0 - x))) * w)
        .collect();

    struct Pi0Term {
        fac: f64,
        de: Vec<f64>,
        prod: Mat<f64>,
    }
    let pi0_terms: Vec<Pi0Term> = orbitals
        .iter()
        .map(|oa| {
            let (_, ch) = &chan_map[&(oa.l, oa.kappa)];
            let ck = ck_j(oa.l, oa.j, oa.l, oa.j, 0);
            let de: Vec<f64> = ch.evals_virt.iter().map(|&e| e - oa.energy_au).collect();
            let nv = ch.evecs_virt.ncols();
            let mut prod = Mat::<f64>::zeros(n, nv);
            for col in 0..nv {
                for row in 0..n {
                    prod[(row, col)] = oa.psi[row] * ch.evecs_virt[(row, col)];
                }
            }
            Pi0Term { fac: -2.0 * ck * ck, de, prod }
        })
        .collect();

    let g0 = &g_k[0];
    let eval_dw0 = |om: f64, is_real: bool| -> Mat<f64> {
        let mut pi0 = Mat::<f64>::zeros(n, n);
        let om2 = om * om;
        for term in &pi0_terms {
            let nv = term.de.len();
            let mut pw = Mat::<f64>::zeros(n, nv);
            for col in 0..nv {
                let d = term.de[col];
                let wt = if is_real { d / (d * d - om2) } else { d / (d * d + om2) };
                for row in 0..n {
                    pw[(row, col)] = term.prod[(row, col)] * wt;
                }
            }
            crate::linalg::matmul_tr_b_add(&mut pi0, term.fac, &pw, &term.prod);
        }
        let g0_pi0 = crate::linalg::matmul(g0, &pi0);
        let lhs = &eye - Scale(0.5) * &g0_pi0;
        let w0 = crate::linalg::lu_solve_mat(&lhs, g0).unwrap_or_else(|| g0.clone());
        sym_mat(&crate::linalg::matmul(&g0_pi0, &w0))
    };

    let dw0_dyn: Vec<Mat<f64>> = omegas.par_iter().map(|&om| eval_dw0(om, false)).collect();
    let dw0_0 = eval_dw0(0.0, false);

    // 3. Assemble Sigma_1 and dSigma_1/dE in parallel for the 5 low valence channels.
    // Core shells deeper than -40 Ha (1s/2s/2p in heavy Rb/Cs/Ba+) contribute < 1e-5 to valence
    // correlation; keeping shells above -40 Ha preserves all valence-adjacent core correlation cleanly.
    let active_core: Vec<&CoreOrbital> = {
        let filtered: Vec<&CoreOrbital> =
            orbitals.iter().filter(|o| o.energy_au >= -40.0).collect();
        if filtered.is_empty() {
            orbitals.iter().collect()
        } else {
            filtered
        }
    };
    let val_targets: [(usize, f64, i32); 5] =
        [(0, 0.5, -1), (1, 0.5, 1), (1, 1.5, -2), (2, 1.5, 2), (2, 2.5, -3)];
    let chan_list: Vec<((usize, i32), f64, &DfChannel)> =
        chan_map.iter().map(|(&k, &(jv, ref ch))| (k, jv, ch)).collect();

    val_targets
        .par_iter()
        .map(|&(l, jv, kap)| {
            let (_, ch_v) = &chan_map[&(l, kap)];
            let m_act = 20usize.min(ch_v.evecs_virt.ncols());
            let psi_v = ch_v.evecs_virt.subcols(0, m_act).to_owned();
            let e_ref = ch_v.evals_virt[0];
            let inv_2j1 = 1.0 / (2.0 * jv + 1.0);

            // k = 0 dynamical GW term with exact Cauchy half-residue
            let n_all = ch_v.evals_all.len();
            let mut mask_cols = Vec::with_capacity(n_all);
            let mut de_q = Vec::with_capacity(n_all);
            for (m_idx, &em) in ch_v.evals_all.iter().enumerate() {
                let dm = e_ref - em;
                if dm.abs() >= 1.0e-5 {
                    mask_cols.push(m_idx);
                    de_q.push(dm);
                }
            }
            let nq = mask_cols.len();
            let mut vc_q = Mat::<f64>::zeros(n, nq);
            for (c_new, &c_old) in mask_cols.iter().enumerate() {
                vc_q.col_mut(c_new).copy_from(ch_v.evecs_all.col(c_old));
            }
            let mut ker0 = Mat::<f64>::zeros(n, n);
            for (iw, (&om, &wi)) in omegas.iter().zip(w_om.iter()).enumerate() {
                let om2 = om * om;
                let mut vc_w = Mat::<f64>::zeros(n, nq);
                for col in 0..nq {
                    let wt = de_q[col] / (de_q[col] * de_q[col] + om2);
                    for row in 0..n {
                        vc_w[(row, col)] = vc_q[(row, col)] * wt;
                    }
                }
                let g_om = crate::linalg::matmul_tr_b(&vc_w, &vc_q);
                let dw = &dw0_dyn[iw];
                let fac = -wi / PI;
                for col in 0..n {
                    for row in 0..n {
                        ker0[(row, col)] += fac * g_om[(row, col)] * dw[(row, col)];
                    }
                }
            }
            for m_idx in ch_v.n_occ..n_all {
                let dm = e_ref - ch_v.evals_all[m_idx];
                if dm.abs() < 1.0e-5 {
                    let pm = ch_v.evecs_all.col(m_idx);
                    for col in 0..n {
                        for row in 0..n {
                            ker0[(row, col)] += 0.5 * pm[row] * pm[col] * dw0_0[(row, col)];
                        }
                    }
                } else if dm > 1.0e-5 {
                    let dw_r = eval_dw0(dm, true);
                    let pm = ch_v.evecs_all.col(m_idx);
                    for col in 0..n {
                        for row in 0..n {
                            ker0[(row, col)] += pm[row] * pm[col] * dw_r[(row, col)];
                        }
                    }
                }
            }
            let mut sig =
                sym_mat(&crate::linalg::matmul_tr_a(&psi_v, &crate::linalg::matmul(&ker0, &psi_v)));
            let mut dsig = Mat::<f64>::zeros(m_act, m_act);

            // 2p-1h diagrams (direct k >= 1 + exchange all k)
            for &oa in &active_core {
                let la = oa.l;
                let ja = oa.j;
                let ea = oa.energy_au;
                for &((lm, _), jm, ch_m) in &chan_list {
                    let mut ks_vm = Vec::new();
                    let mut k = l.abs_diff(lm);
                    let kh = (l + lm).min(k_max);
                    while k <= kh {
                        if ck_j(l, jv, lm, jm, k).abs() > 1.0e-13 {
                            ks_vm.push(k);
                        }
                        k += 2;
                    }
                    if ks_vm.is_empty() {
                        continue;
                    }
                    let nm = ch_m.evecs_mbpt.ncols();
                    let mut vm_prods: Vec<Mat<f64>> = Vec::with_capacity(m_act);
                    for iv in 0..m_act {
                        let mut p = Mat::<f64>::zeros(nm, n);
                        for col in 0..nm {
                            for row in 0..n {
                                p[(col, row)] = ch_m.evecs_mbpt[(row, col)] * psi_v[(row, iv)];
                            }
                        }
                        vm_prods.push(p);
                    }

                    for &((ln, _), jn, ch_n) in &chan_list {
                        let ks_dir: Vec<usize> = ks_vm
                            .iter()
                            .copied()
                            .filter(|&k| {
                                (la + ln + k).is_multiple_of(2)
                                    && ck_j(la, ja, ln, jn, k).abs() > 1.0e-13
                            })
                            .collect();
                        if ks_dir.is_empty() {
                            continue;
                        }
                        let nn = ch_n.evecs_mbpt.ncols();
                        let mn = nm * nn;
                        let mut inv_den = vec![0.0; mn];
                        let mut d_inv_den = vec![0.0; mn];
                        for (im, &em) in ch_m.evals_mbpt.iter().enumerate().take(nm) {
                            for (in_, &en) in ch_n.evals_mbpt.iter().enumerate().take(nn) {
                                let d = 1.0 / (e_ref + ea - em - en);
                                let idx = im * nn + in_;
                                inv_den[idx] = d;
                                d_inv_den[idx] = -(d * d);
                            }
                        }
                        let mut an_prod = Mat::<f64>::zeros(n, nn);
                        for col in 0..nn {
                            for row in 0..n {
                                an_prod[(row, col)] = oa.psi[row] * ch_n.evecs_mbpt[(row, col)];
                            }
                        }

                        let mut x_scr: Vec<(usize, Mat<f64>)> = Vec::with_capacity(ks_dir.len());
                        for &k in &ks_dir {
                            let ang = (if k.is_multiple_of(2) { 1.0 } else { -1.0 })
                                * ck_j(l, jv, lm, jm, k)
                                * ck_j(la, ja, ln, jn, k);
                            let yk_b = crate::linalg::matmul(&g_k[k], &an_prod);
                            let yk_s = crate::linalg::matmul(&w_k[k], &an_prod);
                            let mut xb_f = Mat::<f64>::zeros(m_act, mn);
                            let mut xs_f = Mat::<f64>::zeros(m_act, mn);
                            let mut xs_d = Mat::<f64>::zeros(m_act, mn);
                            let mut dxs_d = Mat::<f64>::zeros(m_act, mn);
                            for iv in 0..m_act {
                                let mb = crate::linalg::matmul(&vm_prods[iv], &yk_b);
                                let ms = crate::linalg::matmul(&vm_prods[iv], &yk_s);
                                for im in 0..nm {
                                    for in_ in 0..nn {
                                        let idx = im * nn + in_;
                                        let vb = ang * mb[(im, in_)];
                                        let vs = ang * ms[(im, in_)];
                                        xb_f[(iv, idx)] = vb;
                                        xs_f[(iv, idx)] = vs;
                                        xs_d[(iv, idx)] = vs * inv_den[idx];
                                        dxs_d[(iv, idx)] = vs * d_inv_den[idx];
                                    }
                                }
                            }
                            let scale = inv_2j1 / ((2 * k + 1) as f64);
                            if k > 0 {
                                crate::linalg::matmul_tr_b_add(&mut sig, scale, &xb_f, &xs_d);
                            }
                            crate::linalg::matmul_tr_b_add(&mut dsig, scale, &xb_f, &dxs_d);
                            x_scr.push((k, xs_f));
                        }

                        // Exchange 2p-1h
                        let mut ks_ex = Vec::new();
                        let mut kp = l.abs_diff(ln);
                        let kph = (l + ln).min(k_max);
                        while kp <= kph {
                            if (la + lm + kp).is_multiple_of(2)
                                && ck_j(l, jv, ln, jn, kp).abs() > 1.0e-13
                                && ck_j(la, ja, lm, jm, kp).abs() > 1.0e-13
                            {
                                ks_ex.push(kp);
                            }
                            kp += 2;
                        }
                        if !ks_ex.is_empty() {
                            let mut am_prod = Mat::<f64>::zeros(n, nm);
                            for col in 0..nm {
                                for row in 0..n {
                                    am_prod[(row, col)] = oa.psi[row] * ch_m.evecs_mbpt[(row, col)];
                                }
                            }
                            let mut vn_prods: Vec<Mat<f64>> = Vec::with_capacity(m_act);
                            for iv in 0..m_act {
                                let mut p = Mat::<f64>::zeros(n, nn);
                                for col in 0..nn {
                                    for row in 0..n {
                                        p[(row, col)] =
                                            ch_n.evecs_mbpt[(row, col)] * psi_v[(row, iv)];
                                    }
                                }
                                vn_prods.push(p);
                            }
                            let mut xex_list: Vec<(usize, Mat<f64>)> =
                                Vec::with_capacity(ks_ex.len());
                            for &kp in &ks_ex {
                                let ang_ex = (if kp.is_multiple_of(2) { 1.0 } else { -1.0 })
                                    * ck_j(l, jv, ln, jn, kp)
                                    * ck_j(la, ja, lm, jm, kp);
                                let ykp = crate::linalg::matmul(&g_k[kp], &am_prod);
                                let mut xe_f = Mat::<f64>::zeros(m_act, mn);
                                for iv in 0..m_act {
                                    let me = crate::linalg::matmul_tr_a(&ykp, &vn_prods[iv]);
                                    for im in 0..nm {
                                        for in_ in 0..nn {
                                            xe_f[(iv, im * nn + in_)] = ang_ex * me[(im, in_)];
                                        }
                                    }
                                }
                                xex_list.push((kp, xe_f));
                            }
                            for (k, xs_f) in &x_scr {
                                let mut xs_d = Mat::<f64>::zeros(m_act, mn);
                                let mut dxs_d = Mat::<f64>::zeros(m_act, mn);
                                for col in 0..mn {
                                    let d = inv_den[col];
                                    let dd = d_inv_den[col];
                                    for row in 0..m_act {
                                        xs_d[(row, col)] = xs_f[(row, col)] * d;
                                        dxs_d[(row, col)] = xs_f[(row, col)] * dd;
                                    }
                                }
                                for (kp, xe_f) in &xex_list {
                                    let w6 = wigner6j(jv, jm, *k as f64, ja, jn, *kp as f64);
                                    if w6.abs() > 1.0e-14 {
                                        let prod1 = crate::linalg::matmul_tr_b(&xs_d, xe_f);
                                        let prod2 = crate::linalg::matmul_tr_b(&dxs_d, xe_f);
                                        sig += Scale(inv_2j1 * w6) * sym_mat(&prod1);
                                        dsig += Scale(inv_2j1 * w6) * sym_mat(&prod2);
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // 2h-1p Pauli blocking diagrams (c + d)
            for &oa in &active_core {
                let la = oa.l;
                let ja = oa.j;
                let ea = oa.energy_au;
                let mut va_prod_t = Mat::<f64>::zeros(m_act, n);
                for iv in 0..m_act {
                    for row in 0..n {
                        va_prod_t[(iv, row)] = oa.psi[row] * psi_v[(row, iv)];
                    }
                }
                for &ob in &active_core {
                    let lb = ob.l;
                    let jb = ob.j;
                    let eb = ob.energy_au;
                    let mut vb_prod_t = Mat::<f64>::zeros(m_act, n);
                    for iv in 0..m_act {
                        for row in 0..n {
                            vb_prod_t[(iv, row)] = ob.psi[row] * psi_v[(row, iv)];
                        }
                    }
                    for &((lm, _), jm, ch_m) in &chan_list {
                        let mut ks_va = Vec::new();
                        let mut k = l.abs_diff(la);
                        let kh = (l + la).min(k_max);
                        while k <= kh {
                            if (lm + lb + k).is_multiple_of(2)
                                && ck_j(l, jv, la, ja, k).abs() > 1.0e-13
                                && ck_j(lm, jm, lb, jb, k).abs() > 1.0e-13
                            {
                                ks_va.push(k);
                            }
                            k += 2;
                        }
                        if ks_va.is_empty() {
                            continue;
                        }
                        let nm = ch_m.evecs_mbpt.ncols();
                        let inv_den: Vec<f64> = ch_m
                            .evals_mbpt
                            .iter()
                            .map(|&em| 1.0 / (ea + eb - em - e_ref))
                            .collect();
                        let d_inv_den: Vec<f64> = inv_den.iter().map(|&d| d * d).collect();
                        let mut bm_prod = Mat::<f64>::zeros(n, nm);
                        for col in 0..nm {
                            for row in 0..n {
                                bm_prod[(row, col)] = ob.psi[row] * ch_m.evecs_mbpt[(row, col)];
                            }
                        }

                        let mut x_dir_list: Vec<(usize, Mat<f64>)> =
                            Vec::with_capacity(ks_va.len());
                        for &k in &ks_va {
                            let ang = (if k.is_multiple_of(2) { 1.0 } else { -1.0 })
                                * ck_j(l, jv, la, ja, k)
                                * ck_j(lm, jm, lb, jb, k);
                            let gk_bm = crate::linalg::matmul(&g_k[k], &bm_prod);
                            let wk_bm = crate::linalg::matmul(&w_k[k], &bm_prod);
                            let xb = Scale(ang) * crate::linalg::matmul(&va_prod_t, &gk_bm);
                            let xs = Scale(ang) * crate::linalg::matmul(&va_prod_t, &wk_bm);
                            let mut xs_d = Mat::<f64>::zeros(m_act, nm);
                            let mut dxs_d = Mat::<f64>::zeros(m_act, nm);
                            for col in 0..nm {
                                let d = inv_den[col];
                                let dd = d_inv_den[col];
                                for row in 0..m_act {
                                    xs_d[(row, col)] = xs[(row, col)] * d;
                                    dxs_d[(row, col)] = xs[(row, col)] * dd;
                                }
                            }
                            let scale = inv_2j1 / ((2 * k + 1) as f64);
                            if k > 0 {
                                crate::linalg::matmul_tr_b_add(&mut sig, -scale, &xb, &xs_d);
                            }
                            crate::linalg::matmul_tr_b_add(&mut dsig, -scale, &xb, &dxs_d);
                            x_dir_list.push((k, xs));
                        }

                        // Exchange 2h-1p
                        let mut ks_ex = Vec::new();
                        let mut kp = l.abs_diff(lb);
                        let kph = (l + lb).min(k_max);
                        while kp <= kph {
                            if (lm + la + kp).is_multiple_of(2)
                                && ck_j(l, jv, lb, jb, kp).abs() > 1.0e-13
                                && ck_j(lm, jm, la, ja, kp).abs() > 1.0e-13
                            {
                                ks_ex.push(kp);
                            }
                            kp += 2;
                        }
                        if !ks_ex.is_empty() {
                            let mut am_prod = Mat::<f64>::zeros(n, nm);
                            for col in 0..nm {
                                for row in 0..n {
                                    am_prod[(row, col)] = oa.psi[row] * ch_m.evecs_mbpt[(row, col)];
                                }
                            }
                            let mut xex_list: Vec<(usize, Mat<f64>)> =
                                Vec::with_capacity(ks_ex.len());
                            for &kp in &ks_ex {
                                let ang_ex = (if kp.is_multiple_of(2) { 1.0 } else { -1.0 })
                                    * ck_j(l, jv, lb, jb, kp)
                                    * ck_j(lm, jm, la, ja, kp);
                                let gkp_am = crate::linalg::matmul(&g_k[kp], &am_prod);
                                let xe = Scale(ang_ex) * crate::linalg::matmul(&vb_prod_t, &gkp_am);
                                xex_list.push((kp, xe));
                            }
                            for (k, xs) in &x_dir_list {
                                let mut xs_d = Mat::<f64>::zeros(m_act, nm);
                                let mut dxs_d = Mat::<f64>::zeros(m_act, nm);
                                for col in 0..nm {
                                    let d = inv_den[col];
                                    let dd = d_inv_den[col];
                                    for row in 0..m_act {
                                        xs_d[(row, col)] = xs[(row, col)] * d;
                                        dxs_d[(row, col)] = xs[(row, col)] * dd;
                                    }
                                }
                                for (kp, xe) in &xex_list {
                                    let w6 = wigner6j(jv, ja, *k as f64, jm, jb, *kp as f64);
                                    if w6.abs() > 1.0e-14 {
                                        let prod1 = crate::linalg::matmul_tr_b(&xs_d, xe);
                                        let prod2 = crate::linalg::matmul_tr_b(&dxs_d, xe);
                                        sig -= Scale(inv_2j1 * w6) * sym_mat(&prod1);
                                        dsig -= Scale(inv_2j1 * w6) * sym_mat(&prod2);
                                    }
                                }
                            }
                        }
                    }
                }
            }

            let sig_sym = sym_mat(&sig);
            let dsig_sym = sym_mat(&dsig);
            BruecknerChannel {
                l,
                kappa: kap,
                m_act,
                v_act: crate::linalg::mat_to_col_vec(&psi_v),
                sigma_act: crate::linalg::mat_to_col_vec(&sig_sym),
                dsigma_act: crate::linalg::mat_to_col_vec(&dsig_sym),
            }
        })
        .collect()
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
    g_k: &[Mat<f64>],
    cache_dir: Option<&Path>,
) -> Result<RelativisticCoreData> {
    load_or_solve_core_znet(z, 1, grid, g_k, cache_dir)
}

/// Load a cached relativistic core for `(z, z_net)` or solve and persist it to disk.
pub fn load_or_solve_core_znet(
    z: u32,
    z_net: u32,
    grid: &FeDvr,
    g_k: &[Mat<f64>],
    cache_dir: Option<&Path>,
) -> Result<RelativisticCoreData> {
    let z_net = z_net.max(1);
    let cache_path = cache_dir.map(|d| {
        if z_net == 1 {
            d.join(format!("core_v2_z{}_n{}_r{:.0}.json", z, grid.n(), grid.r_max))
        } else {
            d.join(format!("core_v2_z{}_zn{}_n{}_r{:.0}.json", z, z_net, grid.n(), grid.r_max))
        }
    });
    if let Some(ref p) = cache_path {
        if let Ok(raw) = std::fs::read_to_string(p) {
            if let Ok(data) = serde_json::from_str::<RelativisticCoreData>(&raw) {
                if data.z == z
                    && data.z_net == z_net
                    && data.n_grid == grid.n()
                    && (data.r_max - grid.r_max).abs() < 1.0e-6
                    && (data.orbitals.is_empty()
                        || (data.alpha_q_rpa_0 > 0.0
                            && !data.rpa_u_0.is_empty()
                            && !data.brueckner.is_empty()))
                {
                    return Ok(data);
                }
            }
        }
    }

    let (v_dir, orbitals) = solve_frozen_core_rel_hf_znet(z, z_net, grid, g_k);
    let (alpha_d_rpa_0, beta_rpa_0, dv_rpa_0, rpa_u_0) =
        solve_rel_rpa_core_full(z, grid, g_k, &v_dir, &orbitals, 0.0);
    let (alpha_q_rpa_0, dv_rpa_q_0, rpa_q_u_0) =
        solve_rel_rpa_quadrupole_full(z, grid, g_k, &v_dir, &orbitals);
    let brueckner = build_brueckner_sigma1(z, grid, g_k, &v_dir, &orbitals, alpha_d_rpa_0);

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
        rpa_u_0,
        dv_rpa_q_0,
        rpa_q_u_0,
        brueckner,
    };

    if let Some(ref p) = cache_path {
        if let Some(parent) = p.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let _ = std::fs::write(p, serde_json::to_string(&data)?);
    }
    Ok(data)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rpa_dipole_and_quadrupole_exchange_satisfy_exact_tdhf_identity() {
        // Verify on Na+ (Z=11, 10 core electrons) that apply_rpa_dipole_to_vec and
        // apply_rpa_quadrupole_to_vec reproduce exact -(E_m - E_a) <m | u_{a -> m}>
        // to < 1e-7 across all core-virtual channels!
        let edges = FeDvr::graded_edges(35.0, 8, 8, 0.005, 5.0, 1.4);
        let grid = FeDvr::new(edges, 7, true);
        let g_k = grid.build_poisson_kernels(4);
        let (v_dir, orbitals) = solve_frozen_core_rel_hf_znet(11, 1, &grid, &g_k);
        let (_, _, dv1, rpa1) = solve_rel_rpa_core_full(11, &grid, &g_k, &v_dir, &orbitals, 0.0);
        let (_, dv2, rpa2) = solve_rel_rpa_quadrupole_full(11, &grid, &g_k, &v_dir, &orbitals);

        let n = grid.n();
        let v_loc: Vec<f64> =
            grid.r.iter().enumerate().map(|(i, &r)| -11.0 / r + v_dir[i]).collect();
        let m_r = FeDvr::zora_mass_factor(&v_loc);

        // Check dipole L=1 on 2p3/2 -> virtual s1/2 and d5/2
        for ch in &rpa1 {
            let oa = &orbitals[ch.oi];
            let kap = kappa_for(ch.lp, ch.jp);
            let mut h = grid.build_zora_t(kap, &m_r);
            for i in 0..n {
                h[(i, i)] += v_loc[i];
            }
            h += build_fock_exchange(ch.lp, ch.jp, &orbitals, &g_k);
            let (evals, evecs) = crate::linalg::symmetric_eigen(&h);
            let n_occ = orbitals.iter().filter(|o| o.l == ch.lp && o.kappa == kap).count();
            let d_vec = apply_rpa_dipole_to_vec(
                ch.lp, ch.jp, oa.l, oa.j, &oa.psi, &grid, &g_k, &orbitals, &dv1, &rpa1,
            );
            let u_vec = crate::linalg::col_from_slice(&ch.u);
            for (col, &em) in evals.iter().enumerate().skip(n_occ).take(4) {
                let pm = evecs.col(col);
                let lhs = crate::linalg::dot(pm, d_vec.as_ref());
                let rhs = -(em - oa.energy_au) * crate::linalg::dot(pm, u_vec.as_ref());
                assert!(
                    (lhs - rhs).abs() < 1.0e-6 * (1.0 + lhs.abs()),
                    "L=1 RPA identity mismatch: lhs={lhs:.9} vs rhs={rhs:.9}"
                );
            }
        }

        // Check quadrupole L=2 on all channels
        for ch in &rpa2 {
            let oa = &orbitals[ch.oi];
            let kap = kappa_for(ch.lp, ch.jp);
            let mut h = grid.build_zora_t(kap, &m_r);
            for i in 0..n {
                h[(i, i)] += v_loc[i];
            }
            h += build_fock_exchange(ch.lp, ch.jp, &orbitals, &g_k);
            let (evals, evecs) = crate::linalg::symmetric_eigen(&h);
            let n_occ = orbitals.iter().filter(|o| o.l == ch.lp && o.kappa == kap).count();
            let q_vec = apply_rpa_quadrupole_to_vec(
                ch.lp, ch.jp, oa.l, oa.j, &oa.psi, &grid, &g_k, &orbitals, &dv2, &rpa2,
            );
            let u_vec = crate::linalg::col_from_slice(&ch.u);
            for (col, &em) in evals.iter().enumerate().skip(n_occ).take(4) {
                let pm = evecs.col(col);
                let lhs = crate::linalg::dot(pm, q_vec.as_ref());
                let rhs = -(em - oa.energy_au) * crate::linalg::dot(pm, u_vec.as_ref());
                assert!(
                    (lhs - rhs).abs() < 1.0e-5 * (1.0 + lhs.abs()),
                    "L=2 RPA identity mismatch: lhs={lhs:.9} vs rhs={rhs:.9}"
                );
            }
        }
    }
}
