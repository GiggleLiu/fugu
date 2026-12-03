//! First-principles relativistic two-electron valence `CI + MBPT(GW) + TDHF-RPA` solver (#7).
//!
//! Zero hardcoded species dipole tables, zero species-name branching, zero empirical
//! magic-wavelength lookups. Works seamlessly from `He` (`Z = 2`) across alkaline-earth
//! and divalent atoms (`9Be`, `24Mg`, `40Ca`, `88Sr`, `138Ba`, `174Yb`) and arbitrary
//! fractional nuclear charges `Z` for synthetic negative-control shifts.
//!
//! Physics architecture (promoted from `rydberg-autoresearch` Campaign 2 `attempt-007`):
//! 1. **Unified `jj`-coupled Gauss-Lobatto FE-DVR two-electron CI:**
//!    - Coreless limit (`round(Z) <= 2`, e.g. `He`): exact Coulomb-Sturmian dual basis
//!      `(T_l + 0.5 zeta^2 I) phi = lambda (1/r) phi` with `l_max = 6` (`E_1S0 < 1e-4`,
//!      `alpha_0 < 6e-4`).
//!    - Closed-shell core atoms (`round(Z) >= 4`): ZORA Dirac-Fock `V^(N-2)` core + dual-basis
//!      Sturmian FE-DVR (`r_max = 32 a0`, `m_bound = 5` exact bound + `m_corr = 10` localized
//!      correlating orbitals, `r_corr = 2.6 <r_ns>`).
//! 2. **Exact coupled relativistic `j`-subshell RPA dipole response:**
//!    Solves `alpha_core(omega)`, direct + exchange RPA valence dipole screening `d_eff(omega)`,
//!    and ab initio local-field factor `gamma_lf` matched to `alpha_d^(TDHF-RPA)(0)`.
//! 3. **Multipole-resolved screening (`k = 0` dynamical `GW` + `k >= 1` TDHF-RPA):**
//!    - `k = 0` one-body self-energy: exact frequency-dependent dynamical `GW` with Pauli
//!      spin-1/2 closed-shell exchange factor `gamma_0 = 1 - 1/(2s+1) = 0.5`, evaluated by
//!      24-point rational Gauss-Legendre quadrature with exact Cauchy half-residue
//!      `+0.5 Delta W(0)` (`m = v`) and lower-virtual residue `+1.0 Delta W(e_ref - e_m)`.
//!    - `k = 0` two-body valence-valence screening `Sigma_2`: full monopole dRPA `W^(0)(0)`.
//!    - `k >= 1` multipoles: TDHF-RPA local-field factor `gamma_lf` in `Sigma_1^(2)` & `Sigma_2`.
//! 4. **Brueckner quasiparticle normalization:**
//!    Exact analytical derivative `dSigma_1/dE` gives `Z_v = (I - dSigma_1/dE)^{-1/2}`
//!    renormalizing `d_eff -> Z^{1/2} d_eff Z^{1/2}`.
//! 5. **Optional NIST energy calibration** (energies only, zero dipole tables) and disk
//!    caching under `~/.cache/fugu/ci_rpa_v1_*.json`.

use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::path::Path;

use crate::par::*;
use anyhow::Result;
use colmat::{Col, Mat, Par, Scale};
use serde::{Deserialize, Serialize};

use crate::angular::{ck_j, wigner6j};
use crate::constants::{core_config_for_electrons, HA_TO_CM};
use crate::core_df::{build_fock_exchange, CoreOrbital};
use crate::fedvr::FeDvr;

const NM_HA_CONV: f64 = 1.0e7 / HA_TO_CM;

/// Dominant `3P0 -> J=1e` transition summary from ab initio two-electron CI+RPA.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CiRpaTransition {
    pub idx: usize,
    pub de_cm: f64,
    pub e_total_cm: f64,
    pub d_au: f64,
}

/// Compact oscillator term `(de_au, d_au)` retained for fast cached dynamic polarizability queries.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CiOscillator {
    pub de_au: f64,
    pub d_au: f64,
}

/// Complete first-principles two-electron `CI + MBPT(GW) + TDHF-RPA` output.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CiRpaResult {
    pub z: f64,
    pub n_core: usize,
    pub r_max: f64,
    pub r_corr: f64,
    pub gamma_lf: f64,
    pub ground_energy_ha: f64,
    pub alpha0_1s0_au: f64,
    pub alpha_core_0_au: f64,
    pub delta_alpha_vc_1s0_0: f64,
    pub e_1p1_cm: f64,
    pub d_1s0_1p1_au: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub alpha0_3p0_au: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub e_3p0_cm: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub magic_wavelength_zero_shot_nm: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub magic_wavelength_calibrated_nm: Option<f64>,
    #[serde(default)]
    pub top_3p0_transitions: Vec<CiRpaTransition>,
    #[serde(default, skip_serializing)]
    pub osc_1s0: Vec<CiOscillator>,
    #[serde(default, skip_serializing)]
    pub osc_3p0: Vec<CiOscillator>,
    #[serde(default, skip_serializing)]
    pub delta_alpha_vc_3p0_0: f64,
}

impl CiRpaResult {
    /// Evaluate dynamic scalar polarizability `alpha_0(omega)` in `a0^3` for `"1S0"` or `"3P0"`
    /// at vacuum wavelength `wavelength_nm` (`0.0` for static DC) using the converged CI+RPA
    /// dipole oscillator spectrum and core response.
    pub fn dynamic_pol_au(&self, is_3p0: bool, wavelength_nm: f64) -> f64 {
        let omega_au = if wavelength_nm > 0.0 { NM_HA_CONV / wavelength_nm } else { 0.0 };
        let w2 = omega_au * omega_au;
        let (oscs, dvc) = if is_3p0 {
            (&self.osc_3p0, self.delta_alpha_vc_3p0_0)
        } else {
            (&self.osc_1s0, self.delta_alpha_vc_1s0_0)
        };
        let mut val = 0.0;
        for o in oscs {
            let denom = o.de_au * o.de_au - w2;
            if denom.abs() > 1.0e-12 {
                val += (2.0 / 3.0) * o.de_au * o.d_au * o.d_au / denom;
            }
        }
        val + self.alpha_core_0_au + dvc
    }
}

fn kappa_for_j2(l: usize, j2: usize) -> i32 {
    if j2 == 2 * l + 1 {
        -((l + 1) as i32)
    } else {
        l as i32
    }
}

fn j2_list(l: usize) -> Vec<usize> {
    if l == 0 {
        vec![1]
    } else {
        vec![2 * l - 1, 2 * l + 1]
    }
}

#[inline]
fn ck_j2(l1: usize, j1_2: usize, l2: usize, j2_2: usize, k: usize) -> f64 {
    ck_j(l1, 0.5 * (j1_2 as f64), l2, 0.5 * (j2_2 as f64), k)
}

#[inline]
fn w6_2(a2: usize, b2: usize, c2: usize, d2: usize, e2: usize, f2: usize) -> f64 {
    wigner6j(
        0.5 * (a2 as f64),
        0.5 * (b2 as f64),
        0.5 * (c2 as f64),
        0.5 * (d2 as f64),
        0.5 * (e2 as f64),
        0.5 * (f2 as f64),
    )
}

fn brentq(mut f: impl FnMut(f64) -> f64, mut a: f64, mut b: f64, tol: f64) -> f64 {
    let mut fa = f(a);
    let fb = f(b);
    if fa * fb > 0.0 {
        return 0.5 * (a + b);
    }
    for _ in 0..80 {
        let m = 0.5 * (a + b);
        let fm = f(m);
        if fm.abs() < 1.0e-14 || (b - a).abs() < tol {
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

/// Exact `n`-point Gauss-Legendre nodes and weights on `[-1, 1]` via Golub-Welsch.
fn gauss_legendre(n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut j = Mat::<f64>::zeros(n, n);
    for k in 1..n {
        let kf = k as f64;
        let b = kf / (4.0 * kf * kf - 1.0).sqrt();
        j[(k - 1, k)] = b;
        j[(k, k - 1)] = b;
    }
    let (evals, evecs) = crate::linalg::symmetric_eigen(&j);
    let w: Vec<f64> = (0..n).map(|col| 2.0 * evecs[(0, col)].powi(2)).collect();
    (evals, w)
}

fn sorted_sym_eigen(h: &Mat<f64>) -> (Vec<f64>, Mat<f64>) {
    crate::linalg::symmetric_eigen(h)
}

struct ChannelSpec {
    n_occ: usize,
    evals_all: Vec<f64>,
    evecs_all: Mat<f64>,
    evals_virt: Vec<f64>,
    evecs_virt: Mat<f64>,
    h_df: Mat<f64>,
}

struct Vn2Core {
    n_core: usize,
    orbitals: Vec<CoreOrbital>,
    channels: BTreeMap<(usize, usize), ChannelSpec>,
}

fn solve_vn2_core_and_orbitals(
    z: f64,
    grid: &FeDvr,
    g_k: &[Mat<f64>],
    l_max_basis: usize,
    nonrel_mode: bool,
) -> Vn2Core {
    let n = grid.n();
    let n_core = ((z.round() as i32) - 2).max(0) as usize;
    let raw_shells = core_config_for_electrons(n_core);
    let mut subshells: Vec<(usize, usize, usize, i32)> = Vec::new();
    for (nc, lc) in raw_shells {
        if lc == 0 {
            subshells.push((nc, 0, 1, -1));
        } else {
            subshells.push((nc, lc, 2 * lc - 1, lc as i32));
            subshells.push((nc, lc, 2 * lc + 1, -((lc + 1) as i32)));
        }
    }

    let mut v_dir = vec![0.0; n];
    let mut orbitals: Vec<CoreOrbital> = Vec::new();

    if !subshells.is_empty() {
        let mut by_chan: BTreeMap<(usize, usize, i32), Vec<usize>> = BTreeMap::new();
        for &(nc, lc, j2, kap) in &subshells {
            by_chan.entry((lc, j2, kap)).or_default().push(nc);
        }
        for v in by_chan.values_mut() {
            v.sort_unstable();
        }

        for (v, &r) in v_dir.iter_mut().zip(grid.r.iter()) {
            *v = (n_core as f64) * (1.0 - (-1.2 * r).exp()) / r;
        }

        for it in 0..60 {
            let v_loc: Vec<f64> = (0..n).map(|i| -z / grid.r[i] + v_dir[i]).collect();
            let m_r: Vec<f64> =
                if nonrel_mode { vec![1.0; n] } else { FeDvr::zora_mass_factor(&v_loc) };

            let mut new_orbs = Vec::with_capacity(subshells.len());
            let mut rho_tot = Col::<f64>::zeros(n);
            for (&(lc, j2, kap), nlist) in &by_chan {
                let mut h = if nonrel_mode {
                    let mut t = grid.t_kin.clone();
                    if lc > 0 {
                        let cf = 0.5 * ((lc * (lc + 1)) as f64);
                        for i in 0..n {
                            t[(i, i)] += cf / (grid.r[i] * grid.r[i]);
                        }
                    }
                    t
                } else {
                    grid.build_zora_t(kap, &m_r)
                };
                for i in 0..n {
                    h[(i, i)] += v_loc[i];
                }
                if !orbitals.is_empty() {
                    h += build_fock_exchange(lc, 0.5 * (j2 as f64), &orbitals, g_k);
                }
                let (evals, evecs) = sorted_sym_eigen(&h);
                for (k_idx, &n_q) in nlist.iter().enumerate() {
                    let mut psi: Vec<f64> = crate::linalg::mat_col_as_slice(&evecs, k_idx).to_vec();
                    let lim = n.min(30);
                    let imax = (0..lim)
                        .max_by(|&a, &b| psi[a].abs().total_cmp(&psi[b].abs()))
                        .unwrap_or(0);
                    if psi[imax] < 0.0 {
                        for v in &mut psi {
                            *v = -*v;
                        }
                    }
                    let occ = (j2 + 1) as f64;
                    for i in 0..n {
                        rho_tot[i] += occ * psi[i] * psi[i];
                    }
                    new_orbs.push(CoreOrbital {
                        n: n_q,
                        l: lc,
                        j: 0.5 * (j2 as f64),
                        kappa: kap,
                        energy_au: evals[k_idx],
                        psi,
                    });
                }
            }

            let v_new = crate::linalg::matvec(&g_k[0], &rho_tot);
            let mut diff = 0.0_f64;
            let mix = if it < 10 { 0.5 } else { 0.35 };
            for i in 0..n {
                diff = diff.max((v_new[i] - v_dir[i]).abs());
                v_dir[i] = (1.0 - mix) * v_dir[i] + mix * v_new[i];
            }
            orbitals = new_orbs;
            if it >= 4 && diff < 1.0e-10 {
                break;
            }
        }
    }

    let v_loc: Vec<f64> = (0..n).map(|i| -z / grid.r[i] + v_dir[i]).collect();
    let m_r: Vec<f64> = if nonrel_mode { vec![1.0; n] } else { FeDvr::zora_mass_factor(&v_loc) };

    let mut chan_keys = Vec::new();
    for l in 0..=l_max_basis {
        for j2 in j2_list(l) {
            chan_keys.push((l, j2));
        }
    }

    let chan_entries: Vec<((usize, usize), ChannelSpec)> = chan_keys
        .into_par_iter()
        .map(|(l, j2)| {
            let kap = kappa_for_j2(l, j2);
            let mut h = if nonrel_mode {
                let mut t = grid.t_kin.clone();
                if l > 0 {
                    let cf = 0.5 * ((l * (l + 1)) as f64);
                    for i in 0..n {
                        t[(i, i)] += cf / (grid.r[i] * grid.r[i]);
                    }
                }
                t
            } else {
                grid.build_zora_t(kap, &m_r)
            };
            for i in 0..n {
                h[(i, i)] += v_loc[i];
            }
            if !orbitals.is_empty() {
                h += build_fock_exchange(l, 0.5 * (j2 as f64), &orbitals, g_k);
            }
            let (evals, mut evecs) = sorted_sym_eigen(&h);
            for col in 0..n {
                if evecs[(0, col)] < 0.0 {
                    for row in 0..n {
                        evecs[(row, col)] = -evecs[(row, col)];
                    }
                }
            }
            let n_occ = orbitals
                .iter()
                .filter(|o| o.l == l && ((2.0 * o.j).round() as usize) == j2)
                .count();
            let n_virt = n.saturating_sub(n_occ);
            let evals_virt = evals[n_occ..].to_vec();
            let evecs_virt = evecs.subcols(n_occ, n_virt).to_owned();
            (
                (l, j2),
                ChannelSpec {
                    n_occ,
                    evals_all: evals,
                    evecs_all: evecs,
                    evals_virt,
                    evecs_virt,
                    h_df: h,
                },
            )
        })
        .collect();

    let mut channels = BTreeMap::new();
    for (k, v) in chan_entries {
        channels.insert(k, v);
    }
    Vn2Core { n_core, orbitals, channels }
}

/// Exact Coulomb-Sturmian dual basis for coreless two-electron systems (`He`, `Z = 2`).
fn build_coulomb_sturmian_he_basis(
    core: &Vn2Core,
    grid: &FeDvr,
    sched: &[usize],
    zeta_fac: f64,
) -> BTreeMap<(usize, usize), (Vec<f64>, Mat<f64>)> {
    let n = grid.n();
    let psi_1s = core.channels[&(0, 1)].evecs_virt.col(0);
    let r_1s: f64 = (0..n).map(|i| psi_1s[i] * psi_1s[i] * grid.r[i]).sum();
    let zeta = zeta_fac / r_1s;
    let sr: Vec<f64> = grid.r.iter().map(|&r| r.sqrt()).collect();

    let mut out = BTreeMap::new();
    for (l, &m_tot) in sched.iter().enumerate() {
        // Generalized eigenproblem (T_l + 0.5 zeta^2 I) phi = lambda (1/r) phi
        // Transform via phi = sqrt(r) * y => M_{ij} = sqrt(r_i) * A_{ij} * sqrt(r_j)
        let mut m_mat = Mat::<f64>::zeros(n, n);
        let cf = 0.5 * ((l * (l + 1)) as f64);
        let z2h = 0.5 * zeta * zeta;
        for i in 0..n {
            for j in 0..n {
                let mut a_ij = grid.t_kin[(i, j)];
                if i == j {
                    a_ij += z2h + cf / (grid.r[i] * grid.r[i]);
                }
                m_mat[(i, j)] = sr[i] * a_ij * sr[j];
            }
        }
        let (_, y_st) = sorted_sym_eigen(&m_mat);
        let mb = if l <= 1 { 5 } else { 0 };
        let mc = m_tot - mb;
        let n_st = (mc + 4).min(n);

        for j2 in j2_list(l) {
            let ch = &core.channels[&(l, j2)];
            let mut raw = Mat::<f64>::zeros(n, mb + n_st);
            for col in 0..mb {
                raw.col_mut(col).copy_from(ch.evecs_virt.col(col));
            }
            for col in 0..n_st {
                for row in 0..n {
                    raw[(row, mb + col)] = sr[row] * y_st[(row, col)];
                }
            }
            let q = raw.as_ref().qr(Par::Seq).compute_thin_Q(Par::Seq);
            let sub = q.subcols(0, m_tot).to_owned();
            let hs = crate::linalg::matmul_tr_a(&sub, &crate::linalg::matmul(&ch.h_df, &sub));
            let (evs, us) = sorted_sym_eigen(&hs);
            let mut psi_s = crate::linalg::matmul(&sub, &us);
            for col in 0..m_tot {
                if psi_s[(0, col)] < 0.0 {
                    for row in 0..n {
                        psi_s[(row, col)] = -psi_s[(row, col)];
                    }
                }
            }
            out.insert((l, j2), (evs, psi_s));
        }
    }
    out
}

/// Dual-basis Sturmian FE-DVR active orbitals for closed-core divalent atoms (`Z >= 4`).
fn build_sturmian_dual_orbitals(
    core: &Vn2Core,
    grid: &FeDvr,
    m_bound: usize,
    m_corr: usize,
    r_corr: f64,
    l_max_ci: usize,
) -> BTreeMap<(usize, usize), (Vec<f64>, Mat<f64>)> {
    let n = grid.n();
    let v_conf: Vec<f64> = grid.r.iter().map(|&r| 0.12 * (r / r_corr).powi(2)).collect();
    let mut out = BTreeMap::new();
    for l in 0..=l_max_ci {
        for j2 in j2_list(l) {
            let ch = &core.channels[&(l, j2)];
            let n_virt = ch.evecs_virt.ncols();
            let mb = m_bound.min(n_virt);
            let mc = m_corr.min(n_virt.saturating_sub(mb));
            if mc == 0 {
                out.insert(
                    (l, j2),
                    (ch.evals_virt[..mb].to_vec(), ch.evecs_virt.subcols(0, mb).to_owned()),
                );
                continue;
            }
            let q_mat = ch.evecs_virt.subcols(mb, n_virt - mb).to_owned();
            let mut vq = q_mat.clone();
            for col in 0..vq.ncols() {
                for row in 0..n {
                    vq[(row, col)] *= v_conf[row];
                }
            }
            let mut h_q = crate::linalg::matmul_tr_a(&q_mat, &vq);
            for k in 0..(n_virt - mb) {
                h_q[(k, k)] += ch.evals_virt[mb + k];
            }
            let (_, v_q) = sorted_sym_eigen(&h_q);
            let corr_orbs = crate::linalg::matmul(&q_mat, &v_q.subcols(0, mc).to_owned());
            let m_tot = mb + mc;
            let mut sub = Mat::<f64>::zeros(n, m_tot);
            for col in 0..mb {
                sub.col_mut(col).copy_from(ch.evecs_virt.col(col));
            }
            for col in 0..mc {
                sub.col_mut(mb + col).copy_from(corr_orbs.col(col));
            }
            let h_sub = crate::linalg::matmul_tr_a(&sub, &crate::linalg::matmul(&ch.h_df, &sub));
            let (ev_sub, u_sub) = sorted_sym_eigen(&h_sub);
            let mut psi_sub = crate::linalg::matmul(&sub, &u_sub);
            for col in 0..m_tot {
                if psi_sub[(0, col)] < 0.0 {
                    for row in 0..n {
                        psi_sub[(row, col)] = -psi_sub[(row, col)];
                    }
                }
            }
            out.insert((l, j2), (ev_sub, psi_sub));
        }
    }
    out
}

#[derive(Clone)]
struct RpaChannelItem {
    oi: usize,
    lp: usize,
    jp2: usize,
    u: Col<f64>,
}

/// Coupled relativistic `j`-subshell RPA dipole response returning `(alpha_core, dv_dir, rpa_items)`.
fn solve_rpa_dipole(
    core: &Vn2Core,
    grid: &FeDvr,
    g_k: &[Mat<f64>],
    omega_au: f64,
) -> (f64, Vec<f64>, Vec<RpaChannelItem>) {
    let n = grid.n();
    if core.orbitals.is_empty() {
        return (0.0, vec![0.0; n], vec![]);
    }
    let orbitals = &core.orbitals;
    let k_max = g_k.len() - 1;

    struct PairRec {
        oi: usize,
        lp: usize,
        jp2: usize,
        c1: f64,
    }
    let mut pairs: Vec<PairRec> = Vec::new();
    for (oi, orb) in orbitals.iter().enumerate() {
        let la = orb.l;
        let ja2 = (2.0 * orb.j).round() as usize;
        for dl in [-1i32, 1i32] {
            let lp_i = la as i32 + dl;
            if lp_i < 0 {
                continue;
            }
            let lp = lp_i as usize;
            for jp2 in j2_list(lp) {
                if jp2.abs_diff(ja2) <= 2 && core.channels.contains_key(&(lp, jp2)) {
                    let c1 = ck_j2(lp, jp2, la, ja2, 1);
                    if c1.abs() > 1.0e-12 {
                        pairs.push(PairRec { oi, lp, jp2, c1 });
                    }
                }
            }
        }
    }

    let mut pair_yk: BTreeMap<(usize, usize, usize), Col<f64>> = BTreeMap::new();
    for (ia, oa) in orbitals.iter().enumerate() {
        for (ib, ob) in orbitals.iter().enumerate().skip(ia) {
            let mut k = oa.l.abs_diff(ob.l);
            let k_hi = (oa.l + ob.l).min(k_max);
            while k <= k_hi {
                let prod = Col::from_fn(n, |i| oa.psi[i] * ob.psi[i]);
                let yk = crate::linalg::matvec(&g_k[k], &prod);
                pair_yk.insert((ia, ib, k), yk.clone());
                pair_yk.insert((ib, ia, k), yk);
                k += 2;
            }
        }
    }

    let mut x_terms: Vec<Vec<(usize, f64, Col<f64>)>> = vec![vec![]; pairs.len()];
    let mut y_terms: Vec<Vec<(usize, usize, f64, usize)>> = vec![vec![]; pairs.len()];
    for (i, p1) in pairs.iter().enumerate() {
        let oa = &orbitals[p1.oi];
        let ja2 = (2.0 * oa.j).round() as usize;
        for (j, p2) in pairs.iter().enumerate() {
            let ob = &orbitals[p2.oi];
            let jb2 = (2.0 * ob.j).round() as usize;
            let kx_lo = p1.lp.abs_diff(p2.lp).max(oa.l.abs_diff(ob.l));
            let kx_hi = (p1.lp + p2.lp).min(oa.l + ob.l).min(k_max);
            for k in kx_lo..=kx_hi {
                if !(p1.lp + p2.lp + k).is_multiple_of(2) || !(oa.l + ob.l + k).is_multiple_of(2) {
                    continue;
                }
                let w6 = w6_2(p1.jp2, 2, ja2, jb2, 2 * k, p2.jp2);
                if w6 == 0.0 {
                    continue;
                }
                let ph = if ((p2.jp2 + jb2) / 2 + k + 1).is_multiple_of(2) { 1.0 } else { -1.0 };
                let coef = ph
                    * w6
                    * ck_j2(p1.lp, p1.jp2, p2.lp, p2.jp2, k)
                    * ck_j2(ob.l, jb2, oa.l, ja2, k);
                if coef.abs() > 1.0e-14 {
                    if let Some(yk) = pair_yk.get(&(p1.oi, p2.oi, k)) {
                        x_terms[i].push((j, coef, yk.clone()));
                    }
                }
            }
            let ky_lo = p1.lp.abs_diff(ob.l).max(oa.l.abs_diff(p2.lp));
            let ky_hi = (p1.lp + ob.l).min(oa.l + p2.lp).min(k_max);
            for k in ky_lo..=ky_hi {
                if !(p1.lp + ob.l + k).is_multiple_of(2) || !(oa.l + p2.lp + k).is_multiple_of(2) {
                    continue;
                }
                let w6 = w6_2(p1.jp2, 2, ja2, p2.jp2, 2 * k, jb2);
                if w6 == 0.0 {
                    continue;
                }
                let ph = if k.is_multiple_of(2) { 1.0 } else { -1.0 };
                let coef = ph
                    * w6
                    * ck_j2(p1.lp, p1.jp2, ob.l, jb2, k)
                    * ck_j2(p2.lp, p2.jp2, oa.l, ja2, k);
                if coef.abs() > 1.0e-14 {
                    y_terms[i].push((j, k, coef, p2.oi));
                }
            }
        }
    }

    let mut u_vecs: Vec<Col<f64>> = vec![Col::zeros(n); pairs.len()];
    let w2 = omega_au * omega_au;
    for _ in 0..55 {
        let mut drho1 = Col::<f64>::zeros(n);
        for (p, u) in pairs.iter().zip(u_vecs.iter()) {
            let psi_a = &orbitals[p.oi].psi;
            for i in 0..n {
                drho1[i] += p.c1 * psi_a[i] * u[i];
            }
        }
        let dv_dir = Scale(2.0 / 3.0) * crate::linalg::matvec(&g_k[1], &drho1);

        let mut max_du = 0.0_f64;
        let mut new_u = Vec::with_capacity(pairs.len());
        for (idx, p) in pairs.iter().enumerate() {
            let oa = &orbitals[p.oi];
            let mut rhs = Col::<f64>::zeros(n);
            for i in 0..n {
                rhs[i] = -p.c1 * (grid.r[i] + dv_dir[i]) * oa.psi[i];
            }
            for (j, coef, yk) in &x_terms[idx] {
                let uj = &u_vecs[*j];
                for i in 0..n {
                    rhs[i] += coef * yk[i] * uj[i];
                }
            }
            for &(j, k, coef, ob_idx) in &y_terms[idx] {
                let uj = &u_vecs[j];
                let prod = Col::from_fn(n, |i| uj[i] * oa.psi[i]);
                let gk_p = crate::linalg::matvec(&g_k[k], &prod);
                let psi_b = &orbitals[ob_idx].psi;
                for i in 0..n {
                    rhs[i] += coef * gk_p[i] * psi_b[i];
                }
            }
            let ch = &core.channels[&(p.lp, p.jp2)];
            let mut coeff = crate::linalg::matvec_tr(&ch.evecs_virt, &rhs);
            for (m, &ev) in ch.evals_virt.iter().enumerate() {
                let de = ev - oa.energy_au;
                coeff[m] *= de / (de * de - w2);
            }
            let u_sol = crate::linalg::matvec(&ch.evecs_virt, &coeff);
            max_du = max_du.max((&u_sol - &u_vecs[idx]).norm_l2());
            new_u.push(Scale(0.4) * &u_vecs[idx] + Scale(0.6) * &u_sol);
        }
        u_vecs = new_u;
        if max_du < 1.0e-9 {
            break;
        }
    }

    let mut drho1 = Col::<f64>::zeros(n);
    for (p, u) in pairs.iter().zip(u_vecs.iter()) {
        let psi_a = &orbitals[p.oi].psi;
        for i in 0..n {
            drho1[i] += p.c1 * psi_a[i] * u[i];
        }
    }
    let dv_dir_v = Scale(2.0 / 3.0) * crate::linalg::matvec(&g_k[1], &drho1);
    let alpha_core: f64 = -(2.0 / 3.0) * (0..n).map(|i| grid.r[i] * drho1[i]).sum::<f64>();
    let rpa_items = pairs
        .into_iter()
        .zip(u_vecs)
        .map(|(p, u)| RpaChannelItem { oi: p.oi, lp: p.lp, jp2: p.jp2, u })
        .collect();
    (alpha_core, crate::linalg::col_as_slice(&dv_dir_v).to_vec(), rpa_items)
}

#[allow(clippy::too_many_arguments)]
fn compute_rpa_valence_dipole_matrix(
    lv1: usize,
    jv1_2: usize,
    psi1_mat: &Mat<f64>,
    lv2: usize,
    jv2_2: usize,
    psi2_mat: &Mat<f64>,
    core: &Vn2Core,
    grid: &FeDvr,
    g_k: &[Mat<f64>],
    dv_dir: &[f64],
    rpa_u: &[RpaChannelItem],
) -> Mat<f64> {
    let m1 = psi1_mat.ncols();
    let m2 = psi2_mat.ncols();
    let n = grid.n();
    let c1_val = ck_j2(lv1, jv1_2, lv2, jv2_2, 1);
    if c1_val.abs() < 1.0e-14 {
        return Mat::zeros(m1, m2);
    }

    let mut r_psi2 = psi2_mat.clone();
    for col in 0..m2 {
        for row in 0..n {
            r_psi2[(row, col)] *= grid.r[row] + dv_dir[row];
        }
    }
    let mut d_mat = Scale(c1_val) * crate::linalg::matmul_tr_a(psi1_mat, &r_psi2);
    if rpa_u.is_empty() {
        return d_mat;
    }

    let k_max = g_k.len() - 1;
    for item in rpa_u {
        let ob = &core.orbitals[item.oi];
        let jb2 = (2.0 * ob.j).round() as usize;
        // X block
        let kx_lo = lv1.abs_diff(item.lp).max(lv2.abs_diff(ob.l));
        let kx_hi = (lv1 + item.lp).min(lv2 + ob.l).min(k_max);
        for (k, gk) in g_k.iter().enumerate().take(kx_hi + 1).skip(kx_lo) {
            if !(lv1 + item.lp + k).is_multiple_of(2) || !(lv2 + ob.l + k).is_multiple_of(2) {
                continue;
            }
            let w6 = w6_2(jv1_2, 2, jv2_2, jb2, 2 * k, item.jp2);
            if w6 == 0.0 {
                continue;
            }
            let ph = if ((item.jp2 + jb2) / 2 + k + 1).is_multiple_of(2) { 1.0 } else { -1.0 };
            let coef =
                ph * w6 * ck_j2(lv1, jv1_2, item.lp, item.jp2, k) * ck_j2(ob.l, jb2, lv2, jv2_2, k);
            if coef.abs() > 1.0e-14 {
                let mut ob_p2 = psi2_mat.clone();
                for col in 0..m2 {
                    for row in 0..n {
                        ob_p2[(row, col)] *= ob.psi[row];
                    }
                }
                let yk_mat = crate::linalg::matmul(gk, &ob_p2);
                let mut p1_u = psi1_mat.clone();
                for col in 0..m1 {
                    for row in 0..n {
                        p1_u[(row, col)] *= item.u[row];
                    }
                }
                crate::linalg::matmul_tr_a_add(&mut d_mat, -coef, &p1_u, &yk_mat);
            }
        }
        // Y block
        let ky_lo = lv1.abs_diff(ob.l).max(lv2.abs_diff(item.lp));
        let ky_hi = (lv1 + ob.l).min(lv2 + item.lp).min(k_max);
        for (k, gk) in g_k.iter().enumerate().take(ky_hi + 1).skip(ky_lo) {
            if !(lv1 + ob.l + k).is_multiple_of(2) || !(lv2 + item.lp + k).is_multiple_of(2) {
                continue;
            }
            let w6 = w6_2(jv1_2, 2, jv2_2, item.jp2, 2 * k, jb2);
            if w6 == 0.0 {
                continue;
            }
            let ph = if k.is_multiple_of(2) { 1.0 } else { -1.0 };
            let coef =
                ph * w6 * ck_j2(lv1, jv1_2, ob.l, jb2, k) * ck_j2(item.lp, item.jp2, lv2, jv2_2, k);
            if coef.abs() > 1.0e-14 {
                let mut u_p2 = psi2_mat.clone();
                for col in 0..m2 {
                    for row in 0..n {
                        u_p2[(row, col)] *= item.u[row];
                    }
                }
                let gk_mat = crate::linalg::matmul(gk, &u_p2);
                let mut p1_ob = psi1_mat.clone();
                for col in 0..m1 {
                    for row in 0..n {
                        p1_ob[(row, col)] *= ob.psi[row];
                    }
                }
                crate::linalg::matmul_tr_a_add(&mut d_mat, -coef, &p1_ob, &gk_mat);
            }
        }
    }
    d_mat
}

fn sym_mat(m: &Mat<f64>) -> Mat<f64> {
    crate::linalg::symmetrize(m)
}

fn build_tdhf_screened_kernels(
    core: &Vn2Core,
    grid: &FeDvr,
    g_k: &[Mat<f64>],
    alpha_d_tdhf_rpa: f64,
    k_max_scr: usize,
) -> (Vec<Mat<f64>>, Vec<Mat<f64>>, f64) {
    let n = grid.n();
    let mut w_k: Vec<Mat<f64>> = g_k.to_vec();
    let mut dw_k: Vec<Mat<f64>> = g_k.iter().map(|_| Mat::zeros(n, n)).collect();
    if core.orbitals.is_empty() || alpha_d_tdhf_rpa <= 0.0 {
        return (w_k, dw_k, 0.0);
    }

    let k_lim = k_max_scr.min(g_k.len() - 1);
    let pis: Vec<Mat<f64>> = (0..=k_lim)
        .into_par_iter()
        .map(|k| {
            let mut pi_k = Mat::<f64>::zeros(n, n);
            let pref = -2.0 / ((2 * k + 1) as f64);
            for oa in &core.orbitals {
                let ja2 = (2.0 * oa.j).round() as usize;
                for (&(ln, jn2), ch) in &core.channels {
                    let ck = ck_j2(oa.l, ja2, ln, jn2, k);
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

    let pi1 = &pis[1];
    let g1 = &g_k[1];
    let r_vec = crate::linalg::col_from_slice(&grid.r);
    let pi1_g1 = crate::linalg::matmul(pi1, g1);
    let pi1_r = crate::linalg::matvec(pi1, &r_vec);
    let eye = Mat::<f64>::identity(n, n);

    let alpha_of_gamma = |gam: f64| -> f64 {
        let a = &eye - Scale(gam) * &pi1_g1;
        let sol = crate::linalg::lu_solve_vec(&a, &pi1_r).unwrap_or_else(|| Col::zeros(n));
        -crate::linalg::dot(r_vec.as_ref(), sol.as_ref())
    };

    let a_hf = alpha_of_gamma(0.0);
    let a_drpa = alpha_of_gamma(1.0);
    let gamma = if alpha_d_tdhf_rpa >= a_hf {
        0.0
    } else if alpha_d_tdhf_rpa <= a_drpa {
        1.0
    } else {
        brentq(|g| alpha_of_gamma(g) - alpha_d_tdhf_rpa, 0.0, 1.0, 1.0e-10)
    };

    for (k, pi_k) in pis.iter().enumerate() {
        let gk = &g_k[k];
        // k = 0 uses full direct monopole dRPA (gamma_0 = 1.0) in 2-body valence-valence Sigma_2;
        // k >= 1 uses ab initio dipole TDHF-RPA local-field factor gamma_lf!
        let gam_use = if k == 0 { 1.0 } else { gamma };
        let gk_pik = crate::linalg::matmul(gk, pi_k);
        let a = &eye - Scale(gam_use) * &gk_pik;
        let wk_raw = crate::linalg::lu_solve_mat(&a, gk).unwrap_or_else(|| gk.clone());
        let wk = sym_mat(&wk_raw);
        let dwk = sym_mat(&crate::linalg::matmul(&gk_pik, &wk));
        w_k[k] = wk;
        dw_k[k] = dwk;
    }
    (w_k, dw_k, gamma)
}

type ChanKey = (usize, usize);
type ChanPair = (ChanKey, ChanKey);
type ActiveBasisMap = BTreeMap<ChanKey, (Vec<f64>, Mat<f64>)>;

fn compute_k0_dyn_gw_sigma1(
    core: &Vn2Core,
    active_basis: &ActiveBasisMap,
    grid: &FeDvr,
    g_k: &[Mat<f64>],
    l_max_ci: usize,
    n_quad: usize,
    pauli_gamma0: f64,
) -> BTreeMap<ChanKey, Mat<f64>> {
    let n = grid.n();
    let mut out = BTreeMap::new();
    if core.orbitals.is_empty() {
        return out;
    }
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
    let mut pi0_terms: Vec<Pi0Term> = Vec::with_capacity(core.orbitals.len());
    for oa in &core.orbitals {
        let ja2 = (2.0 * oa.j).round() as usize;
        let ch = &core.channels[&(oa.l, ja2)];
        let ck = ck_j2(oa.l, ja2, oa.l, ja2, 0);
        let de: Vec<f64> = ch.evals_virt.iter().map(|&e| e - oa.energy_au).collect();
        let nv = ch.evecs_virt.ncols();
        let mut prod = Mat::<f64>::zeros(n, nv);
        for col in 0..nv {
            for row in 0..n {
                prod[(row, col)] = oa.psi[row] * ch.evecs_virt[(row, col)];
            }
        }
        pi0_terms.push(Pi0Term { fac: -2.0 * ck * ck, de, prod });
    }

    let g0 = &g_k[0];
    let eye = Mat::<f64>::identity(n, n);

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
        // Pauli spin-1/2 closed-shell monopole exchange factor 1 - 1/(2s+1) = 0.5 (default)
        let g0_pi0 = crate::linalg::matmul(g0, &pi0);
        let lhs = &eye - Scale(pauli_gamma0) * &g0_pi0;
        let w0 = crate::linalg::lu_solve_mat(&lhs, g0).unwrap_or_else(|| g0.clone());
        sym_mat(&crate::linalg::matmul(&g0_pi0, &w0))
    };

    let dw0_dyn: Vec<Mat<f64>> = omegas.par_iter().map(|&om| eval_dw0(om, false)).collect();
    let dw0_0 = eval_dw0(0.0, false);

    let mut chan_keys = Vec::new();
    for l in 0..=l_max_ci {
        for j2 in j2_list(l) {
            chan_keys.push((l, j2));
        }
    }

    let entries: Vec<((usize, usize), Mat<f64>)> = chan_keys
        .into_par_iter()
        .map(|(l, j2)| {
            let (ev_v, psi_v) = &active_basis[&(l, j2)];
            let e_ref = ev_v[0];
            let ch_m = &core.channels[&(l, j2)];
            let n_all = ch_m.evals_all.len();
            let mut mask_cols = Vec::with_capacity(n_all);
            let mut de_q = Vec::with_capacity(n_all);
            for (m_idx, &em) in ch_m.evals_all.iter().enumerate() {
                let dm = e_ref - em;
                if dm.abs() >= 1.0e-5 {
                    mask_cols.push(m_idx);
                    de_q.push(dm);
                }
            }
            let nq = mask_cols.len();
            let mut vc_q = Mat::<f64>::zeros(n, nq);
            for (c_new, &c_old) in mask_cols.iter().enumerate() {
                vc_q.col_mut(c_new).copy_from(ch_m.evecs_all.col(c_old));
            }
            let mut ker = Mat::<f64>::zeros(n, n);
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
                for j in 0..n {
                    for i in 0..n {
                        ker[(i, j)] += fac * g_om[(i, j)] * dw[(i, j)];
                    }
                }
            }
            for m_idx in ch_m.n_occ..n_all {
                let dm = e_ref - ch_m.evals_all[m_idx];
                if dm.abs() < 1.0e-5 {
                    let pm = ch_m.evecs_all.col(m_idx);
                    for j in 0..n {
                        for i in 0..n {
                            ker[(i, j)] += 0.5 * pm[i] * pm[j] * dw0_0[(i, j)];
                        }
                    }
                } else if dm > 1.0e-5 {
                    let dw_r = eval_dw0(dm, true);
                    let pm = ch_m.evecs_all.col(m_idx);
                    for j in 0..n {
                        for i in 0..n {
                            ker[(i, j)] += pm[i] * pm[j] * dw_r[(i, j)];
                        }
                    }
                }
            }
            let s_dyn =
                sym_mat(&crate::linalg::matmul_tr_a(psi_v, &crate::linalg::matmul(&ker, psi_v)));
            ((l, j2), s_dyn)
        })
        .collect();

    for (k, v) in entries {
        out.insert(k, v);
    }
    out
}

#[allow(clippy::type_complexity)]
fn build_sigma1_and_dsigma1(
    core: &Vn2Core,
    active_basis: &BTreeMap<(usize, usize), (Vec<f64>, Mat<f64>)>,
    grid: &FeDvr,
    g_k: &[Mat<f64>],
    w_k: &[Mat<f64>],
    l_max_ci: usize,
    pauli_gamma0: f64,
) -> (BTreeMap<(usize, usize), Mat<f64>>, BTreeMap<(usize, usize), Mat<f64>>) {
    let mut sigma_by_chan = BTreeMap::new();
    let mut dsigma_by_chan = BTreeMap::new();
    if core.orbitals.is_empty() {
        for (&key, (ev_s, _)) in active_basis {
            let m = ev_s.len();
            sigma_by_chan.insert(key, Mat::zeros(m, m));
            dsigma_by_chan.insert(key, Mat::zeros(m, m));
        }
        return (sigma_by_chan, dsigma_by_chan);
    }

    let k0_dyn =
        compute_k0_dyn_gw_sigma1(core, active_basis, grid, g_k, l_max_ci, 24, pauli_gamma0);
    let k_max = g_k.len() - 1;
    let n = grid.n();
    let chan_entries_ref: Vec<((usize, usize), &ChannelSpec)> =
        core.channels.iter().map(|(&k, v)| (k, v)).collect();

    let mut val_keys = Vec::new();
    for l in 0..=l_max_ci {
        for j2 in j2_list(l) {
            val_keys.push((l, j2));
        }
    }

    let results: Vec<((usize, usize), Mat<f64>, Mat<f64>)> = val_keys
        .into_par_iter()
        .map(|(l, j2)| {
            let (ev_v, psi_v) = &active_basis[&(l, j2)];
            let mv = ev_v.len();
            let e_ref = ev_v[0];
            let mut sig = k0_dyn[&(l, j2)].clone();
            let mut dsig = Mat::<f64>::zeros(mv, mv);
            let inv_2j1 = 1.0 / ((j2 + 1) as f64);

            // 2p-1h diagrams (a + b)
            for oa in &core.orbitals {
                let la = oa.l;
                let ja2 = (2.0 * oa.j).round() as usize;
                let ea = oa.energy_au;
                for &((lm, jm2), ch_m) in &chan_entries_ref {
                    let mut ks_vm = Vec::new();
                    let mut k = l.abs_diff(lm);
                    let kh = (l + lm).min(k_max);
                    while k <= kh {
                        if ck_j2(l, j2, lm, jm2, k).abs() > 1.0e-13 {
                            ks_vm.push(k);
                        }
                        k += 2;
                    }
                    if ks_vm.is_empty() {
                        continue;
                    }
                    let nm = ch_m.evecs_virt.ncols();
                    // Precompute vm_prod[iv] = (vc_m .* psi_v[:, iv])^T of shape (nm, n)
                    let mut vm_prods: Vec<Mat<f64>> = Vec::with_capacity(mv);
                    for iv in 0..mv {
                        let mut p = Mat::<f64>::zeros(nm, n);
                        for col in 0..nm {
                            for row in 0..n {
                                p[(col, row)] = ch_m.evecs_virt[(row, col)] * psi_v[(row, iv)];
                            }
                        }
                        vm_prods.push(p);
                    }

                    for &((ln, jn2), ch_n) in &chan_entries_ref {
                        let ks_dir: Vec<usize> = ks_vm
                            .iter()
                            .copied()
                            .filter(|&k| {
                                (la + ln + k).is_multiple_of(2)
                                    && ck_j2(la, ja2, ln, jn2, k).abs() > 1.0e-13
                            })
                            .collect();
                        if ks_dir.is_empty() {
                            continue;
                        }
                        let nn = ch_n.evecs_virt.ncols();
                        let mn = nm * nn;
                        let mut inv_den = vec![0.0; mn];
                        let mut d_inv_den = vec![0.0; mn];
                        for (im, &em) in ch_m.evals_virt.iter().enumerate().take(nm) {
                            for (in_, &en) in ch_n.evals_virt.iter().enumerate().take(nn) {
                                let d = 1.0 / (e_ref + ea - em - en);
                                let idx = im * nn + in_;
                                inv_den[idx] = d;
                                d_inv_den[idx] = -(d * d);
                            }
                        }
                        let mut an_prod = Mat::<f64>::zeros(n, nn);
                        for col in 0..nn {
                            for row in 0..n {
                                an_prod[(row, col)] = oa.psi[row] * ch_n.evecs_virt[(row, col)];
                            }
                        }

                        let mut x_scr: Vec<(usize, Mat<f64>)> = Vec::with_capacity(ks_dir.len());
                        for &k in &ks_dir {
                            let ang = (if k.is_multiple_of(2) { 1.0 } else { -1.0 })
                                * ck_j2(l, j2, lm, jm2, k)
                                * ck_j2(la, ja2, ln, jn2, k);
                            let yk_b = crate::linalg::matmul(&g_k[k], &an_prod);
                            let yk_s = crate::linalg::matmul(&w_k[k], &an_prod);
                            let mut xb_f = Mat::<f64>::zeros(mv, mn);
                            let mut xs_f = Mat::<f64>::zeros(mv, mn);
                            let mut xs_d = Mat::<f64>::zeros(mv, mn);
                            let mut dxs_d = Mat::<f64>::zeros(mv, mn);
                            for iv in 0..mv {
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
                                && ck_j2(l, j2, ln, jn2, kp).abs() > 1.0e-13
                                && ck_j2(la, ja2, lm, jm2, kp).abs() > 1.0e-13
                            {
                                ks_ex.push(kp);
                            }
                            kp += 2;
                        }
                        if !ks_ex.is_empty() {
                            let mut am_prod = Mat::<f64>::zeros(n, nm);
                            for col in 0..nm {
                                for row in 0..n {
                                    am_prod[(row, col)] = oa.psi[row] * ch_m.evecs_virt[(row, col)];
                                }
                            }
                            let mut vn_prods: Vec<Mat<f64>> = Vec::with_capacity(mv);
                            for iv in 0..mv {
                                let mut p = Mat::<f64>::zeros(n, nn);
                                for col in 0..nn {
                                    for row in 0..n {
                                        p[(row, col)] =
                                            ch_n.evecs_virt[(row, col)] * psi_v[(row, iv)];
                                    }
                                }
                                vn_prods.push(p);
                            }
                            let mut xex_list: Vec<(usize, Mat<f64>)> =
                                Vec::with_capacity(ks_ex.len());
                            for &kp in &ks_ex {
                                let ang_ex = (if kp.is_multiple_of(2) { 1.0 } else { -1.0 })
                                    * ck_j2(l, j2, ln, jn2, kp)
                                    * ck_j2(la, ja2, lm, jm2, kp);
                                let ykp = crate::linalg::matmul(&g_k[kp], &am_prod);
                                let mut xe_f = Mat::<f64>::zeros(mv, mn);
                                for iv in 0..mv {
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
                                let mut xs_d = Mat::<f64>::zeros(mv, mn);
                                let mut dxs_d = Mat::<f64>::zeros(mv, mn);
                                for col in 0..mn {
                                    let d = inv_den[col];
                                    let dd = d_inv_den[col];
                                    for row in 0..mv {
                                        xs_d[(row, col)] = xs_f[(row, col)] * d;
                                        dxs_d[(row, col)] = xs_f[(row, col)] * dd;
                                    }
                                }
                                for (kp, xe_f) in &xex_list {
                                    let w6 = w6_2(j2, jm2, 2 * k, ja2, jn2, 2 * kp);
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
            for oa in &core.orbitals {
                let la = oa.l;
                let ja2 = (2.0 * oa.j).round() as usize;
                let ea = oa.energy_au;
                let mut va_prod_t = Mat::<f64>::zeros(mv, n);
                for iv in 0..mv {
                    for row in 0..n {
                        va_prod_t[(iv, row)] = oa.psi[row] * psi_v[(row, iv)];
                    }
                }
                for ob in &core.orbitals {
                    let lb = ob.l;
                    let jb2 = (2.0 * ob.j).round() as usize;
                    let eb = ob.energy_au;
                    let mut vb_prod_t = Mat::<f64>::zeros(mv, n);
                    for iv in 0..mv {
                        for row in 0..n {
                            vb_prod_t[(iv, row)] = ob.psi[row] * psi_v[(row, iv)];
                        }
                    }
                    for &((lm, jm2), ch_m) in &chan_entries_ref {
                        let mut ks_va = Vec::new();
                        let mut k = l.abs_diff(la);
                        let kh = (l + la).min(k_max);
                        while k <= kh {
                            if (lm + lb + k).is_multiple_of(2)
                                && ck_j2(l, j2, la, ja2, k).abs() > 1.0e-13
                                && ck_j2(lm, jm2, lb, jb2, k).abs() > 1.0e-13
                            {
                                ks_va.push(k);
                            }
                            k += 2;
                        }
                        if ks_va.is_empty() {
                            continue;
                        }
                        let nm = ch_m.evecs_virt.ncols();
                        let inv_den: Vec<f64> = ch_m
                            .evals_virt
                            .iter()
                            .map(|&em| 1.0 / (ea + eb - em - e_ref))
                            .collect();
                        let d_inv_den: Vec<f64> = inv_den.iter().map(|&d| d * d).collect();
                        let mut bm_prod = Mat::<f64>::zeros(n, nm);
                        for col in 0..nm {
                            for row in 0..n {
                                bm_prod[(row, col)] = ob.psi[row] * ch_m.evecs_virt[(row, col)];
                            }
                        }

                        let mut x_dir_s: Vec<(usize, Mat<f64>)> = Vec::with_capacity(ks_va.len());
                        for &k in &ks_va {
                            let ang = (if k.is_multiple_of(2) { 1.0 } else { -1.0 })
                                * ck_j2(l, j2, la, ja2, k)
                                * ck_j2(lm, jm2, lb, jb2, k);
                            let gk_bm = crate::linalg::matmul(&g_k[k], &bm_prod);
                            let wk_bm = crate::linalg::matmul(&w_k[k], &bm_prod);
                            let xb = Scale(ang) * crate::linalg::matmul(&va_prod_t, &gk_bm);
                            let xs = Scale(ang) * crate::linalg::matmul(&va_prod_t, &wk_bm);
                            let mut xb_d = Mat::<f64>::zeros(mv, nm);
                            let mut xb_dd = Mat::<f64>::zeros(mv, nm);
                            for col in 0..nm {
                                let d = inv_den[col];
                                let dd = d_inv_den[col];
                                for row in 0..mv {
                                    xb_d[(row, col)] = xb[(row, col)] * d;
                                    xb_dd[(row, col)] = xb[(row, col)] * dd;
                                }
                            }
                            let scale = inv_2j1 / ((2 * k + 1) as f64);
                            if k > 0 {
                                crate::linalg::matmul_tr_b_add(&mut sig, -scale, &xb_d, &xs);
                            }
                            crate::linalg::matmul_tr_b_add(&mut dsig, -scale, &xb_dd, &xs);
                            x_dir_s.push((k, xs));
                        }

                        let mut ks_vb = Vec::new();
                        let mut kp = l.abs_diff(lb);
                        let kph = (l + lb).min(k_max);
                        while kp <= kph {
                            if (lm + la + kp).is_multiple_of(2)
                                && ck_j2(l, j2, lb, jb2, kp).abs() > 1.0e-13
                                && ck_j2(lm, jm2, la, ja2, kp).abs() > 1.0e-13
                            {
                                ks_vb.push(kp);
                            }
                            kp += 2;
                        }
                        if !ks_vb.is_empty() {
                            let mut am_prod = Mat::<f64>::zeros(n, nm);
                            for col in 0..nm {
                                for row in 0..n {
                                    am_prod[(row, col)] = oa.psi[row] * ch_m.evecs_virt[(row, col)];
                                }
                            }
                            let mut xex: Vec<(usize, Mat<f64>)> = Vec::with_capacity(ks_vb.len());
                            for &kp in &ks_vb {
                                let ang_ex = (if kp.is_multiple_of(2) { 1.0 } else { -1.0 })
                                    * ck_j2(l, j2, lb, jb2, kp)
                                    * ck_j2(lm, jm2, la, ja2, kp);
                                let gkp_am = crate::linalg::matmul(&g_k[kp], &am_prod);
                                let xe = Scale(ang_ex) * crate::linalg::matmul(&vb_prod_t, &gkp_am);
                                xex.push((kp, xe));
                            }
                            for (k, xs) in &x_dir_s {
                                let mut xs_d = Mat::<f64>::zeros(mv, nm);
                                let mut xs_dd = Mat::<f64>::zeros(mv, nm);
                                for col in 0..nm {
                                    let d = inv_den[col];
                                    let dd = d_inv_den[col];
                                    for row in 0..mv {
                                        xs_d[(row, col)] = xs[(row, col)] * d;
                                        xs_dd[(row, col)] = xs[(row, col)] * dd;
                                    }
                                }
                                for (kp, xe) in &xex {
                                    let w6 = w6_2(j2, ja2, 2 * k, jm2, jb2, 2 * kp);
                                    if w6.abs() > 1.0e-14 {
                                        sig -= Scale(inv_2j1 * w6)
                                            * sym_mat(&crate::linalg::matmul_tr_b(&xs_d, xe));
                                        dsig -= Scale(inv_2j1 * w6)
                                            * sym_mat(&crate::linalg::matmul_tr_b(&xs_dd, xe));
                                    }
                                }
                            }
                        }
                    }
                }
            }

            ((l, j2), sym_mat(&sig), sym_mat(&dsig))
        })
        .collect();

    for (k, s, ds) in results {
        sigma_by_chan.insert(k, s);
        dsigma_by_chan.insert(k, ds);
    }
    (sigma_by_chan, dsigma_by_chan)
}

struct ActiveOrb {
    l: usize,
    j2: usize,
    idx: usize,
}

/// Solve first-principles relativistic two-electron valence `CI + MBPT(GW) + TDHF-RPA` for
/// nuclear charge `z` (exact `He` for `z <= 2`, closed-core divalent atoms for `z >= 4`).
///
/// Pass `low_n_levels_cm` (NIST excitation energies only, zero dipole tables) for optional
/// energy-calibrated clock magic wavelength evaluation, and `cache_dir` for disk caching.
pub fn solve_divalent_ci_rpa_cached(
    z: f64,
    compute_magic: bool,
    low_n_levels_cm: Option<&BTreeMap<String, f64>>,
    cache_dir: Option<&Path>,
) -> Result<CiRpaResult> {
    // Deterministic cache key encoding (z_milli, compute_magic, optional NIST level fingerprint)
    let z_milli = (z * 1000.0).round() as i64;
    let cal_tag = match low_n_levels_cm {
        Some(map) if !map.is_empty() => {
            let mut h: u64 = 14695981039346656037;
            for (k, v) in map {
                for b in k.bytes() {
                    h ^= u64::from(b);
                    h = h.wrapping_mul(1099511628211);
                }
                for b in v.to_bits().to_le_bytes() {
                    h ^= u64::from(b);
                    h = h.wrapping_mul(1099511628211);
                }
            }
            format!("cal{:016x}", h)
        }
        _ => "zs".to_string(),
    };
    let cache_path = cache_dir.map(|d| {
        d.join(format!("ci_rpa_v1_z{}_m{}_{}.json", z_milli, usize::from(compute_magic), cal_tag))
    });
    if let Some(ref p) = cache_path {
        if let Ok(raw) = std::fs::read_to_string(p) {
            if let Ok(cached) = serde_json::from_str::<CiRpaResult>(&raw) {
                if !cached.osc_1s0.is_empty() {
                    return Ok(cached);
                }
            }
        }
    }

    let res = solve_divalent_ci_rpa(z, compute_magic, low_n_levels_cm);

    if let Some(ref p) = cache_path {
        if let Some(parent) = p.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        // Serialize including oscillator lists for fast dynamic polarizability queries
        #[derive(Serialize)]
        struct CacheWrap<'a> {
            #[serde(flatten)]
            pub inner: &'a CiRpaResult,
            pub osc_1s0: &'a [CiOscillator],
            pub osc_3p0: &'a [CiOscillator],
            pub delta_alpha_vc_3p0_0: f64,
        }
        let wrap = CacheWrap {
            inner: &res,
            osc_1s0: &res.osc_1s0,
            osc_3p0: &res.osc_3p0,
            delta_alpha_vc_3p0_0: res.delta_alpha_vc_3p0_0,
        };
        let _ = std::fs::write(p, serde_json::to_string(&wrap)?);
    }
    Ok(res)
}

/// Uncached first-principles two-electron `CI + MBPT(GW) + TDHF-RPA` solver.
pub fn solve_divalent_ci_rpa(
    z: f64,
    compute_magic: bool,
    low_n_levels_cm: Option<&BTreeMap<String, f64>>,
) -> CiRpaResult {
    solve_divalent_ci_rpa_ablation(z, compute_magic, low_n_levels_cm, 0.5, true)
}

/// Diagnostic ablation variant of `solve_divalent_ci_rpa` allowing explicit control of the
/// monopole `GW` Pauli self-screening factor `pauli_gamma0` (`0.5` physical vs `1.0` bare dRPA)
/// and core-valence `MBPT` (`use_mbpt = false` yields bare `V^(N-2)` valence CI).
pub fn solve_divalent_ci_rpa_ablation(
    z: f64,
    compute_magic: bool,
    low_n_levels_cm: Option<&BTreeMap<String, f64>>,
    pauli_gamma0: f64,
    use_mbpt: bool,
) -> CiRpaResult {
    let is_coreless = (z.round() as i32) <= 2;
    let nonrel = is_coreless;
    let h_min = if is_coreless { 0.002 } else { 0.004 / (z / 10.0).max(1.0).powf(0.25) };

    let sched_he = [15usize, 15, 11, 9, 7, 6, 5];
    let (r_max, l_max_ci, l_max_basis, edges) = if is_coreless {
        (
            20.0,
            sched_he.len() - 1,
            sched_he.len() - 1,
            FeDvr::graded_edges(20.0, 9, 11, h_min, 2.5, 1.35),
        )
    } else {
        (32.0, 3, 5, FeDvr::graded_edges(32.0, 10, 12, h_min, 4.0, 1.35))
    };

    let grid = FeDvr::new(edges, 7, true);
    let n = grid.n();
    let k_max = 2 * l_max_ci;
    let g_k = grid.build_poisson_kernels(k_max.max(6));

    let core = solve_vn2_core_and_orbitals(z, &grid, &g_k, l_max_basis.max(l_max_ci), nonrel);
    let psi_ns = core.channels[&(0, 1)].evecs_virt.col(0);
    let r_ns: f64 = (0..n).map(|i| psi_ns[i] * psi_ns[i] * grid.r[i]).sum();
    let r_corr = 2.6 * r_ns;

    let active_basis = if is_coreless {
        build_coulomb_sturmian_he_basis(&core, &grid, &sched_he, 1.9)
    } else {
        build_sturmian_dual_orbitals(&core, &grid, 5, 10, r_corr, l_max_ci)
    };

    let (alpha_core_0, dv_dir_0, rpa_u_0) = solve_rpa_dipole(&core, &grid, &g_k, 0.0);
    let (w_k, dw_k, gamma_lf) =
        build_tdhf_screened_kernels(&core, &grid, &g_k, alpha_core_0, k_max.min(4));
    let (sigma1, dsigma1) = if use_mbpt {
        build_sigma1_and_dsigma1(&core, &active_basis, &grid, &g_k, &w_k, l_max_ci, pauli_gamma0)
    } else {
        let mut s1 = BTreeMap::new();
        let mut ds1 = BTreeMap::new();
        for (&key, (ev_s, _)) in &active_basis {
            let m = ev_s.len();
            s1.insert(key, Mat::zeros(m, m));
            ds1.insert(key, Mat::zeros(m, m));
        }
        (s1, ds1)
    };

    let v2_k: Vec<Mat<f64>> = (0..=k_max)
        .map(|k| {
            if use_mbpt && core.n_core > 0 && k <= 4 {
                &g_k[k] + &dw_k[k]
            } else {
                g_k[k].clone()
            }
        })
        .collect();

    let mut orbs: Vec<ActiveOrb> = Vec::new();
    let mut chan_offsets: BTreeMap<(usize, usize), usize> = BTreeMap::new();
    let mut chan_m: BTreeMap<(usize, usize), usize> = BTreeMap::new();
    let mut chan_list: Vec<(usize, usize)> = Vec::new();
    for l in 0..=l_max_ci {
        for j2 in j2_list(l) {
            let mv = active_basis[&(l, j2)].0.len();
            chan_offsets.insert((l, j2), orbs.len());
            chan_m.insert((l, j2), mv);
            chan_list.push((l, j2));
            for idx in 0..mv {
                orbs.push(ActiveOrb { l, j2, idx });
            }
        }
    }
    let n_orbs = orbs.len();

    let mut h1 = Mat::<f64>::zeros(n_orbs, n_orbs);
    let mut z_full = Mat::<f64>::identity(n_orbs, n_orbs);
    for &c in &chan_list {
        let off = chan_offsets[&c];
        let mv = chan_m[&c];
        let (ev_c, _) = &active_basis[&c];
        let sig_c = &sigma1[&c];
        for i in 0..mv {
            for j in 0..mv {
                h1[(off + i, off + j)] = sig_c[(i, j)] + if i == j { ev_c[i] } else { 0.0 };
            }
        }
        if core.n_core > 0 {
            let mut m_mat = Mat::<f64>::identity(mv, mv) - &dsigma1[&c];
            m_mat = sym_mat(&m_mat);
            let (wm, um) = sorted_sym_eigen(&m_mat);
            let mut z_sub = Mat::<f64>::zeros(mv, mv);
            for k in 0..mv {
                let s = 1.0 / wm[k].max(0.5).sqrt();
                for i in 0..mv {
                    let ui = um[(i, k)] * s;
                    for j in 0..mv {
                        z_sub[(i, j)] += ui * um[(j, k)];
                    }
                }
            }
            for i in 0..mv {
                for j in 0..mv {
                    z_full[(off + i, off + j)] = z_sub[(i, j)];
                }
            }
        }
    }

    // Precompute channel-pair radial density matrices P(c1, c2) of shape (n, m1*m2)
    // and screened Slater potentials Y_k(c1, c2, k) = v2_k[k] * P(c1, c2).
    let mut pair_p: BTreeMap<ChanPair, Mat<f64>> = BTreeMap::new();
    for &c1 in &chan_list {
        let (_, p1) = &active_basis[&c1];
        let m1 = p1.ncols();
        for &c2 in &chan_list {
            let (_, p2) = &active_basis[&c2];
            let m2 = p2.ncols();
            let mut mat = Mat::<f64>::zeros(n, m1 * m2);
            for i1 in 0..m1 {
                for i2 in 0..m2 {
                    let col = i1 * m2 + i2;
                    for row in 0..n {
                        mat[(row, col)] = p1[(row, i1)] * p2[(row, i2)];
                    }
                }
            }
            pair_p.insert((c1, c2), mat);
        }
    }

    let mut pair_yk: BTreeMap<(ChanKey, ChanKey, usize), Mat<f64>> = BTreeMap::new();
    for &c1 in &chan_list {
        for &c2 in &chan_list {
            let p_mat = &pair_p[&(c1, c2)];
            let mut k = c1.0.abs_diff(c2.0);
            let kh = (c1.0 + c2.0).min(k_max);
            while k <= kh {
                pair_yk.insert((c1, c2, k), crate::linalg::matmul(&v2_k[k], p_mat));
                k += 2;
            }
        }
    }

    let build_csfs = |j_tot: usize, parity: usize| -> Vec<(usize, usize, f64)> {
        let mut csfs = Vec::new();
        for (a, orb_a) in orbs.iter().enumerate() {
            let la = orb_a.l;
            let ja2 = orb_a.j2;
            for (b, orb_b) in orbs.iter().enumerate().skip(a) {
                let lb = orb_b.l;
                let jb2 = orb_b.j2;
                if (la + lb) % 2 != parity {
                    continue;
                }
                if ja2.abs_diff(jb2) > 2 * j_tot || 2 * j_tot > ja2 + jb2 {
                    continue;
                }
                if a == b && !j_tot.is_multiple_of(2) {
                    continue;
                }
                let eta = if a == b { std::f64::consts::FRAC_1_SQRT_2 } else { 1.0 };
                csfs.push((a, b, eta));
            }
        }
        csfs
    };

    let assemble_h_ci = |csfs: &[(usize, usize, f64)], j_tot: usize| -> Mat<f64> {
        let nc = csfs.len();
        let mut h_mat = Mat::<f64>::zeros(nc, nc);
        if is_coreless {
            for (i, &(a, b, _)) in csfs.iter().enumerate() {
                h_mat[(i, i)] = h1[(a, a)] + h1[(b, b)];
            }
        } else {
            for (i, &(a, b, ea)) in csfs.iter().enumerate() {
                let ja2 = orbs[a].j2;
                let jb2 = orbs[b].j2;
                let ph_ab = if (((ja2 + jb2) / 2) as i32 - (j_tot as i32)).rem_euclid(2) == 0 {
                    1.0
                } else {
                    -1.0
                };
                for (j, &(c, d, ec)) in csfs.iter().enumerate().skip(i) {
                    let mut val = 0.0;
                    if b == d && h1[(a, c)] != 0.0 {
                        val += h1[(a, c)];
                    }
                    if a == c && h1[(b, d)] != 0.0 {
                        val += h1[(b, d)];
                    }
                    if a == d && h1[(b, c)] != 0.0 {
                        val -= ph_ab * h1[(b, c)];
                    }
                    if b == c && h1[(a, d)] != 0.0 {
                        val -= ph_ab * h1[(a, d)];
                    }
                    if val != 0.0 {
                        let vt = ea * ec * val;
                        h_mat[(i, j)] += vt;
                        if i != j {
                            h_mat[(j, i)] += vt;
                        }
                    }
                }
            }
        }

        // Group CSFs by channel pair ((la, ja2), (lb, jb2)) for BLAS-speed two-electron assembly
        let mut blocks: BTreeMap<ChanPair, Vec<(usize, usize, usize, f64)>> = BTreeMap::new();
        for (i, &(a, b, ea)) in csfs.iter().enumerate() {
            let ca = (orbs[a].l, orbs[a].j2);
            let cb = (orbs[b].l, orbs[b].j2);
            blocks.entry((ca, cb)).or_default().push((i, orbs[a].idx, orbs[b].idx, ea));
        }
        let bkeys: Vec<ChanPair> = blocks.keys().copied().collect();

        for (bi, &k1) in bkeys.iter().enumerate() {
            let (ca, cb) = k1;
            let (la, ja2) = ca;
            let (lb, jb2) = cb;
            let rows = &blocks[&k1];
            let mc_a = chan_m[&ca];
            let mc_b = chan_m[&cb];
            let _ = (mc_a, mc_b);

            for (bj, &k2) in bkeys.iter().enumerate().skip(bi) {
                let (cc, cd) = k2;
                let (lc, jc2) = cc;
                let (ld, jd2) = cd;
                let cols = &blocks[&k2];
                let mc = chan_m[&cc];
                let md = chan_m[&cd];

                let mut sub = Mat::<f64>::zeros(rows.len(), cols.len());
                let k_lo = la.abs_diff(lc).max(lb.abs_diff(ld));
                let k_hi = (la + lc).min(lb + ld).min(k_max);
                let ph_dir = if ((jb2 + jc2) / 2 + j_tot).is_multiple_of(2) { 1.0 } else { -1.0 };
                for k in k_lo..=k_hi {
                    if !(la + lc + k).is_multiple_of(2) || !(lb + ld + k).is_multiple_of(2) {
                        continue;
                    }
                    let w6 = w6_2(ja2, jb2, 2 * j_tot, jd2, jc2, 2 * k);
                    if w6 == 0.0 {
                        continue;
                    }
                    let ang = ph_dir * w6 * ck_j2(la, ja2, lc, jc2, k) * ck_j2(lb, jb2, ld, jd2, k);
                    if ang.abs() < 1.0e-14 {
                        continue;
                    }
                    let rk = crate::linalg::matmul_tr_a(&pair_p[&(ca, cc)], &pair_yk[&(cb, cd, k)]);
                    for (ri, &(_, ia, ib, _)) in rows.iter().enumerate() {
                        for (ci, &(_, ic, id, _)) in cols.iter().enumerate() {
                            sub[(ri, ci)] += ang * rk[(ia * mc + ic, ib * md + id)];
                        }
                    }
                }

                let ph_ex_tot = if (((jc2 + jd2) / 2) as i32 - (j_tot as i32)).rem_euclid(2) == 0 {
                    -1.0
                } else {
                    1.0
                };
                let ph_dir_ex =
                    if ((jb2 + jd2) / 2 + j_tot).is_multiple_of(2) { 1.0 } else { -1.0 };
                let k_lo_e = la.abs_diff(ld).max(lb.abs_diff(lc));
                let k_hi_e = (la + ld).min(lb + lc).min(k_max);
                for k in k_lo_e..=k_hi_e {
                    if !(la + ld + k).is_multiple_of(2) || !(lb + lc + k).is_multiple_of(2) {
                        continue;
                    }
                    let w6 = w6_2(ja2, jb2, 2 * j_tot, jc2, jd2, 2 * k);
                    if w6 == 0.0 {
                        continue;
                    }
                    let ang = ph_ex_tot
                        * ph_dir_ex
                        * w6
                        * ck_j2(la, ja2, ld, jd2, k)
                        * ck_j2(lb, jb2, lc, jc2, k);
                    if ang.abs() < 1.0e-14 {
                        continue;
                    }
                    let rk = crate::linalg::matmul_tr_a(&pair_p[&(ca, cd)], &pair_yk[&(cb, cc, k)]);
                    for (ri, &(_, ia, ib, _)) in rows.iter().enumerate() {
                        for (ci, &(_, ic, id, _)) in cols.iter().enumerate() {
                            sub[(ri, ci)] += ang * rk[(ia * md + id, ib * mc + ic)];
                        }
                    }
                }

                for (ri, &(row_idx, _, _, ea)) in rows.iter().enumerate() {
                    for (ci, &(col_idx, _, _, ec)) in cols.iter().enumerate() {
                        let v = sub[(ri, ci)] * ea * ec;
                        h_mat[(row_idx, col_idx)] += v;
                        if bi != bj {
                            h_mat[(col_idx, row_idx)] += v;
                        }
                    }
                }
            }
        }
        sym_mat(&h_mat)
    };

    let csf_0e = build_csfs(0, 0);
    let (ev_0e, vec_0e) = sorted_sym_eigen(&assemble_h_ci(&csf_0e, 0));
    let e_1s0 = ev_0e[0];
    let psi_1s0 = vec_0e.col(0).to_owned();

    let csf_1o = build_csfs(1, 1);
    let (ev_1o, vec_1o) = sorted_sym_eigen(&assemble_h_ci(&csf_1o, 1));

    let (csf_0o, ev_0o, vec_0o, csf_1e, ev_1e, vec_1e) = if compute_magic {
        let c0o = build_csfs(0, 1);
        let (e0o, v0o) = sorted_sym_eigen(&assemble_h_ci(&c0o, 0));
        let c1e = build_csfs(1, 0);
        let (e1e, v1e) = sorted_sym_eigen(&assemble_h_ci(&c1e, 1));
        (c0o, e0o, v0o, c1e, e1e, v1e)
    } else {
        (vec![], vec![], Mat::zeros(0, 0), vec![], vec![], Mat::zeros(0, 0))
    };

    let build_d1_matrix = |dv_dir: &[f64], rpa_u: &[RpaChannelItem]| -> Mat<f64> {
        let mut d1 = Mat::<f64>::zeros(n_orbs, n_orbs);
        for &c1 in &chan_list {
            let (l1, j1_2) = c1;
            let off1 = chan_offsets[&c1];
            let m1 = chan_m[&c1];
            let (_, psi1) = &active_basis[&c1];
            for &c2 in &chan_list {
                let (l2, j2_2) = c2;
                if l1.abs_diff(l2) != 1 || j1_2.abs_diff(j2_2) > 2 {
                    continue;
                }
                let off2 = chan_offsets[&c2];
                let m2 = chan_m[&c2];
                let (_, psi2) = &active_basis[&c2];
                let block = compute_rpa_valence_dipole_matrix(
                    l1, j1_2, psi1, l2, j2_2, psi2, &core, &grid, &g_k, dv_dir, rpa_u,
                );
                for i in 0..m1 {
                    for j in 0..m2 {
                        d1[(off1 + i, off2 + j)] = block[(i, j)];
                    }
                }
            }
        }
        if core.n_core > 0 {
            crate::linalg::matmul(&crate::linalg::matmul(&z_full, &d1), &z_full)
        } else {
            d1
        }
    };

    let build_two_elec_dipole_vec = |csfs_f: &[(usize, usize, f64)],
                                     csfs_i: &[(usize, usize, f64)],
                                     psi_i: &Col<f64>,
                                     d1: &Mat<f64>|
     -> Col<f64> {
        let sq3 = 3.0_f64.sqrt();
        let mut by_orb_i: Vec<Vec<(usize, f64)>> = vec![vec![]; n_orbs];
        for (idx_i, &(c, d, ei)) in csfs_i.iter().enumerate() {
            let ci_amp = psi_i[idx_i] * ei;
            if ci_amp.abs() < 1.0e-14 {
                continue;
            }
            let jc2 = orbs[c].j2;
            let jd2 = orbs[d].j2;
            let ex_i = if ((jc2 + jd2) / 2).is_multiple_of(2) { -1.0 } else { 1.0 };
            by_orb_i[d].push((c, ci_amp));
            by_orb_i[c].push((d, ex_i * ci_amp));
        }
        let mut vec = Col::<f64>::zeros(csfs_f.len());
        for (idx_f, &(a, b, ef)) in csfs_f.iter().enumerate() {
            let ja2 = orbs[a].j2;
            let jb2 = orbs[b].j2;
            let ex_f = if (((ja2 + jb2) / 2) as i32 - 1).rem_euclid(2) == 0 { -1.0 } else { 1.0 };
            let mut acc = 0.0;
            for &(c_act, amp) in &by_orb_i[b] {
                let d_ac = d1[(a, c_act)];
                if d_ac != 0.0 {
                    let w6 = w6_2(ja2, 2, jb2, 0, orbs[c_act].j2, 2);
                    if w6 != 0.0 {
                        let ph = if ((ja2 + jb2) / 2 + 1).is_multiple_of(2) { 1.0 } else { -1.0 };
                        acc += amp * ph * sq3 * w6 * d_ac;
                    }
                }
            }
            for &(c_act, amp) in &by_orb_i[a] {
                let d_bc = d1[(b, c_act)];
                if d_bc != 0.0 {
                    let w6 = w6_2(jb2, 2, ja2, 0, orbs[c_act].j2, 2);
                    if w6 != 0.0 {
                        let ph = if ((jb2 + ja2) / 2 + 1).is_multiple_of(2) { 1.0 } else { -1.0 };
                        acc += ex_f * amp * ph * sq3 * w6 * d_bc;
                    }
                }
            }
            vec[idx_f] = ef * acc;
        }
        vec
    };

    let orbital_occupations = |csfs: &[(usize, usize, f64)], psi: &Col<f64>| -> Vec<f64> {
        let mut occ = vec![0.0; n_orbs];
        for (idx, &(a, b, _)) in csfs.iter().enumerate() {
            let p2 = psi[idx] * psi[idx];
            occ[a] += p2;
            occ[b] += p2;
        }
        occ
    };

    let occ_1s0 = orbital_occupations(&csf_0e, &psi_1s0);

    let delta_alpha_vc =
        |occ: &[f64], dv_dir: &[f64], rpa_u: &[RpaChannelItem], omega_au: f64| -> f64 {
            if core.orbitals.is_empty() {
                return 0.0;
            }
            let w2 = omega_au * omega_au;
            let mut tot = 0.0;
            for oa in &core.orbitals {
                let la = oa.l;
                let ja2 = (2.0 * oa.j).round() as usize;
                let psi_a_col = crate::linalg::mat_from_col_slice(n, 1, &oa.psi);
                for &c in &chan_list {
                    let (lv, jv2) = c;
                    if lv.abs_diff(la) != 1 || jv2.abs_diff(ja2) > 2 {
                        continue;
                    }
                    let off = chan_offsets[&c];
                    let mv = chan_m[&c];
                    let max_occ = occ[off..off + mv].iter().copied().fold(0.0_f64, f64::max);
                    if max_occ < 1.0e-6 {
                        continue;
                    }
                    let (ev_c, psi_c) = &active_basis[&c];
                    let d_va = compute_rpa_valence_dipole_matrix(
                        lv, jv2, psi_c, la, ja2, &psi_a_col, &core, &grid, &g_k, dv_dir, rpa_u,
                    );
                    for i in 0..mv {
                        let oc = occ[off + i];
                        if oc > 1.0e-6 {
                            let de = ev_c[i] - oa.energy_au;
                            let d = d_va[(i, 0)];
                            tot -= (2.0 / 3.0) * (oc / ((jv2 + 1) as f64)) * (de * d * d)
                                / (de * de - w2);
                        }
                    }
                }
            }
            tot
        };

    let d1_0 = build_d1_matrix(&dv_dir_0, &rpa_u_0);
    let dvec_1s0_0 = crate::linalg::matvec_tr(
        &vec_1o,
        &build_two_elec_dipole_vec(&csf_1o, &csf_0e, &psi_1s0, &d1_0),
    );
    let de_1o: Vec<f64> = ev_1o.iter().map(|&e| e - e_1s0).collect();
    let dvc_1s0_0 = delta_alpha_vc(&occ_1s0, &dv_dir_0, &rpa_u_0, 0.0);
    let alpha0_1s0: f64 = (0..de_1o.len())
        .map(|k| (2.0 / 3.0) * dvec_1s0_0[k] * dvec_1s0_0[k] / de_1o[k])
        .sum::<f64>()
        + alpha_core_0
        + dvc_1s0_0;

    let idx_1p1 = (0..dvec_1s0_0.nrows())
        .max_by(|&a, &b| {
            (dvec_1s0_0[a] * dvec_1s0_0[a]).total_cmp(&(dvec_1s0_0[b] * dvec_1s0_0[b]))
        })
        .unwrap_or(0);
    let e_1p1_cm = de_1o[idx_1p1] * HA_TO_CM;
    let d_1s0_1p1 = dvec_1s0_0[idx_1p1].abs();
    let osc_1s0: Vec<CiOscillator> = de_1o
        .iter()
        .enumerate()
        .filter(|&(k, _)| dvec_1s0_0[k].abs() > 1.0e-5)
        .map(|(k, &de)| CiOscillator { de_au: de, d_au: dvec_1s0_0[k] })
        .collect();

    if !compute_magic {
        return CiRpaResult {
            z,
            n_core: core.n_core,
            r_max,
            r_corr,
            gamma_lf,
            ground_energy_ha: e_1s0,
            alpha0_1s0_au: alpha0_1s0,
            alpha_core_0_au: alpha_core_0,
            delta_alpha_vc_1s0_0: dvc_1s0_0,
            e_1p1_cm,
            d_1s0_1p1_au: d_1s0_1p1,
            alpha0_3p0_au: None,
            e_3p0_cm: None,
            magic_wavelength_zero_shot_nm: None,
            magic_wavelength_calibrated_nm: None,
            top_3p0_transitions: vec![],
            osc_1s0,
            osc_3p0: vec![],
            delta_alpha_vc_3p0_0: 0.0,
        };
    }

    let e_3p0 = ev_0o[0];
    let psi_3p0 = vec_0o.col(0).to_owned();
    let occ_3p0 = orbital_occupations(&csf_0o, &psi_3p0);
    let dvec_3p0_0 = crate::linalg::matvec_tr(
        &vec_1e,
        &build_two_elec_dipole_vec(&csf_1e, &csf_0o, &psi_3p0, &d1_0),
    );
    let de_1e: Vec<f64> = ev_1e.iter().map(|&e| e - e_3p0).collect();
    let dvc_3p0_0 = delta_alpha_vc(&occ_3p0, &dv_dir_0, &rpa_u_0, 0.0);
    let alpha0_3p0: f64 = (0..de_1e.len())
        .map(|k| (2.0 / 3.0) * dvec_3p0_0[k] * dvec_3p0_0[k] / de_1e[k])
        .sum::<f64>()
        + alpha_core_0
        + dvc_3p0_0;
    let e_3p0_cm = (e_3p0 - e_1s0) * HA_TO_CM;

    let mut top_idx: Vec<usize> = (0..de_1e.len()).collect();
    top_idx.sort_by(|&a, &b| {
        let sa = (dvec_3p0_0[a] * dvec_3p0_0[a]) / de_1e[a].abs().max(1.0e-4);
        let sb = (dvec_3p0_0[b] * dvec_3p0_0[b]) / de_1e[b].abs().max(1.0e-4);
        sb.total_cmp(&sa)
    });
    top_idx.truncate(6);
    let top_3p0_transitions: Vec<CiRpaTransition> = top_idx
        .into_iter()
        .map(|k| CiRpaTransition {
            idx: k,
            de_cm: de_1e[k] * HA_TO_CM,
            e_total_cm: (ev_1e[k] - e_1s0) * HA_TO_CM,
            d_au: dvec_3p0_0[k].abs(),
        })
        .collect();

    let eval_diff_alpha = |omega_au: f64, de_1o_use: &[f64], de_1e_use: &[f64]| -> f64 {
        let (ac, dv_w, ru_w) = solve_rpa_dipole(&core, &grid, &g_k, omega_au);
        let d1_w = build_d1_matrix(&dv_w, &ru_w);
        let dv1s = crate::linalg::matvec_tr(
            &vec_1o,
            &build_two_elec_dipole_vec(&csf_1o, &csf_0e, &psi_1s0, &d1_w),
        );
        let dv3p = crate::linalg::matvec_tr(
            &vec_1e,
            &build_two_elec_dipole_vec(&csf_1e, &csf_0o, &psi_3p0, &d1_w),
        );
        let w2 = omega_au * omega_au;
        let a_1s: f64 = (0..de_1o_use.len())
            .map(|k| {
                (2.0 / 3.0) * de_1o_use[k] * dv1s[k] * dv1s[k] / (de_1o_use[k] * de_1o_use[k] - w2)
            })
            .sum::<f64>()
            + ac
            + delta_alpha_vc(&occ_1s0, &dv_w, &ru_w, omega_au);
        let a_3p: f64 = (0..de_1e_use.len())
            .map(|k| {
                (2.0 / 3.0) * de_1e_use[k] * dv3p[k] * dv3p[k] / (de_1e_use[k] * de_1e_use[k] - w2)
            })
            .sum::<f64>()
            + ac
            + delta_alpha_vc(&occ_3p0, &dv_w, &ru_w, omega_au);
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
            if p < 0.15 && p - *merged.last().unwrap() > 5.0e-4 {
                merged.push(p);
            }
        }
        merged.push(0.15);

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
                    .map(|k| {
                        (2.0 / 3.0) * de_1o_use[k] * dvec_1s0_0[k] * dvec_1s0_0[k]
                            / (de_1o_use[k] * de_1o_use[k] - w2)
                    })
                    .sum::<f64>()
                    + alpha_core_0
                    + dvc_1s0_0;
                let a3: f64 = (0..de_1e_use.len())
                    .map(|k| {
                        (2.0 / 3.0) * de_1e_use[k] * dvec_3p0_0[k] * dvec_3p0_0[k]
                            / (de_1e_use[k] * de_1e_use[k] - w2)
                    })
                    .sum::<f64>()
                    + alpha_core_0
                    + dvc_3p0_0;
                let f = a3 - a1;
                if let (Some(pw), Some(pf)) = (prev_w, prev_f) {
                    if pf * f <= 0.0 && a1 > 10.0 && a3 > 10.0 {
                        let fa = eval_diff_alpha(pw, de_1o_use, de_1e_use);
                        let fb = eval_diff_alpha(w, de_1o_use, de_1e_use);
                        if fa * fb <= 0.0 {
                            let wf =
                                brentq(|x| eval_diff_alpha(x, de_1o_use, de_1e_use), pw, w, 1.0e-9);
                            return Some(NM_HA_CONV / wf);
                        }
                        let wa = (pw - 0.005).max(w_lo);
                        let wb = (w + 0.005).min(w_hi);
                        let fa2 = eval_diff_alpha(wa, de_1o_use, de_1e_use);
                        let fb2 = eval_diff_alpha(wb, de_1o_use, de_1e_use);
                        if fa2 * fb2 <= 0.0 {
                            let wf = brentq(
                                |x| eval_diff_alpha(x, de_1o_use, de_1e_use),
                                wa,
                                wb,
                                1.0e-9,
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

    let magic_zs = find_clock_magic_nm(&de_1o, &de_1e);

    let magic_cal = if let Some(lvls) = low_n_levels_cm {
        let mut de_1o_cal = de_1o.clone();
        let mut de_1e_cal = de_1e.clone();
        let e_1p1_exp = lvls.iter().find(|(k, _)| k.ends_with("_1P1")).map(|(_, &v)| v);
        let e_3p0_exp = lvls.iter().find(|(k, _)| k.ends_with("_3P0")).map(|(_, &v)| v);
        if let Some(e1p) = e_1p1_exp {
            de_1o_cal[idx_1p1] = e1p / HA_TO_CM;
        }
        if let Some(e3p) = e_3p0_exp {
            let e_3d1_exp = lvls.iter().find(|(k, _)| k.ends_with("_3D1")).map(|(_, &v)| v);
            let e_3s1_exp = lvls.iter().find(|(k, _)| k.ends_with("_3S1")).map(|(_, &v)| v);
            let mut best_3d1 = None;
            let mut best_3s1 = None;
            for k in 0..de_1e.len() {
                if dvec_3p0_0[k] * dvec_3p0_0[k] < 0.25 || de_1e[k] < 0.005 {
                    continue;
                }
                let v = vec_1e.col(k);
                let mut w_sd = 0.0;
                let mut w_ss = 0.0;
                for (ci, &(a, b, _)) in csf_1e.iter().enumerate() {
                    let la = orbs[a].l;
                    let lb = orbs[b].l;
                    let p2 = v[ci] * v[ci];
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
        magic_zs
    };

    let osc_3p0: Vec<CiOscillator> = de_1e
        .iter()
        .enumerate()
        .filter(|&(k, _)| dvec_3p0_0[k].abs() > 1.0e-5)
        .map(|(k, &de)| CiOscillator { de_au: de, d_au: dvec_3p0_0[k] })
        .collect();

    CiRpaResult {
        z,
        n_core: core.n_core,
        r_max,
        r_corr,
        gamma_lf,
        ground_energy_ha: e_1s0,
        alpha0_1s0_au: alpha0_1s0,
        alpha_core_0_au: alpha_core_0,
        delta_alpha_vc_1s0_0: dvc_1s0_0,
        e_1p1_cm,
        d_1s0_1p1_au: d_1s0_1p1,
        alpha0_3p0_au: Some(alpha0_3p0),
        e_3p0_cm: Some(e_3p0_cm),
        magic_wavelength_zero_shot_nm: magic_zs,
        magic_wavelength_calibrated_nm: magic_cal,
        top_3p0_transitions,
        osc_1s0,
        osc_3p0,
        delta_alpha_vc_3p0_0: dvc_3p0_0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ci_rpa_exact_helium_ground_energy_and_polarizability() {
        let he = solve_divalent_ci_rpa(2.0, false, None);
        let e_err = (he.ground_energy_ha - (-2.903724377)).abs() / 2.903724377;
        let a_err = (he.alpha0_1s0_au - 1.383192).abs() / 1.383192;
        assert!(e_err < 1.5e-4, "He E_1S0={:.6} Ha (rel err {:.2e})", he.ground_energy_ha, e_err);
        assert!(a_err < 1.0e-3, "He alpha0={:.6} a0^3 (rel err {:.2e})", he.alpha0_1s0_au, a_err);
    }
}
