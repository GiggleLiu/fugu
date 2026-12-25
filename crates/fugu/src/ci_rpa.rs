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
//!    caching under `~/.cache/fugu/ci_rpa_v2_*.json`.

use std::collections::BTreeMap;
use std::path::Path;

use crate::par::*;
use anyhow::Result;
use colmat::{Col, Mat, Par, Scale};
use serde::{Deserialize, Serialize};

use crate::angular::{ck_j, wigner6j};
use crate::constants::{core_config_for_electrons, HA_TO_CM};
use crate::core_df::{build_fock_exchange, CoreOrbital};
use crate::fedvr::FeDvr;

mod core_basis;
mod mbpt;
use core_basis::*;
use mbpt::*;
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
    #[serde(default, skip_serializing)]
    pub imag_pol_1s0_au: Vec<f64>,
}

/// Number of rational-mapped Gauss-Legendre imaginary-frequency nodes for closed-shell divalent `C6`.
pub const DIVALENT_C6_GRID_N: usize = 24;

/// Compute closed-shell ground-state van der Waals `C6` in atomic units (`E_h * a0^6`)
/// from two `CiRpaResult` imaginary-frequency polarizability curves.
pub fn compute_divalent_ground_c6_au(a: &CiRpaResult, b: &CiRpaResult) -> Result<f64> {
    anyhow::ensure!(
        a.imag_pol_1s0_au.len() == DIVALENT_C6_GRID_N
            && b.imag_pol_1s0_au.len() == DIVALENT_C6_GRID_N,
        "missing imaginary-frequency polarizability curve for divalent ground-state C6"
    );
    let (_, weights) = crate::numerics::casimir_polder_grid(
        DIVALENT_C6_GRID_N,
        crate::numerics::CASIMIR_POLDER_XI0_AU,
    );
    Ok(crate::numerics::casimir_polder_integral(&weights, &a.imag_pol_1s0_au, &b.imag_pol_1s0_au))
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

use crate::core_df::K0DynGwKernel;

fn brentq(f: impl FnMut(f64) -> f64, a: f64, b: f64, tol: f64) -> f64 {
    crate::numerics::bisect(f, a, b, tol, 1.0e-14, 80)
}

fn sorted_sym_eigen(h: &Mat<f64>) -> (Vec<f64>, Mat<f64>) {
    crate::linalg::symmetric_eigen(h)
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
        d.join(format!("ci_rpa_v2_z{}_m{}_{}.json", z_milli, usize::from(compute_magic), cal_tag))
    });
    if let Some(ref p) = cache_path {
        if let Ok(raw) = std::fs::read_to_string(p) {
            if let Ok(cached) = serde_json::from_str::<CiRpaResult>(&raw) {
                if !cached.osc_1s0.is_empty() && cached.imag_pol_1s0_au.len() == DIVALENT_C6_GRID_N
                {
                    return Ok(cached);
                }
            }
        }
    }

    let res = solve_divalent_ci_rpa(z, compute_magic, low_n_levels_cm);

    #[cfg(not(target_arch = "wasm32"))]
    if let Some(ref p) = cache_path {
        if let Some(parent) = p.parent() {
            // Serialize including oscillator lists for fast dynamic polarizability queries
            #[derive(Serialize)]
            struct CacheWrap<'a> {
                #[serde(flatten)]
                pub inner: &'a CiRpaResult,
                pub osc_1s0: &'a [CiOscillator],
                pub osc_3p0: &'a [CiOscillator],
                pub delta_alpha_vc_3p0_0: f64,
                pub imag_pol_1s0_au: &'a [f64],
            }
            let wrap = CacheWrap {
                inner: &res,
                osc_1s0: &res.osc_1s0,
                osc_3p0: &res.osc_3p0,
                delta_alpha_vc_3p0_0: res.delta_alpha_vc_3p0_0,
                imag_pol_1s0_au: &res.imag_pol_1s0_au,
            };
            if let Ok(bytes) = serde_json::to_vec(&wrap) {
                let _ = crate::disk_cache::write_atomic(p, parent, &bytes);
            }
        }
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
fn solve_divalent_ci_rpa_ablation(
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

    let mut rpa_ws = RpaDipoleWorkspace::new(&core, &grid, &g_k);
    let (alpha_core_0, dv_dir_0, rpa_u_0) = rpa_ws.solve(&core, &grid, &g_k, 0.0);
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

    let mut pair_yk_jobs: Vec<(ChanKey, ChanKey, usize)> = Vec::new();
    for &c1 in &chan_list {
        for &c2 in &chan_list {
            let mut k = c1.0.abs_diff(c2.0);
            let kh = (c1.0 + c2.0).min(k_max);
            while k <= kh {
                pair_yk_jobs.push((c1, c2, k));
                k += 2;
            }
        }
    }
    let pair_yk_entries: Vec<((ChanKey, ChanKey, usize), Mat<f64>)> = pair_yk_jobs
        .into_par_iter()
        .map(|(c1, c2, k)| ((c1, c2, k), crate::linalg::matmul(&v2_k[k], &pair_p[&(c1, c2)])))
        .collect();
    let mut pair_yk: BTreeMap<(ChanKey, ChanKey, usize), Mat<f64>> = BTreeMap::new();
    for (key, mat) in pair_yk_entries {
        pair_yk.insert(key, mat);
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

        // Parallelize upper-triangle `(bi, bj)` two-electron CI block assembly across `rayon`
        let blk_pairs: Vec<(usize, usize)> =
            (0..bkeys.len()).flat_map(|bi| (bi..bkeys.len()).map(move |bj| (bi, bj))).collect();
        let pair_p_ref = &pair_p;
        let pair_yk_ref = &pair_yk;
        let blocks_ref = &blocks;
        let bkeys_ref = &bkeys;
        let chan_m_ref = &chan_m;
        let blk_results: Vec<(usize, usize, Mat<f64>)> = blk_pairs
            .into_par_iter()
            .map(|(bi, bj)| {
                let (ca, cb) = bkeys_ref[bi];
                let (la, ja2) = ca;
                let (lb, jb2) = cb;
                let rows = &blocks_ref[&(ca, cb)];
                let (cc, cd) = bkeys_ref[bj];
                let (lc, jc2) = cc;
                let (ld, jd2) = cd;
                let cols = &blocks_ref[&(cc, cd)];
                let mc = chan_m_ref[&cc];
                let md = chan_m_ref[&cd];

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
                    let rk = crate::linalg::matmul_tr_a(
                        &pair_p_ref[&(ca, cc)],
                        &pair_yk_ref[&(cb, cd, k)],
                    );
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
                    let rk = crate::linalg::matmul_tr_a(
                        &pair_p_ref[&(ca, cd)],
                        &pair_yk_ref[&(cb, cc, k)],
                    );
                    for (ri, &(_, ia, ib, _)) in rows.iter().enumerate() {
                        for (ci, &(_, ic, id, _)) in cols.iter().enumerate() {
                            sub[(ri, ci)] += ang * rk[(ia * md + id, ib * mc + ic)];
                        }
                    }
                }
                (bi, bj, sub)
            })
            .collect();

        for (bi, bj, sub) in blk_results {
            let rows = &blocks[&bkeys[bi]];
            let cols = &blocks[&bkeys[bj]];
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
        sym_mat(&h_mat)
    };

    let csf_0e = build_csfs(0, 0);
    let csf_1o = build_csfs(1, 1);
    let (csf_0o, csf_1e) =
        if compute_magic { (build_csfs(0, 1), build_csfs(1, 0)) } else { (Vec::new(), Vec::new()) };
    let h_0e = assemble_h_ci(&csf_0e, 0);
    let h_1o = assemble_h_ci(&csf_1o, 1);
    let (h_0o, h_1e) = if compute_magic {
        (assemble_h_ci(&csf_0o, 0), assemble_h_ci(&csf_1e, 1))
    } else {
        (Mat::zeros(0, 0), Mat::zeros(0, 0))
    };
    let eig_results: Vec<(Vec<f64>, Mat<f64>)> = if compute_magic {
        [&h_0e, &h_1o, &h_0o, &h_1e].into_par_iter().map(sorted_sym_eigen).collect()
    } else {
        [&h_0e, &h_1o].into_par_iter().map(sorted_sym_eigen).collect()
    };
    let mut eig_iter = eig_results.into_iter();
    let (ev_0e, vec_0e) = eig_iter.next().unwrap();
    let (ev_1o, vec_1o) = eig_iter.next().unwrap();
    let (ev_0o, vec_0o, ev_1e, vec_1e) = if compute_magic {
        let (e0o, v0o) = eig_iter.next().unwrap();
        let (e1e, v1e) = eig_iter.next().unwrap();
        (e0o, v0o, e1e, v1e)
    } else {
        (vec![], Mat::zeros(0, 0), vec![], Mat::zeros(0, 0))
    };
    let e_1s0 = ev_0e[0];
    let psi_1s0 = vec_0e.col(0).to_owned();

    // Precompute static RPA dipole exchange kernels ONCE across all valence dipole channel pairs
    let mut d1_pair_specs: Vec<(ChanKey, ChanKey)> = Vec::new();
    for &c1 in &chan_list {
        for &c2 in &chan_list {
            if c1.0.abs_diff(c2.0) == 1 && c1.1.abs_diff(c2.1) <= 2 {
                d1_pair_specs.push((c1, c2));
            }
        }
    }
    let d1_kernels: Vec<(ChanKey, ChanKey, RpaDipolePairKernel)> = d1_pair_specs
        .into_par_iter()
        .map(|(c1, c2)| {
            let kern = RpaDipolePairKernel::build(
                c1.0,
                c1.1,
                &active_basis[&c1].1,
                c2.0,
                c2.1,
                &active_basis[&c2].1,
                &core,
                &g_k,
                &rpa_ws.pairs,
            );
            (c1, c2, kern)
        })
        .collect();

    let build_d1_matrix = |dv_dir: &[f64], rpa_u: &[RpaChannelItem]| -> Mat<f64> {
        let blocks: Vec<(usize, usize, Mat<f64>)> = d1_kernels
            .par_iter()
            .map(|(c1, c2, kern)| {
                let block =
                    kern.eval(&active_basis[c1].1, &active_basis[c2].1, &grid, dv_dir, rpa_u);
                (chan_offsets[c1], chan_offsets[c2], block)
            })
            .collect();
        let mut d1 = Mat::<f64>::zeros(n_orbs, n_orbs);
        for (off1, off2, block) in blocks {
            for i in 0..block.nrows() {
                for j in 0..block.ncols() {
                    d1[(off1 + i, off2 + j)] = block[(i, j)];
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

    // Precompute static RPA dipole kernels for core-valence Pauli blocking `delta_alpha_vc`
    struct VcKernel {
        oa_idx: usize,
        c: ChanKey,
        off: usize,
        mv: usize,
        psi_a_col: Mat<f64>,
        kern: RpaDipolePairKernel,
    }
    let mut vc_specs: Vec<(usize, ChanKey)> = Vec::new();
    for (oa_idx, oa) in core.orbitals.iter().enumerate() {
        let ja2 = (2.0 * oa.j).round() as usize;
        for &c in &chan_list {
            if c.0.abs_diff(oa.l) == 1 && c.1.abs_diff(ja2) <= 2 {
                vc_specs.push((oa_idx, c));
            }
        }
    }
    let vc_kernels: Vec<VcKernel> = vc_specs
        .into_par_iter()
        .map(|(oa_idx, c)| {
            let oa = &core.orbitals[oa_idx];
            let ja2 = (2.0 * oa.j).round() as usize;
            let psi_a_col = crate::linalg::mat_from_col_slice(n, 1, &oa.psi);
            let kern = RpaDipolePairKernel::build(
                c.0,
                c.1,
                &active_basis[&c].1,
                oa.l,
                ja2,
                &psi_a_col,
                &core,
                &g_k,
                &rpa_ws.pairs,
            );
            VcKernel { oa_idx, c, off: chan_offsets[&c], mv: chan_m[&c], psi_a_col, kern }
        })
        .collect();

    let delta_alpha_vc_w2 =
        |occ: &[f64], dv_dir: &[f64], rpa_u: &[RpaChannelItem], w2: f64| -> f64 {
            if core.orbitals.is_empty() {
                return 0.0;
            }
            let mut tot = 0.0;
            for vk in &vc_kernels {
                let max_occ = occ[vk.off..vk.off + vk.mv].iter().copied().fold(0.0_f64, f64::max);
                if max_occ < 1.0e-6 {
                    continue;
                }
                let oa = &core.orbitals[vk.oa_idx];
                let (ev_c, psi_c) = &active_basis[&vk.c];
                let jv2 = vk.c.1;
                let d_va = vk.kern.eval(psi_c, &vk.psi_a_col, &grid, dv_dir, rpa_u);
                for i in 0..vk.mv {
                    let oc = occ[vk.off + i];
                    if oc > 1.0e-6 {
                        let de = ev_c[i] - oa.energy_au;
                        let d = d_va[(i, 0)];
                        tot -=
                            (2.0 / 3.0) * (oc / ((jv2 + 1) as f64)) * (de * d * d) / (de * de - w2);
                    }
                }
            }
            tot
        };
    let delta_alpha_vc =
        |occ: &[f64], dv_dir: &[f64], rpa_u: &[RpaChannelItem], omega_au: f64| -> f64 {
            delta_alpha_vc_w2(occ, dv_dir, rpa_u, omega_au * omega_au)
        };

    // Exact imaginary-frequency scalar polarizability alpha_{1S0}(i xi) on the Casimir-Polder
    // rational Gauss-Legendre grid using full core TDHF-RPA + valence CI+MBPT(GW)+TDHF-RPA.
    let (xi_nodes, _) = crate::numerics::casimir_polder_grid(
        DIVALENT_C6_GRID_N,
        crate::numerics::CASIMIR_POLDER_XI0_AU,
    );
    let imag_pol_1s0_au: Vec<f64> = {
        let mut rpa_im = RpaDipoleWorkspace::new(&core, &grid, &g_k);
        let mut out = Vec::with_capacity(xi_nodes.len());
        for &xi in &xi_nodes {
            let xi2 = xi * xi;
            let (ac_xi, dv_xi, ru_xi) = rpa_im.solve_imag(&core, &grid, &g_k, xi);
            let d1_xi = build_d1_matrix(&dv_xi, &ru_xi);
            let dvec_xi = crate::linalg::matvec_tr(
                &vec_1o,
                &build_two_elec_dipole_vec(&csf_1o, &csf_0e, &psi_1s0, &d1_xi),
            );
            let a_val: f64 = (0..ev_1o.len())
                .map(|k| {
                    let de = ev_1o[k] - e_1s0;
                    (2.0 / 3.0) * de * dvec_xi[k] * dvec_xi[k] / (de * de + xi2)
                })
                .sum();
            let dvc_xi = delta_alpha_vc_w2(&occ_1s0, &dv_xi, &ru_xi, -xi2);
            out.push((a_val + ac_xi + dvc_xi).max(0.0));
        }
        out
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
            imag_pol_1s0_au,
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

    let mut eval_diff_alpha = |omega_au: f64, de_1o_use: &[f64], de_1e_use: &[f64]| -> f64 {
        let (ac, dv_w, ru_w) = rpa_ws.solve(&core, &grid, &g_k, omega_au);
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

    let mut find_clock_magic_nm = |de_1o_use: &[f64], de_1e_use: &[f64]| -> Option<f64> {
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
        imag_pol_1s0_au,
    }
}
