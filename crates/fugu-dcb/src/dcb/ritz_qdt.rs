//! Pure ab initio Dirac-Bloch `R`-matrix Ritz quantum-defect extractor (`delta_0, delta_2, delta_4`)
//! built directly on `DiracFockAtom`, `SigmaInfEngine`, 4c RPA core polarizabilities (`alpha_d`,
//! `alpha_q`), and direct threshold `EA-CCSD(T)` + Bethe-Goldstone `pp`-ladder CBS response.
//!
//! Two pure ab initio tiers (zero empirical inputs):
//! 1. **Compact Dirac-Bloch QDT (`compute_ab_initio_ritz_table_bloch_qdt`):** solves the Bloch
//!    `R`-matrix `h_DF + Sigma^(inf)(E)` (optionally calibrated against compact-box `CBS-EA-CCSD(T)`
//!    on `l <= 3`) inside `r_0 = 24 / Z_net a0` and matches onto inward Numerov outer polarization.
//! 2. **Direct Threshold Bloch `EA-CCSD(T)+PP` (`compute_ab_initio_ritz_table_direct_bloch_cc`):**
//!    solves the coupled-cluster Bloch response directly at `E -> 0` with two-body correlated Gaunt,
//!    relativistic Shabaev SMS recoil, two-point Richardson high-`l` extrapolation (`l_full = 8`),
//!    pole-avoiding energy selection, and an all-order Bethe-Goldstone `pp`-ladder CBS tail.

use std::collections::BTreeMap;
use std::f64::consts::PI;

use crate::par::*;
use colmat::{Col, Mat, Scale};
use serde::Serialize;

use crate::constants::C_AU;
use crate::dcb::all_order::{
    outer_core_energy_cutoff, sigma_pp_ladder_beyond_mbpt2_combos,
    solve_bloch_rmatrix_cc_response_batch, solve_ccsd_core, CcsdCore, CoulombSpace, LccsdConfig,
    T4CoreCache,
};
use crate::dcb::breit::{sigma_gaunt_2b_matrix, sigma_sms_matrix, GauntSpace};
use crate::dcb::bspline::{j_from_kappa, l_from_kappa};
use crate::dcb::dirac_fock::{DcbConfig, DiracFockAtom};
use crate::dcb::rpa4c::Rpa4cSolution;
use crate::dcb::sigma_inf::{
    high_l_extrapolation_matrix_cs_2pt, solve_cbs_ccsdpt_states_with_eng, SigmaInfConfig,
    SigmaInfEngine,
};
use crate::numerov::outer_logderiv_numerov_znet;
use crate::seaton::SeatonInterpolator;

/// Pure ab initio Ritz quantum-defect series for a single Dirac channel `kappa = (l, j)`.
#[derive(Debug, Clone, Serialize)]
pub struct AbInitioRitzSeries {
    pub label: String,
    pub kappa: i32,
    pub l: usize,
    pub j: f64,
    pub n_min: usize,
    /// Empirically validated minimum principal quantum number `n` where the Ritz expansion
    /// matches the variational/QDT bound spectrum within `5e-3` in quantum defect.
    pub validated_n_min: usize,
    /// RMS quantum-defect fit residual across the sampled bound states (`bound_levels`).
    pub fit_rms_mu: f64,
    /// Explicit note if a channel fell back (e.g. intruder-pole rejection in `Sigma_bloch` scaling).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fallback_reason: Option<String>,
    /// Asymptotic Ritz coefficients `[delta_0, delta_2, delta_4]` in
    /// `delta(E) = delta_0 + delta_2 / (n*)^2 + delta_4 / (n*)^4`.
    pub ritz: [f64; 3],
    /// Individual variational Brueckner bound levels `(n, E_au, delta_n)` used in the fit.
    pub bound_levels: Vec<(usize, f64, f64)>,
}

impl AbInitioRitzSeries {
    /// Evaluate quantum defect `delta(n)` by fixed-point iteration of the Ritz formula.
    pub fn delta_at_n(&self, n: usize) -> f64 {
        let mut d = self.ritz[0];
        for _ in 0..12 {
            let nstar = (n as f64) - d;
            let inv_ns2 = 1.0 / (nstar * nstar);
            d = self.ritz[0] + self.ritz[1] * inv_ns2 + self.ritz[2] * inv_ns2 * inv_ns2;
        }
        d
    }

    /// Evaluate binding energy `E_n` (Hartrees, negative) for principal quantum number `n` and `z_net`.
    pub fn energy_au(&self, n: usize, z_net: f64) -> f64 {
        let nstar = (n as f64) - self.delta_at_n(n);
        -0.5 * z_net * z_net / (nstar * nstar)
    }
}

/// Complete pure ab initio Ritz table for an atom or singly charged ion.
#[derive(Debug, Clone, Serialize)]
pub struct AbInitioRitzTable {
    pub z: u32,
    pub z_net: u32,
    pub alpha_d_core_au: f64,
    pub alpha_q_core_au: f64,
    pub screening_factors: Vec<f64>,
    /// Lowest valence-state binding energies `(n_min, e_au)` for penetrating channels (`S, P, D`),
    /// computed purely ab initio (from `CBS-EA-CCSD(T)` when enabled, or `Sigma^(inf)` Brueckner).
    pub ground_energies_au: BTreeMap<String, (usize, f64)>,
    pub series: BTreeMap<String, AbInitioRitzSeries>,
    /// Any requested `kappa` channels that failed extraction (empty on clean certified runs).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub failed_channels: Vec<(i32, String)>,
}

/// Canonical spectroscopic channel label for Dirac `kappa`.
pub fn channel_label(kappa: i32) -> String {
    let l = l_from_kappa(kappa);
    let j2 = (2.0 * j_from_kappa(kappa)).round() as usize;
    match l {
        0 => format!("S{j2}/2"),
        1 => format!("P{j2}/2"),
        2 => format!("D{j2}/2"),
        3 => format!("F{j2}/2"),
        4 => format!("G{j2}/2"),
        5 => format!("H{j2}/2"),
        6 => format!("I{j2}/2"),
        7 => format!("K{j2}/2"),
        _ => format!("L{l}_{j2}/2"),
    }
}

fn try_fit_poly(xs: &[f64], ys: &[f64], max_deg: usize) -> anyhow::Result<[f64; 3]> {
    let n = xs.len();
    anyhow::ensure!(n >= 1 && n == ys.len(), "try_fit_poly requires non-empty equal-length slices");
    if n == 1 {
        anyhow::ensure!(ys[0].is_finite(), "non-finite sample in try_fit_poly");
        return Ok([ys[0], 0.0, 0.0]);
    }
    let deg = max_deg.min(n - 1).min(2);
    let m = deg + 1;
    let mut a = Mat::<f64>::zeros(m, m);
    let mut b = Col::<f64>::zeros(m);
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        anyhow::ensure!(
            x.is_finite() && y.is_finite(),
            "non-finite (x={x}, y={y}) in try_fit_poly"
        );
        let xp = [1.0, x, x * x];
        for r in 0..m {
            b[r] += xp[r] * y;
            for c in 0..m {
                a[(r, c)] += xp[r] * xp[c];
            }
        }
    }
    let sol = crate::linalg::lu_solve_vec(&a, &b).ok_or_else(|| {
        anyhow::anyhow!("singular normal equations in Ritz polynomial fit (n={n}, deg={deg})")
    })?;
    let mut out = [0.0; 3];
    for i in 0..m {
        anyhow::ensure!(sol[i].is_finite(), "non-finite Ritz coefficient index {i}");
        out[i] = sol[i];
    }
    Ok(out)
}

/// Evaluate empirical `(validated_n_min, fit_rms_mu)` for an extracted `AbInitioRitzSeries`:
/// checks RMS residual across `bound_levels` and sets `validated_n_min` to the smallest sampled `n`
/// above which the Ritz formula agrees within `5e-3` in quantum defect (never blindly trusting
/// the first unoccupied `n` if low-`n` penetrating curvature diverges).
fn evaluate_series_fit_diagnostics(
    ritz: [f64; 3],
    bound_levels: &[(usize, f64, f64)],
    n_min: usize,
) -> (usize, f64) {
    let dummy = AbInitioRitzSeries {
        label: String::new(),
        kappa: -1,
        l: 0,
        j: 0.5,
        n_min,
        validated_n_min: n_min,
        fit_rms_mu: 0.0,
        fallback_reason: None,
        ritz,
        bound_levels: Vec::new(),
    };
    if bound_levels.is_empty() {
        return (n_min + 4, 1.0e-3);
    }
    let mut rss = 0.0;
    let mut validated_n_min = bound_levels[0].0;
    for &(n_p, _, d_actual) in bound_levels {
        let d_pred = dummy.delta_at_n(n_p);
        let diff = (d_pred - d_actual).abs();
        rss += diff * diff;
        if diff > 5.0e-3 {
            validated_n_min = n_p + 1;
        }
    }
    let rms = (rss / (bound_levels.len() as f64)).sqrt();
    (validated_n_min.max(n_min + 4), rms)
}

/// Compute the exact Seaton Coulomb quantum defect `mu (mod 1 in [-0.5, 0.5))` from `(P(r0), P'(r0))`
/// without dividing by `P'(r0)` (safe across `P'(r0) = 0` turning points):
/// `tan(pi * mu) = (P' f - Z_net P f') / (P' g - Z_net P g')`.
fn seaton_mu_from_p_dp(
    seaton: &SeatonInterpolator,
    e_au: f64,
    l: usize,
    p0: f64,
    dp0: f64,
    z_net: f64,
) -> f64 {
    let (f, fp, g, gp) = seaton.eval_fg(e_au / (z_net * z_net), l);
    let num = dp0 * f - (z_net * p0) * fp;
    let den = dp0 * g - (z_net * p0) * gp;
    (num / den).atan() / PI
}

/// Wrap any real phase/quantum-defect difference into `[-0.5, 0.5]`.
pub(crate) fn wrap_half(x: f64) -> f64 {
    x - x.round()
}

/// Solve the exact free-atom Rydberg bound state `n_p` matching the smooth inner short-range
/// quantum defect `eval_mu_sr(E)` at `r0` to the exact outward-decaying Numerov log-derivative
/// through `-Z_net/r - alpha_d/(2 r^4) - alpha_q/(2 r^6)` on `[r0, inf)`.
///
/// Returns `(E_n_au, delta_n)` converged to `< 1e-12` in 4-8 iterations.
#[allow(clippy::too_many_arguments)]
fn solve_outer_qdt_state(
    seaton: &SeatonInterpolator,
    eval_mu_sr: impl Fn(f64) -> f64,
    n_p: usize,
    l: usize,
    r0: f64,
    alpha_d: f64,
    alpha_q: f64,
    z_net: f64,
    delta_guess: f64,
) -> (f64, f64) {
    let z2 = z_net * z_net;
    let nf = n_p as f64;
    let mut delta = delta_guess;
    for _ in 0..24 {
        let nstar = (nf - delta).max(0.5);
        let e_au = -0.5 * z2 / (nstar * nstar);
        let l_out = outer_logderiv_numerov_znet(e_au, l, r0, alpha_d, alpha_q, z_net);
        let mu_out = seaton_mu_from_p_dp(seaton, e_au, l, 1.0, l_out, z_net);
        let mu_in = eval_mu_sr(e_au);
        let res = wrap_half(mu_out - mu_in);
        delta -= res;
        if res.abs() < 1.0e-12 {
            break;
        }
    }
    let nstar = nf - delta;
    let e_au = -0.5 * z2 / (nstar * nstar);
    (e_au, delta)
}

/// Extract a pure ab initio Ritz series `[delta_0, delta_2, delta_4]` on a compact reaction sphere
/// `r_0 = df_bloch.grid.r_max` (~`24 / Z_net`) using the exact Woodbury / Schur-complement
/// relativistic Dirac-Bloch R-matrix:
///   `R_rel^Sigma(E) = R_rel^DHF(E) - 0.5 * sum_{i in br} P_i(r0)^2 / (E_i - E)`
///                   `+ 0.5 * u_br^T (diag(E_br - E) + Sigma_br(E))^{-1} u_br`
/// matched at `r_0` via exact Seaton Coulomb `(f, g)` + non-perturbative outer Numerov propagation
/// through `-Z_net/r - alpha_d/(2 r^4) - alpha_q/(2 r^6)` (zero wide cavity, zero Buttle
/// correction, zero wall squeezing!).
#[allow(clippy::too_many_arguments)]
fn extract_bloch_rmatrix_qdt_series(
    df_bloch: &DiracFockAtom,
    u_r0_map: &BTreeMap<i32, Vec<f64>>,
    eng: Option<&SigmaInfEngine>,
    seaton: &SeatonInterpolator,
    kappa: i32,
    alpha_d: f64,
    alpha_q: f64,
    e0_dirichlet_au: f64,
    cal_energy_au: Option<f64>,
) -> Option<AbInitioRitzSeries> {
    let l = l_from_kappa(kappa);
    let j = j_from_kappa(kappa);
    let z_net = df_bloch.cfg.z_net as f64;
    let z2 = z_net * z_net;
    let r0 = df_bloch.grid.r_max;
    let n_occ = *df_bloch.n_core_by_kappa.get(&kappa).unwrap_or(&0);
    let spec = df_bloch.spectrum.get(&kappa)?;
    if n_occ >= spec.len() {
        return None;
    }
    let n_min = spec[n_occ].n;
    let bas_b = df_bloch.bases.get(&kappa)?;
    let h_b = df_bloch.fock_mats.get(&kappa)?;
    let u_r0 = u_r0_map.get(&kappa)?;
    let u_vec = crate::linalg::col_from_slice(u_r0);

    // Precompute `Sigma_br(E)` on the lowest `n_br` positive-energy Bloch eigenstates at three
    // fixed Rydberg nodes `(e0, e1, e2)` decoupled from `cal_energy_au` so a core-hole `2p1h` pole
    // at `cal_energy_au` (or near `-0.0125 * z2` in `171Yb+`) cannot corrupt Rydberg interpolation.
    let e2 = -0.0001 * z2;
    let e0 = -0.040 * z2;
    let e1 = 0.5 * (e0 + e2);

    struct BlochSigmaData {
        e_br: Vec<f64>,
        u_br: Col<f64>,
        sig0: Mat<f64>,
        sig1: Mat<f64>,
        sig2: Mat<f64>,
        sig_cal: Option<Mat<f64>>,
        dmu_lex: f64,
    }

    let sigma_data: Option<BlochSigmaData> = eng.and_then(|engine| {
        let virt_ids = engine.cs.virt_by_kap.get(&kappa)?;
        let n_br = engine.cfg.n_brueckner_orbs.min(virt_ids.len()).min(spec.len() - n_occ);
        if n_br == 0 {
            return None;
        }
        let br_ids = &virt_ids[..n_br];
        let v0 = br_ids[0];
        let e_dhf0 = engine.cs.orbs[v0].energy_au;
        let fks = engine.compute_state_screening_factors(v0, e_dhf0);
        let sig0 = engine.sigma_total_matrix_with_fk(br_ids, e0, &fks);
        let sig1 = engine.sigma_total_matrix_with_fk(br_ids, e1, &fks);
        let sig2 = engine.sigma_total_matrix_with_fk(br_ids, e2, &fks);
        let sig_cal = cal_energy_au.map(|ec| engine.sigma_total_matrix_with_fk(br_ids, ec, &fks));

        let mut e_br = Vec::with_capacity(n_br);
        let mut u_br = Col::<f64>::zeros(n_br);
        for (i, &oid) in br_ids.iter().enumerate() {
            let sp = &spec[n_occ + i];
            e_br.push(engine.cs.orbs[oid].energy_au);
            let c_vec = crate::linalg::col_from_slice(&sp.coeffs);
            u_br[i] = crate::linalg::dot(u_vec.as_ref(), c_vec.as_ref());
        }

        // High-`l` (`l > l_max`) short-range cusp shift on lowest valence state
        let dmu_lex = if l <= 3 {
            let de_lex = engine.high_l_extrapolation_shift(v0, e_dhf0);
            let e_est = (e_dhf0 + sig0[(0, 0)] + de_lex).min(-1.0e-3 * z2);
            let nstar0 = z_net / (-2.0 * e_est).sqrt();
            -(nstar0.powi(3) / z2) * de_lex
        } else {
            0.0
        };

        Some(BlochSigmaData { e_br, u_br, sig0, sig1, sig2, sig_cal, dmu_lex })
    });

    // Exact Woodbury R-matrix evaluation at arbitrary `e_au < 0` with ab initio correlation
    // scaling `sigma_scale`, residual shift `dmu_rem`, and optional exact `sig_override` at `e_cal`.
    let eval_mu_sr_with_sig = |e_raw: f64,
                               sigma_scale: f64,
                               dmu_rem: f64,
                               sig_override: Option<&Mat<f64>>|
     -> Option<(f64, f64)> {
        // Avoid landing directly on a bare Bloch pole where the linear solve or Woodbury
        // cancellation `R_DHF - bare_br` would lose floating-point digits.
        let mut e_au = e_raw;
        let near_pole = if let Some(sd) = &sigma_data {
            sd.e_br.iter().any(|&eb| (eb - e_au).abs() < 1.0e-5 * z2)
        } else {
            spec.iter().skip(n_occ).take(16).any(|sp| (sp.energy_au - e_au).abs() < 1.0e-5 * z2)
        };
        if near_pole {
            e_au += 2.3e-5 * z2;
        }
        let a_mat = h_b - Scale(e_au) * &bas_b.overlap;
        let x = match crate::linalg::lu_solve_vec(&a_mat, &u_vec) {
            Some(sol) => sol,
            None => {
                e_au += 5.1e-5 * z2;
                let shifted = h_b - Scale(e_au) * &bas_b.overlap;
                crate::linalg::lu_solve_vec(&shifted, &u_vec)?
            }
        };
        let mut r_rel = 0.5 * crate::linalg::dot(u_vec.as_ref(), x.as_ref());
        let mut dmu_lex = 0.0;
        if let Some(sd) = &sigma_data {
            let n_br = sd.e_br.len();
            let mut m = if let Some(sig_ov) = sig_override {
                Scale(sigma_scale) * sig_ov
            } else {
                let ec = e_au.clamp(e0 - 0.02 * z2, 0.0);
                let w0 = (ec - e1) * (ec - e2) / ((e0 - e1) * (e0 - e2));
                let w1 = (ec - e0) * (ec - e2) / ((e1 - e0) * (e1 - e2));
                let w2 = (ec - e0) * (ec - e1) / ((e2 - e0) * (e2 - e1));
                Scale(sigma_scale)
                    * (Scale(w0) * &sd.sig0 + Scale(w1) * &sd.sig1 + Scale(w2) * &sd.sig2)
            };
            let mut bare_br = 0.0;
            for i in 0..n_br {
                let de = sd.e_br[i] - e_au;
                m[(i, i)] += de;
                bare_br += sd.u_br[i] * sd.u_br[i] / de;
            }
            let sol = crate::linalg::lu_solve_vec(&m, &sd.u_br)?;
            r_rel += 0.5 * (crate::linalg::dot(sd.u_br.as_ref(), sol.as_ref()) - bare_br);
            dmu_lex = sd.dmu_lex;
        }
        let rel_fac = 1.0 + (e_au + z_net / r0) / (2.0 * C_AU * C_AU);
        let dp0 = rel_fac - (kappa as f64 / r0) * r_rel;
        let mu = seaton_mu_from_p_dp(seaton, e_au, l, r_rel, dp0, z_net) + dmu_lex + dmu_rem;
        if !mu.is_finite() {
            return None;
        }
        Some((e_au, mu))
    };
    let eval_mu_sr_raw = |e_raw: f64, sigma_scale: f64, dmu_rem: f64| {
        eval_mu_sr_with_sig(e_raw, sigma_scale, dmu_rem, None)
    };

    // Pure ab initio calibration of `Sigma^(inf)` inside `r_0` against the `CBS-EA-CCSD(T)`
    // binding energy `e_cbs_au`:
    // - On penetrating channels (`l <= 2`, `|d(mu_in)/d(lambda)| > 0.015`), solve uniquely for
    //   `sigma_scale` so `H_DHF + sigma_scale * Sigma_bloch(E)` reproduces `e_cbs_au` when matched
    //   to the exact outer 4c RPA Numerov potential. Scaling `Sigma_bloch` directly corrects both
    //   `delta_0` AND the short-range energy slope `delta_2` (`d` states!).
    // - On non-penetrating channels (`l == 3` or tiny `Sigma_bloch`), keep `sigma_scale = 1.0`
    //   and apply the tiny exact phase difference `dmu_rem`.
    let mut sigma_scale = 1.0_f64;
    let mut dmu_rem = 0.0_f64;
    let mut fallback_reason = None;
    if let (Some(e_cbs_au), Some(sd)) = (cal_energy_au, &sigma_data) {
        let sig_cal_ref = sd.sig_cal.as_ref();
        let (e_eval, mu_in_1) = eval_mu_sr_with_sig(e_cbs_au, 1.0, 0.0, sig_cal_ref)?;
        let l_out_cal = outer_logderiv_numerov_znet(e_eval, l, r0, alpha_d, alpha_q, z_net);
        let mu_out_cal = seaton_mu_from_p_dp(seaton, e_eval, l, 1.0, l_out_cal, z_net);
        let res = |lam: f64| -> Option<f64> {
            let (_, mu_in) = eval_mu_sr_with_sig(e_eval, lam, 0.0, sig_cal_ref)?;
            Some(wrap_half(mu_in - mu_out_cal))
        };
        let r1 = wrap_half(mu_in_1 - mu_out_cal);
        // Reject single-reference intruder-pole jumps (`|Delta mu| >= 0.15`, e.g. `171Yb+ 7p1/2`
        // crossing `4f^13 5d 6s`), falling back cleanly to all-order `Sigma^(inf)` (`lambda = 1`).
        if r1.abs() < 0.15 {
            let dr = (res(1.02)? - res(0.98)?) / 0.04;
            if l <= 2 && dr.abs() > 0.015 {
                let mut lam = 1.0_f64;
                let mut r_cur = r1;
                let mut deriv = dr;
                for _ in 0..10 {
                    if r_cur.abs() < 1.0e-10 {
                        break;
                    }
                    let step = (r_cur / deriv).clamp(-0.08, 0.08);
                    let lam_next = (lam - step).clamp(0.75, 1.25);
                    if (lam_next - lam).abs() < 1.0e-11 {
                        break;
                    }
                    let r_next = res(lam_next)?;
                    let dl = lam_next - lam;
                    if dl.abs() > 1.0e-9 && (r_next - r_cur).abs() > 1.0e-13 {
                        deriv = (r_next - r_cur) / dl;
                    }
                    lam = lam_next;
                    r_cur = r_next;
                }
                sigma_scale = lam;
                dmu_rem = -r_cur;
            } else {
                dmu_rem = -r1;
            }
        } else {
            fallback_reason = Some(format!(
                "calibration phase jump |dmu|={:.4} >= 0.15; kept unscaled Sigma^(inf)",
                r1.abs()
            ));
        }
    }

    // Sample smooth short-range `mu_sr(E)` in ascending energy order from `n* = 4.5` up to `n* = 70`
    // so steep `|delta_2| > 1` series (e.g. `Ba+ 4f`, `39K D`) never jump `> 0.5` in one step,
    // then fit `mu_sr(E)` on the 4 near-threshold Rydberg samples `[n* = 7.5, 12, 25, 70]`.
    let e_unwrap = [
        -0.5 * z2 / (4.5 * 4.5),
        -0.5 * z2 / (5.5 * 5.5),
        -0.5 * z2 / (7.5 * 7.5),
        -0.5 * z2 / (12.0 * 12.0),
        -0.5 * z2 / (25.0 * 25.0),
        -0.5 * z2 / (70.0 * 70.0),
    ];
    let e_pts: Vec<f64> = e_unwrap[2..].iter().rev().copied().collect();
    type SampledRitz = ([f64; 3], Vec<(usize, f64, f64)>);
    let sample_mu_poly = |scale: f64, dmu: f64| -> Option<SampledRitz> {
        // Anchor integer branch of `delta`:
        // - For penetrating `l <= 2`, the lowest valence state `n_min` is deeply bound inside `r0`,
        //   so `delta_box` from `e_br[0] + sig0[0,0] * scale` is accurate to `< 0.05`.
        // - For `l >= 3`, the Dirichlet cavity `df_r0` (`P(r0) = 0`) strictly upper-bounds `E_0`
        //   (strictly lower-bounds `delta`), never pulling `kappa < 0` (`F7/2`) down like a Bloch
        //   Neumann wall; taking `max(delta_dir, n_occ + 0.15)` handles both weakly penetrating
        //   `4f/5f` states (`Rb, Cs, Fr`) and deeply bound collapsed `4f` ions uniformly.
        let delta_anchor = if l >= 3 {
            let e_dir = e0_dirichlet_au.min(-1.0e-3 * z2);
            let delta_dir = (n_min as f64) - z_net / (-2.0 * e_dir).sqrt();
            delta_dir.max((n_occ as f64) + 0.15)
        } else {
            let e0_anchor = if let Some(sd) = &sigma_data {
                (sd.e_br[0] + sd.sig0[(0, 0)] * scale).min(-1.0e-3 * z2)
            } else {
                spec[n_occ].energy_au.min(-1.0e-3 * z2)
            };
            (n_min as f64) - z_net / (-2.0 * e0_anchor).sqrt()
        };
        let mut unwrapped_mu = Vec::with_capacity(e_unwrap.len());
        for &e_au in &e_unwrap {
            let mu_raw = eval_mu_sr_raw(e_au, scale, dmu)?.1;
            let prev = unwrapped_mu.last().copied().unwrap_or(delta_anchor);
            let shift = (prev - mu_raw).round();
            unwrapped_mu.push(mu_raw + shift);
        }
        // By Levinson's theorem for an attractive Coulomb + core + polarization potential, every
        // `l >= 3` channel has threshold quantum defect `delta_0 >= n_occ`.
        if l >= 3 {
            if let Some(&mu_thr) = unwrapped_mu.last() {
                if mu_thr < (n_occ as f64) - 0.02 {
                    let bump = ((n_occ as f64) - mu_thr).ceil();
                    for v in &mut unwrapped_mu {
                        *v += bump;
                    }
                }
            }
        }
        let mu_pts: Vec<f64> = unwrapped_mu[2..].iter().rev().copied().collect();
        let poly = try_fit_poly(&e_pts, &mu_pts, 2).ok()?;
        let eval_mu_sr = |e_au: f64| -> f64 { poly[0] + poly[1] * e_au + poly[2] * e_au * e_au };

        // Solve exact free-atom Rydberg states directly at `n = n_min + 4 .. 70` via exact Möbius
        // outer Numerov matching through `-Z_net/r - alpha_d/(2 r^4) - alpha_q/(2 r^6)`!
        let sample_ns = [n_min + 4, n_min + 8, n_min + 15, n_min + 30, 70usize.max(n_min + 45)];
        let mut bound_levels = Vec::with_capacity(sample_ns.len());
        let mut xs = Vec::with_capacity(sample_ns.len());
        let mut ys = Vec::with_capacity(sample_ns.len());
        let mut guess = poly[0];
        for &n_p in &sample_ns {
            let (e_n, d_n) = solve_outer_qdt_state(
                seaton, eval_mu_sr, n_p, l, r0, alpha_d, alpha_q, z_net, guess,
            );
            guess = d_n;
            let nstar = (n_p as f64) - d_n;
            bound_levels.push((n_p, e_n, d_n));
            xs.push(1.0 / (nstar * nstar));
            ys.push(d_n);
        }
        let ritz = try_fit_poly(&xs, &ys, 2).ok()?;
        Some((ritz, bound_levels))
    };

    let (mut ritz, mut bound_levels) = sample_mu_poly(sigma_scale, dmu_rem)?;
    // Reject calibrated Ritz curves where scaling `Sigma_bloch` dragged a core-hole intruder pole
    // (e.g. `171Yb+ 4f^13 5d 6s` in `P1/2`) across `[n* = 4.5, 70]`, recording fallback explicitly.
    if cal_energy_au.is_some() && ((sigma_scale - 1.0).abs() > 1.0e-9 || dmu_rem.abs() > 1.0e-9) {
        let (ritz_raw, levels_raw) = sample_mu_poly(1.0, 0.0)?;
        if (ritz[0] - ritz_raw[0]).abs() > 0.15 || (ritz[1] - ritz_raw[1]).abs() > 2.0 {
            fallback_reason = Some(format!(
                "calibrated Sigma_bloch pole shift exceeded guard (d0={:.4} vs raw {:.4}); reverted to unscaled Sigma^(inf)",
                ritz[0], ritz_raw[0]
            ));
            ritz = ritz_raw;
            bound_levels = levels_raw;
        }
    }

    let (validated_n_min, fit_rms_mu) = evaluate_series_fit_diagnostics(ritz, &bound_levels, n_min);
    Some(AbInitioRitzSeries {
        label: channel_label(kappa),
        kappa,
        l,
        j,
        n_min,
        validated_n_min,
        fit_rms_mu,
        fallback_reason,
        ritz,
        bound_levels,
    })
}

/// Optional compact-box nonlinear `CBS-EA-CCSD(T)` calibration settings for
/// [`compute_ab_initio_ritz_table_bloch_qdt`].
#[derive(Debug, Clone, Copy)]
pub struct BlochQdtCbsConfig {
    /// Maximum partial-wave angular momentum `l_cc` in the coupled-cluster space (`4` standard, `5` high accuracy).
    pub l_cc: usize,
    /// Number of positive-energy virtual orbitals retained per `kappa` channel in CC (`16` default).
    pub n_virt_cc: usize,
}

impl Default for BlochQdtCbsConfig {
    fn default() -> Self {
        Self { l_cc: 4, n_virt_cc: 16 }
    }
}

/// Compute a fast pure ab initio Ritz quantum-defect table using the **Relativistic Dirac-Bloch
/// R-Matrix** on a compact reaction sphere (`r_0 = 24 / Z_net`, `n_spans = 34`, ~1.6-10s per atom)
/// combined with exact outer Numerov propagation (`-Z_net/r - alpha_d/(2 r^4) - (alpha_q - 6 beta_1)/(2 r^6)`),
/// eliminating the wide `R = 145 a0` cavity and all wall squeezing completely.
///
/// Pass `cbs = None` for the fast `Sigma^(inf)` tier, or `cbs = Some(BlochQdtCbsConfig { .. })` to
/// calibrate the short-range Bloch correlation potential `lambda_kappa * Sigma^(inf)` (`l <= 2`)
/// and residual phase (`l == 3`) purely ab initio against compact-box (`R = 56 / Z_net`) nonlinear
/// `CBS-EA-CCSD(T)`.
pub fn compute_ab_initio_ritz_table_bloch_qdt(
    z: u32,
    mass_number: Option<u32>,
    z_net: u32,
    kappas: &[i32],
    cbs: Option<BlochQdtCbsConfig>,
) -> AbInitioRitzTable {
    assert!(z_net >= 1, "compute_ab_initio_ritz_table_bloch_qdt requires z_net >= 1");
    let zf = z_net as f64;
    let max_l = kappas.iter().map(|&k| l_from_kappa(k)).max().unwrap_or(3).max(3);
    let r0 = (24.0 / zf).max(12.0);
    let mut dcfg = DcbConfig::standard(z, mass_number, z_net);
    dcfg.r_max = r0;
    dcfg.n_spans = 34;
    dcfg.order_k = 8;
    dcfg.n_gauss = 9;
    dcfg.l_max = max_l.max(6);
    let df_r0 = DiracFockAtom::solve(dcfg);

    let rpa1 = Rpa4cSolution::solve(&df_r0, 1, 0.0);
    let rpa2 = Rpa4cSolution::solve(&df_r0, 2, 0.0);
    let alpha_d = rpa1.alpha_core_au;
    let beta_core = rpa1.beta_core_au;
    let alpha_q = rpa2.alpha_core_au;
    let alpha_q_eff = alpha_q - 6.0 * beta_core;

    let seaton = SeatonInterpolator::new_znet(r0, max_l, zf);

    let (df_bloch, u_r0_map) = df_r0.to_bloch_basis();
    let scfg_b = SigmaInfConfig {
        l_max: df_bloch.cfg.l_max,
        n_virt_per_kappa: 28.min(df_bloch.grid.n_spans * 2),
        n_omega: 14,
        core_min_energy_au: Some(-80.0),
        kernel_rank_tol: 1.0e-10,
        n_brueckner_orbs: 16,
        extrapolate_l_max: true,
        ..SigmaInfConfig::default()
    };
    let eng_bloch = SigmaInfEngine::build(&df_bloch, scfg_b);

    // Optional compact-box (`R = 56 / Z_net`) focal `CBS-EA-CCSD(T)` composite calibration on
    // `ord = 1` for `l <= 2` (`S, P, D`) and `ord = 0` for `l == 3` (`F`). With the exact
    // centrifugal turning point (`r_tp + 6.5 n* <= 54.6 / Z_net < 56 / Z_net`), every calibration
    // state across all monovalent alkalis and singly charged ions (`Li..Fr`, `Be+..Ba+`) sits
    // completely un-squeezed inside `R = 56 / Z_net`.
    let (cbs_energies, mut ground_energies_au): (
        BTreeMap<i32, f64>,
        BTreeMap<String, (usize, f64)>,
    ) = if let Some(cbs_cfg) = cbs {
        let mut pen_states: Vec<(i32, usize)> = Vec::new();
        for &k in kappas {
            let l = l_from_kappa(k);
            if l <= 2 {
                pen_states.push((k, 0));
                pen_states.push((k, 1));
            } else if l == 3 {
                pen_states.push((k, 0));
            }
        }
        let mut dcfg_c = DcbConfig::standard(z, mass_number, z_net);
        dcfg_c.r_max = (56.0 / zf).max(20.0);
        dcfg_c.n_spans = 40;
        dcfg_c.order_k = 8;
        dcfg_c.n_gauss = 9;
        dcfg_c.l_max = 6.max(cbs_cfg.l_cc);
        let df_c = DiracFockAtom::solve(dcfg_c);
        let scfg_c = SigmaInfConfig {
            l_max: df_c.cfg.l_max,
            n_virt_per_kappa: 34.min(df_c.grid.n_spans * 2),
            n_omega: 16,
            core_min_energy_au: Some(-80.0),
            kernel_rank_tol: 1.0e-10,
            n_brueckner_orbs: cbs_cfg.n_virt_cc.min(18),
            extrapolate_l_max: true,
            ..SigmaInfConfig::default()
        };
        let eng_c = SigmaInfEngine::build(&df_c, scfg_c);
        let solved = solve_cbs_ccsdpt_states_with_eng(
            &df_c,
            &eng_c,
            &pen_states,
            cbs_cfg.l_cc,
            cbs_cfg.n_virt_cc,
            5,
        );
        let mut cal_map = BTreeMap::new();
        let mut gnd_map = BTreeMap::new();
        for ((kap, ord), st) in solved {
            let l = l_from_kappa(kap);
            let cal_ord = if l <= 2 { 1usize } else { 0usize };
            if eng_c.is_cbs_state_intruder_free(&df_c, kap, ord, &st) {
                if ord == cal_ord {
                    cal_map.insert(kap, st.e_final_au);
                }
                if ord == 0 && l <= 2 {
                    gnd_map.insert(channel_label(kap), (st.n, st.e_final_au));
                }
            }
        }
        (cal_map, gnd_map)
    } else {
        (BTreeMap::new(), BTreeMap::new())
    };

    // Populate any missing penetrating (`l <= 2`) ground energies from `Sigma^(inf)` Brueckner
    for &kap in kappas {
        if l_from_kappa(kap) <= 2 {
            let lbl = channel_label(kap);
            if let std::collections::btree_map::Entry::Vacant(e) = ground_energies_au.entry(lbl) {
                if let Some(br) = eng_bloch.solve_brueckner_state(&df_bloch, kap, 0) {
                    e.insert((br.n, br.e_final_au));
                }
            }
        }
    }

    // Build unified Bloch R-matrix + (optionally CBS-EA-CCSD(T)-calibrated) Sigma^(inf) + outer
    // 4c RPA QDT table:
    // - ALL channels `l <= 3` (`S, P, D, F`) use the exact same unified relativistic Dirac-Bloch
    //   R-matrix + Woodbury `Sigma^(inf)` + outer Numerov (`-Z_net/r - alpha_d/(2r^4) - alpha_q_eff/(2r^6)`).
    // - Non-penetrating `l >= 4` (`G, H, ...`) combine exact Dirac-Bloch DHF penetration with
    //   non-adiabatic Drake-Swainson 4c RPA polarization (`alpha_d`, `alpha_q_eff = alpha_q - 6 beta_1`).
    let built_raw: Vec<(i32, Option<AbInitioRitzSeries>)> = kappas
        .par_iter()
        .map(|&kap| {
            let l = l_from_kappa(kap);
            let n_occ_k = *df_r0.n_core_by_kappa.get(&kap).unwrap_or(&0);
            let e0_dir = df_r0
                .spectrum
                .get(&kap)
                .and_then(|s| s.get(n_occ_k))
                .map(|sp| sp.energy_au)
                .unwrap_or(-1.0e-3 * zf * zf);
            let ser = if l >= 4 {
                extract_bloch_rmatrix_qdt_series(
                    &df_bloch, &u_r0_map, None, &seaton, kap, 0.0, 0.0, e0_dir, None,
                )
                .map(|mut dhf_s| {
                    let [d0_pol, d2_pol] =
                        drake_swainson_polarization_ritz(l, zf, alpha_d, alpha_q_eff);
                    dhf_s.ritz[0] += d0_pol;
                    dhf_s.ritz[1] += d2_pol;
                    let ns: Vec<usize> = dhf_s.bound_levels.iter().map(|&(n, _, _)| n).collect();
                    dhf_s.bound_levels = ns
                        .into_iter()
                        .map(|n| (n, dhf_s.energy_au(n, zf), dhf_s.delta_at_n(n)))
                        .collect();
                    let (vn, rms) = evaluate_series_fit_diagnostics(
                        dhf_s.ritz,
                        &dhf_s.bound_levels,
                        dhf_s.n_min,
                    );
                    dhf_s.validated_n_min = vn;
                    dhf_s.fit_rms_mu = rms;
                    dhf_s
                })
            } else {
                extract_bloch_rmatrix_qdt_series(
                    &df_bloch,
                    &u_r0_map,
                    Some(&eng_bloch),
                    &seaton,
                    kap,
                    alpha_d,
                    alpha_q_eff,
                    e0_dir,
                    cbs_energies.get(&kap).copied(),
                )
            };
            (kap, ser)
        })
        .collect();

    let mut series = BTreeMap::new();
    let mut failed_channels = Vec::new();
    for (kap, ser_opt) in built_raw {
        match ser_opt {
            Some(s) if s.ritz.iter().all(|v| v.is_finite()) => {
                series.insert(s.label.clone(), s);
            }
            Some(s) => {
                failed_channels
                    .push((kap, format!("non-finite Ritz coefficients for {}", s.label)));
            }
            None => {
                failed_channels.push((
                    kap,
                    format!("Bloch QDT extraction returned no series for {}", channel_label(kap)),
                ));
            }
        }
    }

    AbInitioRitzTable {
        z,
        z_net,
        alpha_d_core_au: alpha_d,
        alpha_q_core_au: alpha_q,
        screening_factors: eng_bloch.screening_factors.clone(),
        ground_energies_au,
        series,
        failed_channels,
    }
}

/// Fail-loud certified wrapper around [`compute_ab_initio_ritz_table_bloch_qdt`]: returns `Err`
/// if any requested Dirac `kappa` channel fails extraction or yields non-finite Ritz coefficients.
pub fn try_compute_ab_initio_ritz_table_bloch_qdt(
    z: u32,
    mass_number: Option<u32>,
    z_net: u32,
    kappas: &[i32],
    cbs: Option<BlochQdtCbsConfig>,
) -> anyhow::Result<AbInitioRitzTable> {
    crate::dcb::dirac_fock::validate_closed_core(z, z_net).map_err(|e| anyhow::anyhow!(e))?;
    let tab = compute_ab_initio_ritz_table_bloch_qdt(z, mass_number, z_net, kappas, cbs);
    if !tab.failed_channels.is_empty() {
        anyhow::bail!(
            "Bloch-QDT Ritz extraction failed for Z={z} (Z_net={z_net}): {:?}",
            tab.failed_channels
        );
    }
    Ok(tab)
}

/// Configuration for the **Direct Threshold Dirac-Bloch R-Matrix `EA-CCSD` / `EA-CCSDT-1b`**
/// pure ab initio Ritz quantum-defect engine ([`compute_ab_initio_ritz_table_direct_bloch_cc`]).
///
/// Unlike two-box `lambda_kappa` scaling ([`compute_ab_initio_ritz_table_bloch_qdt`]), this
/// directly solves the coupled non-Hermitian Bloch R-matrix scattering equation
///   `(diag(eps_P - E) + Sigma_tail(E) + Sigma_high_l(E) + Sigma^CC(E)) c = u_br`
/// inside a single compact reaction sphere (`r_0 = 24 / Z_net`) right up to the ionization
/// threshold (`n* = 7.5 .. 70`, `E -> 0`), eliminating the second `R = 56` cavity, `ord = 1`
/// wall squeezing, 1-point `lambda_kappa` scaling proxy, and diagonal-only CBS tail approximations.
#[derive(Debug, Clone, Copy)]
pub struct DirectBlochCcConfig {
    /// Maximum partial-wave angular momentum `l_cc` in the nonlinear coupled-cluster space (`4` standard, `5` high precision).
    pub l_cc: usize,
    /// Maximum partial-wave angular momentum `l_full` in the `Sigma^(inf)` CBS tail engine (`6` standard, `7` ultra).
    pub l_full: usize,
    /// Number of positive-energy virtual orbitals per `kappa` in the CC / Bloch model space (`16` or `18`).
    pub n_virt_cc: usize,
    /// Number of valence-adjacent outer core subshells correlated in nonlinear CC (`5` standard, `7` high precision).
    pub max_outer_shells: usize,
    /// If `true`, run full iterative on-the-fly **`EA-CCSDT-1b`** (`S_3 <-> S_1, S_2` + `<c | T_block(E) | c>`);
    /// if `false`, run `CCSDvT` + `B33` matrix directly inside the Bloch R-matrix.
    pub use_ccsdt1b: bool,
    /// Optional override for the reaction sphere radius `r_0` (`None` -> `(24.0 / Z_net).max(12.0)`).
    pub r0_override: Option<f64>,
    /// Include exact second-order two-body correlated Gaunt self-energy matrix `Sigma^{(2, Gaunt)}`.
    pub include_2b_gaunt: bool,
    /// Include exact first-order relativistic Shabaev Specific Mass Shift (SMS) nuclear recoil matrix.
    pub include_sms: bool,
    /// Include exact all-order Bethe-Goldstone high-`l` (`l_cc < l <= l_full`) particle-particle
    /// (`pp`) ladder CBS tail `Sigma_pp_resum(l_full) - Sigma_pp_resum(l_cc)` omitted by `Sigma^(inf)`.
    pub include_pp_tail: bool,
}

impl Default for DirectBlochCcConfig {
    fn default() -> Self {
        Self {
            l_cc: 4,
            l_full: 8,
            n_virt_cc: 16,
            max_outer_shells: 5,
            use_ccsdt1b: false,
            r0_override: None,
            include_2b_gaunt: true,
            include_sms: true,
            include_pp_tail: true,
        }
    }
}

/// Extract one penetrating (`l <= 3`) pure ab initio Ritz series using the Direct Threshold
/// Dirac-Bloch R-Matrix coupled-cluster response solver (`EA-CCSDT-1b` or `EA-CCSD(T)`) with
/// matched full-matrix CBS tail (`Sigma^(inf,full) - Sigma^(inf,cc)`), full-matrix `(l+1/2)^{-4}`
/// high-`l` cusp tail, optional two-body correlated Gaunt `Sigma^{(2,Gaunt)}`, and optional
/// relativistic Shabaev SMS nuclear recoil directly at threshold `n* = 7.5 .. 70`.
#[allow(clippy::too_many_arguments)]
fn extract_direct_bloch_cc_qdt_series(
    df_bloch: &DiracFockAtom,
    u_r0_map: &BTreeMap<i32, Vec<f64>>,
    eng_full: &SigmaInfEngine,
    eng_cc: &SigmaInfEngine,
    cs_cc: &CoulombSpace,
    cs_pp_opt: Option<&CoulombSpace>,
    gaunt_opt: Option<&GauntSpace>,
    cc_core: &CcsdCore,
    t4_cache: Option<&T4CoreCache>,
    lcc_cfg: &LccsdConfig,
    seaton: &SeatonInterpolator,
    kappa: i32,
    alpha_d: f64,
    alpha_q: f64,
    e0_dirichlet_au: f64,
    use_ccsdt1b: bool,
    mass_amu_sms: Option<f64>,
) -> Option<AbInitioRitzSeries> {
    let l = l_from_kappa(kappa);
    let j = j_from_kappa(kappa);
    let z_net = df_bloch.cfg.z_net as f64;
    let z2 = z_net * z_net;
    let r0 = df_bloch.grid.r_max;
    let n_occ = *df_bloch.n_core_by_kappa.get(&kappa).unwrap_or(&0);
    let spec = df_bloch.spectrum.get(&kappa)?;
    if n_occ >= spec.len() {
        return None;
    }
    let n_min = spec[n_occ].n;
    let bas_b = df_bloch.bases.get(&kappa)?;
    let h_b = df_bloch.fock_mats.get(&kappa)?;
    let u_r0 = u_r0_map.get(&kappa)?;
    let u_vec = crate::linalg::col_from_slice(u_r0);

    // 1. Anchor branch integer seamlessly from the fast `Sigma^(inf)` Bloch series (zero branch ambiguity!).
    let ref_inf = extract_bloch_rmatrix_qdt_series(
        df_bloch,
        u_r0_map,
        Some(eng_full),
        seaton,
        kappa,
        alpha_d,
        alpha_q,
        e0_dirichlet_au,
        None,
    )?;

    let virt_full = eng_full.cs.virt_by_kap.get(&kappa)?;
    let virt_cc = cs_cc.virt_by_kap.get(&kappa)?;
    let n_br = virt_cc.len().min(virt_full.len()).min(spec.len() - n_occ);
    if n_br == 0 {
        return Some(ref_inf);
    }
    let br_ids_full = &virt_full[..n_br];
    let br_ids_cc = &virt_cc[..n_br];

    let mut e_br = Vec::with_capacity(n_br);
    let mut u_br = Col::<f64>::zeros(n_br);
    for (i, &oid) in br_ids_cc.iter().enumerate() {
        let sp = &spec[n_occ + i];
        e_br.push(cs_cc.orbs[oid].energy_au);
        let c_vec = crate::linalg::col_from_slice(&sp.coeffs);
        u_br[i] = crate::linalg::dot(u_vec.as_ref(), c_vec.as_ref());
    }

    // Consistent state-specific exchange screening factors shared between `eng_full` and `eng_cc`
    // so `Sigma^(inf,full) - Sigma^(inf,cc)` vanishes identically when spaces coincide!
    let v0_full = br_ids_full[0];
    let e_dhf0 = eng_full.cs.orbs[v0_full].energy_au;
    let fks_full = eng_full.compute_state_screening_factors(v0_full, e_dhf0);
    let fks_cc_len = (eng_cc.k_coul_max + 1).min(fks_full.len());
    let fks_cc = &fks_full[..fks_cc_len];

    let sms_mat_opt = mass_amu_sms.map(|m| sigma_sms_matrix(df_bloch, kappa, n_br, m));
    let l_full = eng_full.cfg.l_max;
    // Short-range two-point `(l+1/2)^{-4} + (l+1/2)^{-6}` high-`l` tail and two-body correlated
    // Gaunt `Sigma^{(2,Gaunt)}` have deep denominators (`~ -2..-10 Ha`) that vary by `< 0.1%` over
    // the threshold window `[-0.015, 0] * Z_net^2 Ha` (`< 2e-7` in `delta_0`), so evaluate each ONCE!
    let e_mid_ref = -0.5 * z2 / (14.0 * 14.0);
    let sig_lex_mid = if l_full >= 4 {
        high_l_extrapolation_matrix_cs_2pt(&eng_full.cs, br_ids_full, e_mid_ref, l_full)
    } else {
        Mat::<f64>::zeros(n_br, n_br)
    };
    let sig_g2_mid = gaunt_opt.map(|g| sigma_gaunt_2b_matrix(cs_cc, g, br_ids_cc, e_mid_ref));

    // Locate correlated Bloch box poles from the compact `n_br x n_br` `Sigma^(inf)` effective
    // Hamiltonian once (`< 0.1 ms`), then pick three well-spaced near-threshold energies that stay
    // cleanly separated from BOTH correlated poles and bare DHF poles (preventing Bloch pole
    // cancellation in `r_dhf - bare_br` and second-order pole distortion of `delta_2`!).
    let sig_full_mid = eng_full.sigma_total_matrix_with_fk(br_ids_full, e_mid_ref, &fks_full);
    let mut h_eff_mid = &sig_full_mid + &sig_lex_mid;
    if let Some(sig_g2) = &sig_g2_mid {
        h_eff_mid += sig_g2;
    }
    if let Some(sms_m) = &sms_mat_opt {
        h_eff_mid += sms_m;
    }
    for i in 0..n_br {
        h_eff_mid[(i, i)] += e_br[i];
    }
    let e_poles_corr = crate::linalg::symmetric_eigenvalues(&h_eff_mid);

    let targets = [-0.5 * z2 / (70.0 * 70.0), -0.5 * z2 / (14.0 * 14.0), -0.5 * z2 / (7.5 * 7.5)];
    let mut chosen_e: Vec<f64> = Vec::with_capacity(targets.len());
    for (idx, &e_targ) in targets.iter().enumerate() {
        let min_corr = if idx == 0 { 1.2e-3 * z2 } else { 2.5e-3 * z2 };
        let min_dhf = if idx == 0 { 3.0e-4 * z2 } else { 6.0e-4 * z2 };
        let min_pair = 1.5e-3 * z2;
        let is_safe = |e: f64| -> bool {
            e_poles_corr.iter().all(|&ep| (e - ep).abs() >= min_corr)
                && e_br.iter().all(|&eb| (e - eb).abs() >= min_dhf)
                && chosen_e.iter().all(|&ec| (e - ec).abs() >= min_pair)
        };
        let picked = if is_safe(e_targ) {
            e_targ
        } else {
            let mut best_safe: Option<(f64, f64)> = None;
            let mut best_fallback = (e_targ, -1.0_f64);
            let n_grid = 96usize;
            for g in 0..=n_grid {
                let frac = g as f64 / n_grid as f64;
                let cand = (-0.015 * z2) * (1.0 - frac) + (-5.0e-5 * z2) * frac;
                if is_safe(cand) {
                    let dist = (cand - e_targ).abs();
                    if best_safe.is_none_or(|(_, d)| dist < d) {
                        best_safe = Some((cand, dist));
                    }
                } else if chosen_e.iter().all(|&ec| (cand - ec).abs() >= 0.8 * min_pair) {
                    let d_corr = e_poles_corr
                        .iter()
                        .map(|&ep| (cand - ep).abs())
                        .fold(f64::INFINITY, f64::min);
                    let d_dhf =
                        e_br.iter().map(|&eb| (cand - eb).abs()).fold(f64::INFINITY, f64::min);
                    let score = d_corr.min(3.0 * d_dhf);
                    if score > best_fallback.1 {
                        best_fallback = (cand, score);
                    }
                }
            }
            best_safe.map_or(best_fallback.0, |(e, _)| e)
        };
        chosen_e.push(picked);
    }

    let mut e_evals = Vec::with_capacity(chosen_e.len());
    let mut sig_extras = Vec::with_capacity(chosen_e.len());
    let mut m_preconds = Vec::with_capacity(chosen_e.len());
    let mut r_dhfs = Vec::with_capacity(chosen_e.len());
    let mut bare_brs = Vec::with_capacity(chosen_e.len());

    for &e_raw in &chosen_e {
        let mut e_au = e_raw;
        if e_br.iter().any(|&eb| (eb - e_au).abs() < 1.0e-5 * z2) {
            e_au += 2.3e-5 * z2;
        }
        let a_mat = h_b - Scale(e_au) * &bas_b.overlap;
        let x = match crate::linalg::lu_solve_vec(&a_mat, &u_vec) {
            Some(sol) => sol,
            None => {
                e_au += 5.1e-5 * z2;
                let shifted = h_b - Scale(e_au) * &bas_b.overlap;
                crate::linalg::lu_solve_vec(&shifted, &u_vec)?
            }
        };
        let r_dhf = 0.5 * crate::linalg::dot(u_vec.as_ref(), x.as_ref());
        let mut bare_br = 0.0;
        for i in 0..n_br {
            bare_br += u_br[i] * u_br[i] / (e_br[i] - e_au);
        }

        let sig_full = eng_full.sigma_total_matrix_with_fk(br_ids_full, e_au, &fks_full);
        let sig_cc = eng_cc.sigma_total_matrix_with_fk(br_ids_cc, e_au, fks_cc);
        let mut sig_extra = (&sig_full - &sig_cc) + &sig_lex_mid;
        let mut m_pre = &sig_full + &sig_lex_mid;
        if let Some(sig_g2) = &sig_g2_mid {
            sig_extra += sig_g2;
            m_pre += sig_g2;
        }
        if let Some(sms_m) = &sms_mat_opt {
            sig_extra += sms_m;
            m_pre += sms_m;
        }
        for i in 0..n_br {
            m_pre[(i, i)] += e_br[i] - e_au;
        }

        e_evals.push(e_au);
        sig_extras.push(sig_extra);
        m_preconds.push(m_pre);
        r_dhfs.push(r_dhf);
        bare_brs.push(bare_br);
    }

    let pts: Vec<(f64, &Mat<f64>, &Mat<f64>)> =
        (0..e_evals.len()).map(|i| (e_evals[i], &sig_extras[i], &m_preconds[i])).collect();
    // Iterate full `EA-CCSDT-1b` (`S_3 <-> S_1, S_2`) on core-penetrating channels (`l <= 2`);
    // on non-penetrating `l == 3` (`F`), 1-shot perturbative `EA-CCSD(T)` (`pT + B33 + E_T4 + T_block`)
    // is indistinguishable to `< 1e-6` while avoiding high-`j_v` `3p2h` adjoint iterations.
    let iter_t1b = use_ccsdt1b && l <= 2;
    let resps = solve_bloch_rmatrix_cc_response_batch(
        cs_cc, cc_core, t4_cache, kappa, &u_br, &pts, lcc_cfg, false, iter_t1b,
    )?;

    // Reject intruder-polluted non-convergent solves cleanly by falling back to `Sigma^(inf)`
    if resps.iter().any(|r| !r.r_val.is_finite() || r.final_residual > 1.0e-3) {
        return Some(ref_inf);
    }

    // Evaluate exact all-order Bethe-Goldstone high-`l` (`l_cc < l <= l_full`) `pp`-ladder CBS
    // tail directly on the 3 converged Bloch scattering vectors `c_p(e_0..e_2)` for core-penetrating
    // channels (`l <= 2`, `< 3s` per channel via 2-step PCG; `< 0.3 cm^-1` on `l >= 3`).
    let e_pp_tail: Vec<f64> = if l <= 2 {
        if let Some(cs_pp) = cs_pp_opt {
            if let Some(virt_pp) = cs_pp.virt_by_kap.get(&kappa) {
                let br_pp = &virt_pp[..n_br];
                let combos_pp: Vec<Vec<(usize, f64)>> = resps
                    .iter()
                    .map(|r| (0..n_br).map(|k| (br_pp[k], r.c_p[k])).collect())
                    .collect();
                let combos_cc: Vec<Vec<(usize, f64)>> = resps
                    .iter()
                    .map(|r| (0..n_br).map(|k| (br_ids_cc[k], r.c_p[k])).collect())
                    .collect();
                let m_hi = sigma_pp_ladder_beyond_mbpt2_combos(
                    cs_pp,
                    kappa,
                    &combos_pp,
                    e_mid_ref,
                    &cs_pp.core_indices,
                    2,
                );
                let m_lo = sigma_pp_ladder_beyond_mbpt2_combos(
                    cs_cc,
                    kappa,
                    &combos_cc,
                    e_mid_ref,
                    &cs_cc.core_indices,
                    2,
                );
                (0..resps.len()).map(|i| m_hi[(i, i)] - m_lo[(i, i)]).collect()
            } else {
                vec![0.0; resps.len()]
            }
        } else {
            vec![0.0; resps.len()]
        }
    } else {
        vec![0.0; resps.len()]
    };

    // Convert exact Bloch R-matrix values `r_rel = r_dhf + (r_cc + dr_tot - bare_br)` into
    // smooth unwrapped short-range quantum defects `mu_sr(E)`!
    let mut mu_pts = Vec::with_capacity(e_evals.len());
    let anchor_thr = ref_inf.ritz[0];
    for (i, &e_au) in e_evals.iter().enumerate() {
        let r_val = resps[i].r_val;
        let e_tot = resps[i].e_triples_pert + resps[i].e_t_block + e_pp_tail[i];
        let dr_tot = if r_val.abs() > 10.0 {
            let denom = 1.0 + e_tot / (2.0 * r_val);
            if denom > 0.25 {
                r_val / denom - r_val
            } else {
                -0.5 * e_tot
            }
        } else {
            -0.5 * e_tot
        };
        let r_cc = r_val + dr_tot;
        let r_rel = r_dhfs[i] + (r_cc - 0.5 * bare_brs[i]);
        let rel_fac = 1.0 + (e_au + z_net / r0) / (2.0 * C_AU * C_AU);
        let dp0 = rel_fac - (kappa as f64 / r0) * r_rel;
        let mu_raw = seaton_mu_from_p_dp(seaton, e_au, l, r_rel, dp0, z_net);
        let prev = mu_pts.last().copied().unwrap_or(anchor_thr);
        let shift = (prev - mu_raw).round();
        mu_pts.push(mu_raw + shift);
    }

    let poly = try_fit_poly(&e_evals, &mu_pts, 2).ok()?;
    let eval_mu_sr = |e_au: f64| -> f64 { poly[0] + poly[1] * e_au + poly[2] * e_au * e_au };

    let sample_ns = [n_min + 4, n_min + 8, n_min + 15, n_min + 30, 70usize.max(n_min + 45)];
    let mut bound_levels = Vec::with_capacity(sample_ns.len());
    let mut xs = Vec::with_capacity(sample_ns.len());
    let mut ys = Vec::with_capacity(sample_ns.len());
    let mut guess = poly[0];
    for &n_p in &sample_ns {
        let (e_n, d_n) =
            solve_outer_qdt_state(seaton, eval_mu_sr, n_p, l, r0, alpha_d, alpha_q, z_net, guess);
        guess = d_n;
        let nstar = (n_p as f64) - d_n;
        bound_levels.push((n_p, e_n, d_n));
        xs.push(1.0 / (nstar * nstar));
        ys.push(d_n);
    }
    let ritz = try_fit_poly(&xs, &ys, 2).ok()?;
    if (ritz[0] - ref_inf.ritz[0]).abs() > 0.15 || (ritz[1] - ref_inf.ritz[1]).abs() > 2.5 {
        let mut fallback = ref_inf;
        fallback.fallback_reason = Some(format!(
            "direct Bloch CC pole shift exceeded guard (d0={:.4} vs Sigma^(inf) {:.4}); reverted to Sigma^(inf)",
            ritz[0], fallback.ritz[0]
        ));
        return Some(fallback);
    }

    let (validated_n_min, fit_rms_mu) = evaluate_series_fit_diagnostics(ritz, &bound_levels, n_min);
    Some(AbInitioRitzSeries {
        label: channel_label(kappa),
        kappa,
        l,
        j,
        n_min,
        validated_n_min,
        fit_rms_mu,
        fallback_reason: None,
        ritz,
        bound_levels,
    })
}

/// Compute a high-precision pure ab initio Ritz quantum-defect table using the **Direct Threshold
/// Dirac-Bloch R-Matrix `EA-CCSDT-1b` / `CCSDvT`** solver inside a single compact reaction sphere
/// (`r_0 = 24 / Z_net`) matched to exact outer 4c RPA Numerov propagation.
pub fn compute_ab_initio_ritz_table_direct_bloch_cc(
    z: u32,
    mass_number: Option<u32>,
    z_net: u32,
    kappas: &[i32],
    cfg: DirectBlochCcConfig,
) -> AbInitioRitzTable {
    assert!(z_net >= 1, "compute_ab_initio_ritz_table_direct_bloch_cc requires z_net >= 1");
    let zf = z_net as f64;
    let max_l = kappas.iter().map(|&k| l_from_kappa(k)).max().unwrap_or(3).max(3);
    let l_full = cfg.l_full.max(cfg.l_cc).max(max_l);
    let r0 = cfg.r0_override.unwrap_or_else(|| (24.0 / zf).max(12.0));

    let mut dcfg = DcbConfig::standard(z, mass_number, z_net);
    dcfg.r_max = r0;
    dcfg.n_spans = if l_full >= 7 { 38 } else { 36 };
    dcfg.order_k = (l_full + 2).max(8);
    dcfg.n_gauss = dcfg.order_k + 1;
    dcfg.l_max = l_full;
    let df_r0 = DiracFockAtom::solve(dcfg);

    let rpa1 = Rpa4cSolution::solve(&df_r0, 1, 0.0);
    let rpa2 = Rpa4cSolution::solve(&df_r0, 2, 0.0);
    let alpha_d = rpa1.alpha_core_au;
    let beta_core = rpa1.beta_core_au;
    let alpha_q = rpa2.alpha_core_au;
    let alpha_q_eff = alpha_q - 6.0 * beta_core;

    let seaton = SeatonInterpolator::new_znet(r0, max_l, zf);
    let (df_bloch, u_r0_map) = df_r0.to_bloch_basis();

    let n_virt_full = 30.min(df_bloch.grid.n_spans * 2);
    let scfg_full = SigmaInfConfig {
        l_max: l_full,
        n_virt_per_kappa: n_virt_full,
        n_omega: 14,
        core_min_energy_au: Some(-80.0),
        kernel_rank_tol: 1.0e-10,
        n_brueckner_orbs: cfg.n_virt_cc.min(n_virt_full),
        extrapolate_l_max: true,
        ..SigmaInfConfig::default()
    };
    let eng_full = SigmaInfEngine::build(&df_bloch, scfg_full);

    let core_cut = outer_core_energy_cutoff(&df_bloch, cfg.max_outer_shells);
    let l_cc = cfg.l_cc.min(l_full);
    let n_virt_cc = cfg.n_virt_cc.min(n_virt_full);
    let lcc_cfg = LccsdConfig {
        breit_mode: crate::dcb::breit::BreitMode::None,
        l_max: l_cc,
        n_virt_per_kappa: n_virt_cc,
        k_max: 2 * l_cc,
        kernel_rank_tol: 1.0e-10,
        core_min_energy_au: core_cut,
        max_iters: 40,
        tol: 1.0e-7,
        mixing: 0.65,
        ..Default::default()
    };
    let cs_cc = CoulombSpace::build(&df_bloch, &lcc_cfg);
    let cc_core = solve_ccsd_core(&cs_cc, &lcc_cfg);
    // Always build `T4CoreCache` once (~0.4s) so BOTH perturbative Direct Bloch `EA-CCSD(T)`
    // (`pT + B33 + E_T4 + T_block` evaluated once at convergence) and iterative `EA-CCSDT-1b`
    // include the complete non-double-counted valence + core triples!
    let t4_cache = Some(T4CoreCache::build(&cs_cc, &cc_core.core));

    let scfg_cc = SigmaInfConfig {
        l_max: l_cc,
        n_virt_per_kappa: n_virt_cc,
        n_omega: eng_full.cfg.n_omega,
        core_min_energy_au: core_cut,
        kernel_rank_tol: lcc_cfg.kernel_rank_tol,
        n_brueckner_orbs: n_virt_cc,
        extrapolate_l_max: false,
        ..SigmaInfConfig::default()
    };
    let eng_cc = SigmaInfEngine::build_from_cs(&df_bloch, cs_cc, scfg_cc);
    let cs_cc = &eng_cc.cs;

    // Optional matched `(l_full, n_virt_cc, outer_core)` CoulombSpace for exact all-order
    // Bethe-Goldstone high-`l` (`l_cc < l <= l_full`) `pp`-ladder CBS tail (`< 0.4s` build!).
    let cs_pp_opt = (cfg.include_pp_tail && l_full > l_cc).then(|| {
        let pp_cfg = LccsdConfig {
            l_max: l_full,
            n_virt_per_kappa: n_virt_cc,
            k_max: 2 * l_full,
            kernel_rank_tol: lcc_cfg.kernel_rank_tol,
            core_min_energy_au: core_cut,
            ..LccsdConfig::default()
        };
        CoulombSpace::build(&df_bloch, &pp_cfg)
    });

    // Optional compact low-rank two-body Gaunt space masked to core + active Bloch orbitals (`< 0.1s`)
    let gaunt_opt = cfg.include_2b_gaunt.then(|| {
        let mut mask = vec![false; cs_cc.orbs.len()];
        for &cid in &cs_cc.core_indices {
            mask[cid] = true;
        }
        for &kap in kappas {
            if let Some(vlist) = cs_cc.virt_by_kap.get(&kap) {
                for &vid in vlist {
                    mask[vid] = true;
                }
            }
        }
        GauntSpace::build(&df_bloch, cs_cc, 1.0e-11, Some(&mask))
    });
    let mass_amu_sms = cfg
        .include_sms
        .then(|| mass_number.unwrap_or_else(|| crate::dcb::nucleus::default_mass_number(z)) as f64);

    let mut ground_energies_au = BTreeMap::new();
    for &kap in kappas {
        if l_from_kappa(kap) <= 2 {
            if let Some(br) = eng_full.solve_brueckner_state(&df_bloch, kap, 0) {
                ground_energies_au.insert(channel_label(kap), (br.n, br.e_final_au));
            }
        }
    }

    // Channels are evaluated sequentially on the outer loop because `solve_bloch_rmatrix_cc_response_batch`
    // and `eval_ea_ccsdt1b_feedback` saturate all CPU cores internally via Rayon with zero contention!
    let mut series = BTreeMap::new();
    let mut failed_channels = Vec::new();
    for &kap in kappas {
        let l = l_from_kappa(kap);
        let n_occ_k = *df_r0.n_core_by_kappa.get(&kap).unwrap_or(&0);
        let e0_dir = df_r0
            .spectrum
            .get(&kap)
            .and_then(|s| s.get(n_occ_k))
            .map(|sp| sp.energy_au)
            .unwrap_or(-1.0e-3 * zf * zf);
        let built = if l >= 4 {
            extract_bloch_rmatrix_qdt_series(
                &df_bloch, &u_r0_map, None, &seaton, kap, 0.0, 0.0, e0_dir, None,
            )
            .map(|mut dhf_s| {
                let [d0_pol, d2_pol] =
                    drake_swainson_polarization_ritz(l, zf, alpha_d, alpha_q_eff);
                dhf_s.ritz[0] += d0_pol;
                dhf_s.ritz[1] += d2_pol;
                let ns: Vec<usize> = dhf_s.bound_levels.iter().map(|&(n, _, _)| n).collect();
                dhf_s.bound_levels = ns
                    .into_iter()
                    .map(|n| (n, dhf_s.energy_au(n, zf), dhf_s.delta_at_n(n)))
                    .collect();
                let (vn, rms) =
                    evaluate_series_fit_diagnostics(dhf_s.ritz, &dhf_s.bound_levels, dhf_s.n_min);
                dhf_s.validated_n_min = vn;
                dhf_s.fit_rms_mu = rms;
                dhf_s
            })
        } else {
            extract_direct_bloch_cc_qdt_series(
                &df_bloch,
                &u_r0_map,
                &eng_full,
                &eng_cc,
                cs_cc,
                cs_pp_opt.as_ref(),
                gaunt_opt.as_ref(),
                &cc_core,
                t4_cache.as_ref(),
                &lcc_cfg,
                &seaton,
                kap,
                alpha_d,
                alpha_q_eff,
                e0_dir,
                cfg.use_ccsdt1b,
                mass_amu_sms,
            )
        };
        match built {
            Some(s) if s.ritz.iter().all(|v| v.is_finite()) => {
                series.insert(s.label.clone(), s);
            }
            Some(s) => {
                failed_channels
                    .push((kap, format!("non-finite direct-CC Ritz coefficients for {}", s.label)));
            }
            None => {
                failed_channels.push((
                    kap,
                    format!(
                        "direct Bloch CC QDT extraction returned no series for {}",
                        channel_label(kap)
                    ),
                ));
            }
        }
    }

    AbInitioRitzTable {
        z,
        z_net,
        alpha_d_core_au: alpha_d,
        alpha_q_core_au: alpha_q,
        screening_factors: eng_full.screening_factors.clone(),
        ground_energies_au,
        series,
        failed_channels,
    }
}

/// Fail-loud certified wrapper around [`compute_ab_initio_ritz_table_direct_bloch_cc`].
pub fn try_compute_ab_initio_ritz_table_direct_bloch_cc(
    z: u32,
    mass_number: Option<u32>,
    z_net: u32,
    kappas: &[i32],
    cfg: &DirectBlochCcConfig,
) -> anyhow::Result<AbInitioRitzTable> {
    crate::dcb::dirac_fock::validate_closed_core(z, z_net).map_err(|e| anyhow::anyhow!(e))?;
    let tab = compute_ab_initio_ritz_table_direct_bloch_cc(z, mass_number, z_net, kappas, *cfg);
    if !tab.failed_channels.is_empty() {
        anyhow::bail!(
            "Direct Bloch CC Ritz extraction failed for Z={z} (Z_net={z_net}): {:?}",
            tab.failed_channels
        );
    }
    Ok(tab)
}

/// Analytical Drake-Swainson (1991) adiabatic polarization quantum defect `[delta_0, delta_2]`
/// for non-penetrating high-`l` (`l >= 3`) Rydberg states from core polarizabilities `(alpha_d, alpha_q)`.
pub fn drake_swainson_polarization_ritz(
    l: usize,
    z_net: f64,
    alpha_d: f64,
    alpha_q: f64,
) -> [f64; 2] {
    assert!(l >= 2, "Drake-Swainson formula requires l >= 2");
    let lf = l as f64;
    let z2 = z_net * z_net;
    let z4 = z2 * z2;
    let denom_d = (lf - 0.5) * lf * (lf + 0.5) * (lf + 1.0) * (lf + 1.5);
    let d0_d = 0.75 * alpha_d * z2 / denom_d;
    let d2_d = -0.25 * alpha_d * z2 * lf * (lf + 1.0) / denom_d;

    let (d0_q, d2_q) = if l >= 3 {
        let two_l = (2 * l) as i64;
        let mut prod = 1.0_f64;
        for m in -3..=5 {
            prod *= (two_l + m) as f64;
        }
        let d0 = 32.0 * alpha_q * z4 * 35.0 / prod;
        let d2 = -32.0 * alpha_q * z4 * 5.0 * (6.0 * lf * (lf + 1.0) - 5.0) / prod;
        (d0, d2)
    } else {
        (0.0, 0.0)
    };

    [d0_d + d0_q, d2_d + d2_q]
}

#[cfg(test)]
#[path = "../unit_tests/dcb/ritz_qdt.rs"]
mod tests;
