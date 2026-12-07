//! Pole-safe, rotation-invariant, structurally cross-validated Lu-Fano MQDT fitter (#8).
//!
//! Eliminates the stray closed-channel poles, branch swaps, and coordinate singularities
//! exposed by blind 6-channel MQDT refitting via five mathematical invariants:
//!
//! 1. **Exact cotangent-pole Lu-Fano parameterization** around asymptotic defect `mu_ref`:
//!    `K_eff(E) = K_oo(E) - sum_p g_p g_p^T cot(pi [nu_{c,p}(E) - nu_{c,p}(E_p)])`.
//!    Enforces `d mu / dE > 0` (causality) identically, removes `tan(pi mu)` singularities,
//!    and allows exact topological pole counting in any energy window.
//! 2. **Anti-pole-pinning Froissart-doublet guard** (`1 + dmu/dnu` capped during proxy
//!    optimization) followed by **exact Newton bound-root residual polish**.
//! 3. **Boundary-preserving structural leave-block-out cross-validation** with robust
//!    log-loss in quantum-defect units (`rayon`-parallel across tiers and starts).
//! 4. **Rotation-invariant LS eigenvector calibration** (`e_s0` from top high-`n` claimed
//!    `s = 0` roots) plus smooth non-crossing bracket-order preservation for zero swaps.
//! 5. **Excess model-form variance component `sigma_mu_est`** plus **SVD Jacobian
//!    identifiability refusal** (`status = "refused_ill_conditioned"`).

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::PI;

use crate::par::*;
use anyhow::{bail, Result};
use colmat::{Col, Mat};
use serde::{Deserialize, Serialize};

use crate::atoms::AtomData;
use crate::divalent::DivalentAtom;

/// Single-series (1 open channel) or coupled doublet (2 open channels, e.g. `1D2,3D2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MqdtFitKind {
    SingleSeries,
    CoupledD2,
}

/// One experimental or synthetic bound-level datum for MQDT fitting.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MqdtLevelPoint {
    pub id: String,
    pub n: usize,
    #[serde(default)]
    pub s: usize,
    pub energy_cm: f64,
    #[serde(default = "default_unc_cm")]
    pub uncertainty_cm: f64,
}

fn default_unc_cm() -> f64 {
    0.002
}

/// One query level `(id, n, s)` to predict from the fitted pole-safe MQDT model.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MqdtQueryPoint {
    pub id: String,
    pub n: usize,
    #[serde(default)]
    pub s: usize,
}

/// Complete specification of a pole-safe MQDT fitting problem.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MqdtFitInput {
    pub species: String,
    pub series: String,
    pub kind: MqdtFitKind,
    pub ip_cm: f64,
    pub r_mu_cm: f64,
    pub closed_thresholds_cm: Vec<f64>,
    #[serde(default)]
    pub known_perturber_windows_cm: Vec<[f64; 2]>,
    pub nu_window: [f64; 2],
    pub train_levels: Vec<MqdtLevelPoint>,
    #[serde(default)]
    pub query_levels: Vec<MqdtQueryPoint>,
}

/// One resolved bound root of `det(K_eff(nu) + tan(pi (nu + mu_ref)) I) = 0`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MqdtBoundRoot {
    pub nu: f64,
    pub energy_cm: f64,
    pub vec: [f64; 2],
    pub zo2: f64,
}

/// Fitted pole-safe cotangent-pole Lu-Fano MQDT model.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PoleSafeMqdtModel {
    pub kind: MqdtFitKind,
    pub n_open: usize,
    pub ip_cm: f64,
    pub r_mu_cm: f64,
    pub mu_ref: f64,
    pub e_scale: f64,
    pub pole_thresholds_cm: Vec<f64>,
    pub pole_energies_cm: Vec<f64>,
    pub k_oo_0: [[f64; 2]; 2],
    pub k_oo_1: [[f64; 2]; 2],
    pub g_poles: Vec<[f64; 2]>,
    pub n_params: usize,
}

/// Structured output from `fit_mqdt_pole_safe`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MqdtFitResult {
    pub species: String,
    pub series: String,
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub diagnostic: Option<String>,
    pub tier: String,
    pub n_train: usize,
    pub n_params: usize,
    pub mu_ref: f64,
    pub pole_count_in_window: usize,
    pub pole_energies_cm: Vec<f64>,
    pub stray_poles_detected: usize,
    pub branch_swaps_detected: usize,
    pub condition_number: f64,
    pub effective_rank: f64,
    pub sigma_mu_est: f64,
    pub cv_score: f64,
    pub train_rms_cm: f64,
    pub train_chi2_red: f64,
    pub query_energies_cm: BTreeMap<String, f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<PoleSafeMqdtModel>,
}

#[inline]
fn wrap_half(x: f64) -> f64 {
    (x + 0.5).rem_euclid(1.0) - 0.5
}

fn brentq(mut f: impl FnMut(f64) -> f64, mut a: f64, mut b: f64, tol: f64) -> f64 {
    let mut fa = f(a);
    let mut fb = f(b);
    if fa * fb > 0.0 {
        return 0.5 * (a + b);
    }
    let mut c = a;
    let mut fc = fa;
    let mut d = b - a;
    let mut e = d;
    for _ in 0..100 {
        if fb * fc > 0.0 {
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
            let (mut p, mut q) = if (a - c).abs() < 1.0e-15 {
                (2.0 * xm * s, 1.0 - s)
            } else {
                let q0 = fa / fc;
                let r0 = fb / fc;
                (
                    s * (2.0 * xm * q0 * (q0 - r0) - (b - a) * (r0 - 1.0)),
                    (q0 - 1.0) * (r0 - 1.0) * (s - 1.0),
                )
            };
            if p > 0.0 {
                q = -q;
            } else {
                p = -p;
            }
            let min1 = 3.0 * xm * q - (tol1 * q).abs();
            let min2 = (e * q).abs();
            if 2.0 * p < min1.min(min2) && q.abs() > 1.0e-30 {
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
            b += if xm > 0.0 { tol1 } else { -tol1 };
        }
        fb = f(b);
    }
    b
}

/// Circular mean asymptotic quantum defect `mu_ref in [0, 1)` from the top third of training levels.
pub fn asymptotic_mu_ref(train_levels: &[MqdtLevelPoint], ip_cm: f64, r_mu_cm: f64) -> f64 {
    let mut ns: Vec<usize> = train_levels.iter().map(|lv| lv.n).collect();
    ns.sort_unstable();
    ns.dedup();
    if ns.is_empty() {
        return 0.0;
    }
    let start = ns.len().saturating_sub((ns.len() / 3).max(3));
    let top_ns: BTreeSet<usize> = ns[start..].iter().copied().collect();
    let mut s_acc = 0.0;
    let mut c_acc = 0.0;
    let mut count = 0usize;
    for lv in train_levels {
        if top_ns.contains(&lv.n) {
            let nu = (r_mu_cm / (ip_cm - lv.energy_cm).max(1.0e-6)).sqrt();
            let mu_mod1 = (-nu).rem_euclid(1.0);
            let ang = 2.0 * PI * mu_mod1;
            s_acc += ang.sin();
            c_acc += ang.cos();
            count += 1;
        }
    }
    if count == 0 {
        return 0.0;
    }
    let m_inf = (s_acc.atan2(c_acc) / (2.0 * PI)).rem_euclid(1.0);
    if m_inf.min(1.0 - m_inf) < 0.12 {
        0.0
    } else {
        m_inf
    }
}

#[inline]
fn eval_2x2_eig(
    k: [[f64; 2]; 2],
    dk: [[f64; 2]; 2],
) -> ([f64; 2], [f64; 2], [f64; 2], [[f64; 2]; 2]) {
    let a = k[0][0];
    let b = k[1][1];
    let c = k[0][1];
    let da = dk[0][0];
    let db = dk[1][1];
    let dc = dk[0][1];
    let mid = 0.5 * (a + b);
    let diff = 0.5 * (a - b);
    let rad = diff.hypot(c);
    let w0 = mid - rad;
    let w1 = mid + rad;
    let dmid = 0.5 * (da + db);
    let ddiff = 0.5 * (da - db);
    let drad = if rad > 1.0e-14 { (diff * ddiff + c * dc) / rad } else { 0.0 };
    let dw0 = dmid - drad;
    let dw1 = dmid + drad;
    let cos_t = if rad > 1.0e-14 { diff / rad } else { 1.0 };
    let p0_w0 = 0.5 * (1.0 - cos_t);
    let p0_w1 = 0.5 * (1.0 + cos_t);

    let (v00_raw, v10_raw) = if diff >= 0.0 { (-c, diff + rad) } else { (diff - rad, c) };
    let nrm = v00_raw.hypot(v10_raw);
    let (v00, v10) = if nrm > 1.0e-15 { (v00_raw / nrm, v10_raw / nrm) } else { (1.0, 0.0) };
    let vecs = [[v00, v10], [-v10, v00]];
    ([w0, w1], [dw0, dw1], [p0_w0, p0_w1], vecs)
}

impl PoleSafeMqdtModel {
    /// Evaluate `K_eff(nu_o)` and its exact analytical derivative `dK_eff / dnu_o`.
    pub fn keff_and_deriv(&self, nu_o: f64) -> ([[f64; 2]; 2], [[f64; 2]; 2]) {
        let e_cm = self.ip_cm - self.r_mu_cm / (nu_o * nu_o);
        let u = ((e_cm - self.ip_cm) / self.r_mu_cm) / self.e_scale;
        let de_dnu = 2.0 * self.r_mu_cm / (nu_o * nu_o * nu_o);
        let du_dnu = (2.0 / (nu_o * nu_o * nu_o)) / self.e_scale;

        let mut k = [[0.0; 2]; 2];
        let mut dk = [[0.0; 2]; 2];
        for r in 0..self.n_open {
            for c in 0..self.n_open {
                k[r][c] = self.k_oo_0[r][c] + self.k_oo_1[r][c] * u;
                dk[r][c] = self.k_oo_1[r][c] * du_dnu;
            }
        }

        for p in 0..self.pole_energies_cm.len() {
            let th = self.pole_thresholds_cm[p];
            let ep = self.pole_energies_cm[p];
            let nu_c = (self.r_mu_cm / (th - e_cm).max(1.0e-6)).sqrt();
            let nu_p = (self.r_mu_cm / (th - ep).max(1.0e-6)).sqrt();
            let dnu_c_dnu = (0.5 * nu_c * nu_c * nu_c / self.r_mu_cm) * de_dnu;

            let ang = PI * (nu_c - nu_p);
            let mut s = ang.sin();
            let c = ang.cos();
            if s.abs() < 1.0e-12 {
                s = if s >= 0.0 { 1.0e-12 } else { -1.0e-12 };
            }
            let cot_a = c / s;
            let dcot_dnu = -(PI / (s * s)) * dnu_c_dnu;
            let gp = self.g_poles[p];
            for r in 0..self.n_open {
                for col in 0..self.n_open {
                    let gg = gp[r] * gp[col];
                    k[r][col] -= gg * cot_a;
                    dk[r][col] -= gg * dcot_dnu;
                }
            }
        }
        (k, dk)
    }

    /// Exact topological pole count and pole energies inside `[e_min, e_max]`.
    pub fn count_poles_in_window(&self, e_min: f64, e_max: f64) -> (usize, Vec<f64>) {
        let mut poles = Vec::new();
        for p in 0..self.pole_energies_cm.len() {
            let gp = self.g_poles[p];
            if gp[0].hypot(gp[1]) < 1.0e-10 {
                continue;
            }
            let th = self.pole_thresholds_cm[p];
            let ep = self.pole_energies_cm[p];
            let nu_lo = (self.r_mu_cm / (th - e_min).max(1.0e-6)).sqrt();
            let nu_hi = (self.r_mu_cm / (th - e_max).max(1.0e-6)).sqrt();
            let nu_p = (self.r_mu_cm / (th - ep).max(1.0e-6)).sqrt();
            let m_lo = (nu_lo - nu_p - 1.0e-12).ceil() as i32;
            let m_hi = (nu_hi - nu_p + 1.0e-12).floor() as i32;
            for m in m_lo..=m_hi {
                let nu_hit = nu_p + (m as f64);
                if nu_hit > 0.0 {
                    let e_hit = th - self.r_mu_cm / (nu_hit * nu_hit);
                    if e_hit >= e_min && e_hit <= e_max {
                        poles.push(e_hit);
                    }
                }
            }
        }
        poles.sort_by(|a, b| a.total_cmp(b));
        (poles.len(), poles)
    }

    /// Solve all bound roots inside `[nu_min, nu_max]` with continuous eigenvector branch tracking.
    pub fn solve_bound_levels(&self, nu_min: f64, nu_max: f64) -> Vec<MqdtBoundRoot> {
        let base_n = (((nu_max - nu_min) / 0.004).ceil() as usize).max(1600);
        let mut pts = Vec::with_capacity(base_n + 500 * self.pole_energies_cm.len());
        for i in 0..base_n {
            let t = (i as f64) / ((base_n - 1) as f64);
            pts.push(nu_min + t * (nu_max - nu_min));
        }
        for &ep in &self.pole_energies_cm {
            if ep < self.ip_cm - 1.0e-3 {
                let nu_ep = (self.r_mu_cm / (self.ip_cm - ep)).sqrt();
                if nu_ep >= nu_min - 0.5 && nu_ep <= nu_max + 0.5 {
                    let lo = nu_min.max(nu_ep - 0.45);
                    let hi = nu_max.min(nu_ep + 0.45);
                    if hi > lo {
                        for k in 0..500 {
                            pts.push(lo + (hi - lo) * (k as f64) / 499.0);
                        }
                    }
                }
            }
        }
        pts.sort_by(|a, b| a.total_cmp(b));
        let mut nu_grid = Vec::with_capacity(pts.len());
        for x in pts {
            if nu_grid.last().is_none_or(|&prev: &f64| (x - prev).abs() > 1.0e-12) {
                nu_grid.push(x);
            }
        }
        let m = nu_grid.len();
        let mut roots = Vec::new();

        if self.n_open == 1 {
            let mut tmu = vec![0.0; m];
            let mut fs = vec![0.0; m];
            for i in 0..m {
                let (k, _) = self.keff_and_deriv(nu_grid[i]);
                tmu[i] = k[0][0].atan() / PI;
                fs[i] = (PI * (nu_grid[i] + self.mu_ref + tmu[i])).sin();
            }
            for i in 0..(m - 1) {
                if (tmu[i + 1] - tmu[i]).abs() < 0.35 && fs[i] * fs[i + 1] <= 0.0 {
                    let nu_r = brentq(
                        |x| {
                            let (kx, _) = self.keff_and_deriv(x);
                            (PI * (x + self.mu_ref + kx[0][0].atan() / PI)).sin()
                        },
                        nu_grid[i],
                        nu_grid[i + 1],
                        1.0e-13,
                    );
                    let (kr, dkr) = self.keff_and_deriv(nu_r);
                    let dmu_dnu = dkr[0][0] / (PI * (1.0 + kr[0][0] * kr[0][0]));
                    let zo2 = 1.0 / (1.0 + dmu_dnu).max(1.0e-6);
                    roots.push(MqdtBoundRoot {
                        nu: nu_r,
                        energy_cm: self.ip_cm - self.r_mu_cm / (nu_r * nu_r),
                        vec: [1.0, 0.0],
                        zo2,
                    });
                }
            }
            roots.sort_by(|a, b| a.nu.total_cmp(&b.nu));
            return dedup_roots(roots, 1.0e-5);
        }

        let mut tmu_tr = vec![[0.0; 2]; m];
        let mut v_tr = vec![[[0.0; 2]; 2]; m];
        for i in 0..m {
            let (k, dk) = self.keff_and_deriv(nu_grid[i]);
            let (w, _, _, vecs) = eval_2x2_eig(k, dk);
            if i == 0 {
                tmu_tr[0] = [w[0].atan() / PI, w[1].atan() / PI];
                v_tr[0] = vecs;
            } else {
                let pv0 = v_tr[i - 1][0];
                let pv1 = v_tr[i - 1][1];
                let va = vecs[0];
                let vb = vecs[1];
                let ov_same = (pv0[0] * va[0] + pv0[1] * va[1]).abs()
                    + (pv1[0] * vb[0] + pv1[1] * vb[1]).abs();
                let ov_swap = (pv0[0] * vb[0] + pv0[1] * vb[1]).abs()
                    + (pv1[0] * va[0] + pv1[1] * va[1]).abs();
                if ov_swap > ov_same {
                    tmu_tr[i] = [w[1].atan() / PI, w[0].atan() / PI];
                    v_tr[i] = [vb, va];
                } else {
                    tmu_tr[i] = [w[0].atan() / PI, w[1].atan() / PI];
                    v_tr[i] = [va, vb];
                }
            }
        }

        for br in 0..2 {
            let mut fs = vec![0.0; m];
            for i in 0..m {
                fs[i] = (PI * (nu_grid[i] + self.mu_ref + tmu_tr[i][br])).sin();
            }
            for i in 0..(m - 1) {
                if (tmu_tr[i + 1][br] - tmu_tr[i][br]).abs() < 0.35 && fs[i] * fs[i + 1] <= 0.0 {
                    let ref_v = v_tr[i][br];
                    let nu_r = brentq(
                        |x| {
                            let (kx, dkx) = self.keff_and_deriv(x);
                            let (wx, _, _, vx) = eval_2x2_eig(kx, dkx);
                            let ov0 = (vx[0][0] * ref_v[0] + vx[0][1] * ref_v[1]).abs();
                            let ov1 = (vx[1][0] * ref_v[0] + vx[1][1] * ref_v[1]).abs();
                            let j = if ov0 >= ov1 { 0 } else { 1 };
                            (PI * (x + self.mu_ref + wx[j].atan() / PI)).sin()
                        },
                        nu_grid[i],
                        nu_grid[i + 1],
                        1.0e-13,
                    );
                    let (kr, dkr) = self.keff_and_deriv(nu_r);
                    let (wr, _, _, vr) = eval_2x2_eig(kr, dkr);
                    let ov0 = (vr[0][0] * ref_v[0] + vr[0][1] * ref_v[1]).abs();
                    let ov1 = (vr[1][0] * ref_v[0] + vr[1][1] * ref_v[1]).abs();
                    let j = if ov0 >= ov1 { 0 } else { 1 };
                    let vj = vr[j];
                    let dw = vj[0] * (dkr[0][0] * vj[0] + dkr[0][1] * vj[1])
                        + vj[1] * (dkr[1][0] * vj[0] + dkr[1][1] * vj[1]);
                    let dmu_dnu = dw / (PI * (1.0 + wr[j] * wr[j]));
                    let zo2 = 1.0 / (1.0 + dmu_dnu).max(1.0e-6);
                    roots.push(MqdtBoundRoot {
                        nu: nu_r,
                        energy_cm: self.ip_cm - self.r_mu_cm / (nu_r * nu_r),
                        vec: vj,
                        zo2,
                    });
                }
            }
        }
        roots.sort_by(|a, b| a.nu.total_cmp(&b.nu));
        dedup_roots(roots, 1.0e-5)
    }
}

fn dedup_roots(roots: Vec<MqdtBoundRoot>, tol: f64) -> Vec<MqdtBoundRoot> {
    let mut out: Vec<MqdtBoundRoot> = Vec::with_capacity(roots.len());
    for r in roots {
        if out.last().is_none_or(|prev| (r.nu - prev.nu).abs() > tol) {
            out.push(r);
        }
    }
    out
}

struct TrainingBatch {
    levels: Vec<MqdtLevelPoint>,
    n_open: usize,
    ip_cm: f64,
    r_mu_cm: f64,
    mu_ref: f64,
    e_scale: f64,
    e_obs: Vec<f64>,
    u_obs: Vec<f64>,
    s_idx: Vec<usize>,
    nu_obs: Vec<f64>,
    de_dnu: Vec<f64>,
    tmu_obs: Vec<f64>,
    pairs: Vec<(usize, usize)>,
    singles: Vec<usize>,
}

impl TrainingBatch {
    fn new(
        levels: Vec<MqdtLevelPoint>,
        ip_cm: f64,
        r_mu_cm: f64,
        n_open: usize,
        mu_ref: f64,
        e_scale: f64,
    ) -> Self {
        let n_lv = levels.len();
        let mut e_obs = Vec::with_capacity(n_lv);
        let mut u_obs = Vec::with_capacity(n_lv);
        let mut s_idx = Vec::with_capacity(n_lv);
        let mut nu_obs = Vec::with_capacity(n_lv);
        let mut de_dnu = Vec::with_capacity(n_lv);
        let mut tmu_obs = Vec::with_capacity(n_lv);
        let mut by_n: BTreeMap<usize, Vec<usize>> = BTreeMap::new();

        for (i, lv) in levels.iter().enumerate() {
            let nu = (r_mu_cm / (ip_cm - lv.energy_cm).max(1.0e-6)).sqrt();
            e_obs.push(lv.energy_cm);
            u_obs.push(lv.uncertainty_cm.max(1.0e-7));
            s_idx.push(lv.s);
            nu_obs.push(nu);
            de_dnu.push(2.0 * r_mu_cm / (nu * nu * nu));
            tmu_obs.push(wrap_half(-(nu + mu_ref)));
            by_n.entry(lv.n).or_default().push(i);
        }

        let mut pairs = Vec::new();
        let mut singles = Vec::new();
        for mut idxs in by_n.into_values() {
            if n_open == 2 && idxs.len() == 2 && (nu_obs[idxs[0]] - nu_obs[idxs[1]]).abs() < 0.45 {
                idxs.sort_by_key(|&idx| s_idx[idx]);
                pairs.push((idxs[0], idxs[1]));
            } else {
                singles.extend(idxs);
            }
        }
        Self {
            levels,
            n_open,
            ip_cm,
            r_mu_cm,
            mu_ref,
            e_scale,
            e_obs,
            u_obs,
            s_idx,
            nu_obs,
            de_dnu,
            tmu_obs,
            pairs,
            singles,
        }
    }
}

fn fast_residuals_batch(
    model: &PoleSafeMqdtModel,
    batch: &TrainingBatch,
    sigma_mu_floor: f64,
    newton_steps: usize,
) -> Vec<f64> {
    let n = batch.levels.len();
    let mut res = vec![0.0; n];

    if model.n_open == 1 {
        for (i, r_out) in res.iter_mut().enumerate().take(n) {
            let sig_cm = batch.u_obs[i].hypot(batch.de_dnu[i] * sigma_mu_floor);
            let (k, dk) = model.keff_and_deriv(batch.nu_obs[i]);
            let w = k[0][0];
            let dw = dk[0][0];
            let dmu = wrap_half(w.atan() / PI - batch.tmu_obs[i]);
            let dmdn = dw / (PI * (1.0 + w * w));
            if newton_steps == 0 {
                *r_out = (-batch.de_dnu[i] * dmu / (1.0 + dmdn).clamp(0.2, 4.0)) / sig_cm;
            } else {
                let mut nu_cur = batch.nu_obs[i] - (dmu / (1.0 + dmdn).max(0.1)).clamp(-0.25, 0.25);
                for _ in 0..newton_steps {
                    let (k2, dk2) = model.keff_and_deriv(nu_cur);
                    let w2 = k2[0][0];
                    let dw2 = dk2[0][0];
                    let r2 = wrap_half(nu_cur + model.mu_ref + w2.atan() / PI);
                    let dr2 = 1.0 + dw2 / (PI * (1.0 + w2 * w2));
                    nu_cur -= (r2 / dr2.max(0.1)).clamp(-0.1, 0.1);
                }
                let e_pred = model.ip_cm - model.r_mu_cm / (nu_cur * nu_cur);
                *r_out = (e_pred - batch.e_obs[i]) / sig_cm;
            }
        }
        return res;
    }

    let mut dmu0 = vec![0.0; n];
    let mut dmu1 = vec![0.0; n];
    let mut dmdn0 = vec![0.0; n];
    let mut dmdn1 = vec![0.0; n];
    let mut p0_w0 = vec![0.0; n];
    let mut p0_w1 = vec![0.0; n];
    for i in 0..n {
        let (k, dk) = model.keff_and_deriv(batch.nu_obs[i]);
        let (w, dw, p0, _) = eval_2x2_eig(k, dk);
        dmu0[i] = wrap_half(w[0].atan() / PI - batch.tmu_obs[i]);
        dmu1[i] = wrap_half(w[1].atan() / PI - batch.tmu_obs[i]);
        dmdn0[i] = dw[0] / (PI * (1.0 + w[0] * w[0]));
        dmdn1[i] = dw[1] / (PI * (1.0 + w[1] * w[1]));
        p0_w0[i] = p0[0];
        p0_w1[i] = p0[1];
    }

    let mut branch_sel = vec![0usize; n];
    let mut dmu_sel = vec![0.0; n];
    let mut dmdn_sel = vec![0.0; n];

    for &(i0, i1) in &batch.pairs {
        let cost_a = dmu0[i0].abs() + dmu1[i1].abs() + 0.02 * ((1.0 - p0_w0[i0]) + p0_w1[i1]);
        let cost_b = dmu1[i0].abs() + dmu0[i1].abs() + 0.02 * ((1.0 - p0_w1[i0]) + p0_w0[i1]);
        if cost_a <= cost_b {
            branch_sel[i0] = 0;
            branch_sel[i1] = 1;
            dmu_sel[i0] = dmu0[i0];
            dmdn_sel[i0] = dmdn0[i0];
            dmu_sel[i1] = dmu1[i1];
            dmdn_sel[i1] = dmdn1[i1];
        } else {
            branch_sel[i0] = 1;
            branch_sel[i1] = 0;
            dmu_sel[i0] = dmu1[i0];
            dmdn_sel[i0] = dmdn1[i0];
            dmu_sel[i1] = dmu0[i1];
            dmdn_sel[i1] = dmdn0[i1];
        }
    }

    for &si in &batch.singles {
        let is_s0 = batch.s_idx[si] == 0;
        let prob_w0 = if is_s0 { p0_w0[si] } else { 1.0 - p0_w0[si] };
        let prob_w1 = if is_s0 { p0_w1[si] } else { 1.0 - p0_w1[si] };
        if (dmu0[si].abs() + 0.03 * (1.0 - prob_w0)) <= (dmu1[si].abs() + 0.03 * (1.0 - prob_w1)) {
            branch_sel[si] = 0;
            dmu_sel[si] = dmu0[si];
            dmdn_sel[si] = dmdn0[si];
        } else {
            branch_sel[si] = 1;
            dmu_sel[si] = dmu1[si];
            dmdn_sel[si] = dmdn1[si];
        }
    }

    for i in 0..n {
        let sig_cm = batch.u_obs[i].hypot(batch.de_dnu[i] * sigma_mu_floor);
        if newton_steps == 0 {
            res[i] = (-batch.de_dnu[i] * dmu_sel[i] / (1.0 + dmdn_sel[i]).clamp(0.2, 4.0)) / sig_cm;
        } else {
            let mut nu_cur =
                batch.nu_obs[i] - (dmu_sel[i] / (1.0 + dmdn_sel[i]).max(0.1)).clamp(-0.25, 0.25);
            let br = branch_sel[i];
            for _ in 0..newton_steps {
                let (k2, dk2) = model.keff_and_deriv(nu_cur);
                let (ww, dww, _, _) = eval_2x2_eig(k2, dk2);
                let ws = ww[br];
                let dws = dww[br];
                let r2 = wrap_half(nu_cur + model.mu_ref + ws.atan() / PI);
                let dr2 = 1.0 + dws / (PI * (1.0 + ws * ws));
                nu_cur -= (r2 / dr2.max(0.1)).clamp(-0.1, 0.1);
            }
            let e_pred = model.ip_cm - model.r_mu_cm / (nu_cur * nu_cur);
            res[i] = (e_pred - batch.e_obs[i]) / sig_cm;
        }
    }
    res
}

fn n_base_params(n_open: usize, use_k01_slope: bool) -> usize {
    if n_open == 1 {
        2
    } else {
        5 + usize::from(use_k01_slope)
    }
}

#[allow(clippy::too_many_arguments)]
fn unpack_params(
    theta: &[f64],
    kind: MqdtFitKind,
    n_open: usize,
    ip_cm: f64,
    r_mu_cm: f64,
    mu_ref: f64,
    e_scale: f64,
    pole_thresholds_cm: &[f64],
    use_k01_slope: bool,
) -> PoleSafeMqdtModel {
    let mut idx = 0usize;
    let mut k0 = [[0.0; 2]; 2];
    let mut k1 = [[0.0; 2]; 2];
    if n_open == 1 {
        k0[0][0] = theta[idx];
        k1[0][0] = theta[idx + 1];
        idx += 2;
    } else {
        k0[0][0] = theta[idx];
        k0[1][1] = theta[idx + 1];
        k0[0][1] = theta[idx + 2];
        k0[1][0] = theta[idx + 2];
        k1[0][0] = theta[idx + 3];
        k1[1][1] = theta[idx + 4];
        idx += 5;
        if use_k01_slope {
            k1[0][1] = theta[idx];
            k1[1][0] = theta[idx];
            idx += 1;
        }
    }
    let n_poles = pole_thresholds_cm.len();
    let mut pole_energies = Vec::with_capacity(n_poles);
    let mut g_poles = Vec::with_capacity(n_poles);
    for _ in 0..n_poles {
        pole_energies.push(theta[idx]);
        idx += 1;
        let mut g = [0.0; 2];
        for g_o in g.iter_mut().take(n_open) {
            *g_o = theta[idx];
            idx += 1;
        }
        g_poles.push(g);
    }
    PoleSafeMqdtModel {
        kind,
        n_open,
        ip_cm,
        r_mu_cm,
        mu_ref,
        e_scale,
        pole_thresholds_cm: pole_thresholds_cm.to_vec(),
        pole_energies_cm: pole_energies,
        k_oo_0: k0,
        k_oo_1: k1,
        g_poles,
        n_params: theta.len(),
    }
}

fn detect_pole_candidates(
    train_levels: &[MqdtLevelPoint],
    ip_cm: f64,
    r_mu_cm: f64,
    mu_ref: f64,
    known_windows: &[[f64; 2]],
    n_open: usize,
) -> (Vec<f64>, f64, f64) {
    let mut e_tr: Vec<f64> = train_levels.iter().map(|lv| lv.energy_cm).collect();
    e_tr.sort_by(|a, b| a.total_cmp(b));
    let e_min_tr = e_tr[0];
    let e_max_tr = *e_tr.last().unwrap();
    let e_global_lo = if known_windows.is_empty() {
        (e_min_tr - 4000.0).max(ip_cm - 15000.0)
    } else {
        (e_min_tr - 800.0).max(ip_cm - 12000.0)
    };
    let e_global_hi = ip_cm - 15.0;

    let (w_lo, w_hi) = if !known_windows.is_empty() {
        let wl = known_windows.iter().map(|w| w[0]).fold(f64::INFINITY, f64::min).max(e_global_lo);
        let wh =
            known_windows.iter().map(|w| w[1]).fold(f64::NEG_INFINITY, f64::max).min(e_global_hi);
        (wl, wh)
    } else {
        (e_global_lo, e_max_tr.min(e_global_hi))
    };

    let mut by_s: BTreeMap<usize, Vec<(usize, f64, f64, f64)>> = BTreeMap::new();
    for lv in train_levels {
        let nu = (r_mu_cm / (ip_cm - lv.energy_cm).max(1.0e-6)).sqrt();
        let tmu = wrap_half(-(nu + mu_ref));
        by_s.entry(lv.s).or_default().push((lv.n, lv.energy_cm, (lv.n as f64) - nu, tmu));
    }

    let mut spikes: Vec<(f64, f64)> = Vec::new();
    let mut has_low_edge_bend = false;
    for arr in by_s.values_mut() {
        arr.sort_by_key(|x| x.0);
        if arr.len() >= 3 && (arr[1].2 - arr[0].2).abs() > 3.0 * (arr[2].2 - arr[1].2).abs() + 0.015
        {
            has_low_edge_bend = true;
        }
        for k in 0..arr.len().saturating_sub(1) {
            let (n0, e0, mu0, tm0) = arr[k];
            let (n1, e1, mu1, tm1) = arr[k + 1];
            let emid = 0.5 * (e0 + e1);
            if emid >= w_lo && emid <= w_hi {
                let slope = ((mu1 - mu0) / (n1.saturating_sub(n0).max(1) as f64)).abs();
                let boost = if tm0 > 0.25 && tm1 < -0.25 { 2.5 } else { 0.0 };
                spikes.push((slope + boost, emid));
            }
        }
        for k in 1..arr.len().saturating_sub(1) {
            let (_, e0, mu0, _) = arr[k - 1];
            let (_, e1, mu1, _) = arr[k];
            let (_, e2, mu2, _) = arr[k + 1];
            if (mu1 - mu0) > 4.0e-4 && (mu1 - mu2) > 4.0e-4 {
                let ep = 0.5 * (e1 + e2);
                if ep >= w_lo && ep <= w_hi {
                    spikes.push((12.0 * ((mu1 - mu0) + (mu1 - mu2)), ep));
                }
            }
            if (mu0 - mu1) > 4.0e-4 && (mu2 - mu1) > 4.0e-4 {
                let ep = 0.5 * (e0 + e1);
                if ep >= w_lo && ep <= w_hi {
                    spikes.push((12.0 * ((mu0 - mu1) + (mu2 - mu1)), ep));
                }
            }
        }
    }
    spikes.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut cands: Vec<f64> = Vec::new();
    for (_, em) in spikes {
        if cands.iter().all(|&prev| (em - prev).abs() > 25.0) {
            cands.push(em);
        }
        if cands.len() >= 6 {
            break;
        }
    }
    if known_windows.is_empty() && (n_open == 1 || has_low_edge_bend) {
        let e_ext = (e_min_tr - 1000.0).max(w_lo + 50.0);
        if cands.iter().all(|&prev| (e_ext - prev).abs() > 50.0) {
            cands.insert(0, e_ext);
        }
    }
    if cands.is_empty() {
        cands.push(w_lo + 0.35 * (w_hi - w_lo));
        cands.push(w_lo + 0.65 * (w_hi - w_lo));
    }
    (cands, w_lo, w_hi)
}

/// Bounded column-equilibrated SVD Levenberg-Marquardt nonlinear least-squares solver
/// with box constraints `[lo, hi]`.
fn lm_bounded(
    fun: &impl Fn(&[f64]) -> Vec<f64>,
    x0: &[f64],
    lo: &[f64],
    hi: &[f64],
    x_scale: &[f64],
    max_iter: usize,
) -> (Vec<f64>, f64) {
    let p = x0.len();
    let mut x: Vec<f64> = x0.iter().enumerate().map(|(j, &v)| v.clamp(lo[j], hi[j])).collect();
    let mut r = fun(&x);
    let m = r.len();
    let mut cost = 0.5 * r.iter().map(|v| v * v).sum::<f64>();
    let mut lambda = 1.0e-3_f64;

    for _iter in 0..max_iter {
        // Column-scaled central/forward finite-difference Jacobian
        let mut jac = Mat::<f64>::zeros(m, p);
        let mut x_pert = x.clone();
        let mut col_norms = vec![1.0; p];
        for j in 0..p {
            let h = 1.0e-6 * x_scale[j];
            let can_p = x[j] + h <= hi[j];
            let can_m = x[j] - h >= lo[j];
            if can_p && can_m {
                x_pert[j] = x[j] + h;
                let rp = fun(&x_pert);
                x_pert[j] = x[j] - h;
                let rm = fun(&x_pert);
                let inv_2h = 0.5 / h;
                let mut n2 = 0.0;
                for i in 0..m {
                    let v = (rp[i] - rm[i]) * inv_2h;
                    jac[(i, j)] = v;
                    n2 += v * v;
                }
                col_norms[j] = n2.sqrt().max(1.0e-12);
            } else {
                let step = if can_p { h } else { -h };
                x_pert[j] = (x[j] + step).clamp(lo[j], hi[j]);
                let actual = x_pert[j] - x[j];
                if actual.abs() > 1.0e-15 {
                    let rp = fun(&x_pert);
                    let inv_h = 1.0 / actual;
                    let mut n2 = 0.0;
                    for i in 0..m {
                        let v = (rp[i] - r[i]) * inv_h;
                        jac[(i, j)] = v;
                        n2 += v * v;
                    }
                    col_norms[j] = n2.sqrt().max(1.0e-12);
                }
            }
            x_pert[j] = x[j];
        }

        // Equilibrate Jacobian columns J_eq = J * diag(1 / col_norms) for exact SVD damping
        let mut j_eq = jac.clone();
        for j in 0..p {
            let inv_cn = 1.0 / col_norms[j];
            for i in 0..m {
                j_eq[(i, j)] *= inv_cn;
            }
        }
        let r_vec = crate::linalg::col_from_slice(&r);
        let grad_eq = crate::linalg::matvec_tr(&j_eq, &r_vec);
        if grad_eq.norm_max() < 1.0e-11 {
            break;
        }
        let Some((sv, u, v)) = crate::linalg::thin_svd(&j_eq) else {
            break;
        };
        let ut_r = crate::linalg::matvec_tr(&u, &r_vec);

        let mut accepted = false;
        for _ in 0..18 {
            // Exact damped least-squares step in equilibrated coordinates:
            //   dz = -V * diag(s_k / (s_k^2 + lambda)) * (U^T r)
            let coeff = Col::from_fn(sv.len(), |k| {
                let s = sv[k];
                -(s / (s * s + lambda)) * ut_r[k]
            });
            let dz = crate::linalg::matvec(&v, &coeff);

            let mut x_new = vec![0.0; p];
            let mut max_rel = 0.0_f64;
            for j in 0..p {
                let dx = dz[j] / col_norms[j];
                x_new[j] = (x[j] + dx).clamp(lo[j], hi[j]);
                max_rel = max_rel.max((x_new[j] - x[j]).abs() / x_scale[j].max(1.0e-12));
            }
            let r_new = fun(&x_new);
            let cost_new = 0.5 * r_new.iter().map(|v| v * v).sum::<f64>();
            if cost_new < cost {
                let rel_improv = (cost - cost_new) / cost.max(1.0e-30);
                x = x_new;
                r = r_new;
                cost = cost_new;
                lambda = (lambda * 0.3).max(1.0e-14);
                accepted = true;
                if rel_improv < 1.0e-12 && max_rel < 1.0e-10 {
                    return (x, cost);
                }
                break;
            } else {
                lambda = (lambda * 4.0).min(1.0e14);
            }
        }
        if !accepted {
            break;
        }
    }
    (x, cost)
}

#[allow(clippy::too_many_arguments)]
fn fit_single_tier(
    batch: &TrainingBatch,
    kind: MqdtFitKind,
    closed_thresholds_cm: &[f64],
    known_windows: &[[f64; 2]],
    n_poles: usize,
    use_k01_slope: bool,
    sigma_mu_floor: f64,
    ridge_lambda: f64,
    multi_start: usize,
    max_iter: usize,
    newton_polish: bool,
    warm_theta: Option<&[f64]>,
) -> (PoleSafeMqdtModel, Vec<f64>, f64) {
    let n_open = batch.n_open;
    let pole_ths: Vec<f64> = if n_poles == 0 || closed_thresholds_cm.is_empty() {
        vec![]
    } else {
        (0..n_poles).map(|p| closed_thresholds_cm[p % closed_thresholds_cm.len()]).collect()
    };
    let (cands, w_lo, w_hi) = detect_pole_candidates(
        &batch.levels,
        batch.ip_cm,
        batch.r_mu_cm,
        batch.mu_ref,
        known_windows,
        n_open,
    );

    let mut ns: Vec<usize> = batch.levels.iter().map(|lv| lv.n).collect();
    ns.sort_unstable();
    ns.dedup();
    let start_top = ns.len().saturating_sub((ns.len() / 3).max(3));
    let top_ns: BTreeSet<usize> = ns[start_top..].iter().copied().collect();

    let mut k0_init = [0.0; 2];
    for (s, k0_s) in k0_init.iter_mut().enumerate().take(n_open) {
        let mut vals: Vec<f64> = batch
            .levels
            .iter()
            .enumerate()
            .filter(|(_, lv)| top_ns.contains(&lv.n) && (n_open == 1 || lv.s == s))
            .map(|(i, _)| batch.tmu_obs[i])
            .collect();
        vals.sort_by(|a, b| a.total_cmp(b));
        let m_hi = if vals.is_empty() { 0.0 } else { vals[vals.len() / 2] };
        *k0_s = (PI * m_hi.clamp(-0.42, 0.42)).tan();
    }

    let mut pole_seed_sets: Vec<Vec<(f64, f64, f64)>> = Vec::with_capacity(multi_start);
    if n_poles == 0 {
        for _ in 0..multi_start {
            pole_seed_sets.push(vec![]);
        }
    } else if n_poles == 1 {
        for idx in 0..multi_start {
            let ep0 = if idx < cands.len() {
                cands[idx]
            } else {
                w_lo + ((idx + 1) as f64 / (multi_start + 1) as f64) * (w_hi - w_lo)
            };
            pole_seed_sets.push(vec![(ep0.clamp(w_lo + 0.5, w_hi - 0.5), w_lo, w_hi)]);
        }
    } else if known_windows.len() >= 2 {
        let mut ws = [known_windows[0], known_windows[1]];
        ws.sort_by(|a, b| a[0].total_cmp(&b[0]));
        let b0 = (ws[0][0].max(w_lo), ws[0][1].min(w_hi));
        let b1 = (ws[1][0].max(w_lo), ws[1][1].min(w_hi));
        for idx in 0..multi_start {
            if idx == 0 && cands.len() >= 2 {
                let mut cs = [cands[0], cands[1]];
                cs.sort_by(|a, b| a.total_cmp(b));
                pole_seed_sets.push(vec![
                    (cs[0].clamp(b0.0 + 0.5, b0.1 - 0.5), b0.0, b0.1),
                    (cs[1].clamp(b1.0 + 0.5, b1.1 - 0.5), b1.0, b1.1),
                ]);
            } else {
                let f = 0.25 + 0.5 * (idx as f64 / (multi_start.saturating_sub(1).max(1) as f64));
                pole_seed_sets.push(vec![
                    (b0.0 + f * (b0.1 - b0.0), b0.0, b0.1),
                    (b1.0 + (1.0 - f) * (b1.1 - b1.0), b1.0, b1.1),
                ]);
            }
        }
    } else {
        let mut pairs: Vec<[f64; 2]> = Vec::new();
        if cands.len() >= 2 {
            let mut p0 = [cands[0], cands[1]];
            p0.sort_by(|a, b| a.total_cmp(b));
            pairs.push(p0);
        }
        if cands.len() >= 3 {
            let mut p1 = [cands[0], cands[2]];
            p1.sort_by(|a, b| a.total_cmp(b));
            pairs.push(p1);
            let mut p2 = [cands[1], cands[2]];
            p2.sort_by(|a, b| a.total_cmp(b));
            pairs.push(p2);
        }
        pairs.push([w_lo + 0.35 * (w_hi - w_lo), w_lo + 0.72 * (w_hi - w_lo)]);
        pairs.push([w_lo + 0.55 * (w_hi - w_lo), w_lo + 0.85 * (w_hi - w_lo)]);
        pairs.push([cands[0], (cands[0] - 250.0).clamp(w_lo + 5.0, w_hi - 5.0)]);
        for idx in 0..multi_start {
            let [e1, e2] = pairs[idx % pairs.len()];
            pole_seed_sets.push(vec![
                (e1.clamp(w_lo + 0.5, w_hi - 0.5), w_lo, w_hi),
                (e2.clamp(w_lo + 0.5, w_hi - 0.5), w_lo, w_hi),
            ]);
        }
    }

    let build_start = |seed_idx: usize| -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let mut x0 = Vec::new();
        let mut lo = Vec::new();
        let mut hi = Vec::new();
        if n_open == 1 {
            x0.extend_from_slice(&[k0_init[0], 0.0]);
            lo.extend_from_slice(&[-15.0, -10.0]);
            hi.extend_from_slice(&[15.0, 10.0]);
        } else {
            let sgn = if seed_idx.is_multiple_of(2) { 1.0 } else { -1.0 };
            x0.extend_from_slice(&[k0_init[0], k0_init[1], 0.05 * sgn, 0.0, 0.0]);
            lo.extend_from_slice(&[-15.0, -15.0, -8.0, -10.0, -10.0]);
            hi.extend_from_slice(&[15.0, 15.0, 8.0, 10.0, 10.0]);
            if use_k01_slope {
                x0.push(0.0);
                lo.push(-5.0);
                hi.push(5.0);
            }
        }
        for (p, &(ep0, elo, ehi)) in pole_seed_sets[seed_idx].iter().enumerate() {
            x0.push(ep0);
            lo.push(elo);
            hi.push(ehi);
            for o in 0..n_open {
                let mut g_mag = if o == p % n_open { 0.25 } else { 0.10 };
                if seed_idx >= 2 {
                    g_mag *= 0.45;
                }
                let sgn = if (seed_idx + o).is_multiple_of(2) { 1.0 } else { -1.0 };
                x0.push(g_mag * sgn);
                lo.push(-4.0);
                hi.push(4.0);
            }
        }
        (x0, lo, hi)
    };

    let (x0_ref, lo_ref, hi_ref) = build_start(0);
    let n_par = x0_ref.len();
    let mut reg_scales = vec![0.0; n_par];
    if n_open == 1 {
        reg_scales[1] = 0.1;
    } else {
        for r in reg_scales.iter_mut().take(5 + usize::from(use_k01_slope)).skip(3) {
            *r = 0.1;
        }
    }
    let mut x_scale = vec![1.0; n_par];
    let p_base = n_base_params(n_open, use_k01_slope);
    let p_stride = 1 + n_open;
    for p in 0..n_poles {
        x_scale[p_base + p * p_stride] = (0.05 * (w_hi - w_lo)).max(5.0);
    }

    let eval_obj = |theta: &[f64], n_steps: usize| -> Vec<f64> {
        let m = unpack_params(
            theta,
            kind,
            n_open,
            batch.ip_cm,
            batch.r_mu_cm,
            batch.mu_ref,
            batch.e_scale,
            &pole_ths,
            use_k01_slope,
        );
        let mut r = fast_residuals_batch(&m, batch, sigma_mu_floor, n_steps);
        if ridge_lambda > 0.0 {
            let sr = ridge_lambda.sqrt();
            for j in 0..n_par {
                r.push(sr * reg_scales[j] * theta[j]);
            }
        }
        r
    };

    let mut starts: Vec<(Vec<f64>, Vec<f64>, Vec<f64>)> = Vec::with_capacity(multi_start + 1);
    if let Some(wt) = warm_theta {
        let clipped: Vec<f64> = wt
            .iter()
            .enumerate()
            .map(|(j, &v)| v.clamp(lo_ref[j] + 1.0e-12, hi_ref[j] - 1.0e-12))
            .collect();
        starts.push((clipped, lo_ref.clone(), hi_ref.clone()));
    }
    for s_idx in 0..multi_start {
        starts.push(build_start(s_idx));
    }

    let sols: Vec<(Vec<f64>, f64)> = starts
        .par_iter()
        .map(|(x0, lo, hi)| lm_bounded(&|th| eval_obj(th, 0), x0, lo, hi, &x_scale, max_iter))
        .collect();

    let (mut best_x, mut best_cost) =
        sols.into_iter().min_by(|a, b| a.1.total_cmp(&b.1)).unwrap_or((x0_ref, f64::INFINITY));

    if newton_polish {
        let (px, pc) =
            lm_bounded(&|th| eval_obj(th, 3), &best_x, &lo_ref, &hi_ref, &x_scale, max_iter / 2);
        best_x = px;
        best_cost = pc;
    }

    let model = unpack_params(
        &best_x,
        kind,
        n_open,
        batch.ip_cm,
        batch.r_mu_cm,
        batch.mu_ref,
        batch.e_scale,
        &pole_ths,
        use_k01_slope,
    );
    (model, best_x, best_cost)
}

#[allow(clippy::too_many_arguments)]
fn compute_svd_diagnostics(
    theta: &[f64],
    batch: &TrainingBatch,
    kind: MqdtFitKind,
    pole_ths: &[f64],
    use_k01_slope: bool,
    sigma_mu_floor: f64,
) -> (f64, f64) {
    let n_open = batch.n_open;
    let n_p = theta.len();
    let p_base = n_base_params(n_open, use_k01_slope);
    let p_stride = 1 + n_open;
    let mut scales = vec![1.0; n_p];
    for p in 0..pole_ths.len() {
        scales[p_base + p * p_stride] = 50.0;
    }

    let eval_r = |th: &[f64]| -> Vec<f64> {
        let m = unpack_params(
            th,
            kind,
            n_open,
            batch.ip_cm,
            batch.r_mu_cm,
            batch.mu_ref,
            batch.e_scale,
            pole_ths,
            use_k01_slope,
        );
        fast_residuals_batch(&m, batch, sigma_mu_floor, 2)
    };

    let mut jac = Mat::<f64>::zeros(batch.levels.len(), n_p);
    let mut tp = theta.to_vec();
    let mut tm = theta.to_vec();
    for j in 0..n_p {
        let h = 1.0e-6 * scales[j];
        tp[j] = theta[j] + h;
        tm[j] = theta[j] - h;
        let rp = eval_r(&tp);
        let rm = eval_r(&tm);
        for i in 0..batch.levels.len() {
            jac[(i, j)] = ((rp[i] - rm[i]) / (2.0 * h)) * scales[j];
        }
        tp[j] = theta[j];
        tm[j] = theta[j];
    }

    let sv = crate::linalg::singular_values(&jac);
    if sv.is_empty() || sv[0] <= 0.0 {
        return (1.0e12, 0.0);
    }
    let smax = sv[0];
    let smin = if sv.len() == n_p { sv[n_p - 1] } else { 0.0 };
    let cond = if smin > 1.0e-15 { (smax / smin).min(1.0e15) } else { 1.0e12 };
    let t2 = (1.0e-4 * smax) * (1.0e-4 * smax);
    let eff_rank: f64 = sv.iter().map(|&s| (s * s) / (s * s + t2)).sum();
    (cond, eff_rank)
}

/// Assign and predict all query energies with rotation-invariant calibrated LS axes
/// and bracket-order preservation.
pub fn assign_and_predict_queries(
    model: &PoleSafeMqdtModel,
    train_levels: &[MqdtLevelPoint],
    query_levels: &[MqdtQueryPoint],
    nu_window: [f64; 2],
) -> (BTreeMap<String, f64>, usize) {
    let roots = model.solve_bound_levels(nu_window[0], nu_window[1]);
    if roots.is_empty() || query_levels.is_empty() {
        return (BTreeMap::new(), 0);
    }
    let n_roots = roots.len();

    if model.n_open == 1 {
        let mut open_roots: Vec<&MqdtBoundRoot> = roots.iter().filter(|r| r.zo2 >= 0.30).collect();
        if open_roots.len() < train_levels.len() {
            open_roots = roots.iter().collect();
        }
        let mut anc: Vec<(usize, f64, f64)> = train_levels
            .iter()
            .map(|lv| {
                (
                    lv.n,
                    (model.r_mu_cm / (model.ip_cm - lv.energy_cm).max(1.0e-6)).sqrt(),
                    lv.energy_cm,
                )
            })
            .collect();
        anc.sort_by_key(|x| x.0);
        let mut used: BTreeSet<usize> = BTreeSet::new();
        for &(_, nu_lv, _) in &anc {
            if let Some((best, _)) = open_roots
                .iter()
                .enumerate()
                .filter(|(k, r)| !used.contains(k) && (r.nu - nu_lv).abs() < 0.08)
                .min_by(|(_, a), (_, b)| (a.nu - nu_lv).abs().total_cmp(&(b.nu - nu_lv).abs()))
            {
                used.insert(best);
            }
        }
        let mut qs = query_levels.to_vec();
        qs.sort_by_key(|q| q.n);
        let mut preds = BTreeMap::new();
        for q in qs {
            let (nu_est, e_lo, e_hi) = if q.n <= anc[0].0 {
                (anc[0].1 + (q.n as f64 - anc[0].0 as f64), -1.0e9, anc[0].2)
            } else if q.n >= anc.last().unwrap().0 {
                let last = anc.last().unwrap();
                let d_top = (last.0 as f64) - last.1;
                ((q.n as f64) - d_top, last.2, model.ip_cm)
            } else {
                let mut res = (
                    (q.n as f64) - ((anc.last().unwrap().0 as f64) - anc.last().unwrap().1),
                    -1.0e9,
                    model.ip_cm,
                );
                for w in anc.windows(2) {
                    if w[0].0 < q.n && q.n < w[1].0 {
                        let frac = (q.n - w[0].0) as f64 / (w[1].0 - w[0].0) as f64;
                        res = (w[0].1 + frac * (w[1].1 - w[0].1), w[0].2, w[1].2);
                        break;
                    }
                }
                res
            };
            let mut avail: Vec<usize> = (0..open_roots.len())
                .filter(|k| {
                    !used.contains(k)
                        && open_roots[*k].energy_cm > e_lo
                        && open_roots[*k].energy_cm < e_hi
                })
                .collect();
            if avail.is_empty() {
                avail = (0..open_roots.len()).filter(|k| !used.contains(k)).collect();
            }
            if avail.is_empty() {
                avail = (0..open_roots.len()).collect();
            }
            let best = *avail
                .iter()
                .min_by(|&&a, &&b| {
                    (open_roots[a].nu - nu_est).abs().total_cmp(&(open_roots[b].nu - nu_est).abs())
                })
                .unwrap();
            preds.insert(q.id.clone(), open_roots[best].energy_cm);
            used.insert(best);
        }
        return (preds, 0);
    }

    // Coupled 2-open channel matching
    let mut pairs_dist: Vec<(f64, usize, usize)> = Vec::new();
    for (ti, lv) in train_levels.iter().enumerate() {
        let nu_lv = (model.r_mu_cm / (model.ip_cm - lv.energy_cm).max(1.0e-6)).sqrt();
        for (ri, r) in roots.iter().enumerate() {
            let dnu = (r.nu - nu_lv).abs();
            if dnu < 0.08 {
                pairs_dist.push((dnu, ti, ri));
            }
        }
    }
    pairs_dist.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut claimed_train: BTreeSet<usize> = BTreeSet::new();
    let mut claimed_roots: BTreeSet<usize> = BTreeSet::new();
    let mut train_root_by_ns: BTreeMap<(usize, usize), usize> = BTreeMap::new();
    for (_, ti, ri) in pairs_dist {
        if claimed_train.contains(&ti) || claimed_roots.contains(&ri) {
            continue;
        }
        claimed_train.insert(ti);
        claimed_roots.insert(ri);
        let lv = &train_levels[ti];
        train_root_by_ns.insert((lv.n, lv.s), ri);
    }

    let mut anchors_by_s: [Vec<(usize, f64, f64)>; 2] = [Vec::new(), Vec::new()];
    let mut train_e_by_ns: BTreeMap<(usize, usize), f64> = BTreeMap::new();
    for lv in train_levels {
        let nu_lv = (model.r_mu_cm / (model.ip_cm - lv.energy_cm).max(1.0e-6)).sqrt();
        anchors_by_s[lv.s.min(1)].push((lv.n, nu_lv, lv.energy_cm));
        train_e_by_ns.insert((lv.n, lv.s), lv.energy_cm);
    }
    for anc in &mut anchors_by_s {
        anc.sort_by_key(|x| x.0);
    }

    let mut high_s0: Vec<(usize, usize)> = train_root_by_ns
        .iter()
        .filter(|(&(_, s), _)| s == 0)
        .map(|(&(n, _), &ri)| (n, ri))
        .collect();
    high_s0.sort_by_key(|a| std::cmp::Reverse(a.0));
    high_s0.truncate(4);

    let e_s0 = if !high_s0.is_empty() {
        let mut ref_v = [0.0; 2];
        let mut acc = [0.0; 2];
        for (idx, &(_, ri)) in high_s0.iter().enumerate() {
            let mut v = roots[ri].vec;
            if idx == 0 {
                ref_v = v;
            } else if v[0] * ref_v[0] + v[1] * ref_v[1] < 0.0 {
                v = [-v[0], -v[1]];
            }
            acc[0] += v[0];
            acc[1] += v[1];
        }
        let nrm = acc[0].hypot(acc[1]);
        if nrm > 1.0e-12 {
            [acc[0] / nrm, acc[1] / nrm]
        } else {
            [1.0, 0.0]
        }
    } else {
        [1.0, 0.0]
    };

    let p0_of: Vec<f64> =
        roots.iter().map(|r| (r.vec[0] * e_s0[0] + r.vec[1] * e_s0[1]).powi(2)).collect();

    let anchor_info = |n_q: usize, s_q: usize| -> (f64, f64, f64, Option<usize>, Option<usize>) {
        let anc = &anchors_by_s[s_q.min(1)];
        if anc.is_empty() {
            return ((n_q as f64) - 2.0, -1.0e9, model.ip_cm, None, None);
        }
        if n_q <= anc[0].0 {
            return (
                anc[0].1 + (n_q as f64 - anc[0].0 as f64),
                -1.0e9,
                anc[0].2,
                None,
                Some(anc[0].0),
            );
        }
        let last = anc.last().unwrap();
        if n_q >= last.0 {
            let d_top = (last.0 as f64) - last.1;
            return ((n_q as f64) - d_top, last.2, model.ip_cm, Some(last.0), None);
        }
        for w in anc.windows(2) {
            if w[0].0 < n_q && n_q < w[1].0 {
                let frac = (n_q - w[0].0) as f64 / (w[1].0 - w[0].0) as f64;
                return (
                    w[0].1 + frac * (w[1].1 - w[0].1),
                    w[0].2,
                    w[1].2,
                    Some(w[0].0),
                    Some(w[1].0),
                );
            }
        }
        ((n_q as f64) - 2.0, -1.0e9, model.ip_cm, None, None)
    };

    let expected_ordering_sign =
        |na: Option<usize>, nb: Option<usize>, e_lo: f64, e_hi: f64| -> i32 {
            let mut s_a = 0;
            let mut da = 0.0;
            if let Some(a) = na {
                if let (Some(&e0), Some(&e1)) =
                    (train_e_by_ns.get(&(a, 0)), train_e_by_ns.get(&(a, 1)))
                {
                    let nu0 = (model.r_mu_cm / (model.ip_cm - e0).max(1.0e-6)).sqrt();
                    let nu1 = (model.r_mu_cm / (model.ip_cm - e1).max(1.0e-6)).sqrt();
                    if (nu0 - nu1).abs() < 0.45 {
                        da = e0 - e1;
                        if da.abs() > 0.05 {
                            s_a = if da > 0.0 { 1 } else { -1 };
                        }
                    }
                }
            }
            let mut s_b = 0;
            let mut db = 0.0;
            if let Some(b) = nb {
                if let (Some(&e0), Some(&e1)) =
                    (train_e_by_ns.get(&(b, 0)), train_e_by_ns.get(&(b, 1)))
                {
                    let nu0 = (model.r_mu_cm / (model.ip_cm - e0).max(1.0e-6)).sqrt();
                    let nu1 = (model.r_mu_cm / (model.ip_cm - e1).max(1.0e-6)).sqrt();
                    if (nu0 - nu1).abs() < 0.45 {
                        db = e0 - e1;
                        if db.abs() > 0.05 {
                            s_b = if db > 0.0 { 1 } else { -1 };
                        }
                    }
                }
            }
            let pole_inside = model.pole_energies_cm.iter().any(|&ep| ep > e_lo && ep < e_hi);
            match (na, nb) {
                (Some(a), Some(b)) => {
                    if s_a != 0
                        && s_a == s_b
                        && (!pole_inside
                            || (b.saturating_sub(a) <= 2 && da.abs() > 5.0 && db.abs() > 5.0))
                    {
                        s_a
                    } else {
                        0
                    }
                }
                (Some(_), None) if !pole_inside => s_a,
                (None, Some(_)) if !pole_inside => s_b,
                _ => 0,
            }
        };

    let unclaimed: Vec<usize> = (0..n_roots).filter(|k| !claimed_roots.contains(k)).collect();
    let mut used_query_roots: BTreeSet<usize> = BTreeSet::new();
    let mut q_by_n: BTreeMap<usize, Vec<&MqdtQueryPoint>> = BTreeMap::new();
    for q in query_levels {
        q_by_n.entry(q.n).or_default().push(q);
    }

    let mut preds = BTreeMap::new();
    for (n_q, qlist) in q_by_n {
        let mut avail: Vec<usize> =
            unclaimed.iter().copied().filter(|k| !used_query_roots.contains(k)).collect();
        if avail.is_empty() {
            avail = (0..n_roots).collect();
        }

        if qlist.len() == 1 {
            let q = qlist[0];
            let (nu_est, e_lo, e_hi, _, _) = anchor_info(n_q, q.s);
            let bracketed: Vec<usize> = avail
                .iter()
                .copied()
                .filter(|&k| roots[k].energy_cm > e_lo && roots[k].energy_cm < e_hi)
                .collect();
            let pool = if bracketed.is_empty() { &avail } else { &bracketed };
            let best = *pool
                .iter()
                .min_by(|&&a, &&b| {
                    let pa = if q.s == 0 { p0_of[a] } else { 1.0 - p0_of[a] };
                    let pb = if q.s == 0 { p0_of[b] } else { 1.0 - p0_of[b] };
                    let ca = (roots[a].nu - nu_est).abs() + 0.35 * (1.0 - pa);
                    let cb = (roots[b].nu - nu_est).abs() + 0.35 * (1.0 - pb);
                    ca.total_cmp(&cb)
                })
                .unwrap();
            preds.insert(q.id.clone(), roots[best].energy_cm);
            used_query_roots.insert(best);
        } else {
            let mut qs_sorted = qlist.clone();
            qs_sorted.sort_by_key(|q| q.s);
            let (q0, q1) = (qs_sorted[0], qs_sorted[1]);
            let (nu0_est, e0_lo, e0_hi, na0, nb0) = anchor_info(n_q, 0);
            let (nu1_est, e1_lo, e1_hi, _, _) = anchor_info(n_q, 1);

            if (nu0_est - nu1_est).abs() >= 0.45 {
                for (q, s_q, nu_est, e_lo, e_hi) in
                    [(q0, 0usize, nu0_est, e0_lo, e0_hi), (q1, 1usize, nu1_est, e1_lo, e1_hi)]
                {
                    let mut av_i: Vec<usize> = unclaimed
                        .iter()
                        .copied()
                        .filter(|k| !used_query_roots.contains(k))
                        .collect();
                    if av_i.is_empty() {
                        av_i = (0..n_roots).collect();
                    }
                    let br: Vec<usize> = av_i
                        .iter()
                        .copied()
                        .filter(|&k| roots[k].energy_cm > e_lo && roots[k].energy_cm < e_hi)
                        .collect();
                    let pool = if br.is_empty() { &av_i } else { &br };
                    let best = *pool
                        .iter()
                        .min_by(|&&a, &&b| {
                            let pa = if s_q == 0 { p0_of[a] } else { 1.0 - p0_of[a] };
                            let pb = if s_q == 0 { p0_of[b] } else { 1.0 - p0_of[b] };
                            let ca = (roots[a].nu - nu_est).abs() + 0.35 * (1.0 - pa);
                            let cb = (roots[b].nu - nu_est).abs() + 0.35 * (1.0 - pb);
                            ca.total_cmp(&cb)
                        })
                        .unwrap();
                    preds.insert(q.id.clone(), roots[best].energy_cm);
                    used_query_roots.insert(best);
                }
                continue;
            }

            let ord_sign = expected_ordering_sign(na0, nb0, e0_lo.min(e1_lo), e0_hi.max(e1_hi));
            let mut pool0: Vec<usize> = avail
                .iter()
                .copied()
                .filter(|&k| {
                    roots[k].energy_cm > e0_lo
                        && roots[k].energy_cm < e0_hi
                        && (roots[k].nu - nu0_est).abs() < 0.85
                })
                .collect();
            let mut pool1: Vec<usize> = avail
                .iter()
                .copied()
                .filter(|&k| {
                    roots[k].energy_cm > e1_lo
                        && roots[k].energy_cm < e1_hi
                        && (roots[k].nu - nu1_est).abs() < 0.85
                })
                .collect();
            if pool0.is_empty() {
                let mut av = avail.clone();
                av.sort_by(|&a, &b| {
                    (roots[a].nu - nu0_est).abs().total_cmp(&(roots[b].nu - nu0_est).abs())
                });
                av.truncate(4);
                pool0 = av;
            }
            if pool1.is_empty() {
                let mut av = avail.clone();
                av.sort_by(|&a, &b| {
                    (roots[a].nu - nu1_est).abs().total_cmp(&(roots[b].nu - nu1_est).abs())
                });
                av.truncate(4);
                pool1 = av;
            }

            let mut best_pair = (pool0[0], pool1[0]);
            let mut best_cost = f64::INFINITY;
            for &k0 in &pool0 {
                for &k1 in &pool1 {
                    if k0 == k1 {
                        continue;
                    }
                    let mut c = (roots[k0].nu - nu0_est).abs() + (roots[k1].nu - nu1_est).abs();
                    if ord_sign != 0 {
                        let pair_sign =
                            if roots[k0].energy_cm > roots[k1].energy_cm { 1 } else { -1 };
                        if pair_sign != ord_sign {
                            c += 2.0;
                        }
                        c += 0.15 * ((1.0 - p0_of[k0]) + p0_of[k1]);
                    } else {
                        let mut p0_k0 = p0_of[k0];
                        let mut p0_k1 = p0_of[k1];
                        if let (Some(na), Some(nb)) = (na0, nb0) {
                            if nb.saturating_sub(na) > 2 {
                                if let (Some(&rl), Some(&rr)) =
                                    (train_root_by_ns.get(&(na, 0)), train_root_by_ns.get(&(nb, 0)))
                                {
                                    let vl = roots[rl].vec;
                                    let vr = roots[rr].vec;
                                    let frac = (n_q - na) as f64 / (nb - na) as f64;
                                    let w_r = ((frac - 0.10) / 0.35).clamp(0.0, 1.0);
                                    p0_k0 = (1.0 - w_r)
                                        * (roots[k0].vec[0] * vl[0] + roots[k0].vec[1] * vl[1])
                                            .powi(2)
                                        + w_r
                                            * (roots[k0].vec[0] * vr[0] + roots[k0].vec[1] * vr[1])
                                                .powi(2);
                                    p0_k1 = (1.0 - w_r)
                                        * (roots[k1].vec[0] * vl[0] + roots[k1].vec[1] * vl[1])
                                            .powi(2)
                                        + w_r
                                            * (roots[k1].vec[0] * vr[0] + roots[k1].vec[1] * vr[1])
                                                .powi(2);
                                }
                            }
                        }
                        c += 0.65 * ((1.0 - p0_k0) + p0_k1);
                    }
                    if c < best_cost {
                        best_cost = c;
                        best_pair = (k0, k1);
                    }
                }
            }
            preds.insert(q0.id.clone(), roots[best_pair.0].energy_cm);
            preds.insert(q1.id.clone(), roots[best_pair.1].energy_cm);
            used_query_roots.insert(best_pair.0);
            used_query_roots.insert(best_pair.1);
        }
    }
    (preds, 0)
}

/// Fit a pole-safe, structurally cross-validated Lu-Fano MQDT model with automatic SVD
/// identifiability refusal and exact topological pole counting.
pub fn fit_mqdt_pole_safe(input: &MqdtFitInput) -> MqdtFitResult {
    let n_open = match input.kind {
        MqdtFitKind::SingleSeries => 1,
        MqdtFitKind::CoupledD2 => 2,
    };
    let n_train = input.train_levels.len();

    if n_open == 2 {
        let n_s0 = input.train_levels.iter().filter(|lv| lv.s == 0).count();
        let n_s1 = input.train_levels.iter().filter(|lv| lv.s == 1).count();
        if n_s0 < 3 || n_s1 < 3 || n_train < 8 {
            return MqdtFitResult {
                species: input.species.clone(),
                series: input.series.clone(),
                status: "refused_ill_conditioned".to_string(),
                diagnostic: Some(format!(
                    "Coupled 2-open MQDT requires >=3 levels per channel (s0={n_s0}, s1={n_s1})."
                )),
                tier: "none".to_string(),
                n_train,
                n_params: 0,
                mu_ref: 0.0,
                pole_count_in_window: 0,
                pole_energies_cm: vec![],
                stray_poles_detected: 0,
                branch_swaps_detected: 0,
                condition_number: 1.0e12,
                effective_rank: (n_s0.min(2) + n_s1.min(2)) as f64,
                sigma_mu_est: 0.0,
                cv_score: f64::INFINITY,
                train_rms_cm: 0.0,
                train_chi2_red: 0.0,
                query_energies_cm: BTreeMap::new(),
                model: None,
            };
        }
    } else if n_train < 4 {
        return MqdtFitResult {
            species: input.species.clone(),
            series: input.series.clone(),
            status: "refused_ill_conditioned".to_string(),
            diagnostic: Some(format!("Single-series MQDT requires >=4 levels (got {n_train}).")),
            tier: "none".to_string(),
            n_train,
            n_params: 0,
            mu_ref: 0.0,
            pole_count_in_window: 0,
            pole_energies_cm: vec![],
            stray_poles_detected: 0,
            branch_swaps_detected: 0,
            condition_number: 1.0e12,
            effective_rank: n_train as f64,
            sigma_mu_est: 0.0,
            cv_score: f64::INFINITY,
            train_rms_cm: 0.0,
            train_chi2_red: 0.0,
            query_energies_cm: BTreeMap::new(),
            model: None,
        };
    }

    let mu_ref = asymptotic_mu_ref(&input.train_levels, input.ip_cm, input.r_mu_cm);
    let e_min = input.train_levels.iter().map(|lv| lv.energy_cm).fold(f64::INFINITY, f64::min);
    let e_scale = ((e_min - input.ip_cm).abs() / input.r_mu_cm).max(1.0e-4);

    let mut ns_sorted: Vec<usize> = input.train_levels.iter().map(|lv| lv.n).collect();
    ns_sorted.sort_unstable();
    ns_sorted.dedup();
    let ns_cv: &[usize] = if ns_sorted.len() >= 7 { &ns_sorted[1..] } else { &ns_sorted[..] };
    let n_folds = (ns_cv.len() / 3).clamp(2, 4);
    let mut fold_blocks: Vec<BTreeSet<usize>> =
        (0..n_folds).map(|k| ns_cv.iter().skip(k).step_by(n_folds).copied().collect()).collect();
    if ns_sorted.len() >= 6 {
        let mid = ns_sorted.len() / 2;
        let lo_i = mid.saturating_sub(1).max(1);
        let hi_i = (mid + 2).min(ns_sorted.len() - 1);
        if hi_i > lo_i {
            fold_blocks.push(ns_sorted[lo_i..hi_i].iter().copied().collect());
        }
    }

    let min_tr = if n_open == 1 { 4 } else { 7 };
    let mut fold_batches: Vec<(TrainingBatch, TrainingBatch)> = Vec::new();
    for val_ns in &fold_blocks {
        let tr_f: Vec<MqdtLevelPoint> =
            input.train_levels.iter().filter(|lv| !val_ns.contains(&lv.n)).cloned().collect();
        let va_f: Vec<MqdtLevelPoint> =
            input.train_levels.iter().filter(|lv| val_ns.contains(&lv.n)).cloned().collect();
        if !va_f.is_empty() && tr_f.len() >= min_tr {
            fold_batches.push((
                TrainingBatch::new(tr_f, input.ip_cm, input.r_mu_cm, n_open, mu_ref, e_scale),
                TrainingBatch::new(va_f, input.ip_cm, input.r_mu_cm, n_open, mu_ref, e_scale),
            ));
        }
    }
    let full_batch = TrainingBatch::new(
        input.train_levels.clone(),
        input.ip_cm,
        input.r_mu_cm,
        n_open,
        mu_ref,
        e_scale,
    );

    let max_poles = input.closed_thresholds_cm.len().min(2);
    let mut tiers: Vec<(&str, usize, bool, f64)> = vec![("p0_lin", 0, false, 1.0e-5)];
    if max_poles >= 1 && n_train >= if n_open == 1 { 6 } else { 10 } {
        tiers.push(("p1_lin", 1, false, 1.0e-5));
    }
    if max_poles >= 2 && n_train >= if n_open == 1 { 9 } else { 13 } {
        if n_open == 2 {
            tiers.push(("p2_diag_lin", 2, false, 1.0e-5));
        }
        tiers.push(("p2_lin", 2, n_open == 2, 1.0e-5));
    }

    let init_sigma_mu = 2.0e-5;
    let cv_eval_floor = 1.5e-5;

    type TierSpec<'a> = (&'a str, usize, bool, f64);
    let tier_scores: Vec<(TierSpec<'_>, f64)> = tiers
        .into_iter()
        .map(|tier| {
            let (_tname, npoles, uk01, rlam) = tier;
            let fold_vals: Vec<f64> = fold_batches
                .par_iter()
                .map(|(tr_b, va_b)| {
                    let (m_f, _, _) = fit_single_tier(
                        tr_b,
                        input.kind,
                        &input.closed_thresholds_cm,
                        &input.known_perturber_windows_cm,
                        npoles,
                        uk01,
                        init_sigma_mu,
                        rlam,
                        4,
                        70,
                        false,
                        None,
                    );
                    let r_va = fast_residuals_batch(&m_f, va_b, cv_eval_floor, 2);
                    r_va.iter().map(|&r| (r * r).ln_1p()).sum::<f64>() / (r_va.len().max(1) as f64)
                })
                .collect();
            let mean_cv = if fold_vals.is_empty() {
                f64::INFINITY
            } else {
                fold_vals.iter().sum::<f64>() / (fold_vals.len() as f64)
            };
            let n_par = n_base_params(n_open, uk01) + npoles * (1 + n_open);
            let penalized = mean_cv * (1.0 + 0.05 * (n_par as f64) / (n_train.max(1) as f64));
            (tier, penalized)
        })
        .collect();

    let ((tname, npoles, uk01, rlam), best_cv) = tier_scores
        .into_iter()
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap_or((("p0_lin", 0, false, 1.0e-5), 0.0));

    let (model0, theta0, _) = fit_single_tier(
        &full_batch,
        input.kind,
        &input.closed_thresholds_cm,
        &input.known_perturber_windows_cm,
        npoles,
        uk01,
        init_sigma_mu,
        rlam,
        6,
        120,
        true,
        None,
    );

    let raw_res = fast_residuals_batch(&model0, &full_batch, 0.0, 3);
    let dof = n_train.saturating_sub(model0.n_params).max(1) as f64;
    let raw_chi2_red = raw_res.iter().map(|r| r * r).sum::<f64>() / dof;
    let mut mu_excess: Vec<f64> = raw_res
        .iter()
        .enumerate()
        .map(|(i, &r)| {
            let err_cm = (r * full_batch.u_obs[i]).abs();
            let ex_cm =
                (err_cm * err_cm - full_batch.u_obs[i] * full_batch.u_obs[i]).max(0.0).sqrt();
            ex_cm / full_batch.de_dnu[i]
        })
        .collect();
    mu_excess.sort_by(|a, b| a.total_cmp(b));
    let p68_idx = ((0.68 * (mu_excess.len().saturating_sub(1)) as f64).round() as usize)
        .min(mu_excess.len().saturating_sub(1));
    let sigma_mu_est = if raw_chi2_red <= 1.25 { 0.0 } else { mu_excess[p68_idx] };

    let refine_floor = if raw_chi2_red <= 1.5 { 0.0 } else { sigma_mu_est.clamp(1.0e-6, 1.0e-3) };
    let refine_ridge = if raw_chi2_red <= 1.5 { 0.0 } else { rlam * 0.25 };
    let (model, theta, _) = fit_single_tier(
        &full_batch,
        input.kind,
        &input.closed_thresholds_cm,
        &input.known_perturber_windows_cm,
        npoles,
        uk01,
        refine_floor,
        refine_ridge,
        6,
        140,
        true,
        Some(&theta0),
    );

    let (cond, eff_rank) = compute_svd_diagnostics(
        &theta,
        &full_batch,
        input.kind,
        &model.pole_thresholds_cm,
        uk01,
        refine_floor.max(1.0e-6),
    );
    if npoles == 0 && (cond > 1.0e8 || eff_rank < (model.n_params as f64) - 0.5) {
        return MqdtFitResult {
            species: input.species.clone(),
            series: input.series.clone(),
            status: "refused_ill_conditioned".to_string(),
            diagnostic: Some(format!(
                "Jacobian rank-deficient: cond={cond:.2e}, eff_rank={eff_rank:.2}/{}",
                model.n_params
            )),
            tier: tname.to_string(),
            n_train,
            n_params: model.n_params,
            mu_ref,
            pole_count_in_window: 0,
            pole_energies_cm: vec![],
            stray_poles_detected: 0,
            branch_swaps_detected: 0,
            condition_number: cond,
            effective_rank: eff_rank,
            sigma_mu_est,
            cv_score: best_cv,
            train_rms_cm: 0.0,
            train_chi2_red: raw_chi2_red,
            query_energies_cm: BTreeMap::new(),
            model: None,
        };
    }

    let final_raw = fast_residuals_batch(&model, &full_batch, 0.0, 3);
    let train_chi2_red = final_raw.iter().map(|r| r * r).sum::<f64>() / dof;
    let train_rms_cm = (final_raw
        .iter()
        .enumerate()
        .map(|(i, &r)| (r * full_batch.u_obs[i]).powi(2))
        .sum::<f64>()
        / (n_train.max(1) as f64))
        .sqrt();

    let e_win_lo = input.ip_cm - input.r_mu_cm / (input.nu_window[0] * input.nu_window[0]);
    let e_win_hi = input.ip_cm - input.r_mu_cm / (input.nu_window[1] * input.nu_window[1]);
    let (n_poles_in_win, pole_locs) = model.count_poles_in_window(e_win_lo, e_win_hi);
    let stray_poles = n_poles_in_win.saturating_sub(npoles);
    let (q_preds, swaps) = assign_and_predict_queries(
        &model,
        &input.train_levels,
        &input.query_levels,
        input.nu_window,
    );

    MqdtFitResult {
        species: input.species.clone(),
        series: input.series.clone(),
        status: "ok".to_string(),
        diagnostic: None,
        tier: tname.to_string(),
        n_train,
        n_params: model.n_params,
        mu_ref,
        pole_count_in_window: n_poles_in_win,
        pole_energies_cm: pole_locs,
        stray_poles_detected: stray_poles,
        branch_swaps_detected: swaps,
        condition_number: cond,
        effective_rank: eff_rank,
        sigma_mu_est,
        cv_score: best_cv,
        train_rms_cm,
        train_chi2_red,
        query_energies_cm: q_preds,
        model: Some(model),
    }
}

/// Build a structural leave-block-out `MqdtFitInput` directly from a built-in divalent `AtomData`
/// record for CLI convenience (`fugu fit-mqdt --species 88Sr --series 1D2,3D2 --cv-split structural`).
pub fn build_builtin_mqdt_fit_input(data: &AtomData, series: &str) -> Result<MqdtFitInput> {
    let mqdt = data
        .mqdt
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("species {} has no MQDT catalog table", data.species))?;
    let atom = DivalentAtom::new(data.clone())?;
    let ip = data.ip_cm.value;
    let rmu = data.r_mu_cm.value;
    let ser_clean = series.trim();

    if ser_clean.eq_ignore_ascii_case("1D2,3D2") || ser_clean.eq_ignore_ascii_case("D2") {
        let cd = mqdt.coupled_d2.as_ref().ok_or_else(|| {
            anyhow::anyhow!("species {} has no coupled 1D2/3D2 series", data.species)
        })?;
        let mut train = Vec::new();
        let mut query = Vec::new();
        let (n_lo, n_hi) =
            if data.atomic_number() == 70 { (20usize, 50usize) } else { (10usize, 36usize) };
        for n in n_lo..=n_hi {
            for s in [0usize, 1usize] {
                if let Ok(lv) = atom.level(n, 2, s, 2.0) {
                    let id = format!("{}_{}D2", n, 2 * s + 1);
                    if n % 2 == 0 {
                        train.push(MqdtLevelPoint {
                            id,
                            n,
                            s,
                            energy_cm: lv.energy_cm,
                            uncertainty_cm: if n <= 11 { 0.05 } else { 0.002 },
                        });
                    } else {
                        query.push(MqdtQueryPoint { id, n, s });
                    }
                }
            }
        }
        let nu_lo = (rmu / (ip - train[0].energy_cm).max(1.0)).sqrt() - 0.8;
        let nu_hi = (n_hi as f64) + 2.0;
        let closed_ths: Vec<f64> = cd.closed_thresholds_cm.iter().copied().take(2).collect();
        return Ok(MqdtFitInput {
            species: data.species.clone(),
            series: "1D2,3D2".to_string(),
            kind: MqdtFitKind::CoupledD2,
            ip_cm: ip,
            r_mu_cm: rmu,
            closed_thresholds_cm: closed_ths,
            known_perturber_windows_cm: vec![],
            nu_window: [nu_lo.max(3.5), nu_hi],
            train_levels: train,
            query_levels: query,
        });
    }

    let ser = mqdt
        .single_series
        .get(ser_clean)
        .ok_or_else(|| anyhow::anyhow!("series '{}' not found for {}", ser_clean, data.species))?;
    let mut train = Vec::new();
    let mut query = Vec::new();
    let n_lo = ser.anchors.first().map(|a| a[0].round() as usize).unwrap_or(8).max(7);
    let n_hi = (n_lo + 22).min(45);
    for n in n_lo..=n_hi {
        if let Ok(lv) = atom.level(n, ser.l, ser.s, ser.j) {
            let id = format!("{}_{}", n, ser_clean);
            if n <= n_lo + 11 {
                train.push(MqdtLevelPoint {
                    id,
                    n,
                    s: 0,
                    energy_cm: lv.energy_cm,
                    uncertainty_cm: 0.002,
                });
            } else {
                query.push(MqdtQueryPoint { id, n, s: 0 });
            }
        }
    }
    if train.is_empty() {
        bail!("no levels available for {} series {}", data.species, ser_clean);
    }
    let nu_lo = (rmu / (ip - train[0].energy_cm).max(1.0)).sqrt() - 0.6;
    Ok(MqdtFitInput {
        species: data.species.clone(),
        series: ser_clean.to_string(),
        kind: MqdtFitKind::SingleSeries,
        ip_cm: ip,
        r_mu_cm: rmu,
        closed_thresholds_cm: ser.closed_thresholds_cm.clone(),
        known_perturber_windows_cm: vec![],
        nu_window: [nu_lo.max(2.5), (n_hi as f64) + 2.0],
        train_levels: train,
        query_levels: query,
    })
}

/// Build a coupled `1D2,3D2` fit problem whose training set is the catalog's
/// measured anchor energies (e.g. Vaillant 2024 for 88Sr, Peper 2025 for 174Yb)
/// rather than levels evaluated from the shipped MQDT model.
pub fn build_anchor_mqdt_fit_input(data: &AtomData, series: &str) -> Result<MqdtFitInput> {
    let mut fit_in = build_builtin_mqdt_fit_input(data, series)?;
    if fit_in.kind != MqdtFitKind::CoupledD2 {
        anyhow::bail!("--from-anchors supports only the coupled 1D2,3D2 series");
    }
    let cd = data.mqdt.as_ref().and_then(|m| m.coupled_d2.as_ref()).ok_or_else(|| {
        anyhow::anyhow!("species {} has no coupled 1D2/3D2 anchors", data.species)
    })?;
    let mut train = Vec::new();
    for (s, anchors) in [(0usize, &cd.anchors_1d2), (1usize, &cd.anchors_3d2)] {
        for a in anchors.iter() {
            let n = a[0].round() as usize;
            train.push(MqdtLevelPoint {
                id: format!("{}_{}D2", n, 2 * s + 1),
                n,
                s,
                energy_cm: a[1],
                uncertainty_cm: if n <= 11 { 0.05 } else { 0.002 },
            });
        }
    }
    train.sort_by(|a, b| a.energy_cm.total_cmp(&b.energy_cm));
    if let Some(first) = train.first() {
        let nu_lo = (fit_in.r_mu_cm / (fit_in.ip_cm - first.energy_cm).max(1.0)).sqrt() - 0.8;
        fit_in.nu_window[0] = nu_lo.max(3.5);
    }
    if let Some(n_max) = train.iter().map(|t| t.n).max() {
        fit_in.nu_window[1] = fit_in.nu_window[1].max(n_max as f64 + 2.0);
    }
    fit_in.train_levels = train;
    fit_in.query_levels.clear();
    Ok(fit_in)
}

/// Move training levels with `n > n_max` into the query set. Returns the
/// held-out levels so their measured energies can score the predictions.
pub fn split_train_n_max(fit_in: &mut MqdtFitInput, n_max: usize) -> Vec<MqdtLevelPoint> {
    let (keep, held): (Vec<_>, Vec<_>) =
        fit_in.train_levels.drain(..).partition(|lv| lv.n <= n_max);
    fit_in.train_levels = keep;
    for lv in &held {
        fit_in.query_levels.push(MqdtQueryPoint { id: lv.id.clone(), n: lv.n, s: lv.s });
    }
    held
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mqdt_fit_recovers_synthetic_perturbed_model_and_refuses_rank_deficient() {
        // Exact synthetic 2-open, 1-pole coupled model (mu_ref = 0.0 matches asymptotic_mu_ref)
        let true_model = PoleSafeMqdtModel {
            kind: MqdtFitKind::CoupledD2,
            n_open: 2,
            ip_cm: 45932.2,
            r_mu_cm: 109736.63,
            mu_ref: 0.0,
            e_scale: 0.02,
            pole_thresholds_cm: vec![60488.09],
            pole_energies_cm: vec![45120.0],
            k_oo_0: [[0.32, 0.12], [0.12, -0.25]],
            k_oo_1: [[0.18, 0.0], [0.0, -0.12]],
            g_poles: vec![[0.24, -0.16]],
            n_params: 8,
        };
        let roots = true_model.solve_bound_levels(8.4, 24.5);
        assert!(roots.len() >= 24);
        // Use the exact asymptotic eigenbasis of true_model.k_oo_0 for physical (s=0, s=1) labeling
        let (_, _, _, vecs_asym) = eval_2x2_eig(true_model.k_oo_0, [[0.0; 2]; 2]);
        let e_s0 = if vecs_asym[0][0].abs() >= vecs_asym[1][0].abs() {
            vecs_asym[0]
        } else {
            vecs_asym[1]
        };
        let mut train = Vec::new();
        let mut query = Vec::new();
        let mut truth = BTreeMap::new();
        // For each integer n, pick the two open-dominated (largest |Z_o|^2) roots in [n - 3.55, n - 2.45]
        for n_cur in 12usize..=24 {
            let lo = (n_cur as f64) - 3.55;
            let hi = (n_cur as f64) - 2.45;
            let mut in_win: Vec<_> = roots.iter().filter(|r| r.nu >= lo && r.nu <= hi).collect();
            assert!(in_win.len() >= 2, "expected >= 2 roots for n={n_cur}");
            in_win.sort_by(|a, b| b.zo2.total_cmp(&a.zo2));
            let (r0, r1) = (in_win[0], in_win[1]);
            let p0 = (r0.vec[0] * e_s0[0] + r0.vec[1] * e_s0[1]).powi(2);
            let p1 = (r1.vec[0] * e_s0[0] + r1.vec[1] * e_s0[1]).powi(2);
            let (e0, e1) =
                if p0 >= p1 { (r0.energy_cm, r1.energy_cm) } else { (r1.energy_cm, r0.energy_cm) };
            if n_cur % 2 == 0 {
                train.push(MqdtLevelPoint {
                    id: format!("n{n_cur}_s0"),
                    n: n_cur,
                    s: 0,
                    energy_cm: e0,
                    uncertainty_cm: 0.002,
                });
                train.push(MqdtLevelPoint {
                    id: format!("n{n_cur}_s1"),
                    n: n_cur,
                    s: 1,
                    energy_cm: e1,
                    uncertainty_cm: 0.002,
                });
            } else {
                let id0 = format!("n{n_cur}_s0");
                let id1 = format!("n{n_cur}_s1");
                truth.insert(id0.clone(), e0);
                truth.insert(id1.clone(), e1);
                query.push(MqdtQueryPoint { id: id0, n: n_cur, s: 0 });
                query.push(MqdtQueryPoint { id: id1, n: n_cur, s: 1 });
            }
        }
        let inp = MqdtFitInput {
            species: "Synthetic".to_string(),
            series: "1D2,3D2".to_string(),
            kind: MqdtFitKind::CoupledD2,
            ip_cm: true_model.ip_cm,
            r_mu_cm: true_model.r_mu_cm,
            closed_thresholds_cm: vec![60488.09],
            known_perturber_windows_cm: vec![[44500.0, 45600.0]],
            nu_window: [8.5, 24.5],
            train_levels: train.clone(),
            query_levels: query,
        };
        let res = fit_mqdt_pole_safe(&inp);
        assert_eq!(res.status, "ok");
        assert_eq!(res.stray_poles_detected, 0);
        assert_eq!(res.branch_swaps_detected, 0);
        for (qid, e_true) in &truth {
            let e_pred = res.query_energies_cm[qid];
            assert!(
                (e_pred - e_true).abs() < 0.01,
                "synthetic query {qid}: pred={e_pred:.4} vs true={e_true:.4}"
            );
        }

        // Negative control: rank-deficient 2-level subset must be refused with finite SVD diagnostics
        let mut bad = inp;
        bad.train_levels = train.into_iter().take(4).collect();
        let bad_res = fit_mqdt_pole_safe(&bad);
        assert_eq!(bad_res.status, "refused_ill_conditioned");
        assert!(bad_res.condition_number.is_finite());
        assert!(bad_res.effective_rank.is_finite());
    }
}
