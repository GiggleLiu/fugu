//! Coupled iterative `CCSDT` ground-state solver (`T_1, T_2, P_3 T_3`).

use std::sync::Arc;
use std::time::Instant;

use anyhow::{ensure, Result};

use super::action3::{Core33Plan, CoreR3SdPlan, CoreSd3Plan, Hbar3};
use super::basis::{ActiveTriplesSpace, CoreT3Basis};
use crate::dcb::all_order::{
    build_core_t2_tilde, residual_converged, solve_ccsd_core, CcsdCore, CcsdCoreWorkspace,
    CoulombSpace, DiisMixer, DoublesTensor, LccsdConfig,
};
use crate::dcb::cc::basis::Basis;
use crate::dcb::cc::hbar::RadialHBar;
use crate::dcb::cc::tensor::{hat, pair_norm, phase};

/// Converged active-space closed-shell `CCSDT` ground-state amplitudes and `Hbar` intermediates.
pub(crate) struct CcsdtCore {
    pub(crate) ccsd: CcsdCore,
    pub(crate) active: ActiveTriplesSpace,
    pub(crate) t3_basis: CoreT3Basis,
    pub(crate) t3: Vec<f64>,
    pub(crate) e_corr_core_au: f64,
    #[allow(dead_code)]
    pub(crate) iterations: usize,
    pub(crate) final_residual: f64,
}

impl CcsdtCore {
    pub(crate) fn is_converged(&self) -> bool {
        self.final_residual.is_finite()
            && self.final_residual <= self.ccsd.hbar.convergence_tolerance
    }
}

/// Unpack a scalar `0+` `Basis` residual vector `r_sd` into `(r1, r2)` arrays matching `CcsdCore`.
pub(in crate::dcb::cc) fn unpack_scalar_sd_to_core(
    cs: &CoulombSpace,
    scalar: &Basis,
    r_sd: &[f64],
    r1: &mut [f64],
    r2: &mut DoublesTensor,
) {
    let nv = cs.virt_indices.len();
    let mut pos = vec![0usize; cs.orbs.len()];
    for ids in [&cs.core_indices, &cs.virt_indices] {
        for (idx, &orb) in ids.iter().enumerate() {
            pos[orb] = idx;
        }
    }
    let ns = scalar.singles.len();
    for (idx, s) in scalar.singles.iter().enumerate() {
        let v = r_sd[idx];
        if v != 0.0 {
            r1[pos[s.i] * nv + pos[s.a]] += v / hat(cs.orbs[s.i].j);
        }
    }
    let racah = crate::dcb::ip_ccsd::Recoupling::new(cs);
    for (idx, d) in scalar.doubles.iter().enumerate() {
        let v = r_sd[ns + idx];
        if v == 0.0 || d.jp != d.jh {
            continue;
        }
        let j = d.jp;
        let jf = j as f64;
        let u_j = v / (hat(jf) * pair_norm(d.a, d.b) * pair_norm(d.i, d.j));
        let p_legs: [(usize, usize, f64); 2] =
            [(d.a, d.b, 1.0), (d.b, d.a, -phase(cs.orbs[d.a].j + cs.orbs[d.b].j - jf))];
        let h_legs: [(usize, usize, f64); 2] =
            [(d.i, d.j, 1.0), (d.j, d.i, -phase(cs.orbs[d.i].j + cs.orbs[d.j].j - jf))];
        let n_p = if d.a == d.b { 1 } else { 2 };
        let n_h = if d.i == d.j { 1 } else { 2 };
        let two_j_p1 = (2 * j + 1) as f64;
        for &(p, q, sp) in &p_legs[..n_p] {
            for &(h1, h2, sh) in &h_legs[..n_h] {
                let val_j = sp * sh * u_j;
                let ws = racah.coefficients(cs, [p, q, h1, h2], j);
                let (ih1, ih2, ip, iq) = (pos[h1], pos[h2], pos[p], pos[q]);
                for (k, &w) in ws.iter().enumerate().take(cs.k_max + 1) {
                    if w != 0.0 {
                        // In `r2` (same normalization as `t2`, not `t2_tilde`), apply half the
                        // antisymmetrized `t2_tilde` recoupling weight.
                        let dv = 0.5 * ((2 * k + 1) as f64) * two_j_p1 * w * val_j;
                        r2.add(k, ih1, ih2, ip, iq, dv);
                    }
                }
            }
        }
    }
}

/// Pack `(r1, r2)` core residual/amplitude arrays into a scalar `0+` `Basis` vector.
/// Exact inverse of [`unpack_scalar_sd_to_core`].
#[cfg(test)]
pub(in crate::dcb::cc) fn pack_scalar_sd_from_core(
    cs: &CoulombSpace,
    scalar: &Basis,
    r1: &[f64],
    r2: &DoublesTensor,
) -> Vec<f64> {
    let nv = cs.virt_indices.len();
    let mut pos = vec![0usize; cs.orbs.len()];
    for ids in [&cs.core_indices, &cs.virt_indices] {
        for (idx, &orb) in ids.iter().enumerate() {
            pos[orb] = idx;
        }
    }
    let ns = scalar.singles.len();
    let mut out = vec![0.0; scalar.diagonal.len()];
    for (idx, s) in scalar.singles.iter().enumerate() {
        out[idx] = hat(cs.orbs[s.i].j) * r1[pos[s.i] * nv + pos[s.a]];
    }
    let r2_tilde = build_core_t2_tilde(cs, r2);
    let racah = crate::dcb::ip_ccsd::Recoupling::new(cs);
    for (idx, d) in scalar.doubles.iter().enumerate() {
        if d.jp != d.jh {
            continue;
        }
        let j = d.jp;
        let ws = racah.coefficients(cs, [d.a, d.b, d.i, d.j], j);
        let direct: f64 = ws
            .iter()
            .enumerate()
            .take(cs.k_max + 1)
            .filter(|(_, &w)| w != 0.0)
            .map(|(k, &w)| w * r2_tilde.get(k, pos[d.i], pos[d.j], pos[d.a], pos[d.b]))
            .sum();
        out[ns + idx] = hat(j as f64) * pair_norm(d.a, d.b) * pair_norm(d.i, d.j) * direct;
    }
    out
}

/// Evaluate the coupled pre-denominator active-space `CCSDT` residuals `(R_1, R_2, R_3)`.
///
/// Note: `Hbar3::apply_33_core` already includes `W_3^{pp,h} T_3 + W_3^{p,hh} T_3 = -M(T_3) T_2 + N(T_3) T_2`,
/// so `eval_r3_from_t2_with` is called with `None` to avoid double-counting.
#[derive(Default)]
struct CoreProfAccum {
    ccsd_res_ms: f64,
    hbar_h3_ms: f64,
    ccsd_iter_ms: f64,
    ladders_ms: f64,
    vertices_ms: f64,
    h3_new_ms: f64,
    sd_from_3_ms: f64,
    r3_sd_ms: f64,
    r3_33_ms: f64,
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(in crate::dcb::cc) fn eval_ccsdt_core_residual(
    cs: &CoulombSpace,
    ws: &CcsdCoreWorkspace,
    active: &ActiveTriplesSpace,
    scalar_sd: &Basis,
    t3_basis: &CoreT3Basis,
    t1: &[f64],
    t2: &DoublesTensor,
    t3: &[f64],
    tol: f64,
) -> (Vec<f64>, DoublesTensor, Vec<f64>) {
    eval_ccsdt_core_residual_with_plan(
        cs, ws, active, scalar_sd, t3_basis, t1, t2, t3, tol, None, None, None, None,
    )
}

#[allow(clippy::too_many_arguments)]
fn eval_ccsdt_core_residual_with_plan(
    cs: &CoulombSpace,
    ws: &CcsdCoreWorkspace,
    active: &ActiveTriplesSpace,
    scalar_sd: &Basis,
    t3_basis: &CoreT3Basis,
    t1: &[f64],
    t2: &DoublesTensor,
    t3: &[f64],
    tol: f64,
    core_33_plan: Option<&Core33Plan>,
    core_sd3_plan: Option<&CoreSd3Plan>,
    core_r3_sd_plan: Option<&CoreR3SdPlan>,
    mut prof: Option<&mut CoreProfAccum>,
) -> (Vec<f64>, DoublesTensor, Vec<f64>) {
    let t0 = Instant::now();
    let t2_tilde = build_core_t2_tilde(cs, t2);
    let (mut r1, mut r2) = ws.ccsd_core_residual(cs, t1, t2, &t2_tilde);
    if let Some(p) = prof.as_deref_mut() {
        p.ccsd_res_ms += t0.elapsed().as_secs_f64() * 1e3;
    }
    if t3_basis.is_empty() {
        return (r1, r2, Vec::new());
    }
    let t1_t = Instant::now();
    let ccsd_iter = ws.build_ccsd_core_from_amplitudes(cs, t1.to_vec(), t2.clone(), 0, 0.0, tol);
    let t1_hbar = Instant::now();
    let (hbar_val, lad_ms, vert_ms) = RadialHBar::new_active_timed(
        cs,
        &ccsd_iter,
        &active.active_core_ids,
        &active.active_virt_ids,
    );
    let hbar = Arc::new(hbar_val);
    let t1_h3 = Instant::now();
    let h3 = Hbar3::new_for_core_iter(hbar, active);
    if let Some(p) = prof.as_deref_mut() {
        p.hbar_h3_ms += t1_t.elapsed().as_secs_f64() * 1e3;
        p.ccsd_iter_ms += t1_hbar.duration_since(t1_t).as_secs_f64() * 1e3;
        p.ladders_ms += lad_ms;
        p.vertices_ms += vert_ms;
        p.h3_new_ms += t1_h3.elapsed().as_secs_f64() * 1e3;
    }

    // Add `Hbar_{SD,3} * T_3` to `(R_1, R_2)`.
    let t2_t = Instant::now();
    let dr_sd = match core_sd3_plan {
        Some(plan) => h3.apply_sd_from_3_core_with_plan(plan, scalar_sd.diagonal.len(), t3),
        None => h3.apply_sd_from_3_core(scalar_sd, t3_basis, t3),
    };
    unpack_scalar_sd_to_core(cs, scalar_sd, &dr_sd, &mut r1, &mut r2);
    if let Some(p) = prof.as_deref_mut() {
        p.sd_from_3_ms += t2_t.elapsed().as_secs_f64() * 1e3;
    }

    // Assemble full `R_3 = R_3^(SD) + Hbar_{3,3} * T_3` (`apply_33_core` already includes `N*T_2 - M*T_2`).
    let t3_t = Instant::now();
    let r3_sd = match core_r3_sd_plan {
        Some(plan) => h3.eval_r3_from_t2_with_plan(plan, t3_basis.len(), None),
        None => h3.eval_r3_from_t2_with(t3_basis, None),
    };
    if let Some(p) = prof.as_deref_mut() {
        p.r3_sd_ms += t3_t.elapsed().as_secs_f64() * 1e3;
    }
    let t4_t = Instant::now();
    let r3_33 = match core_33_plan {
        Some(plan) => h3.apply_33_core_with_plan(plan, t3_basis.len(), t3, false),
        None => h3.apply_33_core(t3_basis, t3, false),
    };
    if let Some(p) = prof {
        p.r3_33_ms += t4_t.elapsed().as_secs_f64() * 1e3;
    }
    let r3 = r3_sd.iter().zip(&r3_33).map(|(a, b)| a + b).collect();
    (r1, r2, r3)
}

/// Solve projected active-space closed-shell `CCSDT` (`T_1, T_2, P_3 T_3`).
///
/// When `t3_basis` is empty (e.g. 2-electron `He/Li+/Be2+` cores), reduces identically to `CCSD`
/// with zero overhead.
#[allow(dead_code)]
pub(crate) fn solve_ccsdt_core(
    cs: &CoulombSpace,
    cfg: &LccsdConfig,
    triples_core_nl: usize,
) -> Result<CcsdtCore> {
    let ccsd = solve_ccsd_core(cs, cfg);
    ensure!(ccsd.is_converged(), "CCSD seed failed to converge ({:e})", ccsd.core.final_residual);
    solve_ccsdt_core_from_ccsd(cs, &ccsd, cfg, triples_core_nl)
}

/// Solve projected active-space closed-shell `CCSDT` starting from an already-converged `CCSD`
/// core solution without solving `CCSD` twice.
pub(crate) fn solve_ccsdt_core_from_ccsd(
    cs: &CoulombSpace,
    ccsd: &CcsdCore,
    cfg: &LccsdConfig,
    triples_core_nl: usize,
) -> Result<CcsdtCore> {
    let active = ActiveTriplesSpace::new(cs, triples_core_nl);
    solve_ccsdt_core_with_active(cs, ccsd, cfg, active)
}

/// Solve projected active-space closed-shell `CCSDT` on an explicit [`ActiveTriplesSpace`]
/// (supporting both core-shell and virtual-orbital projection).
pub(crate) fn solve_ccsdt_core_with_active(
    cs: &CoulombSpace,
    ccsd: &CcsdCore,
    cfg: &LccsdConfig,
    active: ActiveTriplesSpace,
) -> Result<CcsdtCore> {
    let t3_basis = CoreT3Basis::new(cs, &active, 0, 0);
    if t3_basis.is_empty() {
        return Ok(CcsdtCore {
            e_corr_core_au: ccsd.e_corr_core_au,
            iterations: ccsd.core.iterations,
            final_residual: ccsd.core.final_residual,
            ccsd: ccsd.clone(),
            active,
            t3_basis,
            t3: Vec::new(),
        });
    }

    let ws = CcsdCoreWorkspace::new(cs);
    let scalar_sd = Basis::new(cs, 0, 0);
    let nc = cs.core_indices.len();
    let nv = cs.virt_indices.len();
    let nt1 = nc * nv;
    let nt2 = ccsd.core.t2.data.len();
    let nt3 = t3_basis.len();

    let mut t1 = ccsd.core.t1.clone();
    let mut t2 = ccsd.core.t2.clone();
    let mut t3 = vec![0.0; nt3];

    let prof = super::sdt_prof();
    let t_core_total = Instant::now();
    // Initialize `T_3` from the leading connected `SD` driving term `-R_3^(SD) / D_3`
    // and build the invariant core plans once for all DIIS iterations.
    let (core_33_plan, core_sd3_plan, core_r3_sd_plan) = {
        let (hbar0, _, _) = RadialHBar::new_active_timed(
            cs,
            ccsd,
            &active.active_core_ids,
            &active.active_virt_ids,
        );
        let h3 = Hbar3::new_for_core_iter(Arc::new(hbar0), &active);
        let r3_sd_plan = h3.build_core_r3_sd_plan(&t3_basis);
        let r3_0 = h3.eval_r3_from_t2_with_plan(&r3_sd_plan, nt3, None);
        for i in 0..nt3 {
            let d = t3_basis.diagonal[i];
            if d.abs() > 1e-12 {
                t3[i] = -r3_0[i] / d;
            }
        }
        (
            h3.build_core_33_plan(&t3_basis),
            h3.build_core_sd3_plan(&scalar_sd, &t3_basis),
            r3_sd_plan,
        )
    };
    let init_plan_ms = t_core_total.elapsed().as_secs_f64() * 1e3;
    let mut prof_acc = CoreProfAccum::default();

    // Cap DIIS history for larger T3 vectors to keep peak RSS strictly bounded.
    let diis_depth = if t3_basis.vector_bytes() > 32_000_000 { 4 } else { 6 };
    let mut diis = DiisMixer::new(diis_depth);
    let mut final_res = 1.0_f64;
    let mut iters_done = 0usize;

    for iter in 0..cfg.max_iters {
        iters_done = iter + 1;
        let (r1, r2, r3) = eval_ccsdt_core_residual_with_plan(
            cs,
            &ws,
            &active,
            &scalar_sd,
            &t3_basis,
            &t1,
            &t2,
            &t3,
            cfg.tol,
            Some(&core_33_plan),
            Some(&core_sd3_plan),
            Some(&core_r3_sd_plan),
            prof.then_some(&mut prof_acc),
        );

        // Quasi-Newton Jacobi updates.
        let mut t1_new = t1.clone();
        for ia in 0..nc {
            let ea = cs.orbs[cs.core_indices[ia]].energy_au;
            for im in 0..nv {
                let idx = ia * nv + im;
                let denom = ea - cs.orbs[cs.virt_indices[im]].energy_au;
                if denom != 0.0 && r1[idx] != 0.0 {
                    t1_new[idx] = t1[idx] + r1[idx] / denom;
                }
            }
        }
        let mut t2_new = t2.clone();
        for ia in 0..nc {
            let ea = cs.orbs[cs.core_indices[ia]].energy_au;
            for ib in 0..nc {
                let eb = cs.orbs[cs.core_indices[ib]].energy_au;
                for im in 0..nv {
                    let em = cs.orbs[cs.virt_indices[im]].energy_au;
                    for in_ in 0..nv {
                        let en = cs.orbs[cs.virt_indices[in_]].energy_au;
                        let denom = ea + eb - em - en;
                        for k in 0..=cs.k_max {
                            let rv = r2.get(k, ia, ib, im, in_);
                            if rv != 0.0 {
                                let tv = t2.get(k, ia, ib, im, in_);
                                t2_new.set(k, ia, ib, im, in_, tv + rv / denom);
                            }
                        }
                    }
                }
            }
        }
        let mut t3_new = t3.clone();
        for i in 0..nt3 {
            let d = t3_basis.diagonal[i];
            if d.abs() > 1e-12 {
                t3_new[i] = t3[i] - r3[i] / d;
            }
        }

        let max_res = r1.iter().chain(r2.data.iter()).chain(r3.iter()).fold(0.0_f64, |acc, &v| {
            let a = v.abs();
            if acc.is_nan() || a.is_nan() {
                f64::NAN
            } else {
                acc.max(a)
            }
        });
        final_res = max_res;
        if !max_res.is_finite() {
            break;
        }
        if residual_converged(max_res, cfg.tol) {
            t1 = t1_new;
            t2 = t2_new;
            t3 = t3_new;
            break;
        }
        let mut x_old = Vec::with_capacity(nt1 + nt2 + nt3);
        x_old.extend_from_slice(&t1);
        x_old.extend_from_slice(&t2.data);
        x_old.extend_from_slice(&t3);
        let mut x_new = Vec::with_capacity(nt1 + nt2 + nt3);
        x_new.extend_from_slice(&t1_new);
        x_new.extend_from_slice(&t2_new.data);
        x_new.extend_from_slice(&t3_new);
        let x_next = diis.extrapolate(&x_old, &x_new, cfg.mixing);
        t1.copy_from_slice(&x_next[..nt1]);
        t2.data.copy_from_slice(&x_next[nt1..nt1 + nt2]);
        t3.copy_from_slice(&x_next[nt1 + nt2..]);
    }

    if prof {
        eprintln!(
            "[sdt-prof] core nt1={nt1} nt2={nt2} nt3={nt3} iters={iters_done} init_plan_ms={init_plan_ms:.1} ccsd_res_ms={:.1} hbar_h3_ms={:.1} (iter={:.1} lad={:.1} vert={:.1} h3={:.1}) sd_from_3_ms={:.1} r3_sd_ms={:.1} r3_33_ms={:.1} total_ms={:.1}",
            prof_acc.ccsd_res_ms,
            prof_acc.hbar_h3_ms,
            prof_acc.ccsd_iter_ms,
            prof_acc.ladders_ms,
            prof_acc.vertices_ms,
            prof_acc.h3_new_ms,
            prof_acc.sd_from_3_ms,
            prof_acc.r3_sd_ms,
            prof_acc.r3_33_ms,
            t_core_total.elapsed().as_secs_f64() * 1e3
        );
    }
    let ccsd_final = ws.build_ccsd_core_from_amplitudes(cs, t1, t2, iters_done, final_res, cfg.tol);
    let e_corr_core_au = ccsd_final.e_corr_core_au;
    Ok(CcsdtCore {
        ccsd: ccsd_final,
        active,
        t3_basis,
        t3,
        e_corr_core_au,
        iterations: iters_done,
        final_residual: final_res,
    })
}
