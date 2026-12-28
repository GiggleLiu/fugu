//! Exact dynamic scalar electric polarizability for active-space `EA-EOM-CCSDT`.
//!
//! Uses the exact scalar cancellation identity relating `CoreAdjointSdt`, the single scalar
//! `K = 0` contraction `M_miracle`, exterior dipole blocks (`6a, 6b, 6c`), and per-channel
//! linear response `u^{(±)}` with zero `v^4` storage. All six `Q_core`/`Q_EA` complements hold
//! identically for both full and partial active core (`triples_core_nl > 0`) and arbitrary `J_v`.

#![allow(clippy::type_complexity, clippy::too_many_arguments)]

use crate::dcb::cc::dea::FastMap as HashMap;
use std::sync::Arc;

use anyhow::{ensure, Result};
use colmat::Mat;
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;

use super::action3::{canon_pair, pair_leg_count, pair_legs};
use super::basis::{ActiveTriplesSpace, CoreT3Basis};
use super::core::CcsdtCore;
use super::ea::{EaSdtHamiltonian, EaSdtRoot};
use super::ea_response::{
    component_ea, longitudinal, CoreFieldPrecomp, EaKetDriveCache, InactiveEa3p2h, Q3Key,
    SdtStateCoreDerivative,
};
use super::operator::EaSdtTensor;
use super::response::{core_drive_sdt, SdtSector, SdtSectorPlan};
use crate::angular::{wigner6j, wigner9j};
use crate::dcb::bspline::{j_from_kappa, l_from_kappa};
use crate::dcb::cc::dea::FastMap;
use crate::dcb::cc::ea::electric::interdoublet_zero;
use crate::dcb::cc::ea::field_products::{self, FieldProducts};
use crate::dcb::cc::ea::{EaHRows, EaPolarizability, EaTuneOut};
use crate::dcb::cc::tensor::{hat, lift, pair_norm, phase, triangle};
use crate::dcb::cc::{curvature, dipole, solver};

struct Channel<'s, 'a> {
    sector: EaSdtHamiltonian<'a>,
    drive: Vec<f64>,
    deexcitation: Vec<f64>,
    l2_dip_p3: Vec<f64>,
    d_r3_2p1h: Vec<f64>,
    d_r2_1p: Vec<f64>,
    field_sd: FieldProducts,
    inact_q3: InactiveEa3p2h,
    scalar_weight: f64,
    /// Borrowed metadata needed to construct `SdtStateCoreDerivative` without duplicating caches.
    _phantom: std::marker::PhantomData<&'s ()>,
}

/// Core and attached-state `EA-EOM-CCSDT` polarizability resolvents sharing one `CCSDT` core.
pub(in crate::dcb::cc) struct EaSdtElectric<'s, 'a> {
    ground: &'s EaSdtHamiltonian<'a>,
    root: &'s EaSdtRoot,
    even: SdtSector<'a>,
    odd: SdtSector<'a>,
    odd_plan: Option<SdtSectorPlan>,
    odd_subspace: Option<std::cell::RefCell<solver::ShiftedSubspace>>,
    ground_ket_cache: Option<EaKetDriveCache>,
    vertices: Arc<EaHRows>,
    inact_core_t3: CoreT3Basis,
    z_dress: Mat<f64>,
    d_core: Vec<f64>,
    lambda0: Vec<f64>,
    core_left_dip: Vec<f64>,
    z_adj: Vec<f64>,
    adj_left_dip: Vec<f64>,
    channels: Vec<Channel<'s, 'a>>,
}

impl<'s, 'a> EaSdtElectric<'s, 'a> {
    #[allow(dead_code)]
    pub(in crate::dcb::cc) fn new(
        core: &'a CcsdtCore,
        ground: &'s EaSdtHamiltonian<'a>,
        root: &'s EaSdtRoot,
    ) -> Result<Self> {
        let cs = ground.ea_sd.hbar.cs;
        let even = SdtSector::new(cs, core, 0, 0)?;
        let odd = even.with_symmetry(1, 1)?;
        let vertices = Arc::new(EaHRows::new(&ground.ea_sd.hbar));
        Self::with_sectors(ground, root, &core.active, even, odd, vertices)
    }

    pub(in crate::dcb::cc) fn with_sectors(
        ground: &'s EaSdtHamiltonian<'a>,
        root: &'s EaSdtRoot,
        active: &ActiveTriplesSpace,
        even: SdtSector<'a>,
        odd: SdtSector<'a>,
        vertices: Arc<EaHRows>,
    ) -> Result<Self> {
        Self::with_sectors_and_cache(ground, root, active, even, odd, vertices, None, None, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::dcb::cc) fn with_sectors_and_cache(
        ground: &'s EaSdtHamiltonian<'a>,
        root: &'s EaSdtRoot,
        active: &ActiveTriplesSpace,
        even: SdtSector<'a>,
        odd: SdtSector<'a>,
        vertices: Arc<EaHRows>,
        cached_odd_plan: Option<SdtSectorPlan>,
        odd_subspace: Option<solver::ShiftedSubspace>,
        ground_ket_cache: Option<EaKetDriveCache>,
    ) -> Result<Self> {
        ground.check_root(root)?;
        ensure!(even.k == 0 && even.parity == 0, "expected even scalar (0+) SdtSector");
        ensure!(odd.k == 1 && odd.parity == 1, "expected odd dipole (1-) SdtSector");
        let h = even.hbar();
        let cs = h.cs;
        let z_e1 = &cs.z_e1;
        let z_dress = dipole::dressed(cs, h.core, z_e1);
        let d_core = core_drive_sdt(&even.sd, &odd, z_e1);

        // Ground-state `CCSDT` left multiplier `(A_core^{(0,+)})^T Lambda_0 = -<0|Hbar|P_core>`.
        let mut l0_rhs = vec![0.0; even.dimension()];
        for (idx, s) in even.sd.basis.singles.iter().enumerate() {
            l0_rhs[idx] = -hat(cs.orbs[s.i].j) * h.f(s.i, s.a);
        }
        let ns_e = even.sd.basis.singles.len();
        for (idx, d) in even.sd.basis.doubles.iter().enumerate() {
            l0_rhs[ns_e + idx] = -hat(d.jh as f64) * h.ladders.oovv(d.jh, d.i, d.j, d.a, d.b);
        }
        let prof = super::sdt_prof();
        let tp0 = prof.then(std::time::Instant::now);
        let even_plan = (!even.t3_basis.is_empty()).then(|| even.build_plan());
        let lambda0 = even.shifted_solve_with_plan(&l0_rhs, 0.0, true, even_plan.as_ref())?;
        ensure!(lambda0.iter().all(|v| v.is_finite()), "nonfinite CCSDT ground Lambda_0");
        let core_left_dip = core_left_dipole_sdt(&even, &odd, &lambda0, true, &z_dress);
        let tp1 = prof.then(std::time::Instant::now);

        // Attached-state scalar core adjoint `(A_core^{(0,+)})^T Z = -g_even`.
        let g_even = SdtStateCoreDerivative::new(ground, &even, ground, vertices.clone())
            .gradient_cached(&root.left, &root.right, ground_ket_cache.as_ref());
        let tp2 = prof.then(std::time::Instant::now);
        let neg_g_even: Vec<f64> = g_even.iter().map(|v| -v).collect();
        let z_adj = even.shifted_solve_with_plan(&neg_g_even, 0.0, true, even_plan.as_ref())?;
        ensure!(z_adj.iter().all(|v| v.is_finite()), "nonfinite EA-CCSDT scalar core adjoint");
        drop(even_plan);
        let tp3 = prof.then(std::time::Instant::now);
        let odd_plan = match cached_odd_plan {
            Some(p) => Some(p),
            None => (!odd.t3_basis.is_empty()).then(|| odd.build_plan()),
        };
        let adj_left_dip = core_left_dipole_sdt(&even, &odd, &z_adj, false, &z_dress);
        let tp4 = prof.then(std::time::Instant::now);

        let inact_core_t3 = CoreT3Basis::inactive_scalar(cs, active);

        let n_b_sd = ground.sd_dim();
        let n_b1 = ground.ea_sd.singles.len();
        let mut channels = Vec::new();
        let abs = ground.ea_sd.kappa.abs();
        let jv = j_from_kappa(ground.ea_sd.kappa);
        for k_abs in (abs - 1).max(1)..=abs + 1 {
            for kappa in [-k_abs, k_abs] {
                if (l_from_kappa(kappa) + l_from_kappa(ground.ea_sd.kappa)).is_multiple_of(2) {
                    continue;
                }
                let sector = ground.with_symmetry(kappa, active)?;
                if sector.dimension() == 0 {
                    continue;
                }
                let jw = j_from_kappa(kappa);
                let in_factor = component_ea(1, jw, jv);
                let out_factor = component_ea(1, jv, jw);
                let fwd_op =
                    EaSdtTensor::new(&sector, ground, &ground.core_t3_basis, &ground.t3, 1, z_e1)?;
                let rev_op =
                    EaSdtTensor::new(ground, &sector, &ground.core_t3_basis, &ground.t3, 1, z_e1)?;
                let drive: Vec<f64> =
                    fwd_op.apply(&root.right).into_iter().map(|v| v * in_factor).collect();
                let deexcitation: Vec<f64> = rev_op
                    .apply_transpose(&root.left)
                    .into_iter()
                    .map(|v| v * out_factor)
                    .collect();

                // Block 6a correction: `out_factor * (M_{2,3}^T L_2)` dotted with `P_3(X R_0)`.
                let mut l2_only = vec![0.0; ground.dimension()];
                l2_only[n_b1..n_b_sd].copy_from_slice(&root.left[n_b1..n_b_sd]);
                let l2_dip_p3: Vec<f64> = rev_op
                    .apply_transpose(&l2_only)
                    .into_iter()
                    .skip(sector.sd_dim())
                    .map(|v| v * out_factor)
                    .collect();

                // Block 6c-1 disconnected: `(D'_{ov} R_3)_{2p1h, ch}`.
                let mut r3_only = vec![0.0; ground.dimension()];
                r3_only[n_b_sd..].copy_from_slice(&root.right[n_b_sd..]);
                let nw1 = sector.ea_sd.singles.len();
                let d_r3_2p1h: Vec<f64> = fwd_op
                    .apply(&r3_only)
                    .into_iter()
                    .skip(nw1)
                    .take(sector.ea_sd.pairs.len())
                    .map(|v| v * in_factor)
                    .collect();

                // Block 6c-2 disconnected: `(D'_{ov} R_2)_{1p, ch}`.
                let mut r2_only = vec![0.0; ground.dimension()];
                r2_only[n_b1..n_b_sd].copy_from_slice(&root.right[n_b1..n_b_sd]);
                let d_r2_1p: Vec<f64> =
                    fwd_op.apply(&r2_only).into_iter().take(nw1).map(|v| v * in_factor).collect();

                let field_sd = FieldProducts::new(
                    &ground.ea_sd,
                    &root.left[..n_b_sd],
                    &sector.ea_sd,
                    &odd.sd,
                    &root.right[..n_b_sd],
                );
                let inact_q3 = if ground.t3_basis.is_empty() || active.is_full() {
                    InactiveEa3p2h::empty()
                } else {
                    InactiveEa3p2h::new(cs, active, &sector.t3_basis, jw)
                };
                let coupling = longitudinal(1, jv, jw);
                let scalar_weight =
                    (2.0 * jw + 1.0) / (3.0 * (2.0 * jv + 1.0) * coupling * coupling);
                channels.push(Channel {
                    sector,
                    drive,
                    deexcitation,
                    l2_dip_p3,
                    d_r3_2p1h,
                    d_r2_1p,
                    field_sd,
                    inact_q3,
                    scalar_weight,
                    _phantom: std::marker::PhantomData,
                });
            }
        }
        if let (Some(t0), Some(t1), Some(t2), Some(t3), Some(t4)) = (tp0, tp1, tp2, tp3, tp4) {
            eprintln!(
                "[sdt-prof] pol_setup l0_ms={:.1} g_even_ms={:.1} z_adj_ms={:.1} left_dip_ms={:.1} ch_ms={:.1}",
                t1.duration_since(t0).as_secs_f64() * 1e3,
                t2.duration_since(t1).as_secs_f64() * 1e3,
                t3.duration_since(t2).as_secs_f64() * 1e3,
                t4.duration_since(t3).as_secs_f64() * 1e3,
                t4.elapsed().as_secs_f64() * 1e3,
            );
        }

        Ok(Self {
            ground,
            root,
            even,
            odd,
            odd_plan,
            odd_subspace: odd_subspace.map(std::cell::RefCell::new),
            ground_ket_cache,
            vertices,
            inact_core_t3,
            z_dress,
            d_core,
            lambda0,
            core_left_dip,
            z_adj,
            adj_left_dip,
            channels,
        })
    }

    pub(in crate::dcb::cc) fn polarizability(&self, omega: f64) -> Result<EaPolarizability> {
        ensure!(omega.is_finite(), "nonfinite EA-CCSDT response frequency");
        let prof = super::sdt_prof();
        let tp0 = prof.then(std::time::Instant::now);
        let [plus, minus] = self.core_directions(omega)?;
        let tp1 = prof.then(std::time::Instant::now);
        let x_sum: Vec<f64> = plus.iter().zip(&minus).map(|(a, b)| a + b).collect();
        let core_lin = solver::dot(&self.core_left_dip, &x_sum);
        let q3_inact = self.build_q3_inact(&plus, &minus);
        let (core_curv, z_curv) = curvature_sdt_pair(
            &self.even,
            &self.odd,
            &self.inact_core_t3,
            q3_inact.as_deref(),
            &self.lambda0,
            &self.z_adj,
            &plus,
            &minus,
        )?;
        let tp2 = prof.then(std::time::Instant::now);
        let core = -(core_lin + core_curv);
        let total = self.total_from_directions(
            omega,
            &plus,
            &minus,
            &x_sum,
            q3_inact.as_deref(),
            Some(z_curv),
            tp0.zip(tp1).zip(tp2).map(|((a, b), c)| {
                (b.duration_since(a).as_secs_f64() * 1e3, c.duration_since(b).as_secs_f64() * 1e3)
            }),
        )?;
        ensure!(core.is_finite() && total.is_finite(), "nonfinite EA-CCSDT polarizability");
        Ok(EaPolarizability { core, total })
    }

    #[allow(dead_code)]
    pub(in crate::dcb::cc) fn tune_out(&self, principal_gaps: [f64; 2]) -> Result<EaTuneOut> {
        interdoublet_zero(principal_gaps, |w| {
            let [plus, minus] = self.core_directions(w)?;
            let x_sum: Vec<f64> = plus.iter().zip(&minus).map(|(a, b)| a + b).collect();
            let q3_inact = self.build_q3_inact(&plus, &minus);
            self.total_from_directions(w, &plus, &minus, &x_sum, q3_inact.as_deref(), None, None)
        })
    }

    fn build_q3_inact(&self, plus: &[f64], minus: &[f64]) -> Option<Vec<f64>> {
        if self.inact_core_t3.is_empty() {
            return None;
        }
        let n_s = self.odd.sd.basis.singles.len();
        let n_sd = self.odd.sd_dim();
        let (x1_p, x2_p) = plus[..n_sd].split_at(n_s);
        let (x1_m, x2_m) = minus[..n_sd].split_at(n_s);
        let sym = std::ptr::eq(plus, minus) || plus == minus;
        let mut q3_xy = vec![0.0; self.inact_core_t3.len()];
        p3_core_x1_y2(&self.inact_core_t3, &self.odd, x1_p, x2_m, &mut q3_xy);
        if sym {
            for v in &mut q3_xy {
                *v *= 2.0;
            }
        } else {
            p3_core_x1_y2(&self.inact_core_t3, &self.odd, x1_m, x2_p, &mut q3_xy);
        }
        Some(q3_xy)
    }

    /// Solve `X^{(±)} = -(A_odd ∓ ω)^{-1} d_core` matching `EaElectric`.
    fn core_directions(&self, omega: f64) -> Result<[Vec<f64>; 2]> {
        let neg_d: Vec<f64> = self.d_core.iter().map(|v| -v).collect();
        let mut sub_guard = self.odd_subspace.as_ref().map(std::cell::RefCell::borrow_mut);
        let plus = self.odd.shifted_solve_with_plan_and_subspace(
            &neg_d,
            omega,
            false,
            self.odd_plan.as_ref(),
            sub_guard.as_deref_mut(),
        )?;
        let minus = if omega == 0.0 {
            plus.clone()
        } else {
            self.odd.shifted_solve_with_plan_and_subspace(
                &neg_d,
                -omega,
                false,
                self.odd_plan.as_ref(),
                sub_guard.as_deref_mut(),
            )?
        };
        Ok([plus, minus])
    }

    fn total_from_directions(
        &self,
        omega: f64,
        plus: &[f64],
        minus: &[f64],
        x_sum: &[f64],
        q3_inact: Option<&[f64]>,
        z_curv: Option<f64>,
        prof_prefix: Option<(f64, f64)>,
    ) -> Result<f64> {
        let prof = prof_prefix.is_some();
        let z_c = match z_curv {
            Some(v) => v,
            None => curvature_sdt(
                &self.even,
                &self.odd,
                &self.inact_core_t3,
                q3_inact,
                &self.z_adj,
                plus,
                minus,
            )?,
        };
        let mut second = solver::dot(&self.adj_left_dip, x_sum) + z_c;

        // Single scalar `K = 0` miracle contraction (independent of channels!).
        let tp_m0 = prof.then(std::time::Instant::now);
        second += self.miracle_scalar(plus, minus, q3_inact);
        let tp_m1 = prof.then(std::time::Instant::now);

        // Block 6c (linear in X, evaluated once on `x_sum = X^+ + X^-`).
        if !self.ground.t3_basis.is_empty() {
            second += self.exterior_dipole_6c(x_sum);
        }
        let tp_c0 = prof.then(std::time::Instant::now);

        let fields = [plus, minus];
        let n_s = self.odd.sd.basis.singles.len();
        let n_sd = self.odd.sd_dim();
        let n_g1 = self.ground.ea_sd.singles.len();
        let n_g_sd = self.ground.sd_dim();
        let directions = if omega == 0.0 { 1 } else { 2 };
        let needs_core_precomp = !self.channels.is_empty()
            && (!self.odd.t3_basis.is_empty()
                || !self.ground.t3_basis.is_empty()
                || self.channels.iter().any(|c| !c.sector.t3_basis.is_empty()));
        let pre_plus = needs_core_precomp
            .then(|| CoreFieldPrecomp::new(&self.odd, plus, self.odd_plan.as_ref()));
        let pre_minus = (needs_core_precomp && directions == 2)
            .then(|| CoreFieldPrecomp::new(&self.odd, minus, self.odd_plan.as_ref()));
        let pre_fields = [pre_plus.as_ref(), pre_minus.as_ref().or(pre_plus.as_ref())];

        for ch in &self.channels {
            let source_deriv = SdtStateCoreDerivative::new(
                &ch.sector,
                &self.odd,
                self.ground,
                self.vertices.clone(),
            );
            let mixed_deriv = SdtStateCoreDerivative::new(
                self.ground,
                &self.odd,
                &ch.sector,
                self.vertices.clone(),
            );
            let ch_plan = ch.sector.build_action_plan();
            let mut ch_sum = 0.0;
            for (idx, shift) in [omega, -omega].into_iter().take(directions).enumerate() {
                let x_s = fields[idx];
                let x_other = fields[1 - idx];
                let (x_s_sd, _x_s_3) = x_s.split_at(n_sd);
                let (x1_s, x2_s) = x_s_sd.split_at(n_s);
                let (r_sd, _r3) = self.root.right.split_at(n_g_sd);
                let (r1, r2) = r_sd.split_at(n_g1);

                let mut rhs = source_deriv.apply_drive_with_precomp_and_plan(
                    x_s,
                    &self.root.right,
                    pre_fields[idx],
                    self.odd_plan.as_ref(),
                    self.ground_ket_cache.as_ref(),
                );
                for (s, &d) in rhs.iter_mut().zip(&ch.drive) {
                    *s = -(*s + d);
                }
                let e = self.root.energy + shift;
                let diag: Vec<f64> = ch.sector.diagonal.iter().map(|d| d - e).collect();
                let vec_bytes = ch.sector.dimension().saturating_mul(std::mem::size_of::<f64>());
                let max_krylov = if vec_bytes > 32_000_000 {
                    16
                } else if vec_bytes > 8_000_000 {
                    24
                } else {
                    48
                };
                let u_s = solver::linear_bounded(&diag, &rhs, 1e-13, max_krylov, |x| {
                    let mut y = match &ch_plan {
                        Some(p) => ch.sector.apply_with_plan(x, p),
                        None => ch.sector.apply(x),
                    };
                    for (out, &v) in y.iter_mut().zip(x) {
                        *out -= e * v;
                    }
                    y
                })?;

                let mut proj_sdt = vec![0.0; ch.sector.dimension()];
                let proj_sd = field_products::projected(
                    &ch.sector.ea_sd,
                    &self.odd.sd,
                    x_s_sd,
                    &self.ground.ea_sd,
                    r_sd,
                );
                let ch_sd = ch.sector.sd_dim();
                proj_sdt[..ch_sd].copy_from_slice(&proj_sd);
                if !ch.sector.t3_basis.is_empty() {
                    source_deriv.p3_x1_r2_fwd(x1_s, r2, &mut proj_sdt[ch_sd..]);
                    source_deriv.p3_x2_r1_fwd(x2_s, r1, &mut proj_sdt[ch_sd..]);
                }

                let pole = solver::dot(&ch.deexcitation, &u_s);
                // Block 6a (`L_2` exterior dipole minus `3p2h` share).
                let ext6a =
                    ch.field_sd.dipole(x_s_sd) - solver::dot(&ch.l2_dip_p3, &proj_sdt[ch_sd..]);
                // Block 6b (`L_3` on `Q_3^inact` via `+D'_{vv} - D'_{hh}`).
                let ext6b = if !ch.inact_q3.is_empty() && !self.ground.t3_basis.is_empty() {
                    let q3_xr = source_deriv.build_q3_12_for(&ch.inact_q3, x1_s, x2_s, r1, r2);
                    self.eval_block_6b(&ch.sector, &ch.inact_q3, &q3_xr)
                } else {
                    0.0
                };
                // Exact cancellation miracle: coefficient `-1.0` on `P_EA(X^{(s)} R_0)`.
                let u_minus_proj: Vec<f64> =
                    u_s.iter().zip(&proj_sdt).map(|(a, b)| a - b).collect();
                let mixed_drive = mixed_deriv.apply_drive_with_precomp_and_plan(
                    x_other,
                    &u_minus_proj,
                    pre_fields[1 - idx],
                    self.odd_plan.as_ref(),
                    None,
                );
                let mixed = solver::dot(&self.root.left, &mixed_drive);
                ch_sum += pole + ext6a + ext6b + mixed;
            }
            second += ch.scalar_weight * if directions == 1 { 2.0 * ch_sum } else { ch_sum };
        }
        if let (Some((core_dir_ms, curv_ms)), Some(tm0), Some(tm1), Some(tc0)) =
            (prof_prefix, tp_m0, tp_m1, tp_c0)
        {
            eprintln!(
                "[sdt-prof] pol_eval core_dir_ms={core_dir_ms:.1} curv_ms={curv_ms:.1} miracle_ms={:.1} ext6c_ms={:.1} channels_ms={:.1}",
                tm1.duration_since(tm0).as_secs_f64() * 1e3,
                tc0.duration_since(tm1).as_secs_f64() * 1e3,
                tc0.elapsed().as_secs_f64() * 1e3,
            );
        }
        Ok(-second)
    }

    /// Block 6b: `⟨L_3 | (+D'_{vv} - D'_{hh}) | Q_3^inact(X_1 R_2 + X_2 R_1)_{J_w}⟩`.
    fn eval_block_6b(
        &self,
        ch_sector: &EaSdtHamiltonian<'a>,
        inact_q3: &InactiveEa3p2h,
        q3: &HashMap<Q3Key, f64>,
    ) -> f64 {
        if q3.is_empty() {
            return 0.0;
        }
        let cs = self.odd.hbar().cs;
        let jv = j_from_kappa(self.ground.ea_sd.kappa);
        let jw = j_from_kappa(ch_sector.ea_sd.kappa);
        let comp = component_ea(1, jv, jw);
        let l3 = &self.root.left[self.ground.sd_dim()..];

        let p_map: HashMap<([usize; 3], i32, u32), usize> = inact_q3
            .particles
            .iter()
            .enumerate()
            .map(|(i, p)| ((p.shells, p.j2, p.mult), i))
            .collect();
        let ground_p_to_q3_p: Vec<Option<usize>> = self
            .ground
            .t3_basis
            .particles
            .iter()
            .map(|p| p_map.get(&(p.shells, p.j2, p.mult)).copied())
            .collect();

        let mut by_p: HashMap<usize, Vec<(usize, f64)>> = HashMap::default();
        let mut by_h_pair: HashMap<
            ((usize, usize, usize), (usize, usize, usize)),
            Vec<(usize, f64, f64)>,
        > = HashMap::default();
        for (&(pi_k, ih), &qv) in q3 {
            by_p.entry(pi_k).or_default().push((ih, qv));
            let hp_k = inact_q3.hole_pairs[ih];
            let p_tr = &inact_q3.particles[pi_k];
            let p_k = 0.5 * f64::from(p_tr.j2);
            for pp_k in &p_tr.peel {
                by_h_pair
                    .entry(((hp_k.i, hp_k.j, hp_k.jh), (pp_k.p, pp_k.q, pp_k.j)))
                    .or_default()
                    .push((pp_k.spectator, p_k, pp_k.weight * qv));
            }
        }
        let mut acc = 0.0;
        for (row, st) in self.ground.t3_basis.states.iter().enumerate() {
            let lv = l3[row];
            if lv == 0.0 {
                continue;
            }
            let hp_b = self.ground.t3_basis.hole_pairs[st.h_idx];
            let bp = &self.ground.t3_basis.particles[st.p_idx];
            let big_p = 0.5 * f64::from(bp.j2);
            let big_h = hp_b.jh as f64;

            // `-D'_{hh}` (spectator `P`, `p_b == p_k`).
            if let Some(q3_pi) = ground_p_to_q3_p[st.p_idx] {
                if let Some(klist) = by_p.get(&q3_pi) {
                    let b_legs = pair_legs(cs, hp_b.i, hp_b.j, hp_b.jh);
                    let nb = pair_leg_count(hp_b.i, hp_b.j);
                    for &(ih, qv) in klist {
                        let hp_k = inact_q3.hole_pairs[ih];
                        let jhkf = hp_k.jh as f64;
                        if !triangle(big_h, jhkf, 1.0) {
                            continue;
                        }
                        let l_hh = phase(big_p + big_h - jv + big_p + jhkf - jw)
                            * lift(big_h, jhkf, big_p, jv, jw, 1.0);
                        let k_legs = pair_legs(cs, hp_k.i, hp_k.j, hp_k.jh);
                        let nk = pair_leg_count(hp_k.i, hp_k.j);
                        for &(hb1, hs_b, whb) in &b_legs[..nb] {
                            for &(hk1, hs_k, whk) in &k_legs[..nk] {
                                if hs_b != hs_k {
                                    continue;
                                }
                                let dv = self.z_dress[(hk1, hb1)];
                                if dv == 0.0 {
                                    continue;
                                }
                                let (jhb1, jhk1, jhs) =
                                    (cs.orbs[hb1].j, cs.orbs[hk1].j, cs.orbs[hs_b].j);
                                acc -= comp
                                    * lv
                                    * qv
                                    * whb
                                    * whk
                                    * dv
                                    * phase(jhb1 - jhk1 + 1.0)
                                    * lift(jhb1, jhk1, jhs, big_h, jhkf, 1.0)
                                    * l_hh;
                            }
                        }
                    }
                }
            }

            // `+D'_{vv}` (spectator `H`, `hp_b == hp_k`, matching `operator.rs::build_3_3`).
            for pp_b in &bp.peel {
                let Some(klist) =
                    by_h_pair.get(&((hp_b.i, hp_b.j, hp_b.jh), (pp_b.p, pp_b.q, pp_b.j)))
                else {
                    continue;
                };
                let jrb = cs.orbs[pp_b.spectator].j;
                let jp = pp_b.j as f64;
                for &(rk, p_k, wk_qv) in klist {
                    let dv = self.z_dress[(pp_b.spectator, rk)];
                    if dv == 0.0 {
                        continue;
                    }
                    let jrk = cs.orbs[rk].j;
                    if !triangle(jrb, jrk, 1.0) || !triangle(big_p, p_k, 1.0) {
                        continue;
                    }
                    let swap_p = phase(jp + jrb - big_p + jp + jrk - p_k);
                    acc += comp
                        * lv
                        * wk_qv
                        * swap_p
                        * pp_b.weight
                        * dv
                        * lift(jrb, jrk, jp, big_p, p_k, 1.0)
                        * lift(big_p, p_k, big_h, jv, jw, 1.0);
                }
            }
        }
        acc
    }

    /// Block 6c: scalar `K = 0` exterior dipole on `(X_1 R_3 + X_2 R_2 + X_3 R_1)_{4p3h}`,
    /// evaluated once on `x_sum = X^+ + X^-`.
    fn exterior_dipole_6c(&self, x: &[f64]) -> f64 {
        let cs = self.odd.hbar().cs;
        let n_s = self.odd.sd.basis.singles.len();
        let n_sd = self.odd.sd_dim();
        let (x_sd, x3) = x.split_at(n_sd);
        let (x1, x2) = x_sd.split_at(n_s);
        let n_g1 = self.ground.ea_sd.singles.len();
        let n_g_sd = self.ground.sd_dim();
        let (r_sd, r3) = self.root.right.split_at(n_g_sd);
        let (r1, r2) = r_sd.split_at(n_g1);
        let l3 = &self.root.left[n_g_sd..];
        let sqrt3 = 3.0_f64.sqrt();
        let mut tot = 0.0;

        let even_deriv = SdtStateCoreDerivative::new(
            self.ground,
            &self.even,
            self.ground,
            self.vertices.clone(),
        );

        // 6c-1: `X_1 R_3`
        if !x1.is_empty() && !r3.is_empty() {
            // `disc0 = <0 | D'_ov X_1 | 0> * (l3 · r3)`
            let zero_e = vec![0.0; self.even.sd_dim()];
            let (_, d_ref) =
                dipole::vectors_with(&self.even.sd, &self.odd.sd, &zero_e, &self.z_dress);
            let disc0 = solver::dot(&d_ref[..n_s], x1) * solver::dot(l3, r3);
            tot += disc0;

            // Connected scalar 1-body `(m_vv, m_hh)` on `l3, r3`
            let mut m_vv: HashMap<(usize, usize), f64> = HashMap::default();
            let mut m_hh: HashMap<(usize, usize), f64> = HashMap::default();
            for &a in &cs.virt_indices {
                let ja = cs.orbs[a].j;
                for &e in &cs.virt_indices {
                    if cs.orbs[e].kappa != cs.orbs[a].kappa {
                        continue;
                    }
                    let mut s = 0.0;
                    for &m in &cs.core_indices {
                        if let Some(si) = self.odd.s_idx(a, m) {
                            let jm = cs.orbs[m].j;
                            s -= x1[si] * self.z_dress[(m, e)] * phase(ja - jm)
                                / (sqrt3 * (2.0 * ja + 1.0));
                        }
                    }
                    if s != 0.0 {
                        m_vv.insert((a, e), s);
                    }
                }
            }
            for &m in &cs.core_indices {
                for &i in &cs.core_indices {
                    if cs.orbs[i].kappa != cs.orbs[m].kappa {
                        continue;
                    }
                    let ji = cs.orbs[i].j;
                    let mut s = 0.0;
                    for &e in &cs.virt_indices {
                        if let Some(si) = self.odd.s_idx(e, i) {
                            let je = cs.orbs[e].j;
                            s -= x1[si] * self.z_dress[(m, e)] * phase(je - ji)
                                / (sqrt3 * (2.0 * ji + 1.0));
                        }
                    }
                    if s != 0.0 {
                        m_hh.insert((m, i), s);
                    }
                }
            }

            let mut ket_vv_map: HashMap<(usize, usize, usize, usize, i32), HashMap<usize, f64>> =
                HashMap::default();
            let mut by_p: Vec<Vec<(usize, f64)>> =
                vec![Vec::new(); self.ground.t3_basis.particles.len()];
            for (rk, st) in self.ground.t3_basis.states.iter().enumerate() {
                let rv = r3[rk];
                if rv != 0.0 {
                    let p_k = &self.ground.t3_basis.particles[st.p_idx];
                    for pk in &p_k.peel {
                        *ket_vv_map
                            .entry((st.h_idx, pk.p, pk.q, pk.j, p_k.j2))
                            .or_default()
                            .entry(pk.spectator)
                            .or_insert(0.0) += rv * pk.weight;
                    }
                    by_p[st.p_idx].push((st.h_idx, rv));
                }
            }
            for (row, st) in self.ground.t3_basis.states.iter().enumerate() {
                let lv = l3[row];
                if lv == 0.0 {
                    continue;
                }
                let p_b = &self.ground.t3_basis.particles[st.p_idx];
                for pb in &p_b.peel {
                    if let Some(kmap) = ket_vv_map.get(&(st.h_idx, pb.p, pb.q, pb.j, p_b.j2)) {
                        for (&k_spec, &kv) in kmap {
                            if let Some(&mv) = m_vv.get(&(pb.spectator, k_spec)) {
                                tot += lv * pb.weight * kv * mv;
                            }
                        }
                    }
                }
                // Equal-hole pairs need BOTH ordered legs scaled by `pair_norm(b)*pair_norm(k)`.
                let hp_b = self.ground.t3_basis.hole_pairs[st.h_idx];
                let pnb = pair_norm(hp_b.i, hp_b.j);
                let ex_b = -phase(cs.orbs[hp_b.i].j + cs.orbs[hp_b.j].j - hp_b.jh as f64);
                let b_ord = [(hp_b.i, hp_b.j, 1.0), (hp_b.j, hp_b.i, ex_b)];
                for &(hi_k, rv) in &by_p[st.p_idx] {
                    let hp_k = self.ground.t3_basis.hole_pairs[hi_k];
                    if hp_k.jh != hp_b.jh {
                        continue;
                    }
                    let pnk = pair_norm(hp_k.i, hp_k.j);
                    let ex_k = -phase(cs.orbs[hp_k.i].j + cs.orbs[hp_k.j].j - hp_k.jh as f64);
                    let k_ord = [(hp_k.i, hp_k.j, 1.0), (hp_k.j, hp_k.i, ex_k)];
                    for &(hb, sb, wb) in &b_ord {
                        for &(hk, sk, wk) in &k_ord {
                            if sb != sk {
                                continue;
                            }
                            if let Some(&mh) = m_hh.get(&(hk, hb)) {
                                tot += lv * rv * pnb * pnk * wb * wk * mh;
                            }
                        }
                    }
                }
            }

            // Disconnected `P_3(X_1, (D'_{ov} R_3)_{2p1h, ch})`
            for ch in &self.channels {
                let mut p3 = vec![0.0; self.ground.t3_basis.len()];
                let mixed_d = SdtStateCoreDerivative::new(
                    self.ground,
                    &self.odd,
                    &ch.sector,
                    self.vertices.clone(),
                );
                mixed_d.p3_x1_r2_fwd(x1, &ch.d_r3_2p1h, &mut p3);
                tot += ch.scalar_weight * solver::dot(l3, &p3);
            }
        }

        // 6c-2: `X_2 R_2`
        if !x2.is_empty() && !r2.is_empty() {
            // Disconnected 1: `sum_w w_scal * <L_3 | P_3(X_2, (D'_{ov} R_2)_{1p, ch})>`
            for ch in &self.channels {
                let mut p3 = vec![0.0; self.ground.t3_basis.len()];
                let mixed_d = SdtStateCoreDerivative::new(
                    self.ground,
                    &self.odd,
                    &ch.sector,
                    self.vertices.clone(),
                );
                mixed_d.p3_x2_r1_fwd(x2, &ch.d_r2_1p, &mut p3);
                tot += ch.scalar_weight * solver::dot(l3, &p3);
            }
            // Disconnected 2: `<L_3 | P_3((D'_{ov} X_2)_{1p1h}^{(0)}, R_2)>`
            let mut d_x2_1p1h = vec![0.0; self.even.sd.basis.singles.len()];
            for (di, d) in self.odd.sd.basis.doubles.iter().enumerate() {
                let xv = x2[di];
                if xv == 0.0 {
                    continue;
                }
                let p_legs = pair_legs(cs, d.a, d.b, d.jp);
                let np = pair_leg_count(d.a, d.b);
                let h_legs = pair_legs(cs, d.i, d.j, d.jh);
                let nh = pair_leg_count(d.i, d.j);
                for &(a, e, wp) in &p_legs[..np] {
                    let (ja, je) = (cs.orbs[a].j, cs.orbs[e].j);
                    for &(i, m, wh) in &h_legs[..nh] {
                        let Some(si) = self.even.s_idx(a, i) else {
                            continue;
                        };
                        let zme = self.z_dress[(m, e)];
                        if zme == 0.0 {
                            continue;
                        }
                        let (ji, jm) = (cs.orbs[i].j, cs.orbs[m].j);
                        let w9 = hat(d.jp as f64)
                            * hat(d.jh as f64)
                            * sqrt3
                            * wigner9j(ja, je, d.jp as f64, ji, jm, d.jh as f64, 0.0, 1.0, 1.0)
                            * phase(je - jm)
                            / sqrt3;
                        d_x2_1p1h[si] += xv * wp * wh * zme * w9;
                    }
                }
            }
            let mut p3_d2 = vec![0.0; self.ground.t3_basis.len()];
            even_deriv.p3_x1_r2_fwd(&d_x2_1p1h, r2, &mut p3_d2);
            tot += solver::dot(l3, &p3_d2);

            // `conn_p` (factorized via `R = (a, i)` and `Q == j_e`) and `conn_h` (2-6j)
            let jv = j_from_kappa(self.ground.ea_sd.kappa);
            let mut r2_idx: HashMap<(usize, usize, usize, usize), f64> = HashMap::default();
            for (di, p) in self.ground.ea_sd.pairs.iter().enumerate() {
                if r2[di] != 0.0 {
                    r2_idx.insert((p.i, p.a, p.b, p.jp), r2[di]);
                }
            }
            let ground = self.ground;
            let odd = &self.odd;
            let z_dress = &self.z_dress;
            let j2_of = |orb: usize| (2.0 * cs.orbs[orb].j).round() as u8;
            let jv2 = (2.0 * jv).round() as u8;
            struct Ext6c2Caches {
                w6_cx: HashMap<u64, f64>,
                w6_cr: HashMap<u64, f64>,
                w9_cl: HashMap<u64, f64>,
                w6_h1: HashMap<u64, f64>,
                w6_h2: HashMap<u64, f64>,
            }
            let new_ext6c2_caches = || Ext6c2Caches {
                w6_cx: HashMap::default(),
                w6_cr: HashMap::default(),
                w9_cl: HashMap::default(),
                w6_h1: HashMap::default(),
                w6_h2: HashMap::default(),
            };
            let eval_6c2_row = |caches: &mut Ext6c2Caches,
                                (row, st): (usize, &super::basis::Ea3p2hState)|
             -> f64 {
                let lv = l3[row];
                if lv == 0.0 {
                    return 0.0;
                }
                let mut acc = 0.0;
                let p_tr = &ground.t3_basis.particles[st.p_idx];
                let hp = ground.t3_basis.hole_pairs[st.h_idx];
                let big_p = 0.5 * f64::from(p_tr.j2);
                let jhl = hp.jh as f64;
                let h_legs = pair_legs(cs, hp.i, hp.j, hp.jh);
                let nh = pair_leg_count(hp.i, hp.j);
                for pp in &p_tr.peel {
                    let jpx = pp.j as f64;
                    let ja = cs.orbs[pp.spectator].j;
                    let ja2 = j2_of(pp.spectator);
                    // `conn_p` (factorized via `R = (a, i)` and `Q == je`)
                    for &(i_l, k, wh_l) in &h_legs[..nh] {
                        let (ji, jk) = (cs.orbs[i_l].j, cs.orbs[k].j);
                        let (ji2, jk2) = (j2_of(i_l), j2_of(k));
                        for &e in &cs.virt_indices {
                            let je = cs.orbs[e].j;
                            let je2 = j2_of(e);
                            let jpr_lo = (je - ja).abs().round() as usize;
                            let jpr_hi = (je + ja).round() as usize;
                            let pnae = pair_norm(pp.spectator, e);
                            for jpr in jpr_lo..=jpr_hi {
                                if e == pp.spectator && !jpr.is_multiple_of(2) {
                                    continue;
                                }
                                let (lo, hi, sgn) = canon_pair(cs, pp.spectator, e, jpr);
                                let Some(&rv) = r2_idx.get(&(i_l, lo, hi, jpr)) else {
                                    continue;
                                };
                                let jprf = jpr as f64;
                                for &m in &cs.core_indices {
                                    let zme = z_dress[(m, e)];
                                    if zme == 0.0 {
                                        continue;
                                    }
                                    let jm = cs.orbs[m].j;
                                    let jm2 = j2_of(m);
                                    let jhx_lo = (jm - jk).abs().round() as usize;
                                    let jhx_hi = (jm + jk).round() as usize;
                                    let pnmk = pair_norm(m, k);
                                    for jhx in jhx_lo..=jhx_hi {
                                        if m == k && !jhx.is_multiple_of(2) {
                                            continue;
                                        }
                                        let (mh_lo, mh_hi, sgn_h) = canon_pair(cs, m, k, jhx);
                                        let Some(di) =
                                            odd.d_idx(pp.p, pp.q, pp.j, mh_lo, mh_hi, jhx)
                                        else {
                                            continue;
                                        };
                                        let xv = x2[di];
                                        if xv == 0.0 {
                                            continue;
                                        }
                                        let jhxf = jhx as f64;
                                        let k_cx = u64::from_le_bytes([
                                            pp.j as u8, jk2, je2, jm2, jhx as u8, 0, 0, 0,
                                        ]);
                                        let c_x = *caches.w6_cx.entry(k_cx).or_insert_with(|| {
                                            phase(jpx + jhxf + 1.0)
                                                * hat(jhxf)
                                                * hat(je)
                                                * wigner6j(jpx, jk, je, jm, 1.0, jhxf)
                                        });
                                        let r_lo = (ja - ji).abs().round() as usize;
                                        let r_hi = (ja + ji).round() as usize;
                                        let mut s_r = 0.0;
                                        for r_i in r_lo..=r_hi {
                                            let rf = r_i as f64;
                                            let k_cr = u64::from_le_bytes([
                                                je2, ja2, jpr as u8, ji2, jv2, r_i as u8, 0, 0,
                                            ]);
                                            let c_r =
                                                *caches.w6_cr.entry(k_cr).or_insert_with(|| {
                                                    phase(je + ji + rf + jprf)
                                                        * hat(jprf)
                                                        * hat(rf)
                                                        * wigner6j(je, ja, jprf, ji, jv, rf)
                                                });
                                            let k_cl = u64::from_le_bytes([
                                                pp.j as u8,
                                                ja2,
                                                p_tr.j2 as u8,
                                                jk2,
                                                ji2,
                                                hp.jh as u8,
                                                je2,
                                                r_i as u8,
                                            ]);
                                            let c_l =
                                                *caches.w9_cl.entry(k_cl).or_insert_with(|| {
                                                    phase(ji + jk - jhl)
                                                        * hat(big_p)
                                                        * hat(jhl)
                                                        * hat(je)
                                                        * hat(rf)
                                                        * wigner9j(
                                                            jpx, ja, big_p, jk, ji, jhl, je, rf, jv,
                                                        )
                                                });
                                            let sd = phase(rf + jv + jm + 1.0)
                                                / (sqrt3 * (2.0 * je + 1.0));
                                            s_r += c_r * c_l * sd;
                                        }
                                        acc += lv
                                            * pp.weight
                                            * wh_l
                                            * (sgn / pnae)
                                            * rv
                                            * (sgn_h / pnmk)
                                            * xv
                                            * zme
                                            * c_x
                                            * s_r;
                                    }
                                }
                            }
                        }
                    }
                    // `conn_h`: `r2(m, pp.p, pp.q, pp.j)` + `x2(e, pp.spectator, jpx_i; hp.i, hp.j, hp.jh)`
                    let c = pp.spectator;
                    let jc = ja;
                    let jc2 = ja2;
                    let jprf = jpx;
                    for &m in &cs.core_indices {
                        let Some(&rv) = r2_idx.get(&(m, pp.p, pp.q, pp.j)) else {
                            continue;
                        };
                        let jm = cs.orbs[m].j;
                        let jm2 = j2_of(m);
                        for &e in &cs.virt_indices {
                            let zme = z_dress[(m, e)];
                            if zme == 0.0 {
                                continue;
                            }
                            let je = cs.orbs[e].j;
                            let je2 = j2_of(e);
                            let jpx_lo = (je - jc).abs().round() as usize;
                            let jpx_hi = (je + jc).round() as usize;
                            let pnec = pair_norm(e, c);
                            let k_h1 = u64::from_le_bytes([
                                pp.j as u8,
                                jc2,
                                p_tr.j2 as u8,
                                hp.jh as u8,
                                jv2,
                                jm2,
                                0,
                                0,
                            ]);
                            for jpx_i in jpx_lo..=jpx_hi {
                                if e == c && !jpx_i.is_multiple_of(2) {
                                    continue;
                                }
                                let (xlo, xhi, sgn_x) = canon_pair(cs, e, c, jpx_i);
                                let Some(di) = odd.d_idx(xlo, xhi, jpx_i, hp.i, hp.j, hp.jh) else {
                                    continue;
                                };
                                let xv = x2[di];
                                if xv == 0.0 {
                                    continue;
                                }
                                let jpxf = jpx_i as f64;
                                let w6_1 = *caches
                                    .w6_h1
                                    .entry(k_h1)
                                    .or_insert_with(|| wigner6j(jprf, jc, big_p, jhl, jv, jm));
                                let k_h2 = u64::from_le_bytes([
                                    jc2,
                                    hp.jh as u8,
                                    jm2,
                                    je2,
                                    jpx_i as u8,
                                    0,
                                    0,
                                    0,
                                ]);
                                let w6_2 = *caches
                                    .w6_h2
                                    .entry(k_h2)
                                    .or_insert_with(|| wigner6j(jc, jhl, jm, 1.0, je, jpxf));
                                let ang = phase(jprf + jv + jm) * hat(big_p) * hat(jpxf) / sqrt3
                                    * w6_1
                                    * w6_2;
                                acc += lv * pp.weight * rv * (sgn_x / pnec) * xv * zme * ang;
                            }
                        }
                    }
                }
                acc
            };
            #[cfg(not(target_arch = "wasm32"))]
            {
                tot += ground
                    .t3_basis
                    .states
                    .par_iter()
                    .enumerate()
                    .map_init(new_ext6c2_caches, eval_6c2_row)
                    .sum::<f64>();
            }
            #[cfg(target_arch = "wasm32")]
            {
                let mut caches = new_ext6c2_caches();
                tot += ground
                    .t3_basis
                    .states
                    .iter()
                    .enumerate()
                    .map(|item| eval_6c2_row(&mut caches, item))
                    .sum::<f64>();
            }
        }

        // 6c-3: `X_3 R_1`
        if !x3.is_empty() && !r1.is_empty() {
            let mut d_x3_2p2h = vec![0.0; self.even.sd_dim()];
            add_2a_fwd(&self.even, &self.odd, &self.z_dress, x3, &mut d_x3_2p2h);
            let n_e_s = self.even.sd.basis.singles.len();
            let mut p3_d3 = vec![0.0; self.ground.t3_basis.len()];
            even_deriv.p3_x2_r1_fwd(&d_x3_2p2h[n_e_s..], r1, &mut p3_d3);
            tot += solver::dot(l3, &p3_d3);

            let mut h_vec = vec![0.0; cs.orbs.len()];
            for &m in &cs.core_indices {
                for (ki, &v_orb) in self.ground.ea_sd.singles.iter().enumerate() {
                    h_vec[m] += self.z_dress[(m, v_orb)] * r1[ki];
                }
            }
            tot += eval_h_vec_on_t3_x3(self.ground, &self.odd, l3, x3, &h_vec);
        }
        tot
    }

    /// Single scalar `K = 0` miracle contraction:
    /// `M_miracle = <L_0 | (Hbar - E_0) Q_EA(Q_core^{(0)}(X^+ X^-) R_0)>`.
    fn miracle_scalar(&self, plus: &[f64], minus: &[f64], q3_inact: Option<&[f64]>) -> f64 {
        let cs = self.odd.hbar().cs;
        let n_s = self.odd.sd.basis.singles.len();
        let n_sd = self.odd.sd_dim();
        let (xp_sd, x3_p) = plus.split_at(n_sd);
        let (x1_p, x2_p) = xp_sd.split_at(n_s);
        let (xm_sd, x3_m) = minus.split_at(n_sd);
        let (x1_m, x2_m) = xm_sd.split_at(n_s);
        let n_g1 = self.ground.ea_sd.singles.len();
        let n_g_sd = self.ground.sd_dim();
        let (r_sd, _r3) = self.root.right.split_at(n_g_sd);
        let (r1, _r2) = r_sd.split_at(n_g1);
        let (l_sd, l3) = self.root.left.split_at(n_g_sd);
        let (_l1, _l2) = l_sd.split_at(n_g1);
        let mut tot = 0.0;
        let sym = std::ptr::eq(plus, minus) || plus == minus;

        let prof = super::sdt_prof();
        let tp_m0 = prof.then(std::time::Instant::now);
        // 1. Inactive core `Q_3^inact(X_1^+ X_2^- + X_1^- X_2^+)` when `!active.is_full_core`.
        let mut t_inact_p3 = 0.0;
        let mut t_eval_q3 = 0.0;
        if !self.inact_core_t3.is_empty() {
            let owned_q3;
            let q3_xy: &[f64] = match q3_inact {
                Some(q) => q,
                None => {
                    let mut buf = vec![0.0; self.inact_core_t3.len()];
                    p3_core_x1_y2(&self.inact_core_t3, &self.odd, x1_p, x2_m, &mut buf);
                    if sym {
                        for v in &mut buf {
                            *v *= 2.0;
                        }
                    } else {
                        p3_core_x1_y2(&self.inact_core_t3, &self.odd, x1_m, x2_p, &mut buf);
                    }
                    owned_q3 = buf;
                    &owned_q3
                }
            };
            if let Some(t0) = tp_m0 {
                t_inact_p3 = t0.elapsed().as_secs_f64() * 1e3;
            }
            let t_eq0 = prof.then(std::time::Instant::now);
            let even_deriv = SdtStateCoreDerivative::new(
                self.ground,
                &self.even,
                self.ground,
                self.vertices.clone(),
            );
            tot += even_deriv.eval_q3_core_inact(
                &self.root.left,
                &self.root.right,
                &self.inact_core_t3,
                q3_xy,
            );
            if let Some(t0) = t_eq0 {
                t_eval_q3 = t0.elapsed().as_secs_f64() * 1e3;
            }
        }

        if self.ground.t3_basis.is_empty() || r1.is_empty() {
            if prof {
                eprintln!(
                    "[sdt-prof] miracle inact_len={} inact_p3={t_inact_p3:.1} eval_q3={t_eval_q3:.1}",
                    self.inact_core_t3.len()
                );
            }
            return tot;
        }

        // 2. `M_{4p4h} = <L_3 | G_{oovv} | (X_2^+ X_2^- + X_1^+ X_3^- + X_1^- X_3^+)^{(0)} R_1>`.
        // Piece M-A: `R_1 G_{oovv}` -> build `W_2^eff = p3_x2_r1_adj_x2(L_3, R_1)` and reuse `curvature::doubles_quadruples` + `4a`.
        let t_ma0 = prof.then(std::time::Instant::now);
        let even_deriv = SdtStateCoreDerivative::new(
            self.ground,
            &self.even,
            self.ground,
            self.vertices.clone(),
        );
        let mut w2_eff = vec![0.0; self.even.sd_dim()];
        let ne_s = self.even.sd.basis.singles.len();
        even_deriv.p3_x2_r1_adj_x2(l3, r1, &mut w2_eff[ne_s..]);
        tot += curvature::doubles_quadruples(&self.even.sd, &self.odd.sd, &w2_eff, plus, minus);
        if sym {
            tot += 2.0 * piece_4a_pair(&self.even, &self.odd, &w2_eff[ne_s..], None, x1_p, x3_p).0;
        } else {
            tot += piece_4a_pair(&self.even, &self.odd, &w2_eff[ne_s..], None, x1_p, x3_m).0;
            tot += piece_4a_pair(&self.even, &self.odd, &w2_eff[ne_s..], None, x1_m, x3_p).0;
        }
        let t_ma = t_ma0.map_or(0.0, |t0| t0.elapsed().as_secs_f64() * 1e3);

        // Piece M-B: `K_{oov}(j, m<=n, e) = sum_v r1(v) oovv(j, m, n, v, e) / pnorm(v, e)`.
        let h = self.odd.hbar();
        let jv = j_from_kappa(self.ground.ea_sd.kappa);
        let par_v = l_from_kappa(self.ground.ea_sd.kappa) % 2;
        let max_j = (2.0 * cs.core_indices.iter().map(|&i| cs.orbs[i].j).fold(0.0_f64, f64::max))
            .round() as usize;
        let mut k_oov: HashMap<(usize, usize, usize, usize), f64> = HashMap::default();
        for j in 0..=max_j {
            for (im, &m) in cs.core_indices.iter().enumerate() {
                for &n in &cs.core_indices[im..] {
                    if (m == n && !j.is_multiple_of(2))
                        || !triangle(cs.orbs[m].j, cs.orbs[n].j, j as f64)
                    {
                        continue;
                    }
                    let par_mn = (cs.orbs[m].l + cs.orbs[n].l) % 2;
                    for &e in &cs.virt_indices {
                        if !(par_mn + cs.orbs[e].l + par_v).is_multiple_of(2)
                            || !triangle(cs.orbs[e].j, jv, j as f64)
                        {
                            continue;
                        }
                        let mut val = 0.0;
                        for (ki, &v_orb) in self.ground.ea_sd.singles.iter().enumerate() {
                            let rv = r1[ki];
                            if rv != 0.0 {
                                val += rv * h.ladders.oovv(j, m, n, v_orb, e) / pair_norm(v_orb, e);
                            }
                        }
                        if val != 0.0 {
                            k_oov.insert((j, m, n, e), val);
                        }
                    }
                }
            }
        }
        let mut k_oov_by_h: HashMap<(usize, usize, usize), Vec<(usize, f64)>> = HashMap::default();
        for (&(j, m, n, e), &val) in &k_oov {
            k_oov_by_h.entry((j, m, n)).or_default().push((e, val));
        }
        let get_koov_ord = |j: usize, m: usize, n: usize, e: usize| -> f64 {
            let (lo, hi, sgn) = canon_pair(cs, m, n, j);
            k_oov.get(&(j, lo, hi, e)).map_or(0.0, |&v| sgn * v / pair_norm(m, n))
        };

        let ground = self.ground;
        let odd = &self.odd;
        let j2_of = |orb: usize| (2.0 * cs.orbs[orb].j).round() as u8;

        let t_mb1_0 = prof.then(std::time::Instant::now);
        // M-B1: `X_2^+ X_2^-`
        let x2_ph_p = self.odd.build_x2_ph(x2_p);
        let x2_ph_m = (!sym).then(|| self.odd.build_x2_ph(x2_m));
        let mut mb1 = 0.0;
        let mb1_scale = if sym { 2.0 } else { 1.0 };
        let pairs_2: Vec<(&[f64], &[f64], &HashMap<_, _>)> = if sym {
            vec![(x2_p, x2_p, &x2_ph_p)]
        } else {
            vec![(x2_p, x2_m, &x2_ph_p), (x2_m, x2_p, x2_ph_m.as_ref().unwrap())]
        };
        for (a_x2, b_x2, a_ph) in pairs_2 {
            // `part_c`: `sum_w w_scal * <L_3 | P_3(A, (K_{oov} B)_{1p, w})>`
            for ch in &self.channels {
                let b1_w = eval_koov_2p2h_to_1p(&self.odd, &ch.sector, b_x2, &k_oov, jv);
                let mut p3 = vec![0.0; self.ground.t3_basis.len()];
                let mixed_d = SdtStateCoreDerivative::new(
                    self.ground,
                    &self.odd,
                    &ch.sector,
                    self.vertices.clone(),
                );
                mixed_d.p3_x2_r1_fwd(a_x2, &b1_w, &mut p3);
                mb1 += ch.scalar_weight * solver::dot(l3, &p3);
            }

            // `(a)`: `U_2h_by_p[(jp, a<=b)] -> Vec<(jh, e, val)>`
            let mut u_2h_by_p: HashMap<(usize, usize, usize), HashMap<(usize, usize), f64>> =
                HashMap::default();
            for (di, d) in self.odd.sd.basis.doubles.iter().enumerate() {
                let av = a_x2[di];
                if av == 0.0 {
                    continue;
                }
                for &e in &cs.virt_indices {
                    if let Some(&kv) = k_oov.get(&(d.jh, d.i, d.j, e)) {
                        *u_2h_by_p
                            .entry((d.jp, d.a, d.b))
                            .or_default()
                            .entry((d.jh, e))
                            .or_insert(0.0) += av * kv;
                    }
                }
            }
            let u_2h_lists: HashMap<(usize, usize, usize), Vec<(usize, usize, f64)>> = u_2h_by_p
                .into_iter()
                .map(|(k, m)| {
                    (
                        k,
                        m.into_iter()
                            .filter_map(|((jh, e), v)| (v != 0.0).then_some((jh, e, v)))
                            .collect(),
                    )
                })
                .collect();
            // `(b)`: `U_ph_by_ak[(ax, k)] -> Vec<(n, r, s, val)>`
            let mut u_ph_map: HashMap<(usize, usize), HashMap<(usize, usize, usize), f64>> =
                HashMap::default();
            for (&(r, s, ax, k, e, m), &aph) in a_ph {
                if aph == 0.0 {
                    continue;
                }
                let (je, jm) = (cs.orbs[e].j, cs.orbs[m].j);
                let rf = r as f64;
                for &n in &cs.core_indices {
                    let jn = cs.orbs[n].j;
                    let j_lo = (jm - jn).abs().max((je - jv).abs()).round() as usize;
                    let j_hi = (jm + jn).min(je + jv).round() as usize;
                    let mut sum_j = 0.0;
                    for j in j_lo..=j_hi {
                        let kv = get_koov_ord(j, m, n, e);
                        if kv != 0.0 {
                            sum_j +=
                                ((2 * j + 1) as f64) * wigner6j(je, jm, rf, jn, jv, j as f64) * kv;
                        }
                    }
                    if sum_j != 0.0 {
                        *u_ph_map.entry((ax, k)).or_default().entry((n, r, s)).or_insert(0.0) +=
                            aph * phase(jm + je + rf + 1.0) * sum_j;
                    }
                }
            }
            let u_ph_by_ak: HashMap<(usize, usize), Vec<(usize, usize, usize, f64)>> = u_ph_map
                .into_iter()
                .map(|(k, m)| {
                    (
                        k,
                        m.into_iter()
                            .filter_map(|((n, r, s), v)| (v != 0.0).then_some((n, r, s, v)))
                            .collect(),
                    )
                })
                .collect();

            // Contract `(a)` and `(b)` with `l3` and `b_x2` (parallel with angular caches).
            let jv2 = (2.0 * jv).round() as u8;
            struct Mb1Caches {
                w9a: HashMap<u64, f64>,
                w9b: HashMap<u64, f64>,
                w6x: HashMap<u64, f64>,
                w6s: HashMap<u64, f64>,
            }
            let new_mb1_caches = || Mb1Caches {
                w9a: HashMap::default(),
                w9b: HashMap::default(),
                w6x: HashMap::default(),
                w6s: HashMap::default(),
            };
            let eval_mb1_row = |caches: &mut Mb1Caches,
                                (row, st): (usize, &super::basis::Ea3p2hState)|
             -> f64 {
                let lv = l3[row];
                if lv == 0.0 {
                    return 0.0;
                }
                let mut acc = 0.0;
                let p_tr = &ground.t3_basis.particles[st.p_idx];
                let hp = ground.t3_basis.hole_pairs[st.h_idx];
                let big_p = 0.5 * f64::from(p_tr.j2);
                let jhl = hp.jh as f64;
                for pp in &p_tr.peel {
                    let jp = pp.j as f64;
                    let jc = cs.orbs[pp.spectator].j;
                    let jc2 = j2_of(pp.spectator);
                    // `(a)` (iterate nonzero `u_2h_lists` directly — zero empty probes!)
                    if let Some(u_list) = u_2h_lists.get(&(pp.j, pp.p, pp.q)) {
                        for &(jh, e, uv) in u_list {
                            let je = cs.orbs[e].j;
                            let je2 = j2_of(e);
                            let jhf = jh as f64;
                            if jhf < (je - jv).abs()
                                || jhf > je + jv
                                || jh < pp.j.abs_diff(1)
                                || jh > pp.j + 1
                            {
                                continue;
                            }
                            let jpy_lo = (je - jc).abs().round() as usize;
                            let jpy_hi = (je + jc).round() as usize;
                            let pnec = pair_norm(e, pp.spectator);
                            for jpy in jpy_lo..=jpy_hi {
                                if e == pp.spectator && !jpy.is_multiple_of(2) {
                                    continue;
                                }
                                let (lo, hi, sgn) = canon_pair(cs, e, pp.spectator, jpy);
                                let Some(di) = odd.d_idx(lo, hi, jpy, hp.i, hp.j, hp.jh) else {
                                    continue;
                                };
                                let bv = b_x2[di];
                                if bv == 0.0 {
                                    continue;
                                }
                                let jpyf = jpy as f64;
                                let key = u64::from_le_bytes([
                                    pp.j as u8,
                                    jc2,
                                    p_tr.j2 as u8,
                                    jh as u8,
                                    je2,
                                    jv2,
                                    jpy as u8,
                                    hp.jh as u8,
                                ]);
                                let ang = *caches.w9a.entry(key).or_insert_with(|| {
                                    -phase(big_p + jhf + je + jhl + jpyf)
                                        * hat(big_p)
                                        * hat(jpyf)
                                        * hat(jhf)
                                        / hat(jv)
                                        * wigner9j(jp, jc, big_p, jhf, je, jv, 1.0, jpyf, jhl)
                                });
                                acc += lv * pp.weight * uv * (sgn / pnec) * bv * ang;
                            }
                        }
                    }
                    // `(b)` (iterate nonzero `u_ph_by_ak` directly — skips empty `(n, r, s)`!)
                    let h_legs = pair_legs(cs, hp.i, hp.j, hp.jh);
                    let nh = pair_leg_count(hp.i, hp.j);
                    for &(k_o, l_o, wh) in &h_legs[..nh] {
                        let Some(uph_list) = u_ph_by_ak.get(&(pp.spectator, k_o)) else {
                            continue;
                        };
                        let (jk, jl) = (cs.orbs[k_o].j, cs.orbs[l_o].j);
                        let (jk2, jl2) = (j2_of(k_o), j2_of(l_o));
                        for &(n, r_i, s_i, uv) in uph_list {
                            let jn = cs.orbs[n].j;
                            let jn2 = j2_of(n);
                            let jhy_lo = (jn - jl).abs().round() as usize;
                            let jhy_hi = (jn + jl).round() as usize;
                            let pnnl = pair_norm(n, l_o);
                            let (rf, sf) = (r_i as f64, s_i as f64);
                            for jhy in jhy_lo..=jhy_hi {
                                if n == l_o && !jhy.is_multiple_of(2) {
                                    continue;
                                }
                                let (hlo, hhi, sgn_h) = canon_pair(cs, n, l_o, jhy);
                                let Some(di) = odd.d_idx(pp.p, pp.q, pp.j, hlo, hhi, jhy) else {
                                    continue;
                                };
                                let bv = b_x2[di];
                                if bv == 0.0 {
                                    continue;
                                }
                                let jhyf = jhy as f64;
                                let q2_lo =
                                    ((jp - jl).abs().max((sf - jv).abs()).max((rf - jn).abs())
                                        * 2.0)
                                        .round() as usize;
                                let q2_hi =
                                    ((jp + jl).min(sf + jv).min(rf + jn) * 2.0).round() as usize;
                                let mut s_val = 0.0;
                                for q2 in (q2_lo..=q2_hi).step_by(2) {
                                    let qf = 0.5 * q2 as f64;
                                    let kx = u64::from_le_bytes([
                                        pp.j as u8, jl2, q2 as u8, jn2, jhy as u8, 0, 0, 0,
                                    ]);
                                    let c_x = *caches.w6x.entry(kx).or_insert_with(|| {
                                        phase(jp + jhyf + 1.0)
                                            * hat(jhyf)
                                            * hat(qf)
                                            * wigner6j(jp, jl, qf, jn, 1.0, jhyf)
                                    });
                                    let kl = u64::from_le_bytes([
                                        pp.j as u8,
                                        jc2,
                                        p_tr.j2 as u8,
                                        jl2,
                                        jk2,
                                        hp.jh as u8,
                                        q2 as u8,
                                        s_i as u8,
                                    ]);
                                    let c_l = *caches.w9b.entry(kl).or_insert_with(|| {
                                        phase(jk + jl - jhl)
                                            * hat(big_p)
                                            * hat(jhl)
                                            * hat(qf)
                                            * hat(sf)
                                            * wigner9j(jp, jc, big_p, jl, jk, jhl, qf, sf, jv)
                                    });
                                    let ks = u64::from_le_bytes([
                                        q2 as u8, s_i as u8, jv2, r_i as u8, jn2, 0, 0, 0,
                                    ]);
                                    let s_c = *caches.w6s.entry(ks).or_insert_with(|| {
                                        phase(sf + jv + jn) * hat(rf) / hat(jv)
                                            * wigner6j(qf, sf, jv, rf, jn, 1.0)
                                    });
                                    s_val += uv * c_x * c_l * s_c;
                                }
                                acc += lv * pp.weight * wh * (sgn_h / pnnl) * bv * s_val;
                            }
                        }
                    }
                }
                acc
            };
            #[cfg(not(target_arch = "wasm32"))]
            {
                mb1 += self
                    .ground
                    .t3_basis
                    .states
                    .par_iter()
                    .enumerate()
                    .map_init(new_mb1_caches, eval_mb1_row)
                    .sum::<f64>();
            }
            #[cfg(target_arch = "wasm32")]
            {
                let mut caches = new_mb1_caches();
                mb1 += self
                    .ground
                    .t3_basis
                    .states
                    .iter()
                    .enumerate()
                    .map(|item| eval_mb1_row(&mut caches, item))
                    .sum::<f64>();
            }
        }
        tot += mb1_scale * mb1;
        let t_mb1 = t_mb1_0.map_or(0.0, |t0| t0.elapsed().as_secs_f64() * 1e3);

        let t_mb2_0 = prof.then(std::time::Instant::now);
        // M-B2: `X_1^+ X_3^- + X_1^- X_3^+` (`c0 + d1 - d2 - d3`)
        let sqrt3 = 3.0_f64.sqrt();
        let mb2_scale = if sym { 2.0 } else { 1.0 };
        let pairs_13: Vec<(&[f64], &[f64])> =
            if sym { vec![(x1_p, x3_p)] } else { vec![(x1_p, x3_m), (x1_m, x3_p)] };
        // Precompute `pandya_k[(kph, ix, e, m)]` once (depends only on `k_oov`).
        let mut pandya_k: HashMap<(usize, usize, usize, usize), f64> = HashMap::default();
        let max_kph = (2.0
            * cs.virt_indices
                .iter()
                .map(|&v| cs.orbs[v].j)
                .chain(cs.core_indices.iter().map(|&v| cs.orbs[v].j))
                .fold(0.0_f64, f64::max))
        .round() as usize;
        for kph in 0..=max_kph {
            let kphf = kph as f64;
            for &ix in &cs.core_indices {
                let jix = cs.orbs[ix].j;
                if !triangle(kphf, jix, jv) {
                    continue;
                }
                for &e in &cs.virt_indices {
                    let je = cs.orbs[e].j;
                    for &m in &cs.core_indices {
                        let jm = cs.orbs[m].j;
                        if !triangle(je, jm, kphf)
                            || !(cs.orbs[m].l + cs.orbs[ix].l + cs.orbs[e].l + par_v)
                                .is_multiple_of(2)
                        {
                            continue;
                        }
                        let j_lo = (jm - jix).abs().max((jv - je).abs()).round() as usize;
                        let j_hi = (jm + jix).min(jv + je).round() as usize;
                        let mut s = 0.0;
                        for j in j_lo..=j_hi {
                            let kv = get_koov_ord(j, m, ix, e);
                            if kv != 0.0 {
                                s += ((2 * j + 1) as f64)
                                    * wigner6j(je, jm, kphf, jix, jv, j as f64)
                                    * kv;
                            }
                        }
                        if s != 0.0 {
                            pandya_k.insert(
                                (kph, ix, e, m),
                                s * phase(jix + je + jm + jv) * hat(kphf) / hat(jv),
                            );
                        }
                    }
                }
            }
        }

        let mut mb2 = 0.0;
        for (x1, y3) in pairs_13 {
            if x1.is_empty() || y3.is_empty() {
                continue;
            }
            // c0: connected part of Term 2b (`y3, r1` -> `ch` `2p1h`) with `p3_x1_r2`.
            for ch in &self.channels {
                let jw = j_from_kappa(ch.sector.ea_sd.kappa);
                let lon_vw = longitudinal(1, jv, jw);
                let mut y2_w = vec![0.0; ch.sector.ea_sd.pairs.len()];
                let ch_e2: HashMap<(usize, usize, usize, usize), usize> = ch
                    .sector
                    .ea_sd
                    .pairs
                    .iter()
                    .enumerate()
                    .map(|(i, p)| ((p.i, p.a, p.b, p.jp), i))
                    .collect();
                for (row, st) in self.odd.t3_basis.states.iter().enumerate() {
                    let yv = y3[row];
                    if yv == 0.0 {
                        continue;
                    }
                    let p_tr = &odd.t3_basis.particles[st.p_idx];
                    let h_tr = &odd.t3_basis.holes[st.h_idx];
                    let big_p = 0.5 * f64::from(p_tr.j2);
                    let big_h = 0.5 * f64::from(h_tr.j2);
                    for pp in &p_tr.peel {
                        let jp = pp.j as f64;
                        let jd = cs.orbs[pp.spectator].j;
                        for hh in &h_tr.peel {
                            let Some(&di) = ch_e2.get(&(hh.spectator, pp.p, pp.q, pp.j)) else {
                                continue;
                            };
                            let jh = hh.j as f64;
                            let ji = cs.orbs[hh.spectator].j;
                            for (ki, &v_orb) in self.ground.ea_sd.singles.iter().enumerate() {
                                let rv = r1[ki];
                                if rv == 0.0 {
                                    continue;
                                }
                                let g = h.ladders.oovv(hh.j, hh.p, hh.q, v_orb, pp.spectator)
                                    / pair_norm(v_orb, pp.spectator);
                                if g == 0.0 {
                                    continue;
                                }
                                let jc = cs.orbs[v_orb].j;
                                let c9 = phase(jh + ji - big_h)
                                    * phase(1.0 + jc - jw)
                                    * hat(big_p)
                                    * hat(big_h)
                                    * sqrt3
                                    * hat(jh)
                                    * wigner9j(jp, jd, big_p, ji, jh, big_h, jw, jc, 1.0);
                                y2_w[di] += lon_vw * yv * rv * pp.weight * hh.weight * g * c9;
                            }
                        }
                    }
                }
                let mut p3 = vec![0.0; self.ground.t3_basis.len()];
                let mixed_d = SdtStateCoreDerivative::new(
                    self.ground,
                    &self.odd,
                    &ch.sector,
                    self.vertices.clone(),
                );
                mixed_d.p3_x1_r2_fwd(x1, &y2_w, &mut p3);
                mb2 += ch.scalar_weight * solver::dot(l3, &p3);
            }

            // d1: `h_vec(n) = sum_v fov_x1[(n, v)] * r1(v)` via `eval_h_vec_on_t3_x3`!
            let fov_x1 = self.odd.build_df_ov(x1);
            let mut h_vec = vec![0.0; cs.orbs.len()];
            for &n in &cs.core_indices {
                for (ki, &v_orb) in self.ground.ea_sd.singles.iter().enumerate() {
                    if let Some(&fv) = fov_x1.get(&(n, v_orb)) {
                        h_vec[n] += fv * r1[ki];
                    }
                }
            }
            mb2 += eval_h_vec_on_t3_x3(self.ground, &self.odd, l3, y3, &h_vec);

            // d2: `-sum l3 * y3 * wh * wh_l * x1[(a, ix)] * k_oov[(jh, m, n, a)] * c9`
            let mut y3_by_p: Vec<Vec<(usize, f64)>> =
                vec![Vec::new(); self.odd.t3_basis.particles.len()];
            for (row, st) in self.odd.t3_basis.states.iter().enumerate() {
                if y3[row] != 0.0 {
                    y3_by_p[st.p_idx].push((st.h_idx, y3[row]));
                }
            }
            let jv2 = (2.0 * jv).round() as u8;
            let eval_d2_row = |c9_cache: &mut HashMap<u64, f64>,
                               (row, st): (usize, &super::basis::Ea3p2hState)|
             -> f64 {
                let lv = l3[row];
                if lv == 0.0 {
                    return 0.0;
                }
                let mut acc = 0.0;
                let p_j2 = ground.t3_basis.particles[st.p_idx].j2;
                let big_p = 0.5 * f64::from(p_j2);
                let hp = ground.t3_basis.hole_pairs[st.h_idx];
                let jhl = hp.jh as f64;
                let l_legs = pair_legs(cs, hp.i, hp.j, hp.jh);
                let nl = pair_leg_count(hp.i, hp.j);
                for &(hi_y, yv) in &y3_by_p[st.p_idx] {
                    let h_tr = &odd.t3_basis.holes[hi_y];
                    let big_h = 0.5 * f64::from(h_tr.j2);
                    for hh in &h_tr.peel {
                        let jh = hh.j as f64;
                        let jhs = cs.orbs[hh.spectator].j;
                        let jhs2 = j2_of(hh.spectator);
                        let Some(k_list) = k_oov_by_h.get(&(hh.j, hh.p, hh.q)) else {
                            continue;
                        };
                        for &(ix, hs_l, wh_l) in &l_legs[..nl] {
                            if hs_l != hh.spectator {
                                continue;
                            }
                            let jix = cs.orbs[ix].j;
                            let jix2 = j2_of(ix);
                            for &(a, kv) in k_list {
                                let Some(si) = odd.s_idx(a, ix) else {
                                    continue;
                                };
                                let xv = x1[si];
                                if xv == 0.0 {
                                    continue;
                                }
                                let ja = cs.orbs[a].j;
                                let key = u64::from_le_bytes([
                                    hh.j as u8,
                                    jhs2,
                                    h_tr.j2 as u8,
                                    j2_of(a),
                                    jix2,
                                    jv2,
                                    hp.jh as u8,
                                    p_j2 as u8,
                                ]);
                                let c9 = *c9_cache.entry(key).or_insert_with(|| {
                                    phase(jh + jhs + ja + jix + big_p)
                                        * hat(jh)
                                        * hat(big_h)
                                        * hat(jhl)
                                        / hat(jv)
                                        * wigner9j(jh, jhs, big_h, ja, jix, 1.0, jv, jhl, big_p)
                                });
                                acc -= lv * yv * hh.weight * wh_l * xv * kv * c9;
                            }
                        }
                    }
                }
                acc
            };
            #[cfg(not(target_arch = "wasm32"))]
            {
                mb2 += self
                    .ground
                    .t3_basis
                    .states
                    .par_iter()
                    .enumerate()
                    .map_init(HashMap::<u64, f64>::default, eval_d2_row)
                    .sum::<f64>();
            }
            #[cfg(target_arch = "wasm32")]
            {
                let mut c9_cache = HashMap::<u64, f64>::default();
                mb2 += self
                    .ground
                    .t3_basis
                    .states
                    .iter()
                    .enumerate()
                    .map(|item| eval_d2_row(&mut c9_cache, item))
                    .sum::<f64>();
            }

            let t_d3_0 = prof.then(std::time::Instant::now);
            // d3: factorized `pandya_k + y3_ph -> z_d3 -> l3` (`-` sign verified in Python!)
            type Y3PhKey = (usize, usize, usize, usize, usize, usize, usize, usize, usize, usize);
            let build_y3_ph =
                |(mut map, mut w9_cache): (HashMap<Y3PhKey, f64>, HashMap<u64, f64>),
                 (row, st): (usize, &super::basis::CoreT3State)| {
                    let yv = y3[row];
                    if yv == 0.0 {
                        return (map, w9_cache);
                    }
                    let p_tr = &odd.t3_basis.particles[st.p_idx];
                    let h_tr = &odd.t3_basis.holes[st.h_idx];
                    let py = 0.5 * f64::from(p_tr.j2);
                    let hy = 0.5 * f64::from(h_tr.j2);
                    let h_py_hy = hat(py) * hat(hy);
                    for pp in &p_tr.peel {
                        let je = cs.orbs[pp.spectator].j;
                        let je2 = j2_of(pp.spectator);
                        for hh in &h_tr.peel {
                            let jm = cs.orbs[hh.spectator].j;
                            let jm2 = j2_of(hh.spectator);
                            let j0_lo = pp.j.abs_diff(hh.j);
                            let j0_hi = pp.j + hh.j;
                            let kp_lo0 = (je - jm).abs().round() as usize;
                            let kp_hi0 = (je + jm).round() as usize;
                            let yph_w = yv * pp.weight * hh.weight;
                            for j0 in j0_lo..=j0_hi {
                                let kp_lo = kp_lo0.max(j0.abs_diff(1));
                                let kp_hi = kp_hi0.min(j0 + 1);
                                for kph in kp_lo..=kp_hi {
                                    let key = u64::from_le_bytes([
                                        pp.j as u8,
                                        je2,
                                        p_tr.j2 as u8,
                                        hh.j as u8,
                                        jm2,
                                        h_tr.j2 as u8,
                                        j0 as u8,
                                        kph as u8,
                                    ]);
                                    let w9 = *w9_cache.entry(key).or_insert_with(|| {
                                        h_py_hy
                                            * hat(j0 as f64)
                                            * hat(kph as f64)
                                            * wigner9j(
                                                pp.j as f64,
                                                je,
                                                py,
                                                hh.j as f64,
                                                jm,
                                                hy,
                                                j0 as f64,
                                                kph as f64,
                                                1.0,
                                            )
                                    });
                                    if w9 != 0.0 {
                                        *map.entry((
                                            j0,
                                            kph,
                                            pp.p,
                                            pp.q,
                                            pp.j,
                                            hh.p,
                                            hh.q,
                                            hh.j,
                                            pp.spectator,
                                            hh.spectator,
                                        ))
                                        .or_insert(0.0) += yph_w * w9;
                                    }
                                }
                            }
                        }
                    }
                    (map, w9_cache)
                };
            #[cfg(not(target_arch = "wasm32"))]
            let y3_ph: HashMap<Y3PhKey, f64> = self
                .odd
                .t3_basis
                .states
                .par_iter()
                .enumerate()
                .fold(|| (HashMap::default(), HashMap::default()), build_y3_ph)
                .map(|(m, _)| m)
                .reduce(HashMap::default, |mut a, b| {
                    for (k, v) in b {
                        *a.entry(k).or_insert(0.0) += v;
                    }
                    a
                });
            #[cfg(target_arch = "wasm32")]
            let y3_ph: HashMap<Y3PhKey, f64> = self
                .odd
                .t3_basis
                .states
                .iter()
                .enumerate()
                .fold((HashMap::default(), HashMap::default()), build_y3_ph)
                .0;
            type Zd3Key = (usize, usize, usize, usize, usize, usize, usize, usize);
            let mut pandya_by_kph_em: HashMap<(usize, usize, usize), Vec<(usize, f64)>> =
                HashMap::default();
            for (&(kph, ix, e, m), &pk) in &pandya_k {
                pandya_by_kph_em.entry((kph, e, m)).or_default().push((ix, pk));
            }
            let mut x1_by_i: HashMap<usize, Vec<(usize, f64)>> = HashMap::default();
            for (si, s) in odd.sd.basis.singles.iter().enumerate() {
                let xv = x1[si];
                if xv != 0.0 {
                    x1_by_i.entry(s.i).or_default().push((s.a, xv));
                }
            }
            let build_zd3_batch =
                |(mut map, mut w6_cache): (HashMap<Zd3Key, f64>, HashMap<u64, f64>),
                 ((j0, kph, p, q, jp, il, jl, jhl, e, m), yph): (Y3PhKey, f64)| {
                    if let Some(pks) = pandya_by_kph_em.get(&(kph, e, m)) {
                        let j0f = j0 as f64;
                        let kphf = kph as f64;
                        for &(ix, pk) in pks {
                            let Some(x1s) = x1_by_i.get(&ix) else {
                                continue;
                            };
                            let jix = cs.orbs[ix].j;
                            let jix2 = j2_of(ix);
                            for &(a, xv) in x1s {
                                let ja = cs.orbs[a].j;
                                if !triangle(j0f, ja, jv) {
                                    continue;
                                }
                                let key = u64::from_le_bytes([
                                    j0 as u8,
                                    kph as u8,
                                    jix2,
                                    j2_of(a),
                                    jv2,
                                    0,
                                    0,
                                    0,
                                ]);
                                let w1 = *w6_cache.entry(key).or_insert_with(|| {
                                    phase(kphf + ja + jv) * wigner6j(j0f, kphf, 1.0, jix, ja, jv)
                                });
                                if w1 != 0.0 {
                                    *map.entry((j0, p, q, jp, il, jl, jhl, a)).or_insert(0.0) +=
                                        yph * xv * w1 * pk;
                                }
                            }
                        }
                    }
                    (map, w6_cache)
                };
            #[cfg(not(target_arch = "wasm32"))]
            let z_d3: HashMap<Zd3Key, f64> = y3_ph
                .into_iter()
                .collect::<Vec<_>>()
                .into_par_iter()
                .fold(|| (HashMap::default(), HashMap::default()), build_zd3_batch)
                .map(|(m, _)| m)
                .reduce(HashMap::default, |mut a, b| {
                    for (k, v) in b {
                        *a.entry(k).or_insert(0.0) += v;
                    }
                    a
                });
            #[cfg(target_arch = "wasm32")]
            let z_d3: HashMap<Zd3Key, f64> =
                y3_ph.into_iter().fold((HashMap::default(), HashMap::default()), build_zd3_batch).0;
            for (row, st) in self.ground.t3_basis.states.iter().enumerate() {
                let lv = l3[row];
                if lv == 0.0 {
                    continue;
                }
                let p_tr = &self.ground.t3_basis.particles[st.p_idx];
                let hp = self.ground.t3_basis.hole_pairs[st.h_idx];
                let pl = 0.5 * f64::from(p_tr.j2);
                let jhl = hp.jh as f64;
                for pp in &p_tr.peel {
                    let ja = cs.orbs[pp.spectator].j;
                    let jpf = pp.j as f64;
                    let j0_lo = (jpf - jhl).abs().max((ja - jv).abs()).round() as usize;
                    let j0_hi = (jpf + jhl).min(ja + jv).round() as usize;
                    for j0 in j0_lo..=j0_hi {
                        let Some(&zv) =
                            z_d3.get(&(j0, pp.p, pp.q, pp.j, hp.i, hp.j, hp.jh, pp.spectator))
                        else {
                            continue;
                        };
                        let j0f = j0 as f64;
                        let c_l = phase(2.0 * jpf + 3.0 * ja - pl + jhl + j0f)
                            * hat(pl)
                            * hat(j0f)
                            * wigner6j(ja, jpf, pl, jhl, jv, j0f);
                        mb2 -= lv * pp.weight * c_l * zv;
                    }
                }
            }
            if let Some(td0) = t_d3_0 {
                eprintln!("[sdt-prof] miracle_d3={:.1}", td0.elapsed().as_secs_f64() * 1e3);
            }
        }
        tot += mb2_scale * mb2;
        if prof {
            let t_mb2 = t_mb2_0.map_or(0.0, |t0| t0.elapsed().as_secs_f64() * 1e3);
            eprintln!(
                "[sdt-prof] miracle inact_len={} inact_p3={t_inact_p3:.1} eval_q3={t_eval_q3:.1} m_a={t_ma:.1} m_b1={t_mb1:.1} m_b2={t_mb2:.1}",
                self.inact_core_t3.len()
            );
        }
        tot
    }
}

// ---------------------------------------------------------------------------
// Shared helper routines
// ---------------------------------------------------------------------------

#[allow(dead_code)]
fn check_linear_residual(ax: &[f64], rhs: &[f64], label: &str) -> Result<()> {
    let residual = ax.iter().zip(rhs).map(|(a, b)| (a - b).abs()).fold(0.0_f64, f64::max);
    let scale = rhs.iter().map(|v| v.abs()).fold(1.0_f64, f64::max);
    ensure!(residual <= 2e-12 * scale, "{label} residual {residual:e} Ha");
    Ok(())
}

/// Helper `P1`: project `X_1(1-) Y_2(1-)` onto a scalar `(0+)` `CoreT3Basis`.
fn p3_core_x1_y2(
    t3_basis: &CoreT3Basis,
    odd: &SdtSector<'_>,
    x1: &[f64],
    y2: &[f64],
    out: &mut [f64],
) {
    if t3_basis.is_empty() || x1.is_empty() || y2.is_empty() {
        return;
    }
    let h = odd.hbar();
    let cs = h.cs;
    let nv = cs.virt_indices.len();
    let nc = cs.core_indices.len();
    let mut x1_mat = vec![0.0_f64; nv * nc];
    for (si, s) in odd.sd.basis.singles.iter().enumerate() {
        let xv = x1[si];
        if xv != 0.0 {
            x1_mat[h.pos[s.a] * nc + h.pos[s.i]] = xv;
        }
    }
    let j2_of = |orb: usize| (2.0 * cs.orbs[orb].j).round() as u8;
    let pref = -1.0 / 3.0_f64.sqrt();
    let eval_row = |w9_cache: &mut FastMap<u64, f64>, st: &super::basis::CoreT3State| -> f64 {
        let p_tr = &t3_basis.particles[st.p_idx];
        let h_tr = &t3_basis.holes[st.h_idx];
        let big_p = 0.5 * f64::from(p_tr.j2);
        let big_h = 0.5 * f64::from(h_tr.j2);
        let h_ph = pref * hat(big_p) * hat(big_h) * 3.0;
        let mut acc = 0.0;
        for pp in &p_tr.peel {
            let jr = cs.orbs[pp.spectator].j;
            let jr2 = j2_of(pp.spectator);
            let xr_base = h.pos[pp.spectator] * nc;
            for hh in &h_tr.peel {
                let xv = x1_mat[xr_base + h.pos[hh.spectator]];
                if xv == 0.0 {
                    continue;
                }
                let Some(di) = odd.d_idx(pp.p, pp.q, pp.j, hh.p, hh.q, hh.j) else {
                    continue;
                };
                let yv = y2[di];
                if yv == 0.0 {
                    continue;
                }
                let jha = cs.orbs[hh.spectator].j;
                let key = u64::from_le_bytes([
                    pp.j as u8,
                    jr2,
                    p_tr.j2 as u8,
                    hh.j as u8,
                    j2_of(hh.spectator),
                    h_tr.j2 as u8,
                    0,
                    0,
                ]);
                let w9 = *w9_cache.entry(key).or_insert_with(|| {
                    wigner9j(pp.j as f64, jr, big_p, hh.j as f64, jha, big_h, 1.0, 1.0, 0.0)
                });
                acc += h_ph * pp.weight * hh.weight * w9 * xv * yv;
            }
        }
        acc
    };
    #[cfg(not(target_arch = "wasm32"))]
    out.par_iter_mut().zip(t3_basis.states.par_iter()).for_each_init(
        FastMap::default,
        |cache, (dst, st)| {
            *dst += eval_row(cache, st);
        },
    );
    #[cfg(target_arch = "wasm32")]
    {
        let mut cache = FastMap::default();
        for (dst, st) in out.iter_mut().zip(t3_basis.states.iter()) {
            *dst += eval_row(&mut cache, st);
        }
    }
}

/// Block `2a` forward: `⟨L_2(0+) | o_ov(1-) | X_3(1-)⟩` (`o_ov` = `z_dress` or `fov_x1`).
fn add_2a_fwd(
    even: &SdtSector<'_>,
    odd: &SdtSector<'_>,
    o_ov: &Mat<f64>,
    x3: &[f64],
    out_even_sd: &mut [f64],
) {
    if odd.t3_basis.is_empty() {
        return;
    }
    let cs = odd.hbar().cs;
    let ns = even.sd.basis.singles.len();
    for (row, st) in odd.t3_basis.states.iter().enumerate() {
        let xv = x3[row];
        if xv == 0.0 {
            continue;
        }
        let p_tr = &odd.t3_basis.particles[st.p_idx];
        let h_tr = &odd.t3_basis.holes[st.h_idx];
        let big_p = 0.5 * f64::from(p_tr.j2);
        let big_h = 0.5 * f64::from(h_tr.j2);
        let h_ph = hat(big_p) * hat(big_h);
        for pp in &p_tr.peel {
            let jr = cs.orbs[pp.spectator].j;
            for hh in &h_tr.peel {
                if pp.j != hh.j {
                    continue;
                }
                let Some(di) = even.d_idx(pp.p, pp.q, pp.j, hh.p, hh.q, hh.j) else {
                    continue;
                };
                let zv = o_ov[(hh.spectator, pp.spectator)];
                if zv == 0.0 {
                    continue;
                }
                let jha = cs.orbs[hh.spectator].j;
                let w9 = wigner9j(pp.j as f64, jr, big_p, pp.j as f64, jha, big_h, 0.0, 1.0, 1.0);
                out_even_sd[ns + di] +=
                    xv * pp.weight * hh.weight * h_ph * w9 * phase(jr - jha) * zv;
            }
        }
    }
}

/// Block `2a` transpose: row dotted with `X_3(1-)` from `vec0_2`.
fn add_2a_adj(
    even: &SdtSector<'_>,
    odd: &SdtSector<'_>,
    o_ov: &Mat<f64>,
    vec0_2: &[f64],
    out_odd_3: &mut [f64],
) {
    if odd.t3_basis.is_empty() {
        return;
    }
    let cs = odd.hbar().cs;
    for (row, st) in odd.t3_basis.states.iter().enumerate() {
        let p_tr = &odd.t3_basis.particles[st.p_idx];
        let h_tr = &odd.t3_basis.holes[st.h_idx];
        let big_p = 0.5 * f64::from(p_tr.j2);
        let big_h = 0.5 * f64::from(h_tr.j2);
        let h_ph = hat(big_p) * hat(big_h);
        let mut acc = 0.0;
        for pp in &p_tr.peel {
            let jr = cs.orbs[pp.spectator].j;
            for hh in &h_tr.peel {
                if pp.j != hh.j {
                    continue;
                }
                let Some(di) = even.d_idx(pp.p, pp.q, pp.j, hh.p, hh.q, hh.j) else {
                    continue;
                };
                let lv = vec0_2[di];
                if lv == 0.0 {
                    continue;
                }
                let zv = o_ov[(hh.spectator, pp.spectator)];
                if zv == 0.0 {
                    continue;
                }
                let jha = cs.orbs[hh.spectator].j;
                let w9 = wigner9j(pp.j as f64, jr, big_p, pp.j as f64, jha, big_h, 0.0, 1.0, 1.0);
                acc += lv * pp.weight * hh.weight * h_ph * w9 * phase(jr - jha) * zv;
            }
        }
        out_odd_3[row] += acc;
    }
}

/// Shared helper for `6c-3` and `M-B2(d1)`: `h_vec(m)` on `L_3 * X_3(1-)`.
fn eval_h_vec_on_t3_x3(
    ground: &EaSdtHamiltonian<'_>,
    odd: &SdtSector<'_>,
    l3: &[f64],
    x3: &[f64],
    h_vec: &[f64],
) -> f64 {
    let cs = odd.hbar().cs;
    let jv = j_from_kappa(ground.ea_sd.kappa);
    let sqrt3 = 3.0_f64.sqrt();
    let mut x3_by_p: Vec<Vec<(usize, f64)>> = vec![Vec::new(); odd.t3_basis.particles.len()];
    for (row, st) in odd.t3_basis.states.iter().enumerate() {
        if x3[row] != 0.0 {
            x3_by_p[st.p_idx].push((st.h_idx, x3[row]));
        }
    }
    let mut acc = 0.0;
    for (row, st) in ground.t3_basis.states.iter().enumerate() {
        let lv = l3[row];
        if lv == 0.0 {
            continue;
        }
        let big_p = 0.5 * f64::from(ground.t3_basis.particles[st.p_idx].j2);
        let hp = ground.t3_basis.hole_pairs[st.h_idx];
        let jh = hp.jh as f64;
        for &(hi, xv) in &x3_by_p[st.p_idx] {
            let h_tr = &odd.t3_basis.holes[hi];
            let big_h = 0.5 * f64::from(h_tr.j2);
            for hh in &h_tr.peel {
                if (hh.p, hh.q, hh.j) != (hp.i, hp.j, hp.jh) {
                    continue;
                }
                let hv = h_vec[hh.spectator];
                if hv == 0.0 {
                    continue;
                }
                let jm = cs.orbs[hh.spectator].j;
                acc += lv * xv * hh.weight * hv * phase(big_p + jh + jv + 1.0) * hat(big_h)
                    / (sqrt3 * hat(jv))
                    * wigner6j(big_p, jh, jv, jm, 1.0, big_h);
            }
        }
    }
    acc
}

/// Block 2: `core_left_dipole_sdt(even, odd, vec0, include_ref, z_dress)` row dotted with `X(1-)`.
fn core_left_dipole_sdt(
    even: &SdtSector<'_>,
    odd: &SdtSector<'_>,
    vec0: &[f64],
    include_ref: bool,
    z_dress: &Mat<f64>,
) -> Vec<f64> {
    let h = odd.hbar();
    let cs = h.cs;
    let ns_e = even.sd.basis.singles.len();
    let n_sd_e = even.sd_dim();
    let ns_o = odd.sd.basis.singles.len();
    let n_sd_o = odd.sd_dim();
    let (vec0_sd, vec0_3) = vec0.split_at(n_sd_e);
    let vec0_2 = &vec0_sd[ns_e..];

    let mut out = vec![0.0; odd.dimension()];
    let (odd_drive, sd_left) = dipole::vectors_with(&even.sd, &odd.sd, vec0_sd, z_dress);
    if include_ref {
        out[..n_sd_o].copy_from_slice(&sd_left);
    } else {
        let zero_e = vec![0.0; n_sd_e];
        let (_, ref_left) = dipole::vectors_with(&even.sd, &odd.sd, &zero_e, z_dress);
        for ((dst, &l), &r) in out[..n_sd_o].iter_mut().zip(&sd_left).zip(&ref_left) {
            *dst = l - r;
        }
    }

    if !odd.t3_basis.is_empty() {
        // 2a: `<L_2(0+) | D'_{ov} | X_3(1-)>`
        add_2a_adj(even, odd, z_dress, vec0_2, &mut out[n_sd_o..]);
        // 2b: `<L_3(0+) | D'_{vv} - D'_{hh} | X_3(1-)>` via Adjoint-Swap Identity!
        if !vec0_3.is_empty() {
            odd.add_1b_on_scalar_t3(
                vec0_3,
                |rb, rc| phase(cs.orbs[rc].j - cs.orbs[rb].j) * z_dress[(rc, rb)],
                |hc, hb| phase(cs.orbs[hb].j - cs.orbs[hc].j) * z_dress[(hb, hc)],
                &mut out[n_sd_o..],
            );
        }
    }

    if !even.t3_basis.is_empty() && !vec0_3.is_empty() {
        let sqrt3 = 3.0_f64.sqrt();
        // 2c disconnected: `P1` transpose w.r.t. `y2` using `odd_drive[..ns_o]` and `vec0_3`.
        // 2d disconnected: `P1` transpose w.r.t. `x1` using `odd_drive[ns_o..]` and `vec0_3`.
        for (row, st) in even.t3_basis.states.iter().enumerate() {
            let lv = vec0_3[row];
            if lv == 0.0 {
                continue;
            }
            let p_tr = &even.t3_basis.particles[st.p_idx];
            let h_tr = &even.t3_basis.holes[st.h_idx];
            let big_p = 0.5 * f64::from(p_tr.j2);
            let big_h = 0.5 * f64::from(h_tr.j2);
            let h_ph = (-1.0 / sqrt3) * hat(big_p) * hat(big_h) * 3.0;
            for pp in &p_tr.peel {
                let jr = cs.orbs[pp.spectator].j;
                for hh in &h_tr.peel {
                    let Some(si) = odd.s_idx(pp.spectator, hh.spectator) else {
                        continue;
                    };
                    let Some(di) = odd.d_idx(pp.p, pp.q, pp.j, hh.p, hh.q, hh.j) else {
                        continue;
                    };
                    let jha = cs.orbs[hh.spectator].j;
                    let w9 =
                        wigner9j(pp.j as f64, jr, big_p, hh.j as f64, jha, big_h, 1.0, 1.0, 0.0);
                    let fac = lv * h_ph * pp.weight * hh.weight * w9;
                    out[ns_o + di] += fac * odd_drive[si];
                    out[si] += fac * odd_drive[ns_o + di];
                }
            }
        }

        // 2c connected: `[[D'_{ov}, T_2], X_2]`, `= -p + h`.
        for (row, st) in even.t3_basis.states.iter().enumerate() {
            let lv = vec0_3[row];
            if lv == 0.0 {
                continue;
            }
            let p_tr = &even.t3_basis.particles[st.p_idx];
            let h_tr = &even.t3_basis.holes[st.h_idx];
            let big_p = 0.5 * f64::from(p_tr.j2);
            let h_p_s3 = hat(big_p) / sqrt3;
            for pp in &p_tr.peel {
                let (jp, a) = (pp.j as f64, pp.spectator);
                let ja = cs.orbs[a].j;
                for hh in &h_tr.peel {
                    let (jh, k) = (hh.j as f64, hh.spectator);
                    let jk = cs.orbs[k].j;
                    let pref = lv * pp.weight * hh.weight * h_p_s3;
                    // `p`: `D'_{ov}` kills particle `e` of `T_2(hh.j; a, e, hh.p, hh.q)` and hole `m` of `X_2(pp.p, pp.q, jp; m, k, jhx)`.
                    for &e in &cs.virt_indices {
                        let je = cs.orbs[e].j;
                        if (a == e && !hh.j.is_multiple_of(2)) || !triangle(ja, je, jh) {
                            continue;
                        }
                        let t2v = hat(jh) * h.ladders.t2(hh.j, a, e, hh.p, hh.q) / pair_norm(a, e);
                        if t2v == 0.0 {
                            continue;
                        }
                        let w6_1 = wigner6j(jp, ja, big_p, jh, jk, je);
                        if w6_1 == 0.0 {
                            continue;
                        }
                        for &m in &cs.core_indices {
                            let zme = z_dress[(m, e)];
                            if zme == 0.0 {
                                continue;
                            }
                            let jm = cs.orbs[m].j;
                            let jhx_lo = (jm - jk).abs().round() as usize;
                            let jhx_hi = (jm + jk).round() as usize;
                            let pnmk = pair_norm(m, k);
                            for jhx in jhx_lo..=jhx_hi {
                                if m == k && !jhx.is_multiple_of(2) {
                                    continue;
                                }
                                let (mh_lo, mh_hi, sgn_h) = canon_pair(cs, m, k, jhx);
                                let Some(di) = odd.d_idx(pp.p, pp.q, pp.j, mh_lo, mh_hi, jhx)
                                else {
                                    continue;
                                };
                                let jhxf = jhx as f64;
                                let ang = phase(jp + je + jm + jhxf)
                                    * hat(jhxf)
                                    * w6_1
                                    * wigner6j(jp, jk, je, jm, 1.0, jhxf);
                                out[ns_o + di] += pref * zme * t2v * (sgn_h / pnmk) * ang;
                            }
                        }
                    }
                    // `h`: `D'_{ov}` kills hole `m` of `T_2(pp.j; pp.p, pp.q, m, k)` and particle `e` of `X_2(e, a, jpx; hh.p, hh.q, jh)`.
                    for &m in &cs.core_indices {
                        let jm = cs.orbs[m].j;
                        if (m == k && !pp.j.is_multiple_of(2)) || !triangle(jm, jk, jp) {
                            continue;
                        }
                        let t2v = hat(jp) * h.ladders.t2(pp.j, pp.p, pp.q, m, k) / pair_norm(m, k);
                        if t2v == 0.0 {
                            continue;
                        }
                        let w6_1 = wigner6j(jh, jk, big_p, jp, ja, jm);
                        if w6_1 == 0.0 {
                            continue;
                        }
                        for &e in &cs.virt_indices {
                            let zme = z_dress[(m, e)];
                            if zme == 0.0 {
                                continue;
                            }
                            let je = cs.orbs[e].j;
                            let jpx_lo = (je - ja).abs().round() as usize;
                            let jpx_hi = (je + ja).round() as usize;
                            let pnea = pair_norm(e, a);
                            for jpx in jpx_lo..=jpx_hi {
                                if e == a && !jpx.is_multiple_of(2) {
                                    continue;
                                }
                                let (ep_lo, ep_hi, sgn_p) = canon_pair(cs, e, a, jpx);
                                let Some(di) = odd.d_idx(ep_lo, ep_hi, jpx, hh.p, hh.q, hh.j)
                                else {
                                    continue;
                                };
                                let jpxf = jpx as f64;
                                let ang = phase(jk + jp + jm)
                                    * hat(jpxf)
                                    * w6_1
                                    * wigner6j(jh, ja, jm, je, 1.0, jpxf);
                                out[ns_o + di] += pref * zme * t2v * (sgn_p / pnea) * ang;
                            }
                        }
                    }
                }
            }
        }

        // 2d connected: `[[D'_{ov}, T_3], X_1]` via scalar 1-body `(rho_vv, rho_hh)`.
        if even.has_core_t3() {
            let core_b = even.core_t3_basis();
            let t3 = even.core_t3();
            let mut l_by_h: Vec<Vec<(usize, f64)>> = vec![Vec::new(); core_b.holes.len()];
            let mut l_by_p: Vec<Vec<(usize, f64)>> = vec![Vec::new(); core_b.particles.len()];
            for (row, st) in core_b.states.iter().enumerate() {
                if vec0_3[row] != 0.0 {
                    l_by_h[st.h_idx].push((st.p_idx, vec0_3[row]));
                    l_by_p[st.p_idx].push((st.h_idx, vec0_3[row]));
                }
            }
            let mut rho_vv: HashMap<(usize, usize), f64> = HashMap::default();
            let mut rho_hh: HashMap<(usize, usize), f64> = HashMap::default();
            for (row, st) in core_b.states.iter().enumerate() {
                let tv = t3[row];
                if tv == 0.0 {
                    continue;
                }
                let p_k = &core_b.particles[st.p_idx];
                let h_k = &core_b.holes[st.h_idx];
                for &(pi_b, lv) in &l_by_h[st.h_idx] {
                    let p_b = &core_b.particles[pi_b];
                    if p_b.j2 != p_k.j2 {
                        continue;
                    }
                    for pb in &p_b.peel {
                        for pk in &p_k.peel {
                            if (pb.p, pb.q, pb.j) == (pk.p, pk.q, pk.j)
                                && cs.orbs[pb.spectator].kappa == cs.orbs[pk.spectator].kappa
                            {
                                *rho_vv.entry((pb.spectator, pk.spectator)).or_insert(0.0) +=
                                    lv * tv * pb.weight * pk.weight;
                            }
                        }
                    }
                }
                for &(hi_b, lv) in &l_by_p[st.p_idx] {
                    let h_b = &core_b.holes[hi_b];
                    if h_b.j2 != h_k.j2 {
                        continue;
                    }
                    for hb in &h_b.peel {
                        for hk in &h_k.peel {
                            if (hb.p, hb.q, hb.j) == (hk.p, hk.q, hk.j)
                                && cs.orbs[hb.spectator].kappa == cs.orbs[hk.spectator].kappa
                            {
                                *rho_hh.entry((hk.spectator, hb.spectator)).or_insert(0.0) +=
                                    lv * tv * hb.weight * hk.weight;
                            }
                        }
                    }
                }
            }
            for (&(a, e), &rv) in &rho_vv {
                let ja = cs.orbs[a].j;
                for &m in &cs.core_indices {
                    if let Some(si) = odd.s_idx(a, m) {
                        let jm = cs.orbs[m].j;
                        out[si] -=
                            rv * z_dress[(m, e)] * phase(ja - jm) / (sqrt3 * (2.0 * ja + 1.0));
                    }
                }
            }
            for (&(m, i), &rh) in &rho_hh {
                let ji = cs.orbs[i].j;
                for &e in &cs.virt_indices {
                    if let Some(si) = odd.s_idx(e, i) {
                        let je = cs.orbs[e].j;
                        out[si] -=
                            rh * z_dress[(m, e)] * phase(je - ji) / (sqrt3 * (2.0 * ji + 1.0));
                    }
                }
            }
        }
    }
    out
}

/// Block 4: `curvature_sdt(even, odd, inact_core_t3, q3_inact, z, x, y) = <Z | (Hbar - E_0) Q_core(X Y |0>)>`.
fn curvature_sdt(
    even: &SdtSector<'_>,
    odd: &SdtSector<'_>,
    inact_core_t3: &CoreT3Basis,
    q3_inact: Option<&[f64]>,
    z: &[f64],
    x: &[f64],
    y: &[f64],
) -> Result<f64> {
    curvature_sdt_impl(even, odd, inact_core_t3, q3_inact, z, None, x, y).map(|(a, _)| a)
}

/// Evaluate `curvature_sdt` for two adjoint vectors `(z_a, z_b)` in a single pass.
fn curvature_sdt_pair(
    even: &SdtSector<'_>,
    odd: &SdtSector<'_>,
    inact_core_t3: &CoreT3Basis,
    q3_inact: Option<&[f64]>,
    z_a: &[f64],
    z_b: &[f64],
    x: &[f64],
    y: &[f64],
) -> Result<(f64, f64)> {
    curvature_sdt_impl(even, odd, inact_core_t3, q3_inact, z_a, Some(z_b), x, y)
}

fn curvature_sdt_impl(
    even: &SdtSector<'_>,
    odd: &SdtSector<'_>,
    inact_core_t3: &CoreT3Basis,
    q3_inact: Option<&[f64]>,
    z_a: &[f64],
    z_b: Option<&[f64]>,
    x: &[f64],
    y: &[f64],
) -> Result<(f64, f64)> {
    let h = odd.hbar();
    let cs = h.cs;
    let ns_e = even.sd.basis.singles.len();
    let n_sd_e = even.sd_dim();
    let ns_o = odd.sd.basis.singles.len();
    let n_sd_o = odd.sd_dim();
    let (za_sd, za3) = z_a.split_at(n_sd_e);
    let za2 = &za_sd[ns_e..];
    let zb_split = z_b.map(|z| z.split_at(n_sd_e));
    let zb2 = zb_split.map(|(sd, _)| &sd[ns_e..]);
    let zb3 = zb_split.map(|(_, t3)| t3);
    let (x_sd, x3) = x.split_at(n_sd_o);
    let (x1, x2) = x_sd.split_at(ns_o);
    let (y_sd, y3) = y.split_at(n_sd_o);
    let (y1, y2) = y_sd.split_at(ns_o);
    let sym = std::ptr::eq(x, y) || x == y;
    let sym_scale = if sym { 2.0 } else { 1.0 };

    let prof = super::sdt_prof();
    let tc_0 = prof.then(std::time::Instant::now);
    // C0: CCSD curvature.
    let mut tot_a = curvature::correction(&even.sd, &odd.sd, za_sd, x_sd, y_sd)?;
    let mut tot_b = match zb_split {
        Some((zb_sd, _)) => curvature::correction(&even.sd, &odd.sd, zb_sd, x_sd, y_sd)?,
        None => 0.0,
    };
    let tc_c0 = prof.then(std::time::Instant::now);

    let h3 = odd.h3();
    // C1: `-<Z_SD | Hbar_{SD,3} | P1(X_1 Y_2 + Y_1 X_2)>`.
    if !even.t3_basis.is_empty() {
        let mut p3_xy = vec![0.0; even.t3_basis.len()];
        p3_core_x1_y2(&even.t3_basis, odd, x1, y2, &mut p3_xy);
        if sym {
            for v in &mut p3_xy {
                *v *= 2.0;
            }
        } else {
            p3_core_x1_y2(&even.t3_basis, odd, y1, x2, &mut p3_xy);
        }
        let h_sd_p3 = h3.apply_sd_from_3_core(&even.sd.basis, &even.t3_basis, &p3_xy);
        tot_a -= solver::dot(za_sd, &h_sd_p3);
        if let Some((zb_sd, _)) = zb_split {
            tot_b -= solver::dot(zb_sd, &h_sd_p3);
        }
    }
    let tc_c1 = prof.then(std::time::Instant::now);

    // 4a: `<Z_2(0+) | G_{oovv} | X_1 Y_3 + Y_1 X_3>`.
    if !odd.t3_basis.is_empty() {
        let (a1, b1) = piece_4a_pair(even, odd, za2, zb2, x1, y3);
        tot_a += sym_scale * a1;
        tot_b += sym_scale * b1;
        if !sym {
            let (a2, b2) = piece_4a_pair(even, odd, za2, zb2, y1, x3);
            tot_a += a2;
            tot_b += b2;
        }
    }
    let tc_4a = prof.then(std::time::Instant::now);

    let has_z3 = !za3.is_empty() || zb3.is_some_and(|v| !v.is_empty());
    if even.t3_basis.is_empty() || !has_z3 {
        return Ok((tot_a, tot_b));
    }

    // 4b: `<Z_3(0+) | H_{3,3,cross} | Q_3^inact(X_1 Y_2 + Y_1 X_2)>`.
    let mut t_4b_p3 = 0.0;
    let mut t_4b_cross = 0.0;
    if !inact_core_t3.is_empty() {
        let t0 = prof.then(std::time::Instant::now);
        let owned_q3;
        let q3_xy: &[f64] = match q3_inact {
            Some(q) => q,
            None => {
                let mut buf = vec![0.0; inact_core_t3.len()];
                p3_core_x1_y2(inact_core_t3, odd, x1, y2, &mut buf);
                if sym {
                    for v in &mut buf {
                        *v *= 2.0;
                    }
                } else {
                    p3_core_x1_y2(inact_core_t3, odd, y1, x2, &mut buf);
                }
                owned_q3 = buf;
                &owned_q3
            }
        };
        t_4b_p3 = t0.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e3);
        let t1 = prof.then(std::time::Instant::now);
        let h_cross = h3.apply_33_core_cross(&even.t3_basis, inact_core_t3, q3_xy);
        t_4b_cross = t1.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e3);
        tot_a += solver::dot(za3, &h_cross);
        if let Some(zb3) = zb3 {
            tot_b += solver::dot(zb3, &h_cross);
        }
    }
    let tc_4b = prof.then(std::time::Instant::now);

    let sqrt3 = 3.0_f64.sqrt();
    let j2_of = |orb: usize| (2.0 * cs.orbs[orb].j).round() as u8;
    let x2_ph = odd.build_x2_ph(x2);
    let (iv_x_flat, neg_io_x_flat) = odd.build_i_intermediates_x2_flat(x2, &x2_ph);
    let y2_ph = (!sym).then(|| odd.build_x2_ph(y2));
    let y_i_flat = y2_ph.as_ref().map(|ph| odd.build_i_intermediates_x2_flat(y2, ph));

    // 4c: `<Z_3(0+) | Hbar | (X_1 + X_2) Y_3 + (Y_1 + Y_2) X_3>`.
    if !odd.t3_basis.is_empty() {
        let pairs_4c: Vec<(&[f64], &[f64], &HashMap<_, _>, &[f64])> = if sym {
            vec![(x1, x2, &x2_ph, y3)]
        } else {
            vec![(x1, x2, &x2_ph, y3), (y1, y2, y2_ph.as_ref().unwrap(), x3)]
        };
        for (ax1, ax2, ax2_ph, by3) in pairs_4c {
            // Disconnected
            let hy_sd = h3.apply_sd_from_3_core(&odd.sd.basis, &odd.t3_basis, by3);
            let mut p3_d = vec![0.0; even.t3_basis.len()];
            p3_core_x1_y2(&even.t3_basis, odd, ax1, &hy_sd[ns_o..], &mut p3_d);
            p3_core_x1_y2(&even.t3_basis, odd, &hy_sd[..ns_o], ax2, &mut p3_d);
            tot_a += sym_scale * solver::dot(za3, &p3_d);
            if let Some(zb3) = zb3 {
                tot_b += sym_scale * solver::dot(zb3, &p3_d);
            }

            // Connected 1b + 2b via Adjoint-Swap Identity (zero `v^4` storage!)
            let (df_vv, df_hh) = odd.build_df_1b(ax1, ax2);
            let dw_oo = odd.build_dw_oooo(ax1, ax2);
            let dw_ph = odd.build_dw_ph(ax1, ax2_ph);
            let dw_oo_t: HashMap<_, _> = dw_oo
                .into_iter()
                .map(|((jhb, i, j, jhc, k, l), v)| {
                    ((jhc, k, l, jhb, i, j), phase(jhb as f64 - jhc as f64) * v)
                })
                .collect();
            let dw_ph_t: HashMap<_, _> = dw_ph
                .into_iter()
                .map(|((rb, a, k, rc, d, m), v)| {
                    ((rc, d, m, rb, a, k), phase(rc as f64 - rb as f64) * v)
                })
                .collect();
            let eval_ot = |z3: &[f64]| -> f64 {
                let mut ot_z3 = vec![0.0; odd.t3_basis.len()];
                odd.add_1b_on_scalar_t3(
                    z3,
                    |rb, rc| {
                        df_vv
                            .get(&(rc, rb))
                            .map_or(0.0, |&v| phase(cs.orbs[rc].j - cs.orbs[rb].j) * v)
                    },
                    |hc, hb| {
                        df_hh
                            .get(&(hb, hc))
                            .map_or(0.0, |&v| phase(cs.orbs[hb].j - cs.orbs[hc].j) * v)
                    },
                    &mut ot_z3,
                );
                odd.apply_dw_vvvv_on_scalar_t3_transposed(z3, ax1, ax2, &mut ot_z3);
                odd.apply_dw_oooo_on_scalar_t3(z3, &dw_oo_t, &mut ot_z3);
                odd.apply_dw_ph_on_scalar_t3(z3, &dw_ph_t, &mut ot_z3);
                solver::dot(&ot_z3, by3)
            };
            tot_a += sym_scale * eval_ot(za3);
            if let Some(zb3) = zb3 {
                tot_b += sym_scale * eval_ot(zb3);
            }

            // Connected 3-body `dW_3^{pp,h}(ax2) + dW_3^{p,hh}(ax2)` on `(z3, by3)` (`signs = (+1, +1)`)
            let (c3a, c3b) = eval_4c_3body_pair(even, odd, za3, zb3, ax2, by3);
            tot_a += sym_scale * c3a;
            tot_b += sym_scale * c3b;
        }
    }

    let tc_4c = prof.then(std::time::Instant::now);
    // 4d: `<Z_3(0+) | Hbar_{3,4} | X_2 Y_2>`
    // Disconnected: `P1(A_{1,2} Y_2, X_2) + P1(A_{1,2} X_2, Y_2)`.
    {
        let mut x2_full = vec![0.0; odd.sd_dim()];
        x2_full[ns_o..].copy_from_slice(x2);
        let a12_x2 = odd.sd.apply(&x2_full);
        let mut p3_d = vec![0.0; even.t3_basis.len()];
        if sym {
            p3_core_x1_y2(&even.t3_basis, odd, &a12_x2[..ns_o], x2, &mut p3_d);
            for v in &mut p3_d {
                *v *= 2.0;
            }
        } else {
            let mut y2_full = vec![0.0; odd.sd_dim()];
            y2_full[ns_o..].copy_from_slice(y2);
            let a12_y2 = odd.sd.apply(&y2_full);
            p3_core_x1_y2(&even.t3_basis, odd, &a12_y2[..ns_o], x2, &mut p3_d);
            p3_core_x1_y2(&even.t3_basis, odd, &a12_x2[..ns_o], y2, &mut p3_d);
        }
        tot_a += solver::dot(za3, &p3_d);
        if let Some(zb3) = zb3 {
            tot_b += solver::dot(zb3, &p3_d);
        }
    }

    // Connected `4d_fov` and `4d_g` using `IFlatLayout` (parallel, cached 9j, single pass for `z_a, z_b`).
    let layout = odd.i_flat_layout();
    let nv = layout.nv;
    let nc = layout.nc;
    let n_kd = layout.kd_list.len();
    let n_cl = layout.cl_list.len();
    let max_ab_j = layout.ab_flat.len().checked_div(nv * nv).unwrap_or(0);
    let max_kd_j = layout.kd_flat.len().checked_div(nc * nv).unwrap_or(0);
    let max_ij_j = layout.ij_flat.len().checked_div(nc * nc).unwrap_or(0);
    let max_cl_j = layout.cl_flat.len().checked_div(nv * nc).unwrap_or(0);
    let ab_list: Vec<(&[f64], &[f64], &[f64])> = if sym {
        vec![(x2, &iv_x_flat, &neg_io_x_flat)]
    } else {
        let (iv_y_flat, neg_io_y_flat) = y_i_flat.as_ref().unwrap();
        vec![(y2, &iv_x_flat, &neg_io_x_flat), (x2, iv_y_flat, neg_io_y_flat)]
    };

    struct D4Caches {
        w9_g1: HashMap<u64, f64>,
        w9_g2: HashMap<u64, f64>,
        w9_fov: HashMap<u64, f64>,
    }
    let new_d4_caches = || D4Caches {
        w9_g1: HashMap::default(),
        w9_g2: HashMap::default(),
        w9_fov: HashMap::default(),
    };
    let eval_4d_row = |caches: &mut D4Caches,
                       (row, st): (usize, &super::basis::CoreT3State)|
     -> (f64, f64) {
        let zva = za3[row];
        let zvb = zb3.map_or(0.0, |v| v[row]);
        if zva == 0.0 && zvb == 0.0 {
            return (0.0, 0.0);
        }
        let p_tr = &even.t3_basis.particles[st.p_idx];
        let h_tr = &even.t3_basis.holes[st.h_idx];
        let big_p = 0.5 * f64::from(p_tr.j2);
        let h_p = hat(big_p);
        let h_p_s3 = h_p / sqrt3;
        let mut acc = 0.0;
        for pp in &p_tr.peel {
            let (jp, c) = (pp.j as f64, pp.spectator);
            let jc = cs.orbs[c].j;
            let jc2 = j2_of(c);
            let ab_id = if pp.j < max_ab_j && nv > 0 {
                layout.ab_flat[(pp.j * nv + h.pos[pp.p]) * nv + h.pos[pp.q]]
            } else {
                u32::MAX
            };
            for hh in &h_tr.peel {
                let (jh, k) = (hh.j as f64, hh.spectator);
                let jk = cs.orbs[k].j;
                let jk2 = j2_of(k);
                let k_pos = h.pos[k];
                let ij_id = if hh.j < max_ij_j && nc > 0 {
                    layout.ij_flat[(hh.j * nc + h.pos[hh.p]) * nc + h.pos[hh.q]]
                } else {
                    u32::MAX
                };
                let pref = pp.weight * hh.weight * h_p_s3;
                let pref_fov = pp.weight * hh.weight;
                for &(b_x2, iv_a_flat, neg_io_a_flat) in &ab_list {
                    // `4d_g` particle: `-iv_A(jp, a, b, jkd, k, d) * B_p_leg(d, c, jpy; i, j, jh)`
                    if ab_id != u32::MAX && n_kd > 0 && max_kd_j > 0 {
                        let iv_row = &iv_a_flat[ab_id as usize * n_kd..];
                        for (d_pos, &d) in cs.virt_indices.iter().enumerate() {
                            let jd = cs.orbs[d].j;
                            let jd2 = j2_of(d);
                            let jkd_lo =
                                (jk - jd).abs().round().max((pp.j.abs_diff(1)) as f64) as usize;
                            let jkd_hi =
                                (jk + jd).round().min((pp.j + 1) as f64).min((max_kd_j - 1) as f64)
                                    as usize;
                            let jpy_lo =
                                (jd - jc).abs().round().max((hh.j.abs_diff(1)) as f64) as usize;
                            let jpy_hi = (jd + jc).round().min((hh.j + 1) as f64) as usize;
                            let pndc = pair_norm(d, c);
                            for jkd in jkd_lo..=jkd_hi {
                                let kd_id = layout.kd_flat[(jkd * nc + k_pos) * nv + d_pos];
                                if kd_id == u32::MAX {
                                    continue;
                                }
                                let ivv = iv_row[kd_id as usize];
                                if ivv == 0.0 {
                                    continue;
                                }
                                let jkdf = jkd as f64;
                                for jpy in jpy_lo..=jpy_hi {
                                    if d == c && !jpy.is_multiple_of(2) {
                                        continue;
                                    }
                                    let (lo, hi, sgn) = canon_pair(cs, d, c, jpy);
                                    let Some(di) = odd.d_idx(lo, hi, jpy, hh.p, hh.q, hh.j) else {
                                        continue;
                                    };
                                    let bv = b_x2[di];
                                    if bv == 0.0 {
                                        continue;
                                    }
                                    let jpyf = jpy as f64;
                                    let key = u64::from_le_bytes([
                                        pp.j as u8,
                                        jc2,
                                        p_tr.j2 as u8,
                                        jkd as u8,
                                        jd2,
                                        jk2,
                                        jpy as u8,
                                        hh.j as u8,
                                    ]);
                                    let ang = *caches.w9_g1.entry(key).or_insert_with(|| {
                                        phase(jc + big_p + jkdf + jpyf + jh)
                                            * hat(jpyf)
                                            * hat(jkdf)
                                            * wigner9j(jp, jc, big_p, jkdf, jd, jk, 1.0, jpyf, jh)
                                    });
                                    acc -= pref * ivv * (sgn / pndc) * bv * ang;
                                }
                            }
                        }
                    }
                    // `4d_g` hole: `+io_A(jh, i, j, jcl, c, l) * B_h_leg(a, b, jp; l, k, jhy)`
                    // Note: `neg_io_a_flat` stores `-io_A`, so negate it.
                    if ij_id != u32::MAX && n_cl > 0 && max_cl_j > 0 {
                        let io_row = &neg_io_a_flat[ij_id as usize * n_cl..];
                        let c_pos = h.pos[c];
                        for (l_pos, &l) in cs.core_indices.iter().enumerate() {
                            let jl = cs.orbs[l].j;
                            let jl2 = j2_of(l);
                            let jcl_lo =
                                (jc - jl).abs().round().max((hh.j.abs_diff(1)) as f64) as usize;
                            let jcl_hi =
                                (jc + jl).round().min((hh.j + 1) as f64).min((max_cl_j - 1) as f64)
                                    as usize;
                            let jhy_lo =
                                (jl - jk).abs().round().max((pp.j.abs_diff(1)) as f64) as usize;
                            let jhy_hi = (jl + jk).round().min((pp.j + 1) as f64) as usize;
                            let pnlk = pair_norm(l, k);
                            for jcl in jcl_lo..=jcl_hi {
                                let cl_id = layout.cl_flat[(jcl * nv + c_pos) * nc + l_pos];
                                if cl_id == u32::MAX {
                                    continue;
                                }
                                let iov = -io_row[cl_id as usize];
                                if iov == 0.0 {
                                    continue;
                                }
                                let jclf = jcl as f64;
                                for jhy in jhy_lo..=jhy_hi {
                                    if l == k && !jhy.is_multiple_of(2) {
                                        continue;
                                    }
                                    let (lo, hi, sgn) = canon_pair(cs, l, k, jhy);
                                    let Some(di) = odd.d_idx(pp.p, pp.q, pp.j, lo, hi, jhy) else {
                                        continue;
                                    };
                                    let bv = b_x2[di];
                                    if bv == 0.0 {
                                        continue;
                                    }
                                    let jhyf = jhy as f64;
                                    let key = u64::from_le_bytes([
                                        hh.j as u8,
                                        jk2,
                                        p_tr.j2 as u8,
                                        jcl as u8,
                                        jl2,
                                        jc2,
                                        jhy as u8,
                                        pp.j as u8,
                                    ]);
                                    let ang = *caches.w9_g2.entry(key).or_insert_with(|| {
                                        phase(jh + jk + big_p)
                                            * hat(jhyf)
                                            * hat(jclf)
                                            * wigner9j(jh, jk, big_p, jclf, jl, jc, 1.0, jhyf, jp)
                                    });
                                    acc += pref * iov * (sgn / pnlk) * bv * ang;
                                }
                            }
                        }
                    }
                }
                // `4d_fov`: `F_ov(m, e)` kills `e` of `A(c, e, jpa; hh.p, hh.q, hh.j)` and `m` of `B(pp.p, pp.q, pp.j; m, k, jhb)`.
                for &e in &cs.virt_indices {
                    let je = cs.orbs[e].j;
                    let pnce = pair_norm(c, e);
                    for &m in &cs.core_indices {
                        let fme = h.f(m, e);
                        if fme == 0.0 {
                            continue;
                        }
                        let jm = cs.orbs[m].j;
                        let jm2 = j2_of(m);
                        let pnmk = pair_norm(m, k);
                        let jpa_lo = (jc - je).abs().round().max(hh.j.abs_diff(1) as f64) as usize;
                        let jpa_hi = (jc + je).round().min((hh.j + 1) as f64) as usize;
                        let jhb_lo = (jm - jk).abs().round().max(pp.j.abs_diff(1) as f64) as usize;
                        let jhb_hi = (jm + jk).round().min((pp.j + 1) as f64) as usize;
                        for jpa in jpa_lo..=jpa_hi {
                            if c == e && !jpa.is_multiple_of(2) {
                                continue;
                            }
                            let (alo, ahi, sgn_a) = canon_pair(cs, c, e, jpa);
                            let Some(dia) = odd.d_idx(alo, ahi, jpa, hh.p, hh.q, hh.j) else {
                                continue;
                            };
                            let av_x = x2[dia];
                            let av_y = if sym { av_x } else { y2[dia] };
                            if av_x == 0.0 && av_y == 0.0 {
                                continue;
                            }
                            let jpaf = jpa as f64;
                            for jhb in jhb_lo..=jhb_hi {
                                if m == k && !jhb.is_multiple_of(2) {
                                    continue;
                                }
                                let (mlo, mhi, sgn_m) = canon_pair(cs, m, k, jhb);
                                let Some(dib) = odd.d_idx(pp.p, pp.q, pp.j, mlo, mhi, jhb) else {
                                    continue;
                                };
                                let bv_x = x2[dib];
                                let bv_y = if sym { bv_x } else { y2[dib] };
                                let pair_xy =
                                    if sym { av_x * bv_x } else { av_x * bv_y + av_y * bv_x };
                                if pair_xy == 0.0 {
                                    continue;
                                }
                                let jhbf = jhb as f64;
                                let key = u64::from_le_bytes([
                                    jc2,
                                    jm2,
                                    jpa as u8,
                                    pp.j as u8,
                                    jhb as u8,
                                    p_tr.j2 as u8,
                                    jk2,
                                    hh.j as u8,
                                ]);
                                let ang = *caches.w9_fov.entry(key).or_insert_with(|| {
                                    let w9 = wigner9j(jc, jm, jpaf, jp, jhbf, 1.0, big_p, jk, jh);
                                    phase(jc + jm + jpaf + jp + jhbf)
                                        * h_p
                                        * hat(jpaf)
                                        * hat(jhbf)
                                        * w9
                                });
                                if ang != 0.0 {
                                    acc -= pref_fov
                                        * (sgn_a / pnce)
                                        * (sgn_m / pnmk)
                                        * pair_xy
                                        * fme
                                        * ang;
                                }
                            }
                        }
                    }
                }
            }
        }
        (zva * acc, zvb * acc)
    };
    #[cfg(not(target_arch = "wasm32"))]
    let (d4a, d4b) = even
        .t3_basis
        .states
        .par_iter()
        .enumerate()
        .map_init(new_d4_caches, eval_4d_row)
        .reduce(|| (0.0, 0.0), |(a1, b1), (a2, b2)| (a1 + a2, b1 + b2));
    #[cfg(target_arch = "wasm32")]
    let (d4a, d4b) = {
        let mut caches = new_d4_caches();
        even.t3_basis
            .states
            .iter()
            .enumerate()
            .map(|item| eval_4d_row(&mut caches, item))
            .fold((0.0, 0.0), |(a1, b1), (a2, b2)| (a1 + a2, b1 + b2))
    };
    tot_a += sym_scale * d4a;
    tot_b += sym_scale * d4b;
    if let (Some(t0), Some(tc0), Some(tc1), Some(t4a), Some(t4b), Some(t4c)) =
        (tc_0, tc_c0, tc_c1, tc_4a, tc_4b, tc_4c)
    {
        eprintln!(
            "[sdt-prof] curv c0={:.1} c1={:.1} a4={:.1} b4_p3={t_4b_p3:.1} b4_cross={t_4b_cross:.1} c4={:.1} d4={:.1}",
            tc0.duration_since(t0).as_secs_f64() * 1e3,
            tc1.duration_since(tc0).as_secs_f64() * 1e3,
            t4a.duration_since(tc1).as_secs_f64() * 1e3,
            t4c.duration_since(t4b).as_secs_f64() * 1e3,
            t4c.elapsed().as_secs_f64() * 1e3,
        );
    }
    Ok((tot_a, tot_b))
}

/// Piece `4a`: `⟨W_2(0+) | G_{oovv} | X_1(1-) Y_3(1-)⟩` (`t1 + t2 - t3a + t3b`), optionally for two `W_2` vectors.
fn piece_4a_pair(
    even: &SdtSector<'_>,
    odd: &SdtSector<'_>,
    w2_a: &[f64],
    w2_b: Option<&[f64]>,
    x1: &[f64],
    y3: &[f64],
) -> (f64, f64) {
    if odd.t3_basis.is_empty() || x1.is_empty() || y3.is_empty() {
        return (0.0, 0.0);
    }
    if w2_a.is_empty() && w2_b.is_none_or(<[f64]>::is_empty) {
        return (0.0, 0.0);
    }
    let h = odd.hbar();
    let cs = h.cs;
    let ns_e = even.sd.basis.singles.len();
    let ns_o = odd.sd.basis.singles.len();
    let mut tot_a = 0.0;
    let mut tot_b = 0.0;

    // t1: `u1 = (G_{oovv} Y_3)_{1p1h}` -> `dot(w2, field_products::sd([x1, 0], [u1, 0])[ns_e..])`.
    let hy_sd = odd.h3().apply_sd_from_3_core(&odd.sd.basis, &odd.t3_basis, y3);
    let mut x1_full = vec![0.0; odd.sd_dim()];
    x1_full[..ns_o].copy_from_slice(x1);
    let mut u1_full = vec![0.0; odd.sd_dim()];
    u1_full[..ns_o].copy_from_slice(&hy_sd[..ns_o]);
    let sd_xu = field_products::sd(&even.sd, &odd.sd, &x1_full, &u1_full);
    tot_a += solver::dot(w2_a, &sd_xu[ns_e..]);
    if let Some(wb) = w2_b {
        tot_b += solver::dot(wb, &sd_xu[ns_e..]);
    }

    // t2: `fov_x1 = odd.build_df_ov(x1)` applied via `add_2a_adj`.
    let fov_map = odd.build_df_ov(x1);
    let mut fov_mat = Mat::zeros(cs.orbs.len(), cs.orbs.len());
    for (&(l, c), &v) in &fov_map {
        fov_mat[(l, c)] = v;
    }
    let mut wa_y3 = vec![0.0; odd.t3_basis.len()];
    add_2a_adj(even, odd, &fov_mat, w2_a, &mut wa_y3);
    tot_a += solver::dot(&wa_y3, y3);
    if let Some(wb) = w2_b {
        let mut wb_y3 = vec![0.0; odd.t3_basis.len()];
        add_2a_adj(even, odd, &fov_mat, wb, &mut wb_y3);
        tot_b += solver::dot(&wb_y3, y3);
    }

    // t3a & t3b (parallel with cached 9j)
    let j2_of = |orb: usize| (2.0 * cs.orbs[orb].j).round() as u8;
    let eval_row = |(c9a, c9b): &mut (HashMap<u64, f64>, HashMap<u64, f64>),
                    (row, st): (usize, &super::basis::CoreT3State)|
     -> (f64, f64) {
        let yv = y3[row];
        if yv == 0.0 {
            return (0.0, 0.0);
        }
        let mut ta = 0.0;
        let mut tb = 0.0;
        let p_tr = &odd.t3_basis.particles[st.p_idx];
        let h_tr = &odd.t3_basis.holes[st.h_idx];
        let big_p = 0.5 * f64::from(p_tr.j2);
        let big_h = 0.5 * f64::from(h_tr.j2);
        let h_ph = hat(big_p) * hat(big_h);
        for pp in &p_tr.peel {
            let (jpy, jr) = (pp.j as f64, cs.orbs[pp.spectator].j);
            let jr2 = j2_of(pp.spectator);
            let hjpy = hat(jpy);
            for hh in &h_tr.peel {
                let (jhy, jha) = (hh.j as f64, cs.orbs[hh.spectator].j);
                let jha2 = j2_of(hh.spectator);
                let hjhy = hat(jhy);
                let pref = yv * pp.weight * hh.weight;
                // `-t3a`: `x1(a, ix) * oovv(jpy, ha, ix, p1, p2)/pn * w2_p_leg(jhy, a, r, h1, h2)`
                for &ix in &cs.core_indices {
                    let jix = cs.orbs[ix].j;
                    let jix2 = j2_of(ix);
                    let g = h.ladders.oovv(pp.j, hh.spectator, ix, pp.p, pp.q)
                        / pair_norm(hh.spectator, ix);
                    if g == 0.0 {
                        continue;
                    }
                    for &a in &cs.virt_indices {
                        let Some(si) = odd.s_idx(a, ix) else {
                            continue;
                        };
                        let xv = x1[si];
                        if xv == 0.0 {
                            continue;
                        }
                        let (lo, hi, sgn) = canon_pair(cs, a, pp.spectator, hh.j);
                        let Some(di) = even.d_idx(lo, hi, hh.j, hh.p, hh.q, hh.j) else {
                            continue;
                        };
                        let wva = w2_a[di];
                        let wvb = w2_b.map_or(0.0, |wb| wb[di]);
                        if wva == 0.0 && wvb == 0.0 {
                            continue;
                        }
                        let ja = cs.orbs[a].j;
                        let key = u64::from_le_bytes([
                            j2_of(a),
                            jr2,
                            hh.j as u8,
                            jix2,
                            pp.j as u8,
                            jha2,
                            p_tr.j2 as u8,
                            h_tr.j2 as u8,
                        ]);
                        let ang = *c9a.entry(key).or_insert_with(|| {
                            let w9 = wigner9j(ja, jr, jhy, jix, jpy, jha, 1.0, big_p, big_h);
                            phase(jr + jpy + big_p + 1.0) * hjpy * h_ph * w9
                        });
                        let c = pref * xv * g * (sgn / pair_norm(a, pp.spectator)) * ang;
                        ta -= c * wva;
                        tb -= c * wvb;
                    }
                }
                // `+t3b`: `x1(a, ix) * oovv(jhy, h1, h2, a, r)/pn * w2_h_leg(jpy, p1, p2, ix, ha)`
                for &a in &cs.virt_indices {
                    let ja = cs.orbs[a].j;
                    let ja2 = j2_of(a);
                    let g = h.ladders.oovv(hh.j, hh.p, hh.q, a, pp.spectator)
                        / pair_norm(a, pp.spectator);
                    if g == 0.0 {
                        continue;
                    }
                    for &ix in &cs.core_indices {
                        let Some(si) = odd.s_idx(a, ix) else {
                            continue;
                        };
                        let xv = x1[si];
                        if xv == 0.0 {
                            continue;
                        }
                        let (lo, hi, sgn) = canon_pair(cs, ix, hh.spectator, pp.j);
                        let Some(di) = even.d_idx(pp.p, pp.q, pp.j, lo, hi, pp.j) else {
                            continue;
                        };
                        let wva = w2_a[di];
                        let wvb = w2_b.map_or(0.0, |wb| wb[di]);
                        if wva == 0.0 && wvb == 0.0 {
                            continue;
                        }
                        let jix = cs.orbs[ix].j;
                        let key = u64::from_le_bytes([
                            j2_of(ix),
                            jha2,
                            pp.j as u8,
                            ja2,
                            hh.j as u8,
                            jr2,
                            h_tr.j2 as u8,
                            p_tr.j2 as u8,
                        ]);
                        let ang = *c9b.entry(key).or_insert_with(|| {
                            let w9 = wigner9j(jix, jha, jpy, ja, jhy, jr, 1.0, big_h, big_p);
                            phase(jix + jha + jr + big_p + 1.0) * hjhy * h_ph * w9
                        });
                        let c = pref * xv * g * (sgn / pair_norm(ix, hh.spectator)) * ang;
                        ta += c * wva;
                        tb += c * wvb;
                    }
                }
            }
        }
        (ta, tb)
    };
    #[cfg(not(target_arch = "wasm32"))]
    let (da, db) = odd
        .t3_basis
        .states
        .par_iter()
        .enumerate()
        .map_init(|| (HashMap::<u64, f64>::default(), HashMap::<u64, f64>::default()), eval_row)
        .reduce(|| (0.0, 0.0), |(a1, b1), (a2, b2)| (a1 + a2, b1 + b2));
    #[cfg(target_arch = "wasm32")]
    let (da, db) = {
        let mut caches = (HashMap::<u64, f64>::default(), HashMap::<u64, f64>::default());
        odd.t3_basis
            .states
            .iter()
            .enumerate()
            .map(|item| eval_row(&mut caches, item))
            .fold((0.0, 0.0), |(a1, b1), (a2, b2)| (a1 + a2, b1 + b2))
    };
    (tot_a + da, tot_b + db)
}

/// Connected 3-body `dW_3^{pp,h}(x2) + dW_3^{p,hh}(x2)` in `4c` (`<Z_3(0+) | dW_3(x2) | Y_3(1-)>`),
/// evaluated simultaneously for `(z3_a, z3_b)`.
fn eval_4c_3body_pair(
    even: &SdtSector<'_>,
    odd: &SdtSector<'_>,
    z3_a: &[f64],
    z3_b: Option<&[f64]>,
    x2: &[f64],
    y3: &[f64],
) -> (f64, f64) {
    if even.t3_basis.is_empty() || odd.t3_basis.is_empty() {
        return (0.0, 0.0);
    }
    let h = odd.hbar();
    let cs = h.cs;
    let sqrt3 = 3.0_f64.sqrt();
    let j2_of = |orb: usize| (2.0 * cs.orbs[orb].j).round() as u8;

    let mut x_pph: HashMap<(usize, usize, usize, usize, usize, usize), f64> = HashMap::default();
    let mut x_phh: HashMap<(usize, usize, usize, usize, usize, usize), f64> = HashMap::default();
    for (di, d) in odd.sd.basis.doubles.iter().enumerate() {
        let xv = x2[di];
        if xv == 0.0 {
            continue;
        }
        let (jpb, jh2) = (d.jp as f64, d.jh as f64);
        let h_legs = pair_legs(cs, d.i, d.j, d.jh);
        let nh = pair_leg_count(d.i, d.j);
        for &(h_int, s, wh) in &h_legs[..nh] {
            let (jhi, js) = (cs.orbs[h_int].j, cs.orbs[s].j);
            let lo2 = ((jpb - js).abs() * 2.0).round() as usize;
            let hi2 = ((jpb + js) * 2.0).round() as usize;
            for j_out2 in (lo2..=hi2).step_by(2) {
                let j_out = 0.5 * j_out2 as f64;
                if triangle(j_out, jhi, 1.0) {
                    let w = -phase(jpb + jh2 + 1.0)
                        * sqrt3
                        * hat(jh2)
                        * hat(j_out)
                        * wigner6j(jpb, js, j_out, jhi, 1.0, jh2);
                    *x_pph.entry((d.a, d.b, d.jp, s, j_out2, h_int)).or_insert(0.0) += xv * wh * w;
                }
            }
        }
        let p_legs = pair_legs(cs, d.a, d.b, d.jp);
        let np = pair_leg_count(d.a, d.b);
        for &(e_int, pa, wp) in &p_legs[..np] {
            let (jei, jpa) = (cs.orbs[e_int].j, cs.orbs[pa].j);
            let lo2 = ((jpa - jh2).abs() * 2.0).round() as usize;
            let hi2 = ((jpa + jh2) * 2.0).round() as usize;
            for j_out2 in (lo2..=hi2).step_by(2) {
                let j_out = 0.5 * j_out2 as f64;
                if triangle(j_out, jei, 1.0) {
                    let w = -phase(jpa + jh2 + j_out)
                        * sqrt3
                        * hat(jpb)
                        * hat(j_out)
                        * wigner6j(jei, jpa, jpb, jh2, 1.0, j_out);
                    *x_phh.entry((pa, d.i, d.j, d.jh, j_out2, e_int)).or_insert(0.0) += xv * wp * w;
                }
            }
        }
    }

    type KKey = (usize, usize, usize, usize, usize, usize);
    struct KBuildState {
        k_pph: HashMap<KKey, f64>,
        k_phh: HashMap<KKey, f64>,
        c9_pph: HashMap<u64, f64>,
        c9_phh: HashMap<u64, f64>,
    }
    let new_k_state = || KBuildState {
        k_pph: HashMap::default(),
        k_phh: HashMap::default(),
        c9_pph: HashMap::default(),
        c9_phh: HashMap::default(),
    };
    let build_k_row = |mut st_acc: KBuildState, (row, st): (usize, &super::basis::CoreT3State)| {
        let yv = y3[row];
        if yv == 0.0 {
            return st_acc;
        }
        let p_tr = &odd.t3_basis.particles[st.p_idx];
        let h_tr = &odd.t3_basis.holes[st.h_idx];
        let py = 0.5 * f64::from(p_tr.j2);
        let hy = 0.5 * f64::from(h_tr.j2);
        let h_py_hy = hat(py) * hat(hy);
        for pp in &p_tr.peel {
            let (jk, jr) = (pp.j as f64, cs.orbs[pp.spectator].j);
            let jr2 = j2_of(pp.spectator);
            for hh in &h_tr.peel {
                let (jhs, jl) = (hh.j as f64, cs.orbs[hh.spectator].j);
                let jl2 = j2_of(hh.spectator);
                let yw = yv * pp.weight * hh.weight;
                for &h_int in &cs.core_indices {
                    let jhi = cs.orbs[h_int].j;
                    if !(cs.orbs[pp.p].l
                        + cs.orbs[pp.q].l
                        + cs.orbs[hh.spectator].l
                        + cs.orbs[h_int].l)
                        .is_multiple_of(2)
                        || !triangle(jk, jl, jhi)
                    {
                        continue;
                    }
                    let g = h.ladders.oovv(pp.j, h_int, hh.spectator, pp.p, pp.q)
                        / pair_norm(h_int, hh.spectator);
                    if g == 0.0 {
                        continue;
                    }
                    let jhi2 = j2_of(h_int);
                    let gk = phase(jk + jl - jhi + 1.0) * (hat(jk) / hat(jhi)) * g;
                    let lo2 = ((jr - jhs).abs() * 2.0).round() as usize;
                    let hi2 = ((jr + jhs) * 2.0).round() as usize;
                    for j02 in (lo2..=hi2).step_by(2) {
                        let j0 = 0.5 * j02 as f64;
                        if triangle(jhi, j0, 1.0) {
                            let key = u64::from_le_bytes([
                                pp.j as u8,
                                jr2,
                                p_tr.j2 as u8,
                                jl2,
                                hh.j as u8,
                                h_tr.j2 as u8,
                                jhi2,
                                j02 as u8,
                            ]);
                            let w9k = *st_acc.c9_pph.entry(key).or_insert_with(|| {
                                phase(jhs + jl - hy)
                                    * h_py_hy
                                    * hat(jhi)
                                    * hat(j0)
                                    * wigner9j(jk, jr, py, jl, jhs, hy, jhi, j0, 1.0)
                            });
                            *st_acc
                                .k_pph
                                .entry((pp.spectator, hh.p, hh.q, hh.j, j02, h_int))
                                .or_insert(0.0) += yw * w9k * gk;
                        }
                    }
                }
                for &e_int in &cs.virt_indices {
                    let jei = cs.orbs[e_int].j;
                    if !(cs.orbs[hh.p].l
                        + cs.orbs[hh.q].l
                        + cs.orbs[pp.spectator].l
                        + cs.orbs[e_int].l)
                        .is_multiple_of(2)
                        || !triangle(jr, jhs, jei)
                    {
                        continue;
                    }
                    let g = h.ladders.oovv(hh.j, hh.p, hh.q, e_int, pp.spectator)
                        / pair_norm(e_int, pp.spectator);
                    if g == 0.0 {
                        continue;
                    }
                    let jei2 = j2_of(e_int);
                    let gk = (hat(jhs) / hat(jei)) * g;
                    let lo2 = ((jk - jl).abs() * 2.0).round() as usize;
                    let hi2 = ((jk + jl) * 2.0).round() as usize;
                    for j02 in (lo2..=hi2).step_by(2) {
                        let j0 = 0.5 * j02 as f64;
                        if triangle(jei, j0, 1.0) {
                            let key = u64::from_le_bytes([
                                jr2,
                                pp.j as u8,
                                p_tr.j2 as u8,
                                hh.j as u8,
                                jl2,
                                h_tr.j2 as u8,
                                jei2,
                                j02 as u8,
                            ]);
                            let w9k = *st_acc.c9_phh.entry(key).or_insert_with(|| {
                                phase(jk + jr - py)
                                    * h_py_hy
                                    * hat(jei)
                                    * hat(j0)
                                    * wigner9j(jr, jk, py, jhs, jl, hy, jei, j0, 1.0)
                            });
                            *st_acc
                                .k_phh
                                .entry((pp.p, pp.q, pp.j, hh.spectator, j02, e_int))
                                .or_insert(0.0) += yw * w9k * gk;
                        }
                    }
                }
            }
        }
        st_acc
    };
    #[cfg(not(target_arch = "wasm32"))]
    let (k_pph, k_phh) = odd
        .t3_basis
        .states
        .par_iter()
        .enumerate()
        .fold(new_k_state, build_k_row)
        .map(|s| (s.k_pph, s.k_phh))
        .reduce(
            || (HashMap::default(), HashMap::default()),
            |(mut p1, mut h1), (p2, h2)| {
                for (k, v) in p2 {
                    *p1.entry(k).or_insert(0.0) += v;
                }
                for (k, v) in h2 {
                    *h1.entry(k).or_insert(0.0) += v;
                }
                (p1, h1)
            },
        );
    #[cfg(target_arch = "wasm32")]
    let (k_pph, k_phh) = {
        let s = odd.t3_basis.states.iter().enumerate().fold(new_k_state(), build_k_row);
        (s.k_pph, s.k_phh)
    };

    let eval_row = |(c9_pph, c9_phh): &mut (HashMap<u64, f64>, HashMap<u64, f64>),
                    (row, st): (usize, &super::basis::CoreT3State)|
     -> (f64, f64) {
        let zva = z3_a[row];
        let zvb = z3_b.map_or(0.0, |v| v[row]);
        if zva == 0.0 && zvb == 0.0 {
            return (0.0, 0.0);
        }
        let p_tr = &even.t3_basis.particles[st.p_idx];
        let h_tr = &even.t3_basis.holes[st.h_idx];
        let big_j = 0.5 * f64::from(p_tr.j2);
        let hbj2 = (p_tr.j2 + 1) as f64;
        let mut acc = 0.0;
        for pp in &p_tr.peel {
            let (jpb, jr) = (pp.j as f64, cs.orbs[pp.spectator].j);
            let jr2 = j2_of(pp.spectator);
            for hh in &h_tr.peel {
                let (jhs, js) = (hh.j as f64, cs.orbs[hh.spectator].j);
                let js2 = j2_of(hh.spectator);
                let lo2 = ((jpb - js).abs().max((jr - jhs).abs()) * 2.0).round() as usize;
                let hi2 = ((jpb + js).min(jr + jhs) * 2.0).round() as usize;
                let pw = pp.weight * hh.weight;
                for j02 in (lo2..=hi2).step_by(2) {
                    let j0 = 0.5 * j02 as f64;
                    let kp = u64::from_le_bytes([
                        pp.j as u8,
                        jr2,
                        p_tr.j2 as u8,
                        js2,
                        hh.j as u8,
                        j02 as u8,
                        0,
                        0,
                    ]);
                    let mut w9_pph_opt = None;
                    let mut w9_phh_opt = None;
                    for &h_int in &cs.core_indices {
                        if let (Some(&xv), Some(&kv)) = (
                            x_pph.get(&(pp.p, pp.q, pp.j, hh.spectator, j02, h_int)),
                            k_pph.get(&(pp.spectator, hh.p, hh.q, hh.j, j02, h_int)),
                        ) {
                            let w9_pph = *w9_pph_opt.get_or_insert_with(|| {
                                *c9_pph.entry(kp).or_insert_with(|| {
                                    phase(jhs + js - big_j)
                                        * hbj2
                                        * (j02 + 1) as f64
                                        * wigner9j(jpb, jr, big_j, js, jhs, big_j, j0, j0, 0.0)
                                })
                            });
                            let c = (-1.0 / sqrt3) * lift(j0, cs.orbs[h_int].j, j0, 0.0, 1.0, 1.0);
                            acc += pw * w9_pph * c * xv * kv;
                        }
                    }
                    for &e_int in &cs.virt_indices {
                        if let (Some(&xv), Some(&kv)) = (
                            x_phh.get(&(pp.spectator, hh.p, hh.q, hh.j, j02, e_int)),
                            k_phh.get(&(pp.p, pp.q, pp.j, hh.spectator, j02, e_int)),
                        ) {
                            let w9_phh = *w9_phh_opt.get_or_insert_with(|| {
                                *c9_phh.entry(kp).or_insert_with(|| {
                                    phase(jpb + jr - big_j)
                                        * hbj2
                                        * (j02 + 1) as f64
                                        * wigner9j(jr, jpb, big_j, jhs, js, big_j, j0, j0, 0.0)
                                })
                            });
                            let c = (-1.0 / sqrt3) * lift(j0, cs.orbs[e_int].j, j0, 0.0, 1.0, 1.0);
                            acc += pw * w9_phh * c * xv * kv;
                        }
                    }
                }
            }
        }
        (zva * acc, zvb * acc)
    };
    #[cfg(not(target_arch = "wasm32"))]
    let (ta, tb) = even
        .t3_basis
        .states
        .par_iter()
        .enumerate()
        .map_init(|| (HashMap::<u64, f64>::default(), HashMap::<u64, f64>::default()), eval_row)
        .reduce(|| (0.0, 0.0), |(a1, b1), (a2, b2)| (a1 + a2, b1 + b2));
    #[cfg(target_arch = "wasm32")]
    let (ta, tb) = {
        let mut caches = (HashMap::<u64, f64>::default(), HashMap::<u64, f64>::default());
        even.t3_basis
            .states
            .iter()
            .enumerate()
            .map(|item| eval_row(&mut caches, item))
            .fold((0.0, 0.0), |(a1, b1), (a2, b2)| (a1 + a2, b1 + b2))
    };
    (ta, tb)
}

/// Evaluate `(K_oov B_2)_{1p, w}` for `M-B1 part_c`.
fn eval_koov_2p2h_to_1p(
    odd: &SdtSector<'_>,
    ch_sector: &EaSdtHamiltonian<'_>,
    b_x2: &[f64],
    k_oov: &HashMap<(usize, usize, usize, usize), f64>,
    jv: f64,
) -> Vec<f64> {
    let cs = odd.hbar().cs;
    let mut out = vec![0.0; ch_sector.ea_sd.singles.len()];
    let w_idx: HashMap<usize, usize> =
        ch_sector.ea_sd.singles.iter().enumerate().map(|(i, &o)| (o, i)).collect();
    let jw = j_from_kappa(ch_sector.ea_sd.kappa);
    for (di, d) in odd.sd.basis.doubles.iter().enumerate() {
        let bv = b_x2[di];
        if bv == 0.0 {
            continue;
        }
        let p_legs = pair_legs(cs, d.a, d.b, d.jp);
        let np = pair_leg_count(d.a, d.b);
        for &(w_orb, e, wp) in &p_legs[..np] {
            let Some(&wi) = w_idx.get(&w_orb) else {
                continue;
            };
            let Some(&kv) = k_oov.get(&(d.jh, d.i, d.j, e)) else {
                continue;
            };
            let je = cs.orbs[e].j;
            let jp = d.jp as f64;
            let jh = d.jh as f64;
            // Exact longitudinal `m = +1/2` matrix element matching `p3_x2_r1_fwd` and `scalar_weight`.
            let c6 = -3.0_f64.sqrt()
                * phase(jv + je - jh)
                * hat(jp)
                * hat(jh)
                * wigner6j(jw, je, jp, jh, 1.0, jv)
                * (longitudinal(1, jv, jw) / hat(jw));
            out[wi] += bv * wp * kv * c6;
        }
    }
    out
}
