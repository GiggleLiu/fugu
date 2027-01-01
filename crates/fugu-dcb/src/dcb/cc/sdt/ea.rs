//! Biorthogonal `EA-EOM-CCSDT` (`1p + 2p1h + active 3p2h`) eigenvalue solver.

use std::cell::{Cell, RefCell};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{ensure, Result};

use super::action3::{EaActionPlan, EaActionProf, Hbar3, T3InducedVertices};
use super::basis::{ActiveTriplesSpace, CoreT3Basis, Ea3p2hBasis};
use super::core::CcsdtCore;
use crate::dcb::cc::ea::{EaHamiltonian, EaRightRoot, EaRoot};
use crate::dcb::cc::hbar::RadialHBar;
use crate::dcb::cc::solver;

/// Right-only `EA-EOM-CCSDT` eigenstate over `1p + 2p1h + active 3p2h` (for energy-only paths).
#[derive(Clone, Debug)]
pub struct EaSdtRightRoot {
    pub energy: f64,
    pub right_residual: f64,
}

/// Biorthogonal `EA-EOM-CCSDT` eigenstate over `1p + 2p1h + active 3p2h`.
#[derive(Clone, Debug)]
pub struct EaSdtRoot {
    pub energy: f64,
    pub right: Vec<f64>,
    pub left: Vec<f64>,
    pub residual: f64,
    pub right_residual: f64,
    pub kappa: i32,
    pub(crate) ref_key: u64,
}

fn ea_sdt_ref_key(hbar_key: u64, active: &ActiveTriplesSpace, t3: &[f64]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    hbar_key.hash(&mut h);
    active.active_core_ids.hash(&mut h);
    active.active_virt_ids.hash(&mut h);
    active.is_full_core.hash(&mut h);
    active.is_full_virt.hash(&mut h);
    t3.len().hash(&mut h);
    for &v in t3 {
        v.to_bits().hash(&mut h);
    }
    h.finish()
}

/// Connected `EA-EOM-CCSDT` effective Hamiltonian for one Dirac symmetry `kappa`.
pub struct EaSdtHamiltonian<'a> {
    pub(crate) ea_sd: EaHamiltonian<'a>,
    pub(in crate::dcb::cc) h3: Arc<Hbar3<'a>>,
    pub(crate) active: ActiveTriplesSpace,
    pub(crate) t3_basis: Ea3p2hBasis,
    pub(crate) core_t3_basis: Arc<CoreT3Basis>,
    pub(crate) t3: Arc<Vec<f64>>,
    pub(in crate::dcb::cc) t3_v: Arc<T3InducedVertices>,
    pub(crate) n_2_1: colmat::Mat<f64>,
    pub(crate) h_3_1: colmat::Mat<f64>,
    pub(crate) diagonal: Vec<f64>,
    pub(crate) ref_key: u64,
}

impl<'a> EaSdtHamiltonian<'a> {
    pub fn new(
        core: &'a CcsdtCore,
        cs: &'a crate::dcb::all_order::CoulombSpace,
        kappa: i32,
    ) -> Result<Self> {
        let prof = super::sdt_prof();
        let t0 = Instant::now();
        let hbar = RadialHBar::checked(cs, &core.ccsd)?;
        let ea_sd = EaHamiltonian::from_hbar(hbar.clone(), kappa)?;
        let h3 = Arc::new(Hbar3::new(hbar, &core.active));
        let t3_basis = Ea3p2hBasis::new(cs, &core.active, kappa);
        let core_t3_basis = Arc::new(core.t3_basis.clone());
        let t3 = Arc::new(core.t3.clone());
        let t_v = Instant::now();
        let t3_v = Arc::new(h3.build_t3_vertices(&core_t3_basis, &t3));
        let t3_v_ms = t_v.elapsed().as_secs_f64() * 1e3;
        let n_2_1 = h3.build_ea_2_1_t3_matrix(&ea_sd.singles, &ea_sd.pairs, t3_basis.jv, &t3_v);
        let t_h31 = Instant::now();
        let mut h_3_1 = h3.build_ea_3_1_matrix(&ea_sd.singles, &t3_basis);
        let h31_ms = t_h31.elapsed().as_secs_f64() * 1e3;
        let t_h31_t3 = Instant::now();
        h3.add_ea_3_1_t3_matrix(&ea_sd.singles, &t3_basis, &core_t3_basis, &t3, &mut h_3_1);
        let h31_t3_ms = t_h31_t3.elapsed().as_secs_f64() * 1e3;
        let mut diagonal = ea_sd.diagonal.clone();
        diagonal.extend_from_slice(&t3_basis.diagonal);
        if prof {
            eprintln!(
                "[sdt-prof] ea_new kap={kappa} nsd={} n3={} t3_v_ms={t3_v_ms:.1} h31_ms={h31_ms:.1} h31_t3_ms={h31_t3_ms:.1} total_ms={:.1}",
                ea_sd.dimension(),
                t3_basis.len(),
                t0.elapsed().as_secs_f64() * 1e3
            );
        }
        let ref_key = ea_sdt_ref_key(ea_sd.hbar.key, &core.active, &t3);
        Ok(Self {
            ea_sd,
            h3,
            active: core.active.clone(),
            t3_basis,
            core_t3_basis,
            t3,
            t3_v,
            n_2_1,
            h_3_1,
            diagonal,
            ref_key,
        })
    }

    pub fn with_symmetry(&self, kappa: i32, _active: &ActiveTriplesSpace) -> Result<Self> {
        let prof = super::sdt_prof();
        let t0 = Instant::now();
        let ea_sd = self.ea_sd.with_symmetry(kappa)?;
        let t3_basis = self.t3_basis.with_symmetry(kappa);
        let n_2_1 =
            self.h3.build_ea_2_1_t3_matrix(&ea_sd.singles, &ea_sd.pairs, t3_basis.jv, &self.t3_v);
        let t_h31 = Instant::now();
        let mut h_3_1 = self.h3.build_ea_3_1_matrix(&ea_sd.singles, &t3_basis);
        let h31_ms = t_h31.elapsed().as_secs_f64() * 1e3;
        let t_h31_t3 = Instant::now();
        self.h3.add_ea_3_1_t3_matrix(
            &ea_sd.singles,
            &t3_basis,
            &self.core_t3_basis,
            &self.t3,
            &mut h_3_1,
        );
        let h31_t3_ms = t_h31_t3.elapsed().as_secs_f64() * 1e3;
        let mut diagonal = ea_sd.diagonal.clone();
        diagonal.extend_from_slice(&t3_basis.diagonal);
        if prof {
            eprintln!(
                "[sdt-prof] ea_sym kap={kappa} nsd={} n3={} h31_ms={h31_ms:.1} h31_t3_ms={h31_t3_ms:.1} total_ms={:.1}",
                ea_sd.dimension(),
                t3_basis.len(),
                t0.elapsed().as_secs_f64() * 1e3
            );
        }
        Ok(Self {
            ea_sd,
            h3: self.h3.clone(),
            active: self.active.clone(),
            t3_basis,
            core_t3_basis: self.core_t3_basis.clone(),
            t3: self.t3.clone(),
            t3_v: self.t3_v.clone(),
            n_2_1,
            h_3_1,
            diagonal,
            ref_key: self.ref_key,
        })
    }

    pub fn ea_sd(&self) -> &EaHamiltonian<'a> {
        &self.ea_sd
    }

    pub fn has_triples(&self) -> bool {
        !self.t3_basis.is_empty()
    }

    pub fn prepare_virtual_matrices(&self) {
        self.ea_sd.prepare_virtual_matrices();
    }

    pub fn sd_dim(&self) -> usize {
        self.ea_sd.dimension()
    }

    pub fn dimension(&self) -> usize {
        self.diagonal.len()
    }

    pub(in crate::dcb::cc) fn check_root(&self, root: &EaSdtRoot) -> Result<()> {
        ensure!(
            root.ref_key == self.ref_key
                && root.kappa == self.ea_sd.kappa
                && root.left.len() == self.dimension()
                && root.right.len() == self.dimension(),
            "EA-CCSDT root belongs to another sector or reference"
        );
        Ok(())
    }

    /// Biorthogonal `1p` singles weight `(L_1 · R_1) / (L · R)` matching `EaHamiltonian`.
    pub fn singles_weight(&self, root: &EaSdtRoot) -> f64 {
        let n1 = self.ea_sd.singles.len();
        let num: f64 = root.left[..n1].iter().zip(&root.right[..n1]).map(|(l, r)| l * r).sum();
        let den: f64 = root.left.iter().zip(&root.right).map(|(l, r)| l * r).sum();
        if den.abs() > 1e-12 {
            num / den
        } else {
            let r1_sq: f64 = root.right[..n1].iter().map(|r| r * r).sum();
            let r_sq: f64 = root.right.iter().map(|r| r * r).sum();
            if r_sq > 0.0 {
                r1_sq / r_sq
            } else {
                0.0
            }
        }
    }

    /// Fraction of the right eigenvector norm strictly in the `2p1h` sector (excluding `3p2h`).
    pub fn doubles_weight(&self, root: &EaSdtRoot) -> f64 {
        let n1 = self.ea_sd.singles.len();
        let nsd = self.sd_dim();
        let d2 = solver::dot(&root.right[n1..nsd], &root.right[n1..nsd]);
        let t2 = solver::dot(&root.right, &root.right);
        if t2 > 0.0 {
            d2 / t2
        } else {
            0.0
        }
    }

    /// Label the eigenstate by its dominant `1p` or `2p1h` configuration on the `SD` block.
    pub fn dominant_label(&self, root: &EaSdtRoot) -> String {
        let nsd = self.sd_dim();
        self.ea_sd.dominant_label_with_weight(self.singles_weight(root), &root.right[..nsd])
    }

    pub(crate) fn apply(&self, x: &[f64]) -> Vec<f64> {
        self.action_with_plan(x, false, None, None)
    }

    pub(in crate::dcb::cc) fn build_action_plan(&self) -> Option<EaActionPlan> {
        if self.t3_basis.is_empty() {
            return None;
        }
        let t3_opt = if self.t3_v.is_empty() { None } else { Some(self.t3_v.as_ref()) };
        let core_t3_opt = if self.core_t3_basis.is_empty() {
            None
        } else {
            Some((self.core_t3_basis.as_ref(), self.t3.as_slice()))
        };
        Some(self.h3.build_ea_action_plan(
            &self.ea_sd.singles,
            &self.ea_sd.pairs,
            &self.t3_basis,
            t3_opt,
            core_t3_opt,
        ))
    }

    pub(in crate::dcb::cc) fn apply_with_plan(&self, x: &[f64], plan: &EaActionPlan) -> Vec<f64> {
        self.action_with_plan(x, false, Some(plan), None)
    }

    #[cfg(test)]
    pub(crate) fn apply_transpose(&self, x: &[f64]) -> Vec<f64> {
        self.action_with_plan(x, true, None, None)
    }

    fn action_with_plan(
        &self,
        x: &[f64],
        transpose: bool,
        plan: Option<&EaActionPlan>,
        mut prof: Option<&mut EaActionProf>,
    ) -> Vec<f64> {
        let nsd = self.sd_dim();
        let n1 = self.ea_sd.singles.len();
        let (x_sd, x_3) = x.split_at(nsd);
        let mut y_sd =
            if transpose { self.ea_sd.apply_transpose(x_sd) } else { self.ea_sd.apply(x_sd) };
        let n2 = self.ea_sd.pairs.len();
        let has_t3 = !self.t3_v.is_empty();
        if has_t3 && n1 > 0 && n2 > 0 {
            if transpose {
                let x2_m = colmat::Mat::from_fn(n2, 1, |r, _| x_sd[n1 + r]);
                let to_1 = crate::linalg::matmul_tr_a(&self.n_2_1, &x2_m);
                for r in 0..n1 {
                    y_sd[r] += to_1[(r, 0)];
                }
            } else {
                let x1_m = colmat::Mat::from_fn(n1, 1, |r, _| x_sd[r]);
                let to_2 = crate::linalg::matmul(&self.n_2_1, &x1_m);
                for r in 0..n2 {
                    y_sd[n1 + r] += to_2[(r, 0)];
                }
            }
        }
        if self.t3_basis.is_empty() {
            return y_sd;
        }
        let t3_opt = if has_t3 { Some(self.t3_v.as_ref()) } else { None };
        let core_t3_opt = if self.core_t3_basis.is_empty() {
            None
        } else {
            Some((self.core_t3_basis.as_ref(), self.t3.as_slice()))
        };
        let t_33 = prof.is_some().then(Instant::now);
        let mut y_3 = match plan {
            Some(p) => self.h3.apply_33_ea_with_action_plan(p, self.t3_basis.len(), x_3, transpose),
            None => self.h3.apply_33_ea(&self.t3_basis, x_3, transpose),
        };
        if let (Some(p), Some(t)) = (prof.as_deref_mut(), t_33) {
            p.ea33_ms += t.elapsed().as_secs_f64() * 1e3;
        }
        if transpose {
            let t_12 = prof.is_some().then(Instant::now);
            let from_12 = match plan {
                Some(p) => self.h3.apply_12_from_3_ea_transpose_with_plan(
                    p,
                    &self.ea_sd.singles,
                    &self.ea_sd.pairs,
                    &self.t3_basis,
                    x_sd,
                ),
                None => self.h3.apply_12_from_3_ea_transpose(
                    &self.ea_sd.singles,
                    &self.ea_sd.pairs,
                    &self.t3_basis,
                    x_sd,
                ),
            };
            if let (Some(p), Some(t)) = (prof.as_deref_mut(), t_12) {
                p.f12_ms += t.elapsed().as_secs_f64() * 1e3;
            }
            for (u, v) in y_3.iter_mut().zip(from_12) {
                *u += v;
            }
            let t_32 = prof.is_some().then(Instant::now);
            let to_2 = match plan {
                Some(p) => self.h3.apply_3_2_ea_with_plan(
                    p,
                    &self.ea_sd.pairs,
                    &self.t3_basis,
                    x_3,
                    true,
                    t3_opt,
                    core_t3_opt,
                ),
                None => self.h3.apply_3_2_ea(
                    &self.ea_sd.pairs,
                    &self.t3_basis,
                    x_3,
                    true,
                    t3_opt,
                    core_t3_opt,
                ),
            };
            if let (Some(p), Some(t)) = (prof, t_32) {
                p.f32_t3_ms += t.elapsed().as_secs_f64() * 1e3;
            }
            for (u, v) in y_sd[n1..].iter_mut().zip(to_2) {
                *u += v;
            }
            if n1 > 0 {
                let x3_m = colmat::Mat::from_fn(x_3.len(), 1, |r, _| x_3[r]);
                let to_1 = crate::linalg::matmul_tr_a(&self.h_3_1, &x3_m);
                for r in 0..n1 {
                    y_sd[r] += to_1[(r, 0)];
                }
            }
        } else {
            let t_12 = prof.is_some().then(Instant::now);
            let to_12 = match plan {
                Some(p) => self.h3.apply_12_from_3_ea_with_plan(
                    p,
                    &self.ea_sd.singles,
                    &self.ea_sd.pairs,
                    &self.t3_basis,
                    x_3,
                ),
                None => self.h3.apply_12_from_3_ea(
                    &self.ea_sd.singles,
                    &self.ea_sd.pairs,
                    &self.t3_basis,
                    x_3,
                ),
            };
            if let (Some(p), Some(t)) = (prof.as_deref_mut(), t_12) {
                p.f12_ms += t.elapsed().as_secs_f64() * 1e3;
            }
            for (u, v) in y_sd.iter_mut().zip(to_12) {
                *u += v;
            }
            let t_32 = prof.is_some().then(Instant::now);
            let from_2 = match plan {
                Some(p) => self.h3.apply_3_2_ea_with_plan(
                    p,
                    &self.ea_sd.pairs,
                    &self.t3_basis,
                    &x_sd[n1..],
                    false,
                    t3_opt,
                    core_t3_opt,
                ),
                None => self.h3.apply_3_2_ea(
                    &self.ea_sd.pairs,
                    &self.t3_basis,
                    &x_sd[n1..],
                    false,
                    t3_opt,
                    core_t3_opt,
                ),
            };
            if let (Some(p), Some(t)) = (prof, t_32) {
                p.f32_t3_ms += t.elapsed().as_secs_f64() * 1e3;
            }
            for (u, v) in y_3.iter_mut().zip(from_2) {
                *u += v;
            }
            if n1 > 0 {
                let x1_m = colmat::Mat::from_fn(n1, 1, |r, _| x_sd[r]);
                let from_1 = crate::linalg::matmul(&self.h_3_1, &x1_m);
                for r in 0..y_3.len() {
                    y_3[r] += from_1[(r, 0)];
                }
            }
        }
        y_sd.extend_from_slice(&y_3);
        y_sd
    }

    /// Solve the lowest `nroots` biorthogonal `EA-EOM-CCSDT` eigenstates seeded from `sd_seeds`.
    #[cfg(test)]
    pub(crate) fn solve(
        &self,
        nroots: usize,
        tol: f64,
        sd_seeds: &[EaRoot],
    ) -> Result<Vec<EaSdtRoot>> {
        let seeds: Vec<(&[f64], f64)> =
            sd_seeds.iter().map(|s| (s.right.as_slice(), s.energy)).collect();
        self.solve_with_seeds(nroots, tol, &seeds)
    }

    /// Solve the lowest `nroots` biorthogonal `EA-EOM-CCSDT` eigenstates seeded from right-only SD roots.
    pub fn solve_with_right_seeds(
        &self,
        nroots: usize,
        tol: f64,
        sd_seeds: &[EaRightRoot],
    ) -> Result<Vec<EaSdtRoot>> {
        let seeds: Vec<(&[f64], f64)> =
            sd_seeds.iter().map(|s| (s.right.as_slice(), s.energy)).collect();
        self.solve_with_seeds(nroots, tol, &seeds)
    }

    /// Solve the biorthogonal `EA-EOM-CCSDT` eigenstate tracking the quasiparticle orbital
    /// `v_idx` (arbitrary ordinal `>= 0`) seeded from its converged `EA-EOM-CCSD` root `sd_root`.
    ///
    /// Uses intermediate-normalization Pulay DIIS (`right[s_pos] = 1.0`, `E = (H right)[s_pos]`)
    /// initialized with the perturbative `3p2h` seed from `sd_root.right`, followed by a
    /// bordered GMRES solve for the biorthogonal left eigenvector at the converged eigenvalue `E`
    /// initialized from `sd_root.left` and its perturbative `3p2h` complement. Tracks excited
    /// (`ordinal >= 1`) eigenstates cleanly without collapsing onto lower roots.
    pub fn solve_for_orbital_with_sd_root(
        &self,
        v_idx: usize,
        sd_root: &EaRoot,
        tol: f64,
        max_iters: usize,
    ) -> Result<EaSdtRoot> {
        self.ea_sd.check_root(sd_root)?;
        let s_pos = self.ea_sd.singles.iter().position(|&p| p == v_idx).ok_or_else(|| {
            anyhow::anyhow!(
                "EA-CCSDT orbital {v_idx} is absent from sector kappa={}",
                self.ea_sd.kappa
            )
        })?;
        ensure!(tol.is_finite() && tol > 0.0, "invalid EA-CCSDT tolerance {tol:e}");
        let dim = self.dimension();
        let nsd = self.sd_dim();
        let n1 = self.ea_sd.singles.len();
        let prof = super::sdt_prof();
        let t_plan = Instant::now();
        let plan = self.build_action_plan();
        let plan_ms = t_plan.elapsed().as_secs_f64() * 1e3;
        let act_prof = prof.then(|| RefCell::new(EaActionProf::default()));

        // 1. Initialize right eigenvector in intermediate normalization `right[s_pos] = 1.0`
        //    plus leading perturbative `3p2h` amplitudes `(H_{3,1} R_1 + H_{3,2} R_2) / (E - D_3)`.
        let mut right = vec![0.0; dim];
        let pivot = sd_root.right[s_pos];
        if pivot.is_finite() && pivot.abs() > 0.1 {
            let inv_p = 1.0 / pivot;
            for (dst, &src) in right[..nsd].iter_mut().zip(&sd_root.right) {
                *dst = src * inv_p;
            }
            right[s_pos] = 1.0;
        } else {
            right[s_pos] = 1.0;
        }
        if !self.t3_basis.is_empty() {
            let t3_opt = if self.t3_v.is_empty() { None } else { Some(self.t3_v.as_ref()) };
            let core_t3_opt = if self.core_t3_basis.is_empty() {
                None
            } else {
                Some((self.core_t3_basis.as_ref(), self.t3.as_slice()))
            };
            let mut r3 = match plan.as_ref() {
                Some(p) => self.h3.apply_3_2_ea_with_plan(
                    p,
                    &self.ea_sd.pairs,
                    &self.t3_basis,
                    &right[n1..nsd],
                    false,
                    t3_opt,
                    core_t3_opt,
                ),
                None => self.h3.apply_3_2_ea(
                    &self.ea_sd.pairs,
                    &self.t3_basis,
                    &right[n1..nsd],
                    false,
                    t3_opt,
                    core_t3_opt,
                ),
            };
            if n1 > 0 {
                let r1_m = colmat::Mat::from_fn(n1, 1, |r, _| right[r]);
                let from_1 = crate::linalg::matmul(&self.h_3_1, &r1_m);
                for (r, slot) in r3.iter_mut().enumerate() {
                    *slot += from_1[(r, 0)];
                }
            }
            for (i, v) in r3.into_iter().enumerate() {
                let denom = sd_root.energy - self.t3_basis.diagonal[i];
                if denom.abs() > 1e-8 {
                    right[nsd + i] = v / denom;
                }
            }
        }

        // 2. Solve right eigenproblem with Pulay DIIS keeping `right[s_pos] = 1.0`.
        let vec_bytes = dim.saturating_mul(std::mem::size_of::<f64>());
        let diis_depth = if vec_bytes > 32_000_000 { 4 } else { 8 };
        let mut diis = crate::dcb::all_order::DiisMixer::new(diis_depth);
        let step_tol = tol.clamp(1e-13, 1e-9);
        let mut energy = sd_root.energy;
        let mut converged = false;
        let mut last_res_l2 = f64::INFINITY;
        let mut x_old = Vec::with_capacity(dim.saturating_sub(1));
        let mut x_new = Vec::with_capacity(dim.saturating_sub(1));
        let mut r_calls = 0usize;
        let t_r = Instant::now();
        const GAP_MIN: f64 = 0.05;
        for iter in 0..max_iters {
            r_calls += 1;
            let ax = match &act_prof {
                Some(ap) => {
                    let mut guard = ap.borrow_mut();
                    self.action_with_plan(&right, false, plan.as_ref(), Some(&mut guard))
                }
                None => self.action_with_plan(&right, false, plan.as_ref(), None),
            };
            let e_new = ax[s_pos];
            ensure!(e_new.is_finite(), "nonfinite EA-CCSDT energy at orbital {v_idx}");
            let de = if iter == 0 { f64::INFINITY } else { (e_new - energy).abs() };
            let r_norm = solver::norm(&right).max(1.0);
            let mut res_sq = 0.0_f64;
            let mut step_inf = de;
            x_old.clear();
            x_new.clear();
            for i in 0..dim {
                if i == s_pos {
                    continue;
                }
                let r_i = ax[i] - e_new * right[i];
                ensure!(r_i.is_finite(), "nonfinite EA-CCSDT residual at orbital {v_idx}");
                res_sq += r_i * r_i;
                let gap = self.diagonal[i] - e_new;
                let denom = if gap.abs() < GAP_MIN {
                    if gap >= 0.0 {
                        GAP_MIN
                    } else {
                        -GAP_MIN
                    }
                } else {
                    gap
                };
                let delta = -r_i / denom;
                step_inf = step_inf.max(delta.abs());
                x_old.push(right[i]);
                x_new.push(right[i] + delta);
            }
            energy = e_new;
            let res_l2 = res_sq.sqrt();
            last_res_l2 = res_l2;
            if dim == 1
                || (res_l2 <= step_tol * r_norm && (iter == 0 || step_inf <= 10.0 * step_tol))
            {
                converged = true;
                break;
            }
            let next = diis.extrapolate(&x_old, &x_new, 0.7);
            let mut k = 0;
            for (i, slot) in right.iter_mut().enumerate() {
                if i != s_pos {
                    *slot = next[k];
                    k += 1;
                }
            }
        }
        let r_ms = t_r.elapsed().as_secs_f64() * 1e3;
        ensure!(
            converged,
            "EA-CCSDT orbital {v_idx} (kappa={}) DIIS did not converge in {max_iters} iterations",
            self.ea_sd.kappa
        );

        let rn = solver::norm(&right);
        ensure!(rn.is_finite() && rn > 0.0, "zero EA-CCSDT right eigenvector");
        right.iter_mut().for_each(|v| *v /= rn);
        let rres = last_res_l2 / rn;
        ensure!(
            rres.is_finite() && rres <= (10.0 * tol).max(1e-10 * (1.0 + energy.abs())),
            "EA-CCSDT right residual {rres:e} at {energy} Ha"
        );

        // 3. Solve biorthogonal left eigenproblem via bordered GMRES at exact eigenvalue `energy`:
        //      [ H^T - E I   u ] [ L  ] = [ 0 ]
        //      [   u^T       0 ] [ mu ]   [ 1 ]
        let u = &right;
        let mut l0 = vec![0.0; dim];
        l0[..nsd].copy_from_slice(&sd_root.left);
        if !self.t3_basis.is_empty() {
            let from_12 = match plan.as_ref() {
                Some(p) => self.h3.apply_12_from_3_ea_transpose_with_plan(
                    p,
                    &self.ea_sd.singles,
                    &self.ea_sd.pairs,
                    &self.t3_basis,
                    &sd_root.left,
                ),
                None => self.h3.apply_12_from_3_ea_transpose(
                    &self.ea_sd.singles,
                    &self.ea_sd.pairs,
                    &self.t3_basis,
                    &sd_root.left,
                ),
            };
            for (i, v) in from_12.into_iter().enumerate() {
                let denom = energy - self.t3_basis.diagonal[i];
                if denom.abs() > 1e-8 {
                    l0[nsd + i] = v / denom;
                }
            }
        }
        let ov0 = solver::dot(u, &l0);
        let mut x0 = Vec::with_capacity(dim + 1);
        if ov0.is_finite() && ov0.abs() > 1e-6 {
            let inv_ov = 1.0 / ov0;
            x0.extend(l0.iter().map(|&v| v * inv_ov));
        } else {
            x0.extend_from_slice(u);
        }
        x0.push(0.0);

        const D_MIN: f64 = 0.25;
        let mut inv_d: Vec<f64> = self
            .diagonal
            .iter()
            .map(|&e| {
                let d = e - energy;
                let reg = if d.abs() < D_MIN {
                    if d >= 0.0 {
                        D_MIN
                    } else {
                        -D_MIN
                    }
                } else {
                    d
                };
                1.0 / reg
            })
            .collect();
        let mut alpha: f64 = u.iter().zip(&inv_d).map(|(&ui, &id)| ui * ui * id).sum();
        if !alpha.is_finite() || alpha.abs() < 0.1 {
            for id in &mut inv_d {
                *id = id.abs();
            }
            alpha = u.iter().zip(&inv_d).map(|(&ui, &id)| ui * ui * id).sum();
        }
        let pre_bordered = |z: &mut [f64]| {
            let (zv, zb) = z.split_at_mut(dim);
            let b_val = zb[0];
            let wa: f64 =
                u.iter().zip(&inv_d).zip(zv.iter()).map(|((&ui, &id), &ai)| ui * id * ai).sum();
            let mu = (wa - b_val) / alpha;
            for ((zi, &id), &ui) in zv.iter_mut().zip(&inv_d).zip(u.iter()) {
                *zi = id * (*zi - mu * ui);
            }
            zb[0] = mu;
        };
        let l_calls = Cell::new(0usize);
        let apply_bordered = |y: &[f64]| -> Vec<f64> {
            l_calls.set(l_calls.get() + 1);
            let (v, border) = y.split_at(dim);
            let mut out = match &act_prof {
                Some(ap) => {
                    let mut guard = ap.borrow_mut();
                    self.action_with_plan(v, true, plan.as_ref(), Some(&mut guard))
                }
                None => self.action_with_plan(v, true, plan.as_ref(), None),
            };
            let b0 = border[0];
            for ((oi, &ui), &vi) in out.iter_mut().zip(u.iter()).zip(v) {
                *oi += ui * b0 - energy * vi;
            }
            out.push(solver::dot(u, v));
            out
        };
        let mut rhs = vec![0.0; dim + 1];
        rhs[dim] = 1.0;
        let max_krylov = (64_000_000 / (2 * vec_bytes.max(1))).clamp(8, 32);
        let left_tol = (tol * 0.1).clamp(1e-13, 1e-10);
        let t_l = Instant::now();
        let mut left = solver::linear_preconditioned_fast_trial(
            &rhs,
            Some(&x0),
            left_tol,
            1.0 + energy.abs(),
            max_krylov,
            pre_bordered,
            apply_bordered,
        )?;
        let l_ms = t_l.elapsed().as_secs_f64() * 1e3;
        left.truncate(dim);
        let overlap = solver::dot(&left, &right);
        ensure!(
            overlap.is_finite() && overlap.abs() > 1e-14,
            "singular EA-CCSDT biorthogonal overlap"
        );
        left.iter_mut().for_each(|v| *v /= overlap);

        let at_l = match &act_prof {
            Some(ap) => {
                let mut guard = ap.borrow_mut();
                self.action_with_plan(&left, true, plan.as_ref(), Some(&mut guard))
            }
            None => self.action_with_plan(&left, true, plan.as_ref(), None),
        };
        let mut lres_sq = 0.0_f64;
        for (&a, &x) in at_l.iter().zip(&left) {
            let d = a - energy * x;
            lres_sq += d * d;
        }
        let ln = solver::norm(&left).max(1e-30);
        let lres = lres_sq.sqrt() / ln;
        if let Some(ap) = act_prof {
            let p = ap.into_inner();
            eprintln!(
                "[sdt-prof] ea_orb kap={} v={v_idx} nsd={nsd} n3={} plan_ms={plan_ms:.1} r_ms={r_ms:.1} ({r_calls}) l_ms={l_ms:.1} ({}) [ea33={:.1} f12={:.1} f32={:.1}]",
                self.ea_sd.kappa,
                self.t3_basis.len(),
                l_calls.get(),
                p.ea33_ms,
                p.f12_ms,
                p.f32_t3_ms
            );
        }
        ensure!(
            lres.is_finite() && lres <= (50.0 * tol).max(1e-10 * (1.0 + energy.abs())),
            "biorthogonal EA-CCSDT left residual {lres:e} at {energy} Ha"
        );
        ensure!(
            (solver::dot(&left, &right) - 1.0).abs() < 1e-10,
            "EA-CCSDT biorthogonalization failed"
        );
        Ok(EaSdtRoot {
            energy,
            right,
            left,
            residual: lres,
            right_residual: rres,
            kappa: self.ea_sd.kappa,
            ref_key: self.ref_key,
        })
    }

    /// Solve the lowest `nroots` right-only `EA-EOM-CCSDT` eigenstates seeded from right-only SD roots.
    pub fn solve_right_with_right_seeds(
        &self,
        nroots: usize,
        tol: f64,
        sd_seeds: &[EaRightRoot],
    ) -> Result<Vec<EaSdtRightRoot>> {
        let dim = self.dimension();
        ensure!(nroots > 0 && nroots <= dim, "requested {nroots} EA-CCSDT roots in dim {dim}");
        let seeds: Vec<(&[f64], f64)> =
            sd_seeds.iter().map(|s| (s.right.as_slice(), s.energy)).collect();
        let prof = super::sdt_prof();
        let t_plan = Instant::now();
        let plan = self.build_action_plan();
        let plan_ms = t_plan.elapsed().as_secs_f64() * 1e3;
        let max_sub = 30.max(4 * nroots);
        let act_prof = prof.then(|| RefCell::new(EaActionProf::default()));
        let (right, seed_ms, dav_r_ms, r_calls) =
            self.solve_right_inner(nroots, tol, max_sub, &seeds, plan.as_ref(), act_prof.as_ref())?;
        if let Some(ap) = act_prof {
            let p = ap.into_inner();
            eprintln!(
                "[sdt-prof] ea_solve_r kap={} nsd={} n3={} plan_ms={plan_ms:.1} seed_ms={seed_ms:.1} dav_r_ms={dav_r_ms:.1} ({r_calls}) [ea33={:.1} f12={:.1} f32={:.1}]",
                self.ea_sd.kappa,
                self.sd_dim(),
                self.t3_basis.len(),
                p.ea33_ms,
                p.f12_ms,
                p.f32_t3_ms
            );
        }
        ensure!(
            right.len() == nroots,
            "EA-CCSDT returned {} right roots for {nroots} requested",
            right.len(),
        );
        let mut out = Vec::with_capacity(nroots);
        for r in right {
            let mut rv = r.vector;
            let rn = solver::norm(&rv);
            rv.iter_mut().for_each(|v| *v /= rn);
            let mut rres_v = r.image;
            for (u, &x) in rres_v.iter_mut().zip(&rv) {
                *u = *u / rn - r.omega * x;
            }
            let rres = solver::norm(&rres_v);
            ensure!(
                rres.is_finite() && rres <= (10.0 * tol).max(1e-10 * (1.0 + r.omega.abs())),
                "EA-CCSDT right residual {rres:e} at {} Ha",
                r.omega
            );
            out.push(EaSdtRightRoot { energy: r.omega, right_residual: rres });
        }
        Ok(out)
    }

    fn solve_right_inner(
        &self,
        nroots: usize,
        tol: f64,
        max_sub: usize,
        sd_seeds: &[(&[f64], f64)],
        plan: Option<&EaActionPlan>,
        act_prof: Option<&RefCell<EaActionProf>>,
    ) -> Result<(Vec<solver::Ritz>, f64, f64, usize)> {
        let dim = self.dimension();
        let nsd = self.sd_dim();
        let t_seed = Instant::now();
        let mut r_guesses = Vec::new();
        for &(seed_right, seed_energy) in sd_seeds.iter().take(nroots) {
            ensure!(
                seed_right.len() == nsd,
                "EA-CCSDT seed length {} does not match SD dim {nsd}",
                seed_right.len()
            );
            let mut rv = vec![0.0; dim];
            rv[..nsd].copy_from_slice(seed_right);
            if !self.t3_basis.is_empty() {
                let n1 = self.ea_sd.singles.len();
                let t3_opt = if self.t3_v.is_empty() { None } else { Some(self.t3_v.as_ref()) };
                let core_t3_opt = if self.core_t3_basis.is_empty() {
                    None
                } else {
                    Some((self.core_t3_basis.as_ref(), self.t3.as_slice()))
                };
                let r3 = match plan {
                    Some(p) => self.h3.apply_3_2_ea_with_plan(
                        p,
                        &self.ea_sd.pairs,
                        &self.t3_basis,
                        &seed_right[n1..],
                        false,
                        t3_opt,
                        core_t3_opt,
                    ),
                    None => self.h3.apply_3_2_ea(
                        &self.ea_sd.pairs,
                        &self.t3_basis,
                        &seed_right[n1..],
                        false,
                        t3_opt,
                        core_t3_opt,
                    ),
                };
                for (i, v) in r3.into_iter().enumerate() {
                    let denom = seed_energy - self.t3_basis.diagonal[i];
                    if denom.abs() > 1e-8 {
                        rv[nsd + i] = v / denom;
                    }
                }
            }
            r_guesses.push(rv);
        }
        if r_guesses.is_empty() {
            let mut order: Vec<usize> = (0..dim).collect();
            order.sort_by(|&a, &b| self.diagonal[a].total_cmp(&self.diagonal[b]));
            for &i in order.iter().take(nroots.max(2)) {
                let mut v = vec![0.0; dim];
                v[i] = 1.0;
                r_guesses.push(v);
            }
        }
        let seed_ms = t_seed.elapsed().as_secs_f64() * 1e3;
        let r_refs: Vec<&[f64]> = r_guesses.iter().map(Vec::as_slice).collect();
        let r_calls = Cell::new(0usize);
        let t_r = Instant::now();
        let right = solver::davidson_bounded(&self.diagonal, nroots, tol, max_sub, &r_refs, |x| {
            r_calls.set(r_calls.get() + 1);
            match act_prof {
                Some(ap) => {
                    let mut guard = ap.borrow_mut();
                    self.action_with_plan(x, false, plan, Some(&mut guard))
                }
                None => self.action_with_plan(x, false, plan, None),
            }
        })?;
        let dav_r_ms = t_r.elapsed().as_secs_f64() * 1e3;
        Ok((right, seed_ms, dav_r_ms, r_calls.get()))
    }

    fn solve_with_seeds(
        &self,
        nroots: usize,
        tol: f64,
        sd_seeds: &[(&[f64], f64)],
    ) -> Result<Vec<EaSdtRoot>> {
        let dim = self.dimension();
        let nsd = self.sd_dim();
        ensure!(nroots > 0 && nroots <= dim, "requested {nroots} EA-CCSDT roots in dim {dim}");
        let prof = super::sdt_prof();
        let t_plan = Instant::now();
        let plan = self.build_action_plan();
        let plan_ms = t_plan.elapsed().as_secs_f64() * 1e3;
        let max_sub = 30.max(4 * nroots);
        let act_prof = prof.then(|| RefCell::new(EaActionProf::default()));
        let (right, seed_ms, dav_r_ms, r_calls) = self.solve_right_inner(
            nroots,
            tol,
            max_sub,
            sd_seeds,
            plan.as_ref(),
            act_prof.as_ref(),
        )?;
        let l_refs: Vec<&[f64]> = right.iter().map(|r| r.vector.as_slice()).collect();
        let l_calls = Cell::new(0usize);
        let t_l = Instant::now();
        let left = solver::davidson_bounded(&self.diagonal, nroots, tol, max_sub, &l_refs, |x| {
            l_calls.set(l_calls.get() + 1);
            match &act_prof {
                Some(ap) => {
                    let mut guard = ap.borrow_mut();
                    self.action_with_plan(x, true, plan.as_ref(), Some(&mut guard))
                }
                None => self.action_with_plan(x, true, plan.as_ref(), None),
            }
        })?;
        let dav_l_ms = t_l.elapsed().as_secs_f64() * 1e3;
        if let Some(ap) = act_prof {
            let p = ap.into_inner();
            eprintln!(
                "[sdt-prof] ea_solve kap={} nsd={nsd} n3={} plan_ms={plan_ms:.1} seed_ms={seed_ms:.1} dav_r_ms={dav_r_ms:.1} ({r_calls}) dav_l_ms={dav_l_ms:.1} ({}) [ea33={:.1} f12={:.1} f32={:.1}]",
                self.ea_sd.kappa,
                self.t3_basis.len(),
                l_calls.get(),
                p.ea33_ms,
                p.f12_ms,
                p.f32_t3_ms
            );
        }
        ensure!(
            right.len() == nroots && left.len() == nroots,
            "EA-CCSDT returned {} right and {} left roots for {nroots} requested",
            right.len(),
            left.len()
        );
        for (r, l) in right.iter().zip(&left) {
            ensure!(
                (r.omega - l.omega).abs() <= 20.0 * tol.max(1e-14) * (1.0 + r.omega.abs()),
                "unmatched left EA-CCSDT root at {} Ha (left {} Ha)",
                r.omega,
                l.omega
            );
        }
        let overlap = colmat::Mat::from_fn(nroots, nroots, |i, j| {
            solver::dot(&left[i].vector, &right[j].vector)
        });
        let inverse = crate::linalg::LuFactor::new(&overlap)
            .try_inverse()
            .ok_or_else(|| anyhow::anyhow!("defective EA-CCSDT eigenspace"))?;
        let mut out = Vec::with_capacity(nroots);
        for (i, r) in right.into_iter().enumerate() {
            let mut rv = r.vector;
            let rn = solver::norm(&rv);
            rv.iter_mut().for_each(|v| *v /= rn);
            let mut rres_v = r.image;
            for (u, &x) in rres_v.iter_mut().zip(&rv) {
                *u = *u / rn - r.omega * x;
            }
            let rres = solver::norm(&rres_v);
            ensure!(
                rres.is_finite() && rres <= (10.0 * tol).max(1e-10 * (1.0 + r.omega.abs())),
                "EA-CCSDT right residual {rres:e} at {} Ha",
                r.omega
            );

            let mut lv = vec![0.0; dim];
            let mut lres_v = vec![0.0; dim];
            for (j, l) in left.iter().enumerate() {
                let w = inverse[(i, j)] * rn;
                for (u, &v) in lv.iter_mut().zip(&l.vector) {
                    *u += w * v;
                }
                for ((u, &av), &v) in lres_v.iter_mut().zip(&l.image).zip(&l.vector) {
                    *u += w * (av - r.omega * v);
                }
            }
            let ln = solver::norm(&lv).max(1e-30);
            let lres = solver::norm(&lres_v) / ln;
            ensure!(
                lres.is_finite() && lres <= (50.0 * tol).max(1e-10 * (1.0 + r.omega.abs())),
                "biorthogonal EA-CCSDT left residual {lres:e} at {} Ha",
                r.omega
            );
            out.push(EaSdtRoot {
                energy: r.omega,
                right: rv,
                left: lv,
                residual: lres,
                right_residual: rres,
                kappa: self.ea_sd.kappa,
                ref_key: self.ref_key,
            });
        }
        for (i, li) in out.iter().enumerate() {
            for (j, rj) in out.iter().enumerate() {
                let want = if i == j { 1.0 } else { 0.0 };
                let got = solver::dot(&li.left, &rj.right);
                ensure!(
                    (got - want).abs() < 1e-10,
                    "EA-CCSDT biorthogonalization failed at ({i},{j}): {got} vs {want}"
                );
            }
        }
        Ok(out)
    }
}
