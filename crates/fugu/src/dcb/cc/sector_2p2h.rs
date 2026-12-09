//! Connected Jacobian in an orthonormal sector of fixed rank and parity.
use super::mixed::Mixed;
use super::{basis::Basis, hbar::RadialHBar, ladders::LadderPlan, rings::Rings, traces::TracePlan};
use crate::dcb::all_order::{CcsdCore, CoulombSpace};
use crate::linalg::{matmul, matmul_tr_a};
use anyhow::{ensure, Result};
use colmat::Mat;
use std::sync::Arc;

pub(super) struct Sector<'a> {
    pub(super) hbar: Arc<RadialHBar<'a>>,
    pub(super) basis: Basis,
    singles: Mat<f64>,
    ladder_plan: LadderPlan,
    rings: Rings,
    mixed: Mixed<'a>,
    traces: TracePlan,
}

impl<'a> Sector<'a> {
    pub(super) fn new(
        cs: &'a CoulombSpace,
        core: &'a CcsdCore,
        k: usize,
        parity: u8,
    ) -> Result<Self> {
        ensure!(parity <= 1, "parity must be 0 (even) or 1 (odd)");
        let (nc, nv) = (cs.core_indices.len(), cs.virt_indices.len());
        ensure!(nc > 0 && nv > 0, "empty active occupied or virtual space");
        let t = &core.core.t2;
        ensure!(
            t.n_v == nv
                && t.n_h1 == nc
                && t.n_h2 == nc
                && t.k_max == cs.k_max
                && core.core.t1.len() == nc * nv,
            "CCSD amplitude dimensions differ from orbital space"
        );
        ensure!(
            core.is_converged() && core.e_corr_core_au.is_finite(),
            "EE requires a converged CCSD reference"
        );
        ensure!(
            core.hbar.reference_key == cs.reference_key(),
            "CCSD amplitudes belong to a different orbital space or Hamiltonian"
        );
        Ok(Self::build(Arc::new(RadialHBar::new(cs, core)), k, parity))
    }
    fn build(hbar: Arc<RadialHBar<'a>>, k: usize, parity: u8) -> Self {
        let basis = Basis::new(hbar.cs, k, parity);
        let singles = hbar.singles(&basis);
        let ladder_plan = hbar.ladders.plan(&basis);
        let rings = Rings::new(&hbar, &basis);
        let traces = TracePlan::new(&hbar, &basis);
        let mixed = Mixed::new(&hbar, &basis);
        Self { hbar, basis, singles, ladder_plan, rings, traces, mixed }
    }
    pub(super) fn singles_block(&self) -> &Mat<f64> {
        &self.singles
    }
    pub(super) fn space(&self) -> &'a CoulombSpace {
        self.hbar.cs
    }
    pub(super) fn core(&self) -> &'a CcsdCore {
        self.hbar.core
    }
    pub(super) fn with_symmetry(&self, k: usize, parity: u8) -> Result<Self> {
        ensure!(parity <= 1, "parity must be 0 (even) or 1 (odd)");
        Ok(Self::build(self.hbar.clone(), k, parity))
    }
    pub(super) fn apply(&self, x: &[f64]) -> Vec<f64> {
        self.action(x, false)
    }
    pub(super) fn apply_transpose(&self, x: &[f64]) -> Vec<f64> {
        self.action(x, true)
    }
    fn action(&self, x: &[f64], transpose: bool) -> Vec<f64> {
        assert_eq!(x.len(), self.basis.diagonal.len());
        let n = self.basis.singles.len();
        let mut y = vec![0.; x.len()];
        let (s, d) = y.split_at_mut(n);
        let xs = Mat::from_fn(n, 1, |i, _| x[i]);
        let ys =
            if transpose { matmul_tr_a(&self.singles, &xs) } else { matmul(&self.singles, &xs) };
        for (i, v) in s.iter_mut().enumerate() {
            *v = ys[(i, 0)];
        }
        self.hbar.ladders.apply(&self.ladder_plan, &x[n..], d, transpose);
        self.rings.apply(&self.hbar, &x[n..], d, transpose);
        self.traces.apply(&x[n..], d, transpose);
        self.mixed.apply(&self.traces, x, &mut y, transpose);
        y
    }
}
