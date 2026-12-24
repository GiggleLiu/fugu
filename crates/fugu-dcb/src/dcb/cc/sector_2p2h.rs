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
        Ok(Self::build(RadialHBar::checked(cs, core)?, k, parity))
    }
    pub(super) fn build(hbar: Arc<RadialHBar<'a>>, k: usize, parity: u8) -> Self {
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
    pub(in crate::dcb::cc) fn apply_1_from_2(&self, x2: &[f64]) -> Vec<f64> {
        let ns = self.basis.singles.len();
        assert_eq!(x2.len(), self.basis.doubles.len());
        let mut x = vec![0.0; ns + x2.len()];
        x[ns..].copy_from_slice(x2);
        let mut y = vec![0.0; x.len()];
        self.mixed.apply(&self.traces, &x, &mut y, false);
        y.truncate(ns);
        y
    }
    pub(in crate::dcb::cc) fn apply_1_from_2_transpose(&self, y1: &[f64]) -> Vec<f64> {
        let ns = self.basis.singles.len();
        let nd = self.basis.doubles.len();
        assert_eq!(y1.len(), ns);
        let mut x = vec![0.0; ns + nd];
        x[..ns].copy_from_slice(y1);
        let mut y = vec![0.0; ns + nd];
        self.mixed.apply(&self.traces, &x, &mut y, true);
        y.split_off(ns)
    }
    pub(super) fn apply(&self, x: &[f64]) -> Vec<f64> {
        self.action(x, false)
    }
    /// Solve (A - shift I)x = drive.
    pub(super) fn shifted_solve(&self, drive: &[f64], shift: f64) -> Result<Vec<f64>> {
        ensure!(shift.is_finite(), "nonfinite response frequency");
        let diagonal: Vec<_> = self.basis.diagonal.iter().map(|&d| d - shift).collect();
        super::solver::linear(&diagonal, drive, 1e-14, |x| {
            let mut y = self.apply(x);
            for (out, &v) in y.iter_mut().zip(x) {
                *out -= shift * v;
            }
            y
        })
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
