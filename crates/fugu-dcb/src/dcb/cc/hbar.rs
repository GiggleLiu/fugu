//! Sector-independent radial matrix elements of the converged core Hamiltonian.

use super::mixed::Vertices;
use super::{basis::Basis, ladders::Ladders};
use crate::dcb::all_order::{CcsdCore, CoulombSpace};
use anyhow::{ensure, Result};
use colmat::Mat;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

pub(super) struct RadialHBar<'a> {
    pub(super) cs: &'a CoulombSpace,
    pub(super) core: &'a CcsdCore,
    pub(super) ladders: Arc<Ladders<'a>>,
    pub(super) mixed: Arc<Vertices<'a>>,
    pub(super) pos: Vec<usize>,
    pub(super) key: u64,
}

impl<'a> RadialHBar<'a> {
    pub(super) fn checked(cs: &'a CoulombSpace, core: &'a CcsdCore) -> Result<Arc<Self>> {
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
            "response requires a converged CCSD reference"
        );
        ensure!(
            core.hbar.reference_key == cs.reference_key(),
            "CCSD amplitudes belong to a different orbital space or Hamiltonian"
        );
        Ok(Arc::new(Self::new(cs, core)))
    }

    pub(super) fn new(cs: &'a CoulombSpace, core: &'a CcsdCore) -> Self {
        Self::new_timed(cs, core).0
    }

    pub(super) fn new_active_timed(
        cs: &'a CoulombSpace,
        core: &'a CcsdCore,
        active_core: &[usize],
        active_virt: &[usize],
    ) -> (Self, f64, f64) {
        let mut pos = vec![usize::MAX; cs.orbs.len()];
        for ids in [&cs.core_indices, &cs.virt_indices] {
            for (i, &p) in ids.iter().enumerate() {
                pos[p] = i;
            }
        }
        let t_l = std::time::Instant::now();
        let ladders = Arc::new(Ladders::new(cs, core));
        let lad_ms = t_l.elapsed().as_secs_f64() * 1e3;
        let t_v = std::time::Instant::now();
        let mixed =
            Arc::new(Vertices::new_active(cs, core, ladders.clone(), active_core, active_virt));
        let vert_ms = t_v.elapsed().as_secs_f64() * 1e3;
        let mut key = std::collections::hash_map::DefaultHasher::new();
        core.hbar.reference_key.hash(&mut key);
        for x in core.core.t1.iter().chain(&core.core.t2.data) {
            x.to_bits().hash(&mut key);
        }
        (Self { cs, core, pos, ladders, mixed, key: key.finish() }, lad_ms, vert_ms)
    }

    #[allow(dead_code)]
    pub(super) fn new_timed(cs: &'a CoulombSpace, core: &'a CcsdCore) -> (Self, f64, f64) {
        Self::new_active_timed(cs, core, &cs.core_indices, &cs.virt_indices)
    }

    pub(super) fn f(&self, p: usize, q: usize) -> f64 {
        let cs = self.cs;
        let (a, b) = (&cs.orbs[p], &cs.orbs[q]);
        if a.kappa != b.kappa {
            return 0.;
        }
        let (u, v) = (self.pos[p], self.pos[q]);
        let h = &self.core.hbar;
        let nv = cs.virt_indices.len();
        let corr = match (a.is_core, b.is_core) {
            (true, true) => h.f_ca_bar[u * cs.core_indices.len() + v],
            (false, false) => h.f_mr_bar[u * nv + v],
            (true, false) => h.f_ar[u * nv + v],
            (false, true) => unreachable!("the vo block is the converged singles residual"),
        };
        corr + if p == q { a.energy_au } else { 0. }
    }

    pub(super) fn singles(&self, basis: &Basis) -> Mat<f64> {
        let n = basis.singles.len();
        Mat::from_fn(n, n, |u, v| {
            let x = basis.singles[u];
            let y = basis.singles[v];
            let ph = &self.core.hbar.w_ph_bar[basis.k][usize::from(basis.parity)];
            let row = |i, a| ph.row_of()[self.pos[i] * self.cs.virt_indices.len() + self.pos[a]];
            let mut h = ph.mat()[(row(x.i, x.a), row(y.i, y.a))];
            if x.i == y.i {
                h += self.f(x.a, y.a);
            }
            if x.a == y.a {
                h -= self.f(y.i, x.i);
            }
            h
        })
    }
}
