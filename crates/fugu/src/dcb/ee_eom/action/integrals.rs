//! Magnetic components of the scalar particle-hole tensors in the core solver.

use super::super::basis::{SpinBasis, SpinOrb};
use crate::angular::wigner3j;
use crate::dcb::all_order::{CcsdCore, CoulombSpace};

pub(super) fn phase(n: f64) -> f64 {
    if n.round() as i32 & 1 == 0 {
        1.0
    } else {
        -1.0
    }
}

pub(in crate::dcb::ee_eom) struct SpinIntegrals<'a> {
    pub(super) cs: &'a CoulombSpace,
    pub(in crate::dcb::ee_eom) core: &'a CcsdCore,
    pub(super) spins: Vec<SpinOrb>,
    pub(super) pos: Vec<usize>,
    pub(super) no: usize,
    pub(super) nv: usize,
    angular: Vec<f64>,
    na: usize,
    angular_id: Vec<usize>,
}

impl<'a> SpinIntegrals<'a> {
    pub(in crate::dcb::ee_eom) fn new(
        cs: &'a CoulombSpace,
        core: &'a CcsdCore,
        spin: &SpinBasis,
    ) -> Self {
        let spins: Vec<_> = spin.occ.iter().chain(&spin.vir).copied().collect();
        let mut pos = vec![0; cs.orbs.len()];
        for ids in [&cs.core_indices, &cs.virt_indices] {
            for (i, &orb) in ids.iter().enumerate() {
                pos[orb] = i;
            }
        }
        let mut states = Vec::new();
        let angular_id = spins
            .iter()
            .map(|s| {
                let state = ((2. * cs.orbs[s.orb].j) as i32, s.m2);
                if let Some(i) = states.iter().position(|&existing| existing == state) {
                    i
                } else {
                    states.push(state);
                    states.len() - 1
                }
            })
            .collect();
        let na = states.len();
        let mut angular = Vec::new();
        for &(jp, mp) in &states {
            for &(jr, mr) in &states {
                for k in 0..=cs.k_max {
                    angular.push(
                        phase((jp - mp) as f64 / 2.)
                            * wigner3j(
                                jp as f64 / 2.,
                                k as f64,
                                jr as f64 / 2.,
                                -0.5 * mp as f64,
                                (mp - mr) as f64 / 2.,
                                mr as f64 / 2.,
                            ),
                    );
                }
            }
        }
        Self {
            cs,
            core,
            spins,
            pos,
            no: spin.occ.len(),
            nv: spin.vir.len(),
            angular,
            na,
            angular_id,
        }
    }

    pub(super) fn compatible(&self, p: usize, q: usize, r: usize, s: usize) -> bool {
        let [p, q, r, s] = [p, q, r, s].map(|i| self.spins[i]);
        p.m2 + q.m2 == r.m2 + s.m2
            && (self.cs.orbs[p.orb].l
                + self.cs.orbs[q.orb].l
                + self.cs.orbs[r.orb].l
                + self.cs.orbs[s.orb].l)
                .is_multiple_of(2)
    }

    fn expand(&self, ids: [usize; 4], reduced: impl Fn(usize) -> f64) -> f64 {
        let [_, q, _, s] = ids;
        let mu = (self.spins[q].m2 - self.spins[s].m2) / 2;
        let [p, q, r, s] = ids.map(|i| self.angular_id[i]);
        let nk = self.cs.k_max + 1;
        let pr = (p * self.na + r) * nk;
        let qs = (q * self.na + s) * nk;
        let mut acc = 0.;
        for k in mu.unsigned_abs() as usize..nk {
            let w = self.angular[pr + k] * self.angular[qs + k];
            if w != 0. {
                acc += if (k as i32 - mu) & 1 == 0 { w } else { -w } * reduced(k);
            }
        }
        acc
    }

    fn coul(&self, p: usize, q: usize, r: usize, s: usize, dressed: bool) -> f64 {
        if p == q || r == s || !self.compatible(p, q, r, s) {
            return 0.;
        }
        let direct = |u, v| {
            let ids = [p, q, u, v];
            let [a, b, i, j] = ids.map(|k| self.spins[k].orb);
            self.expand(ids, |k| {
                if dressed {
                    self.core.hbar.t1_coul.x_k(k, a, b, i, j)
                } else {
                    self.cs.x_k(k, a, b, i, j)
                }
            })
        };
        direct(r, s) - direct(s, r)
    }

    pub(in crate::dcb::ee_eom) fn bare(&self, p: usize, q: usize, r: usize, s: usize) -> f64 {
        self.coul(p, q, r, s, false)
    }

    pub(in crate::dcb::ee_eom) fn dressed(&self, p: usize, q: usize, r: usize, s: usize) -> f64 {
        self.coul(p, q, r, s, true)
    }

    pub(in crate::dcb::ee_eom) fn t2(&self, a: usize, b: usize, i: usize, j: usize) -> f64 {
        let ids = [self.no + a, self.no + b, i, j];
        if a == b || i == j || !self.compatible(ids[0], ids[1], i, j) {
            return 0.;
        }
        let [a, b, i, j] = ids.map(|k| self.pos[self.spins[k].orb]);
        self.expand(ids, |k| self.core.core.t2_tilde.get(k, i, j, a, b))
    }

    pub(super) fn f(&self, p: usize, q: usize) -> f64 {
        let (sp, sq) = (self.spins[p], self.spins[q]);
        if sp.m2 != sq.m2 {
            return 0.;
        }
        self.radial_f(sp.orb, sq.orb)
    }

    pub(super) fn radial_f(&self, p: usize, q: usize) -> f64 {
        let (op, oq) = (&self.cs.orbs[p], &self.cs.orbs[q]);
        if op.kappa != oq.kappa {
            return 0.;
        }
        let (i, j) = (self.pos[p], self.pos[q]);
        let nv = self.cs.virt_indices.len();
        let nc = self.cs.core_indices.len();
        let h = &self.core.hbar;
        let corr = match (op.is_core, oq.is_core) {
            (true, true) => h.f_ca_bar[i * nc + j],
            (false, false) => h.f_mr_bar[i * nv + j],
            (true, false) => h.f_ar[i * nv + j],
            (false, true) => unreachable!("the vo block is the CC singles residual"),
        };
        corr + if p == q { op.energy_au } else { 0. }
    }
}

impl super::EeAction<'_> {
    /// Exact H11 in the time-reversed-hole phase convention of the coupled basis.
    pub(in crate::dcb::ee_eom) fn singles_block(
        &self,
        singles: &[(usize, usize)],
        j: usize,
        parity: u8,
    ) -> colmat::Mat<f64> {
        let v = &self.v;
        let nv = v.cs.virt_indices.len();
        colmat::Mat::from_fn(singles.len(), singles.len(), |row, col| {
            let (i, a) = singles[row];
            let (k, b) = singles[col];
            let ph = &v.core.hbar.w_ph_bar[j][parity as usize];
            let ir = ph.row_of[v.pos[i] * nv + v.pos[a]];
            let ic = ph.row_of[v.pos[k] * nv + v.pos[b]];
            let mut value = ph.mat[(ir, ic)];
            if i == k {
                value += v.radial_f(a, b);
            }
            if a == b {
                value -= v.radial_f(k, i);
            }
            value
        })
    }
}
