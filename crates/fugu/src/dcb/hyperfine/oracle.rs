//! Static TDHF for a real, axial perturbation, in individual magnetic spin orbitals.
//! Only the final comparison uses the Wigner–Eckart theorem. The driving term and
//! the two-electron Hamiltonian are evaluated in orbital × spin coordinates.

use std::collections::HashMap;

use colmat::{Col, Mat};

use super::{NuclearMagnetizationModel, Rpa4cM1Solution};
use crate::angular::{clebsch_gordan, wigner3j};
use crate::dcb::bspline::{j_from_kappa, l_from_kappa, BSplineGrid, DiracSpinor};
use crate::dcb::dirac_fock::{DcbConfig, DiracFockAtom};
use crate::linalg::lu_solve_vec;

#[derive(Clone, Copy)]
struct Substate {
    orbital: usize,
    m2: i32,
}

fn phase(n: i32) -> f64 {
    if n.rem_euclid(2) == 0 {
        1.0
    } else {
        -1.0
    }
}

/// <Ω_a|C^k_q|Ω_b>, summing the two Pauli spin components at fixed m_a and m_b.
/// For spin_flip, sum the ↑↓ and ↓↑ orbital integrals, each with its own q.
pub(super) fn spin_angular(ka: i32, ma2: i32, kb: i32, mb2: i32, k: usize, spin_flip: bool) -> f64 {
    let (la, lb) = (l_from_kappa(ka), l_from_kappa(kb));
    let gaunt_scale = (((2 * la + 1) * (2 * lb + 1)) as f64).sqrt()
        * wigner3j(la as f64, k as f64, lb as f64, 0.0, 0.0, 0.0);
    let mut angular = 0.0;
    for sa in [-1, 1] {
        let sb = if spin_flip { -sa } else { sa };
        let (mu, nu) = ((ma2 - sa) / 2, (mb2 - sb) / 2);
        let cg = |l: usize, ml: i32, s2: i32, kap: i32, m2: i32| {
            clebsch_gordan(
                l as f64,
                ml as f64,
                0.5,
                s2 as f64 / 2.0,
                j_from_kappa(kap),
                m2 as f64 / 2.0,
            )
        };
        angular += cg(la, mu, sa, ka, ma2)
            * cg(lb, nu, sb, kb, mb2)
            * phase(mu)
            * gaunt_scale
            * wigner3j(
                la as f64,
                k as f64,
                lb as f64,
                -f64::from(mu),
                f64::from(mu - nu),
                f64::from(nu),
            );
    }
    angular
}

struct MagneticBasis<'a> {
    grid: &'a BSplineGrid,
    orbitals: Vec<&'a DiracSpinor>,
    n_core: usize,
    angular: HashMap<(i32, i32, i32, i32, usize), f64>,
    slater: HashMap<(usize, usize, usize, usize, usize), f64>,
}

impl<'a> MagneticBasis<'a> {
    fn new(df: &'a DiracFockAtom) -> Self {
        let mut orbitals: Vec<_> = df.core_orbitals.iter().collect();
        let n_core = orbitals.len();
        for (kap, shell) in &df.spectrum {
            orbitals.extend(shell.iter().skip(df.n_core_by_kappa.get(kap).copied().unwrap_or(0)));
        }
        Self { grid: &df.grid, orbitals, n_core, angular: HashMap::new(), slater: HashMap::new() }
    }

    // With upper component P Ω_κ and lower iQ Ω_−κ, i(rhat × σ)_z
    // has spin-flip entries √2 C¹_{−1} and √2 C¹_{+1}, respectively.
    fn bare_m1_z(&self, a: Substate, b: Substate) -> f64 {
        if a.m2 != b.m2 {
            return 0.0;
        }
        let (a0, b0) = (self.orbitals[a.orbital], self.orbitals[b.orbital]);
        let ab = spin_angular(a0.kappa, a.m2, -b0.kappa, b.m2, 1, true);
        let ba = spin_angular(-a0.kappa, a.m2, b0.kappa, b.m2, 1, true);
        let radial: f64 = (0..self.grid.n_quad())
            .map(|i| {
                self.grid.w[i] / self.grid.r[i].powi(2)
                    * (ab * a0.p[i] * b0.q[i] - ba * a0.q[i] * b0.p[i])
            })
            .sum();
        std::f64::consts::SQRT_2 * radial
    }

    fn angular_c(&mut self, a: Substate, b: Substate, k: usize) -> f64 {
        let ka = self.orbitals[a.orbital].kappa;
        let kb = self.orbitals[b.orbital].kappa;
        *self
            .angular
            .entry((ka, a.m2, kb, b.m2, k))
            .or_insert_with(|| spin_angular(ka, a.m2, kb, b.m2, k, false))
    }

    fn radial(&mut self, a: usize, c: usize, b: usize, d: usize, k: usize) -> f64 {
        let key = (a.min(c), a.max(c), b.min(d), b.max(d), k);
        *self.slater.entry(key).or_insert_with(|| {
            // Ω_{−κ} = −(σ·rhat) Ω_κ, so both components carry the same
            // Coulomb angular factor at each electron coordinate.
            let density = |u: usize, v: usize, i: usize| {
                let (u, v) = (self.orbitals[u], self.orbitals[v]);
                u.p[i] * v.p[i] + u.q[i] * v.q[i]
            };
            let bd: Vec<_> = (0..self.grid.n_quad()).map(|i| density(b, d, i)).collect();
            let phi = self.grid.coulomb_potential_l(k, &bd);
            phi.iter().enumerate().map(|(i, v)| v * self.grid.w[i] * density(a, c, i)).sum()
        })
    }

    /// <ab|1/r12|cd> with the azimuthal sum fixed by m conservation.
    fn coulomb(&mut self, a: Substate, b: Substate, c: Substate, d: Substate) -> f64 {
        if a.m2 + b.m2 != c.m2 + d.m2 {
            return 0.0;
        }
        let q = (a.m2 - c.m2) / 2;
        let l = |s: Substate| self.orbitals[s.orbital].l;
        let k_max = (l(a) + l(c)).min(l(b) + l(d));
        let mut integral = 0.0;
        for k in q.unsigned_abs() as usize..=k_max {
            let angular = self.angular_c(a, c, k) * self.angular_c(b, d, k);
            if angular != 0.0 {
                integral +=
                    phase(q) * angular * self.radial(a.orbital, c.orbital, b.orbital, d.orbital, k);
            }
        }
        integral
    }

    // δρ_ph = δρ_hp = X_ph for a real, static q=0 perturbation.
    fn induced_fock(&mut self, a: Substate, b: Substate, p: Substate, h: Substate) -> f64 {
        self.coulomb(a, h, b, p) - self.coulomb(a, h, p, b) + self.coulomb(a, p, b, h)
            - self.coulomb(a, p, h, b)
    }

    fn common_m(&self, a: usize, b: usize) -> impl Iterator<Item = i32> {
        let j2 = (2.0 * self.orbitals[a].j.min(self.orbitals[b].j)) as i32;
        (-j2..=j2).step_by(2)
    }

    fn solve(&mut self) -> (Vec<(Substate, Substate)>, Col<f64>) {
        let mut ph = Vec::new();
        // Include every axial rotation, even those with the wrong parity or J.
        for h in 0..self.n_core {
            for p in self.n_core..self.orbitals.len() {
                for m2 in self.common_m(p, h) {
                    ph.push((Substate { orbital: p, m2 }, Substate { orbital: h, m2 }));
                }
            }
        }
        let drive = Col::from_fn(ph.len(), |i| self.bare_m1_z(ph[i].0, ph[i].1));
        let mut matrix = Mat::zeros(ph.len(), ph.len());
        for (i, &(p, h)) in ph.iter().enumerate() {
            matrix[(i, i)] =
                self.orbitals[h.orbital].energy_au - self.orbitals[p.orbital].energy_au;
            for (j, &(q, c)) in ph.iter().enumerate() {
                matrix[(i, j)] -= self.induced_fock(p, h, q, c);
            }
        }
        let x =
            lu_solve_vec(&matrix, &drive).expect("singular magnetic-substate static TDHF system");
        (ph, x)
    }
}

#[test]
fn all_static_m1_elements_agree_with_magnetic_substate_tdhf() {
    for (z, mass) in [(3, 7), (11, 23)] {
        let mut cfg = DcbConfig::coulomb_only(z, Some(mass), 1);
        cfg.l_max = if z == 3 { 2 } else { 3 }; // max occupied l + 2 for M1
        cfg.n_spans = 32;
        let mut df = DiracFockAtom::solve(cfg);
        assert!(df.scf_converged);
        for (kap, shell) in &mut df.spectrum {
            shell.truncate(df.n_core_by_kappa.get(kap).copied().unwrap_or(0) + 2);
        }
        let production = Rpa4cM1Solution::solve(&df, NuclearMagnetizationModel::Point);
        assert!(production.converged);
        let mut basis = MagneticBasis::new(&df);
        let (ph, x) = basis.solve();
        let mut max_reduced = 0.0_f64;
        let mut max_magnetic = 0.0_f64;
        let mut max_offdiag_dressing = 0.0_f64;
        let mut n_magnetic = 0;
        let mut worst = (0, 0, 0, 0);
        for a in 0..basis.orbitals.len() {
            for b in 0..basis.orbitals.len() {
                let (oa, ob) = (basis.orbitals[a], basis.orbitals[b]);
                // The library tabulates |s,l;j>, while the oracle builds |l,s;j>.
                // Changing coupling order rephases an entire Dirac spinor by
                // (−1)^(l + 1/2 − j), including its lower component.
                let sl_to_ls = |o: &DiracSpinor| phase((o.l as f64 + 0.5 - o.j) as i32);
                let reduced =
                    sl_to_ls(oa) * sl_to_ls(ob) * production.reduced_matrix_element(&df, oa, ob);
                let (mut projection, mut norm) = (0.0, 0.0);
                for m2 in basis.common_m(a, b) {
                    let (am, bm) = (Substate { orbital: a, m2 }, Substate { orbital: b, m2 });
                    let induced: f64 = ph
                        .iter()
                        .enumerate()
                        .map(|(i, &(p, h))| x[i] * basis.induced_fock(am, bm, p, h))
                        .sum();
                    if a != b {
                        max_offdiag_dressing = max_offdiag_dressing.max(induced.abs());
                    }
                    let dressed = basis.bare_m1_z(am, bm) + induced;
                    let m = m2 as f64 / 2.0;
                    let we = phase((oa.j - m) as i32) * wigner3j(oa.j, 1.0, ob.j, -m, 0.0, m);
                    assert!(reduced.is_finite() && dressed.is_finite());
                    max_magnetic = max_magnetic.max((dressed - we * reduced).abs());
                    projection += we * dressed;
                    norm += we * we;
                    n_magnetic += 1;
                }
                // Rank-forbidden pairs have no rank-1 projection.
                let reference = if norm > 0.0 { projection / norm } else { 0.0 };
                let err = (reference - reduced).abs();
                if err > max_reduced {
                    max_reduced = err;
                    worst = (oa.n, oa.kappa, ob.n, ob.kappa);
                }
            }
        }
        eprintln!(
            "Z={z} A={mass}: {} magnetic ph rotations, {} ordered radial pairs, {n_magnetic} m elements; max reduced {max_reduced:.3e}, max magnetic {max_magnetic:.3e}, largest off-diagonal dressing {max_offdiag_dressing:.3e}",
            ph.len(), basis.orbitals.len().pow(2)
        );
        assert!(max_offdiag_dressing > 1.0e-7, "missing off-diagonal core response");
        assert!(max_reduced < 1.0e-11 && max_magnetic < 1.0e-11,
            "Z={z} worst (na, κa, nb, κb)={worst:?}: reduced {max_reduced:e}, magnetic {max_magnetic:e}");
    }
}
