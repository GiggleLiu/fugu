//! Fixed-orbital CCSD electric response. The static energy curvature includes
//! the contribution of the CC Lagrangian Hessian outside the SD projection.

use std::collections::HashMap;

use super::{
    action::SpinIntegrals,
    basis::{CoupledBasis, Excitation, SpinBasis},
    solver, EeRoot, EeSector,
};
use crate::angular::wigner3j;
use crate::dcb::all_order::{CcsdCore, CoulombSpace};
use anyhow::{ensure, Result};
use colmat::Mat;

fn sign(n: usize) -> f64 {
    if n.is_multiple_of(2) {
        1.0
    } else {
        -1.0
    }
}

/// Sorted exterior product of at most two hole or particle indices. Exchanging
/// two indices reverses the sign on either side of a particle–hole amplitude.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
struct Indices {
    values: [usize; 2],
    n: usize,
}
impl Indices {
    fn slice(&self) -> &[usize] {
        &self.values[..self.n]
    }
    fn remove(mut self, k: usize) -> Self {
        self.values.copy_within(k + 1..self.n, k);
        self.n -= 1;
        self.values[self.n] = 0;
        self
    }
    fn insert(mut self, v: usize) -> Option<(Self, f64)> {
        let k = self.slice().binary_search(&v).err()?;
        self.values.copy_within(k..self.n, k + 1);
        self.values[k] = v;
        self.n += 1;
        Some((self, sign(self.n - 1 - k)))
    }
    fn join(mut self, other: Self) -> Option<(Self, f64)> {
        let mut weight = 1.0;
        for &v in other.slice() {
            let (s, w) = self.insert(v)?;
            self = s;
            weight *= w;
        }
        Some((self, weight))
    }
    fn replace(self, pos: usize, v: usize) -> Option<(Self, f64)> {
        let (s, w) = self.remove(pos).insert(v)?;
        Some((s, w * sign(self.n - 1 - pos)))
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
struct Tensor {
    h: Indices,
    p: Indices,
}
impl Tensor {
    fn from(ex: Excitation) -> Self {
        let set = |x, y, n| Indices { values: [x, y], n };
        match ex {
            Excitation::Single { i, a } => Self { h: set(i, 0, 1), p: set(a, 0, 1) },
            Excitation::Double { i, j, a, b } => Self { h: set(i, j, 2), p: set(a, b, 2) },
        }
    }
    fn join(self, other: Self) -> Option<(Self, f64)> {
        let (h, wh) = self.h.join(other.h)?;
        let (p, wp) = self.p.join(other.p)?;
        Some((Self { h, p }, wh * wp))
    }
    fn strip(self, i: usize, a: usize) -> Self {
        Self { h: self.h.remove(i), p: self.p.remove(a) }
    }
}

fn magnetic_dipole(cs: &CoulombSpace, core: &CcsdCore, spin: &SpinBasis) -> Mat<f64> {
    let mut ids = spin.occ.clone();
    ids.extend(&spin.vir);
    let n = ids.len();
    let no = spin.occ.len();
    let d = Mat::from_fn(n, n, |p, q| {
        let (u, v) = (ids[p], ids[q]);
        if u.m2 != v.m2 {
            return 0.0;
        }
        let (mu, ju, jv) = (0.5 * u.m2 as f64, cs.orbs[u.orb].j, cs.orbs[v.orb].j);
        sign((ju - mu) as usize) * wigner3j(ju, 1.0, jv, -mu, 0.0, mu) * cs.z_e1(u.orb, v.orb)
    });
    let mut result = d.clone();
    // T1 is a pure excitation, so exp(±t1) = I ± t1 on orbital indices.
    let mut t1 = Vec::new();
    for (a, pa) in spin.vir.iter().enumerate() {
        for (i, hi) in spin.occ.iter().enumerate() {
            if pa.m2 != hi.m2 || cs.orbs[pa.orb].kappa != cs.orbs[hi.orb].kappa {
                continue;
            }
            let ar = cs.virt_indices.iter().position(|&v| v == pa.orb).unwrap();
            let ir = cs.core_indices.iter().position(|&v| v == hi.orb).unwrap();
            t1.push((a + no, i, core.core.t1[ir * cs.virt_indices.len() + ar]));
        }
    }
    for &(a, i, t) in &t1 {
        for p in 0..n {
            result[(p, i)] += d[(p, a)] * t;
        }
    }
    let ket = result.clone();
    for (a, i, t) in t1 {
        for q in 0..n {
            result[(a, q)] -= t * ket[(i, q)];
        }
    }
    result
}

type Amplitudes = HashMap<Tensor, f64>;

/// SD part of the one-body operator on a state with unit reference coefficient.
/// Gather only nonzero hole and particle substitutions. The reference trace of
/// D' vanishes by parity.
fn one_body_sd(
    basis: &CoupledBasis,
    state: &Amplitudes,
    d: impl Fn(usize, usize) -> f64,
) -> Vec<f64> {
    let (no, nv) = (basis.spin.occ.len(), basis.spin.vir.len());
    let holes = (0..no)
        .map(|i| {
            (0..no)
                .filter_map(|j| {
                    let w = d(j, i);
                    (w != 0.0).then_some((j, -w))
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let particles = (0..nv)
        .map(|a| {
            (0..nv)
                .filter_map(|b| {
                    let w = d(no + a, no + b);
                    (w != 0.0).then_some((b, w))
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let mut ov = Vec::new();
    for i in 0..no {
        for a in 0..nv {
            let w = d(i, no + a);
            if w != 0.0 {
                ov.push((Tensor::from(Excitation::Single { i, a }), w));
            }
        }
    }
    let coef = |e: &Tensor| if e.h.n == 0 { 1.0 } else { *state.get(e).unwrap_or(&0.0) };
    basis
        .dets
        .iter()
        .map(|&ex| {
            let ex = Tensor::from(ex);
            let mut value = 0.0;
            for (u, &i) in ex.h.slice().iter().enumerate() {
                for (v, &a) in ex.p.slice().iter().enumerate() {
                    value += sign(u + v) * d(no + a, i) * coef(&ex.strip(u, v));
                }
                for &(j, w) in &holes[i] {
                    if let Some((h, phase)) = ex.h.replace(u, j) {
                        value += w * phase * coef(&Tensor { h, p: ex.p });
                    }
                }
            }
            for (v, &a) in ex.p.slice().iter().enumerate() {
                for &(b, w) in &particles[a] {
                    if let Some((p, phase)) = ex.p.replace(v, b) {
                        value += w * phase * coef(&Tensor { p, h: ex.h });
                    }
                }
            }
            if ex.h.n == 1 {
                for &(single, w) in &ov {
                    if let Some((t, phase)) = ex.join(single) {
                        value += w * phase * coef(&t);
                    }
                }
            }
            value
        })
        .collect()
}

/// Connected part of <Lambda₂|D' T₂ R₁> after the disconnected contraction
/// cancels the reference coefficient of <Lambda₂|exp(-T₂). Contract three
/// common lines into scalar hole and particle densities. The one-line
/// contraction u_i^a = sum_jb t_ij^ab D'_jb is already in the right E1 drive.
fn dipole_vectors(
    cs: &CoulombSpace,
    odd: &CoupledBasis,
    lambda: &Amplitudes,
    t2: &Amplitudes,
    d: &Mat<f64>,
) -> (Vec<f64>, Vec<f64>) {
    let (no, nv) = (odd.spin.occ.len(), odd.spin.vir.len());
    let drive = one_body_sd(odd, t2, |p, q| d[(p, q)]);
    let mut deexc = one_body_sd(odd, lambda, |p, q| d[(q, p)]);
    let partners = |spin: &[super::basis::SpinOrb]| {
        spin.iter()
            .map(|s| {
                spin.iter()
                    .enumerate()
                    .filter_map(|(k, t)| {
                        (s.m2 == t.m2 && cs.orbs[s.orb].kappa == cs.orbs[t.orb].kappa).then_some(k)
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>()
    };
    let hv = partners(&odd.spin.occ);
    let pv = partners(&odd.spin.vir);
    let mut u = Mat::<f64>::zeros(no, nv);
    let mut folded = Mat::<f64>::zeros(no, nv);
    let mut hh = Mat::<f64>::zeros(no, no);
    let mut pp = Mat::<f64>::zeros(nv, nv);
    for (&ex, &v) in odd.dets.iter().zip(&drive) {
        if let Excitation::Single { i, a } = ex {
            u[(i, a)] = v - d[(no + a, i)];
        }
    }
    let amplitude = |i: usize, j: usize, a: usize, b: usize| {
        if i == j || a == b {
            return 0.0;
        }
        let ex = Excitation::Double { i: i.min(j), j: i.max(j), a: a.min(b), b: a.max(b) };
        let v = *t2.get(&Tensor::from(ex)).unwrap_or(&0.0);
        if (i < j) == (a < b) {
            v
        } else {
            -v
        }
    };
    let mut entries = lambda.iter().filter(|(t, _)| t.h.n == 2).collect::<Vec<_>>();
    entries.sort_by_key(|(t, _)| (t.h.values, t.p.values));
    for (t, &l) in entries {
        let [i, j] = t.h.values;
        let [a, b] = t.p.values;
        for &m in &hv[i] {
            hh[(m, i)] += l * amplitude(m, j, a, b);
        }
        for &m in &hv[j] {
            hh[(m, j)] -= l * amplitude(m, i, a, b);
        }
        for &e in &pv[a] {
            pp[(e, a)] += l * amplitude(i, j, e, b);
        }
        for &e in &pv[b] {
            pp[(e, b)] -= l * amplitude(i, j, e, a);
        }
        folded[(i, a)] += l * u[(j, b)];
        folded[(j, b)] += l * u[(i, a)];
        folded[(i, b)] -= l * u[(j, a)];
        folded[(j, a)] -= l * u[(i, b)];
    }
    for (&ex, out) in odd.dets.iter().zip(&mut deexc) {
        if let Excitation::Single { i, a } = ex {
            *out += folded[(i, a)]
                - hv[i].iter().map(|&m| d[(m, no + a)] * hh[(m, i)]).sum::<f64>()
                - pv[a].iter().map(|&e| d[(i, no + e)] * pp[(e, a)]).sum::<f64>();
        }
    }
    (odd.project(&drive), odd.project(&deexc))
}

/// Two static polarizabilities (a₀³) obtained from the same odd-parity response.
#[derive(Clone, Copy, Debug)]
pub struct EePolarizabilities {
    /// Biorthogonal EOM sum over states, evaluated through the resolvent.
    pub eom: f64,
    /// Stationary CCSD energy curvature, −d²E/dF², at fixed orbitals.
    pub ccsd: f64,
}

/// Ground-to-excited E1 vertices and static response on a fixed orbital space.
pub struct EeResponse<'a> {
    odd: EeSector<'a>,
    cs: &'a CoulombSpace,
    core: &'a CcsdCore,
    lambda: Amplitudes,
    drive: Vec<f64>,
    deexc: Vec<f64>,
}
impl<'a> EeResponse<'a> {
    pub fn new(cs: &'a CoulombSpace, core: &'a CcsdCore) -> Result<Self> {
        let even = EeSector::new(cs, core, 0, 0)?;
        let eta = even.basis.project(&even.action.reference_row(&even.basis.dets));
        let rhs = eta.into_iter().map(|v| -v).collect::<Vec<_>>();
        let l = solver::linear(&even.basis.diagonal, &rhs, 1e-14, |x| even.apply(x, true))?;
        let spin = &even.basis.spin;
        let ints = SpinIntegrals::new(cs, core, spin);
        let mut lambda = Amplitudes::new();
        let mut t2 = Amplitudes::new();
        for (&ex, w) in even.basis.dets.iter().zip(even.basis.expand(&l)) {
            let key = Tensor::from(ex);
            if w != 0.0 {
                lambda.insert(key, w);
            }
            if let Excitation::Double { i, j, a, b } = ex {
                let v = ints.t2(a, b, i, j);
                if v != 0.0 {
                    t2.insert(key, v);
                }
            }
        }
        let d = magnetic_dipole(cs, core, spin);
        let odd = even.with_symmetry(1, 1)?;
        drop(even);
        let (drive, deexc) = dipole_vectors(cs, &odd.basis, &lambda, &t2, &d);
        Ok(Self { odd, cs, core, lambda, drive, deexc })
    }

    /// The J=1, odd-parity EE sector used to construct both dipole vertices.
    pub fn dipole_sector(&self) -> &EeSector<'a> {
        &self.odd
    }

    /// Signed magnetic-component E1 vertices (〈L₀|D̄₀|Rₖ〉, 〈Lₖ|D̄₀|0〉)
    /// at M = 0 and q = 0 in the phases and normalization of `root`.
    pub fn magnetic_transition_vertices(&self, root: &EeRoot) -> Result<(f64, f64)> {
        ensure!(
            root.sector == (1, 1)
                && root.basis_key == self.odd.key
                && root.left.len() == self.odd.dimension()
                && root.right.len() == self.odd.dimension(),
            "E1 root belongs to a different sector or reference"
        );
        Ok((solver::dot(&self.deexc, &root.right), solver::dot(&root.left, &self.drive)))
    }
    /// Magnitude of the reduced E1 matrix element. Each M=0, q=0 vertex
    /// carries a factor sqrt(3) when converted to the J=0 → J=1 convention.
    pub fn transition(&self, root: &EeRoot) -> Result<f64> {
        let (d0k, dk0) = self.magnetic_transition_vertices(root)?;
        Ok((3.0 * (d0k * dk0).abs()).sqrt())
    }
    fn amplitudes(&self) -> Result<Vec<f64>> {
        solver::linear(&self.odd.basis.diagonal, &self.drive, 1e-14, |x| self.odd.apply(x, false))
    }
    /// EOM sum-over-states polarizability (a₀³), using the full SD resolvent.
    pub fn eom_polarizability(&self) -> Result<f64> {
        Ok(2.0 * solver::dot(&self.deexc, &self.amplitudes()?))
    }
    /// Analytic −d²E_CCSD/dF² for H(F)=H−F D₀ at fixed orbitals.
    pub fn static_polarizability(&self) -> Result<f64> {
        Ok(self.polarizabilities()?.ccsd)
    }

    /// Compute the EOM pole sum and the analytic CCSD energy curvature with one linear solve.
    pub fn polarizabilities(&self) -> Result<EePolarizabilities> {
        let x = self.amplitudes()?;
        let sos = 2.0 * solver::dot(&self.deexc, &x);
        let b = &self.odd.basis;
        if b.spin.occ.len() < 3 || b.spin.vir.len() < 3 {
            return Ok(EePolarizabilities { eom: sos, ccsd: sos });
        }
        let (singles, doubles): (Vec<_>, Vec<_>) = b
            .dets
            .iter()
            .copied()
            .zip(b.expand(&x))
            .filter(|(_, v)| *v != 0.0)
            .partition(|(e, _)| matches!(e, Excitation::Single { .. }));
        let ints = SpinIntegrals::new(self.cs, self.core, &b.spin);
        let lambda2 = self
            .lambda
            .iter()
            .filter(|(t, _)| t.h.n == 2)
            .map(|(t, &v)| {
                let ([i, j, ..], [a, b, ..]) = (t.h.values, t.p.values);
                (Excitation::Double { i, j, a, b }, v)
            })
            .collect::<Vec<_>>();
        let lambda1 = self
            .lambda
            .iter()
            .filter(|(t, _)| t.h.n == 1)
            .map(|(t, &v)| (Excitation::Single { i: t.h.values[0], a: t.p.values[0] }, v))
            .collect::<Vec<_>>();
        let quadruples = super::curvature::quadruples(self.cs, &b.spin, &doubles, &lambda2, &ints);
        let no = b.spin.occ.len();
        let nv = b.spin.vir.len();
        let fov = Mat::from_fn(no, nv, |i, a| {
            let h = b.spin.occ[i];
            let p = b.spin.vir[a];
            if h.m2 != p.m2 || self.cs.orbs[h.orb].kappa != self.cs.orbs[p.orb].kappa {
                return 0.0;
            }
            let ir = self.cs.core_indices.iter().position(|&v| v == h.orb).unwrap();
            let ar = self.cs.virt_indices.iter().position(|&v| v == p.orb).unwrap();
            self.core.hbar.f_ar[ir * self.cs.virt_indices.len() + ar]
        });
        // CC stationarity eliminates the reference and SD part of <L|Hbar_N X²>.
        // Its triple projection contains 2 X₁ X₂, its quadruple projection X₂².
        let removals = super::curvature::triples::removals(
            &fov, &singles, &doubles, &lambda1, &lambda2, &ints,
        );
        let substitutions = super::curvature::triples::substitutions(
            self.cs, &b.spin, &singles, &doubles, &lambda2, &ints,
        );
        Ok(EePolarizabilities { eom: sos, ccsd: sos - removals - substitutions - quadruples })
    }
}
