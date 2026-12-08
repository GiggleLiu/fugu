//! Coupled configurations for closed-shell CCSD and electron attachment.
//!
//! The coordinates are orthonormal CSFs. Each core sector has fixed rank and
//! parity, and each attachment sector has fixed κ at M=1/2. The response
//! solves and the EA Hamiltonian use these coordinates. The general property
//! backend evaluates the unprojected BCH commutators using magnetic Wick
//! coefficients, which still limits its usable radial basis. The independent
//! closed-shell static response uses the radial vertices of the EE solver.

use std::ops::Range;
use std::sync::{Arc, OnceLock};

use super::*;
use crate::dcb::bspline::l_from_kappa;
use crate::dcb::ee_eom::EeResponse;

mod coupling;
mod density;
mod ea;
mod electric;
pub use ea::{SphericalEaHamiltonian, SphericalEaLeft};
pub use electric::SphericalE1;
mod tangent;
pub use tangent::TensorJacobian;
mod lambda;
mod radial;
use coupling::Coupling;
pub use lambda::SphericalLambda;
pub use radial::RadialAmplitudes;
#[cfg(test)]
mod benchmarks;
#[cfg(test)]
mod tests;

struct Sectors {
    blocks: Vec<Coupling>,
    ranges: Vec<Range<usize>>,
    len: usize,
    magnetic_len: usize,
}

impl Sectors {
    fn new(blocks: Vec<Coupling>, magnetic_len: usize) -> Self {
        let mut len = 0;
        let ranges = blocks
            .iter()
            .map(|b| {
                let start = len;
                len += b.columns.len();
                start..len
            })
            .collect();
        Self { blocks, ranges, len, magnetic_len }
    }

    fn expand(&self, reduced: &[f64]) -> Vec<f64> {
        assert_eq!(self.len, reduced.len());
        let mut result = vec![0.; self.magnetic_len];
        for (column, &value) in self.blocks.iter().flat_map(|b| &b.columns).zip(reduced) {
            if value != 0. {
                for &(i, c) in column {
                    result[i] += c * value;
                }
            }
        }
        result
    }

    fn project(&self, magnetic: &[f64]) -> Vec<f64> {
        assert_eq!(self.magnetic_len, magnetic.len());
        self.blocks
            .iter()
            .flat_map(|b| &b.columns)
            .map(|col| col.iter().map(|&(i, c)| c * magnetic[i]).sum())
            .collect()
    }

    fn column0(&self, op: &Kernel, configurations: &[Configuration]) -> Vec<f64> {
        let (vac, csfs) = configurations.split_first().expect("missing core reference");
        let magnetic: Vec<_> = csfs.iter().map(|&b| Basis::element(op, b, *vac)).collect();
        let mut result = vec![Basis::element(op, *vac, *vac)];
        result.extend(self.project(&magnetic));
        result
    }

    // Contract the magnetic indices before storing an operator matrix. A
    // rotational scalar has identically zero matrix elements across blocks.
    fn matrix(
        &self,
        op: &Kernel,
        configurations: &[Configuration],
        scalar: bool,
        core: bool,
    ) -> Mat<f64> {
        let offset = usize::from(core);
        let mut mat = Mat::zeros(self.len + offset, self.len + offset);
        let dets = &configurations[offset..];
        for (ket, cols) in self.blocks.iter().zip(&self.ranges) {
            for (bra, rows) in self.blocks.iter().zip(&self.ranges) {
                if scalar && (bra.two_j, bra.parity) != (ket.two_j, ket.parity) {
                    continue;
                }
                for (j, c) in cols.clone().zip(&ket.columns) {
                    for (i, b) in rows.clone().zip(&bra.columns) {
                        let mut value = 0.;
                        for &(m, u) in c {
                            value += u * b
                                .iter()
                                .map(|&(n, v)| v * Basis::element(op, dets[n], dets[m]))
                                .sum::<f64>();
                        }
                        mat[(i + offset, j + offset)] = value;
                    }
                }
            }
        }
        if core {
            for (i, v) in self.column0(op, configurations).into_iter().enumerate() {
                mat[(i, 0)] = v;
            }
            let row: Vec<_> =
                dets.iter().map(|&d| Basis::element(op, configurations[0], d)).collect();
            for (i, v) in self.project(&row).into_iter().enumerate() {
                mat[(0, i + 1)] = v;
            }
        }
        mat
    }
}

/// Scalar and tensor SD sectors and electron-attachment CSFs built on one
/// fixed-orbital closed-shell CCSD reference.
pub struct SphericalSpace<'a> {
    id: SpaceId,
    cs: &'a CoulombSpace,
    cc: &'a CcsdCore,
    spins: Spins,
    basis: Basis,
    cluster: Cluster,
    axes: Cluster,
    hbar: Kernel,
    core: Arc<Sectors>,
    ea: Sectors,
    roots: Vec<i32>,
    scalar_t: Vec<f64>,
    ea_matrix: OnceLock<Mat<f64>>,
    blocks: OnceLock<Blocks>,
}

impl<'a> SphericalSpace<'a> {
    /// Include S1/2 and both P roots, and their E1 intermediate sectors.
    pub fn new(cs: &'a CoulombSpace, cc: &'a CcsdCore) -> Result<Self, String> {
        Self::for_roots(cs, cc, &[-1, 1, -2])
    }

    /// Select attachment root symmetries. E1 drives can reach either parity
    /// partner with |J'-J| ≤ 1 and opposite parity. The static EA adjoint
    /// additionally needs all even-parity core tensors through K=2J.
    pub fn for_roots(
        cs: &'a CoulombSpace,
        cc: &'a CcsdCore,
        roots: &[i32],
    ) -> Result<Self, String> {
        if roots.is_empty() || roots.iter().any(|&k| k == 0 || !cs.virt_by_kap.contains_key(&k)) {
            return Err("each requested attachment symmetry needs a virtual radial orbital".into());
        }
        if !cc.is_converged() || cc.hbar.reference_key != cs.reference_key() {
            return Err(
                "spherical response requires a converged CCSD core in the supplied space".into()
            );
        }
        let (spins, basis, cluster, hbar) = dressed_hamiltonian(cs, cc)?;
        let axes = Cluster::new(
            spins.ids.len(),
            basis.core[1..].iter().map(|b| (b.word, b.phase)),
            &basis.allowed,
        );
        let max_rank = roots.iter().map(|k| 2 * k.unsigned_abs() as usize - 1).max().unwrap();
        let mut core: Vec<_> =
            (0..=max_rank).map(|k| Coupling::core(cs, &spins, &basis, k, 0)).collect();
        core.push(Coupling::core(cs, &spins, &basis, 1, 1));
        let core = Arc::new(Sectors::new(core, basis.core.len() - 1));
        let mut kappas = roots.to_vec();
        for &k in roots {
            for j in (k.abs() - 1).max(1)..=k.abs() + 1 {
                for w in [-j, j] {
                    if (l_from_kappa(k) + l_from_kappa(w)) % 2 == 1 {
                        kappas.push(w);
                    }
                }
            }
        }
        kappas.sort_unstable();
        kappas.dedup();
        let ea = Sectors::new(
            kappas.iter().map(|&k| Coupling::ea(cs, &spins, &basis, k)).collect(),
            basis.ea.len(),
        );
        let scalar_t =
            radial::core_from_radial(cs, &core.blocks[0].labels, &cc.core.t1, &cc.core.t2);
        Ok(Self {
            id: SpaceId::default(),
            cs,
            cc,
            spins,
            basis,
            cluster,
            axes,
            hbar,
            ea,
            core,
            scalar_t,
            roots: roots.to_vec(),
            ea_matrix: OnceLock::new(),
            blocks: OnceLock::new(),
        })
    }

    /// Closed-shell static CCSD energy curvature. This route builds the
    /// required scalar and odd dipole EE sectors independently of attachment.
    pub fn static_core_polarizability(cs: &CoulombSpace, cc: &CcsdCore) -> Result<f64, String> {
        EeResponse::new(cs, cc).and_then(|r| r.static_polarizability()).map_err(|e| e.to_string())
    }

    /// Solve the core adjoint in coupled coordinates.
    pub fn response(&self) -> Result<CoreResponse, String> {
        CoreResponse::new(self)
    }

    /// Expand core amplitudes in the electron determinant convention of AxialSpace.
    pub fn expand_core(&self, x: &[f64]) -> Vec<f64> {
        self.core.expand(x)
    }

    /// Expand attachment amplitudes in the electron determinant convention of AxialSpace.
    pub fn expand_ea(&self, x: &[f64]) -> Vec<f64> {
        self.ea.expand(x)
    }

    fn direction(&self, x: &[f64]) -> Cluster {
        self.basis.direction(self.spins.ids.len(), &self.expand_core(x))
    }

    fn derivative_expectations(
        &self,
        kernel: &Kernel,
        direction: &Cluster,
        lambda: &[f64],
        state: Option<&EaState>,
    ) -> (f64, f64) {
        let expanded = state.map(|st| {
            (self.expand_ea(&st.left), self.expand_ea(&st.right), self.expand_core(&st.z))
        });
        let state = expanded.as_ref().map(|(l, r, z)| MagneticState { left: l, right: r, z });
        self.basis.derivative_expectations(kernel, direction, &self.expand_core(lambda), state)
    }

    fn project(&self, op: &Kernel, scalar: bool) -> Blocks {
        Blocks {
            core: self.core.matrix(op, &self.basis.core, scalar, true),
            ea: self.ea.matrix(op, &self.basis.ea, scalar, false),
        }
    }

    fn ea_sector(&self, k: i32) -> (&Coupling, Range<usize>) {
        let i = self
            .ea
            .blocks
            .iter()
            .position(|b| b.two_j == 2 * k.abs() - 1 && b.parity as usize == l_from_kappa(k) % 2)
            .unwrap();
        (&self.ea.blocks[i], self.ea.ranges[i].clone())
    }

    /// Solve the biorthogonal left eigenproblem and stationary EA core adjoint.
    pub fn attachment(
        &self,
        response: &CoreResponse,
        val: &LccsdValence,
    ) -> Result<EaState, String> {
        response::require_space(Some(self.id), response.space_id)?;
        if self.cs.virt_indices.get(val.v_pos) != Some(&val.v_idx) {
            return Err("invalid EA valence index".into());
        }
        let orb = &self.cs.orbs[val.v_idx];
        if !self.roots.contains(&orb.kappa) {
            return Err("EA symmetry was not selected in for_roots".into());
        }
        let (block, range) = self.ea_sector(orb.kappa);
        let nv = self.cs.virt_indices.len();
        if val.s1.len() != nv
            || val.s2.n_h1 != 1
            || val.s2.n_h2 != self.cs.core_indices.len()
            || val.s2.n_v != nv
            || val.s2.k_max != self.cs.k_max
        {
            return Err("EA amplitudes do not match the supplied orbital space".into());
        }
        let values =
            radial::ea_from_radial(self.cs, &block.labels, val.v_idx, 1., &val.s1, &val.s2);
        let mut right = vec![0.; self.ea.len];
        right[range].copy_from_slice(&values);
        let energy = self.hbar.get(&Normal::default()).copied().unwrap_or(0.)
            + orb.energy_au
            + val.delta_e_au;
        response.state(self, energy, &right)
    }

    /// Λ in the direct reduced multipole layout of the nonlinear core solver.
    pub fn radial_lambda(&self, response: &CoreResponse) -> Result<RadialAmplitudes, String> {
        response::require_space(Some(self.id), response.space_id)?;
        radial::core_to_radial(
            self.cs,
            &self.core.blocks[0].labels,
            &response.lambda[self.core.ranges[0].clone()],
        )
    }

    /// EA left amplitudes in the S1/S2 radial layout of the specified valence orbital.
    pub fn radial_left(&self, state: &EaState, valence: usize) -> Result<RadialAmplitudes, String> {
        response::require_space(Some(self.id), state.space_id)?;
        let orb = self.cs.orbs.get(valence).ok_or("invalid valence orbital")?;
        if !self.cs.virt_indices.contains(&valence) || !self.roots.contains(&orb.kappa) {
            return Err("orbital is outside the selected EA root sectors".into());
        }
        let (block, range) = self.ea_sector(orb.kappa);
        radial::ea_to_radial(self.cs, &block.labels, valence, &state.left[range])
    }

    /// Density per magnetic substate, expanded from the scalar radial density.
    /// Only one representative projection per compatible radial pair is needed.
    pub fn core_density(&self, response: &CoreResponse) -> Mat<f64> {
        assert_eq!(Some(self.id), response.space_id);
        let spins = &self.spins;
        let radial = density::scalar_density(
            self.cs,
            &self.core.blocks[0].labels,
            &self.scalar_t,
            &response.lambda[self.core.ranges[0].clone()],
        );
        Mat::from_fn(spins.ids.len(), spins.ids.len(), |p, q| {
            let (a, mp) = spins.ids[p];
            let (b, mq) = spins.ids[q];
            if mp == mq {
                radial[(a, b)]
            } else {
                0.
            }
        })
    }

    /// Dressed q=0 one-body property in the coupled response basis. The
    /// selected core and intermediate sectors support scalar and rank-one probes.
    pub fn tensor(&self, reduced: &[f64], rank: usize) -> SphericalProperty<'_, 'a> {
        assert!(rank <= 1);
        let n = self.cs.orbs.len();
        assert_eq!(reduced.len(), n * n);
        let spins = &self.spins;
        let bare = Mat::from_fn(spins.ids.len(), spins.ids.len(), |p, q| {
            let (a, mu) = spins.ids[p];
            let (b, nu) = spins.ids[q];
            if mu != nu {
                return 0.;
            }
            let j = self.cs.orbs[a].j;
            let m = 0.5 * f64::from(mu);
            sign((j - m) as usize)
                * wigner3j(j, rank as f64, self.cs.orbs[b].j, -m, 0., m)
                * reduced[a * n + b]
        });
        let kernel = spins.dressed_one_body(&bare, &self.cluster);
        let column = self.core.column0(&kernel, &self.basis.core);
        let even_rank_one = rank == 1
            && reduced.iter().enumerate().all(|(i, &value)| {
                value == 0.0 || (self.cs.orbs[i / n].l + self.cs.orbs[i % n].l).is_multiple_of(2)
            });
        SphericalProperty {
            space: self,
            even_rank_one,
            kernel,
            column,
            ea: OnceLock::new(),
            blocks: OnceLock::new(),
        }
    }
}

struct CoupledJacobian {
    sectors: Arc<Sectors>,
    wick: core_action::WickJacobian,
    gaps: Vec<f64>,
}

impl JacobianAction for CoupledJacobian {
    fn diagonal(&self) -> &[f64] {
        &self.gaps
    }
    fn apply(&self, x: &[f64], shift: f64, transpose: bool, out: &mut [f64]) {
        let v = self.sectors.expand(x);
        let mut y = vec![0.; v.len()];
        self.wick.apply(&v, 0., transpose, &mut y);
        for ((o, ax), &u) in out.iter_mut().zip(self.sectors.project(&y)).zip(x) {
            *o = ax - shift * u;
        }
    }
}

impl Derivatives for SphericalSpace<'_> {
    fn space_id(&self) -> Option<SpaceId> {
        Some(self.id)
    }
    fn h(&self) -> &Blocks {
        self.blocks.get_or_init(|| self.project(&self.hbar, true))
    }
    fn implicit_core(&self) -> Result<Option<ImplicitCore>, String> {
        let reference = self.basis.core[0];
        let energy_gradient = self.basis.core[1..]
            .iter()
            .map(|&d| Basis::element(&self.hbar, reference, d))
            .collect::<Vec<_>>();
        let action = Box::new(CoupledJacobian {
            sectors: self.core.clone(),
            wick: core_action::WickJacobian::new(&self.basis, &self.hbar),
            gaps: self.core.blocks.iter().flat_map(|b| b.diagonal.iter().copied()).collect(),
        });
        Ok(Some(ImplicitCore { action, energy_gradient: self.core.project(&energy_gradient) }))
    }
    fn ea_hamiltonian(&self) -> &Mat<f64> {
        self.ea_matrix.get_or_init(|| self.ea.matrix(&self.hbar, &self.basis.ea, true, false))
    }
    fn dh(&self, x: &[f64]) -> Blocks {
        self.project(&commutator(&self.hbar, &self.direction(x)), false)
    }
    fn ddh(&self, x: &[f64], y: &[f64]) -> Blocks {
        let d = commutator(&self.hbar, &self.direction(x));
        self.project(&commutator(&d, &self.direction(y)), false)
    }
    fn dh_ea(&self, x: &[f64]) -> Mat<f64> {
        self.ea.matrix(
            &commutator_block(&self.hbar, &self.direction(x), 3, 3),
            &self.basis.ea,
            false,
            false,
        )
    }
    fn tau_ea(&self, x: &[f64]) -> Mat<f64> {
        let tau = Kernel::from_terms(
            self.spins.ids.len(),
            self.direction(x)
                .terms
                .into_iter()
                .map(|(c, t)| (Normal { c, ..Default::default() }, t)),
        );
        self.ea.matrix(&tau, &self.basis.ea, false, false)
    }
    fn ddh_expectations(
        &self,
        x: &[f64],
        y: &[f64],
        lambda: &[f64],
        state: Option<&EaState>,
    ) -> (f64, f64) {
        if state.is_none() {
            return (
                wick::core_hessian(
                    &self.hbar,
                    &self.basis.core,
                    &self.expand_core(x),
                    &self.expand_core(y),
                    &self.expand_core(lambda),
                ),
                0.,
            );
        }
        let first = commutator(&self.hbar, &self.direction(x));
        self.derivative_expectations(&first, &self.direction(y), lambda, state)
    }
    fn ea_gradient(&self, l: &[f64], r: &[f64]) -> Vec<f64> {
        let mut weights = Kernel::new(self.spins.ids.len());
        self.basis.ea_weights(&self.expand_ea(l), &self.expand_ea(r), |op, w| weights.add(op, w));
        self.core.project(&gradient(&self.hbar, &self.axes, &weights))
    }
}

/// Similarity-transformed fixed-orbital probe for one coupled space.
pub struct SphericalProperty<'s, 'a> {
    space: &'s SphericalSpace<'a>,
    even_rank_one: bool,
    kernel: Kernel,
    column: Vec<f64>,
    ea: OnceLock<Mat<f64>>,
    blocks: OnceLock<Blocks>,
}

impl Property for SphericalProperty<'_, '_> {
    fn space_id(&self) -> Option<SpaceId> {
        Some(self.space.id)
    }
    fn value(&self) -> &Blocks {
        self.blocks.get_or_init(|| self.space.project(&self.kernel, false))
    }
    fn core_column(&self) -> &[f64] {
        &self.column
    }
    fn ea_matrix(&self) -> &Mat<f64> {
        self.ea
            .get_or_init(|| self.space.ea.matrix(&self.kernel, &self.space.basis.ea, false, false))
    }
    fn derivative_expectations(
        &self,
        x: &[f64],
        lambda: &[f64],
        state: Option<&EaState>,
    ) -> (f64, f64) {
        self.space.derivative_expectations(&self.kernel, &self.space.direction(x), lambda, state)
    }
    fn derivative(&self, x: &[f64]) -> Blocks {
        self.space.project(&commutator(&self.kernel, &self.space.direction(x)), false)
    }
}
