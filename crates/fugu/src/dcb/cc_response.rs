//! Axial, fixed-orbital CCSD and EA-EOM-CCSD properties. The radial spinors,
//! Coulomb interaction, nonlinear cluster amplitudes and right EA root are
//! those of the spherical all-order solver. Both parities are retained at
//! fixed magnetic projection so the response can break spherical symmetry.
//!
//! The active closed-shell energy uses the reference normal-ordering constant
//! of the zero-field Hamiltonian. One-electron perturbations include their
//! reference trace. The EA block therefore differentiates the neutral energy
//! (or the corresponding ion energy for a charged monovalent species).
//!
//! [`E1Transition::from_states`] gives signed reduced moments and their
//! biorthogonal magnitude. For magnetic hyperfine A, pass the bare
//! [`reduced_m1_matrix`](super::hyperfine::reduced_m1_matrix) to [`AxialSpace::tensor`].
//! Divide the relaxed component of [`CoreResponse::diagonal`] by
//! `axial_rank_one_coefficient(j, j)` before converting with [`a_mhz`](super::hyperfine::a_mhz).
//!
//! ```no_run
//! use fugu::dcb::all_order::{CcsdCore, CoulombSpace, LccsdValence};
//! use fugu::dcb::cc_response::{AxialSpace, CoreResponse};
//!
//! fn alpha(cs: &CoulombSpace, cc: &CcsdCore, s: &LccsdValence, omega: f64)
//!     -> Result<f64, String>
//! {
//!     let space = AxialSpace::new(cs, cc)?;
//!     let core = CoreResponse::new(&space)?;
//!     let state = space.attachment(&core, s)?;
//!     let dipole = space.tensor(&cs.z_e1, 1);
//!     Ok(core.polarizability(&space, &state, &dipole, omega)?.total)
//! }
//! ```

mod core_action;
mod response;
mod spectrum;
pub mod spherical;
mod wick;
pub use response::*;
pub use spectrum::*;

use super::all_order::{CcsdCore, CoulombSpace, LccsdValence};
use crate::angular::wigner3j;
use colmat::Mat;
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, OnceLock};
use wick::{
    commutator, commutator_block, contract_energy, dress, gradient, matrix_terms, ordered, sign,
    Cluster, Kernel, Normal, Word,
};

struct Spins {
    ids: Vec<(usize, i32)>,
    occupied: Vec<bool>,
    radial_position: Vec<usize>,
    k_max: usize,
    // (-1)^(j_p-m_p) (j_p k j_q; -m_p, m_p-m_q, m_q).
    angular: Vec<f64>,
}

impl Spins {
    fn new(cs: &CoulombSpace) -> Result<Self, String> {
        let mut ids = Vec::new();
        let mut occupied = Vec::new();
        let mut radial_position = Vec::new();
        for o in &cs.orbs {
            let j2 = (2.0 * o.j).round() as i32;
            let radial = if o.is_core { &cs.core_indices } else { &cs.virt_indices };
            let pos = radial.iter().position(|&p| p == o.idx).ok_or("missing active orbital")?;
            for m2 in (-j2..=j2).step_by(2) {
                ids.push((o.idx, m2));
                occupied.push(o.is_core);
                radial_position.push(pos);
            }
        }
        if ids.len() > u16::MAX as usize {
            return Err("too many spin orbitals for the Wick orbital index".into());
        }
        let k_max = cs.k_max;
        let mut angular = Vec::with_capacity(ids.len() * ids.len() * (k_max + 1));
        for &(p, mp) in &ids {
            let jp = cs.orbs[p].j;
            for &(q, mq) in &ids {
                for k in 0..=k_max {
                    let mu = (mp - mq) / 2;
                    let x = if mu.unsigned_abs() as usize > k {
                        0.0
                    } else {
                        sign((jp - 0.5 * mp as f64).round() as usize)
                            * wigner3j(
                                jp,
                                k as f64,
                                cs.orbs[q].j,
                                -0.5 * mp as f64,
                                mu as f64,
                                0.5 * mq as f64,
                            )
                    };
                    angular.push(x);
                }
            }
        }
        Ok(Self { ids, occupied, radial_position, k_max, angular })
    }

    fn dressed_one_body(&self, o: &Mat<f64>, cluster: &Cluster) -> Kernel {
        let s = self;
        assert_eq!((o.nrows(), o.ncols()), (s.ids.len(), s.ids.len()));
        let mut bare = Kernel::new(s.ids.len());
        for (p, &(_, mp)) in s.ids.iter().enumerate() {
            for (q, &(_, mq)) in s.ids.iter().enumerate() {
                let v = o[(p, q)];
                if v == 0.0 {
                    continue;
                }
                assert_eq!(mp, mq, "one_body requires an axial (q=0) operator");
                let (op, phase) = ordered(&[(p as u16, true), (q as u16, false)], &s.occupied);
                bare.insert(op, phase * v);
                if p == q && s.occupied[p] {
                    bare.add(Normal::default(), v);
                }
            }
        }
        dress(bare, cluster, 2)
    }

    fn four(&self, ids: [u16; 4], mut reduced: impl FnMut(usize) -> f64) -> f64 {
        let [p, q, r, s] = ids.map(usize::from);
        let [mp, mq, mr, ms] = ids.map(|id| self.ids[usize::from(id)].1);
        if mp + mq != mr + ms {
            return 0.0;
        }
        let width = self.k_max + 1;
        let first = (p * self.ids.len() + r) * width;
        let second = (q * self.ids.len() + s) * width;
        let mu = (mq - ms) / 2;
        let mut total = 0.0;
        for k in mu.unsigned_abs() as usize..width {
            let weight = self.angular[first + k] * self.angular[second + k];
            if weight != 0.0 {
                total += sign((k as i32 - mu) as usize) * weight * reduced(k);
            }
        }
        total
    }

    fn hamiltonian(&self, cs: &CoulombSpace) -> Kernel {
        let mut h = Kernel::new(self.ids.len());
        let mut pairs = HashMap::<i32, Vec<(u16, u16)>>::new();
        for (p, &(radial, mp)) in self.ids.iter().enumerate() {
            let p = p as u16;
            let (op, phase) = ordered(&[(p, true), (p, false)], &self.occupied);
            h.insert(op, phase * cs.orbs[radial].energy_au);
            for (q, &(_, mq)) in self.ids.iter().enumerate().skip(p as usize + 1) {
                pairs.entry(mp + mq).or_default().push((p, q as u16));
            }
        }
        let mut radial_cache = HashMap::new();
        let mut direct = |p, q, r, s| {
            let [a, b, c, d] = [p, q, r, s].map(|i: u16| self.ids[usize::from(i)].0);
            self.four([p, q, r, s], |k| {
                *radial_cache.entry((k, a, b, c, d)).or_insert_with(|| cs.x_k(k, a, b, c, d))
            })
        };
        for pairs in pairs.values() {
            for &(p, q) in pairs {
                for &(r, s) in pairs {
                    let v = direct(p, q, r, s) - direct(p, q, s, r);
                    if v != 0.0 {
                        let (op, phase) = ordered(
                            &[(p, true), (q, true), (s, false), (r, false)],
                            &self.occupied,
                        );
                        h.insert(op, phase * v);
                    }
                }
            }
        }
        h
    }

    // Phase of c_{i1}† ... c_{in}† |C> relative to a canonical electron determinant.
    fn electron_phase(&self, w: Word) -> f64 {
        let count: usize = w
            .ids()
            .iter()
            .map(|&p| self.occupied[..usize::from(p)].iter().filter(|&&b| b).count())
            .sum();
        sign(count)
    }
}

#[derive(Clone, Copy)]
struct Configuration {
    word: Word,
    phase: f64,
}

impl Configuration {
    fn new(spins: &Spins, ids: &[u16]) -> Self {
        let word = Word::sorted(ids);
        Self { word, phase: spins.electron_phase(word) }
    }
}

#[derive(Clone, Copy)]
struct MagneticState<'a> {
    left: &'a [f64],
    right: &'a [f64],
    z: &'a [f64],
}

impl<'a> From<&'a EaState> for MagneticState<'a> {
    fn from(s: &'a EaState) -> Self {
        Self { left: &s.left, right: &s.right, z: &s.z }
    }
}

struct Basis {
    allowed: Arc<HashSet<Word>>,
    core: Vec<Configuration>,
    ea: Vec<Configuration>,
}

impl Basis {
    fn new(s: &Spins) -> Self {
        let (occ, virt): (Vec<_>, Vec<_>) =
            (0..s.ids.len() as u16).partition(|p| s.occupied[*p as usize]);
        let m = |p: u16| s.ids[usize::from(p)].1;
        let mut core = vec![Configuration::new(s, &[])];
        let mut ea = Vec::new();
        for (p, &a) in virt.iter().enumerate() {
            if m(a) == 1 {
                ea.push(Configuration::new(s, &[a]));
            }
            for (r, &i) in occ.iter().enumerate() {
                if m(a) == m(i) {
                    core.push(Configuration::new(s, &[i, a]));
                }
                for &b in &virt[p + 1..] {
                    let pair = m(a) + m(b);
                    if pair - m(i) == 1 {
                        ea.push(Configuration::new(s, &[i, a, b]));
                    }
                    for &j in &occ[r + 1..] {
                        if pair == m(i) + m(j) {
                            core.push(Configuration::new(s, &[i, j, a, b]));
                        }
                    }
                }
            }
        }
        let allowed = Arc::new(core.iter().chain(&ea).flat_map(|c| c.word.subsets()).collect());
        Self { core, ea, allowed }
    }

    fn element(kernel: &Kernel, b: Configuration, k: Configuration) -> f64 {
        Self::element_if(kernel, b, k, |_| true)
    }

    fn element_if(
        kernel: &Kernel,
        b: Configuration,
        k: Configuration,
        include: impl Fn(Normal) -> bool,
    ) -> f64 {
        let mut value = 0.0;
        matrix_terms(b.word, k.word, |op, phase| {
            if include(op) {
                value += phase * kernel.get(&op).copied().unwrap_or(0.0);
            }
        });
        value * b.phase * k.phase
    }

    fn matrix(&self, kernel: &Kernel, basis: &[Configuration]) -> Mat<f64> {
        Mat::from_fn(basis.len(), basis.len(), |i, j| Self::element(kernel, basis[i], basis[j]))
    }

    fn project(&self, kernel: &Kernel) -> Blocks {
        Blocks { core: self.matrix(kernel, &self.core), ea: self.matrix(kernel, &self.ea) }
    }

    fn derivative_expectations(
        &self,
        kernel: &Kernel,
        direction: &Cluster,
        lambda: &[f64],
        state: Option<MagneticState<'_>>,
    ) -> (f64, f64) {
        let mut weights = HashMap::new();
        weights.insert(Normal::default(), [1.0, 0.0]);
        for (i, b) in self.core[1..].iter().enumerate() {
            let w = [lambda[i] * b.phase, state.map_or(0.0, |st| st.z[i] * b.phase)];
            if w != [0.0; 2] {
                weights.insert(Normal { c: b.word, ..Normal::default() }, w);
            }
        }
        if let Some(st) = state {
            self.ea_weights(st.left, st.right, |op, w| {
                weights.entry(op).or_insert([0.0; 2])[1] += w
            });
        }
        contract_energy(kernel, direction, &weights, if state.is_some() { 3 } else { 0 })
    }

    fn ea_weights(&self, l: &[f64], r: &[f64], mut f: impl FnMut(Normal, f64)) {
        for (&right, k) in r.iter().zip(&self.ea) {
            if right == 0.0 {
                continue;
            }
            for (&left, b) in l.iter().zip(&self.ea) {
                if left == 0.0 {
                    continue;
                }
                let w = left * right * b.phase * k.phase;
                matrix_terms(b.word, k.word, |op, phase| f(op, w * phase));
            }
        }
    }

    fn direction(&self, n: usize, x: &[f64]) -> Cluster {
        assert_eq!(x.len() + 1, self.core.len());
        Cluster::new(
            n,
            self.core[1..].iter().zip(x).map(|(b, &t)| (b.word, t * b.phase)),
            &self.allowed,
        )
    }
}

// Common normal-ordered BCH coefficients before choosing angular coordinates.
fn dressed_hamiltonian(
    cs: &CoulombSpace,
    cc: &CcsdCore,
) -> Result<(Spins, Basis, Cluster, Kernel), String> {
    let (nc, nv) = (cs.core_indices.len(), cs.virt_indices.len());
    let t2 = &cc.core.t2;
    if cc.core.t1.len() != nc * nv
        || t2.n_h1 != nc
        || t2.n_h2 != nc
        || t2.n_v != nv
        || t2.k_max != cs.k_max
    {
        return Err("CCSD core amplitudes do not match the supplied orbital space".into());
    }
    let s = Spins::new(cs)?;
    let basis = Basis::new(&s);
    let pos = |p: u16| s.radial_position[usize::from(p)];
    let kap = |p: u16| cs.orbs[s.ids[usize::from(p)].0].kappa;
    let t2 =
        |a, b, i, j| s.four([a, b, i, j], |k| cc.core.t2.get(k, pos(i), pos(j), pos(a), pos(b)));
    let cluster = Cluster::new(
        s.ids.len(),
        basis.core[1..].iter().map(|b| {
            // CoulombSpace orders core radial functions before virtuals.
            let (op, t) = match *b.word.ids() {
                [i, a] => {
                    let t = if kap(a) == kap(i) {
                        cc.core.t1[pos(i) * cs.virt_indices.len() + pos(a)]
                    } else {
                        0.0
                    };
                    (ordered(&[(a, true), (i, false)], &s.occupied), t)
                }
                [i, j, a, b] => (
                    ordered(&[(a, true), (b, true), (j, false), (i, false)], &s.occupied),
                    t2(a, b, i, j) - t2(a, b, j, i),
                ),
                _ => unreachable!(),
            };
            (op.0.c, op.1 * t)
        }),
        &basis.allowed,
    );
    let hbar = dress(s.hamiltonian(cs), &cluster, 4);
    Ok((s, basis, cluster, hbar))
}

/// Projected magnetic-substate Hamiltonian with M=0 for the core and M=1/2 for attachment.
/// Dense response matrices are intended for active spaces that fit in memory.
pub struct AxialSpace<'a> {
    id: SpaceId,
    cs: &'a CoulombSpace,
    spins: Spins,
    basis: Basis,
    cluster: Cluster,
    axes: Cluster,
    hbar: Kernel,
    ea: OnceLock<Mat<f64>>,
    blocks: OnceLock<Blocks>,
}

impl<'a> AxialSpace<'a> {
    /// Expand the supplied spherical nonlinear amplitudes. Retains all magnetic
    /// substates of every active subshell in the supplied canonical or FNO basis.
    pub fn new(cs: &'a CoulombSpace, cc: &CcsdCore) -> Result<Self, String> {
        let (s, basis, cluster, hbar) = dressed_hamiltonian(cs, cc)?;
        let axes = Cluster::new(
            s.ids.len(),
            basis.core[1..].iter().map(|b| (b.word, b.phase)),
            &basis.allowed,
        );
        Ok(Self {
            id: SpaceId::default(),
            cs,
            spins: s,
            basis,
            cluster,
            axes,
            hbar,
            ea: OnceLock::new(),
            blocks: OnceLock::new(),
        })
    }

    /// Spin-orbital index to (active radial index, twice magnetic projection).
    pub fn orbitals(&self) -> &[(usize, i32)] {
        &self.spins.ids
    }

    pub fn n_ea(&self) -> usize {
        self.basis.ea.len()
    }

    pub fn n_core_amplitudes(&self) -> usize {
        self.basis.core.len() - 1
    }

    fn occupations(&self, basis: &[Configuration]) -> Vec<Vec<usize>> {
        basis
            .iter()
            .map(|b| {
                (0..self.spins.ids.len())
                    .filter(|&p| self.spins.occupied[p] != b.word.ids().contains(&(p as u16)))
                    .collect()
            })
            .collect()
    }
    /// Canonical electron occupations in the order used by the core block. Row 0 is the reference.
    pub fn core_determinants(&self) -> Vec<Vec<usize>> {
        self.occupations(&self.basis.core)
    }

    /// Canonical electron occupations in the order used by the EA block.
    pub fn ea_determinants(&self) -> Vec<Vec<usize>> {
        self.occupations(&self.basis.ea)
    }

    /// Exact radial-to-axial expansion of the spherical EA right vector, including its unit 1p amplitude.
    pub fn right(&self, val: &LccsdValence) -> Vec<f64> {
        let s = &self.spins;
        let v = s.ids.iter().position(|&id| id == (val.v_idx, 1)).expect("missing valence orbital")
            as u16;
        let pos = |p: u16| s.radial_position[usize::from(p)];
        let t2 = |a, b, i| s.four([a, b, v, i], |k| val.s2.get(k, 0, pos(i), pos(a), pos(b)));
        self.basis
            .ea
            .iter()
            .map(|conf| {
                let (op, x) = match *conf.word.ids() {
                    [a] => (
                        ordered(&[(a, true)], &s.occupied),
                        if a == v { 1.0 } else { val.s1[pos(a)] },
                    ),
                    [i, a, b] => (
                        ordered(&[(a, true), (b, true), (i, false)], &s.occupied),
                        t2(a, b, i) - t2(b, a, i),
                    ),
                    _ => unreachable!(),
                };
                conf.phase * op.1 * x
            })
            .collect()
    }

    /// Construct the stationary left root and the core relaxation multipliers
    /// for an existing `solve_ccsd_valence` solution in these orbitals.
    pub fn attachment(
        &self,
        response: &CoreResponse,
        val: &LccsdValence,
    ) -> Result<EaState, String> {
        let nv = self.cs.virt_indices.len();
        if self.cs.virt_indices.get(val.v_pos) != Some(&val.v_idx)
            || val.s1.len() != nv
            || val.s2.n_h1 != 1
            || val.s2.n_h2 != self.cs.core_indices.len()
            || val.s2.n_v != nv
            || val.s2.k_max != self.cs.k_max
        {
            return Err("EA amplitudes do not match the supplied orbital space".into());
        }
        let energy = self.hbar.get(&Normal::default()).copied().unwrap_or(0.0)
            + self.cs.orbs[val.v_idx].energy_au
            + val.delta_e_au;
        response.state(self, energy, &self.right(val))
    }

    fn core_energy_gradient(&self) -> Result<Vec<f64>, String> {
        let basis = &self.basis.core;
        let energy = Basis::element(&self.hbar, basis[0], basis[0]);
        if !energy.is_finite() {
            return Err("nonfinite closed-shell energy".into());
        }
        let mut energy_gradient = Vec::with_capacity(basis.len() - 1);
        for &b in &basis[1..] {
            let residual = Basis::element(&self.hbar, b, basis[0]);
            if !residual.is_finite() || residual.abs() > 1e-7 {
                return Err(format!("CCSD core is not stationary (residual {residual:e} Hartree)"));
            }
            energy_gradient.push(Basis::element(&self.hbar, basis[0], b));
        }
        Ok(energy_gradient)
    }

    fn build_core_action(&self) -> Result<ImplicitCore, String> {
        let energy_gradient = self.core_energy_gradient()?;
        let action = Box::new(core_action::WickJacobian::new(&self.basis, &self.hbar));
        Ok(ImplicitCore { action, energy_gradient })
    }

    /// Solve the core adjoint with matrix-free Wick contractions. The default
    /// constructor selects this storage once a dense SD matrix reaches 128 MiB.
    pub fn matrix_free_response(&self) -> Result<CoreResponse, String> {
        CoreResponse::from_implicit(self.build_core_action()?, Some(self.id))
    }

    /// Spin-orbital density gamma[p,q] = <(1 + Lambda) exp(-T) a†_p a_q exp(T)>.
    /// Its trace counts the active core electrons. Frozen shells lie outside this density.
    /// The closed-shell scalar has equal kappa and m on both legs. Projecting
    /// just the reference column avoids constructing an SD matrix for each pair.
    pub fn core_density(&self, response: &CoreResponse) -> Mat<f64> {
        let s = &self.spins;
        assert_eq!(Some(self.id), response.space_id, "incompatible CCSD response");
        assert_eq!(response.lambda.len(), self.n_core_amplitudes());
        Mat::from_fn(s.ids.len(), s.ids.len(), |p, q| {
            let (a, mp) = s.ids[p];
            let (b, mq) = s.ids[q];
            if mp != mq || self.cs.orbs[a].kappa != self.cs.orbs[b].kappa {
                return 0.0;
            }
            let (op, phase) = ordered(&[(p as u16, true), (q as u16, false)], &s.occupied);
            let dressed = dress(Kernel::from_terms(s.ids.len(), [(op, phase)]), &self.cluster, 2);
            let mut value = if p == q && s.occupied[p] { 1.0 } else { 0.0 };
            value += dressed.get(&Normal::default()).copied().unwrap_or(0.0);
            for (b, lambda) in self.basis.core[1..].iter().zip(&response.lambda) {
                if let Some(x) = dressed.get(&Normal { c: b.word, ..Normal::default() }) {
                    value += b.phase * lambda * x;
                }
            }
            value
        })
    }

    /// Similarity transform of a q=0 spin-orbital one-body operator, including its active-core trace.
    pub fn one_body(&self, o: &Mat<f64>) -> AxialProperty<'_> {
        let s = &self.spins;
        let obar = s.dressed_one_body(o, &self.cluster);
        let core_column = self
            .basis
            .core
            .iter()
            .map(|b| {
                b.phase
                    * obar.get(&Normal { c: b.word, ..Normal::default() }).copied().unwrap_or(0.0)
            })
            .collect();
        AxialProperty {
            id: self.id,
            basis: &self.basis,
            n: s.ids.len(),
            obar,
            blocks: OnceLock::new(),
            ea_matrix: OnceLock::new(),
            core_column,
        }
    }

    /// q=0 component from Wigner-Eckart reduced radial matrix elements in row-major order.
    pub fn tensor(&self, reduced: &[f64], rank: usize) -> AxialProperty<'_> {
        let n = self.cs.orbs.len();
        assert_eq!(reduced.len(), n * n);
        let ids = &self.spins.ids;
        self.one_body(&Mat::from_fn(ids.len(), ids.len(), |i, j| {
            let (p, mp) = ids[i];
            let (q, mq) = ids[j];
            if mp != mq {
                return 0.0;
            }
            let jp = self.cs.orbs[p].j;
            let m = 0.5 * mp as f64;
            sign((jp - m).round() as usize)
                * wigner3j(jp, rank as f64, self.cs.orbs[q].j, -m, 0.0, m)
                * reduced[p * n + q]
        }))
    }
}

impl Derivatives for AxialSpace<'_> {
    fn space_id(&self) -> Option<SpaceId> {
        Some(self.id)
    }
    fn h(&self) -> &Blocks {
        self.blocks.get_or_init(|| Blocks {
            core: self.basis.matrix(&self.hbar, &self.basis.core),
            ea: self.ea_hamiltonian().clone(),
        })
    }

    fn implicit_core(&self) -> Result<Option<ImplicitCore>, String> {
        if self.n_core_amplitudes() >= 4096 {
            self.build_core_action().map(Some)
        } else {
            Ok(None)
        }
    }

    fn core_linearization(&self) -> Result<(Mat<f64>, Vec<f64>), String> {
        let gradient = self.core_energy_gradient()?;
        let axes = &self.basis.core[1..];
        // The scalar and every pure creation term cancel in [Hbar, tau_j].
        // This also cancels the remaining singles residual at finite solver tolerance.
        let jacobian = Mat::from_fn(axes.len(), axes.len(), |i, j| {
            Basis::element_if(&self.hbar, axes[i], axes[j], |op| !op.a.ids().is_empty())
        });
        Ok((jacobian, gradient))
    }

    fn ea_hamiltonian(&self) -> &Mat<f64> {
        self.ea.get_or_init(|| self.basis.matrix(&self.hbar, &self.basis.ea))
    }

    fn dh(&self, x: &[f64]) -> Blocks {
        self.basis.project(&commutator(&self.hbar, &self.basis.direction(self.spins.ids.len(), x)))
    }

    fn ddh(&self, x: &[f64], y: &[f64]) -> Blocks {
        let n = self.spins.ids.len();
        let first = commutator(&self.hbar, &self.basis.direction(n, x));
        self.basis.project(&commutator(&first, &self.basis.direction(n, y)))
    }

    fn tau_ea(&self, x: &[f64]) -> Mat<f64> {
        let cluster = self.basis.direction(self.spins.ids.len(), x);
        let tau = Kernel::from_terms(
            self.spins.ids.len(),
            cluster.terms.into_iter().map(|(c, x)| (Normal { c, ..Default::default() }, x)),
        );
        self.basis.matrix(&tau, &self.basis.ea)
    }

    fn dh_ea(&self, x: &[f64]) -> Mat<f64> {
        self.basis.matrix(
            &commutator_block(&self.hbar, &self.basis.direction(self.spins.ids.len(), x), 3, 3),
            &self.basis.ea,
        )
    }

    fn ddh_expectations(
        &self,
        x: &[f64],
        y: &[f64],
        lambda: &[f64],
        state: Option<&EaState>,
    ) -> (f64, f64) {
        if state.is_none() {
            return (wick::core_hessian(&self.hbar, &self.basis.core, x, y, lambda), 0.0);
        }
        let n = self.spins.ids.len();
        let first = commutator(&self.hbar, &self.basis.direction(n, x));
        self.basis.derivative_expectations(
            &first,
            &self.basis.direction(n, y),
            lambda,
            state.map(Into::into),
        )
    }

    fn ea_gradient(&self, l: &[f64], r: &[f64]) -> Vec<f64> {
        let mut weights = Kernel::new(self.spins.ids.len());
        self.basis.ea_weights(l, r, |op, w| weights.add(op, w));
        gradient(&self.hbar, &self.axes, &weights)
    }
}

/// A one-body operator dressed by exactly the cluster defining the axial space.
pub struct AxialProperty<'a> {
    id: SpaceId,
    basis: &'a Basis,
    n: usize,
    obar: Kernel,
    core_column: Vec<f64>,
    ea_matrix: OnceLock<Mat<f64>>,
    blocks: OnceLock<Blocks>,
}

impl Property for AxialProperty<'_> {
    fn space_id(&self) -> Option<SpaceId> {
        Some(self.id)
    }
    fn value(&self) -> &Blocks {
        self.blocks.get_or_init(|| Blocks {
            core: self.basis.matrix(&self.obar, &self.basis.core),
            ea: self.ea_matrix().clone(),
        })
    }
    fn core_column(&self) -> &[f64] {
        &self.core_column
    }
    fn ea_matrix(&self) -> &Mat<f64> {
        self.ea_matrix.get_or_init(|| self.basis.matrix(&self.obar, &self.basis.ea))
    }
    fn derivative_expectations(
        &self,
        x: &[f64],
        lambda: &[f64],
        state: Option<&EaState>,
    ) -> (f64, f64) {
        self.basis.derivative_expectations(
            &self.obar,
            &self.basis.direction(self.n, x),
            lambda,
            state.map(Into::into),
        )
    }
    fn derivative(&self, x: &[f64]) -> Blocks {
        self.basis.project(&commutator(&self.obar, &self.basis.direction(self.n, x)))
    }
}

#[cfg(test)]
mod benchmarks;
#[cfg(test)]
mod oracle;
