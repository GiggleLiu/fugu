//! Minimal exact active-space multireference CI engine on fixed `(N, 2*M, parity)` sectors.
//!
//! Operates directly on supplied one-body integrals `h_{pq}` and antisymmetrized two-body
//! integrals `g_{pqrs} = <p q || r s>` in an orthonormal relativistic spin-orbital basis:
//!
//! `H = E_0 + sum_{p, q} h_{pq} a_p^\dagger a_q + (1/4) sum_{p, q, r, s} g_{pqrs} a_p^\dagger a_q^\dagger a_s a_r`.
//!
//! Each determinant is represented as a `u64` occupation bitmask with canonical creation order
//! from lowest orbital index to highest: `|i_0 < i_1 < ... < i_{N-1}> = a_{i_0}^\dagger ... a_{i_{N-1}}^\dagger |0>`.

use std::collections::{BTreeMap, BTreeSet};

use anyhow::{anyhow, ensure, Result};
use colmat::Mat;

use crate::angular::wigner3j;
use crate::dcb::all_order::CoulombSpace;
use crate::dcb::bspline::{j_from_kappa, l_from_kappa};
use crate::dcb::sms::{NonrelSmsOperator, SignedRankOneChannel};

/// Maximum number of active spin-orbitals supported by the `u64` occupation bitmask.
pub const MAX_ACTIVE_ORBITALS: usize = 64;

/// Maximum number of active spin-orbitals supported by dense `n^4` two-body integral storage.
pub const MAX_DENSE_INTEGRAL_ORBITALS: usize = 32;

/// Default determinant count ceiling for tiny exact active-space CI sectors.
pub const DEFAULT_MAX_DETERMINANTS: usize = 4096;

/// Hard upper bound on determinant count enforced before combinatorial allocation.
pub const HARD_MAX_DETERMINANTS: usize = 4096;

/// Upper bound on `|kappa|` (`l <= 32`) keeping the DP magnetic-projection span strictly bounded.
pub const MAX_ABS_KAPPA: u32 = 32;

/// Default symmetry tolerance for validating supplied Hermitian/antisymmetrized integrals.
pub const DEFAULT_INTEGRAL_TOL: f64 = 1.0e-12;

/// Spatial parity of a relativistic spin-orbital or many-body determinant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Parity {
    Even,
    Odd,
}

impl Parity {
    /// Spatial parity `(-1)^l` for orbital angular momentum `l`.
    #[inline]
    pub const fn from_l(l: usize) -> Self {
        if l & 1 == 0 {
            Self::Even
        } else {
            Self::Odd
        }
    }

    /// Combine two parities multiplicatively (`Even * Even = Even`, `Odd * Odd = Even`).
    #[inline]
    pub const fn combine(self, other: Self) -> Self {
        match (self, other) {
            (Self::Even, Self::Even) | (Self::Odd, Self::Odd) => Self::Even,
            (Self::Even, Self::Odd) | (Self::Odd, Self::Even) => Self::Odd,
        }
    }

    #[inline]
    const fn as_bit(self) -> usize {
        match self {
            Self::Even => 0,
            Self::Odd => 1,
        }
    }
}

/// One orthonormal relativistic spin-orbital in an active space.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ActiveSpinOrbital {
    /// Radial orbital label distinguishing shells with the same `(kappa, m2)`.
    pub radial_id: usize,
    /// Relativistic Dirac quantum number `kappa != 0`.
    pub kappa: i32,
    /// Doubled magnetic projection `2 * m_j` (odd integer with `|m2| <= 2 * |kappa| - 1`).
    pub m2: i32,
}

impl ActiveSpinOrbital {
    /// Orbital angular momentum `l` of the large spinor component.
    #[inline]
    pub fn l(self) -> usize {
        l_from_kappa(self.kappa)
    }

    /// Doubled total angular momentum `2 * j = 2 * |kappa| - 1`.
    #[inline]
    pub fn j2(self) -> i32 {
        2 * (self.kappa.unsigned_abs() as i32) - 1
    }

    /// Total angular momentum `j = |kappa| - 1/2`.
    #[inline]
    pub fn j(self) -> f64 {
        j_from_kappa(self.kappa)
    }

    /// Spatial parity `(-1)^l` of this spin-orbital.
    #[inline]
    pub fn parity(self) -> Parity {
        Parity::from_l(self.l())
    }

    /// Validate physical relativistic quantum numbers.
    pub fn validate(self) -> Result<()> {
        ensure!(self.kappa != 0, "Dirac kappa must be nonzero");
        let abs_k = self.kappa.unsigned_abs();
        ensure!(
            abs_k <= MAX_ABS_KAPPA,
            "|kappa| = {abs_k} exceeds maximum supported {MAX_ABS_KAPPA}"
        );
        let j2 = 2 * abs_k - 1;
        ensure!(
            self.m2.rem_euclid(2) == 1,
            "doubled magnetic projection m2 = {} must be odd for half-integer j",
            self.m2
        );
        ensure!(
            self.m2.unsigned_abs() <= j2,
            "|m2| = {} exceeds 2*j = {j2} for kappa = {}",
            self.m2.unsigned_abs(),
            self.kappa
        );
        Ok(())
    }
}

/// Expand radial subshells `(radial_id, kappa)` into complete relativistic spin-orbital lists
/// ordered by `m2 = -j2, -j2 + 2, ..., +j2` within each subshell.
pub fn expand_subshells(subshells: &[(usize, i32)]) -> Result<Vec<ActiveSpinOrbital>> {
    ensure!(!subshells.is_empty(), "subshell list must not be empty");
    let mut seen = BTreeSet::new();
    let mut total_orbs = 0usize;
    for &(radial_id, kappa) in subshells {
        ensure!(kappa != 0, "Dirac kappa must be nonzero");
        let abs_k = kappa.unsigned_abs();
        ensure!(
            abs_k <= MAX_ABS_KAPPA,
            "|kappa| = {abs_k} exceeds maximum supported {MAX_ABS_KAPPA}"
        );
        ensure!(
            seen.insert((radial_id, kappa)),
            "duplicate subshell (radial_id={radial_id}, kappa={kappa})"
        );
        total_orbs = total_orbs.saturating_add(2 * (abs_k as usize));
        ensure!(
            total_orbs <= MAX_ACTIVE_ORBITALS,
            "expanded subshells require {total_orbs} spin-orbitals, exceeding maximum {MAX_ACTIVE_ORBITALS}"
        );
    }
    let mut orbitals = Vec::with_capacity(total_orbs);
    for &(radial_id, kappa) in subshells {
        let j2 = 2 * (kappa.unsigned_abs() as i32) - 1;
        let mut m2 = -j2;
        while m2 <= j2 {
            orbitals.push(ActiveSpinOrbital { radial_id, kappa, m2 });
            m2 += 2;
        }
    }
    Ok(orbitals)
}

/// Expand all orbitals of a core-free [`CoulombSpace`] in canonical `cs.orbs` order
/// into complete relativistic spin-orbital magnetic substates (`m2 = -2j, ..., +2j`).
///
/// Rejects any space containing frozen core orbitals to prevent frozen-core double counting.
pub fn expand_coulomb_space_orbitals(cs: &CoulombSpace) -> Result<Vec<ActiveSpinOrbital>> {
    validate_core_free_coulomb_space(cs)?;
    let subshells: Vec<(usize, i32)> =
        cs.orbs.iter().enumerate().map(|(radial_id, orb)| (radial_id, orb.kappa)).collect();
    expand_subshells(&subshells)
}

/// Fixed-symmetry many-body sector `(N, 2*M, parity)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ActiveSector {
    /// Active electron count `N >= 1`.
    pub n_electrons: usize,
    /// Doubled total magnetic projection `2 * M = sum_i m2_i`.
    pub m2_total: i32,
    /// Total spatial parity `prod_i (-1)^{l_i}`.
    pub parity: Parity,
}

/// Validated active spin-orbital basis and exact determinant list for one `(N, 2*M, parity)` sector.
#[derive(Debug, Clone)]
pub struct ActiveSpace {
    orbitals: Vec<ActiveSpinOrbital>,
    sector: ActiveSector,
    determinants: Vec<u64>,
}

impl ActiveSpace {
    /// Count exact determinants matching `sector` via dynamic programming without allocating
    /// any determinant bitmasks (saturates at `usize::MAX`).
    pub fn count_determinants(
        orbitals: &[ActiveSpinOrbital],
        sector: ActiveSector,
    ) -> Result<usize> {
        validate_orbitals(orbitals)?;
        validate_sector(orbitals.len(), sector)?;
        Ok(count_determinants_dp(orbitals, sector))
    }

    /// Validate inputs, verify the exact sector dimension is within `1..=max_determinants`
    /// before combinatorial allocation, and enumerate all matching determinants in strictly
    /// ascending `u64` bitmask order.
    pub fn enumerate(
        orbitals: Vec<ActiveSpinOrbital>,
        sector: ActiveSector,
        max_determinants: usize,
    ) -> Result<Self> {
        ensure!(max_determinants >= 1, "max_determinants must be at least 1");
        ensure!(
            max_determinants <= HARD_MAX_DETERMINANTS,
            "max_determinants {max_determinants} exceeds hard dense limit {HARD_MAX_DETERMINANTS}"
        );
        validate_orbitals(&orbitals)?;
        validate_sector(orbitals.len(), sector)?;

        let exact_count = count_determinants_dp(&orbitals, sector);
        ensure!(
            exact_count > 0,
            "no determinants match sector (N={}, 2M={}, parity={:?})",
            sector.n_electrons,
            sector.m2_total,
            sector.parity
        );
        ensure!(
            exact_count <= max_determinants,
            "sector (N={}, 2M={}, parity={:?}) has {exact_count} determinants, exceeding limit {max_determinants}",
            sector.n_electrons,
            sector.m2_total,
            sector.parity
        );

        let determinants = enumerate_determinants_dp(&orbitals, sector, exact_count);
        Ok(Self { orbitals, sector, determinants })
    }

    /// Active spin-orbitals in index order.
    #[inline]
    pub fn orbitals(&self) -> &[ActiveSpinOrbital] {
        &self.orbitals
    }

    /// Number of active spin-orbitals.
    #[inline]
    pub fn n_orbitals(&self) -> usize {
        self.orbitals.len()
    }

    /// Symmetry sector `(N, 2*M, parity)`.
    #[inline]
    pub fn sector(&self) -> ActiveSector {
        self.sector
    }

    /// Enumerated occupation bitmasks in strictly ascending numerical order.
    #[inline]
    pub fn determinants(&self) -> &[u64] {
        &self.determinants
    }

    /// Number of determinants in the sector.
    #[inline]
    pub fn dim(&self) -> usize {
        self.determinants.len()
    }

    /// Look up the basis index of a determinant bitmask in this sector.
    #[inline]
    pub fn determinant_index(&self, mask: u64) -> Option<usize> {
        self.determinants.binary_search(&mask).ok()
    }

    /// Assemble the exact many-body total angular momentum squared matrix `J^2 = J_z^2 + J_z + J_- J_+`
    /// in this sector's determinant basis. Requires every `(radial_id, kappa)` subshell present in
    /// the active space to contain all `2*j + 1` magnetic substates.
    pub fn j_squared_matrix(&self) -> Result<Mat<f64>> {
        let mut by_subshell: BTreeMap<(usize, i32), BTreeMap<i32, usize>> = BTreeMap::new();
        for (idx, &orb) in self.orbitals.iter().enumerate() {
            by_subshell.entry((orb.radial_id, orb.kappa)).or_default().insert(orb.m2, idx);
        }

        let mut raise_partner: Vec<Option<(usize, f64)>> = vec![None; self.orbitals.len()];
        for (&(radial_id, kappa), members) in &by_subshell {
            let j2 = 2 * (kappa.unsigned_abs() as i32) - 1;
            let expected = (j2 + 1) as usize;
            ensure!(
                members.len() == expected,
                "incomplete subshell (radial_id={radial_id}, kappa={kappa}): found {} of {expected} substates",
                members.len()
            );
            let mut m2 = -j2;
            while m2 < j2 {
                let Some(&p) = members.get(&m2) else {
                    return Err(anyhow!(
                        "missing substate m2={m2} in subshell ({radial_id}, {kappa})"
                    ));
                };
                let Some(&q) = members.get(&(m2 + 2)) else {
                    return Err(anyhow!(
                        "missing substate m2={} in subshell ({radial_id}, {kappa})",
                        m2 + 2
                    ));
                };
                let coeff = 0.5 * (((j2 - m2) * (j2 + m2 + 2)) as f64).sqrt();
                raise_partner[p] = Some((q, coeff));
                m2 += 2;
            }
        }

        let dim = self.dim();
        let m_tot = 0.5 * (self.sector.m2_total as f64);
        let jz_diag = m_tot * (m_tot + 1.0);
        let mut j2_mat = Mat::<f64>::zeros(dim, dim);
        let mut mid = BTreeMap::<u64, f64>::new();

        for (col, &det_j) in self.determinants.iter().enumerate() {
            j2_mat[(col, col)] += jz_diag;
            mid.clear();
            for (p, partner) in raise_partner.iter().enumerate() {
                let Some((q, coeff)) = *partner else {
                    continue;
                };
                if (det_j & (1u64 << p)) != 0 && (det_j & (1u64 << q)) == 0 {
                    let common = det_j ^ (1u64 << p);
                    let det_mid = common | (1u64 << q);
                    let sign = single_excitation_sign(common, q, p);
                    *mid.entry(det_mid).or_insert(0.0) += sign * coeff;
                }
            }
            for (&det_mid, &amp) in &mid {
                if amp == 0.0 {
                    continue;
                }
                for (p, partner) in raise_partner.iter().enumerate() {
                    let Some((q, coeff)) = *partner else {
                        continue;
                    };
                    if (det_mid & (1u64 << q)) != 0 && (det_mid & (1u64 << p)) == 0 {
                        let common = det_mid ^ (1u64 << q);
                        let det_i = common | (1u64 << p);
                        if let Some(row) = self.determinant_index(det_i) {
                            let sign = single_excitation_sign(common, p, q);
                            j2_mat[(row, col)] += sign * coeff * amp;
                        }
                    }
                }
            }
        }

        Ok(j2_mat)
    }
}

/// Validated real one-body and antisymmetrized two-body spin-orbital integrals.
///
/// Indexing convention:
/// - `one_body[p * n + q] = h_{pq}` (Hermitian: `h_{pq} = h_{qp}`)
/// - `two_body[((p * n + q) * n + r) * n + s] = g_{pqrs} = <p q || r s>`
///   (antisymmetric: `g_{pqrs} = -g_{qprs} = -g_{pqsr}`, Hermitian: `g_{pqrs} = g_{rspq}`)
#[derive(Debug, Clone)]
pub struct ActiveIntegrals {
    core_energy_au: f64,
    n_orb: usize,
    one_body: Vec<f64>,
    two_body: Vec<f64>,
}

impl ActiveIntegrals {
    /// Validate and store dense one-body (`n_orb^2`) and antisymmetrized two-body (`n_orb^4`)
    /// integrals without silently modifying or symmetrizing supplied entries.
    pub fn from_raw(
        core_energy_au: f64,
        n_orb: usize,
        one_body: Vec<f64>,
        two_body: Vec<f64>,
        symmetry_tol: f64,
    ) -> Result<Self> {
        ensure!(core_energy_au.is_finite(), "core energy must be finite");
        ensure!(
            symmetry_tol.is_finite() && symmetry_tol >= 0.0,
            "symmetry tolerance must be finite and non-negative"
        );
        ensure!(n_orb >= 1, "integral tensor must have at least one spin-orbital");
        ensure!(
            n_orb <= MAX_DENSE_INTEGRAL_ORBITALS,
            "n_orb = {n_orb} exceeds dense integral limit {MAX_DENSE_INTEGRAL_ORBITALS}"
        );

        let n2 = n_orb.checked_mul(n_orb).ok_or_else(|| anyhow!("n_orb^2 overflow"))?;
        let n4 = n2.checked_mul(n2).ok_or_else(|| anyhow!("n_orb^4 overflow"))?;
        ensure!(
            one_body.len() == n2,
            "one-body integral length {} does not match n_orb^2 = {n2}",
            one_body.len()
        );
        ensure!(
            two_body.len() == n4,
            "two-body integral length {} does not match n_orb^4 = {n4}",
            two_body.len()
        );
        ensure!(
            one_body.iter().all(|v| v.is_finite()),
            "one-body integrals contain non-finite entry"
        );
        ensure!(
            two_body.iter().all(|v| v.is_finite()),
            "two-body integrals contain non-finite entry"
        );

        let idx2 = |p, q| p * n_orb + q;
        let idx4 = |p, q, r, s| ((p * n_orb + q) * n_orb + r) * n_orb + s;

        for p in 0..n_orb {
            for q in p + 1..n_orb {
                let diff = (one_body[idx2(p, q)] - one_body[idx2(q, p)]).abs();
                ensure!(
                    diff <= symmetry_tol,
                    "one-body integral is not Hermitian at ({p}, {q}): |h_pq - h_qp| = {diff:.3e} > {symmetry_tol:.3e}"
                );
            }
        }

        for p in 0..n_orb {
            for q in 0..n_orb {
                for r in 0..n_orb {
                    for s in 0..n_orb {
                        let g = two_body[idx4(p, q, r, s)];
                        if p == q || r == s {
                            ensure!(
                                g.abs() <= symmetry_tol,
                                "antisymmetrized integral g({p},{q},{r},{s}) = {g:.3e} must vanish for repeated index"
                            );
                            continue;
                        }
                        if p < q {
                            let err_pq = (g + two_body[idx4(q, p, r, s)]).abs();
                            ensure!(
                                err_pq <= symmetry_tol,
                                "two-body integral violates bra antisymmetry at ({p},{q},{r},{s}): |g_pqrs + g_qprs| = {err_pq:.3e}"
                            );
                        }
                        if r < s {
                            let err_rs = (g + two_body[idx4(p, q, s, r)]).abs();
                            ensure!(
                                err_rs <= symmetry_tol,
                                "two-body integral violates ket antisymmetry at ({p},{q},{r},{s}): |g_pqrs + g_pqsr| = {err_rs:.3e}"
                            );
                        }
                        if (p, q) < (r, s) {
                            let err_h = (g - two_body[idx4(r, s, p, q)]).abs();
                            ensure!(
                                err_h <= symmetry_tol,
                                "two-body integral is not Hermitian at ({p},{q},{r},{s}): |g_pqrs - g_rspq| = {err_h:.3e}"
                            );
                        }
                    }
                }
            }
        }

        Ok(Self { core_energy_au, n_orb, one_body, two_body })
    }

    /// Construct and validate integrals from closures returning `h_{pq}` and `g_{pqrs} = <p q || r s>`.
    pub fn from_closures(
        core_energy_au: f64,
        n_orb: usize,
        one_body_fn: impl Fn(usize, usize) -> f64,
        two_body_fn: impl Fn(usize, usize, usize, usize) -> f64,
        symmetry_tol: f64,
    ) -> Result<Self> {
        ensure!(n_orb >= 1, "integral tensor must have at least one spin-orbital");
        ensure!(
            n_orb <= MAX_DENSE_INTEGRAL_ORBITALS,
            "n_orb = {n_orb} exceeds dense integral limit {MAX_DENSE_INTEGRAL_ORBITALS}"
        );
        let mut one_body = Vec::with_capacity(n_orb * n_orb);
        for p in 0..n_orb {
            for q in 0..n_orb {
                one_body.push(one_body_fn(p, q));
            }
        }
        let mut two_body = Vec::with_capacity(n_orb * n_orb * n_orb * n_orb);
        for p in 0..n_orb {
            for q in 0..n_orb {
                for r in 0..n_orb {
                    for s in 0..n_orb {
                        two_body.push(two_body_fn(p, q, r, s));
                    }
                }
            }
        }
        Self::from_raw(core_energy_au, n_orb, one_body, two_body, symmetry_tol)
    }

    /// Build validated one-body and antisymmetrized two-body relativistic Coulomb integrals
    /// from a core-free [`CoulombSpace`] in its canonical `cs.orbs` order using all magnetic
    /// substates (`m2 = -2j, ..., +2j`).
    ///
    /// Rejects any `CoulombSpace` with frozen core orbitals (`!cs.core_indices.is_empty()` or
    /// any `orb.is_core`) so bare one-body orbital energies are never double-counted with a
    /// frozen core.
    pub fn from_coulomb_space(cs: &CoulombSpace) -> Result<(Vec<ActiveSpinOrbital>, Self)> {
        Self::build_integrals(cs, None)
    }

    /// Add the signed nonrelativistic specific mass perturbation in a
    /// core-free canonical orbital basis. Project occupied orbitals only
    /// after construction to retain their exchange and scalar contributions.
    pub fn from_coulomb_space_with_sms(
        cs: &CoulombSpace,
        df: &super::dirac_fock::DiracFockAtom,
        lambda: f64,
    ) -> Result<(Vec<ActiveSpinOrbital>, Self)> {
        ensure!(lambda.is_finite(), "nonfinite SMS coupling");
        if lambda == 0. {
            return Self::from_coulomb_space(cs);
        }
        validate_core_free_coulomb_space(cs)?;
        let sms = NonrelSmsOperator::from_coulomb_space(df, cs, lambda)
            .ok_or_else(|| anyhow!("SMS requires the same canonical orbitals as CoulombSpace"))?;
        Self::build_integrals(cs, Some(sms.channel()))
    }

    fn build_integrals(
        cs: &CoulombSpace,
        signed: Option<&SignedRankOneChannel>,
    ) -> Result<(Vec<ActiveSpinOrbital>, Self)> {
        let orbitals = expand_coulomb_space_orbitals(cs)?;
        let n_orb = orbitals.len();
        ensure!(
            n_orb <= MAX_DENSE_INTEGRAL_ORBITALS,
            "expanded CoulombSpace has {n_orb} spin-orbitals, exceeding dense integral limit {MAX_DENSE_INTEGRAL_ORBITALS}"
        );

        let k_limit = cs.max_coulomb_multipole().max(usize::from(signed.is_some()));
        let one_body_fn = |p: usize, q: usize| -> f64 {
            if p == q {
                cs.orbs[orbitals[p].radial_id].energy_au
            } else {
                0.0
            }
        };
        let two_body_fn = |p: usize, q: usize, r: usize, s: usize| -> f64 {
            if p == q || r == s {
                return 0.0;
            }
            let op = orbitals[p];
            let oq = orbitals[q];
            let or = orbitals[r];
            let os = orbitals[s];
            if op.m2 + oq.m2 != or.m2 + os.m2
                || op.parity().combine(oq.parity()) != or.parity().combine(os.parity())
            {
                return 0.0;
            }
            eval_coulomb_direct_so(cs, signed, k_limit, op, oq, or, os)
                - eval_coulomb_direct_so(cs, signed, k_limit, op, oq, os, or)
        };

        let integrals =
            Self::from_closures(0.0, n_orb, one_body_fn, two_body_fn, DEFAULT_INTEGRAL_TOL)?;
        Ok((orbitals, integrals))
    }

    /// Frozen-core scalar energy offset `E_0` (Hartrees).
    #[inline]
    pub fn core_energy_au(&self) -> f64 {
        self.core_energy_au
    }

    /// Number of spin-orbitals represented by these integrals.
    #[inline]
    pub fn n_orbitals(&self) -> usize {
        self.n_orb
    }

    /// One-body integral `h_{pq}`.
    #[inline]
    pub fn h(&self, p: usize, q: usize) -> f64 {
        self.one_body[p * self.n_orb + q]
    }

    /// Antisymmetrized two-body integral `g_{pqrs} = <p q || r s>`.
    #[inline]
    pub fn g(&self, p: usize, q: usize, r: usize, s: usize) -> f64 {
        let n = self.n_orb;
        self.two_body[((p * n + q) * n + r) * n + s]
    }

    /// Explicitly project a set of frozen-occupied spin-orbitals out of raw bare one- and
    /// two-body integrals, returning the canonical index mapping and effective active integrals:
    ///
    /// - `E_core' = E_0 + sum_{c in F} h_{cc} + sum_{c < d in F} g_{cdcd}`
    /// - `h'_{pq} = h_{a_p, a_q} + sum_{c in F} g_{a_p, c, a_q, c}`
    /// - `g'_{pqrs} = g_{a_p, a_q, a_r, a_s}`
    ///
    /// where `a_p = active_indices[p]` preserves the canonical ascending order of surviving
    /// spin-orbitals.
    ///
    /// Caller contract: `self` must contain raw bare one-body integrals `h_{pq}` (not Fock /
    /// mean-field orbital energies that already include core Coulomb-exchange potentials).
    /// Passing an empty `frozen_orbitals` slice returns the identity projection.
    pub fn project_frozen_occupied(
        &self,
        frozen_orbitals: &[usize],
    ) -> Result<FrozenOccupiedProjection> {
        // Validate all frozen indices before any allocation (self.n_orb <= 32 < 64).
        let mut frozen_mask = 0u64;
        for &idx in frozen_orbitals {
            ensure!(
                idx < self.n_orb,
                "frozen spin-orbital index {idx} out of bounds for n_orb = {}",
                self.n_orb
            );
            let bit = 1u64 << idx;
            ensure!((frozen_mask & bit) == 0, "duplicate frozen spin-orbital index {idx}");
            frozen_mask |= bit;
        }
        let n_frozen = frozen_orbitals.len();
        ensure!(
            n_frozen < self.n_orb,
            "cannot freeze all {} spin-orbitals; at least one active spin-orbital must remain",
            self.n_orb
        );

        if n_frozen == 0 {
            return Ok(FrozenOccupiedProjection {
                active_indices: (0..self.n_orb).collect(),
                frozen_indices: Vec::new(),
                integrals: self.clone(),
            });
        }

        let n_active = self.n_orb - n_frozen;
        let mut frozen_indices = Vec::with_capacity(n_frozen);
        let mut active_indices = Vec::with_capacity(n_active);
        for idx in 0..self.n_orb {
            if (frozen_mask & (1u64 << idx)) != 0 {
                frozen_indices.push(idx);
            } else {
                active_indices.push(idx);
            }
        }

        let mut core_energy_au = self.core_energy_au;
        for (i, &c) in frozen_indices.iter().enumerate() {
            core_energy_au += self.h(c, c);
            for &d in &frozen_indices[i + 1..] {
                core_energy_au += self.g(c, d, c, d);
            }
        }

        let mut one_body = Vec::with_capacity(n_active * n_active);
        for &ap in &active_indices {
            for &aq in &active_indices {
                let mut val = self.h(ap, aq);
                for &c in &frozen_indices {
                    val += self.g(ap, c, aq, c);
                }
                one_body.push(val);
            }
        }

        let n2 = n_active * n_active;
        let mut two_body = Vec::with_capacity(n2 * n2);
        for &ap in &active_indices {
            for &aq in &active_indices {
                for &ar in &active_indices {
                    for &as_ in &active_indices {
                        two_body.push(self.g(ap, aq, ar, as_));
                    }
                }
            }
        }

        let integrals =
            Self::from_raw(core_energy_au, n_active, one_body, two_body, DEFAULT_INTEGRAL_TOL)?;
        Ok(FrozenOccupiedProjection { active_indices, frozen_indices, integrals })
    }
}

/// Result of projecting a set of frozen-occupied spin-orbitals out of raw bare [`ActiveIntegrals`].
///
/// Projected active spin-orbital `i` maps to original spin-orbital `active_indices[i]`, preserving
/// canonical strictly ascending index order.
#[derive(Debug, Clone)]
pub struct FrozenOccupiedProjection {
    /// Surviving active spin-orbital indices in strictly ascending original index order.
    pub active_indices: Vec<usize>,
    /// Frozen-occupied spin-orbital indices in strictly ascending original index order.
    pub frozen_indices: Vec<usize>,
    /// Projected active-space integrals with shifted core energy, contracted one-body terms,
    /// and surviving antisymmetrized two-body entries.
    pub integrals: ActiveIntegrals,
}

impl FrozenOccupiedProjection {
    /// Filter an original spin-orbital basis to the surviving active spin-orbitals in canonical
    /// order.
    pub fn project_orbitals(
        &self,
        orbitals: &[ActiveSpinOrbital],
    ) -> Result<Vec<ActiveSpinOrbital>> {
        let expected = self.active_indices.len() + self.frozen_indices.len();
        ensure!(
            orbitals.len() == expected,
            "orbital basis length {} does not match pre-projection orbital count {expected}",
            orbitals.len()
        );
        Ok(self.active_indices.iter().map(|&idx| orbitals[idx]).collect())
    }
}

/// Full or partial eigenspectrum of an [`ActiveCiHamiltonian`].
#[derive(Debug, Clone)]
pub struct ActiveCiSpectrum {
    /// Eigenvalues sorted ascending (Hartrees, including `core_energy_au`).
    pub energies_au: Vec<f64>,
    /// Columns are orthonormal eigenvectors in the determinant basis of [`ActiveSpace`].
    pub eigvecs: Mat<f64>,
}

/// Exact active-space CI Hamiltonian combining an [`ActiveSpace`] and [`ActiveIntegrals`].
#[derive(Debug, Clone)]
pub struct ActiveCiHamiltonian {
    space: ActiveSpace,
    integrals: ActiveIntegrals,
}

impl ActiveCiHamiltonian {
    /// Pair a validated [`ActiveSpace`] with matching [`ActiveIntegrals`].
    pub fn new(space: ActiveSpace, integrals: ActiveIntegrals) -> Result<Self> {
        ensure!(
            space.n_orbitals() == integrals.n_orbitals(),
            "active space has {} spin-orbitals but integrals have {}",
            space.n_orbitals(),
            integrals.n_orbitals()
        );
        Ok(Self { space, integrals })
    }

    /// Underlying active space and determinant list.
    #[inline]
    pub fn space(&self) -> &ActiveSpace {
        &self.space
    }

    /// Underlying validated one- and two-body integrals.
    #[inline]
    pub fn integrals(&self) -> &ActiveIntegrals {
        &self.integrals
    }

    /// Sector dimension (number of determinants).
    #[inline]
    pub fn dim(&self) -> usize {
        self.space.dim()
    }

    /// Direct one- and two-body Hamiltonian action `y = H * vector` without assembling the dense matrix.
    pub fn apply(&self, vector: &[f64]) -> Result<Vec<f64>> {
        let dim = self.dim();
        ensure!(
            vector.len() == dim,
            "state vector length {} does not match active CI dimension {dim}",
            vector.len()
        );
        ensure!(vector.iter().all(|v| v.is_finite()), "state vector has non-finite amplitude");
        Ok(self.action(vector))
    }

    fn action(&self, vector: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0_f64; self.dim()];
        for (col, &amp) in vector.iter().enumerate() {
            if amp != 0.0 {
                self.apply_basis_state(col, amp, &mut out);
            }
        }
        out
    }

    fn diagonal_entry(&self, occ: &[usize]) -> f64 {
        // Diagonal contribution: E_0 + sum_{a in J} h_{aa} + sum_{a < b in J} g_{abab}.
        let mut diag = self.integrals.core_energy_au;
        for (idx_a, &a) in occ.iter().enumerate() {
            diag += self.integrals.h(a, a);
            for &b in &occ[idx_a + 1..] {
                diag += self.integrals.g(a, b, a, b);
            }
        }
        diag
    }

    /// Estimate up to 16 lowest roots in this fixed M and parity sector by
    /// block Davidson. The residual tolerance is absolute, in Hartrees.
    /// Only projected matrices are diagonalized. Residual convergence alone
    /// cannot certify completeness in an invariant subspace.
    pub fn lowest_roots(&self, count: usize, tol_au: f64) -> Result<ActiveCiSpectrum> {
        let diagonal: Vec<_> = self
            .space
            .determinants
            .iter()
            .map(|&mask| {
                let occ: Vec<_> =
                    (0..self.space.n_orbitals()).filter(|&i| mask & (1u64 << i) != 0).collect();
                self.diagonal_entry(&occ)
            })
            .collect();
        let roots = super::davidson::symmetric(&diagonal, count, tol_au, |v| self.action(v))?;
        Ok(ActiveCiSpectrum {
            energies_au: roots.iter().map(|root| root.omega).collect(),
            eigvecs: Mat::from_fn(self.dim(), count, |i, j| roots[j].vector[i]),
        })
    }

    /// Assemble the exact `dim x dim` dense Hamiltonian matrix column-by-column via direct action
    /// on each unit basis vector `e_col` (without forced symmetrization).
    pub fn assemble_hamiltonian(&self) -> Mat<f64> {
        let dim = self.dim();
        let mut h = Mat::<f64>::zeros(dim, dim);
        for col in 0..dim {
            let col_slice = crate::linalg::mat_col_as_slice_mut(&mut h, col);
            self.apply_basis_state(col, 1.0, col_slice);
        }
        h
    }

    /// Assemble and densely diagonalize the Hermitian active-space CI Hamiltonian.
    pub fn diagonalize(&self) -> ActiveCiSpectrum {
        let h = self.assemble_hamiltonian();
        let (energies_au, eigvecs) = crate::linalg::symmetric_eigen(&h);
        ActiveCiSpectrum { energies_au, eigvecs }
    }

    fn apply_basis_state(&self, col: usize, scale: f64, out: &mut [f64]) {
        let det_j = self.space.determinants[col];
        let orbitals = &self.space.orbitals;
        let n_orb = orbitals.len();

        let mut occ = [0usize; MAX_ACTIVE_ORBITALS];
        let mut n_occ = 0usize;
        let mut unocc = [0usize; MAX_ACTIVE_ORBITALS];
        let mut n_unocc = 0usize;
        for p in 0..n_orb {
            if (det_j & (1u64 << p)) != 0 {
                occ[n_occ] = p;
                n_occ += 1;
            } else {
                unocc[n_unocc] = p;
                n_unocc += 1;
            }
        }
        let occ = &occ[..n_occ];
        let unocc = &unocc[..n_unocc];

        out[col] += self.diagonal_entry(occ) * scale;

        // 2. Single excitations q -> p (q in J, p not in J) preserving (m2, parity).
        for &q in occ {
            let oq = orbitals[q];
            let common = det_j ^ (1u64 << q);
            for &p in unocc {
                let op = orbitals[p];
                if op.m2 != oq.m2 || op.parity() != oq.parity() {
                    continue;
                }
                let det_i = common | (1u64 << p);
                let Some(row) = self.space.determinant_index(det_i) else {
                    continue;
                };
                let mut val = self.integrals.h(p, q);
                for &r in occ {
                    if r != q {
                        val += self.integrals.g(p, r, q, r);
                    }
                }
                if val != 0.0 {
                    let sign = single_excitation_sign(common, p, q);
                    out[row] += sign * val * scale;
                }
            }
        }

        // 3. Double excitations (r < s in J) -> (p < q not in J) preserving (m2, parity).
        for (idx_r, &r) in occ.iter().enumerate() {
            let or = orbitals[r];
            for &s in &occ[idx_r + 1..] {
                let os = orbitals[s];
                let common = det_j ^ (1u64 << r) ^ (1u64 << s);
                let pair_m2 = or.m2 + os.m2;
                let pair_par = or.parity().combine(os.parity());
                for (idx_p, &p) in unocc.iter().enumerate() {
                    let op = orbitals[p];
                    for &q in &unocc[idx_p + 1..] {
                        let oq = orbitals[q];
                        let same_m2 = op.m2 + oq.m2 == pair_m2;
                        let same_par = op.parity().combine(oq.parity()) == pair_par;
                        if !same_m2 || !same_par {
                            continue;
                        }
                        let val = self.integrals.g(p, q, r, s);
                        if val == 0.0 {
                            continue;
                        }
                        let det_i = common | (1u64 << p) | (1u64 << q);
                        let Some(row) = self.space.determinant_index(det_i) else {
                            continue;
                        };
                        let sign = double_excitation_sign(common, p, q, r, s);
                        out[row] += sign * val * scale;
                    }
                }
            }
        }
    }
}

#[inline]
fn parity_below(mask: u64, orbital: usize) -> u32 {
    (mask & ((1u64 << orbital) - 1)).count_ones()
}

/// Fermion sign of `a_created^\dagger a_annihilated |common U {annihilated}> = sign |common U {created}>`.
#[inline]
fn single_excitation_sign(common: u64, created: usize, annihilated: usize) -> f64 {
    let swaps = parity_below(common, created) + parity_below(common, annihilated);
    if swaps.is_multiple_of(2) {
        1.0
    } else {
        -1.0
    }
}

/// Fermion sign of `a_p^\dagger a_q^\dagger a_s a_r |common U {r, s}> = sign |common U {p, q}>`
/// for strictly ordered pairs `p < q` and `r < s` disjoint from `common`.
#[inline]
fn double_excitation_sign(common: u64, p: usize, q: usize, r: usize, s: usize) -> f64 {
    debug_assert!(p < q && r < s);
    let swaps = parity_below(common, p)
        + parity_below(common, q)
        + parity_below(common, r)
        + parity_below(common, s);
    if swaps.is_multiple_of(2) {
        1.0
    } else {
        -1.0
    }
}

#[inline]
fn phase_i32(n: i32) -> f64 {
    if n.rem_euclid(2) == 0 {
        1.0
    } else {
        -1.0
    }
}

fn validate_core_free_coulomb_space(cs: &CoulombSpace) -> Result<()> {
    ensure!(
        cs.core_indices.is_empty() && cs.orbs.iter().all(|o| !o.is_core),
        "active CI CoulombSpace import requires a core-free space with zero frozen core orbitals"
    );
    ensure!(!cs.orbs.is_empty(), "CoulombSpace must contain at least one orbital");
    for (radial_id, orb) in cs.orbs.iter().enumerate() {
        ensure!(
            orb.idx == radial_id,
            "CoulombSpace orbital at canonical position {radial_id} has mismatched idx {}",
            orb.idx
        );
        ensure!(
            orb.energy_au.is_finite(),
            "CoulombSpace orbital {radial_id} has non-finite energy {}",
            orb.energy_au
        );
        ensure!(
            orb.kappa != 0 && orb.l == l_from_kappa(orb.kappa),
            "CoulombSpace orbital {radial_id} has inconsistent (kappa={}, l={})",
            orb.kappa,
            orb.l
        );
        ensure!(
            (orb.j - j_from_kappa(orb.kappa)).abs() < 1.0e-9,
            "CoulombSpace orbital {radial_id} has inconsistent (kappa={}, j={})",
            orb.kappa,
            orb.j
        );
    }
    Ok(())
}

/// Unantisymmetrized two-body Coulomb spin-orbital integral `<p q | 1/r_{12} | r s>`
/// reconstructed from reduced multipole integrals `CoulombSpace::x_k` via Wigner-Eckart.
fn eval_coulomb_direct_so(
    cs: &CoulombSpace,
    signed: Option<&SignedRankOneChannel>,
    k_limit: usize,
    op: ActiveSpinOrbital,
    oq: ActiveSpinOrbital,
    or: ActiveSpinOrbital,
    os: ActiveSpinOrbital,
) -> f64 {
    if op.m2 + oq.m2 != or.m2 + os.m2 {
        return 0.0;
    }
    let mu = (oq.m2 - os.m2) / 2;
    let lp = op.l();
    let lq = oq.l();
    let lr = or.l();
    let ls = os.l();
    let k_lo = (mu.unsigned_abs() as usize).max(lp.abs_diff(lr)).max(lq.abs_diff(ls));
    let k_hi = (lp + lr).min(lq + ls).min(k_limit);
    if k_lo > k_hi {
        return 0.0;
    }

    let jp = op.j();
    let jq = oq.j();
    let jr = or.j();
    let js = os.j();
    let mp = 0.5 * (op.m2 as f64);
    let mq = 0.5 * (oq.m2 as f64);
    let mr = 0.5 * (or.m2 as f64);
    let ms = 0.5 * (os.m2 as f64);
    let base_phase = (op.j2() - op.m2) / 2 + (oq.j2() - oq.m2) / 2 - mu;

    let mut acc = 0.0;
    for k in k_lo..=k_hi {
        if !(lp + lr + k).is_multiple_of(2) || !(lq + ls + k).is_multiple_of(2) {
            continue;
        }
        let xk =
            cs.x_k_with_signed(signed, k, op.radial_id, oq.radial_id, or.radial_id, os.radial_id);
        if xk == 0.0 {
            continue;
        }
        let kf = k as f64;
        let w1 = wigner3j(jp, kf, jr, -mp, -(mu as f64), mr);
        if w1 == 0.0 {
            continue;
        }
        let w2 = wigner3j(jq, kf, js, -mq, mu as f64, ms);
        if w2 == 0.0 {
            continue;
        }
        acc += phase_i32(base_phase + k as i32) * w1 * w2 * xk;
    }
    acc
}

fn validate_orbitals(orbitals: &[ActiveSpinOrbital]) -> Result<()> {
    ensure!(!orbitals.is_empty(), "active space must contain at least one spin-orbital");
    ensure!(
        orbitals.len() <= MAX_ACTIVE_ORBITALS,
        "active space has {} spin-orbitals, exceeding maximum {MAX_ACTIVE_ORBITALS}",
        orbitals.len()
    );
    let mut seen = BTreeSet::new();
    for (idx, &orb) in orbitals.iter().enumerate() {
        orb.validate().map_err(|err| anyhow!("invalid spin-orbital at index {idx}: {err}"))?;
        ensure!(
            seen.insert((orb.radial_id, orb.kappa, orb.m2)),
            "duplicate spin-orbital (radial_id={}, kappa={}, m2={}) at index {idx}",
            orb.radial_id,
            orb.kappa,
            orb.m2
        );
    }
    Ok(())
}

fn validate_sector(n_orb: usize, sector: ActiveSector) -> Result<()> {
    ensure!(sector.n_electrons >= 1, "active sector must have at least one electron");
    ensure!(
        sector.n_electrons <= n_orb,
        "active sector electron count {} exceeds {n_orb} spin-orbitals",
        sector.n_electrons
    );
    let expected_m2_parity = (sector.n_electrons & 1) as i32;
    ensure!(
        sector.m2_total.rem_euclid(2) == expected_m2_parity,
        "doubled magnetic projection {} has incompatible parity for {} electrons",
        sector.m2_total,
        sector.n_electrons
    );
    Ok(())
}

fn prefix_m2_bounds(orbitals: &[ActiveSpinOrbital], m2_total: i32) -> Option<(i32, i32)> {
    let min_all: i32 = orbitals.iter().map(|o| o.m2.min(0)).sum();
    let max_all: i32 = orbitals.iter().map(|o| o.m2.max(0)).sum();
    if !(min_all..=max_all).contains(&m2_total) {
        return None;
    }
    let lo = min_all.max(m2_total - max_all);
    let hi = max_all.min(m2_total - min_all);
    Some((lo, hi))
}

fn count_determinants_dp(orbitals: &[ActiveSpinOrbital], sector: ActiveSector) -> usize {
    let Some((m2_lo, m2_hi)) = prefix_m2_bounds(orbitals, sector.m2_total) else {
        return 0;
    };
    let n_elec = sector.n_electrons;
    let span = (m2_hi - m2_lo + 1) as usize;
    let idx = |k, par, m2_off| (k * 2 + par) * span + m2_off;

    let mut dp = vec![0usize; (n_elec + 1) * 2 * span];
    dp[idx(0, 0, (-m2_lo) as usize)] = 1;

    for (i, orb) in orbitals.iter().enumerate() {
        let orb_par = orb.parity().as_bit();
        let k_max = (i + 1).min(n_elec);
        for k in (1..=k_max).rev() {
            for par in 0..2 {
                let prev_par = par ^ orb_par;
                for m2_off in 0..span {
                    let prev_m2 = m2_lo + (m2_off as i32) - orb.m2;
                    if !(m2_lo..=m2_hi).contains(&prev_m2) {
                        continue;
                    }
                    let prev_off = (prev_m2 - m2_lo) as usize;
                    let add = dp[idx(k - 1, prev_par, prev_off)];
                    if add > 0 {
                        let dst = idx(k, par, m2_off);
                        dp[dst] = dp[dst].saturating_add(add);
                    }
                }
            }
        }
    }

    let target_off = (sector.m2_total - m2_lo) as usize;
    dp[idx(n_elec, sector.parity.as_bit(), target_off)]
}

fn enumerate_determinants_dp(
    orbitals: &[ActiveSpinOrbital],
    sector: ActiveSector,
    exact_count: usize,
) -> Vec<u64> {
    let (m2_lo, m2_hi) = prefix_m2_bounds(orbitals, sector.m2_total)
        .expect("validated nonzero determinant sector must have valid m2 bounds");
    let n_orb = orbitals.len();
    let n_elec = sector.n_electrons;
    let span = (m2_hi - m2_lo + 1) as usize;
    let layer_size = (n_elec + 1) * 2 * span;
    let cell = |k, par, m2_off| (k * 2 + par) * span + m2_off;

    let mut reach = vec![false; n_orb * layer_size];
    reach[cell(0, 0, (-m2_lo) as usize)] = true;
    for i in 0..n_orb - 1 {
        let orb = orbitals[i];
        let orb_par = orb.parity().as_bit();
        let src_base = i * layer_size;
        let dst_base = (i + 1) * layer_size;
        let k_max = (i + 1).min(n_elec);
        reach.copy_within(src_base..(src_base + layer_size), dst_base);
        for k in 1..=k_max {
            for par in 0..2 {
                let prev_par = par ^ orb_par;
                for m2_off in 0..span {
                    let prev_m2 = m2_lo + (m2_off as i32) - orb.m2;
                    if !(m2_lo..=m2_hi).contains(&prev_m2) {
                        continue;
                    }
                    let prev_off = (prev_m2 - m2_lo) as usize;
                    if reach[src_base + cell(k - 1, prev_par, prev_off)] {
                        reach[dst_base + cell(k, par, m2_off)] = true;
                    }
                }
            }
        }
    }

    struct EnumCtx<'a> {
        orbitals: &'a [ActiveSpinOrbital],
        reach: &'a [bool],
        layer_size: usize,
        span: usize,
        m2_lo: i32,
        m2_hi: i32,
        out: Vec<u64>,
    }

    impl EnumCtx<'_> {
        #[inline]
        fn can_reach(&self, prefix_len: usize, k: usize, par: usize, m2: i32) -> bool {
            if !(self.m2_lo..=self.m2_hi).contains(&m2) {
                return false;
            }
            let m2_off = (m2 - self.m2_lo) as usize;
            self.reach[prefix_len * self.layer_size + (k * 2 + par) * self.span + m2_off]
        }

        fn dfs(&mut self, len: usize, rem_k: usize, rem_par: usize, rem_m2: i32, mask: u64) {
            if len == 0 {
                debug_assert!(rem_k == 0 && rem_par == 0 && rem_m2 == 0);
                self.out.push(mask);
                return;
            }
            let orb_idx = len - 1;
            if self.can_reach(orb_idx, rem_k, rem_par, rem_m2) {
                self.dfs(orb_idx, rem_k, rem_par, rem_m2, mask);
            }
            if rem_k > 0 {
                let orb = self.orbitals[orb_idx];
                let next_par = rem_par ^ orb.parity().as_bit();
                let next_m2 = rem_m2 - orb.m2;
                if self.can_reach(orb_idx, rem_k - 1, next_par, next_m2) {
                    self.dfs(orb_idx, rem_k - 1, next_par, next_m2, mask | (1u64 << orb_idx));
                }
            }
        }
    }

    let mut ctx = EnumCtx {
        orbitals,
        reach: &reach,
        layer_size,
        span,
        m2_lo,
        m2_hi,
        out: Vec::with_capacity(exact_count),
    };
    ctx.dfs(n_orb, n_elec, sector.parity.as_bit(), sector.m2_total, 0);
    debug_assert_eq!(ctx.out.len(), exact_count);
    debug_assert!(ctx.out.windows(2).all(|w| w[0] < w[1]));
    ctx.out
}

#[cfg(test)]
#[path = "../unit_tests/dcb/active_ci.rs"]
mod tests;
