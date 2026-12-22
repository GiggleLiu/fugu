//! Finite-nuclear-mass recoil and opt-in signed nonrelativistic Specific Mass Shift (SMS) finite-field operator
//! `H_SMS(lambda) = lambda * sum_{i < j} p_i . p_j` (`p = -i nabla`) on four-component DKB spinors.
//!
//! Design invariants:
//! - Preserves the sign of `lambda` (including `lambda < 0` for finite-field derivatives) by
//!   keeping `lambda` as an explicit signed scalar rather than absorbing `sqrt(lambda)` into
//!   positive-definite `CoulombSpace::b_tensors`.
//! - Provides consistent one-body closed-shell DF exchange (`build_closed_shell_sms_exchange`,
//!   `nonrel_sms_exchange_matrix`) and two-body rank-one signed matrix elements (`NonrelSmsOperator`,
//!   `SignedRankOneChannel`).
//! - Separates nonrelativistic `p_i . p_j` from the relativistic Shabaev recoil residual
//!   (`breit::sigma_sms_relativistic_residual_matrix`) so there is no double counting with
//!   `breit::sigma_sms_matrix`.

use colmat::Mat;

use crate::angular::{ck_j, phase_i32, wigner3j, wigner6j};
use crate::constants::C_AU;
use crate::dcb::all_order::CoulombSpace;
use crate::dcb::breit::{
    reduced_nabla_matrix_element, reduced_nabla_slices, reduced_shabaev_d_slices,
    sigma_sms_relativistic_residual_matrix, RecoilSpinor,
};
use crate::dcb::bspline::{
    j_from_kappa, l_bar_from_kappa, l_from_kappa, BSplineGrid, DiracSpinor, DkbChannelBasis,
};
use crate::dcb::dirac_fock::DiracFockAtom;

/// Finite-nuclear-mass recoil included in the no-pair Hamiltonian.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize,
)]
pub enum RecoilMode {
    #[default]
    None,
    Nonrelativistic,
    RelativisticShabaev,
}

/// One-body normal mass shift in a DKB channel, with the Shabaev term symmetrized
/// in the radial quadrature. The derivative Gram matrix is the weak form of p².
pub fn build_nms_channel_matrix(
    grid: &BSplineGrid,
    basis: &DkbChannelBasis,
    z: u32,
    m_nuc_me: f64,
    mode: RecoilMode,
) -> Mat<f64> {
    if m_nuc_me <= 0.0 {
        return Mat::zeros(basis.n_dim, basis.n_dim);
    }
    build_nms_channel_matrix_with_lambda(grid, basis, z, 1.0 / m_nuc_me, mode)
}

/// Signed-coupling variant of [`build_nms_channel_matrix`] with `lambda = 1 / M_nuc_me`
/// (supports negative `lambda` for central finite-field mass-shift derivatives).
pub fn build_nms_channel_matrix_with_lambda(
    grid: &BSplineGrid,
    basis: &DkbChannelBasis,
    z: u32,
    lambda: f64,
    mode: RecoilMode,
) -> Mat<f64> {
    let n = basis.n_dim;
    let mut out = Mat::zeros(n, n);
    if mode == RecoilMode::None || lambda == 0.0 {
        return out;
    }
    let pref = 0.5 * lambda;
    let rel = mode == RecoilMode::RelativisticShabaev;
    let alpha_z = z as f64 / C_AU;
    let kappa = basis.kappa as f64;
    for (span, cols) in basis.span_active_cols.iter().enumerate() {
        let start = span * grid.n_gauss;
        for (pos, &i) in cols.iter().enumerate() {
            for &j in &cols[pos..] {
                let mut sum = 0.0;
                for q in start..start + grid.n_gauss {
                    let dpi = basis.dp_plus_col[i][q];
                    let dqi = basis.dq_minus_col[i][q];
                    let dpj = basis.dp_plus_col[j][q];
                    let dqj = basis.dq_minus_col[j][q];
                    let mut integrand = dpi * dpj + dqi * dqj;
                    if rel {
                        let inv_r = 1.0 / grid.r[q];
                        let pi = basis.p_col[i][q];
                        let qi = basis.q_col[i][q];
                        let pj = basis.p_col[j][q];
                        let qj = basis.q_col[j][q];
                        let tij = -pi * (2.0 * dqj + (kappa - 1.0) * inv_r * qj)
                            + qi * (2.0 * dpj - (kappa + 1.0) * inv_r * pj);
                        let tji = -pj * (2.0 * dqi + (kappa - 1.0) * inv_r * qi)
                            + qj * (2.0 * dpi - (kappa + 1.0) * inv_r * pi);
                        integrand -= 0.5 * alpha_z * inv_r * (tij + tji);
                    }
                    sum += grid.w[q] * integrand;
                }
                out[(i, j)] += pref * sum;
            }
        }
    }
    for i in 0..n {
        for j in i + 1..n {
            out[(j, i)] = out[(i, j)];
        }
    }
    out
}

/// Closed-shell specific mass shift exchange in a DKB channel. Rank-one odd
/// parity makes the direct contraction vanish.
pub fn build_closed_shell_recoil_exchange(
    grid: &BSplineGrid,
    basis: &DkbChannelBasis,
    core_orbitals: &[DiracSpinor],
    z: u32,
    m_nuc_me: f64,
    mode: RecoilMode,
) -> Mat<f64> {
    if m_nuc_me <= 0.0 {
        return Mat::zeros(basis.n_dim, basis.n_dim);
    }
    build_closed_shell_recoil_exchange_with_lambda(
        grid,
        basis,
        core_orbitals,
        z,
        1.0 / m_nuc_me,
        mode,
    )
}

/// Signed-coupling variant of [`build_closed_shell_recoil_exchange`] with `lambda = 1 / M_nuc_me`
/// (supports negative `lambda` for central finite-field mass-shift derivatives).
pub fn build_closed_shell_recoil_exchange_with_lambda(
    grid: &BSplineGrid,
    basis: &DkbChannelBasis,
    core_orbitals: &[DiracSpinor],
    z: u32,
    lambda: f64,
    mode: RecoilMode,
) -> Mat<f64> {
    if mode == RecoilMode::None || lambda == 0.0 || core_orbitals.is_empty() {
        return Mat::zeros(basis.n_dim, basis.n_dim);
    }
    if mode == RecoilMode::Nonrelativistic {
        return build_closed_shell_sms_exchange(grid, basis, core_orbitals, lambda);
    }
    recoil_exchange(grid, basis, core_orbitals, lambda, Some(z))
}

/// Opt-in signed rank-one two-body channel in the `CoulombSpace::x_k` convention:
///   `X_1(a b; c d) = sum_t coupling_t * reduced_t[a, c] * reduced_t[b, d]`
///   `Y_1(a b; c d) = -X_1(a b; c d)`
///
/// Storing each `coupling_t` as an explicit signed scalar keeps negative couplings intact,
/// respects anti-Hermitian factors (`<c || u || a> = -(-1)^{j_a - j_c} <a || u || c>`), supports
/// multi-term relativistic Shabaev recoil without touching `CoulombSpace::b_tensors`, and leaves
/// bare Coulomb integrals unchanged when empty or all couplings are zero.
#[derive(Debug, Clone)]
pub struct SignedRankOneChannel {
    /// Signed coupling scalar of the primary term (`0.0` disables the primary term).
    pub coupling: f64,
    /// Number of orbitals `n_orb` matching `CoulombSpace::n_orb()`.
    pub(super) n_orb: usize,
    /// Flat `n_orb * n_orb` reduced rank-1 matrix elements `u[a * n_orb + c]` of the primary term.
    reduced: std::sync::Arc<[f64]>,
    /// Optional additional signed rank-1 terms (e.g. relativistic Shabaev `D/2` subtraction).
    extra: Vec<(f64, std::sync::Arc<[f64]>)>,
}

impl SignedRankOneChannel {
    /// Construct a single-term signed rank-one channel from a flat `n_orb * n_orb` table.
    pub fn new(coupling: f64, n_orb: usize, reduced: Vec<f64>) -> Self {
        assert_eq!(reduced.len(), n_orb * n_orb, "reduced table length must be n_orb * n_orb");
        Self { coupling, n_orb, reduced: reduced.into(), extra: Vec::new() }
    }

    /// Construct a multi-term signed rank-one channel (must contain at least one term).
    pub fn from_terms(n_orb: usize, mut terms: Vec<(f64, Vec<f64>)>) -> Self {
        assert!(!terms.is_empty(), "SignedRankOneChannel::from_terms requires at least one term");
        for (_, u) in &terms {
            assert_eq!(u.len(), n_orb * n_orb, "reduced table length must be n_orb * n_orb");
        }
        let (coupling, first) = terms.remove(0);
        let extra = terms.into_iter().map(|(c, u)| (c, u.into())).collect();
        Self { coupling, n_orb, reduced: first.into(), extra }
    }

    /// Iterate over every `(coupling_t, reduced_t)` term in this channel.
    #[inline]
    pub fn terms(&self) -> impl Iterator<Item = (f64, &[f64])> {
        std::iter::once((self.coupling, &*self.reduced))
            .chain(self.extra.iter().map(|(c, u)| (*c, &**u)))
    }

    /// Return a copy of this channel with all term couplings scaled by `new_coupling / self.coupling`,
    /// or replacing the primary term coupling directly for single-term channels.
    pub fn with_coupling(&self, coupling: f64) -> Self {
        if self.extra.is_empty() {
            return Self {
                coupling,
                n_orb: self.n_orb,
                reduced: self.reduced.clone(),
                extra: Vec::new(),
            };
        }
        assert!(self.coupling != 0.0, "cannot rescale multi-term channel with zero base coupling");
        let scale = coupling / self.coupling;
        Self {
            coupling,
            n_orb: self.n_orb,
            reduced: self.reduced.clone(),
            extra: self.extra.iter().map(|(c, u)| (c * scale, u.clone())).collect(),
        }
    }

    /// True iff every signed coupling in this channel is identically zero.
    #[inline]
    pub fn is_zero(&self) -> bool {
        self.coupling == 0.0 && self.extra.iter().all(|(c, _)| *c == 0.0)
    }

    /// Stored reduced rank-one matrix element `u(a, c)` of the primary term.
    #[inline]
    pub fn reduced_me(&self, a: usize, c: usize) -> f64 {
        self.reduced[a * self.n_orb + c]
    }

    /// Reduced multipole integral `X_k(a b; c d)` in the `CoulombSpace::x_k` convention
    /// (nonzero only for `k == 1` and non-zero coupling).
    #[inline]
    pub fn x_k(&self, k: usize, a: usize, b: usize, c: usize, d: usize) -> f64 {
        if k != 1 || self.is_zero() {
            return 0.0;
        }
        let n = self.n_orb;
        let ac = a * n + c;
        let bd = b * n + d;
        self.terms().map(|(coup, u)| coup * u[ac] * u[bd]).sum()
    }

    /// Reduced multipole integral `Y_1(a b; c d) = (-1)^1 X_1(a b; c d)` in the `GauntSpace` /
    /// `jj`-coupled convention.
    #[inline]
    pub fn y_1(&self, a: usize, b: usize, c: usize, d: usize) -> f64 {
        -self.x_k(1, a, b, c, d)
    }
}

/// Build the exact signed two-body rank-one recoil channel matching `CoulombSpace`'s
/// `RecoilMode::Nonrelativistic` or `RecoilMode::RelativisticShabaev` convention:
///   - `Nonrelativistic`: `X_1 = +lambda * p_{ac} p_{bd}`
///   - `RelativisticShabaev`: `X_1 = +lambda * (p - D/2)_{ac}(p - D/2)_{bd} - lambda * (D/2)_{ac}(D/2)_{bd}`
pub fn build_signed_recoil_channel(
    df: &DiracFockAtom,
    cs: &CoulombSpace,
    mode: RecoilMode,
    lambda: f64,
) -> Option<SignedRankOneChannel> {
    if mode == RecoilMode::None || lambda == 0.0 {
        return None;
    }
    let n_orb = cs.orbs.len();
    let mut spinors = Vec::with_capacity(n_orb);
    for o in &cs.orbs {
        let spinor = if o.is_core {
            df.core_orbitals.iter().find(|c| c.n == o.n && c.kappa == o.kappa)?
        } else {
            df.spectrum.get(&o.kappa)?.iter().find(|s| s.n == o.n)?
        };
        if spinor.p != o.p || spinor.q != o.q {
            return None;
        }
        spinors.push(spinor);
    }
    let rel = mode == RecoilMode::RelativisticShabaev;
    let mut u_neg = vec![0.0_f64; n_orb * n_orb];
    let mut u_pos = if rel { vec![0.0_f64; n_orb * n_orb] } else { Vec::new() };
    for a in 0..n_orb {
        let oa = &cs.orbs[a];
        let sa: RecoilSpinor<'_> = spinors[a].into();
        for c in (a + 1)..n_orb {
            let oc = &cs.orbs[c];
            if (oa.l + oc.l).is_multiple_of(2)
                || (oa.j - oc.j).abs() > 1.0 + 1e-9
                || oa.j + oc.j < 1.0 - 1e-9
            {
                continue;
            }
            let sc: RecoilSpinor<'_> = spinors[c].into();
            let ph = crate::angular::phase_f(oa.j - oc.j);
            let p = 0.5
                * (reduced_nabla_slices(&df.grid, sa, sc)
                    - ph * reduced_nabla_slices(&df.grid, sc, sa));
            let half_d = if rel {
                0.25 * (reduced_shabaev_d_slices(&df.grid, df.cfg.z, sa, sc)
                    - ph * reduced_shabaev_d_slices(&df.grid, df.cfg.z, sc, sa))
            } else {
                0.0
            };
            let neg = p - half_d;
            u_neg[a * n_orb + c] = neg;
            u_neg[c * n_orb + a] = -ph * neg;
            if rel {
                u_pos[a * n_orb + c] = half_d;
                u_pos[c * n_orb + a] = -ph * half_d;
            }
        }
    }
    let mut terms = vec![(lambda, u_neg)];
    if rel {
        terms.push((-lambda, u_pos));
    }
    Some(SignedRankOneChannel::from_terms(n_orb, terms))
}

/// One-body closed-shell SMS exchange selection preventing double counting between the signed
/// nonrelativistic operator `lambda * sum_{i < j} p_i . p_j` and [`crate::dcb::breit::sigma_sms_matrix`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SmsExchangeContribution {
    /// Disabled (exact zero matrix).
    None,
    /// Pure signed nonrelativistic SMS exchange `-(lambda / (2 j_v + 1)) sum_c p_{wc} p_{vc}`.
    Nonrelativistic { lambda: f64 },
    /// Signed nonrelativistic SMS exchange at `lambda` plus ONLY the relativistic Shabaev recoil
    /// residual `+(1 / (2 M_nuc (2 j_v + 1))) sum_c (d_{wc} p_{vc} + p_{wc} d_{vc})`, never
    /// double-counting the nonrelativistic `p_{wc} p_{vc}` term inside `sigma_sms_matrix`.
    NonrelativisticPlusRelativisticResidual { lambda: f64, mass_number_amu: f64 },
}

/// Assemble the exact closed-shell nonrelativistic SMS exchange Fock matrix `F_SMS(lambda)` in the
/// DKB basis of channel `basis`:
///   `(F_SMS(lambda))_{i j} = -(lambda / (2 j_v + 1)) sum_{c in core} <u_i || nabla || c> <u_j || nabla || c>`.
///
/// Closed-shell direct SMS vanishes identically by parity. Returns an exact zero matrix when
/// `lambda == 0.0` or `core_orbitals.is_empty()` (one-electron limit).
pub fn build_closed_shell_sms_exchange(
    grid: &BSplineGrid,
    basis: &DkbChannelBasis,
    core_orbitals: &[DiracSpinor],
    lambda: f64,
) -> Mat<f64> {
    recoil_exchange(grid, basis, core_orbitals, lambda, None)
}

fn recoil_exchange(
    grid: &BSplineGrid,
    basis: &DkbChannelBasis,
    core_orbitals: &[DiracSpinor],
    lambda: f64,
    z_rel: Option<u32>,
) -> Mat<f64> {
    let n = basis.n_dim;
    let mut out = Mat::zeros(n, n);
    if lambda == 0.0 {
        return out;
    }
    let pref = -lambda / (2.0 * basis.j + 1.0);
    for core in core_orbitals {
        if ck_j(basis.l, basis.j, core.l, core.j, 1).abs() < 1.0e-15 {
            continue;
        }
        let (p, d): (Vec<_>, Vec<_>) = (0..n)
            .map(|col| {
                let a = RecoilSpinor {
                    l: basis.l,
                    j: basis.j,
                    kappa: basis.kappa,
                    p: &basis.p_col[col],
                    q: &basis.q_col[col],
                    dp_plus: &basis.dp_plus_col[col],
                    dq_minus: &basis.dq_minus_col[col],
                };
                let b = core.into();
                (
                    reduced_nabla_slices(grid, a, b),
                    z_rel.map_or(0.0, |z| reduced_shabaev_d_slices(grid, z, a, b)),
                )
            })
            .unzip();
        for i in 0..n {
            for j in i..n {
                let val = pref * (p[i] * p[j] - 0.5 * (d[i] * p[j] + p[i] * d[j]));
                out[(i, j)] += val;
                if j != i {
                    out[(j, i)] += val;
                }
            }
        }
    }
    out
}

/// Exact signed nonrelativistic SMS exchange matrix on the lowest `n_br` virtual spinors in
/// channel `kappa` of `df`:
///   `(F_SMS(lambda))_{wv} = -(lambda / (2 j_v + 1)) sum_{c in core} <w || nabla || c> <v || nabla || c>`.
///
/// Returns an exact zero matrix when `n_br == 0`, `lambda == 0.0`, or `df.core_orbitals.is_empty()`.
pub fn nonrel_sms_exchange_matrix(
    df: &DiracFockAtom,
    kappa: i32,
    n_br: usize,
    lambda: f64,
) -> Mat<f64> {
    let mut out = Mat::<f64>::zeros(n_br, n_br);
    if n_br == 0 || lambda == 0.0 || df.core_orbitals.is_empty() {
        return out;
    }
    let Some(spec) = df.spectrum.get(&kappa) else {
        return out;
    };
    let n_occ = *df.n_core_by_kappa.get(&kappa).unwrap_or(&0);
    let n_eff = n_br.min(spec.len().saturating_sub(n_occ));
    if n_eff == 0 {
        return out;
    }
    let jv = j_from_kappa(kappa);
    let lv = l_from_kappa(kappa);
    let lba = l_bar_from_kappa(kappa);
    let pref = -lambda / (2.0 * jv + 1.0);
    let virts = &spec[n_occ..n_occ + n_eff];

    for c_orb in &df.core_orbitals {
        let c_up = ck_j(lv, jv, c_orb.l, c_orb.j, 1);
        let c_lo = ck_j(lba, jv, l_bar_from_kappa(c_orb.kappa), c_orb.j, 1);
        if c_up.abs() < 1.0e-15 && c_lo.abs() < 1.0e-15 {
            continue;
        }
        let mut p_vec = vec![0.0_f64; n_eff];
        for i in 0..n_eff {
            p_vec[i] = reduced_nabla_matrix_element(&df.grid, &virts[i], c_orb);
        }
        for i in 0..n_eff {
            let pi = pref * p_vec[i];
            for j in i..n_eff {
                let val = pi * p_vec[j];
                out[(i, j)] += val;
                if j != i {
                    out[(j, i)] += val;
                }
            }
        }
    }
    out
}

/// Evaluate a channel's one-body SMS exchange matrix under [`SmsExchangeContribution`], ensuring
/// nonrelativistic `p_i . p_j` exchange is never double-counted with `breit::sigma_sms_matrix`.
pub fn sms_exchange_channel_matrix(
    df: &DiracFockAtom,
    kappa: i32,
    n_br: usize,
    mode: SmsExchangeContribution,
) -> Mat<f64> {
    match mode {
        SmsExchangeContribution::None => Mat::<f64>::zeros(n_br, n_br),
        SmsExchangeContribution::Nonrelativistic { lambda } => {
            nonrel_sms_exchange_matrix(df, kappa, n_br, lambda)
        }
        SmsExchangeContribution::NonrelativisticPlusRelativisticResidual {
            lambda,
            mass_number_amu,
        } => {
            let mut mat = nonrel_sms_exchange_matrix(df, kappa, n_br, lambda);
            mat += sigma_sms_relativistic_residual_matrix(df, kappa, n_br, mass_number_amu);
            mat
        }
    }
}

/// Signed nonrelativistic specific mass shift operator `lambda * sum_{i < j} p_i . p_j`
/// on a finite Dirac spinor space.
#[derive(Debug, Clone)]
pub struct NonrelSmsOperator {
    orbs_j: Vec<f64>,
    orbs_kappa: Vec<i32>,
    orbs_is_core: Vec<bool>,
    channel: SignedRankOneChannel,
}

impl NonrelSmsOperator {
    /// Build `lambda * sum_{i < j} p_i . p_j` on an explicit spinor list, enforcing exact discrete
    /// anti-Hermiticity `<c || nabla || a> = -(-1)^{j_a - j_c} <a || nabla || c>` via symmetric
    /// pair averaging so two-body matrix elements are Hermitian to machine precision.
    pub fn from_spinors(
        grid: &BSplineGrid,
        spinors: &[&DiracSpinor],
        is_core: &[bool],
        lambda: f64,
    ) -> Self {
        let n = spinors.len();
        assert_eq!(is_core.len(), n, "is_core length must match spinors length");
        let orbs_j: Vec<f64> = spinors.iter().map(|s| s.j).collect();
        let orbs_kappa: Vec<i32> = spinors.iter().map(|s| s.kappa).collect();
        let mut reduced = vec![0.0_f64; n * n];

        for a in 0..n {
            let ja2 = (2.0 * orbs_j[a]).round() as i32;
            for c in (a + 1)..n {
                let fwd = reduced_nabla_matrix_element(grid, spinors[a], spinors[c]);
                let rev = reduced_nabla_matrix_element(grid, spinors[c], spinors[a]);
                if fwd == 0.0 && rev == 0.0 {
                    continue;
                }
                let jc2 = (2.0 * orbs_j[c]).round() as i32;
                let ph = phase_i32((ja2 - jc2) / 2);
                let val = 0.5 * (fwd - ph * rev);
                reduced[a * n + c] = val;
                reduced[c * n + a] = -ph * val;
            }
        }

        Self {
            orbs_j,
            orbs_kappa,
            orbs_is_core: is_core.to_vec(),
            channel: SignedRankOneChannel::new(lambda, n, reduced),
        }
    }

    /// Build `lambda * sum_{i < j} p_i . p_j` aligned with every canonical orbital in `cs`.
    ///
    /// Returns `None` if any `ActiveOrb` in `cs` cannot be matched to a canonical spinor in `df`.
    pub fn from_coulomb_space(df: &DiracFockAtom, cs: &CoulombSpace, lambda: f64) -> Option<Self> {
        let mut spinors = Vec::with_capacity(cs.orbs.len());
        let mut is_core = Vec::with_capacity(cs.orbs.len());
        for o in &cs.orbs {
            let spinor = if o.is_core {
                df.core_orbitals.iter().find(|c| c.n == o.n && c.kappa == o.kappa)?
            } else {
                df.spectrum.get(&o.kappa)?.iter().find(|s| s.n == o.n)?
            };
            // A canonical label alone cannot identify a radial function.
            // Mixing grids or using rotated virtuals would corrupt the derivative.
            if spinor.p != o.p || spinor.q != o.q {
                return None;
            }
            spinors.push(spinor);
            is_core.push(o.is_core);
        }
        Some(Self::from_spinors(&df.grid, &spinors, &is_core, lambda))
    }

    /// Return a copy of this operator with a new signed coupling `lambda`.
    pub fn with_lambda(&self, lambda: f64) -> Self {
        Self {
            orbs_j: self.orbs_j.clone(),
            orbs_kappa: self.orbs_kappa.clone(),
            orbs_is_core: self.orbs_is_core.clone(),
            channel: self.channel.with_coupling(lambda),
        }
    }

    /// Current signed finite-field coupling `lambda`.
    #[inline]
    pub fn lambda(&self) -> f64 {
        self.channel.coupling
    }

    /// Number of orbitals in this operator space.
    #[inline]
    pub fn n_orb(&self) -> usize {
        self.channel.n_orb
    }

    /// Borrow the underlying signed rank-one channel for opt-in `CoulombSpace` evaluation.
    #[inline]
    pub fn channel(&self) -> &SignedRankOneChannel {
        &self.channel
    }

    /// Reduced gradient matrix element `<a || nabla || c>`.
    #[inline]
    pub fn nabla_reduced(&self, a: usize, c: usize) -> f64 {
        self.channel.reduced_me(a, c)
    }

    /// Reduced multipole SMS integral `X_k^{SMS}(a b; c d)` in the `CoulombSpace::x_k` convention
    /// (`+lambda * <a || nabla || c> * <b || nabla || d>` for `k == 1`, `0.0` otherwise).
    #[inline]
    pub fn x_k(&self, k: usize, a: usize, b: usize, c: usize, d: usize) -> f64 {
        self.channel.x_k(k, a, b, c, d)
    }

    /// Reduced multipole SMS integral `Y_1^{SMS}(a b; c d) = -lambda * <a || nabla || c> * <b || nabla || d>`.
    #[inline]
    pub fn y_1(&self, a: usize, b: usize, c: usize, d: usize) -> f64 {
        self.channel.y_1(a, b, c, d)
    }

    /// Exact antisymmetrized reduced multipole SMS integral matching `CoulombSpace::x_tilde_k`:
    /// `X_tilde_k^{SMS}(a b; c d) = X_k^{SMS}(a b; c d) + (2k + 1) {j_a j_c k; j_b j_d 1} X_1^{SMS}(a b; d c)`.
    pub fn x_tilde_k(&self, k: usize, a: usize, b: usize, c: usize, d: usize) -> f64 {
        if self.channel.is_zero() {
            return 0.0;
        }
        let mut val = self.x_k(k, a, b, c, d);
        let x1_ex = self.x_k(1, a, b, d, c);
        if x1_ex != 0.0 {
            let w6 = wigner6j(
                self.orbs_j[a],
                self.orbs_j[c],
                k as f64,
                self.orbs_j[b],
                self.orbs_j[d],
                1.0,
            );
            if w6 != 0.0 {
                val += ((2 * k + 1) as f64) * w6 * x1_ex;
            }
        }
        val
    }

    /// Exact unantisymmetrized magnetic-substate matrix element
    /// `<a m_a, b m_b | lambda * p_1 . p_2 | c m_c, d m_d>` where `m_2 = 2 * m` is an odd integer.
    #[allow(clippy::too_many_arguments)]
    pub fn substate_integral(
        &self,
        a: usize,
        ma2: i32,
        b: usize,
        mb2: i32,
        c: usize,
        mc2: i32,
        d: usize,
        md2: i32,
    ) -> f64 {
        if self.channel.is_zero() || ma2 + mb2 != mc2 + md2 || (mb2 - md2) % 2 != 0 {
            return 0.0;
        }
        let x1 = self.x_k(1, a, b, c, d);
        if x1 == 0.0 {
            return 0.0;
        }
        let mu = (mb2 - md2) / 2;
        if mu.unsigned_abs() > 1 {
            return 0.0;
        }
        let ja = self.orbs_j[a];
        let jb = self.orbs_j[b];
        let jc = self.orbs_j[c];
        let jd = self.orbs_j[d];
        let w1 = wigner3j(ja, 1.0, jc, -0.5 * (ma2 as f64), -(mu as f64), 0.5 * (mc2 as f64));
        if w1 == 0.0 {
            return 0.0;
        }
        let w2 = wigner3j(jb, 1.0, jd, -0.5 * (mb2 as f64), mu as f64, 0.5 * (md2 as f64));
        if w2 == 0.0 {
            return 0.0;
        }
        let ja2 = (2.0 * ja).round() as i32;
        let jb2 = (2.0 * jb).round() as i32;
        let ph = phase_i32((ja2 - ma2) / 2 + (jb2 - mb2) / 2 + 1 - mu);
        ph * w1 * w2 * x1
    }

    /// Exact antisymmetrized magnetic-substate matrix element
    /// `<a m_a, b m_b || lambda * p_1 . p_2 || c m_c, d m_d>`.
    #[allow(clippy::too_many_arguments)]
    pub fn substate_antisym_integral(
        &self,
        a: usize,
        ma2: i32,
        b: usize,
        mb2: i32,
        c: usize,
        mc2: i32,
        d: usize,
        md2: i32,
    ) -> f64 {
        self.substate_integral(a, ma2, b, mb2, c, mc2, d, md2)
            - self.substate_integral(a, ma2, b, mb2, d, md2, c, mc2)
    }

    /// Exact unantisymmetrized `jj`-coupled two-electron SMS matrix element
    /// `<(a b) J | lambda * p_1 . p_2 | (c d) J>`.
    pub fn jj_dir_matrix_element(
        &self,
        j_tot: usize,
        a: usize,
        b: usize,
        c: usize,
        d: usize,
    ) -> f64 {
        if self.channel.is_zero() {
            return 0.0;
        }
        let y1 = self.y_1(a, b, c, d);
        if y1 == 0.0 {
            return 0.0;
        }
        let ja = self.orbs_j[a];
        let jb = self.orbs_j[b];
        let jc = self.orbs_j[c];
        let jd = self.orbs_j[d];
        let w6 = wigner6j(ja, jb, j_tot as f64, jd, jc, 1.0);
        if w6 == 0.0 {
            return 0.0;
        }
        let jb2 = (2.0 * jb).round() as i32;
        let jc2 = (2.0 * jc).round() as i32;
        let ph = phase_i32((jb2 + jc2) / 2 + j_tot as i32);
        ph * w6 * y1
    }

    /// Exact normalized antisymmetrized `jj`-coupled two-electron SMS matrix element
    /// `<(a b) J|_A lambda * p_1 . p_2 |(c d) J>_A`.
    pub fn jj_antisym_matrix_element(
        &self,
        j_tot: usize,
        a: usize,
        b: usize,
        c: usize,
        d: usize,
    ) -> f64 {
        if self.channel.is_zero() {
            return 0.0;
        }
        let norm_ab = if a == b { std::f64::consts::FRAC_1_SQRT_2 } else { 1.0 };
        let norm_cd = if c == d { std::f64::consts::FRAC_1_SQRT_2 } else { 1.0 };
        let v1 = self.jj_dir_matrix_element(j_tot, a, b, c, d);
        let jc2 = (2.0 * self.orbs_j[c]).round() as i32;
        let jd2 = (2.0 * self.orbs_j[d]).round() as i32;
        let ex_sign = -phase_i32((jc2 + jd2) / 2 - j_tot as i32);
        let v2 = self.jj_dir_matrix_element(j_tot, a, b, d, c);
        norm_ab * norm_cd * (v1 + ex_sign * v2)
    }

    /// Closed-shell one-body DF exchange matrix element `(F_SMS(lambda))_{w v}` over the core
    /// orbitals flagged by `is_core`. Returns `0.0` for `lambda == 0.0`, `kappa_w != kappa_v`, or
    /// an empty core.
    pub fn closed_shell_exchange_me(&self, w: usize, v: usize) -> f64 {
        if self.channel.is_zero() || self.orbs_kappa[w] != self.orbs_kappa[v] {
            return 0.0;
        }
        let mut sum = 0.0;
        for (c, &core) in self.orbs_is_core.iter().enumerate() {
            if core {
                sum += self.nabla_reduced(w, c) * self.nabla_reduced(v, c);
            }
        }
        if sum == 0.0 {
            return 0.0;
        }
        -(self.channel.coupling / (2.0 * self.orbs_j[v] + 1.0)) * sum
    }
}

/// Exact small-space second-order two-body valence self-energy matrix
/// `Sigma^{(2)}_{wv}(V_Coul + V_signed; E)` on orbitals `orb_ids` (all sharing a single Dirac
/// `kappa`) using [`CoulombSpace::x_k_with_signed`] and [`CoulombSpace::x_tilde_k_with_signed`].
///
/// Includes all four Goldstone topologies (`2p1h` direct/exchange + `1p2h` direct/exchange) and
/// returns an exact zero matrix when `orb_ids` or `cs.core_indices` is empty.
pub fn sigma_mbpt2_with_signed_matrix(
    cs: &CoulombSpace,
    signed: Option<&SignedRankOneChannel>,
    orb_ids: &[usize],
    energy_au: f64,
) -> Mat<f64> {
    let mut out = Mat::<f64>::zeros(orb_ids.len(), orb_ids.len());
    let mut x = vec![0.0; orb_ids.len()];
    let mut xt = vec![0.0; orb_ids.len()];
    for_each_mbpt2_term(cs, orb_ids, energy_au, |k, a, m, n, weight| {
        for (i, &v) in orb_ids.iter().enumerate() {
            x[i] = cs.x_k_with_signed(signed, k, v, a, m, n);
            xt[i] = cs.x_tilde_k_with_signed(signed, k, v, a, m, n);
        }
        for (i, &direct) in x.iter().enumerate() {
            for (j, &anti) in xt.iter().enumerate() {
                out[(i, j)] += weight * direct * anti;
            }
        }
    });
    out
}

/// Cancellation-free differential second-order two-body SMS self-energy matrix
/// `Delta Sigma^{(2)}_{wv}(lambda; E) = Sigma^{(2)}_{wv}(V_Coul + lambda p_1 . p_2; E) - Sigma^{(2)}_{wv}(V_Coul; E)`
/// on orbitals `orb_ids` (all sharing a single Dirac `kappa`).
///
/// Evaluates `C * S_tilde + S * C_tilde + S * S_tilde` directly so the sign of `lambda` survives
/// for arbitrarily small or negative `lambda`, and returns exact zero for `lambda == 0.0` or an
/// empty core.
pub fn sigma_sms_mbpt2_delta_matrix(
    cs: &CoulombSpace,
    sms: &NonrelSmsOperator,
    orb_ids: &[usize],
    energy_au: f64,
) -> Mat<f64> {
    let mut out = Mat::<f64>::zeros(orb_ids.len(), orb_ids.len());
    if sms.channel().is_zero() {
        return out;
    }
    assert_eq!(sms.n_orb(), cs.n_orb(), "SMS operator size must match CoulombSpace");
    let mut terms = vec![(0.0, 0.0, 0.0, 0.0); orb_ids.len()];
    for_each_mbpt2_term(cs, orb_ids, energy_au, |k, a, m, n, weight| {
        for (i, &v) in orb_ids.iter().enumerate() {
            terms[i] = (
                cs.x_k(k, v, a, m, n),
                sms.x_k(k, v, a, m, n),
                cs.x_tilde_k(k, v, a, m, n),
                sms.x_tilde_k(k, v, a, m, n),
            );
        }
        for (i, &(c, s, _, _)) in terms.iter().enumerate() {
            for (j, &(_, _, ct, st)) in terms.iter().enumerate() {
                out[(i, j)] += weight * (c * st + s * (ct + st));
            }
        }
    });
    out
}

// Interchanging the core and virtual lists turns a 2p1h intermediate into a
// 1p2h intermediate. Both use E + epsilon_a - epsilon_m - epsilon_n.
fn for_each_mbpt2_term(
    cs: &CoulombSpace,
    orb_ids: &[usize],
    energy_au: f64,
    mut visit: impl FnMut(usize, usize, usize, usize, f64),
) {
    let Some(&first) = orb_ids.first() else { return };
    let v = &cs.orbs[first];
    assert!(
        orb_ids.iter().all(|&i| cs.orbs[i].kappa == v.kappa),
        "all orb_ids must share the same kappa"
    );
    let k_limit = cs.max_coulomb_multipole().max(1);
    for (single, pair) in
        [(&cs.core_indices, &cs.virt_indices), (&cs.virt_indices, &cs.core_indices)]
    {
        for &a in single {
            let oa = &cs.orbs[a];
            for &m in pair {
                let om = &cs.orbs[m];
                for &n in pair {
                    let on = &cs.orbs[n];
                    if !(v.l + oa.l + om.l + on.l).is_multiple_of(2) {
                        continue;
                    }
                    let den = energy_au + oa.energy_au - om.energy_au - on.energy_au;
                    let lo = (v.j - om.j).abs().max((oa.j - on.j).abs()).round() as usize;
                    let hi = (v.j + om.j).min(oa.j + on.j).round() as usize;
                    for k in lo..=hi.min(k_limit) {
                        if (v.l + om.l + k).is_multiple_of(2) {
                            visit(k, a, m, n, 1.0 / ((2.0 * v.j + 1.0) * (2 * k + 1) as f64 * den));
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
#[path = "../unit_tests/dcb/sms.rs"]
mod tests;
