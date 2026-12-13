//! Opt-in signed nonrelativistic Specific Mass Shift (SMS) finite-field operator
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
//! - Keeps zero coupling (`lambda == 0.0`) strictly unchanged. Only explicit finite-field
//!   calculations perturb the Dirac–Fock equations.

use colmat::Mat;

use crate::angular::{ck_j, wigner3j, wigner6j};
use crate::dcb::all_order::CoulombSpace;
use crate::dcb::breit::{reduced_nabla_matrix_element, sigma_sms_relativistic_residual_matrix};
use crate::dcb::bspline::{
    j_from_kappa, l_bar_from_kappa, l_from_kappa, BSplineGrid, DiracSpinor, DkbChannelBasis,
};
use crate::dcb::dirac_fock::DiracFockAtom;

#[inline]
fn phase_i32(n: i32) -> f64 {
    if n.rem_euclid(2) == 0 {
        1.0
    } else {
        -1.0
    }
}

/// Opt-in signed rank-one two-body channel in the `CoulombSpace::x_k` convention:
///   `X_1(a b; c d) = coupling * reduced[a, c] * reduced[b, d]`
///   `Y_1(a b; c d) = -coupling * reduced[a, c] * reduced[b, d]`
///
/// Storing `coupling` as an explicit signed scalar keeps negative couplings intact, respects
/// anti-Hermitian factors (`<c || nabla || a> = -(-1)^{j_a - j_c} <a || nabla || c>`), and leaves
/// bare Coulomb integrals unchanged when `coupling == 0.0`.
#[derive(Debug, Clone)]
pub struct SignedRankOneChannel {
    /// Signed coupling scalar (`0.0` disables the channel identically).
    pub coupling: f64,
    /// Number of orbitals `n_orb` matching `CoulombSpace::n_orb()`.
    pub(super) n_orb: usize,
    /// Flat `n_orb * n_orb` reduced rank-1 matrix elements `u[a * n_orb + c]`.
    reduced: std::sync::Arc<[f64]>,
}

impl SignedRankOneChannel {
    /// Construct a signed rank-one channel from a flat `n_orb * n_orb` reduced matrix-element table.
    pub fn new(coupling: f64, n_orb: usize, reduced: Vec<f64>) -> Self {
        assert_eq!(reduced.len(), n_orb * n_orb, "reduced table length must be n_orb * n_orb");
        Self { coupling, n_orb, reduced: reduced.into() }
    }

    /// Return a copy of this channel with a new signed `coupling` (reusing `reduced`).
    pub fn with_coupling(&self, coupling: f64) -> Self {
        Self { coupling, n_orb: self.n_orb, reduced: self.reduced.clone() }
    }

    /// True iff the signed coupling is identically zero.
    #[inline]
    pub fn is_zero(&self) -> bool {
        self.coupling == 0.0
    }

    /// Stored reduced rank-one matrix element `u(a, c)`.
    #[inline]
    pub fn reduced_me(&self, a: usize, c: usize) -> f64 {
        self.reduced[a * self.n_orb + c]
    }

    /// Reduced multipole integral `X_k(a b; c d)` in the `CoulombSpace::x_k` convention
    /// (nonzero only for `k == 1` and `coupling != 0.0`).
    #[inline]
    pub fn x_k(&self, k: usize, a: usize, b: usize, c: usize, d: usize) -> f64 {
        if k != 1 || self.coupling == 0.0 {
            return 0.0;
        }
        self.coupling * self.reduced_me(a, c) * self.reduced_me(b, d)
    }

    /// Reduced multipole integral `Y_1(a b; c d) = (-1)^1 X_1(a b; c d)` in the `GauntSpace` /
    /// `jj`-coupled convention.
    #[inline]
    pub fn y_1(&self, a: usize, b: usize, c: usize, d: usize) -> f64 {
        if self.coupling == 0.0 {
            return 0.0;
        }
        -self.coupling * self.reduced_me(a, c) * self.reduced_me(b, d)
    }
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
    let n = basis.n_dim;
    let mut out = Mat::<f64>::zeros(n, n);
    if n == 0 || lambda == 0.0 || core_orbitals.is_empty() {
        return out;
    }
    let nq = grid.n_quad();
    let pref = -lambda / (2.0 * basis.j + 1.0);
    let lba = l_bar_from_kappa(basis.kappa);

    for orb in core_orbitals {
        let c_up = ck_j(basis.l, basis.j, orb.l, orb.j, 1);
        let lbb = l_bar_from_kappa(orb.kappa);
        let c_lo = ck_j(lba, basis.j, lbb, orb.j, 1);
        if c_up.abs() < 1.0e-15 && c_lo.abs() < 1.0e-15 {
            continue;
        }
        let ang_up = 0.5 * ((orb.l * (orb.l + 1)) as f64 - (basis.l * (basis.l + 1)) as f64);
        let ang_lo = 0.5 * ((lbb * (lbb + 1)) as f64 - (lba * (lba + 1)) as f64);
        let kb = orb.kappa as f64;

        let mut rad_p = vec![0.0_f64; nq];
        let mut rad_q = vec![0.0_f64; nq];
        for iq in 0..nq {
            let w = grid.w[iq];
            let inv_r = 1.0 / grid.r[iq];
            let pb_p = orb.dp_plus[iq] - kb * inv_r * orb.p[iq];
            let qb_p = orb.dq_minus[iq] + kb * inv_r * orb.q[iq];
            rad_p[iq] = c_up * w * (pb_p + ang_up * inv_r * orb.p[iq]);
            rad_q[iq] = c_lo * w * (qb_p + ang_lo * inv_r * orb.q[iq]);
        }

        let mut g = vec![0.0_f64; n];
        for col in 0..n {
            let px = &basis.p_col[col];
            let qx = &basis.q_col[col];
            let mut acc = 0.0;
            for iq in 0..nq {
                acc += px[iq] * rad_p[iq] + qx[iq] * rad_q[iq];
            }
            g[col] = acc;
        }

        for i in 0..n {
            let gi = pref * g[i];
            for j in i..n {
                let val = gi * g[j];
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

/// Opt-in small-space exact two-electron `jj`-coupled CI model on a bare-nucleus
/// (`cs.core_indices.is_empty()`) [`CoulombSpace`] with signed nonrelativistic SMS
/// `lambda * p_1 . p_2`.
#[derive(Clone)]
pub struct TwoElectronSmsCi<'a> {
    cs: &'a CoulombSpace,
    sms: NonrelSmsOperator,
}

impl<'a> TwoElectronSmsCi<'a> {
    /// Construct a two-electron CI model on bare-nucleus `cs` and matching `sms`.
    pub fn new(cs: &'a CoulombSpace, sms: NonrelSmsOperator) -> Self {
        assert!(
            cs.core_indices.is_empty(),
            "TwoElectronSmsCi requires a bare-nucleus space with zero frozen core orbitals"
        );
        assert_eq!(sms.n_orb(), cs.n_orb(), "SMS operator size must match CoulombSpace");
        Self { cs, sms }
    }

    /// Fallible constructor rejecting frozen-core spaces or mismatched operator dimensions.
    pub fn try_new(
        cs: &'a CoulombSpace,
        sms: NonrelSmsOperator,
    ) -> Result<Self, TwoElectronSmsDerivativeError> {
        validate_bare_space(cs, &sms)?;
        Ok(Self { cs, sms })
    }

    /// Enumerate normalized antisymmetrized `jj`-coupled pair CSFs `(a <= b)` for `(j_tot, parity)`.
    pub fn enumerate_csfs(&self, j_tot: usize, parity: usize) -> Vec<(usize, usize)> {
        let jf = j_tot as f64;
        let par = parity % 2;
        let mut csfs = Vec::new();
        for (a, oa) in self.cs.orbs.iter().enumerate() {
            for (b, ob) in self.cs.orbs.iter().enumerate().skip(a) {
                if (oa.l + ob.l) % 2 != par {
                    continue;
                }
                if jf < (oa.j - ob.j).abs() - 1.0e-9 || jf > oa.j + ob.j + 1.0e-9 {
                    continue;
                }
                if a == b && !j_tot.is_multiple_of(2) {
                    continue;
                }
                csfs.push((a, b));
            }
        }
        csfs
    }

    fn v_dir_j_with_channel(
        &self,
        signed: Option<&SignedRankOneChannel>,
        j_tot: usize,
        a: usize,
        b: usize,
        c: usize,
        d: usize,
    ) -> f64 {
        let oa = &self.cs.orbs[a];
        let ob = &self.cs.orbs[b];
        let oc = &self.cs.orbs[c];
        let od = &self.cs.orbs[d];
        let k_lo = ((oa.j - oc.j).abs().max((ob.j - od.j).abs())).round() as usize;
        let k_limit = self.cs.max_coulomb_multipole().max(1);
        let k_hi = ((oa.j + oc.j).min(ob.j + od.j)).round().min(k_limit as f64) as usize;
        if k_lo > k_hi {
            return 0.0;
        }
        let jf = j_tot as f64;
        let jb2 = (2.0 * ob.j).round() as i32;
        let jc2 = (2.0 * oc.j).round() as i32;
        let base_exp = (jb2 + jc2) / 2 + j_tot as i32;
        let mut sum = 0.0;
        for k in k_lo..=k_hi {
            let xk = self.cs.x_k_with_signed(signed, k, a, b, c, d);
            if xk == 0.0 {
                continue;
            }
            let w6 = wigner6j(oa.j, ob.j, jf, od.j, oc.j, k as f64);
            if w6 == 0.0 {
                continue;
            }
            sum += phase_i32(base_exp + k as i32) * w6 * xk;
        }
        sum
    }

    fn v_anti_j_with_channel(
        &self,
        signed: Option<&SignedRankOneChannel>,
        j_tot: usize,
        a: usize,
        b: usize,
        c: usize,
        d: usize,
    ) -> f64 {
        let norm_ab = if a == b { std::f64::consts::FRAC_1_SQRT_2 } else { 1.0 };
        let norm_cd = if c == d { std::f64::consts::FRAC_1_SQRT_2 } else { 1.0 };
        let v1 = self.v_dir_j_with_channel(signed, j_tot, a, b, c, d);
        let jc2 = (2.0 * self.cs.orbs[c].j).round() as i32;
        let jd2 = (2.0 * self.cs.orbs[d].j).round() as i32;
        let ex_sign = -phase_i32((jc2 + jd2) / 2 - j_tot as i32);
        let v2 = self.v_dir_j_with_channel(signed, j_tot, a, b, d, c);
        norm_ab * norm_cd * (v1 + ex_sign * v2)
    }

    /// Exact unantisymmetrized `jj`-coupled two-body matrix element
    /// `<(a b) J | V_Coul + lambda * p_1 . p_2 | (c d) J>`.
    pub fn v_dir_j(
        &self,
        j_tot: usize,
        a: usize,
        b: usize,
        c: usize,
        d: usize,
        lambda: f64,
    ) -> f64 {
        let ch = (lambda != 0.0).then(|| self.sms.channel().with_coupling(lambda));
        self.v_dir_j_with_channel(ch.as_ref(), j_tot, a, b, c, d)
    }

    /// Exact normalized antisymmetrized `jj`-coupled two-body matrix element
    /// `<(a b) J|_A (V_Coul + lambda * p_1 . p_2) |(c d) J>_A`.
    pub fn v_anti_j(
        &self,
        j_tot: usize,
        a: usize,
        b: usize,
        c: usize,
        d: usize,
        lambda: f64,
    ) -> f64 {
        let ch = (lambda != 0.0).then(|| self.sms.channel().with_coupling(lambda));
        self.v_anti_j_with_channel(ch.as_ref(), j_tot, a, b, c, d)
    }

    /// Pure signed SMS matrix `<(a b) J|_A lambda * p_1 . p_2 |(c d) J>_A` in `(j_tot, parity)`.
    pub fn sms_matrix(
        &self,
        j_tot: usize,
        parity: usize,
        lambda: f64,
    ) -> (Vec<(usize, usize)>, Mat<f64>) {
        let csfs = self.enumerate_csfs(j_tot, parity);
        let n = csfs.len();
        let sms_lam = self.sms.with_lambda(lambda);
        let mut mat = Mat::<f64>::zeros(n, n);
        for (i, &(a, b)) in csfs.iter().enumerate() {
            for (j, &(c, d)) in csfs.iter().enumerate() {
                mat[(i, j)] = sms_lam.jj_antisym_matrix_element(j_tot, a, b, c, d);
            }
        }
        (csfs, mat)
    }

    /// Raw (unsymmetrized) two-electron CI Hamiltonian matrix
    /// `H(lambda) = H_0 + V_Coul + lambda * p_1 . p_2` in `(j_tot, parity)`.
    pub fn hamiltonian_matrix(
        &self,
        j_tot: usize,
        parity: usize,
        lambda: f64,
    ) -> (Vec<(usize, usize)>, Mat<f64>) {
        let csfs = self.enumerate_csfs(j_tot, parity);
        let n = csfs.len();
        let ch = (lambda != 0.0).then(|| self.sms.channel().with_coupling(lambda));
        let mut h = Mat::<f64>::zeros(n, n);
        for (i, &(a, b)) in csfs.iter().enumerate() {
            for (j, &(c, d)) in csfs.iter().enumerate() {
                let mut val = self.v_anti_j_with_channel(ch.as_ref(), j_tot, a, b, c, d);
                if i == j {
                    val += self.cs.orbs[a].energy_au + self.cs.orbs[b].energy_au;
                }
                h[(i, j)] = val;
            }
        }
        (csfs, h)
    }

    /// Diagonalize `H(lambda)` in symmetry sector `(j_tot, parity)`, returning
    /// `(csfs, energies_au, eigvecs)`.
    pub fn solve_sector(
        &self,
        j_tot: usize,
        parity: usize,
        lambda: f64,
    ) -> (Vec<(usize, usize)>, Vec<f64>, Mat<f64>) {
        let (csfs, h) = self.hamiltonian_matrix(j_tot, parity, lambda);
        let (evals, evecs) = crate::linalg::symmetric_eigen(&h);
        (csfs, evals, evecs)
    }

    /// Opt-in signed finite-field SMS derivative `dE_0/dlambda |_{lambda=0}` of the bound,
    /// isolated lowest two-electron eigenvalue in fixed `(j_tot, parity)`.
    ///
    /// Preserves the `H(lambda) = H_0 + V_Coul + lambda * p_1 . p_2` normalization and signed
    /// coupling convention, evaluates central differences at `+-step` and `+-step/2` with
    /// eigenvector-overlap root tracking, and independently checks the unperturbed
    /// Hellmann-Feynman expectation `<psi_0 | p_1 . p_2 | psi_0>`.
    ///
    /// Scoped strictly to this fixed bare-nucleus two-electron CI space (no frozen core, no CCSD,
    /// no production isotope-shift wiring, and no external data).
    pub fn lowest_bound_sms_derivative(
        &self,
        j_tot: usize,
        parity: usize,
        cfg: TwoElectronSmsDerivativeConfig,
    ) -> Result<TwoElectronSmsDerivative, TwoElectronSmsDerivativeError> {
        validate_bare_space(self.cs, &self.sms)?;
        let h = cfg.step;
        let h_half = 0.5 * h;
        if !h.is_finite() || h <= 0.0 || !h_half.is_normal() {
            return Err(TwoElectronSmsDerivativeError::InvalidStep { step: h });
        }
        if !cfg.min_gap_au.is_finite()
            || cfg.min_gap_au < 0.0
            || !cfg.min_overlap.is_finite()
            || !(0.5..=1.0).contains(&cfg.min_overlap)
            || !cfg.derivative_tol.is_finite()
            || cfg.derivative_tol <= 0.0
        {
            return Err(TwoElectronSmsDerivativeError::InvalidConfig);
        }

        let (csfs, evals0, evecs0) = self.solve_sector(j_tot, parity, 0.0);
        if csfs.is_empty() || evals0.is_empty() {
            return Err(TwoElectronSmsDerivativeError::EmptySector { j_tot, parity });
        }
        let (e0, spectral_gap_au) = check_isolated_lowest(&evals0, 0.0, cfg.min_gap_au)?;
        let threshold_au = self.cs.orbs.iter().map(|o| o.energy_au).fold(0.0_f64, f64::min);
        if !threshold_au.is_finite() || e0 >= threshold_au {
            return Err(TwoElectronSmsDerivativeError::UnboundLowestState {
                energy_au: e0,
                threshold_au,
            });
        }

        let c0 = crate::linalg::col_from_slice(crate::linalg::mat_col_as_slice(&evecs0, 0));
        let (_, h_sms_unit) = self.sms_matrix(j_tot, parity, 1.0);
        let hc0 = crate::linalg::matvec(&h_sms_unit, &c0);
        let hellmann_feynman = crate::linalg::dot(c0.as_ref(), hc0.as_ref());
        if !hellmann_feynman.is_finite() {
            return Err(TwoElectronSmsDerivativeError::NonFiniteEigenvalue { lambda: 0.0 });
        }

        let eval_tracked = |lam: f64| -> Result<(f64, f64), TwoElectronSmsDerivativeError> {
            let (_, evals, evecs) = self.solve_sector(j_tot, parity, lam);
            let (e, _) = check_isolated_lowest(&evals, lam, cfg.min_gap_au)?;
            let ground_overlap = crate::linalg::dot(c0.as_ref(), evecs.col(0)).abs();
            let max_other_overlap = (1..evals.len())
                .map(|k| crate::linalg::dot(c0.as_ref(), evecs.col(k)).abs())
                .fold(0.0_f64, f64::max);
            if !ground_overlap.is_finite()
                || ground_overlap < cfg.min_overlap
                || max_other_overlap >= ground_overlap
            {
                return Err(TwoElectronSmsDerivativeError::RootAmbiguity {
                    lambda: lam,
                    ground_overlap,
                    max_other_overlap,
                });
            }
            Ok((e, ground_overlap))
        };

        let (e_neg_h, ov_neg_h) = eval_tracked(-h)?;
        let (e_pos_h, ov_pos_h) = eval_tracked(h)?;
        let (e_neg_half, ov_neg_half) = eval_tracked(-h_half)?;
        let (e_pos_half, ov_pos_half) = eval_tracked(h_half)?;

        let derivative_coarse = (e_pos_h - e_neg_h) / (2.0 * h);
        let derivative_fine = (e_pos_half - e_neg_half) / (2.0 * h_half);
        let step_halving_diff = (derivative_fine - derivative_coarse).abs();
        let hf_discrepancy = (derivative_fine - hellmann_feynman).abs();
        let tol = cfg.derivative_tol * (1.0 + hellmann_feynman.abs());

        if !step_halving_diff.is_finite() || step_halving_diff > tol {
            return Err(TwoElectronSmsDerivativeError::StepHalvingNotConverged {
                step: h,
                diff: step_halving_diff,
                tol,
            });
        }
        if !hf_discrepancy.is_finite() || hf_discrepancy > tol {
            return Err(TwoElectronSmsDerivativeError::HellmannFeynmanMismatch {
                discrepancy: hf_discrepancy,
                tol,
            });
        }

        Ok(TwoElectronSmsDerivative {
            j_tot,
            parity,
            n_csfs: csfs.len(),
            step: h,
            energy_0_au: e0,
            spectral_gap_au,
            derivative_coarse,
            derivative_fine,
            hellmann_feynman,
            step_halving_diff,
            hf_discrepancy,
            min_root_overlap: ov_neg_h.min(ov_pos_h).min(ov_neg_half).min(ov_pos_half),
        })
    }
}

fn validate_bare_space(
    cs: &CoulombSpace,
    sms: &NonrelSmsOperator,
) -> Result<(), TwoElectronSmsDerivativeError> {
    if !cs.core_indices.is_empty() {
        return Err(TwoElectronSmsDerivativeError::UnsupportedCore {
            n_core: cs.core_indices.len(),
        });
    }
    let sms_core = sms.orbs_is_core.iter().filter(|&&c| c).count();
    if sms_core > 0 {
        return Err(TwoElectronSmsDerivativeError::UnsupportedCore { n_core: sms_core });
    }
    if sms.n_orb() != cs.n_orb() {
        return Err(TwoElectronSmsDerivativeError::OrbitalSpaceMismatch {
            cs_n_orb: cs.n_orb(),
            sms_n_orb: sms.n_orb(),
        });
    }
    Ok(())
}

fn check_isolated_lowest(
    evals: &[f64],
    lambda: f64,
    min_gap_au: f64,
) -> Result<(f64, Option<f64>), TwoElectronSmsDerivativeError> {
    let e0 = evals[0];
    if !e0.is_finite() {
        return Err(TwoElectronSmsDerivativeError::NonFiniteEigenvalue { lambda });
    }
    if evals.len() == 1 {
        return Ok((e0, None));
    }
    if !evals[1].is_finite() {
        return Err(TwoElectronSmsDerivativeError::NonFiniteEigenvalue { lambda });
    }
    let gap = evals[1] - e0;
    if gap <= min_gap_au {
        return Err(TwoElectronSmsDerivativeError::DegenerateLowestState {
            lambda,
            gap_au: gap,
            min_gap_au,
        });
    }
    Ok((e0, Some(gap)))
}

/// Configuration for opt-in finite-field SMS derivative evaluation on [`TwoElectronSmsCi`].
///
/// Scoped strictly to a fixed bare-nucleus two-electron CI sector; does not apply to CCSD,
/// core-valence systems, or production isotope-shift dispatch.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TwoElectronSmsDerivativeConfig {
    pub step: f64,
    pub min_gap_au: f64,
    pub min_overlap: f64,
    pub derivative_tol: f64,
}

impl Default for TwoElectronSmsDerivativeConfig {
    fn default() -> Self {
        Self { step: 1.0e-4, min_gap_au: 1.0e-6, min_overlap: 0.95, derivative_tol: 1.0e-5 }
    }
}

impl TwoElectronSmsDerivativeConfig {
    /// Construct default tolerances with an explicit finite-field `step`.
    pub fn with_step(step: f64) -> Self {
        Self { step, ..Self::default() }
    }
}

/// Verified signed SMS derivative `dE_0/dlambda |_{lambda=0} = <psi_0 | p_1 . p_2 | psi_0>`
/// for a bound, isolated lowest two-electron CI eigenstate in a fixed `(j_tot, parity)` sector.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TwoElectronSmsDerivative {
    pub j_tot: usize,
    pub parity: usize,
    pub n_csfs: usize,
    pub step: f64,
    pub energy_0_au: f64,
    pub spectral_gap_au: Option<f64>,
    pub derivative_coarse: f64,
    pub derivative_fine: f64,
    pub hellmann_feynman: f64,
    pub step_halving_diff: f64,
    pub hf_discrepancy: f64,
    pub min_root_overlap: f64,
}

/// Rejection reasons for [`TwoElectronSmsCi::try_new`] and
/// [`TwoElectronSmsCi::lowest_bound_sms_derivative`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TwoElectronSmsDerivativeError {
    UnsupportedCore { n_core: usize },
    OrbitalSpaceMismatch { cs_n_orb: usize, sms_n_orb: usize },
    InvalidStep { step: f64 },
    InvalidConfig,
    EmptySector { j_tot: usize, parity: usize },
    NonFiniteEigenvalue { lambda: f64 },
    UnboundLowestState { energy_au: f64, threshold_au: f64 },
    DegenerateLowestState { lambda: f64, gap_au: f64, min_gap_au: f64 },
    RootAmbiguity { lambda: f64, ground_overlap: f64, max_other_overlap: f64 },
    StepHalvingNotConverged { step: f64, diff: f64, tol: f64 },
    HellmannFeynmanMismatch { discrepancy: f64, tol: f64 },
}

impl std::fmt::Display for TwoElectronSmsDerivativeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            Self::UnsupportedCore { n_core } => {
                write!(f, "bare-nucleus space required, found {n_core} core orbitals")
            }
            Self::OrbitalSpaceMismatch { cs_n_orb, sms_n_orb } => {
                write!(f, "SMS orbital count ({sms_n_orb}) != CoulombSpace ({cs_n_orb})")
            }
            Self::InvalidStep { step } => write!(f, "invalid finite-field step {step}"),
            Self::InvalidConfig => write!(f, "invalid finite-field derivative configuration"),
            Self::EmptySector { j_tot, parity } => {
                write!(f, "empty sector (J={j_tot}, parity={parity})")
            }
            Self::NonFiniteEigenvalue { lambda } => {
                write!(f, "non-finite eigenvalue at lambda={lambda}")
            }
            Self::UnboundLowestState { energy_au, threshold_au } => {
                write!(f, "lowest state {energy_au:.6} >= bound threshold {threshold_au:.6} a.u.")
            }
            Self::DegenerateLowestState { lambda, gap_au, min_gap_au } => {
                write!(f, "non-isolated at lam={lambda} (gap={gap_au:.3e} <= {min_gap_au:.3e})")
            }
            Self::RootAmbiguity { lambda, ground_overlap, max_other_overlap } => write!(
                f,
                "root ambiguity at lam={lambda} ({ground_overlap:.4} vs {max_other_overlap:.4})"
            ),
            Self::StepHalvingNotConverged { step, diff, tol } => {
                write!(f, "step halving failed at step={step:.3e} (diff={diff:.3e} > {tol:.3e})")
            }
            Self::HellmannFeynmanMismatch { discrepancy, tol } => {
                write!(f, "Hellmann-Feynman mismatch (diff={discrepancy:.3e} > {tol:.3e})")
            }
        }
    }
}

impl std::error::Error for TwoElectronSmsDerivativeError {}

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
