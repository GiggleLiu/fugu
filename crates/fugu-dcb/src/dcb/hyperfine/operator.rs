//! Electronic hyperfine tensors on four-component radial spinors.

use std::f64::consts::PI;

use crate::angular::ck_j;
use crate::constants::{A0_M, ALPHA_FS, HA_TO_MHZ, M_E_OVER_M_P};
use crate::dcb::bspline::{j_from_kappa, l_from_kappa, DiracSpinor};
use crate::dcb::dirac_fock::DiracFockAtom;
use crate::dcb::nucleus::{gauss_legendre_nodes_weights, NuclearModel, FM_TO_BOHR};

/// Spatial distribution of the nuclear magnetic moment, independent of the
/// charge potential used to obtain the electronic orbitals.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum NuclearMagnetizationModel {
    /// A magnetic dipole at the origin.
    Point,
    /// Uniform magnetization inside a sphere of radius `r_mag_bohr`.
    UniformBall { r_mag_bohr: f64 },
    /// Magnetization proportional to the DF nuclear charge density.
    FermiChargeLike,
    /// Uniform-density single-particle nuclear-shell Bohr-Weisskopf distribution
    /// (Bohr & Weisskopf 1950; Shabaev 1994).
    ///
    /// For `0 < r < r_mag_bohr`, the enclosed magnetic-dipole fraction is
    /// `F(r) = (r / r_mag_bohr)^3 * [1 + c_ln * ln(r_mag_bohr / r)]`, and `F(r) = 1`
    /// for `r >= r_mag_bohr`, where `c_ln = 3 * (w_L - zeta * w_S)`.
    SingleParticleShell {
        r_mag_bohr: f64,
        /// Unpaired nucleon orbital angular momentum inferred from `I` and parity `(-1)^l`.
        l_nuc: usize,
        /// True for `I = l + 1/2`, false for `I = l - 1/2`.
        aligned: bool,
        /// Effective spin g-factor adjusted via the Schmidt relation to reproduce `mu_N`.
        g_s_eff: f64,
        /// Logarithmic interior coefficient `c_ln = 3 * (w_L - zeta * w_S)`.
        c_ln: f64,
    },
}

/// Constructor for a uniformly magnetized sphere with the charge-model rms radius.
pub struct UniformBall;

impl UniformBall {
    /// Match the sphere's rms radius, sqrt(3/5) R, to the nuclear charge rms radius.
    /// A point charge gives the point dipole limit.
    pub fn from_nuclear_model(nuclear: &NuclearModel) -> NuclearMagnetizationModel {
        match *nuclear {
            NuclearModel::Point => NuclearMagnetizationModel::Point,
            NuclearModel::Fermi { r_rms_fm, .. } => NuclearMagnetizationModel::UniformBall {
                r_mag_bohr: (5.0_f64 / 3.0).sqrt() * r_rms_fm * FM_TO_BOHR,
            },
        }
    }
}

/// Constructor for the uniform single-particle nuclear-shell Bohr-Weisskopf model.
///
/// Uses only evaluated `(Z, A, I, parity, mu_N, r_rms_fm)` with zero species-specific
/// branching, inferring `l_nuc` uniquely from `I` and `parity = (-1)^{l_nuc}` and fixing
/// `g_s_eff` to reproduce the measured nuclear magnetic moment via the Schmidt relation.
/// Falls back uniformly to [`UniformBall::from_nuclear_model`] for even-even, odd-odd,
/// `l_nuc == 0` (where `c_ln == 0` identically), missing/invalid parity, or zero spin/moment.
pub struct SingleParticleShell;

impl SingleParticleShell {
    pub fn from_nuclear_data(
        nuclear: &NuclearModel,
        z: u32,
        a: u32,
        spin_i: f64,
        parity: &str,
        mu_nm: f64,
    ) -> NuclearMagnetizationModel {
        let ball = UniformBall::from_nuclear_model(nuclear);
        let NuclearMagnetizationModel::UniformBall { r_mag_bohr } = ball else {
            return ball;
        };
        let Some(n) = a.checked_sub(z) else {
            return ball;
        };
        let odd_z = !z.is_multiple_of(2);
        let odd_n = !n.is_multiple_of(2);
        // Even-even and odd-odd nuclei have no single unpaired nucleon; fall back uniformly.
        if odd_z == odd_n {
            return ball;
        }
        if !spin_i.is_finite() || !mu_nm.is_finite() || spin_i < 0.5 || mu_nm == 0.0 {
            return ball;
        }
        let two_i = (2.0 * spin_i).round();
        if (2.0 * spin_i - two_i).abs() > 1e-6 || (two_i as u64).is_multiple_of(2) {
            return ball;
        }
        let p_sign = match parity.trim() {
            "+" => 1i32,
            "-" => -1i32,
            _ => return ball,
        };
        let l_minus = ((two_i as usize) - 1) / 2;
        let l_plus = l_minus + 1;
        let par_of = |l: usize| if l.is_multiple_of(2) { 1i32 } else { -1i32 };
        let (l_nuc, aligned) = if par_of(l_minus) == p_sign {
            (l_minus, true)
        } else if par_of(l_plus) == p_sign {
            (l_plus, false)
        } else {
            return ball;
        };
        if l_nuc == 0 {
            // For l = 0, w_L = 0 and zeta = 0 so F(r) reduces identically to UniformBall.
            return ball;
        }
        let g_l = if odd_z { 1.0 } else { 0.0 };
        let g_i = mu_nm / spin_i;
        let lf = l_nuc as f64;
        let (g_s_eff, sz_over_i, lz_over_i, zeta) = if aligned {
            let g_s = 2.0 * (mu_nm - lf * g_l);
            let sz = 0.5 / spin_i;
            let lz = lf / spin_i;
            let zt = (2.0 * spin_i - 1.0) / (4.0 * (spin_i + 1.0));
            (g_s, sz, lz, zt)
        } else {
            let g_s = 2.0 * ((lf + 1.0) * g_l - ((spin_i + 1.0) / spin_i) * mu_nm);
            let sz = -0.5 / (spin_i + 1.0);
            let lz = (lf + 1.0) / (spin_i + 1.0);
            let zt = (2.0 * spin_i + 3.0) / (4.0 * spin_i);
            (g_s, sz, lz, zt)
        };
        let w_l = (g_l * lz_over_i) / g_i;
        let w_s = (g_s_eff * sz_over_i) / g_i;
        let c_ln = 3.0 * (w_l - zeta * w_s);
        if !g_s_eff.is_finite() || !c_ln.is_finite() {
            return ball;
        }
        NuclearMagnetizationModel::SingleParticleShell { r_mag_bohr, l_nuc, aligned, g_s_eff, c_ln }
    }
}

/// Radial model for the nuclear electric quadrupole potential.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum NuclearQuadrupoleModel {
    Point,
    /// Interior potential proportional to r², matched at the sphere radius.
    UniformBall {
        r_q_bohr: f64,
    },
}

impl UniformBall {
    /// Match the sphere's rms radius to the nuclear charge rms radius.
    pub fn quadrupole_from_nuclear_model(nuclear: &NuclearModel) -> NuclearQuadrupoleModel {
        match *nuclear {
            NuclearModel::Point => NuclearQuadrupoleModel::Point,
            NuclearModel::Fermi { r_rms_fm, .. } => NuclearQuadrupoleModel::UniformBall {
                r_q_bohr: (5.0_f64 / 3.0).sqrt() * r_rms_fm * FM_TO_BOHR,
            },
        }
    }
}

/// Angular part of the electronic quadrupole hyperfine operator, −C².
/// The minus sign is the electron charge in the nuclear quadrupole potential.
pub fn e2_hfs_angular(kappa_a: i32, kappa_b: i32) -> f64 {
    -ck_j(
        l_from_kappa(kappa_a),
        j_from_kappa(kappa_a),
        l_from_kappa(kappa_b),
        j_from_kappa(kappa_b),
        2,
    )
}

pub(super) fn quadrupole_weights(df: &DiracFockAtom, model: NuclearQuadrupoleModel) -> Vec<f64> {
    let radius = match model {
        NuclearQuadrupoleModel::Point => 0.,
        NuclearQuadrupoleModel::UniformBall { r_q_bohr } => r_q_bohr,
    };
    assert!(radius.is_finite() && radius >= 0., "invalid quadrupole radius");
    df.grid
        .r
        .iter()
        .map(|&r| if r < radius { (r / radius).powi(2) / radius.powi(3) } else { r.powi(-3) })
        .collect()
}

pub(super) fn quadrupole_integral(
    df: &DiracFockAtom,
    field: &[f64],
    a: (&[f64], &[f64]),
    b: (&[f64], &[f64]),
) -> f64 {
    let (pa, qa) = a;
    let (pb, qb) = b;
    field.iter().enumerate().map(|(i, f)| df.grid.w[i] * f * (pa[i] * pb[i] + qa[i] * qb[i])).sum()
}

/// Reduced electronic electric quadrupole hyperfine tensor in inverse cubed Bohr radii.
pub fn reduced_e2_hfs(
    df: &DiracFockAtom,
    a: &DiracSpinor,
    b: &DiracSpinor,
    model: NuclearQuadrupoleModel,
) -> f64 {
    let angular = e2_hfs_angular(a.kappa, b.kappa);
    if angular == 0. {
        return 0.;
    }
    angular * quadrupole_integral(df, &quadrupole_weights(df, model), (&a.p, &a.q), (&b.p, &b.q))
}

/// Convert the diagonal electronic tensor to B/h in MHz for a spectroscopic
/// nuclear quadrupole moment in barns. Valid for integer and half-integer J >= 1.
pub fn b_mhz(j: f64, q_barn: f64, reduced_elem: f64) -> f64 {
    if j < 1.0 {
        return 0.;
    }
    // E_h = e²/(4π ε₀ a₀). Convert one barn to square Bohr radii.
    const MHZ_PER_BARN: f64 = HA_TO_MHZ * 1e-28 / (A0_M * A0_M);
    let d = 2. * j;
    let stretched = 2. * (d * (d - 1.) / ((d + 3.) * (d + 2.) * (d + 1.))).sqrt();
    MHZ_PER_BARN * q_barn * stretched * reduced_elem
}

/// Angular factor multiplying (P_a Q_b + Q_a P_b). In the orbital-first
/// spinor convention the factor is −(κ_a+κ_b)⟨−κ_a||C¹||κ_b⟩ (Yerokhin,
/// Phys. Rev. A 78, 012513, Eq. 21). The phase of `ck_j` for the flipped
/// spin-angular function and fugu's +iQ radial convention give the plus sign here.
pub(in crate::dcb) fn m1_angular(kappa_a: i32, kappa_b: i32) -> f64 {
    f64::from(kappa_a + kappa_b)
        * ck_j(
            l_from_kappa(-kappa_a),
            j_from_kappa(kappa_a),
            l_from_kappa(kappa_b),
            j_from_kappa(kappa_b),
            1,
        )
}

/// F(r)/r² at the quadrature nodes. F is the fraction of magnetic moment
/// enclosed by radius r. The quadrature weights are applied by the caller.
pub(super) fn radial_weights(df: &DiracFockAtom, model: NuclearMagnetizationModel) -> Vec<f64> {
    let grid = &df.grid;
    match model {
        NuclearMagnetizationModel::UniformBall { r_mag_bohr } => {
            assert!(r_mag_bohr.is_finite() && r_mag_bohr >= 0.0, "invalid magnetization radius");
            grid.r
                .iter()
                .map(|&r| if r < r_mag_bohr { r / r_mag_bohr.powi(3) } else { 1.0 / r.powi(2) })
                .collect()
        }
        NuclearMagnetizationModel::FermiChargeLike => {
            let nuclear = &df.cfg.nuclear;
            let NuclearModel::Fermi { b_bohr, .. } = *nuclear else {
                return grid.r.iter().map(|r| 1.0 / r.powi(2)).collect();
            };
            let cutoff = nuclear.support_cutoff_bohr();
            let scale = 4.0 * PI / f64::from(df.cfg.z);
            // A user-supplied electronic grid may put its first node outside
            // the nucleus. Integrate the magnetic source on its own length scale.
            let (x, w) = gauss_legendre_nodes_weights(32);
            let moment = |lo: f64, hi: f64| {
                let half = (hi - lo) / 2.0;
                x.iter()
                    .zip(&w)
                    .map(|(&node, &weight)| {
                        let s = lo + half * (1.0 + node);
                        weight * s.powi(2) * nuclear.rho(s)
                    })
                    .sum::<f64>()
                    * half
            };
            grid.r
                .iter()
                .map(|&r| {
                    let fraction = if r >= cutoff {
                        1.0
                    } else {
                        let mid = r.min(b_bohr);
                        scale * (moment(0.0, mid) + moment(mid, r))
                    };
                    fraction / r.powi(2)
                })
                .collect()
        }
        NuclearMagnetizationModel::SingleParticleShell { r_mag_bohr, c_ln, .. } => {
            assert!(r_mag_bohr.is_finite() && r_mag_bohr >= 0.0, "invalid magnetization radius");
            assert!(c_ln.is_finite(), "invalid Bohr-Weisskopf shell coefficient");
            grid.r
                .iter()
                .map(|&r| {
                    if r_mag_bohr == 0.0 || r >= r_mag_bohr {
                        1.0 / r.powi(2)
                    } else if r <= 0.0 {
                        0.0
                    } else {
                        let x = r / r_mag_bohr;
                        (r / r_mag_bohr.powi(3)) * (1.0 - c_ln * x.ln())
                    }
                })
                .collect()
        }
        NuclearMagnetizationModel::Point => grid.r.iter().map(|r| 1.0 / r.powi(2)).collect(),
    }
}

/// Reduced electronic M1 hyperfine tensor in inverse squared Bohr radii.
/// The nuclear moment and the electromagnetic prefactor enter in [`a_mhz`].
pub fn reduced_m1(
    df: &DiracFockAtom,
    a: &DiracSpinor,
    b: &DiracSpinor,
    model: NuclearMagnetizationModel,
) -> f64 {
    let angular = m1_angular(a.kappa, b.kappa);
    if angular == 0.0 {
        return 0.0;
    }
    let field = radial_weights(df, model);
    angular * radial_integral(df, &field, (&a.p, &a.q), (&b.p, &b.q))
}

/// Radial part of the M1 tensor for a fixed magnetization field on the DF grid.
pub(super) fn radial_integral(
    df: &DiracFockAtom,
    field: &[f64],
    a: (&[f64], &[f64]),
    b: (&[f64], &[f64]),
) -> f64 {
    let (pa, qa) = a;
    let (pb, qb) = b;
    field.iter().enumerate().map(|(i, f)| df.grid.w[i] * f * (pa[i] * qb[i] + qa[i] * pb[i])).sum()
}

/// Convert the diagonal electronic tensor to the signed A/h in MHz for
/// H_hfs = A I·J, with a nuclear moment in nuclear magnetons. In this radial
/// convention the electromagnetic prefactor is α (m_e/m_p)/2. The second
/// power of α in the Fermi energy comes from the small component Q.
pub fn a_mhz(reduced: f64, j: f64, nuclear_spin_i: f64, nuclear_mu_nm: f64) -> f64 {
    if nuclear_spin_i == 0.0 && nuclear_mu_nm == 0.0 {
        return 0.0;
    }
    let g_i = nuclear_mu_nm / nuclear_spin_i;
    reduced * HA_TO_MHZ * (0.5 * ALPHA_FS * M_E_OVER_M_P) * g_i
        / (j * (j + 1.0) * (2.0 * j + 1.0)).sqrt()
}

#[cfg(test)]
#[path = "../../unit_tests/dcb/hyperfine/operator.rs"]
mod tests;
