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
