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
mod tests {
    use super::*;
    use crate::constants::{ALPHA_FS, HA_TO_MHZ};
    use crate::dcb::bspline::{j_from_kappa, l_from_kappa, BSplineGrid};
    use crate::dcb::dirac_fock::DcbConfig;
    use crate::dcb::nucleus::FM_TO_BOHR;

    // Breit point-dipole formula for A = E_hfs / <I.J>, arbitrary n,kappa.
    // See Shabaev, J. Phys. B 27, 5825 (1994) and Franzke & Gerstmann,
    // Foundations 4, 513 (2024), https://doi.org/10.3390/foundations4040034.
    // The nucleus has infinite inertial mass. Its magnetic moment is in
    // nuclear magnetons (proton mass in the definition of the unit).
    fn breit_point_a_mhz(z: f64, n: usize, kappa: i32, g_i: f64) -> f64 {
        let k = f64::from(kappa);
        let j = k.abs() - 0.5;
        let n_rad = n as f64 - k.abs();
        let gamma = (k * k - (ALPHA_FS * z).powi(2)).sqrt();
        let big_n = (n_rad * n_rad + 2.0 * n_rad * gamma + k * k).sqrt();
        let relativistic = k * (2.0 * k * (gamma + n_rad) - big_n)
            / (j * (j + 1.0) * big_n.powi(4) * gamma * (4.0 * gamma.powi(2) - 1.0));
        ALPHA_FS.powi(2) * z.powi(3) * g_i / 1_836.152_673_43 * relativistic * HA_TO_MHZ
    }

    fn point_atom(z: u32) -> DiracFockAtom {
        let mut cfg = DcbConfig::coulomb_only(z, None, z);
        cfg.nuclear = NuclearModel::Point;
        cfg.l_max = 1;
        cfg.n_spans = 80;
        cfg.r_max = 70.0 / f64::from(z);
        let grid = BSplineGrid::new_sinh(
            cfg.r_max,
            cfg.n_spans,
            cfg.order_k,
            cfg.n_gauss,
            1e-7 / f64::from(z),
        );
        DiracFockAtom::solve_on_grid(cfg, grid)
    }

    #[test]
    fn point_hyperfine_agrees_with_hydrogenic_breit_formula() {
        for (z, spin, moment, tolerance) in
            [(1, 0.5, 2.792_847_344_63, 1e-6), (37, 1.5, 2.751_818, 1e-5)]
        {
            let df = point_atom(z);
            for (n, kappa) in [(1, -1), (2, -1), (2, 1), (2, -2)] {
                let j = j_from_kappa(kappa);
                let orbital = df.orbital(n, l_from_kappa(kappa), j).unwrap();
                let reduced = reduced_m1(&df, orbital, orbital, NuclearMagnetizationModel::Point);
                let actual = a_mhz(reduced, j, spin, moment);
                let expected = breit_point_a_mhz(f64::from(z), n, kappa, moment / spin);
                let relative = (actual / expected - 1.0).abs();
                eprintln!("Z={z} n={n} kappa={kappa}: DKB A={actual:.9} vs {expected:.9} MHz, relative={relative:.3e}");
                assert!(relative < tolerance, "Z={z}, n={n}, κ={kappa}, error={relative:e}");
            }
        }
    }

    #[test]
    fn hydrogenic_2p3_2_quadrupole_sign_and_radial_integral() {
        let df = point_atom(1);
        let j = 1.5;
        let orbital = df.orbital(2, 1, j).unwrap();
        let reduced = reduced_e2_hfs(&df, orbital, orbital, NuclearQuadrupoleModel::Point);
        // For n=|κ|, P²+Q² is proportional to r^(2γ) exp(-2Zr/|κ|).
        let gamma = (4.0 - ALPHA_FS.powi(2)).sqrt();
        let x = 2. * gamma;
        let radial = 1. / (x * (x - 1.) * (x - 2.));
        let got = b_mhz(j, 1., reduced);
        let expected = 234.964_777 * (2. / 5.) * radial;
        eprintln!(
            "H 2p3/2: B/Q={got:.12} MHz/barn, Dirac={expected:.12}, error={:.3e}",
            (got - expected).abs()
        );
        assert!((reduced / (2. / 5.0_f64.sqrt()) / radial - 1.).abs() < 1e-7);
        assert!(got > 0. && (got - expected).abs() < 3e-7);
        assert_eq!(b_mhz(0.0, 1., reduced), 0.);
        assert_eq!(b_mhz(0.5, 1., reduced), 0.);
        let j1_expected = (HA_TO_MHZ * 1e-28 / (A0_M * A0_M)) * (2. / 30.0_f64.sqrt());
        assert!((b_mhz(1.0, 1., 1.) - j1_expected).abs() < 1e-12);

        let radius = df.grid.r[df.grid.r.len() / 2];
        let ball =
            quadrupole_weights(&df, NuclearQuadrupoleModel::UniformBall { r_q_bohr: radius });
        for (&r, weight) in df.grid.r.iter().zip(ball) {
            assert!((weight * r.powi(3) - (r / radius).min(1.).powi(5)).abs() < 2e-15);
        }
    }

    #[test]
    fn spherical_magnetizations_resolve_the_enclosed_moment() {
        let mut cfg = DcbConfig::coulomb_only(37, Some(87), 37);
        cfg.l_max = 0;
        cfg.n_spans = 38;
        cfg.r_max = 1.0;
        let df = DiracFockAtom::solve(cfg);
        let ball = UniformBall::from_nuclear_model(&df.cfg.nuclear);
        let point = radial_weights(&df, NuclearMagnetizationModel::Point);
        let ball_weights = radial_weights(&df, ball);
        let fermi = radial_weights(&df, NuclearMagnetizationModel::FermiChargeLike);
        let r_ball = (5.0_f64 / 3.0).sqrt() * 4.1989 * FM_TO_BOHR;
        for (i, &r) in df.grid.r.iter().enumerate() {
            assert!((point[i] * r * r - 1.0).abs() < 1e-12);
            assert!((ball_weights[i] * r * r - (r / r_ball).min(1.0).powi(3)).abs() < 1e-10);
            // Gauss's law gives the enclosed charge independently via dV/dr.
            let h = r * 0.0001;
            let exact = r
                * r
                * (df.cfg.nuclear.potential_au(37, r + h) - df.cfg.nuclear.potential_au(37, r - h))
                / (2.0 * h * 37.0);
            assert!(
                (fermi[i] * r * r - exact).abs() < 2e-6,
                "r={r} Fermi fraction={}, Gauss's law={exact}",
                fermi[i] * r * r
            );
        }
        assert_eq!(
            UniformBall::from_nuclear_model(&NuclearModel::Point),
            NuclearMagnetizationModel::Point
        );
    }

    #[test]
    fn m1_respects_even_parity_and_reduced_hermiticity() {
        assert_eq!(m1_angular(-1, 1), 0.0);
        assert_eq!(m1_angular(-1, -3), 0.0);
        let p12_p32 = m1_angular(1, -2);
        assert!(p12_p32.abs() > 0.1);
        assert!((m1_angular(-2, 1) + p12_p32).abs() < 1e-12);
    }
}
