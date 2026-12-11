//! Bare four-component electromagnetic multipoles in the length and static-field limits.

use crate::angular::ck_j;
use crate::constants::{ALPHA_FS, TIME_AU_S};
use crate::dcb::all_order::{ActiveOrb, CoulombSpace};
use crate::dcb::bspline::DiracSpinor;
use crate::dcb::dirac_fock::DiracFockAtom;
use crate::dcb::hyperfine::m1_angular;

/// Spontaneous E1 decay rate in s⁻¹ for a photon energy in Hartree.
pub fn einstein_a_e1_s_inv(omega_au: f64, j_upper: f64, reduced_e1_ea0: f64) -> f64 {
    if omega_au <= 0.0 {
        return 0.0;
    }
    (4.0 / 3.0) * ALPHA_FS.powi(3) * omega_au.powi(3) * reduced_e1_ea0.powi(2)
        / ((2.0 * j_upper + 1.0) * TIME_AU_S)
}

/// Spontaneous E2 decay rate in s⁻¹ for a photon energy in Hartree.
pub fn einstein_a_e2_s_inv(omega_au: f64, j_upper: f64, reduced_e2_ea02: f64) -> f64 {
    if omega_au <= 0.0 {
        return 0.0;
    }
    (1.0 / 15.0) * ALPHA_FS.powi(5) * omega_au.powi(5) * reduced_e2_ea02.powi(2)
        / ((2.0 * j_upper + 1.0) * TIME_AU_S)
}

/// Spontaneous M1 decay rate in s⁻¹ for a photon energy in Hartree.
pub fn einstein_a_m1_s_inv(omega_au: f64, j_upper: f64, reduced_m1_mu_b: f64) -> f64 {
    if omega_au <= 0.0 {
        return 0.0;
    }
    (1.0 / 3.0) * ALPHA_FS.powi(5) * omega_au.powi(3) * reduced_m1_mu_b.powi(2)
        / ((2.0 * j_upper + 1.0) * TIME_AU_S)
}

/// Reduced length-form E1 tensor in units of `e a0`.
pub fn reduced_e1(df: &DiracFockAtom, a: &DiracSpinor, b: &DiracSpinor) -> f64 {
    df.reduced_e1_df(a, b)
}

/// Reduced E1 matrix in units of `e a0`, indexed by `bra * cs.n_orb() + ket`.
pub fn reduced_e1_matrix(cs: &CoulombSpace) -> &[f64] {
    &cs.z_e1
}

/// Reduced length-form E2 tensor in units of `e a0^2`.
pub fn reduced_e2(df: &DiracFockAtom, a: &DiracSpinor, b: &DiracSpinor) -> f64 {
    let angular = ck_j(a.l, a.j, b.l, b.j, 2);
    if angular == 0.0 {
        return 0.0;
    }
    angular * electric_quadrupole_radial(df, (&a.p, &a.q), (&b.p, &b.q))
}

/// Reduced E2 matrix in units of `e a0^2`, indexed by `bra * cs.n_orb() + ket`.
pub fn reduced_e2_matrix(df: &DiracFockAtom, cs: &CoulombSpace) -> Vec<f64> {
    reduced_matrix(
        cs,
        |a, b| ck_j(a.l, a.j, b.l, b.j, 2),
        |a, b| electric_quadrupole_radial(df, a, b),
    )
}

/// Reduced magnetic dipole tensor in Bohr magnetons. Its nonrelativistic limit
/// is L + 2S, with the Zeeman energy shift given by +μ_B g_J M_J B.
pub fn reduced_magnetic_dipole(df: &DiracFockAtom, a: &DiracSpinor, b: &DiracSpinor) -> f64 {
    let angular = m1_angular(a.kappa, b.kappa);
    if angular == 0.0 {
        return 0.0;
    }
    angular * magnetic_dipole_radial(df, (&a.p, &a.q), (&b.p, &b.q))
}

/// Reduced magnetic dipole matrix in Bohr magnetons, indexed by `bra * cs.n_orb() + ket`.
pub fn reduced_magnetic_dipole_matrix(df: &DiracFockAtom, cs: &CoulombSpace) -> Vec<f64> {
    reduced_matrix(cs, |a, b| m1_angular(a.kappa, b.kappa), |a, b| magnetic_dipole_radial(df, a, b))
}

/// Landé factor from a diagonal reduced magnetic dipole matrix element in Bohr magnetons.
pub fn lande_g(j: f64, reduced_m1_mu_b: f64) -> f64 {
    if j <= 0.0 {
        return 0.0;
    }
    reduced_m1_mu_b / (j * (j + 1.0) * (2.0 * j + 1.0)).sqrt()
}

type Radial<'a> = (&'a [f64], &'a [f64]);

fn electric_quadrupole_radial(
    df: &DiracFockAtom,
    (pa, qa): Radial<'_>,
    (pb, qb): Radial<'_>,
) -> f64 {
    df.grid
        .r
        .iter()
        .zip(&df.grid.w)
        .enumerate()
        .map(|(i, (&r, &w))| w * r * r * (pa[i] * pb[i] + qa[i] * qb[i]))
        .sum()
}

fn magnetic_dipole_radial(df: &DiracFockAtom, (pa, qa): Radial<'_>, (pb, qb): Radial<'_>) -> f64 {
    df.grid
        .r
        .iter()
        .zip(&df.grid.w)
        .enumerate()
        .map(|(i, (&r, &w))| w * r * (pa[i] * qb[i] + qa[i] * pb[i]))
        .sum::<f64>()
        / ALPHA_FS
}

fn reduced_matrix(
    cs: &CoulombSpace,
    angular: impl Fn(&ActiveOrb, &ActiveOrb) -> f64,
    radial: impl Fn(Radial<'_>, Radial<'_>) -> f64,
) -> Vec<f64> {
    let n = cs.n_orb();
    let mut matrix = vec![0.0; n * n];
    for (p, a) in cs.orbs.iter().enumerate() {
        for (q, b) in cs.orbs[..=p].iter().enumerate() {
            let forward = angular(a, b);
            if forward == 0.0 {
                continue;
            }
            let integral = radial((&a.p, &a.q), (&b.p, &b.q));
            matrix[p * n + q] = forward * integral;
            matrix[q * n + p] = angular(b, a) * integral;
        }
    }
    matrix
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::angular::{clebsch_gordan, wigner3j};
    use crate::dcb::all_order::LccsdConfig;
    use crate::dcb::bspline::BSplineGrid;
    use crate::dcb::dirac_fock::DcbConfig;
    use crate::dcb::nucleus::NuclearModel;

    fn point_atom(z: u32) -> DiracFockAtom {
        let mut cfg = DcbConfig::coulomb_only(z, None, z);
        cfg.nuclear = NuclearModel::Point;
        cfg.l_max = 1;
        cfg.n_spans = 96;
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
    fn hydrogenic_1s_zeeman_matches_breit() {
        for z in [1, 37] {
            let df = point_atom(z);
            let s = df.orbital(1, 0, 0.5).unwrap();
            let actual = lande_g(s.j, reduced_magnetic_dipole(&df, s, s));
            let gamma = (1.0 - (f64::from(z) * ALPHA_FS).powi(2)).sqrt();
            let expected = (2.0 / 3.0) * (1.0 + 2.0 * gamma);
            let error = (actual - expected).abs();
            eprintln!("Z={z} 1s: g={actual:.12}, Breit={expected:.12}, error={error:.3e}");
            assert!(error < 1e-8);
        }
        assert_eq!(lande_g(0.0, 1.0), 0.0);
    }

    #[test]
    fn hydrogenic_2p_electric_quadrupole_and_zeeman() {
        let df = point_atom(1);
        let p1 = df.orbital(2, 1, 0.5).unwrap();
        let p3 = df.orbital(2, 1, 1.5).unwrap();
        for p in [p1, p3] {
            let g = lande_g(p.j, reduced_magnetic_dipole(&df, p, p));
            let kappa = f64::from(p.kappa);
            let radial_nodes = 2.0 - kappa.abs();
            let gamma = (kappa.powi(2) - ALPHA_FS.powi(2)).sqrt();
            let energy_mc2 = (1.0 + (ALPHA_FS / (radial_nodes + gamma)).powi(2)).sqrt().recip();
            let expected = kappa * (kappa * energy_mc2 - 0.5) / (p.j * (p.j + 1.0));
            eprintln!("H 2p J={}: g={g:.12}, Dirac={expected:.12}", p.j);
            assert!((g - expected).abs() < 1e-8);
        }

        // Align both large-component phases at r ≈ 3 a₀. Evaluate Lz+2Sz
        // with the spin-first phase of ck_j at total projection m=1/2.
        let node = df.grid.r.partition_point(|&r| r < 3.0);
        let phase = (p1.p[node] * p3.p[node]).signum();
        let m1 = phase * reduced_magnetic_dipole(&df, p1, p3);
        let m1_reverse = phase * reduced_magnetic_dipole(&df, p3, p1);
        eprintln!("H 2p1/2 <- 2p3/2: M1={m1:.12}, reverse={m1_reverse:.12}");
        let lz_plus_2sz: f64 = [-0.5, 0.5]
            .iter()
            .map(|&ms| {
                let ml = 0.5 - ms;
                (ml + 2.0 * ms)
                    * clebsch_gordan(0.5, ms, 1.0, ml, 0.5, 0.5)
                    * clebsch_gordan(0.5, ms, 1.0, ml, 1.5, 0.5)
            })
            .sum();
        let nonrel_m1 = lz_plus_2sz / wigner3j(0.5, 1.0, 1.5, -0.5, 0.0, 0.5);
        assert!((m1 - nonrel_m1).abs() < 1e-4);
        assert!((m1 + m1_reverse).abs() < 1e-14);

        // For n=|κ|, P²+Q² is proportional to r^(2γ) exp(−2Zr/|κ|).
        // The ratio of gamma integrals gives ⟨r²⟩=(2γ+1)(2γ+2)(|κ|/2Z)².
        let gamma = (4.0 - ALPHA_FS.powi(2)).sqrt();
        let expected = -2.0 / 5.0_f64.sqrt() * (2.0 * gamma + 1.0) * (2.0 * gamma + 2.0);
        let e2 = reduced_e2(&df, p3, p3);
        let error = (e2 - expected).abs();
        eprintln!("H 2p3/2: E2={e2:.12}, Dirac={expected:.12}, error={error:.3e}");
        assert!(error < 1e-7);

        let cs = CoulombSpace::build(
            &df,
            &LccsdConfig { n_virt_per_kappa: 1, l_max: 1, k_max: 0, ..Default::default() },
        );
        let e1_matrix = reduced_e1_matrix(&cs);
        let e2_matrix = reduced_e2_matrix(&df, &cs);
        let m1_matrix = reduced_magnetic_dipole_matrix(&df, &cs);
        for a in &cs.orbs {
            for b in &cs.orbs {
                let entry = a.idx * cs.n_orb() + b.idx;
                let da = df.orbital(a.n, a.l, a.j).unwrap();
                let db = df.orbital(b.n, b.l, b.j).unwrap();
                assert!((e1_matrix[entry] - reduced_e1(&df, da, db)).abs() < 1e-14);
                assert!((e2_matrix[entry] - reduced_e2(&df, da, db)).abs() < 1e-14);
                assert!((m1_matrix[entry] - reduced_magnetic_dipole(&df, da, db)).abs() < 1e-14);
            }
        }
    }
}

#[cfg(test)]
mod radiative_rates {
    use super::*;
    use crate::constants::HA_TO_CM;

    #[test]
    fn rates_match_nist_wavelength_prefactors() {
        let wavelength_angstrom: f64 = 5000.0;
        let omega = 1e8 / (wavelength_angstrom * HA_TO_CM);
        let j = 1.5;
        for (rate, expected) in [
            (einstein_a_e1_s_inv(omega, j, -1.0), 2.02613e18 / wavelength_angstrom.powi(3)),
            (einstein_a_e2_s_inv(omega, j, -1.0), 1.11995e18 / wavelength_angstrom.powi(5)),
            (einstein_a_m1_s_inv(omega, j, -1.0), 2.69735e13 / wavelength_angstrom.powi(3)),
        ] {
            assert!((rate * (2.0 * j + 1.0) / expected - 1.0).abs() < 1e-4);
        }
        assert_eq!(einstein_a_e1_s_inv(0.0, j, 1.0), 0.0);
        assert_eq!(einstein_a_e2_s_inv(-omega, j, 1.0), 0.0);
        assert_eq!(einstein_a_m1_s_inv(-omega, j, 1.0), 0.0);
    }

    #[test]
    fn hydrogen_2p_lifetime() {
        // Nonrelativistic 1s–2p radial integral times the J=3/2 angular factor.
        let reduced = (256.0 / (81.0 * 6.0_f64.sqrt())) * (4.0_f64 / 3.0).sqrt();
        let lifetime_ns = 1e9 / einstein_a_e1_s_inv(0.375, 1.5, reduced);
        assert!((lifetime_ns - 1.595).abs() < 0.001);
    }
}
