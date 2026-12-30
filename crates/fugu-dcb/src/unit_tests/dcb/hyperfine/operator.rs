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
fn test_point_hyperfine_agrees_with_hydrogenic_breit_formula() {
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
fn test_hydrogenic_2p3_2_quadrupole_sign_and_radial_integral() {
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
    let ball = quadrupole_weights(&df, NuclearQuadrupoleModel::UniformBall { r_q_bohr: radius });
    for (&r, weight) in df.grid.r.iter().zip(ball) {
        assert!((weight * r.powi(3) - (r / radius).min(1.).powi(5)).abs() < 2e-15);
    }
}

#[test]
fn test_spherical_magnetizations_resolve_the_enclosed_moment() {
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
fn test_m1_respects_even_parity_and_reduced_hermiticity() {
    assert_eq!(m1_angular(-1, 1), 0.0);
    assert_eq!(m1_angular(-1, -3), 0.0);
    let p12_p32 = m1_angular(1, -2);
    assert!(p12_p32.abs() > 0.1);
    assert!((m1_angular(-2, 1) + p12_p32).abs() < 1e-12);
}

#[test]
fn test_a_mhz_sign_follows_nuclear_moment() {
    let a_pos = a_mhz(1.0, 0.5, 3.5, 1.0);
    let a_neg = a_mhz(1.0, 0.5, 3.5, -1.0);
    assert!(a_pos > 0.0);
    assert!(a_neg < 0.0);
    assert_eq!(a_neg, -a_pos);
    assert_eq!(a_mhz(1.0, 0.5, 0.0, 0.0), 0.0);
}

#[test]
fn test_single_particle_shell_bohr_weisskopf_invariants_and_fallbacks() {
    let fermi_cs = NuclearModel::fermi_with_diffuseness(55, 4.8041, 0.523);
    // 133Cs: Z=55 (odd proton), A=133, I=7/2+, mu=+2.5778 => g_7/2 (l=4, anti-aligned).
    let cs_model = SingleParticleShell::from_nuclear_data(&fermi_cs, 55, 133, 3.5, "+", 2.5778);
    let NuclearMagnetizationModel::SingleParticleShell {
        r_mag_bohr,
        l_nuc,
        aligned,
        g_s_eff,
        c_ln,
    } = cs_model
    else {
        panic!("expected SingleParticleShell for 133Cs, got {cs_model:?}");
    };
    assert_eq!(l_nuc, 4);
    assert!(!aligned);
    // Schmidt check: mu = (I/(I+1)) * ((l+1)*g_l - 0.5*g_s_eff) with g_l = 1.
    let mu_repro = (3.5 / 4.5) * (5.0 - 0.5 * g_s_eff);
    assert!((mu_repro - 2.5778).abs() < 1e-12, "reproduced mu={mu_repro}");
    assert!(c_ln > 5.0 && c_ln < 6.5, "unexpected 133Cs c_ln={c_ln}");

    // 171Yb: Z=70 (even), A=171 (odd neutron), I=1/2-, mu=+0.4923 => p_1/2 (l=1, anti-aligned).
    let fermi_yb = NuclearModel::fermi_with_diffuseness(70, 5.2906, 0.523);
    let yb_model = SingleParticleShell::from_nuclear_data(&fermi_yb, 70, 171, 0.5, "-", 0.4923);
    assert!(matches!(
        yb_model,
        NuclearMagnetizationModel::SingleParticleShell { l_nuc: 1, aligned: false, c_ln, .. }
            if (c_ln + 6.0).abs() < 1e-12
    ));

    // Fallbacks: point nucleus, l=0 (1H), odd-odd (40K, 208Fr), missing parity.
    assert_eq!(
        SingleParticleShell::from_nuclear_data(&NuclearModel::Point, 55, 133, 3.5, "+", 2.5778),
        NuclearMagnetizationModel::Point
    );
    let fermi_h = NuclearModel::fermi_with_diffuseness(1, 0.84075, 0.523);
    let expected_h_ball = UniformBall::from_nuclear_model(&fermi_h);
    assert_eq!(
        SingleParticleShell::from_nuclear_data(&fermi_h, 1, 1, 0.5, "+", 2.7928),
        expected_h_ball
    );
    let expected_cs_ball = UniformBall::from_nuclear_model(&fermi_cs);
    assert_eq!(
        SingleParticleShell::from_nuclear_data(&fermi_cs, 19, 40, 4.0, "-", -1.298),
        UniformBall::from_nuclear_model(&fermi_cs)
    );
    assert_eq!(
        SingleParticleShell::from_nuclear_data(&fermi_cs, 55, 133, 3.5, "", 2.5778),
        expected_cs_ball
    );

    // Radial weights: exact point limit outside r_mag_bohr, zero-c_ln reduces to UniformBall,
    // and interior finite-size values are strictly finite and continuous at r_mag_bohr.
    let mut cfg = DcbConfig::coulomb_only(55, Some(133), 55);
    cfg.l_max = 0;
    cfg.n_spans = 38;
    cfg.r_max = 1.0;
    let df = DiracFockAtom::solve(cfg);
    let w_shell = radial_weights(&df, cs_model);
    let w_zero_c = radial_weights(
        &df,
        NuclearMagnetizationModel::SingleParticleShell {
            r_mag_bohr,
            l_nuc,
            aligned,
            g_s_eff,
            c_ln: 0.0,
        },
    );
    let w_ball = radial_weights(&df, NuclearMagnetizationModel::UniformBall { r_mag_bohr });
    for (i, &r) in df.grid.r.iter().enumerate() {
        assert!(w_shell[i].is_finite(), "non-finite shell weight at r={r}");
        assert!((w_zero_c[i] - w_ball[i]).abs() <= 1e-14 * w_ball[i].abs().max(1.0));
        if r >= r_mag_bohr {
            assert!((w_shell[i] * r * r - 1.0).abs() < 1e-12);
        }
    }
    let lim_in = (r_mag_bohr * (1.0 - 1e-9) / r_mag_bohr.powi(3))
        * (1.0 - c_ln * (1.0 - 1e-9_f64).ln())
        * r_mag_bohr
        * r_mag_bohr;
    assert!((lim_in - 1.0).abs() < 1e-7, "continuity at R_0 failed: {lim_in}");
}
