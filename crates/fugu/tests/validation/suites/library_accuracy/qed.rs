use fugu::constants::{ALPHA_FS, C_AU};
use fugu::dcb::bspline::{solve_one_electron_dirac, BSplineGrid};
use fugu::dcb::qed::{QedConfig, QedModel, QedPotentialsOnGrid};
use fugu::NuclearModel;
use std::f64::consts::PI;

#[test]
fn test_ginges_berengut_hydrogenic_z11_3d_matches_published_f_values() {
    // Ginges & Berengut (2016), Phys. Rev. A 93, 052509, Table I (FGRP).
    let tiny_na = NuclearModel::fermi_with_diffuseness(11, 0.02, 0.004);
    let grid = BSplineGrid::new_sinh(8.0, 56, 8, 12, 0.3 * tiny_na.radius_scale_bohr());
    let config = QedConfig::self_energy_only(QedModel::GingesBerengut2016, false);
    let qed = QedPotentialsOnGrid::build(11, NuclearModel::Point, config, &grid);
    let scale = (ALPHA_FS / PI) * (11.0 * ALPHA_FS).powi(4) * (C_AU * C_AU) / 27.0;
    for (label, kappa, expected) in [("3d3/2", 2, -0.0416), ("3d5/2", -3, 0.0419)] {
        let (basis, states) = solve_one_electron_dirac(11, tiny_na, kappa, &grid);
        let h_qed = qed.build_channel_matrix(&grid, &basis);
        let c = &states[0].coeffs;
        let de: f64 = (0..c.len())
            .map(|i| (0..c.len()).map(|j| c[i] * h_qed[(i, j)] * c[j]).sum::<f64>())
            .sum();
        let actual = de / scale;
        assert!(
            (actual - expected).abs() < 2.0e-3,
            "Z=11 {label} GB2016 F = {actual:.6} (published Table I FGRP: {expected:+.4})"
        );
    }
}

#[test]
fn test_flambaum_ginges_hydrogenic_z11_n2_matches_published_f_values() {
    // Ginges & Berengut (2016) Table I / Flambaum & Ginges (2005):
    // Z = 11, n = 2 point-Dirac self-energy F = (delta E_SE) / ((alpha/pi) * (Z alpha)^4 * c^2 / n^3)
    // Published radiative-potential values: 2s = +4.7878, 2p1/2 = -0.0796, 2p3/2 = +0.1656
    let z = 11u32;
    let tiny_nuc = NuclearModel::fermi_with_diffuseness(z, 0.02, 0.004);
    let grid = BSplineGrid::new_sinh(4.0, 56, 8, 12, 0.3 * tiny_nuc.radius_scale_bohr());
    let qed_cfg = QedConfig::self_energy_only(QedModel::FlambaumGinges2005, false);
    let qed = QedPotentialsOnGrid::build(z, NuclearModel::Point, qed_cfg, &grid);

    let za = (z as f64) * ALPHA_FS;
    let scale = (ALPHA_FS / PI) * za.powi(4) * (C_AU * C_AU) / 8.0; // n = 2 -> n^3 = 8

    let eval_f = |kappa: i32, idx: usize| -> f64 {
        let (basis, states) = solve_one_electron_dirac(z, tiny_nuc, kappa, &grid);
        let h_qed = qed.build_channel_matrix(&grid, &basis);
        let c = &states[idx].coeffs;
        let de: f64 = (0..c.len())
            .map(|i| (0..c.len()).map(|j| c[i] * h_qed[(i, j)] * c[j]).sum::<f64>())
            .sum();
        de / scale
    };

    let f_2s = eval_f(-1, 1);
    let f_2p1 = eval_f(1, 0);
    let f_2p3 = eval_f(-2, 0);

    assert!((f_2s - 4.7878).abs() < 5.0e-3, "Z=11 2s F = {f_2s:.6} (published FG: 4.7878)");
    assert!(
        (f_2p1 - (-0.0796)).abs() < 2.0e-3,
        "Z=11 2p1/2 F = {f_2p1:.6} (published FG: -0.0796)"
    );
    assert!((f_2p3 - 0.1656).abs() < 2.0e-3, "Z=11 2p3/2 F = {f_2p3:.6} (published FG: +0.1656)");
}
