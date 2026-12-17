use super::*;

#[test]
fn test_qed_wichmann_kroll_gb2016_and_magnetic_form_factor_behave_physically() {
    // 1. Wichmann-Kroll potential is positive (repulsive) and scales as (Z alpha)^3 relative to -Z/r
    let wk_cs = wichmann_kroll_point_au(55, 1.0e-3);
    let wk_u = wichmann_kroll_point_au(92, 1.0e-3);
    assert!(wk_cs > 0.0 && wk_u > wk_cs, "WK potential: Cs={wk_cs:.3e} U={wk_u:.3e}");

    // 2. Ginges-Berengut (2016) Eq. (7): A_d = 0, B_d = 0.056 + 0.050*Za + 0.195*(Za)^2, and 0 for l >= 3
    let za_cs = 55.0 * ALPHA_FS;
    assert_eq!(fg_a_coeff(55, 2, QedModel::GingesBerengut2016), 0.0);
    assert_eq!(fg_a_coeff(55, 3, QedModel::GingesBerengut2016), 0.0);
    assert!(
        (fg_b_coeff(55, 2, QedModel::GingesBerengut2016)
            - (0.056 + 0.050 * za_cs + 0.195 * za_cs * za_cs))
            .abs()
            < 1.0e-14
    );
    assert_eq!(fg_b_coeff(55, 3, QedModel::GingesBerengut2016), 0.0);

    // 3. Magnetic form factor has correct sign and finite-nucleus GB2016 grid build works
    let nuc = NuclearModel::standard_fermi(55, Some(133));
    let vm = magnetic_v_offdiag_au(55, nuc, true, 1.0e-2);
    assert!(vm.is_finite() && vm < 0.0, "V_mag(Z=55, r=1e-2) = {vm:.3e}");
    let grid = BSplineGrid::new_sinh(10.0, 12, 7, 9, 0.4 * nuc.radius_scale_bohr());
    let qed_cfg_gb = QedConfig { model: QedModel::GingesBerengut2016, ..QedConfig::default() };
    let qed_gb = QedPotentialsOnGrid::build(55, nuc, qed_cfg_gb, &grid);
    assert!(qed_gb.v_vp_scalar.iter().any(|&x| x != 0.0));
    assert!(qed_gb.v_mag_offdiag.iter().any(|&x| x < 0.0));
    assert!(qed_gb.v_high_unit.iter().any(|&x| x != 0.0));
    assert!(qed_gb.v_low_unit.iter().any(|&x| x != 0.0));
}
