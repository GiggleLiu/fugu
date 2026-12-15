use super::*;
#[test]
fn test_kozhedub_u238_fermi_parameters_and_potential_match_exact_limits() {
    // Kozhedub et al. (2008) spherical 238U: r_rms = 5.8569 fm, a = 0.50 fm => b = 7.1704 fm
    let nuc = NuclearModel::fermi_with_diffuseness(92, 5.8569, 0.50);
    let NuclearModel::Fermi { b_bohr, r_rms_fm, .. } = nuc else {
        panic!("expected Fermi");
    };
    let b_fm = b_bohr / FM_TO_BOHR;
    assert!(
        (b_fm - 7.1704).abs() < 2.0e-3,
        "238U Fermi half-density radius b = {b_fm:.5} fm (expected ~7.1704 fm)"
    );
    assert!((r_rms_fm - 5.8569).abs() < 1.0e-6);

    // Far outside nucleus: r * V_N(r) -> -Z
    let r_far = 1.0e-2;
    let rv_far = r_far * nuc.potential_au(92, r_far);
    assert!((rv_far + 92.0).abs() < 1.0e-11, "r*V_N(r_far) = {rv_far}");

    // Convolution of -Z/u reproduces V_N(r) identically
    for &r_test in &[0.0, 0.5 * b_bohr, b_bohr, 2.0 * b_bohr, 1.0e-3] {
        let v_direct = nuc.potential_au(92, r_test);
        let v_conv = nuc.convolve_scalar(92, r_test, |u| -92.0 / u);
        let rel = (v_direct - v_conv).abs() / v_direct.abs();
        assert!(
            rel < 1.0e-10,
            "convolution mismatch at r={r_test:.3e}: direct={v_direct:.12e} conv={v_conv:.12e} rel={rel:.2e}"
        );
    }
}

#[test]
fn test_nucleus_point_light_fallback_explicit_and_unlisted_isotopes() {
    // Point nucleus exact -Z/r
    assert!((NuclearModel::Point.potential_au(19, 0.25) + 76.0).abs() < 1.0e-14);

    // Light nucleus (1H, CODATA 2022 r_rms = 0.84075 fm < default t = 2.3 fm) triggers small-a fallback cleanly
    let h1 = NuclearModel::standard_fermi(1, Some(1));
    let NuclearModel::Fermi { r_rms_fm, a_bohr, .. } = h1 else {
        panic!("expected Fermi");
    };
    assert!((r_rms_fm - 0.84075).abs() < 1.0e-5, "1H r_rms={r_rms_fm}");
    assert!(a_bohr > 0.0 && h1.potential_au(1, 0.0) < 0.0);

    // Explicit (b_fm, a_fm) constructor recovers Kozhedub U-238 r_rms
    let u_exp = NuclearModel::fermi_explicit(92, 7.1704, 0.50);
    let NuclearModel::Fermi { r_rms_fm: r_u, .. } = u_exp else {
        panic!("expected Fermi");
    };
    assert!((r_u - 5.8569).abs() < 2.0e-3, "explicit U-238 r_rms={r_u}");

    // Tabulated dominant & reference isotopes vs explicit unlisted isotope fallback (135Cs)
    assert!((default_r_rms_fm(20, Some(40)) - 3.4776).abs() < 1.0e-12);
    assert!((default_r_rms_fm(20, Some(48)) - 3.4771).abs() < 1.0e-12);
    assert!((default_r_rms_fm(80, Some(200)) - 5.4551).abs() < 1.0e-12);
    assert!((default_r_rms_fm(87, Some(212)) - 5.5915).abs() < 1.0e-12);
    assert!((default_r_rms_fm(87, Some(223)) - 5.6951).abs() < 1.0e-12);
    assert!((default_r_rms_fm(88, Some(226)) - 5.7211).abs() < 1.0e-12);
    assert_eq!(default_r_rms_unc_fm(20, Some(48)), Some(0.0020));
    assert_eq!(default_r_rms_unc_fm(87, Some(212)), Some(0.0177));
    assert_eq!(default_r_rms_unc_fm(87, Some(223)), Some(0.0178));
    assert_eq!(default_r_rms_unc_fm(88, Some(226)), Some(0.0288));
    assert_eq!(default_r_rms_unc_fm(55, Some(135)), None);
    let cs135 = default_r_rms_fm(55, Some(135));
    let cs135_expected = 0.836 * 135.0_f64.cbrt() + 0.57;
    assert!((cs135 - cs135_expected).abs() < 1.0e-12);
}
