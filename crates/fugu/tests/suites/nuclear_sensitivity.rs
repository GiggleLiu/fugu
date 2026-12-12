use fugu::{
    compute_nuclear_radius_sensitivity, default_r_rms_unc_fm, DcbConfig, DiracFockAtom,
    NuclearModel,
};

#[test]
fn test_nuclear_radius_sensitivity_rejects_unlisted_and_point_nuclei() {
    let mut cfg = DcbConfig::standard(19, Some(39), 1);
    cfg.r_max = 16.0;
    cfg.n_spans = 9;
    cfg.order_k = 6;
    cfg.n_gauss = 7;
    cfg.l_max = 1;
    let potassium = DiracFockAtom::solve(cfg);
    let sens = compute_nuclear_radius_sensitivity(&potassium, Some(39))
        .expect("39K must return AM2013 nuclear-radius sensitivity");
    let radius_uncertainty = default_r_rms_unc_fm(19, Some(39)).unwrap();
    assert!((sens.r_rms_unc_fm - radius_uncertainty).abs() < 1.0e-9);
    assert!(
        sens.di_s_cm < 0.0 && sens.sigma_i_s_cm > 1.0e-5 && sens.sigma_i_s_cm < 0.1,
        "39K nuclear-radius shift dI_s = {:+.6} cm^-1",
        sens.di_s_cm
    );
    assert!(
        compute_nuclear_radius_sensitivity(&potassium, Some(99)).is_none(),
        "unlisted isotope must return None"
    );

    let mut point_cfg = DcbConfig::coulomb_only(3, Some(7), 1);
    point_cfg.nuclear = NuclearModel::Point;
    point_cfg.r_max = 12.0;
    point_cfg.n_spans = 8;
    point_cfg.l_max = 1;
    let point = DiracFockAtom::solve(point_cfg);
    assert!(default_r_rms_unc_fm(3, Some(7)).is_some());
    assert!(compute_nuclear_radius_sensitivity(&point, Some(7)).is_none());
}
