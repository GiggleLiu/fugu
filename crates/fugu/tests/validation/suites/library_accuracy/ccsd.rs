use fugu::dcb::all_order::{run_tier1_monovalent, CoulombSpace, LccsdConfig};
use fugu::{DcbConfig, DiracFockAtom};

#[test]
fn test_tier1_ab_initio_li7_matches_experiment_and_johnson2008() {
    use fugu::constants::HA_TO_CM;

    let mut df_cfg = DcbConfig::standard(3, Some(7), 1);
    df_cfg.r_max = 45.0;
    df_cfg.n_spans = 32;
    df_cfg.order_k = 7;
    df_cfg.n_gauss = 9;
    df_cfg.l_max = 4;
    let df = DiracFockAtom::solve(df_cfg);

    let lcc_cfg = LccsdConfig {
        breit_mode: Default::default(),
        l_max: 4,
        n_virt_per_kappa: 20,
        k_max: 8,
        kernel_rank_tol: 1.0e-10,
        max_iters: 30,
        tol: 1.0e-6,
        mixing: 0.65,
        core_min_energy_au: None,
        ..Default::default()
    };
    let sum = run_tier1_monovalent(&df, &lcc_cfg);

    let i_s = -sum.e_s_sd_au * HA_TO_CM;
    let fs = (sum.e_p3_sd_au - sum.e_p1_sd_au) * HA_TO_CM;
    let d1 = sum.d1.d_sd_au.abs();
    let d2 = sum.d2.d_sd_au.abs();

    // NIST 7Li: I(2s) = 43487.15 cm^-1, FS(2p) = 0.335 cm^-1
    // Johnson et al. (2008): |D1| = 3.317, |D2| = 4.691 e a0, alpha_0 = 164.11 a0^3
    assert!((i_s - 43487.15).abs() < 10.0, "7Li ab initio I(2s) = {i_s:.2} cm^-1 (NIST 43487.15)");
    assert!((fs - 0.335).abs() < 0.03, "7Li ab initio FS(2p) = {fs:.4} cm^-1 (NIST 0.335)");
    assert!(
        (d1 - 3.317).abs() / 3.317 < 0.003,
        "7Li ab initio D1 = {d1:.4} e a0 (Johnson 2008 3.317)"
    );
    assert!(
        (d2 - 4.691).abs() / 4.691 < 0.003,
        "7Li ab initio D2 = {d2:.4} e a0 (Johnson 2008 4.691)"
    );
    assert!(sum.lccsd_converged, "7Li LCCSD did not converge");
}

#[test]
fn test_tier1_ion_be_plus_and_frozen_deep_core_cutoff() {
    use fugu::constants::HA_TO_CM;

    // 1. 9Be+ (Z=4, Z_net=2): NIST I(2s) = 146882.86 cm^-1, FS(2p) = 6.576 cm^-1, alpha_0 ~ 24.49 a0^3
    let mut be_cfg = DcbConfig::standard(4, Some(9), 2);
    be_cfg.r_max = 35.0;
    be_cfg.n_spans = 24;
    be_cfg.order_k = 7;
    be_cfg.n_gauss = 9;
    be_cfg.l_max = 3;
    let df_be = DiracFockAtom::solve(be_cfg);
    assert!(df_be.scf_converged);
    let lcc_be = LccsdConfig {
        breit_mode: Default::default(),
        l_max: 3,
        n_virt_per_kappa: 16,
        k_max: 6,
        kernel_rank_tol: 1.0e-10,
        max_iters: 30,
        tol: 1.0e-6,
        mixing: 0.65,
        core_min_energy_au: None,
        ..Default::default()
    };
    let sum_be = run_tier1_monovalent(&df_be, &lcc_be);
    assert!(sum_be.lccsd_converged);
    let i_s_be = -sum_be.e_s_sd_au * HA_TO_CM;
    let fs_be = (sum_be.e_p3_sd_au - sum_be.e_p1_sd_au) * HA_TO_CM;
    assert!(
        (i_s_be - 146882.86).abs() / 146882.86 < 0.002,
        "9Be+ I(2s) = {i_s_be:.2} cm^-1 (NIST 146882.86)"
    );
    assert!((fs_be - 6.576).abs() < 0.15, "9Be+ FS(2p) = {fs_be:.4} cm^-1 (NIST 6.576)");
    assert!(
        (sum_be.alpha0_sd_au - 24.49).abs() / 24.49 < 0.015,
        "9Be+ alpha_0 = {:.3} a0^3 (ref 24.49)",
        sum_be.alpha0_sd_au
    );

    // 2. 23Na with core_min_energy_au = Some(-10.0) freezes 1s (~ -40.5 Ha) and correlates 2s, 2p1/2, 2p3/2
    let mut na_cfg = DcbConfig::coulomb_only(11, Some(23), 1);
    na_cfg.r_max = 40.0;
    na_cfg.n_spans = 22;
    na_cfg.order_k = 7;
    na_cfg.n_gauss = 9;
    na_cfg.l_max = 2;
    let df_na = DiracFockAtom::solve(na_cfg);
    let lcc_na = LccsdConfig {
        breit_mode: Default::default(),
        l_max: 2,
        n_virt_per_kappa: 12,
        k_max: 4,
        kernel_rank_tol: 1.0e-10,
        max_iters: 30,
        tol: 1.0e-6,
        mixing: 0.65,
        core_min_energy_au: Some(-10.0),
        ..Default::default()
    };
    let cs_na = CoulombSpace::build(&df_na, &lcc_na);
    assert_eq!(
        cs_na.core_indices.len(),
        3,
        "core_min_energy_au=-10 Ha on 23Na should exclude 1s and keep (2s, 2p1/2, 2p3/2)"
    );
    let sum_na = run_tier1_monovalent(&df_na, &lcc_na);
    assert!(sum_na.lccsd_converged);
    let i_s_na = -sum_na.e_s_sd_au * HA_TO_CM;
    // NIST 23Na I(3s) = 41449.45 cm^-1 (l_max=2 small test within ~1.5%)
    assert!(
        (i_s_na - 41449.45).abs() / 41449.45 < 0.02,
        "23Na (frozen 1s) I(3s) = {i_s_na:.2} cm^-1 (NIST 41449.45)"
    );
}

#[test]
fn test_beryllium_correlated_breit_fine_structure_matches_nist() {
    use fugu::dcb::breit::BreitMode;
    use fugu::dcb::qed::QedConfig;
    use fugu::{compute_cc_properties, CcConfig};

    let make_cfg = |breit| CcConfig {
        z: 4,
        mass_number: Some(9),
        l_max: 2,
        n_fno: 6,
        n_spans: 28,
        r_max: Some(32.0),
        core_min_energy_au: -50.0,
        breit,
        qed: QedConfig::none(),
        include_polarizability: false,
        use_dea: true,
        ..Default::default()
    };
    let intervals = |breit| -> [f64; 2] {
        let rep = compute_cc_properties(&make_cfg(breit)).expect("Be DEA-CCSD");
        let energy = |j: f64| {
            rep.states
                .iter()
                .find(|s| s.parity == 1 && (s.j - j).abs() < 1e-6 && s.root_index == 0)
                .expect("3P_J root")
                .energy_cm
        };
        [energy(1.0) - energy(0.0), energy(2.0) - energy(1.0)]
    };

    let coulomb = intervals(BreitMode::None);
    let full = intervals(BreitMode::FullStaticBreit);
    // NIST Be I 2s2p 3P intervals: 3P1-3P0 = 0.645 cm^-1, 3P2-3P1 = 2.345 cm^-1 (ratio 3.636).
    let experiment = [0.645, 2.345];
    for i in 0..2 {
        assert!(
            (full[i] - experiment[i]).abs() < (coulomb[i] - experiment[i]).abs(),
            "interval {i}: full Breit {:.4} should improve on Coulomb {:.4} (NIST {:.4})",
            full[i],
            coulomb[i],
            experiment[i]
        );
    }
    let ratio = full[1] / full[0];
    assert!(
        (ratio - 3.636).abs() < 0.35,
        "Be 2s2p 3P non-Lande ratio = {ratio:.3} (NIST 3.636, pure Lande 2.000)"
    );
}
