use fugu::constants::HA_TO_CM;
use fugu::dcb::qed::{QedConfig, QedModel};
use fugu::{BreitMode, DcbConfig, DiracFockAtom};

#[test]
fn test_lithium_df_and_breit_fine_structure_match_published_sign_and_magnitude() {
    // Johnson et al. (2008) Table I: Li signed DF (2s, 2p1/2, 2p3/2) = (-43087.3, -28232.9, -28232.3) cm^-1
    // First-order Breit B^(1) = (+1.16, +0.61, +0.31) cm^-1 => FS shift = -0.30 cm^-1
    // Pernpointner & Schwerdtfeger Table 3: DF FS = +0.56 cm^-1, Breit FS shift = -0.32 cm^-1
    let mut cfg = DcbConfig::coulomb_only(3, Some(7), 1);
    cfg.l_max = 1;
    cfg.n_spans = 40;
    cfg.r_max = 45.0;
    let df = DiracFockAtom::solve(cfg.clone());

    let s2 = df.lowest_valence(0, 0.5).unwrap();
    let p1 = df.lowest_valence(1, 0.5).unwrap();
    let p3 = df.lowest_valence(1, 1.5).unwrap();

    let e2s = s2.energy_au * HA_TO_CM;
    let e2p1 = p1.energy_au * HA_TO_CM;
    let e2p3 = p3.energy_au * HA_TO_CM;
    let fs_df = e2p3 - e2p1;

    assert!((e2s - (-43087.3)).abs() < 1.5, "Li 2s DF = {e2s:.2} cm^-1 (ref -43087.3)");
    assert!((e2p1 - (-28232.9)).abs() < 1.5, "Li 2p1/2 DF = {e2p1:.2} cm^-1 (ref -28232.9)");
    assert!((e2p3 - (-28232.3)).abs() < 1.5, "Li 2p3/2 DF = {e2p3:.2} cm^-1 (ref -28232.3)");
    assert!((fs_df - 0.56).abs() < 0.04, "Li 2p DF FS = {fs_df:.4} cm^-1 (ref +0.56)");

    // First-order Breit shifts B^(1)
    let b2s = df.frozen_breit_shift_au(s2, BreitMode::FullStaticBreit) * HA_TO_CM;
    let b2p1 = df.frozen_breit_shift_au(p1, BreitMode::FullStaticBreit) * HA_TO_CM;
    let b2p3 = df.frozen_breit_shift_au(p3, BreitMode::FullStaticBreit) * HA_TO_CM;
    let dfs_b1 = b2p3 - b2p1;

    assert!((b2s - 1.16).abs() < 0.08, "Li 2s B^(1) = {b2s:+.3} cm^-1 (ref +1.16)");
    assert!((b2p1 - 0.61).abs() < 0.06, "Li 2p1/2 B^(1) = {b2p1:+.3} cm^-1 (ref +0.61)");
    assert!((b2p3 - 0.31).abs() < 0.06, "Li 2p3/2 B^(1) = {b2p3:+.3} cm^-1 (ref +0.31)");
    assert!(
        dfs_b1 < -0.25 && dfs_b1 > -0.36,
        "Li 2p Breit FS shift = {dfs_b1:+.4} cm^-1 (ref -0.30 to -0.32)"
    );

    // Relaxed self-consistent DFB check
    let mut cfg_b = cfg;
    cfg_b.breit_mode = BreitMode::FullStaticBreit;
    cfg_b.breit_in_scf = true;
    let dfb = DiracFockAtom::solve(cfg_b);
    let fs_dfb = (dfb.lowest_valence(1, 1.5).unwrap().energy_au
        - dfb.lowest_valence(1, 0.5).unwrap().energy_au)
        * HA_TO_CM;
    let dfs_relaxed = fs_dfb - fs_df;
    assert!(
        (dfs_relaxed - (-0.32)).abs() < 0.04,
        "Li 2p relaxed Breit FS shift = {dfs_relaxed:+.4} cm^-1 (ref -0.32)"
    );
}

#[test]
fn test_rb_cs_fr_df_breit_and_qed_frozen_and_relaxed_match_primary_tables() {
    // Ginges & Berengut (2015/2016) Tables IV & VI:
    // Signed Coulomb DF (Ha): Rb 5s = -0.139291, Cs 6s = -0.127368, Fr 7s = -0.131076
    // Uehling (frozen / relaxed):
    //   Rb 5s: -4.648e-6 / -5.114e-6
    //   Cs 6s: -1.054e-5 / -1.160e-5
    //   Fr 7s: -4.997e-5 / -5.540e-5
    // SE (frozen / relaxed):
    //   Rb 5s: +4.836e-5 / +5.136e-5
    //   Cs 6s: +8.128e-5 / +8.431e-5
    //   Fr 7s: +2.201e-4 / +2.166e-4
    // Pernpointner & Schwerdtfeger Table 3 DF/Breit FS (cm^-1):
    //   Rb: 182.68 / -2.67, Cs: 403.08 / -4.57
    // ampsci Table 6 Cs relaxed DF Breit removal shifts (cm^-1): (-3.2, -7.5, -2.9)
    // Safronova Fr DF (-28767, -18855, -17655) and B^(1) = (+67, +30, +19) cm^-1
    let cases = [
        (37u32, 87u32, -0.139291, -4.648e-6, -5.114e-6, 4.836e-5, 5.136e-5),
        (55u32, 133u32, -0.127368, -1.054e-5, -1.160e-5, 8.128e-5, 8.431e-5),
        (87u32, 223u32, -0.131076, -4.997e-5, -5.540e-5, 2.201e-4, 2.166e-4),
    ];

    for (z, a_num, ref_df, ref_u_fr, ref_u_rel, ref_se_fr, ref_se_rel) in cases {
        let mut cfg = DcbConfig::coulomb_only(z, Some(a_num), 1);
        cfg.l_max = 2;
        cfg.n_spans = 46;
        cfg.r_max = 50.0;
        let df = DiracFockAtom::solve(cfg.clone());
        let vs = df.lowest_valence(0, 0.5).unwrap();
        let e_df = vs.energy_au;
        assert!(
            (e_df - ref_df).abs() < 3.0e-5,
            "Z={z} Coulomb DF s-energy = {e_df:.6} (ref {ref_df:.6})"
        );

        // Frozen Uehling & SE
        let u_fr = df.frozen_qed_shift_au(vs, QedConfig::uehling_only(true));
        let se_fr = df.frozen_qed_shift_au(
            vs,
            QedConfig::self_energy_only(QedModel::GingesBerengut2016, true),
        );
        assert!(
            (u_fr - ref_u_fr).abs() / ref_u_fr.abs() < 0.03,
            "Z={z} Uehling frozen = {u_fr:.4e} (ref {ref_u_fr:.4e})"
        );
        assert!(
            (se_fr - ref_se_fr).abs() / ref_se_fr.abs() < 0.04,
            "Z={z} SE frozen = {se_fr:.4e} (ref {ref_se_fr:.4e})"
        );

        // Relaxed Uehling & SE (in core SCF)
        let mut cfg_u = cfg.clone();
        cfg_u.qed = QedConfig::uehling_only(true);
        cfg_u.qed_in_scf = true;
        let df_u = DiracFockAtom::solve(cfg_u);
        let u_rel = df_u.lowest_valence(0, 0.5).unwrap().energy_au - e_df;
        assert!(
            (u_rel - ref_u_rel).abs() / ref_u_rel.abs() < 0.03,
            "Z={z} Uehling relaxed = {u_rel:.4e} (ref {ref_u_rel:.4e})"
        );

        let mut cfg_se = cfg.clone();
        cfg_se.qed = QedConfig::self_energy_only(QedModel::GingesBerengut2016, true);
        cfg_se.qed_in_scf = true;
        let df_se = DiracFockAtom::solve(cfg_se);
        let se_rel = df_se.lowest_valence(0, 0.5).unwrap().energy_au - e_df;
        assert!(
            (se_rel - ref_se_rel).abs() / ref_se_rel.abs() < 0.05,
            "Z={z} SE relaxed = {se_rel:.4e} (ref {ref_se_rel:.4e})"
        );

        // Cs relaxed Breit check & Fr B^(1) check
        if z == 55 {
            let mut cfg_b = cfg.clone();
            cfg_b.breit_mode = BreitMode::FullStaticBreit;
            cfg_b.breit_in_scf = true;
            let dfb = DiracFockAtom::solve(cfg_b);
            // Removal energy shift delta I = -(E_DFB - E_DF)
            let di_s = -(dfb.lowest_valence(0, 0.5).unwrap().energy_au - e_df) * HA_TO_CM;
            let di_p1 = -(dfb.lowest_valence(1, 0.5).unwrap().energy_au
                - df.lowest_valence(1, 0.5).unwrap().energy_au)
                * HA_TO_CM;
            let di_p3 = -(dfb.lowest_valence(1, 1.5).unwrap().energy_au
                - df.lowest_valence(1, 1.5).unwrap().energy_au)
                * HA_TO_CM;
            assert!(
                (di_s - (-3.2)).abs() < 0.6,
                "Cs 6s relaxed Breit dI = {di_s:+.2} cm^-1 (ampsci: -3.2)"
            );
            assert!(
                (di_p1 - (-7.5)).abs() < 0.6,
                "Cs 6p1/2 relaxed Breit dI = {di_p1:+.2} cm^-1 (ampsci: -7.5)"
            );
            assert!(
                (di_p3 - (-2.9)).abs() < 0.6,
                "Cs 6p3/2 relaxed Breit dI = {di_p3:+.2} cm^-1 (ampsci: -2.9)"
            );
        }
        if z == 87 {
            let p1 = df.lowest_valence(1, 0.5).unwrap();
            let p3 = df.lowest_valence(1, 1.5).unwrap();
            let b1_s = df.frozen_breit_shift_au(vs, BreitMode::FullStaticBreit) * HA_TO_CM;
            let b1_p1 = df.frozen_breit_shift_au(p1, BreitMode::FullStaticBreit) * HA_TO_CM;
            let b1_p3 = df.frozen_breit_shift_au(p3, BreitMode::FullStaticBreit) * HA_TO_CM;
            assert!((b1_s - 67.0).abs() < 5.0, "Fr 7s B^(1) = {b1_s:+.2} cm^-1 (ref +67)");
            assert!((b1_p1 - 30.0).abs() < 4.0, "Fr 7p1/2 B^(1) = {b1_p1:+.2} cm^-1 (ref +30)");
            assert!((b1_p3 - 19.0).abs() < 4.0, "Fr 7p3/2 B^(1) = {b1_p3:+.2} cm^-1 (ref +19)");
        }
    }
}
