use fugu::constants::{CM_TO_GHZ, HA_TO_CM};
use fugu::{
    compute_ab_initio_ritz_table_direct_bloch_cc, default_r_rms_fm, default_r_rms_unc_fm,
    BreitMode, DcbConfig, DiracFockAtom, DirectBlochCcConfig, NuclearModel, QedConfig, QedModel,
    SigmaInfConfig, SigmaInfEngine,
};

#[test]
#[ignore]
fn test_nuclear_radius_sensitivity_and_bloch_catalog() {
    // 1. Exact grid-matched 4c finite-size, Breit, QED, and finite-difference dI_s/dr_rms * sigma(r_rms)
    //    for 223Fr (5.6951 +- 0.0178 fm) and 226Ra+ (5.7211 +- 0.0288 fm), using IAEA AM2013 radii.
    let targets = [
        ("223Fr", 87u32, 223u32, 1u32, 32848.872_f64),
        ("226Ra+", 88u32, 226u32, 2u32, 81842.5_f64),
    ];
    for &(name, z, a, z_net, i_expt_cm) in &targets {
        let r_rms = default_r_rms_fm(z, Some(a));
        let r_unc = default_r_rms_unc_fm(z, Some(a)).expect("AM2013 uncertainty");
        let mut base = DcbConfig::standard(z, Some(a), z_net);
        base.r_max = 45.0 / (z_net as f64).powf(0.45);
        base.n_spans = 36;
        base.order_k = 8;
        base.n_gauss = 9;
        base.l_max = 6;
        let df_full = DiracFockAtom::solve(base.clone());
        let grid = df_full.grid.clone();

        let energies = |df: &DiracFockAtom| -> (f64, f64) {
            let s = df.lowest_valence(0, 0.5).unwrap().energy_au;
            let p1 = df.lowest_valence(1, 0.5).unwrap().energy_au;
            let p3 = df.lowest_valence(1, 1.5).unwrap().energy_au;
            (-s * HA_TO_CM, (p3 - p1) * HA_TO_CM)
        };

        let mut cfg_pt = base.clone();
        cfg_pt.nuclear = NuclearModel::Point;
        cfg_pt.breit_mode = BreitMode::None;
        cfg_pt.breit_in_scf = false;
        cfg_pt.qed = QedConfig::none();
        cfg_pt.qed_in_scf = false;
        let (i_pt, fs_pt) = energies(&DiracFockAtom::solve_on_grid(cfg_pt, grid.clone()));

        let mut cfg_fdc = base.clone();
        cfg_fdc.breit_mode = BreitMode::None;
        cfg_fdc.breit_in_scf = false;
        cfg_fdc.qed = QedConfig::none();
        cfg_fdc.qed_in_scf = false;
        let (i_fdc, fs_fdc) = energies(&DiracFockAtom::solve_on_grid(cfg_fdc, grid.clone()));

        let mut cfg_gaunt = base.clone();
        cfg_gaunt.breit_mode = BreitMode::GauntOnly;
        cfg_gaunt.qed = QedConfig::none();
        cfg_gaunt.qed_in_scf = false;
        let (i_gaunt, fs_gaunt) = energies(&DiracFockAtom::solve_on_grid(cfg_gaunt, grid.clone()));

        let mut cfg_br = base.clone();
        cfg_br.qed = QedConfig::none();
        cfg_br.qed_in_scf = false;
        let (i_br, fs_br) = energies(&DiracFockAtom::solve_on_grid(cfg_br, grid.clone()));

        let (i_fg, fs_fg) = energies(&df_full);

        let mut cfg_gb = base.clone();
        cfg_gb.qed.model = QedModel::GingesBerengut2016;
        let (i_gb, fs_gb) = energies(&DiracFockAtom::solve_on_grid(cfg_gb, grid.clone()));
        eprintln!(
            "RAW {name}: i_pt={i_pt:.6} i_fdc={i_fdc:.6} i_gaunt={i_gaunt:.6} i_br={i_br:.6} i_fg={i_fg:.6} i_gb={i_gb:.6} | fs_pt={fs_pt:.6} fs_fdc={fs_fdc:.6} fs_gaunt={fs_gaunt:.6} fs_br={fs_br:.6} fs_fg={fs_fg:.6} fs_gb={fs_gb:.6}"
        );

        // Centered finite difference at r_rms +- r_unc (both DF and correlated Sigma^(inf)!)
        let a_fm = 2.3 / (4.0 * 3.0_f64.ln());
        let mut cfg_p = base.clone();
        cfg_p.nuclear = NuclearModel::fermi_with_diffuseness(z, r_rms + r_unc, a_fm);
        let df_p = DiracFockAtom::solve_on_grid(cfg_p, grid.clone());
        let (i_p_df, fs_p_df) = energies(&df_p);

        let mut cfg_m = base.clone();
        cfg_m.nuclear = NuclearModel::fermi_with_diffuseness(z, r_rms - r_unc, a_fm);
        let df_m = DiracFockAtom::solve_on_grid(cfg_m, grid.clone());
        let (i_m_df, fs_m_df) = energies(&df_m);

        let scfg = SigmaInfConfig {
            l_max: 6,
            n_virt_per_kappa: 30,
            n_omega: 12,
            core_min_energy_au: Some(-100.0),
            kernel_rank_tol: 1.0e-10,
            n_brueckner_orbs: 12,
            extrapolate_l_max: false,
            ..SigmaInfConfig::default()
        };
        let eval_corr = |df: &DiracFockAtom| -> (f64, f64) {
            let eng = SigmaInfEngine::build(df, scfg.clone());
            let es = eng.solve_brueckner_state(df, -1, 0).unwrap().e_brueckner_au;
            let ep1 = eng.solve_brueckner_state(df, 1, 0).unwrap().e_brueckner_au;
            let ep3 = eng.solve_brueckner_state(df, -2, 0).unwrap().e_brueckner_au;
            (-es * HA_TO_CM, (ep3 - ep1) * HA_TO_CM)
        };
        let (i_p_c, fs_p_c) = eval_corr(&df_p);
        let (i_m_c, fs_m_c) = eval_corr(&df_m);

        let di_df_unc = 0.5 * (i_p_df - i_m_df).abs();
        let di_c_unc = 0.5 * (i_p_c - i_m_c).abs();
        let dfs_df_unc = 0.5 * (fs_p_df - fs_m_df).abs();
        let dfs_c_unc = 0.5 * (fs_p_c - fs_m_c).abs();

        eprintln!(
            "\n=== {name} (r_rms = {r_rms:.4} +- {r_unc:.4} fm) ===\n\
             FNS (Fermi-Pt)   : dI_s = {:+.3} cm^-1, dFS = {:+.3} cm^-1\n\
             Breit            : dI_s = {:+.3} cm^-1, dFS = {:+.3} cm^-1\n\
             QED FG2005       : dI_s = {:+.3} cm^-1, dFS = {:+.3} cm^-1\n\
             QED GB2016       : dI_s = {:+.3} cm^-1, dFS = {:+.3} cm^-1\n\
             |dI_s/dr|*sig DF : {:.4} cm^-1 ({:.3} GHz, {:.3} ppm of I_s) | dFS DF: {:.4} cm^-1\n\
             |dI_s/dr|*sig Br : {:.4} cm^-1 ({:.3} GHz, {:.3} ppm of I_s) | dI_s/dr = {:.2} cm^-1/fm\n\
             |dFS/dr|*sig  Br : {:.4} cm^-1 ({:.3} GHz)",
            i_fdc - i_pt,
            fs_fdc - fs_pt,
            i_br - i_fdc,
            fs_br - fs_fdc,
            i_fg - i_br,
            fs_fg - fs_br,
            i_gb - i_br,
            fs_gb - fs_br,
            di_df_unc,
            di_df_unc * CM_TO_GHZ,
            1.0e6 * di_df_unc / i_expt_cm,
            dfs_df_unc,
            di_c_unc,
            di_c_unc * CM_TO_GHZ,
            1.0e6 * di_c_unc / i_expt_cm,
            0.5 * (i_p_c - i_m_c) / r_unc,
            dfs_c_unc,
            dfs_c_unc * CM_TO_GHZ,
        );
    }

    // 2. Regenerate 223Fr direct Bloch-QDT (l_cc = 4 and l_cc = 5) with fixed AM2013 radius 5.6951 fm.
    for l_cc in [4usize, 5usize] {
        let bcfg = DirectBlochCcConfig { l_cc, ..DirectBlochCcConfig::default() };
        let tab = compute_ab_initio_ritz_table_direct_bloch_cc(87, Some(223), 1, &[-1], bcfg);
        let s12 = tab.series.values().find(|s| s.l == 0).unwrap();
        let d0 = s12.ritz[0];
        let err = d0 - 5.070670;
        let rel_70 = 2.0 * err.abs() / (70.0_f64 - 5.070670);
        let eb_70_mhz = 3.28984e9_f64 / (70.0_f64 - 5.070670).powi(2) * rel_70;
        eprintln!(
            "[223Fr Bloch-QDT direct-cc l_cc={l_cc}] S1/2 delta_0 = {d0:.6} (err {err:+.6}, 70S rel={rel_70:.3e}, |dE_b|={eb_70_mhz:.2} MHz)"
        );
    }
}
