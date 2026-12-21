//! Production ab initio Tier-1 benchmark (zero empirical `lambda_l` scaling):
//! 4-component Shabaev DKB Dirac-Fock + two-parameter Fermi nucleus + static Breit +
//! Flambaum-Ginges QED radiative potential + 4c TDHF-RPA + all-order LCCSD.
//!
//! Benchmarks:
//! 1. Full Tier-1 (Fermi + DCB + QED + LCCSD) on Li, Ca+, Rb, Sr+, Cs, Ba+, Fr, Ra+
//!    vs NIST ASD and published experiment / all-order benchmarks.
//! 2. With `--paper-json`, also runs grid-matched 4c DF+RPA ablations (Point vs Fermi,
//!    DC vs Gaunt vs Full Static Breit, No-QED vs FG2005 vs GB2016) across all 8 species
//!    plus a Coulomb-only LCCSD control on 7Li and writes `paper/data/fig9_tier1_dcb.json`.
//!
//! Run with:
//!   cargo run --release --example tier1_dcb_bench -- [--coulomb] [--paper-json] [species]

use std::fs;
use std::path::Path;
use std::time::Instant;

use serde::Serialize;

use fugu::constants::HA_TO_CM;
use fugu::dcb::bspline::BSplineGrid;
use fugu::{
    run_tier1_monovalent_ccsdpt, run_tier1_monovalent_with_rpa, BreitMode, DcbConfig,
    DiracFockAtom, LccsdConfig, NuclearModel, QedConfig, QedModel, Rpa4cSolution,
    Tier1CcsdptConfig,
};

struct SpecCase {
    name: &'static str,
    symbol: &'static str,
    z: u32,
    mass_a: u32,
    z_net: u32,
    /// Experimental NIST removal energies (positive, cm^-1) for ground ns, np1/2, np3/2.
    expt_i_s: f64,
    expt_i_p1: f64,
    expt_i_p3: f64,
    /// Primary literature reference D1, D2 (e a0) and static alpha_0 (a0^3).
    ref_d1: f64,
    ref_d2: f64,
    ref_d_kind: &'static str,
    ref_alpha0: f64,
    ref_alpha_kind: &'static str,
    ref_label: &'static str,
}

#[derive(Serialize)]
struct DipoleDecompJson {
    z_df: f64,
    z_core_pol: f64,
    z_brueckner: f64,
    z_higher_and_sr: f64,
    numerator: f64,
    norm_factor: f64,
    d_sd_au: f64,
}

#[derive(Serialize)]
struct PhysicsAblationJson {
    /// Grid-matched 4c DF ionization energy I(ns) in cm^-1 across physics toggles.
    i_s_point_dc_cm: f64,
    i_s_fermi_dc_cm: f64,
    i_s_fermi_gaunt_cm: f64,
    i_s_fermi_breit_cm: f64,
    i_s_fermi_breit_fg2005_cm: f64,
    i_s_fermi_breit_gb2016_cm: f64,
    /// Grid-matched 4c DF fine-structure splitting FS(np) in cm^-1 across physics toggles.
    fs_point_dc_cm: f64,
    fs_fermi_dc_cm: f64,
    fs_fermi_gaunt_cm: f64,
    fs_fermi_breit_cm: f64,
    fs_fermi_breit_fg2005_cm: f64,
    fs_fermi_breit_gb2016_cm: f64,
    /// Extracted relaxed-SCF shifts (cm^-1).
    delta_fns_i_s_cm: f64,
    delta_fns_fs_cm: f64,
    delta_gaunt_i_s_cm: f64,
    delta_gaunt_fs_cm: f64,
    delta_ret_i_s_cm: f64,
    delta_ret_fs_cm: f64,
    delta_breit_i_s_cm: f64,
    delta_breit_fs_cm: f64,
    delta_qed_fg2005_i_s_cm: f64,
    delta_qed_fg2005_fs_cm: f64,
    delta_qed_gb2016_i_s_cm: f64,
    delta_qed_gb2016_fs_cm: f64,
    /// Relative static 4c RPA |D1| shifts (%) from Breit and QED.
    delta_breit_d1_rpa_pct: f64,
    delta_qed_fg2005_d1_rpa_pct: f64,
    delta_qed_gb2016_d1_rpa_pct: f64,
}

#[derive(Serialize)]
struct SpeciesBenchJson {
    name: String,
    symbol: String,
    z: u32,
    mass_a: u32,
    z_net: u32,
    r_rms_fm: f64,
    i_s_df_cm: f64,
    i_p1_df_cm: f64,
    i_p3_df_cm: f64,
    fs_df_cm: f64,
    i_s_sd_cm: f64,
    i_p1_sd_cm: f64,
    i_p3_sd_cm: f64,
    fs_sd_cm: f64,
    expt_i_s_cm: f64,
    expt_i_p1_cm: f64,
    expt_i_p3_cm: f64,
    expt_fs_cm: f64,
    d1: DipoleDecompJson,
    d2: DipoleDecompJson,
    d1_rpa_au: f64,
    d2_rpa_au: f64,
    ref_d1_au: f64,
    ref_d2_au: f64,
    ref_d_kind: String,
    alpha_core_au: f64,
    delta_alpha_vc_au: f64,
    alpha0_sd_au: f64,
    ref_alpha0_au: f64,
    ref_alpha_kind: String,
    ref_label: String,
    scf_converged: bool,
    lccsd_converged: bool,
    df_time_s: f64,
    lccsd_time_s: f64,
    total_time_s: f64,
    i_s_ccsdpt_cm: Option<f64>,
    i_p1_ccsdpt_cm: Option<f64>,
    i_p3_ccsdpt_cm: Option<f64>,
    fs_ccsdpt_cm: Option<f64>,
    d1_ccsdpt_au: Option<f64>,
    d2_ccsdpt_au: Option<f64>,
    alpha0_ccsdpt_au: Option<f64>,
    ccsdpt_time_s: Option<f64>,
    ablation: Option<PhysicsAblationJson>,
}

#[derive(Serialize)]
struct LiCoulombControlJson {
    i_s_coul_sd_cm: f64,
    fs_coul_sd_cm: f64,
    fs_dcb_qed_sd_cm: f64,
    fs_expt_cm: f64,
}

#[derive(Serialize)]
struct Tier1PaperDatasetJson {
    basis: String,
    species: Vec<SpeciesBenchJson>,
    li_coulomb_control: Option<LiCoulombControlJson>,
}

fn df_energies_and_d1_rpa(df: &DiracFockAtom) -> (f64, f64, f64) {
    let vs = df.lowest_valence(0, 0.5).unwrap();
    let vp1 = df.lowest_valence(1, 0.5).unwrap();
    let vp3 = df.lowest_valence(1, 1.5).unwrap();
    let i_s = -vs.energy_au * HA_TO_CM;
    let fs = (vp3.energy_au - vp1.energy_au) * HA_TO_CM;
    let rpa = Rpa4cSolution::solve(df, 1, 0.0);
    let d1_rpa = rpa.reduced_matrix_element(df, vp1, vs).abs();
    (i_s, fs, d1_rpa)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let coulomb_only = args.iter().any(|a| a == "--coulomb");
    let paper_json = args.iter().any(|a| a == "--paper-json");
    let high_precision = args.iter().any(|a| a == "--high-precision");
    let filter = args.iter().find(|a| !a.starts_with("--")).cloned();

    // Primary references consistent with Table tab:unscaled_ablation and published literature:
    // - NIST ASD for all experimental I_s, I_p1/2, I_p3/2, and FS
    // - Miffre 2006 (Expt.) / Johnson 2008 for 7Li; Hettrich 2015 (Expt.) & Safronova 2011 for 40Ca+
    // - Steck / Gregoire 2015 (Expt.) for 87Rb, 133Cs; Safronova 2010 / Roberts 2023 for 88Sr+
    // - Woods 2010 & Snow-Lundeen 2007 (Expt.) for 138Ba+; Simsarian 1998 & Mitroy 2010 for 223Fr
    // - Roberts 2023 & Sahoo 2009 / Pal 2009 for 226Ra+
    let cases = [
        SpecCase {
            name: "7Li",
            symbol: "Li",
            z: 3,
            mass_a: 7,
            z_net: 1,
            expt_i_s: 43487.15,
            expt_i_p1: 28583.49,
            expt_i_p3: 28583.1547,
            ref_d1: 3.317,
            ref_d2: 4.691,
            ref_d_kind: "Expt.",
            ref_alpha0: 164.2,
            ref_alpha_kind: "Expt.",
            ref_label: "NIST / Miffre 2006 / Johnson 2008",
        },
        SpecCase {
            name: "40Ca+",
            symbol: "Ca+",
            z: 20,
            mass_a: 40,
            z_net: 2,
            expt_i_s: 95751.87,
            expt_i_p1: 70560.35,
            expt_i_p3: 70337.46,
            ref_d1: 2.8928,
            ref_d2: 4.093,
            ref_d_kind: "Expt.",
            ref_alpha0: 76.1,
            ref_alpha_kind: "Th.",
            ref_label: "Hettrich 2015 / Safronova 2011",
        },
        SpecCase {
            name: "87Rb",
            symbol: "Rb",
            z: 37,
            mass_a: 87,
            z_net: 1,
            expt_i_s: 33690.81,
            expt_i_p1: 21111.86,
            expt_i_p3: 20874.26,
            ref_d1: 4.231,
            ref_d2: 5.978,
            ref_d_kind: "Expt.",
            ref_alpha0: 320.1,
            ref_alpha_kind: "Expt.",
            ref_label: "Steck / Gregoire 2015",
        },
        SpecCase {
            name: "88Sr+",
            symbol: "Sr+",
            z: 38,
            mass_a: 88,
            z_net: 2,
            expt_i_s: 88965.18,
            expt_i_p1: 65249.28,
            expt_i_p3: 64447.82,
            ref_d1: 3.073,
            ref_d2: 4.343,
            ref_d_kind: "Th.",
            ref_alpha0: 91.3,
            ref_alpha_kind: "Th.",
            ref_label: "Roberts 2023 / Safronova 2010",
        },
        SpecCase {
            name: "133Cs",
            symbol: "Cs",
            z: 55,
            mass_a: 133,
            z_net: 1,
            expt_i_s: 31406.47,
            expt_i_p1: 20228.20,
            expt_i_p3: 19674.16,
            ref_d1: 4.5057,
            ref_d2: 6.335,
            ref_d_kind: "Expt.",
            ref_alpha0: 401.2,
            ref_alpha_kind: "Expt.",
            ref_label: "Rafac / Gregoire 2015",
        },
        SpecCase {
            name: "138Ba+",
            symbol: "Ba+",
            z: 56,
            mass_a: 138,
            z_net: 2,
            expt_i_s: 80686.30,
            expt_i_p1: 60424.74,
            expt_i_p3: 58733.88,
            ref_d1: 3.325,
            ref_d2: 4.702,
            ref_d_kind: "Expt.",
            ref_alpha0: 123.88,
            ref_alpha_kind: "Expt.",
            ref_label: "Woods 2010 / Snow-Lundeen 2007",
        },
        SpecCase {
            name: "223Fr",
            symbol: "Fr",
            z: 87,
            mass_a: 223,
            z_net: 1,
            expt_i_s: 32848.87,
            expt_i_p1: 20611.46,
            expt_i_p3: 18924.89,
            ref_d1: 4.277,
            ref_d2: 5.898,
            ref_d_kind: "Expt.",
            ref_alpha0: 317.8,
            ref_alpha_kind: "Th.",
            ref_label: "Simsarian 1998 / Mitroy 2010",
        },
        SpecCase {
            name: "226Ra+",
            symbol: "Ra+",
            z: 88,
            mass_a: 226,
            z_net: 2,
            expt_i_s: 81842.5,
            expt_i_p1: 60491.2,
            expt_i_p3: 55633.2,
            ref_d1: 3.234,
            ref_d2: 4.491,
            ref_d_kind: "Th.",
            ref_alpha0: 104.54,
            ref_alpha_kind: "Th.",
            ref_label: "Roberts 2023 / Sahoo 2009 (Pal 106.22)",
        },
    ];

    println!("=== Tier-1 Ab Initio 4c DCB+QED+LCCSD Benchmark (zero lambda_l scaling) ===");
    println!(
        "{:<7} {:>8} {:>8} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>6}",
        "Species",
        "I_s(SD)",
        "I_s(Exp)",
        "FS(SD)",
        "FS(Exp)",
        "D1(SD)",
        "D1(Ref)",
        "D2(SD)",
        "D2(Ref)",
        "a0(SD)",
        "a0(Ref)",
        "Time"
    );
    println!("{}", "-".repeat(100));

    let mut records: Vec<SpeciesBenchJson> = Vec::new();
    let mut li_coul_ctrl: Option<LiCoulombControlJson> = None;

    for c in &cases {
        if let Some(ref f) = filter {
            if !c.name.eq_ignore_ascii_case(f) {
                continue;
            }
        }
        let t0 = Instant::now();
        let mut df_cfg = if coulomb_only {
            DcbConfig::coulomb_only(c.z, Some(c.mass_a), c.z_net)
        } else {
            DcbConfig::standard(c.z, Some(c.mass_a), c.z_net)
        };
        df_cfg.r_max = 45.0;
        df_cfg.n_spans = 32;
        df_cfg.order_k = 7;
        df_cfg.n_gauss = 9;
        df_cfg.l_max = 4;
        let first_knot = (0.3 * df_cfg.nuclear.radius_scale_bohr()).clamp(1.0e-6, 1.0e-3);
        let grid = BSplineGrid::new_sinh(
            df_cfg.r_max,
            df_cfg.n_spans,
            df_cfg.order_k,
            df_cfg.n_gauss,
            first_knot,
        );
        let df = DiracFockAtom::solve_on_grid(df_cfg.clone(), grid.clone());
        let t_df = t0.elapsed().as_secs_f64();

        let rpa0 = Rpa4cSolution::solve(&df, 1, 0.0);
        let vs_df = df.lowest_valence(0, 0.5).unwrap();
        let vp1_df = df.lowest_valence(1, 0.5).unwrap();
        let vp3_df = df.lowest_valence(1, 1.5).unwrap();
        let d1_rpa_au = rpa0.reduced_matrix_element(&df, vp1_df, vs_df).abs();
        let d2_rpa_au = rpa0.reduced_matrix_element(&df, vp3_df, vs_df).abs();

        let lcc_cfg = LccsdConfig {
            breit_mode: Default::default(),
            l_max: 4,
            // Take the lowest 20 virtual orbitals per kappa (covering E = -0.2..+2e4 Ha,
            // stopping before ultra-high-energy nuclear-surface splines E > 1e5 Ha).
            n_virt_per_kappa: 20,
            k_max: 8,
            kernel_rank_tol: 1.0e-10,
            max_iters: 30,
            tol: 1.0e-6,
            mixing: 0.65,
            core_min_energy_au: Some(-50.0),
            ..Default::default()
        };
        let t1 = Instant::now();
        let sum = run_tier1_monovalent_with_rpa(&df, &rpa0, &lcc_cfg);
        let t_lcc = t1.elapsed().as_secs_f64();

        let i_s_df = -sum.e_s_df_au * HA_TO_CM;
        let i_p1_df = -sum.e_p1_df_au * HA_TO_CM;
        let i_p3_df = -sum.e_p3_df_au * HA_TO_CM;
        let fs_df = i_p1_df - i_p3_df;

        let i_s = -sum.e_s_sd_au * HA_TO_CM;
        let i_p1 = -sum.e_p1_sd_au * HA_TO_CM;
        let i_p3 = -sum.e_p3_sd_au * HA_TO_CM;
        let fs_sd = i_p1 - i_p3;
        let fs_expt = c.expt_i_p1 - c.expt_i_p3;
        let d1 = sum.d1.d_sd_au.abs();
        let d2 = sum.d2.d_sd_au.abs();

        println!(
            "{:<7} {:>8.1} {:>8.1} {:>7.2} {:>7.2} {:>7.4} {:>7.4} {:>7.4} {:>7.3} {:>7.2} {:>7.2} {:>5.1}s [DF={:.1}s SD={:.1}s {}]",
            c.name,
            i_s,
            c.expt_i_s,
            fs_sd,
            fs_expt,
            d1,
            c.ref_d1,
            d2,
            c.ref_d2,
            sum.alpha0_sd_au,
            c.ref_alpha0,
            t_df + t_lcc,
            t_df,
            t_lcc,
            c.ref_label,
        );

        let ablation = if paper_json && !coulomb_only {
            let mut cfg_pt_dc = df_cfg.clone();
            cfg_pt_dc.nuclear = NuclearModel::Point;
            cfg_pt_dc.breit_mode = BreitMode::None;
            cfg_pt_dc.breit_in_scf = false;
            cfg_pt_dc.qed = QedConfig::none();
            cfg_pt_dc.qed_in_scf = false;
            let (i_pt_dc, fs_pt_dc, _) =
                df_energies_and_d1_rpa(&DiracFockAtom::solve_on_grid(cfg_pt_dc, grid.clone()));

            let mut cfg_f_dc = df_cfg.clone();
            cfg_f_dc.breit_mode = BreitMode::None;
            cfg_f_dc.breit_in_scf = false;
            cfg_f_dc.qed = QedConfig::none();
            cfg_f_dc.qed_in_scf = false;
            let df_f_dc = DiracFockAtom::solve_on_grid(cfg_f_dc, grid.clone());
            let (i_f_dc, fs_f_dc, d1_f_dc) = df_energies_and_d1_rpa(&df_f_dc);

            if c.z == 3 {
                let rpa_c = Rpa4cSolution::solve(&df_f_dc, 1, 0.0);
                let sum_c = run_tier1_monovalent_with_rpa(&df_f_dc, &rpa_c, &lcc_cfg);
                li_coul_ctrl = Some(LiCoulombControlJson {
                    i_s_coul_sd_cm: -sum_c.e_s_sd_au * HA_TO_CM,
                    fs_coul_sd_cm: (sum_c.e_p3_sd_au - sum_c.e_p1_sd_au) * HA_TO_CM,
                    fs_dcb_qed_sd_cm: fs_sd,
                    fs_expt_cm: fs_expt,
                });
            }

            let mut cfg_gaunt = df_cfg.clone();
            cfg_gaunt.breit_mode = BreitMode::GauntOnly;
            cfg_gaunt.breit_in_scf = true;
            cfg_gaunt.qed = QedConfig::none();
            cfg_gaunt.qed_in_scf = false;
            let (i_gaunt, fs_gaunt, _) =
                df_energies_and_d1_rpa(&DiracFockAtom::solve_on_grid(cfg_gaunt, grid.clone()));

            let mut cfg_breit = df_cfg.clone();
            cfg_breit.breit_mode = BreitMode::FullStaticBreit;
            cfg_breit.breit_in_scf = true;
            cfg_breit.qed = QedConfig::none();
            cfg_breit.qed_in_scf = false;
            let (i_breit, fs_breit, d1_breit) =
                df_energies_and_d1_rpa(&DiracFockAtom::solve_on_grid(cfg_breit, grid.clone()));

            let mut cfg_gb = df_cfg.clone();
            cfg_gb.qed.model = QedModel::GingesBerengut2016;
            let (i_gb, fs_gb, d1_gb) =
                df_energies_and_d1_rpa(&DiracFockAtom::solve_on_grid(cfg_gb, grid.clone()));

            Some(PhysicsAblationJson {
                i_s_point_dc_cm: i_pt_dc,
                i_s_fermi_dc_cm: i_f_dc,
                i_s_fermi_gaunt_cm: i_gaunt,
                i_s_fermi_breit_cm: i_breit,
                i_s_fermi_breit_fg2005_cm: i_s_df,
                i_s_fermi_breit_gb2016_cm: i_gb,
                fs_point_dc_cm: fs_pt_dc,
                fs_fermi_dc_cm: fs_f_dc,
                fs_fermi_gaunt_cm: fs_gaunt,
                fs_fermi_breit_cm: fs_breit,
                fs_fermi_breit_fg2005_cm: fs_df,
                fs_fermi_breit_gb2016_cm: fs_gb,
                delta_fns_i_s_cm: i_f_dc - i_pt_dc,
                delta_fns_fs_cm: fs_f_dc - fs_pt_dc,
                delta_gaunt_i_s_cm: i_gaunt - i_f_dc,
                delta_gaunt_fs_cm: fs_gaunt - fs_f_dc,
                delta_ret_i_s_cm: i_breit - i_gaunt,
                delta_ret_fs_cm: fs_breit - fs_gaunt,
                delta_breit_i_s_cm: i_breit - i_f_dc,
                delta_breit_fs_cm: fs_breit - fs_f_dc,
                delta_qed_fg2005_i_s_cm: i_s_df - i_breit,
                delta_qed_fg2005_fs_cm: fs_df - fs_breit,
                delta_qed_gb2016_i_s_cm: i_gb - i_breit,
                delta_qed_gb2016_fs_cm: fs_gb - fs_breit,
                delta_breit_d1_rpa_pct: 100.0 * (d1_breit - d1_f_dc) / d1_f_dc,
                delta_qed_fg2005_d1_rpa_pct: 100.0 * (d1_rpa_au - d1_breit) / d1_breit,
                delta_qed_gb2016_d1_rpa_pct: 100.0 * (d1_gb - d1_breit) / d1_breit,
            })
        } else {
            None
        };

        let r_rms_fm = match df_cfg.nuclear {
            NuclearModel::Point => 0.0,
            NuclearModel::Fermi { r_rms_fm, .. } => r_rms_fm,
        };

        let (
            i_s_ccsdpt_cm,
            i_p1_ccsdpt_cm,
            i_p3_ccsdpt_cm,
            fs_ccsdpt_cm,
            d1_ccsdpt_au,
            d2_ccsdpt_au,
            alpha0_ccsdpt_au,
            ccsdpt_time_s,
        ) = if !coulomb_only {
            let t_cc = Instant::now();
            let mut df_cc_cfg = DcbConfig::standard(c.z, Some(c.mass_a), c.z_net);
            df_cc_cfg.r_max = 45.0 / (c.z_net as f64).powf(0.45);
            df_cc_cfg.n_spans = if high_precision { 48 } else { 36 };
            df_cc_cfg.order_k = 8;
            df_cc_cfg.n_gauss = 9;
            df_cc_cfg.l_max = if high_precision { 8 } else { 6 };
            let df_cc = DiracFockAtom::solve(df_cc_cfg);
            let cc_cfg = if high_precision {
                Tier1CcsdptConfig {
                    l_cc: 5,
                    n_virt_cc: 22,
                    max_outer_shells: 7,
                    n_virt_full: 36,
                    n_omega: 18,
                    core_min_full_au: Some(-100.0),
                    ..Tier1CcsdptConfig::default()
                }
            } else {
                Tier1CcsdptConfig::default()
            };
            let cc_sum = run_tier1_monovalent_ccsdpt(&df_cc, &cc_cfg);
            let dt_cc = t_cc.elapsed().as_secs_f64();
            let is_c = -cc_sum.s_state.e_final_au * HA_TO_CM;
            let ip1_c = -cc_sum.p1_state.e_final_au * HA_TO_CM;
            let ip3_c = -cc_sum.p3_state.e_final_au * HA_TO_CM;
            (
                Some(is_c),
                Some(ip1_c),
                Some(ip3_c),
                Some(ip1_c - ip3_c),
                Some(cc_sum.d1.d_ccsdpt_au.abs()),
                Some(cc_sum.d2.d_ccsdpt_au.abs()),
                Some(cc_sum.alpha0_ccsdpt_au),
                Some(dt_cc),
            )
        } else {
            (None, None, None, None, None, None, None, None)
        };

        records.push(SpeciesBenchJson {
            name: c.name.to_string(),
            symbol: c.symbol.to_string(),
            z: c.z,
            mass_a: c.mass_a,
            z_net: c.z_net,
            r_rms_fm,
            i_s_df_cm: i_s_df,
            i_p1_df_cm: i_p1_df,
            i_p3_df_cm: i_p3_df,
            fs_df_cm: fs_df,
            i_s_sd_cm: i_s,
            i_p1_sd_cm: i_p1,
            i_p3_sd_cm: i_p3,
            fs_sd_cm: fs_sd,
            expt_i_s_cm: c.expt_i_s,
            expt_i_p1_cm: c.expt_i_p1,
            expt_i_p3_cm: c.expt_i_p3,
            expt_fs_cm: fs_expt,
            d1: DipoleDecompJson {
                z_df: sum.d1.z_df,
                z_core_pol: sum.d1.z_core_pol,
                z_brueckner: sum.d1.z_brueckner,
                z_higher_and_sr: sum.d1.z_higher_and_sr,
                numerator: sum.d1.numerator,
                norm_factor: sum.d1.norm_factor,
                d_sd_au: d1,
            },
            d2: DipoleDecompJson {
                z_df: sum.d2.z_df,
                z_core_pol: sum.d2.z_core_pol,
                z_brueckner: sum.d2.z_brueckner,
                z_higher_and_sr: sum.d2.z_higher_and_sr,
                numerator: sum.d2.numerator,
                norm_factor: sum.d2.norm_factor,
                d_sd_au: d2,
            },
            d1_rpa_au,
            d2_rpa_au,
            ref_d1_au: c.ref_d1,
            ref_d2_au: c.ref_d2,
            ref_d_kind: c.ref_d_kind.to_string(),
            alpha_core_au: sum.alpha_core_au,
            delta_alpha_vc_au: sum.delta_alpha_vc_au,
            alpha0_sd_au: sum.alpha0_sd_au,
            ref_alpha0_au: c.ref_alpha0,
            ref_alpha_kind: c.ref_alpha_kind.to_string(),
            ref_label: c.ref_label.to_string(),
            scf_converged: df.scf_converged,
            lccsd_converged: sum.lccsd_converged,
            df_time_s: t_df,
            lccsd_time_s: t_lcc,
            total_time_s: t_df + t_lcc,
            i_s_ccsdpt_cm,
            i_p1_ccsdpt_cm,
            i_p3_ccsdpt_cm,
            fs_ccsdpt_cm,
            d1_ccsdpt_au,
            d2_ccsdpt_au,
            alpha0_ccsdpt_au,
            ccsdpt_time_s,
            ablation,
        });
    }

    if paper_json {
        let out_path = Path::new("paper/data/fig9_tier1_dcb.json");
        let basis = if high_precision {
            "Shabaev DKB B-spline (LCCSD: R=45 a0, 32 sinh spans, k=7, ng=9, l_max=4, n_virt=20; CBS-EA-CCSD(T): 48 sinh spans, k=8, ng=9, l_max=8, l_cc=5, n_virt_cc=22, max_outer_shells=7, n_virt_full=36, n_omega=18, E_core>=-100 Ha)".to_string()
        } else {
            "Shabaev DKB B-spline (R=45 a0, 32 sinh spans, k=7, ng=9, l_max=4, n_virt=20, E_core>=-50 Ha; CBS-EA-CCSD(T): 36 sinh spans, k=8, ng=9, l_max=6)".to_string()
        };
        let payload =
            Tier1PaperDatasetJson { basis, species: records, li_coulomb_control: li_coul_ctrl };
        let json = serde_json::to_string_pretty(&payload).expect("serialize Tier-1 paper JSON");
        fs::write(out_path, json).expect("write paper/data/fig9_tier1_dcb.json");
        println!("Wrote {}", out_path.display());
    }
}
