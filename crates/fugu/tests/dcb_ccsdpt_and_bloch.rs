//! Integration tests and benchmarks for:
//! 1. Pure ab initio 4c focal nonlinear `CBS-EA-CCSD(T)` + all-order Dyson Brueckner +
//!    full-core 4c TDHF-RPA monovalent structure (`run_tier1_monovalent_ccsdpt`),
//! 2. Pure ab initio 4c Dirac-Bloch QDT (`compute_ab_initio_ritz_table_bloch_qdt`), and
//! 3. Pure ab initio 4c divalent Dirac-Bloch MQDT (`DivalentBlochMqdtWorkspace`).

use fugu::constants::{CM_TO_GHZ, HA_TO_CM};
use fugu::{
    c6_from_imag_curves_au, compute_ab_initio_ritz_table_bloch_qdt,
    compute_ab_initio_ritz_table_direct_bloch_cc, compute_dcb_ccsdpt_imag_pol_and_c6,
    compute_nuclear_radius_sensitivity, default_r_rms_fm, default_r_rms_unc_fm, residual_converged,
    run_tier1_monovalent_ccsdpt, try_run_tier1_monovalent_ccsdpt, BreitMode, DcbConfig,
    DiracFockAtom, DirectBlochCcConfig, DivalentBlochMqdtWorkspace, DivalentCiConfig, NuclearModel,
    QedConfig, QedModel, SigmaInfConfig, SigmaInfEngine, Tier1CcsdptConfig,
};

#[test]
fn ccsdpt_7li_pure_ab_initio_accuracy() {
    let mut dcfg = DcbConfig::standard(3, Some(7), 1);
    dcfg.r_max = 45.0;
    dcfg.n_spans = 32;
    dcfg.order_k = 8;
    dcfg.n_gauss = 9;
    dcfg.l_max = 6;
    let df = DiracFockAtom::solve(dcfg);
    let res = run_tier1_monovalent_ccsdpt(&df, &Tier1CcsdptConfig::default());

    assert!(res.ccsd_converged, "7Li EA-CCSD failed to converge");
    let i_s = -res.s_state.e_final_au * HA_TO_CM;
    let fs = (res.p3_state.e_final_au - res.p1_state.e_final_au) * HA_TO_CM;
    let d1 = res.d1.d_ccsdpt_au.abs();
    let d2 = res.d2.d_ccsdpt_au.abs();
    let a0 = res.alpha0_ccsdpt_au;

    assert!((i_s - 43487.2).abs() / 43487.2 < 0.002, "7Li I_s={i_s:.2} cm^-1");
    assert!((fs - 0.335).abs() < 0.015, "7Li FS={fs:.4} cm^-1");
    assert!((d1 - 3.317).abs() / 3.317 < 0.002, "7Li D1={d1:.5}");
    assert!((d2 - 4.691).abs() / 4.691 < 0.002, "7Li D2={d2:.5}");
    assert!((a0 - 164.2).abs() / 164.2 < 0.005, "7Li alpha0={a0:.3}");

    // Pure ab initio 4c imaginary-frequency Casimir-Polder C6 on 7Li vs Yan 1996 (inf-mass 1393.39)
    // and Tang et al. 2009 (finite-mass 7Li 1394.05 +- 0.05)
    let (res_c6, curve_li) =
        compute_dcb_ccsdpt_imag_pol_and_c6(&df, &Tier1CcsdptConfig::default(), 48);
    assert!(curve_li.all_rpa_converged, "7Li imag RPA failed to converge");
    assert!((res_c6.alpha0_ccsdpt_au - a0).abs() < 1.0e-10);
    // Static limit alpha(i*xi -> 0) must approach curve.alpha0_au smoothly, and curve.alpha0_au
    // (Brueckner double-dressed tail) must stay consistent with summary.alpha0_ccsdpt_au (DF tail)
    assert!(
        (curve_li.alpha_imag_au[0] - curve_li.alpha0_au).abs() / curve_li.alpha0_au < 1.0e-3,
        "7Li alpha(i*xi_0)={} vs curve.alpha0_au={}",
        curve_li.alpha_imag_au[0],
        curve_li.alpha0_au
    );
    assert!(
        (curve_li.alpha0_au - a0).abs() / a0 < 0.01,
        "7Li Brueckner vs DF tail static alpha0 mismatch: {} vs {}",
        curve_li.alpha0_au,
        a0
    );
    let c6_li = curve_li.c6_homo_au;
    assert!(
        (c6_li - 1394.05).abs() / 1394.05 < 0.005,
        "7Li 4c CCSD(T)+RPA C6={c6_li:.2} (ref 1394.05 finite-mass / 1393.39 inf-mass)"
    );
}

#[test]
fn ccsdpt_23na_multi_shell_core_default_accuracy() {
    // Default-run multi-shell closed-[Ne] core representative (1s, 2s, 2p1/2, 2p3/2 core + Breit + QED).
    let mut dcfg = DcbConfig::standard(11, Some(23), 1);
    dcfg.r_max = 45.0;
    dcfg.n_spans = 32;
    dcfg.order_k = 8;
    dcfg.n_gauss = 9;
    dcfg.l_max = 6;
    let df = DiracFockAtom::solve(dcfg);
    let res = try_run_tier1_monovalent_ccsdpt(&df, &Tier1CcsdptConfig::default())
        .expect("23Na 4c DCB+CCSD(T) must converge");

    assert!(res.scf_converged && res.rpa_converged && res.ccsd_converged);
    let i_s = -res.s_state.e_final_au * HA_TO_CM;
    let fs = (res.p3_state.e_final_au - res.p1_state.e_final_au) * HA_TO_CM;
    let d1 = res.d1.d_ccsdpt_au.abs();
    let d2 = res.d2.d_ccsdpt_au.abs();
    let a0 = res.alpha0_ccsdpt_au;

    assert!((i_s - 41449.45).abs() / 41449.45 < 0.0035, "23Na I_s={i_s:.2} cm^-1 (ref 41449.45)");
    assert!((fs - 17.196).abs() < 0.5, "23Na FS={fs:.4} cm^-1 (ref 17.196)");
    assert!((d1 - 3.5246).abs() / 3.5246 < 0.006, "23Na D1={d1:.5} (ref 3.5246)");
    assert!((d2 - 4.9838).abs() / 4.9838 < 0.006, "23Na D2={d2:.5} (ref 4.9838)");
    assert!((a0 - 162.7).abs() / 162.7 < 0.01, "23Na alpha0={a0:.3} (ref 162.7)");
}

#[test]
fn dcb_convergence_errors_and_nuclear_radius_sensitivity() {
    // 1. Non-finite residual checks (NaN/Inf must never pass as converged).
    assert!(!residual_converged(f64::NAN, 1.0e-5));
    assert!(!residual_converged(f64::INFINITY, 1.0e-5));
    assert!(residual_converged(1.0e-5, 1.0e-5));

    // 2. Forced iteration failure (max_cc_iters = 1) returns Err rather than silent output,
    //    and converging on the exact final permitted iteration returns Ok (no `< max` off-by-one).
    let mut dcfg = DcbConfig::standard(3, Some(7), 1);
    dcfg.r_max = 45.0;
    dcfg.n_spans = 24;
    dcfg.order_k = 7;
    dcfg.n_gauss = 9;
    dcfg.l_max = 4;
    let df = DiracFockAtom::solve(dcfg);

    let fail_cfg = Tier1CcsdptConfig {
        l_cc: 3,
        n_virt_cc: 10,
        n_virt_full: 14,
        n_omega: 8,
        max_cc_iters: 1,
        cc_tol: 1.0e-12,
        ..Tier1CcsdptConfig::default()
    };
    let err = try_run_tier1_monovalent_ccsdpt(&df, &fail_cfg)
        .expect_err("max_cc_iters=1 with tol=1e-12 must return Err");
    let msg = format!("{err}");
    assert!(
        msg.contains("failed to converge"),
        "expected convergence diagnostic error, got: {msg}"
    );

    let base_cfg = Tier1CcsdptConfig {
        l_cc: 3,
        n_virt_cc: 10,
        n_virt_full: 14,
        n_omega: 8,
        max_cc_iters: 24,
        cc_tol: 1.0e-5,
        ..Tier1CcsdptConfig::default()
    };
    let ok_base = try_run_tier1_monovalent_ccsdpt(&df, &base_cfg).unwrap();
    let exact_limit = ok_base
        .core_cc_iterations
        .max(ok_base.s_state.iterations)
        .max(ok_base.p1_state.iterations)
        .max(ok_base.p3_state.iterations)
        .max(1);
    let exact_cfg = Tier1CcsdptConfig { max_cc_iters: exact_limit, ..base_cfg };
    let ok_exact = try_run_tier1_monovalent_ccsdpt(&df, &exact_cfg)
        .expect("converging on the exact final permitted iteration must succeed");
    assert!(ok_exact.ccsd_converged);

    // 3. Production nuclear-radius sensitivity: tabulated 87Rb returns Some with negative dI_s/dr_rms,
    //    while unlisted isotope (37, Some(99)) and point nucleus return None.
    let mut rb_cfg = DcbConfig::standard(37, Some(87), 1);
    rb_cfg.r_max = 40.0;
    rb_cfg.n_spans = 24;
    rb_cfg.order_k = 7;
    rb_cfg.n_gauss = 9;
    rb_cfg.l_max = 3;
    let df_rb = DiracFockAtom::solve(rb_cfg.clone());
    let sens = compute_nuclear_radius_sensitivity(&df_rb, Some(87))
        .expect("87Rb must return AM2013 nuclear-radius sensitivity");
    assert!((sens.r_rms_unc_fm - 0.0021).abs() < 1.0e-9);
    assert!(
        sens.di_s_cm < 0.0 && sens.sigma_i_s_cm > 1.0e-5 && sens.sigma_i_s_cm < 0.1,
        "87Rb nuclear-radius shift dI_s = {:+.6} cm^-1",
        sens.di_s_cm
    );
    assert!(
        compute_nuclear_radius_sensitivity(&df_rb, Some(99)).is_none(),
        "unlisted isotope must return None"
    );

    let mut pt_cfg = rb_cfg;
    pt_cfg.nuclear = NuclearModel::Point;
    let df_pt = DiracFockAtom::solve(pt_cfg);
    assert!(
        compute_nuclear_radius_sensitivity(&df_pt, Some(87)).is_none(),
        "point nucleus must return None"
    );
}

#[test]
fn bloch_qdt_and_mqdt_light_smoke() {
    // 1. Fast pure ab initio 4c Dirac-Bloch QDT on 7Li (zero empirical defects)
    let tab = compute_ab_initio_ritz_table_bloch_qdt(3, Some(7), 1, &[-1, 1, -2, 2, -3], None);
    let s = &tab.series["S1/2"];
    let p1 = &tab.series["P1/2"];
    assert!((s.ritz[0] - 0.3995).abs() < 0.015, "7Li S1/2 delta_0={:.5}", s.ritz[0]);
    assert!((p1.ritz[0] - 0.0472).abs() < 0.010, "7Li P1/2 delta_0={:.5}", p1.ritz[0]);
    assert!((tab.alpha_d_core_au - 0.19).abs() < 0.03, "Li+ alpha_d={:.4}", tab.alpha_d_core_au);

    // 2. Pure ab initio 4c `AtomData::ab_initio_dcb` -> `AlkaliAtom` bridge on 7Li (zero catalog)
    let li_data = fugu::AtomData::ab_initio_dcb(3, Some(7), 7.016003, 0, false).unwrap();
    let li_atom = fugu::AlkaliAtom::new_with_cache(li_data, None).unwrap();
    let lv70 = li_atom.level(70, 0, 0.5);
    assert!(
        (lv70.quantum_defect - 0.3995).abs() < 0.015,
        "7Li 70S1/2 4c ab-initio defect={:.5}",
        lv70.quantum_defect
    );

    // 3. Fast pure ab initio 4c divalent Dirac-Bloch MQDT on 4He
    let ci_cfg = DivalentCiConfig {
        l_ci: 3,
        n_orb_per_kappa: 12,
        n_orb_high_l: 6,
        include_sigma1: false,
        include_sigma2: false,
        include_l_extrap_sigma1: false,
        ..DivalentCiConfig::default()
    };
    let ws = DivalentBlochMqdtWorkspace::build(2, Some(4), 18.0, ci_cfg);
    let sec_0p = ws.build_sector(0, 0, &[-1, 1, -2]);
    let lvls = sec_0p.find_bound_levels(4.0, 9.0, 0.05);
    assert!(lvls.len() >= 4, "expected >=4 4He 1S0 Rydberg states in nu=[4,9], got {}", lvls.len());
    // 4He 1S0 quantum defect mu ~= 0.1397
    let mu_last = lvls.last().unwrap().mu_mod1;
    assert!((mu_last - 0.140).abs() < 0.02, "4He 1S0 mu={mu_last:.4}");
}

#[test]
#[ignore]
fn benchmark_8_atom_table_v_ccsdpt() {
    struct Ref {
        name: &'static str,
        z: u32,
        a: u32,
        z_net: u32,
        i_s: f64,
        fs: f64,
        d1: f64,
        d2: f64,
        alpha0: f64,
    }
    let refs = [
        Ref {
            name: "7Li",
            z: 3,
            a: 7,
            z_net: 1,
            i_s: 43487.2,
            fs: 0.335,
            d1: 3.317,
            d2: 4.691,
            alpha0: 164.2,
        },
        Ref {
            name: "40Ca+",
            z: 20,
            a: 40,
            z_net: 2,
            i_s: 95751.9,
            fs: 222.89,
            d1: 2.8928,
            d2: 4.093,
            alpha0: 76.1,
        },
        Ref {
            name: "87Rb",
            z: 37,
            a: 87,
            z_net: 1,
            i_s: 33690.8,
            fs: 237.60,
            d1: 4.231,
            d2: 5.978,
            alpha0: 320.1,
        },
        Ref {
            name: "88Sr+",
            z: 38,
            a: 88,
            z_net: 2,
            i_s: 88965.2,
            fs: 801.46,
            d1: 3.073,
            d2: 4.343,
            alpha0: 91.3,
        },
        Ref {
            name: "133Cs",
            z: 55,
            a: 133,
            z_net: 1,
            i_s: 31406.5,
            fs: 554.04,
            d1: 4.5057,
            d2: 6.335,
            alpha0: 401.2,
        },
        Ref {
            name: "138Ba+",
            z: 56,
            a: 138,
            z_net: 2,
            i_s: 80686.3,
            fs: 1690.86,
            d1: 3.325,
            d2: 4.702,
            alpha0: 123.88,
        },
        Ref {
            name: "223Fr",
            z: 87,
            a: 223,
            z_net: 1,
            i_s: 32848.9,
            fs: 1686.57,
            d1: 4.277,
            d2: 5.898,
            alpha0: 317.8,
        },
        Ref {
            name: "226Ra+",
            z: 88,
            a: 226,
            z_net: 2,
            i_s: 81842.5,
            fs: 4858.00,
            d1: 3.234,
            d2: 4.491,
            alpha0: 104.54,
        },
    ];

    let cfg = Tier1CcsdptConfig::default();
    eprintln!(
        "\n{:7} | {:>17} | {:>16} | {:>15} | {:>15} | {:>15} | {:>6}",
        "Species", "I_s [cm^-1]", "FS [cm^-1]", "|D1| [ea0]", "|D2| [ea0]", "alpha0 [a0^3]", "time"
    );
    eprintln!("{}", "-".repeat(106));

    for r in &refs {
        let t0 = std::time::Instant::now();
        let mut dcfg = DcbConfig::standard(r.z, Some(r.a), r.z_net);
        dcfg.r_max = 45.0 / (r.z_net as f64).powf(0.45);
        dcfg.n_spans = 36;
        dcfg.order_k = 8;
        dcfg.n_gauss = 9;
        dcfg.l_max = 6;
        let df = DiracFockAtom::solve(dcfg);
        let res = run_tier1_monovalent_ccsdpt(&df, &cfg);
        let dt = t0.elapsed().as_secs_f64();

        let i_s = -res.s_state.e_final_au * HA_TO_CM;
        let fs = (res.p3_state.e_final_au - res.p1_state.e_final_au) * HA_TO_CM;
        let d1 = res.d1.d_ccsdpt_au.abs();
        let d2 = res.d2.d_ccsdpt_au.abs();
        let a0 = res.alpha0_ccsdpt_au;

        let e_is = 100.0 * (i_s - r.i_s) / r.i_s;
        let e_fs = 100.0 * (fs - r.fs) / r.fs;
        let e_d1 = 100.0 * (d1 - r.d1) / r.d1;
        let e_d2 = 100.0 * (d2 - r.d2) / r.d2;
        let e_a0 = 100.0 * (a0 - r.alpha0) / r.alpha0;

        eprintln!(
            "{:7} | {:8.1} ({:+5.2}%) | {:7.2} ({:+5.2}%) | {:6.4} ({:+5.2}%) | {:6.4} ({:+5.2}%) | {:6.2} ({:+5.2}%) | {:5.1}s",
            r.name, i_s, e_is, fs, e_fs, d1, e_d1, d2, e_d2, a0, e_a0, dt
        );

        assert!(res.ccsd_converged, "{} EA-CCSD did not converge", r.name);
        assert!(e_is.abs() < 0.35, "{} I_s err {:+.2}%", r.name, e_is);
        assert!(e_fs.abs() < 0.40, "{} FS err {:+.2}%", r.name, e_fs);
        assert!(e_d1.abs() < 0.60, "{} D1 err {:+.2}%", r.name, e_d1);
        assert!(e_d2.abs() < 0.60, "{} D2 err {:+.2}%", r.name, e_d2);
        assert!(e_a0.abs() < 1.00, "{} alpha0 err {:+.2}%", r.name, e_a0);
    }
}

#[test]
#[ignore]
fn benchmark_6_alkali_4c_ccsdpt_ground_c6() {
    // Primary references: Yan et al. (1996) inf-mass Li (1393.39 +- 0.16) / Tang et al. (2009)
    // finite-mass 7Li (1394.05 +- 0.05), Derevianko, Porsev & Babb (ADNDT 96, 323, 2010) for Na-Fr + Rb-Cs.
    let species = [
        ("7Li", 3u32, 7u32, 1394.05_f64, 0.05_f64),
        ("23Na", 11, 23, 1556.0, 4.0),
        ("39K", 19, 39, 3897.0, 15.0),
        ("87Rb", 37, 87, 4690.0, 23.0),
        ("133Cs", 55, 133, 6846.0, 74.0),
        ("223Fr", 87, 223, 5256.0, 89.0),
    ];
    let cfg = Tier1CcsdptConfig::default();
    let mut curves = std::collections::BTreeMap::new();
    eprintln!(
        "\n{:6} | {:>9} | {:>9} | {:>11} | {:>12} | {:>9} | {:>6}",
        "Atom", "a0(sum)", "a0(crv)", "C6 (4c)", "Ref (unc)", "rel_err", "time"
    );
    eprintln!("{}", "-".repeat(80));
    for &(name, z, a, ref_c6, ref_unc) in &species {
        let t0 = std::time::Instant::now();
        let mut dcfg = DcbConfig::standard(z, Some(a), 1);
        dcfg.r_max = 45.0;
        dcfg.n_spans = 36;
        dcfg.order_k = 8;
        dcfg.n_gauss = 9;
        dcfg.l_max = 6;
        let df = DiracFockAtom::solve(dcfg);
        let (sum, curve) = compute_dcb_ccsdpt_imag_pol_and_c6(&df, &cfg, 48);
        let dt = t0.elapsed().as_secs_f64();
        let rel = (curve.c6_homo_au - ref_c6) / ref_c6;
        eprintln!(
            "{:6} | {:9.3} | {:9.3} | {:11.3} | {:6.2}({:4.2}) | {:+8.3}% | {:5.1}s",
            name,
            sum.alpha0_ccsdpt_au,
            curve.alpha0_au,
            curve.c6_homo_au,
            ref_c6,
            ref_unc,
            100.0 * rel,
            dt
        );
        assert!(sum.ccsd_converged && curve.all_rpa_converged);
        curves.insert(name, curve);
    }
    let c6_rb_cs = c6_from_imag_curves_au(&curves["87Rb"], &curves["133Cs"]);
    let rel_het = (c6_rb_cs - 5663.0) / 5663.0;
    eprintln!(
        "Rb-Cs  |       --- |       --- | {:11.3} | 5663.0(34.0) | {:+8.3}% |    ---",
        c6_rb_cs,
        100.0 * rel_het
    );
    // Check 48-span radial sensitivity on 7Li and 223Fr
    for &(name, z, a, ref_c6) in &[("7Li", 3u32, 7u32, 1394.05_f64), ("223Fr", 87, 223, 5256.0)] {
        let mut dcfg = DcbConfig::standard(z, Some(a), 1);
        dcfg.r_max = 45.0;
        dcfg.n_spans = 48;
        dcfg.order_k = 8;
        dcfg.n_gauss = 9;
        dcfg.l_max = 6;
        let df = DiracFockAtom::solve(dcfg);
        let (sum, curve) = compute_dcb_ccsdpt_imag_pol_and_c6(&df, &cfg, 48);
        let rel = 100.0 * (curve.c6_homo_au - ref_c6) / ref_c6;
        eprintln!(
            "[48-span {name}] a0(sum)={:.3} a0(crv)={:.3} C6={:.3} ({rel:+.3}% vs {ref_c6:.2})",
            sum.alpha0_ccsdpt_au, curve.alpha0_au, curve.c6_homo_au
        );
    }
}

#[test]
#[ignore]
fn audit_nuclear_radius_sensitivity_fr_ra_and_bloch() {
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
