//! Integration tests and benchmarks for:
//! 1. Pure ab initio 4c focal nonlinear `CBS-EA-CCSD(T)` + all-order Dyson Brueckner +
//!    full-core 4c TDHF-RPA monovalent structure (`run_tier1_monovalent_ccsdpt`),
//! 2. Pure ab initio 4c Dirac-Bloch QDT (`compute_ab_initio_ritz_table_bloch_qdt`), and
//! 3. Pure ab initio 4c divalent Dirac-Bloch MQDT (`DivalentBlochMqdtWorkspace`).

use fugu::constants::HA_TO_CM;
use fugu::{
    compute_ab_initio_ritz_table_bloch_qdt, run_tier1_monovalent_ccsdpt, DcbConfig, DiracFockAtom,
    DivalentBlochMqdtWorkspace, DivalentCiConfig, Tier1CcsdptConfig,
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
