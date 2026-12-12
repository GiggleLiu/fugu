use fugu::constants::HA_TO_CM;
use fugu::{
    c6_from_imag_curves_au, compute_dcb_ccsdpt_imag_pol_and_c6, run_tier1_monovalent_ccsdpt,
    try_run_tier1_monovalent_ccsdpt, DcbConfig, DiracFockAtom, Tier1CcsdptConfig,
};

#[test]
fn test_li7_ccsdpt_energies_dipoles_and_ground_c6() {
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
fn test_na23_ccsdpt_multishell_core_accuracy() {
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
#[ignore]
fn test_ccsdpt_multispecies_spectra_and_response() {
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
fn test_ccsdpt_alkali_ground_state_c6_catalog() {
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
