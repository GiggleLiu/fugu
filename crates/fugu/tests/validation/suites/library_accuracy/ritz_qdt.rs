use fugu::constants::HA_TO_MHZ;
use fugu::dcb::ritz_qdt::*;

#[test]
fn test_drake_swainson_rb_f_exact_check() {
    let [d0_rb, d2_rb] = drake_swainson_polarization_ritz(3, 1.0, 9.076, 35.4);
    assert!((d0_rb - 0.016519).abs() < 0.0005, "Rb F d0={d0_rb}");
    assert!((d2_rb - (-0.085)).abs() < 0.015, "Rb F d2={d2_rb}");
}

#[test]
fn test_bloch_qdt_ci_smoke_li_na_rb() {
    // End-to-end validation of the unified Dirac-Bloch
    // R-matrix + lambda-calibrated CBS-EA-CCSD(T) + outer 4c RPA Numerov pipeline across all 7
    // channels `S1/2..F7/2` (`7Li`, `23Na`) plus fast Bloch `Sigma^(inf)` on heavy `87Rb`.
    let kappas = [-1, 1, -2, 2, -3, 3, -4];
    let exp_e70 = |d0: f64, d2: f64| {
        let mut d = d0;
        for _ in 0..8 {
            let ns = 70.0 - d;
            d = d0 + d2 / (ns * ns);
        }
        -0.5 / (70.0 - d).powi(2)
    };

    let li = compute_ab_initio_ritz_table_bloch_qdt(
        3,
        Some(7),
        1,
        &kappas,
        Some(BlochQdtCbsConfig::default()),
    );
    for &(label, d0, d2) in &[
        ("S1/2", 0.3995101, 0.029),
        ("P1/2", 0.047178, -0.024),
        ("P3/2", 0.0471665, -0.024),
        ("D3/2", 0.002129, -0.0149),
        ("D5/2", 0.002129, -0.0149),
        ("F5/2", 0.0003, 0.0),
        ("F7/2", 0.0003, 0.0),
    ] {
        let df70 = ((li.series[label].energy_au(70, 1.0) - exp_e70(d0, d2)) * HA_TO_MHZ).abs();
        assert!(df70 < 12.0, "7Li {label} n=70 error {df70:.2} MHz >= 12 MHz");
    }

    let na = compute_ab_initio_ritz_table_bloch_qdt(
        11,
        Some(23),
        1,
        &kappas,
        Some(BlochQdtCbsConfig::default()),
    );
    for &(label, d0, d2, lim) in &[
        ("S1/2", 1.347964, 0.06067, 10.0),
        ("P1/2", 0.85538, 0.11363, 10.0),
        ("P3/2", 0.854565, 0.11419, 10.0),
        ("D3/2", 0.015543, -0.08535, 22.0),
        ("D5/2", 0.015543, -0.08535, 22.0),
        ("F5/2", 0.00145, -0.0017, 10.0),
        ("F7/2", 0.00145, -0.0017, 10.0),
    ] {
        let df70 = ((na.series[label].energy_au(70, 1.0) - exp_e70(d0, d2)) * HA_TO_MHZ).abs();
        assert!(df70 < lim, "23Na {label} n=70 error {df70:.2} MHz >= {lim} MHz");
    }

    let rb_fast = compute_ab_initio_ritz_table_bloch_qdt(37, Some(87), 1, &kappas, None);
    assert!((rb_fast.alpha_d_core_au - 9.076).abs() < 0.05);
    assert!((rb_fast.series["S1/2"].ritz[0] - 3.1311807).abs() < 0.004);
    assert!((rb_fast.series["P3/2"].ritz[0] - 2.6416737).abs() < 0.0015);
    assert!((rb_fast.series["D5/2"].ritz[0] - 1.3464657).abs() < 0.005);
    assert!((rb_fast.series["F7/2"].ritz[0] - 0.0165437).abs() < 0.0015);
}

#[test]
#[ignore = "heavy benchmark for 68-electron [Xe]4f14 core"]
fn test_yb_plus_closed_4f14_bloch_qdt_benchmark() {
    use fugu::constants::HA_TO_CM;

    let kappas = [-1, 1, -2, 2, -3, 3, -4];
    let t0 = std::time::Instant::now();
    let fast = compute_ab_initio_ritz_table_bloch_qdt(70, Some(171), 2, &kappas, None);
    let dt_fast = t0.elapsed().as_secs_f64();

    let t1 = std::time::Instant::now();
    let cc = compute_ab_initio_ritz_table_bloch_qdt(
        70,
        Some(171),
        2,
        &kappas,
        Some(BlochQdtCbsConfig::default()),
    );
    let dt_cc = t1.elapsed().as_secs_f64();

    eprintln!(
        "\n=== 171Yb+ (Z=70, [Xe]4f14 core, Z_net=2, alpha_d={:.4} vs 6.39, alpha_q={:.3}) | fast={dt_fast:.1}s, CCSD(T,l=4)={dt_cc:.1}s ===",
        fast.alpha_d_core_au, fast.alpha_q_core_au
    );
    for &kap in &kappas {
        let lbl = channel_label(kap);
        let sf = &fast.series[&lbl];
        let sc = &cc.series[&lbl];
        eprintln!(
            "  {lbl:6}  fast_d0={:9.5} (d2={:7.4}) | CCSD(T)_d0={:9.5} (d2={:7.4})",
            sf.ritz[0], sf.ritz[1], sc.ritz[0], sc.ritz[1]
        );
        assert!(sc.ritz[0].is_finite() && sc.ritz[0] >= 0.0);
    }
    // Verify clean pole-guard fallback (`P1/2` and `P3/2` stay smooth, `|d2| < 1.5`):
    assert!(
        cc.series["P1/2"].ritz[1].abs() < 1.5
            && cc.series["P3/2"].ritz[1].abs() < 1.5
            && (cc.series["P1/2"].ritz[0] - fast.series["P1/2"].ritz[0]).abs() < 0.15,
        "171Yb+ P intruder guard failed: P1/2=({:.4}, {:.4}), P3/2=({:.4}, {:.4})",
        cc.series["P1/2"].ritz[0],
        cc.series["P1/2"].ritz[1],
        cc.series["P3/2"].ritz[0],
        cc.series["P3/2"].ritz[1]
    );
    // NIST ASD Yb II low-`n` binding energies (cm^-1):
    // Note: high-`n` (`n = 10..70`) Ritz extrapolation down to `6P1/2, 6P3/2` (`n* ~ 2.5`)
    // crosses the real `4f^13 5d 6s` perturber (~12-13% shift), while `6S, 5D` match to ~1%.
    for &(label, n_p, e_exp_cm, lim_pct) in &[
        ("S1/2", 6usize, 98231.75_f64, 2.0_f64),
        ("P1/2", 6, 71169.93, 15.0),
        ("P3/2", 6, 67839.52, 15.0),
        ("D3/2", 5, 75270.95, 2.0),
        ("D5/2", 5, 73899.06, 2.0),
    ] {
        let e_ab_cm = -cc.series[label].energy_au(n_p, 2.0) * HA_TO_CM;
        let rel_pct = 100.0 * (e_ab_cm - e_exp_cm) / e_exp_cm;
        eprintln!(
            "  [NIST anchor {n_p}{label}] ab={e_ab_cm:10.2} vs NIST={e_exp_cm:10.2} cm^-1 ({rel_pct:+.3}%)"
        );
        assert!(
            rel_pct.abs() < lim_pct,
            "171Yb+ {n_p}{label} binding error {rel_pct:+.3}% exceeded {lim_pct}%"
        );
    }
    // Yb2+ 4c RPA core dipole polarizability vs Safronova & Safronova PRA 79, 022512 (2009) (6.39 a0^3)
    assert!(
        (fast.alpha_d_core_au - 6.39).abs() / 6.39 < 0.08,
        "Yb2+ core alpha_d={:.4} deviated >8% from 6.39",
        fast.alpha_d_core_au
    );
    assert!(
        (fast.alpha_q_core_au - 13.923).abs() / 13.923 < 0.05,
        "Yb2+ core alpha_q={:.3} deviated >5% from 13.923",
        fast.alpha_q_core_au
    );
}

#[test]
#[ignore = "heavy multi-minute periodic-table benchmark"]
fn test_periodic_table_bloch_qdt_alkalis_and_ions() {
    // Periodic-table generalizability benchmark across all monovalent alkalis and singly charged
    // alkaline-earth ions (`7Li, 23Na, 39K, 87Rb, 133Cs, 223Fr, 9Be+, 24Mg+, 40Ca+, 88Sr+, 138Ba+`)
    // covering ALL 7 channels `S1/2..F7/2` (`l <= 3`), including `4f`-core (`223Fr 5f`) and `Z_net = 2`.
    //
    // Verified high-`n` Ritz series (`7Li, 23Na, 39K, 87Rb, 133Cs, 40Ca+`) are checked directly
    // against spectroscopy at `n = 70`; species whose `atoms/*.json` high-`n` Ritz fields are
    // rough/ZORA estimates (`9Be+, 24Mg+, 88Sr+, 138Ba+, 223Fr`) are checked against exact NIST
    // ASD low-`n` binding-energy anchors (`cm^-1`) and physical polarizability/monotonicity bounds.
    use fugu::constants::HA_TO_CM;

    // `(label, kappa, Option<(d0_exp, d2_exp)>)`
    type RefSeries<'a> = (&'a str, i32, Option<(f64, f64)>);
    // `(label, n_principal, binding_energy_cm_exp)` from NIST ASD
    type NistAnchor<'a> = (&'a str, usize, f64);
    type SpeciesCase<'a> = (&'a str, u32, u32, u32, f64, &'a [RefSeries<'a>], &'a [NistAnchor<'a>]);

    let cases: &[SpeciesCase<'_>] = &[
        (
            "7Li",
            3,
            7,
            1,
            0.1923,
            &[
                ("S1/2", -1, Some((0.3995101, 0.029))),
                ("P1/2", 1, Some((0.047178, -0.024))),
                ("P3/2", -2, Some((0.0471665, -0.024))),
                ("D3/2", 2, Some((0.002129, -0.0149))),
                ("D5/2", -3, Some((0.002129, -0.0149))),
                ("F5/2", 3, Some((0.0003, 0.0))),
                ("F7/2", -4, Some((0.0003, 0.0))),
            ],
            &[("S1/2", 3, 16281.07), ("P1/2", 3, 12561.75), ("D3/2", 3, 12204.04)],
        ),
        (
            "23Na",
            11,
            23,
            1,
            0.9448,
            &[
                ("S1/2", -1, Some((1.347964, 0.06067))),
                ("P1/2", 1, Some((0.85538, 0.11363))),
                ("P3/2", -2, Some((0.854565, 0.11419))),
                ("D3/2", 2, Some((0.015543, -0.08535))),
                ("D5/2", -3, Some((0.015543, -0.08535))),
                ("F5/2", 3, Some((0.00145, -0.0017))),
                ("F7/2", -4, Some((0.00145, -0.0017))),
            ],
            &[("S1/2", 4, 15709.50), ("D3/2", 3, 12276.58)],
        ),
        (
            "39K",
            19,
            39,
            1,
            5.331,
            &[
                ("S1/2", -1, Some((2.1801985, 0.13558))),
                ("P1/2", 1, Some((1.713892, 0.233294))),
                ("P3/2", -2, Some((1.710848, 0.235437))),
                ("D3/2", 2, Some((0.27697, -1.024911))),
                ("D5/2", -3, Some((0.277158, -1.025635))),
                ("F5/2", 3, Some((0.0094571, -0.0445))),
                ("F7/2", -4, Some((0.0094571, -0.0445))),
            ],
            &[("S1/2", 5, 13983.26), ("P1/2", 5, 10308.43), ("P3/2", 5, 10289.67)],
        ),
        (
            "9Be+",
            4,
            9,
            2,
            0.052,
            &[
                ("S1/2", -1, None),
                ("P1/2", 1, None),
                ("P3/2", -2, None),
                ("D3/2", 2, None),
                ("D5/2", -3, None),
                ("F5/2", 3, None),
                ("F7/2", -4, None),
            ],
            &[("S1/2", 2, 146882.84), ("P1/2", 2, 114954.10), ("D3/2", 3, 48828.29)],
        ),
        (
            "24Mg+",
            12,
            24,
            2,
            0.489,
            &[
                ("S1/2", -1, None),
                ("P1/2", 1, None),
                ("P3/2", -2, None),
                ("D3/2", 2, None),
                ("D5/2", -3, None),
                ("F5/2", 3, None),
                ("F7/2", -4, None),
            ],
            &[("S1/2", 3, 121267.64), ("P1/2", 3, 85598.33), ("D3/2", 3, 49776.58)],
        ),
        (
            "40Ca+",
            20,
            40,
            2,
            3.26,
            &[
                ("S1/2", -1, Some((1.802995, 0.14))),
                ("P1/2", 1, Some((1.439, 0.12))),
                ("P3/2", -2, Some((1.434, 0.12))),
                ("D3/2", 2, Some((0.6285, -0.05))),
                ("D5/2", -3, Some((0.626888, -0.05))),
                ("F5/2", 3, None),
                ("F7/2", -4, None),
            ],
            &[("S1/2", 4, 95751.87), ("P1/2", 4, 70560.36), ("P3/2", 4, 70337.47)],
        ),
        (
            "88Sr+",
            38,
            88,
            2,
            5.813,
            &[
                ("S1/2", -1, None),
                ("P1/2", 1, None),
                ("P3/2", -2, None),
                ("D3/2", 2, None),
                ("D5/2", -3, None),
                ("F5/2", 3, None),
                ("F7/2", -4, None),
            ],
            &[("S1/2", 5, 88965.18), ("P1/2", 5, 65249.99), ("P3/2", 5, 64448.53)],
        ),
        (
            "138Ba+",
            56,
            138,
            2,
            10.61,
            &[
                ("S1/2", -1, None),
                ("P1/2", 1, None),
                ("P3/2", -2, None),
                ("D3/2", 2, None),
                ("D5/2", -3, None),
                ("F5/2", 3, None),
                ("F7/2", -4, None),
            ],
            &[("S1/2", 6, 80686.30), ("P1/2", 6, 60424.74), ("P3/2", 6, 58733.90)],
        ),
        (
            "223Fr",
            87,
            223,
            1,
            20.38,
            &[
                ("S1/2", -1, None),
                ("P1/2", 1, None),
                ("P3/2", -2, None),
                ("D3/2", 2, None),
                ("D5/2", -3, None),
                ("F5/2", 3, None),
                ("F7/2", -4, None),
            ],
            &[("S1/2", 7, 32848.872), ("P1/2", 7, 20611.46), ("P3/2", 7, 18924.85)],
        ),
    ];

    for &(name, z, a, z_net, alpha_d_ref, refs, anchors) in cases {
        let zf = z_net as f64;
        let kappas: Vec<i32> = refs.iter().map(|r| r.1).collect();
        let t0 = std::time::Instant::now();
        let table_fast = compute_ab_initio_ritz_table_bloch_qdt(z, Some(a), z_net, &kappas, None);
        let dt_fast = t0.elapsed().as_secs_f64();

        let t1 = std::time::Instant::now();
        let table_cc = compute_ab_initio_ritz_table_bloch_qdt(
            z,
            Some(a),
            z_net,
            &kappas,
            Some(BlochQdtCbsConfig::default()),
        );
        let dt_cc = t1.elapsed().as_secs_f64();

        let exp_e70 = |d0: f64, d2: f64| {
            let mut d = d0;
            for _ in 0..8 {
                let ns = 70.0 - d;
                d = d0 + d2 / (ns * ns);
            }
            -0.5 * zf * zf / (70.0 - d).powi(2)
        };

        eprintln!(
            "\n=== {name} (Z={z}, Z_net={z_net}, alpha_d={:.4} vs ref {alpha_d_ref:.4}, alpha_q={:.3}) | fast={dt_fast:.1}s, CCSD(T,l=4)={dt_cc:.1}s ===",
            table_fast.alpha_d_core_au, table_fast.alpha_q_core_au
        );
        assert!(
            (table_fast.alpha_d_core_au - alpha_d_ref).abs() / alpha_d_ref < 0.04,
            "{name} core alpha_d={:.4} deviated >4% from ref {alpha_d_ref:.4}",
            table_fast.alpha_d_core_au
        );
        assert!(table_fast.alpha_q_core_au > 0.0 && table_fast.alpha_q_core_au.is_finite());

        eprintln!(
            "  Series  ref_d0     fast_d0 (d_d0, n=70)       CCSD(T)_d0 (d_d0, n=70)      d2(cc / ref)"
        );
        for &(label, _kap, ref_opt) in refs {
            let sf = &table_fast.series[label];
            let sc = &table_cc.series[label];
            assert!(sc.ritz[0].is_finite() && sc.ritz[1].is_finite());
            assert!(
                sc.ritz[0] >= 0.0,
                "{name} {label} negative quantum defect delta_0={:.5} (branch wrap!)",
                sc.ritz[0]
            );
            if let Some((d0_exp, d2_exp)) = ref_opt {
                let ddf = sf.ritz[0] - d0_exp;
                let mhz_f = (sf.energy_au(70, zf) - exp_e70(d0_exp, d2_exp)) * HA_TO_MHZ;
                let ddc = sc.ritz[0] - d0_exp;
                let mhz_c = (sc.energy_au(70, zf) - exp_e70(d0_exp, d2_exp)) * HA_TO_MHZ;
                eprintln!(
                    "  {label:6}  {:9.5}  {:9.5} ({:+.5}, {:+6.1}M)  {:9.5} ({:+.5}, {:+6.1}M)  {:7.4} / {:7.4}",
                    d0_exp, sf.ritz[0], ddf, mhz_f, sc.ritz[0], ddc, mhz_c, sc.ritz[1], d2_exp
                );
                if z_net == 1 {
                    let mhz_lim = match name {
                        "7Li" => 12.0,
                        "23Na" => {
                            if label.starts_with('D') {
                                22.0
                            } else {
                                10.0
                            }
                        }
                        "39K" => 16.0,
                        _ => 25.0,
                    };
                    assert!(
                        mhz_c.abs() < mhz_lim,
                        "{name} {label} n=70 error {mhz_c:+.1} MHz exceeded {mhz_lim:.1} MHz"
                    );
                } else {
                    assert!(
                        ddc.abs() < 0.0016,
                        "{name} {label} delta_0 error {ddc:+.5} exceeded 0.0016"
                    );
                }
            } else {
                eprintln!(
                    "  {label:6}        ---  {:9.5} (d2={:7.4})        {:9.5} (d2={:7.4})",
                    sf.ritz[0], sf.ritz[1], sc.ritz[0], sc.ritz[1]
                );
            }
        }
        if name == "138Ba+" {
            let f5 = table_cc.series["F5/2"].ritz[0];
            let f7 = table_cc.series["F7/2"].ritz[0];
            assert!(
                (0.75..=0.95).contains(&f5) && (0.75..=0.95).contains(&f7),
                "138Ba+ F5/2={f5:.5}, F7/2={f7:.5} outside expected [0.75, 0.95] collapsed-4f window"
            );
        }
        if name == "223Fr" {
            let f5 = table_cc.series["F5/2"].ritz[0];
            let f7 = table_cc.series["F7/2"].ritz[0];
            assert!(
                (1.00..=1.12).contains(&f5) && (1.00..=1.12).contains(&f7),
                "223Fr F5/2={f5:.5}, F7/2={f7:.5} outside expected [1.00, 1.12] 4f-core window"
            );
        }
        for &(label, n_p, e_exp_cm) in anchors {
            let sc = &table_cc.series[label];
            let e_ab_cm = -sc.energy_au(n_p, zf) * HA_TO_CM;
            let rel_pct = 100.0 * (e_ab_cm - e_exp_cm) / e_exp_cm;
            eprintln!(
                "  [NIST anchor {n_p}{label}] ab={e_ab_cm:10.2} vs NIST={e_exp_cm:10.2} cm^-1 ({rel_pct:+.3}%)"
            );
            let pct_lim = if name == "223Fr" && label == "S1/2" { 1.5 } else { 0.5 };
            assert!(
                rel_pct.abs() < pct_lim,
                "{name} NIST anchor {n_p}{label} error {rel_pct:+.3}% exceeded {pct_lim}%"
            );
        }
    }
}

#[test]
#[ignore = "heavy multi-minute l_cc=5 benchmark"]
fn test_compact_box_qdt_cbs_ccsdpt_ritz_tables_rb_and_cs() {
    type RefSeries<'a> = (&'a str, i32, f64, f64);
    let cases: &[(&str, u32, u32, &[RefSeries<'_>])] = &[
        (
            "87Rb",
            37,
            87,
            &[
                ("S1/2", -1, 3.1311807, 0.1787),
                ("P1/2", 1, 2.6548849, 0.290),
                ("P3/2", -2, 2.6416737, 0.295),
                ("D3/2", 2, 1.3480917, -0.60286),
                ("D5/2", -3, 1.3464657, -0.596),
                ("F5/2", 3, 0.0165192, -0.085),
                ("F7/2", -4, 0.0165437, -0.086),
            ],
        ),
        (
            "133Cs",
            55,
            133,
            &[
                ("S1/2", -1, 4.0493532, 0.2391),
                ("P1/2", 1, 3.5915871, 0.36273),
                ("P3/2", -2, 3.5590676, 0.37469),
                ("D3/2", 2, 2.4754562, 0.00932),
                ("D5/2", -3, 2.4663144, 0.01381),
                ("F5/2", 3, 0.0334154, -0.2014),
                ("F7/2", -4, 0.0335646, -0.2052),
            ],
        ),
    ];

    let exp_e70 = |d0: f64, d2: f64| {
        let mut d = d0;
        for _ in 0..8 {
            let ns = 70.0 - d;
            d = d0 + d2 / (ns * ns);
        }
        -0.5 / (70.0 - d).powi(2)
    };

    for &(name, z, a, refs) in cases {
        let kappas: Vec<i32> = refs.iter().map(|r| r.1).collect();

        let t0 = std::time::Instant::now();
        let table_fast = compute_ab_initio_ritz_table_bloch_qdt(z, Some(a), 1, &kappas, None);
        let dt_fast = t0.elapsed().as_secs_f64();

        let t1 = std::time::Instant::now();
        let table_cc = compute_ab_initio_ritz_table_bloch_qdt(
            z,
            Some(a),
            1,
            &kappas,
            Some(BlochQdtCbsConfig { l_cc: 5, n_virt_cc: 16 }),
        );
        let dt_cc = t1.elapsed().as_secs_f64();

        for (tag, table, dt) in [
            ("BLOCH R-MATRIX + Sigma^(inf)", &table_fast, dt_fast),
            ("BLOCH R-MATRIX + CBS-EA-CCSD(T)", &table_cc, dt_cc),
        ] {
            eprintln!(
                "\n=== {name} {tag} ({dt:.1}s, alpha_d={:.3}, alpha_q={:.2}) ===",
                table.alpha_d_core_au, table.alpha_q_core_au
            );
            eprintln!(
                "  Series  delta_0(ab)  delta_0(exp)   d(d0)      delta_2(ab) delta_2(exp)   n=70 err (MHz)"
            );
            for &(label, _kap, d0_exp, d2_exp) in refs {
                let s = &table.series[label];
                let dd0 = s.ritz[0] - d0_exp;
                let df70_mhz = (s.energy_au(70, 1.0) - exp_e70(d0_exp, d2_exp)) * HA_TO_MHZ;
                eprintln!(
                    "  {label:6}  {:10.6}   {:10.6}   {:+9.6}  {:10.4}  {:10.4}     {:+8.2} MHz",
                    s.ritz[0], d0_exp, dd0, s.ritz[1], d2_exp, df70_mhz
                );
            }
            let err_sp = ((table.series["P3/2"].energy_au(70, 1.0)
                - table.series["S1/2"].energy_au(70, 1.0))
                - (exp_e70(refs[2].2, refs[2].3) - exp_e70(refs[0].2, refs[0].3)))
                * HA_TO_MHZ;
            let err_pd = ((table.series["D5/2"].energy_au(70, 1.0)
                - table.series["P3/2"].energy_au(70, 1.0))
                - (exp_e70(refs[4].2, refs[4].3) - exp_e70(refs[2].2, refs[2].3)))
                * HA_TO_MHZ;
            let err_df = ((table.series["F7/2"].energy_au(70, 1.0)
                - table.series["D5/2"].energy_au(70, 1.0))
                - (exp_e70(refs[6].2, refs[6].3) - exp_e70(refs[4].2, refs[4].3)))
                * HA_TO_MHZ;
            eprintln!(
                "  Rydberg-Rydberg n=70 errors: 70S->70P3/2 {err_sp:+.1} MHz, 70P3/2->70D5/2 {err_pd:+.1} MHz, 70D5/2->70F7/2 {err_df:+.1} MHz",
            );
        }

        // Tight quantitative regression assertions on unified Bloch R-Matrix + lambda-calibrated
        // CBS-EA-CCSD(T) (`l_cc = 5`):
        // - 87Rb: EVERY channel `S1/2..F7/2` (including `D3/2, D5/2`) within `< 20 MHz` at `n = 70`
        //   and all 3 Rydberg-Rydberg transitions within `< 15 MHz`.
        // - 133Cs: `S, P, F` within `< 15 MHz`, `D` within `< 42 MHz` (`|d(delta_2)| < 0.010`),
        //   `70S->70P3/2 < 15 MHz`, and `70P3/2->70D5/2, 70D5/2->70F7/2 < 38 MHz`.
        for &(label, _kap, d0_exp, d2_exp) in refs {
            let s = &table_cc.series[label];
            let dd0 = (s.ritz[0] - d0_exp).abs();
            let df70 = ((s.energy_au(70, 1.0) - exp_e70(d0_exp, d2_exp)) * HA_TO_MHZ).abs();
            assert!(
                dd0 < 0.0022,
                "{name} {label} Bloch CBS-EA-CCSD(T) delta_0 error too large: {:.6}",
                s.ritz[0] - d0_exp
            );
            if name == "87Rb" {
                assert!(df70 < 20.0, "87Rb {label} n=70 error {df70:.2} MHz >= 20 MHz");
            } else if !label.starts_with('D') {
                assert!(df70 < 15.0, "133Cs {label} n=70 error {df70:.2} MHz >= 15 MHz");
            } else {
                assert!(df70 < 42.0, "133Cs {label} n=70 error {df70:.2} MHz >= 42 MHz");
                assert!(
                    (s.ritz[1] - d2_exp).abs() < 0.010,
                    "133Cs {label} delta_2 error too large: {:.4} vs {:.4}",
                    s.ritz[1],
                    d2_exp
                );
            }
        }
        let err_sp = ((table_cc.series["P3/2"].energy_au(70, 1.0)
            - table_cc.series["S1/2"].energy_au(70, 1.0))
            - (exp_e70(refs[2].2, refs[2].3) - exp_e70(refs[0].2, refs[0].3)))
            * HA_TO_MHZ;
        let err_pd = ((table_cc.series["D5/2"].energy_au(70, 1.0)
            - table_cc.series["P3/2"].energy_au(70, 1.0))
            - (exp_e70(refs[4].2, refs[4].3) - exp_e70(refs[2].2, refs[2].3)))
            * HA_TO_MHZ;
        let err_df = ((table_cc.series["F7/2"].energy_au(70, 1.0)
            - table_cc.series["D5/2"].energy_au(70, 1.0))
            - (exp_e70(refs[6].2, refs[6].3) - exp_e70(refs[4].2, refs[4].3)))
            * HA_TO_MHZ;
        if name == "87Rb" {
            assert!(
                err_sp.abs() < 15.0 && err_pd.abs() < 15.0 && err_df.abs() < 15.0,
                "87Rb n=70 transitions exceeded 15 MHz: SP={err_sp:+.1}, PD={err_pd:+.1}, DF={err_df:+.1}"
            );
        } else {
            assert!(
                err_sp.abs() < 15.0 && err_pd.abs() < 38.0 && err_df.abs() < 38.0,
                "133Cs n=70 transitions exceeded bounds: SP={err_sp:+.1}, PD={err_pd:+.1}, DF={err_df:+.1}"
            );
        }
    }
}

#[test]
fn test_direct_threshold_bloch_cc_matches_li7_and_high_l_matrix_oracle() {
    // 2. Verify Direct Threshold Bloch `CCSDvT+B33` and `EA-CCSDT-1b` on `7Li` (`S1/2, P1/2, P3/2, D3/2`)
    //    against exact experimental `7Li` Ritz values (Radziemski / Goy / NIST)!
    let kappas = [-1i32, 1, -2, 2];
    let exp_li = [
        ("S1/2", 0.3995101_f64, 0.0290_f64),
        ("P1/2", 0.0471780, -0.024_f64),
        ("P3/2", 0.0471720, -0.024_f64),
        ("D3/2", 0.002129_f64, -0.0149_f64),
    ];
    for &(tag, use_t1b) in &[("CCSDvT+B33", false), ("EA-CCSDT-1b", true)] {
        let cfg = DirectBlochCcConfig {
            l_cc: 4,
            l_full: 6,
            n_virt_cc: 14,
            max_outer_shells: 5,
            use_ccsdt1b: use_t1b,
            r0_override: Some(20.0),
            ..DirectBlochCcConfig::default()
        };
        let tbl = compute_ab_initio_ritz_table_direct_bloch_cc(3, Some(7), 1, &kappas, cfg);
        for &(lbl, d0_exp, _d2_exp) in &exp_li {
            let s = &tbl.series[lbl];
            let err = s.ritz[0] - d0_exp;
            eprintln!(
                "  [7Li Direct Bloch {tag:11}] {lbl}: d0={:.7} (exp={d0_exp:.7}, err={err:+.2e}) d2={:+.5}",
                s.ritz[0], s.ritz[1]
            );
            assert!(
                err.abs() < 3.0e-4,
                "7Li Direct Bloch {tag} {lbl} delta_0 error too large: {err:+.3e}"
            );
        }
    }
}

#[test]
#[ignore = "heavy multi-minute high-precision Ritz benchmark"]
fn test_direct_threshold_bloch_cc_benchmark_rb_cs_fr_ra_plus() {
    type RefSeries<'a> = (&'a str, i32, Option<(f64, f64)>);
    let cases: &[(&str, u32, u32, u32, &[RefSeries<'_>])] = &[
        (
            "87Rb",
            37,
            87,
            1,
            &[
                ("S1/2", -1, Some((3.1311807, 0.1787))),
                ("P1/2", 1, Some((2.6548849, 0.290))),
                ("P3/2", -2, Some((2.6416737, 0.295))),
                ("D3/2", 2, Some((1.3480917, -0.60286))),
                ("D5/2", -3, Some((1.3464657, -0.596))),
                ("F5/2", 3, Some((0.0165192, -0.085))),
                ("F7/2", -4, Some((0.0165437, -0.086))),
            ],
        ),
        (
            "133Cs",
            55,
            133,
            1,
            &[
                ("S1/2", -1, Some((4.0493532, 0.2391))),
                ("P1/2", 1, Some((3.5915871, 0.36273))),
                ("P3/2", -2, Some((3.5590676, 0.37469))),
                ("D3/2", 2, Some((2.4754562, 0.00932))),
                ("D5/2", -3, Some((2.4663144, 0.01381))),
                ("F5/2", 3, Some((0.0334154, -0.2014))),
                ("F7/2", -4, Some((0.0335646, -0.2052))),
            ],
        ),
        (
            "223Fr",
            87,
            223,
            1,
            &[
                ("S1/2", -1, Some((5.07067, 0.289))),
                ("P1/2", 1, None),
                ("P3/2", -2, None),
                ("D3/2", 2, None),
                ("D5/2", -3, None),
            ],
        ),
        (
            "226Ra+",
            88,
            226,
            2,
            &[
                ("S1/2", -1, None),
                ("P1/2", 1, None),
                ("P3/2", -2, None),
                ("D3/2", 2, None),
                ("D5/2", -3, None),
            ],
        ),
    ];

    for &(name, z, a, z_net, refs) in cases {
        let kappas: Vec<i32> = refs.iter().map(|r| r.1).collect();
        let zf = z_net as f64;
        eprintln!("\n================ {name} (Z={z}, Z_net={z_net}) ================");

        let print_tbl = |tag: &str, tbl: &AbInitioRitzTable, dt: f64| {
            eprintln!(
                "  --- [{tag}] ({dt:.1}s, alpha_d={:.3}, alpha_q={:.2}) ---",
                tbl.alpha_d_core_au, tbl.alpha_q_core_au
            );
            let mut rms_dd0 = 0.0;
            let mut n_ref = 0usize;
            for &(lbl, _kap, exp_opt) in refs {
                let s = &tbl.series[lbl];
                if let Some((d0_exp, d2_exp)) = exp_opt {
                    let dd0 = s.ritz[0] - d0_exp;
                    rms_dd0 += dd0 * dd0;
                    n_ref += 1;
                    let e70_ab = s.energy_au(70, zf);
                    let mut d_ex = d0_exp;
                    for _ in 0..8 {
                        let ns = 70.0 - d_ex;
                        d_ex = d0_exp + d2_exp / (ns * ns);
                    }
                    let e70_exp = -0.5 * zf * zf / (70.0 - d_ex).powi(2);
                    let df70_mhz = (e70_ab - e70_exp) * HA_TO_MHZ;
                    let rel70 = (e70_ab - e70_exp).abs() / e70_exp.abs();
                    eprintln!(
                        "    {lbl:4} d0={:9.6} (exp={:9.6}, err={:+9.6}) d2={:+8.4} (exp={:+8.4}) | n=70: {:+7.2} MHz ({:.2e})",
                        s.ritz[0], d0_exp, dd0, s.ritz[1], d2_exp, df70_mhz, rel70
                    );
                } else {
                    eprintln!(
                        "    {lbl:4} d0={:9.6} d2={:+8.4} | Eb(70)={:.4} cm^-1 (ab initio prediction)",
                        s.ritz[0],
                        s.ritz[1],
                        -s.energy_au(70, zf) * fugu::constants::HA_TO_CM
                    );
                }
            }
            if n_ref > 0 {
                rms_dd0 = (rms_dd0 / n_ref as f64).sqrt();
                eprintln!("    RMS |Delta delta_0| ({n_ref} exp series) = {:.6}", rms_dd0);
            }
            let exp_e70 = |d0: f64, d2: f64| {
                let mut d = d0;
                for _ in 0..8 {
                    let ns = 70.0 - d;
                    d = d0 + d2 / (ns * ns);
                }
                -0.5 * zf * zf / (70.0 - d).powi(2)
            };
            if let (Some((s0, s2)), Some((p0, p2)), Some((d0, d2))) =
                (refs[0].2, refs[2].2, refs[4].2)
            {
                let s70 = tbl.series["S1/2"].energy_au(70, zf);
                let p70 = tbl.series["P3/2"].energy_au(70, zf);
                let d70 = tbl.series["D5/2"].energy_au(70, zf);
                let s70e = exp_e70(s0, s2);
                let p70e = exp_e70(p0, p2);
                let d70e = exp_e70(d0, d2);
                let err_sp = ((p70 - s70) - (p70e - s70e)) * HA_TO_MHZ;
                let err_pd = ((d70 - p70) - (d70e - p70e)) * HA_TO_MHZ;
                if refs.len() >= 7 {
                    if let Some((f0, f2)) = refs[6].2 {
                        let f70 = tbl.series["F7/2"].energy_au(70, zf);
                        let f70e = exp_e70(f0, f2);
                        let err_df = ((f70 - d70) - (f70e - d70e)) * HA_TO_MHZ;
                        eprintln!(
                            "    n=70 transitions: 70S->70P3/2 {err_sp:+.2} MHz | 70P3/2->70D5/2 {err_pd:+.2} MHz | 70D5/2->70F7/2 {err_df:+.2} MHz"
                        );
                    }
                } else {
                    eprintln!(
                        "    n=70 transitions: 70S->70P3/2 {err_sp:+.2} MHz | 70P3/2->70D5/2 {err_pd:+.2} MHz"
                    );
                }
            }
        };

        // 1. Shipped baseline: two-box `bloch_qdt --ccsdpt`
        let t0 = std::time::Instant::now();
        let tbl_base = compute_ab_initio_ritz_table_bloch_qdt(
            z,
            Some(a),
            z_net,
            &kappas,
            Some(BlochQdtCbsConfig::default()),
        );
        print_tbl("Shipped bloch_qdt+CC(T)", &tbl_base, t0.elapsed().as_secs_f64());

        // 2. Direct Threshold Bloch `EA-CCSD(T)` (`l_cc=4, l_full=8, nv=16, 5s` + 2b-Gaunt + SMS, no pp-tail)
        let t1 = std::time::Instant::now();
        let tbl_ccsd = compute_ab_initio_ritz_table_direct_bloch_cc(
            z,
            Some(a),
            z_net,
            &kappas,
            DirectBlochCcConfig { include_pp_tail: false, ..DirectBlochCcConfig::default() },
        );
        print_tbl("Direct EA-CCSD(T) l4/8/16/5s", &tbl_ccsd, t1.elapsed().as_secs_f64());

        // 3. Direct Threshold Bloch `EA-CCSD(T) + Bethe-Goldstone PP-tail` (`l_cc=4, l_full=8, nv=16, 5s`)
        let t2 = std::time::Instant::now();
        let tbl_pp = compute_ab_initio_ritz_table_direct_bloch_cc(
            z,
            Some(a),
            z_net,
            &kappas,
            DirectBlochCcConfig::default(),
        );
        print_tbl("Direct EA-CCSD(T)+PP l4/8/16/5s", &tbl_pp, t2.elapsed().as_secs_f64());
    }
}
