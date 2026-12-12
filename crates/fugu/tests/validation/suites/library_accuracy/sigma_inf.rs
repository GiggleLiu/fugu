use fugu::constants::HA_TO_CM;
use fugu::dcb::sigma_inf::{solve_cbs_ccsdpt_channels, SigmaInfConfig, SigmaInfEngine};
use fugu::{DcbConfig, DiracFockAtom};

#[test]
#[ignore = "heavy multi-atom benchmark"]
fn test_ab_initio_sigma_inf_rb_and_cs_benchmark() {
    // Pure ab initio Rb (Z=37) and Cs (Z=55) benchmark against NIST & ampsci Table II!
    for &(name, z, a, states) in &[
        (
            "Rb",
            37u32,
            85u32,
            &[
                ("5s1/2", -1i32, 0usize, 33690.81_f64),
                ("5p1/2", 1, 0, 21111.86),
                ("5p3/2", -2, 0, 20874.26),
                ("4d3/2", 2, 0, 14335.60),
                ("4d5/2", -3, 0, 14336.05),
                ("6s1/2", -1, 1, 13557.62),
                ("6p1/2", 1, 1, 9976.19),
                ("6p3/2", -2, 1, 9898.69),
            ][..],
        ),
        (
            "Cs",
            55u32,
            133u32,
            &[
                ("6s1/2", -1i32, 0usize, 31406.47_f64),
                ("6p1/2", 1, 0, 20228.20),
                ("6p3/2", -2, 0, 19674.16),
                ("5d3/2", 2, 0, 16907.21),
                ("5d5/2", -3, 0, 16809.62),
                ("7s1/2", -1, 1, 12870.94),
                ("7p1/2", 1, 1, 9641.12),
                ("7p3/2", -2, 1, 9460.06),
            ][..],
        ),
    ] {
        let mut dcfg = DcbConfig::standard(z, Some(a), 1);
        dcfg.r_max = 45.0;
        dcfg.n_spans = 42;
        dcfg.order_k = 9;
        dcfg.n_gauss = 11;
        dcfg.l_max = 6;
        let t0 = std::time::Instant::now();
        let df = DiracFockAtom::solve(dcfg);
        let scfg = SigmaInfConfig {
            l_max: 6,
            n_virt_per_kappa: 34,
            n_omega: 20,
            core_min_energy_au: Some(-60.0),
            ..SigmaInfConfig::default()
        };
        let eng = SigmaInfEngine::build(&df, scfg);
        let dt_build = t0.elapsed().as_secs_f64();
        eprintln!(
            "\n=== {name} (Z={z}) pure ab initio Sigma^(inf) (build {dt_build:.2}s, f_k={:.3?}) ===",
            &eng.screening_factors[..eng.screening_factors.len().min(6)]
        );
        for &(label, kap, order, exp_cm) in states {
            let st = eng.solve_brueckner_state(&df, kap, order).unwrap();
            let dhf_cm = -st.e_dhf_au * HA_TO_CM;
            let ds2_cm = -st.de_sigma2_au * HA_TO_CM;
            let br_cm = -st.e_brueckner_au * HA_TO_CM;
            let lex_cm = -st.de_l_extrap_au * HA_TO_CM;
            let fin_cm = -st.e_final_au * HA_TO_CM;
            let diff = fin_cm - exp_cm;
            let pct = 100.0 * diff / exp_cm;
            eprintln!(
                "  {label:6}: DHF={dhf_cm:8.1} dS2={ds2_cm:+7.1} Br={br_cm:8.1} lEx={lex_cm:+6.1} Final={fin_cm:8.1} Expt={exp_cm:8.1} Diff={diff:+7.1} cm^-1 ({pct:+.3}%)"
            );
        }
    }
}

#[test]
#[ignore = "heavy multi-atom benchmark"]
fn test_cbs_ccsdpt_four_atom_accuracy_rb_cs_ba_plus_fr() {
    type StateRef<'a> = (&'a str, i32, f64);
    type AtomRef<'a> = (&'a str, u32, u32, u32, &'a [StateRef<'a>]);
    let atoms: &[AtomRef<'_>] = &[
        (
            "Rb",
            37,
            85,
            1,
            &[
                ("5s1/2", -1, 33690.81),
                ("5p1/2", 1, 21111.86),
                ("5p3/2", -2, 20874.26),
                ("4d3/2", 2, 14335.60),
                ("4d5/2", -3, 14336.05),
            ],
        ),
        (
            "Cs",
            55,
            133,
            1,
            &[
                ("6s1/2", -1, 31406.47),
                ("6p1/2", 1, 20228.20),
                ("6p3/2", -2, 19674.16),
                ("5d3/2", 2, 16907.21),
                ("5d5/2", -3, 16809.62),
            ],
        ),
        (
            "Ba+",
            56,
            138,
            2,
            &[
                ("6s1/2", -1, 80686.30),
                ("6p1/2", 1, 60424.72),
                ("6p3/2", -2, 58733.89),
                ("5d3/2", 2, 75812.45),
                ("5d5/2", -3, 75011.55),
            ],
        ),
        (
            "Fr",
            87,
            212,
            1,
            &[
                ("7s1/2", -1, 32848.87),
                ("7p1/2", 1, 20611.46),
                ("7p3/2", -2, 18924.87),
                ("6d3/2", 2, 16618.99),
                ("6d5/2", -3, 16419.30),
            ],
        ),
    ];

    for &(name, z, a, z_net, states) in atoms {
        let mut dcfg = DcbConfig::standard(z, Some(a), z_net);
        dcfg.r_max = 42.0 / (z_net as f64);
        dcfg.n_spans = 40;
        dcfg.order_k = 9;
        dcfg.n_gauss = 11;
        dcfg.l_max = 6;
        let df = DiracFockAtom::solve(dcfg);
        let kappas: Vec<i32> = states.iter().map(|s| s.1).collect();

        for &(l_cc, nv_cc) in &[(3usize, 16usize), (4usize, 16usize)] {
            if l_cc == 4 && name != "Rb" && name != "Cs" {
                continue;
            }
            let t0 = std::time::Instant::now();
            let res = solve_cbs_ccsdpt_channels(&df, &kappas, l_cc, nv_cc, 5);
            let dt = t0.elapsed().as_secs_f64();
            eprintln!(
                "\n=== {name} (Z={z}, z_net={z_net}) pure ab initio CBS-CCSDvT (l_cc={l_cc}, nv={nv_cc}, {dt:.2}s) ==="
            );
            for &(label, kap, exp_cm) in states {
                let st = &res[&kap];
                let fin_cm = -st.e_final_au * HA_TO_CM;
                let diff_cm = fin_cm - exp_cm;
                let pct = 100.0 * diff_cm / exp_cm;
                eprintln!(
                    "  {label:6}: CCSD={:+7.1} pT={:+6.1} B33={:+5.1} T4p={:+6.1} Tblk={:+6.1} Tail(Inf1)={:+6.1} | err={diff_cm:+6.1} cm^-1 ({pct:+.3}%)",
                    -st.de_sd_au * HA_TO_CM,
                    -st.de_pt_au * HA_TO_CM,
                    -st.de_b33_au * HA_TO_CM,
                    -st.de_t4_proj_au * HA_TO_CM,
                    -st.de_t_blk_au * HA_TO_CM,
                    -st.de_cbs_tail_au * HA_TO_CM,
                );
                let tol_pct = if l_cc == 4 || name == "Ba+" {
                    0.25
                } else if name == "Fr" && label.ends_with("s1/2") {
                    0.60
                } else {
                    0.85
                };
                assert!(
                    pct.abs() < tol_pct,
                    "{name} {label} (l_cc={l_cc}) CBS-EA-CCSD(T) error too large: {diff_cm:+.1} cm^-1 ({pct:+.3}%)"
                );
            }
        }
    }
}
