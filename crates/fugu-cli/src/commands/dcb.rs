mod dispersion;

use anyhow::{bail, ensure, Result};
use serde::Serialize;

use fugu::constants::{l_letter, HA_TO_CM};
use fugu::{
    compute_ab_initio_ritz_table_bloch_qdt, compute_ab_initio_ritz_table_direct_bloch_cc,
    compute_cc_properties_cached, compute_dcb_ccsdpt_imag_pol_and_c6,
    compute_nuclear_radius_sensitivity, run_tier1_monovalent_with_rpa, solve_divalent_clock_4c,
    try_run_tier1_monovalent_ccsdpt_with_rpa, validate_closed_core, BlochQdtCbsConfig, BreitMode,
    CcConfig, CcReport, CcSectorKind, DcbConfig, DiracFockAtom, DirectBlochCcConfig,
    DivalentBlochMqdtWorkspace, DivalentCiConfig, DivalentClock4cConfig, LccsdConfig, Method,
    NuclearModel, NuclearMoments, NuclearRadiusSensitivity, QedConfig, QedModel, RecoilMode,
    Rpa4cSolution, SigmaInfConfig, SigmaInfEngine, Tier1CcsdptConfig,
};

use crate::{default_mass_for_z, load_species, with_methods, Cli, Commands};

pub(crate) fn run(cli: &Cli) -> Result<()> {
    match &cli.command {
        Commands::Dcb {
            z,
            mass_number,
            ion_charge,
            no_breit,
            gaunt_only,
            no_qed,
            qed_model,
            df_only,
            cc,
            no_recoil,
            dea,
            nuclear_spin,
            nuclear_mu,
            nuclear_q,
            triples,
            triples_core_nl,
            triples_l_max,
            triples_n_virt,
            triples_core_min_ha,
            triples_virt_per_kappa,
            triples_virt_l_max,
            cbs,
            no_pol,
            no_relaxed,
            l_max,
            n_spans,
            n_virt,
            r_max,
            core_min_ha,
            divalent_clock,
            divalent_e1,
            atom,
            n_orb,
            frozen_core,
            ccsdpt,
            c6,
            c6_timeout_ms,
            c6_memory_mib,
            bloch_qdt,
            direct_cc,
            ccsdt,
            l_cc,
            bloch_mqdt,
        } => {
            ensure!(*z >= 1, "--z must be >= 1, got {z}");
            ensure!(!*c6 || *cc || *ccsdpt, "--c6 requires --cc or --ccsdpt");
            if *cc {
                let model = parse_qed_model(&qed_model.to_lowercase())?;
                let nuclear_moments =
                    (nuclear_spin.is_some() || nuclear_q.is_some()).then(|| NuclearMoments {
                        spin_i: nuclear_spin.unwrap_or(0.0),
                        mu_nm: nuclear_mu.unwrap_or(0.0),
                        q_barn: *nuclear_q,
                    });
                let cfg = CcConfig {
                    z: *z,
                    mass_number: *mass_number,
                    ion_charge: *ion_charge,
                    l_max: *l_max,
                    n_fno: *n_virt,
                    n_spans: *n_spans,
                    r_max: *r_max,
                    core_min_energy_au: *core_min_ha,
                    breit: if *no_breit {
                        BreitMode::None
                    } else if *gaunt_only {
                        BreitMode::GauntOnly
                    } else {
                        BreitMode::FullStaticBreit
                    },
                    recoil: if *no_recoil {
                        RecoilMode::None
                    } else {
                        RecoilMode::RelativisticShabaev
                    },
                    qed: if *no_qed {
                        QedConfig::none()
                    } else {
                        QedConfig { model, ..Default::default() }
                    },
                    nuclear_moments,
                    include_relaxed_moments: !*no_relaxed,
                    include_triples: *triples,
                    triples_core_nl: *triples_core_nl,
                    triples_l_max: *triples_l_max,
                    triples_n_fno: *triples_n_virt,
                    triples_core_min_energy_au: *triples_core_min_ha,
                    triples_virt_per_kappa: *triples_virt_per_kappa,
                    triples_virt_l_max: *triples_virt_l_max,
                    include_cbs: *cbs,
                    include_polarizability: !*no_pol,
                    use_dea: *dea,
                };
                if *c6 {
                    return dispersion::run(
                        cli.json,
                        cfg,
                        c6_timeout_ms.unwrap_or(300_000),
                        c6_memory_mib.unwrap_or(512),
                    );
                }
                let cache = crate::cache_dir_for(cli);
                return print_cc_report(
                    cli.json,
                    &compute_cc_properties_cached(&cfg, cache.as_deref())?,
                );
            }
            let legacy_r_max = r_max.unwrap_or(DcbConfig::COMMAND_R_MAX);
            let r_max = &legacy_r_max;
            if *divalent_e1 {
                let mass = mass_number.ok_or_else(|| anyhow::anyhow!("--mass-number required"))?;
                let levels = if let Some(species) = atom {
                    let data = load_species(cli, Some(species))?;
                    ensure!(
                        data.species == *species
                            && data.atomic_number() == *z
                            && data.mass_amu.value.round() == f64::from(mass),
                        "catalog {species} does not match Z={z}, A={mass}"
                    );
                    Some(
                        data.mqdt
                            .ok_or_else(|| anyhow::anyhow!("no MQDT catalog for {species}"))?
                            .low_n_levels_cm,
                    )
                } else {
                    None
                };
                let default = fugu::LowNE1Config::default();
                let cfg = fugu::LowNE1Config {
                    r_max: *r_max,
                    n_spans: *n_spans,
                    l_max: *l_max,
                    n_orb_per_kappa: n_orb.unwrap_or(default.n_orb_per_kappa),
                    ..default
                };
                let table = fugu::solve_low_n_e1(*z, mass, levels.as_ref(), &cfg)
                    .map_err(anyhow::Error::msg)?;
                #[derive(Serialize)]
                struct Output<'a> {
                    #[serde(flatten)]
                    table: &'a fugu::LowNE1Table,
                    #[serde(skip_serializing_if = "Option::is_none")]
                    rates: Option<Vec<fugu::dcb::divalent_e1::CatalogE1Rate<'a>>>,
                }
                let out =
                    Output { table: &table, rates: levels.as_ref().map(|_| table.catalog_rates()) };
                println!(
                    "{}",
                    serde_json::to_string_pretty(&with_methods(&out, &[table.method()])?)?
                );
                return Ok(());
            }
            if *bloch_qdt {
                let z_net = ion_charge
                    .checked_add(1)
                    .ok_or_else(|| anyhow::anyhow!("--ion-charge value overflowed"))?;
                validate_closed_core(*z, z_net).map_err(|e| anyhow::anyhow!(e))?;
                let kappas = [-1i32, 1, -2, 2, -3, 3, -4, 4, -5];
                let t0 = std::time::Instant::now();
                let tab = if *direct_cc {
                    let mut cfg = DirectBlochCcConfig::default();
                    if let Some(lc) = *l_cc {
                        cfg.l_cc = lc.max(3);
                        cfg.l_full = cfg.l_full.max(cfg.l_cc);
                    }
                    cfg.use_ccsdt1b = *ccsdt;
                    compute_ab_initio_ritz_table_direct_bloch_cc(
                        *z,
                        *mass_number,
                        z_net,
                        &kappas,
                        cfg,
                    )
                } else {
                    let cbs = if *ccsdpt { Some(BlochQdtCbsConfig::default()) } else { None };
                    compute_ab_initio_ritz_table_bloch_qdt(*z, *mass_number, z_net, &kappas, cbs)
                };
                let dt = t0.elapsed().as_secs_f64();
                if cli.json {
                    #[derive(Serialize)]
                    struct BlochQdtJson<'a> {
                        method: Vec<Method>,
                        #[serde(flatten)]
                        table: &'a fugu::AbInitioRitzTable,
                        ccsdpt_calibrated: bool,
                        direct_cc: bool,
                        ccsdt1b: bool,
                        wall_time_s: f64,
                    }
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&BlochQdtJson {
                            method: bloch_methods(*ccsdpt || *direct_cc, *direct_cc && *ccsdt),
                            table: &tab,
                            ccsdpt_calibrated: *ccsdpt,
                            direct_cc: *direct_cc,
                            ccsdt1b: *ccsdt,
                            wall_time_s: dt,
                        })?
                    );
                } else {
                    let cal_tag = if *direct_cc {
                        if *ccsdt {
                            "4c DKB Direct Threshold Bloch EA-CCSDT-1b + 2b-Gaunt + SMS + PP-CBS"
                        } else {
                            "4c DKB Direct Threshold Bloch EA-CCSD(T) + 2b-Gaunt + SMS + PP-CBS"
                        }
                    } else if *ccsdpt {
                        "4c DKB Dirac-Bloch QDT + CBS-EA-CCSD(T)"
                    } else {
                        "4c DKB Dirac-Bloch QDT + Sigma^(inf)"
                    };
                    println!(
                        "{cal_tag}: Z={} (A={:?}, Z_net={})  [zero empirical data]",
                        tab.z, mass_number, tab.z_net
                    );
                    println!(
                        "  4c RPA core: alpha_d = {:.4} a0^3,  alpha_q = {:.3} a0^5",
                        tab.alpha_d_core_au, tab.alpha_q_core_au
                    );
                    if let Some(&(ns0, es0)) = tab.ground_energies_au.get("S1/2") {
                        println!("  ground {ns0}S1/2: I = {:.2} cm^-1", -es0 * HA_TO_CM);
                    }
                    println!("──────────────────────────────────────────────────────────────────────────────");
                    println!(
                        "  {:8} {:>10} {:>10} {:>10} {:>10} {:>14}",
                        "Series", "delta_0", "delta_2", "delta_4", "delta(70)", "Eb(70) [cm^-1]"
                    );
                    for lbl in
                        ["S1/2", "P1/2", "P3/2", "D3/2", "D5/2", "F5/2", "F7/2", "G7/2", "G9/2"]
                    {
                        if let Some(ser) = tab.series.get(lbl) {
                            let d70 = ser.delta_at_n(70);
                            let eb70 = -ser.energy_au(70, tab.z_net as f64) * HA_TO_CM;
                            println!(
                                "  {:8} {:>10.5} {:>10.4} {:>10.3} {:>10.5} {:>14.4}",
                                lbl, ser.ritz[0], ser.ritz[1], ser.ritz[2], d70, eb70
                            );
                        }
                    }
                    println!("──────────────────────────────────────────────────────────────────────────────");
                    println!("  wall time: {:.2} s", dt);
                }
                return Ok(());
            }
            if *bloch_mqdt {
                validate_closed_core(*z, 2).map_err(|e| anyhow::anyhow!(e))?;
                let r0 = if *z <= 2 {
                    18.0
                } else if *z <= 4 {
                    20.0
                } else {
                    24.0
                };
                let ci_cfg = if *z <= 2 {
                    DivalentCiConfig {
                        l_ci: 3,
                        n_orb_per_kappa: 12,
                        n_orb_high_l: 6,
                        include_sigma1: false,
                        include_sigma2: false,
                        include_l_extrap_sigma1: false,
                        ..DivalentCiConfig::default()
                    }
                } else {
                    DivalentCiConfig::default()
                };
                let targets = DivalentBlochMqdtWorkspace::default_target_kappas(*z);
                let cbs = if *ccsdpt { Some(BlochQdtCbsConfig::default()) } else { None };
                let t0 = std::time::Instant::now();
                let ws = DivalentBlochMqdtWorkspace::build_with_cbs_targets(
                    *z,
                    *mass_number,
                    r0,
                    ci_cfg,
                    targets,
                    cbs,
                );
                let secs = ws.build_standard_sectors(targets);
                let dt = t0.elapsed().as_secs_f64();

                let e40 = -0.5 / (40.0 * 40.0);
                #[derive(Serialize)]
                struct MqdtSectorJson {
                    sector: String,
                    n_open: usize,
                    n_closed: usize,
                    eigen_mus_nu40: Vec<f64>,
                    k_asymmetry_nu40: f64,
                    sample_levels: Vec<fugu::AbInitioDivalentLevel>,
                }
                #[derive(Serialize)]
                struct BlochMqdtJson {
                    z: u32,
                    mass_number: Option<u32>,
                    r0_a0: f64,
                    ccsdpt_targets: bool,
                    outer_channel_coupling: bool,
                    alpha_d_core_au: f64,
                    alpha_d_ion_au: f64,
                    sectors: Vec<MqdtSectorJson>,
                    wall_time_s: f64,
                }
                let mut sec_rows = Vec::new();
                for &lbl in &["0+", "1+", "0-", "1-", "2-", "2+", "3+", "3-"] {
                    if let Some(sec) = secs.get(lbl) {
                        let ev = sec.eval_open_mqdt(sec.threshold0_au + e40);
                        let (mus, asym) = match ev {
                            Some(e) => (e.eigen_mus, e.k_asymmetry),
                            None => (Vec::new(), 0.0),
                        };
                        let sample_levels = if lbl == "0+" || lbl == "2+" {
                            sec.find_bound_levels(10.0, 14.0, 0.05)
                        } else {
                            Vec::new()
                        };
                        sec_rows.push(MqdtSectorJson {
                            sector: lbl.to_string(),
                            n_open: sec.n_open,
                            n_closed: sec.channels.len().saturating_sub(sec.n_open),
                            eigen_mus_nu40: mus,
                            k_asymmetry_nu40: asym,
                            sample_levels,
                        });
                    }
                }
                let outer_channel_coupling = secs.values().any(|s| s.use_outer_channel_coupling);
                let out = BlochMqdtJson {
                    z: *z,
                    mass_number: *mass_number,
                    r0_a0: r0,
                    ccsdpt_targets: *ccsdpt,
                    outer_channel_coupling,
                    alpha_d_core_au: ws.alpha_d_core_au,
                    alpha_d_ion_au: ws.alpha_d_ion_au,
                    sectors: sec_rows,
                    wall_time_s: dt,
                };
                if cli.json {
                    let mut methods = vec![Method::DcbCi, Method::DiracBlochQdt];
                    if *ccsdpt {
                        Method::extend(&mut methods, [Method::CcsdPerturbativeTriples]);
                    }
                    println!("{}", serde_json::to_string_pretty(&with_methods(&out, &methods)?)?);
                } else {
                    let cal_tag = if *ccsdpt {
                        "4c Divalent Dirac-Bloch MQDT + CBS-EA-CCSD(T) targets"
                    } else {
                        "4c Divalent Dirac-Bloch MQDT (CI + Sigma_1^(inf) + Sigma_2^(RPA))"
                    };
                    println!(
                        "{cal_tag}: Z={} (A={:?}, r0={:.1} a0)  [zero empirical data]",
                        out.z, out.mass_number, out.r0_a0
                    );
                    println!(
                        "  4c RPA polarizabilities: alpha_d(core) = {:.3} a0^3,  alpha_d(Ion+) = {:.2} a0^3",
                        out.alpha_d_core_au, out.alpha_d_ion_au
                    );
                    println!("──────────────────────────────────────────────────────────────────────────────");
                    println!(
                        "  {:8} {:>6} {:>8} {:>32} {:>12}",
                        "Sector", "N_open", "N_closed", "mu_rho(nu=40) [mod 1]", "K_asym"
                    );
                    for row in &out.sectors {
                        let mus_s: Vec<String> =
                            row.eigen_mus_nu40.iter().map(|v| format!("{v:+.4}")).collect();
                        println!(
                            "  {:8} {:>6} {:>8} {:>32} {:>12.2e}",
                            row.sector,
                            row.n_open,
                            row.n_closed,
                            mus_s.join(", "),
                            row.k_asymmetry_nu40
                        );
                    }
                    println!("──────────────────────────────────────────────────────────────────────────────");
                    println!("  wall time: {:.2} s", out.wall_time_s);
                }
                return Ok(());
            }
            if *divalent_clock {
                validate_closed_core(*z, 2).map_err(|e| anyhow::anyhow!(e))?;
                let qed_norm = qed_model.to_lowercase();
                let parsed_qed_model = parse_qed_model(&qed_norm)?;
                let l_eff = if *l_max == 4 { 6 } else { *l_max };
                let spans_eff = if *n_spans == 32 { 36 } else { *n_spans };
                let r_eff = if (*r_max - 45.0).abs() < 1.0e-9 { 26.0 } else { *r_max };
                let mut df_cfg = DcbConfig::standard(*z, *mass_number, 2);
                df_cfg.r_max = r_eff;
                df_cfg.n_spans = spans_eff;
                df_cfg.order_k = 8;
                df_cfg.n_gauss = 9;
                df_cfg.l_max = l_eff;
                if *no_breit {
                    df_cfg.breit_mode = BreitMode::None;
                    df_cfg.breit_in_scf = false;
                } else if *gaunt_only {
                    df_cfg.breit_mode = BreitMode::GauntOnly;
                    df_cfg.breit_in_scf = true;
                }
                if *no_qed {
                    df_cfg.qed = QedConfig::none();
                    df_cfg.qed_in_scf = false;
                } else {
                    df_cfg.qed.model = parsed_qed_model;
                }
                let t0 = std::time::Instant::now();
                let df = DiracFockAtom::solve(df_cfg);
                let scfg = SigmaInfConfig {
                    l_max: l_eff,
                    n_virt_per_kappa: 30,
                    n_omega: 14,
                    core_min_energy_au: Some(-80.0),
                    kernel_rank_tol: 1.0e-10,
                    n_brueckner_orbs: 16,
                    extrapolate_l_max: true,
                    ..SigmaInfConfig::default()
                };
                let eng = SigmaInfEngine::build(&df, scfg);
                let build_s = t0.elapsed().as_secs_f64();
                let open_shells = if *frozen_core {
                    Vec::new()
                } else {
                    DivalentClock4cConfig::recommended_open_core_shells(*z)
                };
                let t1 = std::time::Instant::now();
                let mut clk_cfg = DivalentClock4cConfig {
                    open_core_shells: open_shells,
                    low_n_levels_cm: None,
                    ..DivalentClock4cConfig::default()
                };
                if *ccsdpt {
                    let lams = fugu::compute_divalent_ion_ccsdpt_lambdas(&df, &eng, 4, 18, 5);
                    if !lams.is_empty() {
                        clk_cfg.ci_cfg.sigma1_scale_by_kappa = lams;
                        clk_cfg.ci_cfg.include_l_extrap_sigma1 = false;
                    }
                }
                let res = solve_divalent_clock_4c(&df, &eng, &clk_cfg);
                let solve_s = t1.elapsed().as_secs_f64();
                if cli.json {
                    #[derive(Serialize)]
                    struct Clock4cJson<'a> {
                        method: Vec<Method>,
                        #[serde(flatten)]
                        result: &'a fugu::DivalentClock4cResult,
                        build_time_s: f64,
                        solve_time_s: f64,
                    }
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&Clock4cJson {
                            method: if clk_cfg.ci_cfg.sigma1_scale_by_kappa.is_empty() {
                                vec![Method::DcbCi]
                            } else {
                                vec![Method::CcsdPerturbativeTriples, Method::DcbCi]
                            },
                            result: &res,
                            build_time_s: build_s,
                            solve_time_s: solve_s,
                        })?
                    );
                } else {
                    let core_desc = if res.open_core_shells.is_empty() {
                        "frozen-core 2v".to_string()
                    } else {
                        let sh: Vec<String> = res
                            .open_core_shells
                            .iter()
                            .map(|&(n, l)| format!("{n}{}", l_letter(l).to_lowercase()))
                            .collect();
                        if res.n_csf_4p1h_1e > 0 {
                            format!(
                                "open-{} MR-RPA ({} 3p1h, {} 4p1h CSFs)",
                                sh.join(","),
                                res.n_csf_3p1h_1o,
                                res.n_csf_4p1h_1e
                            )
                        } else {
                            format!(
                                "open-{} 2v+3p1h ({} 3p1h CSFs)",
                                sh.join(","),
                                res.n_csf_3p1h_1o
                            )
                        }
                    };
                    println!(
                        "4c DKB Divalent Clock: Z={} (A={:?})  [{}]",
                        res.z, mass_number, core_desc
                    );
                    println!(
                        "  IP        = {:9.2} cm^-1   3P0 = {:9.2} cm^-1   3P1 = {:9.2} cm^-1",
                        res.ip_cm, res.e_3p0_cm, res.e_3p1_cm
                    );
                    println!(
                        "  1P1       = {:9.2} cm^-1   |<1S0||d||1P1>| = {:.4} e a0  (w_3p1h = {:.1}%)",
                        res.e_1p1_cm,
                        res.d_1s0_1p1_au,
                        100.0 * res.intruder_weight_in_1p1
                    );
                    if let Some(e_intr) = res.dominant_intruder_cm {
                        println!(
                            "  Intruder  = {:9.2} cm^-1   (lowest >40% 3p1h J=1^- root)",
                            e_intr
                        );
                    }
                    println!(
                        "  alpha0    : 1S0 = {:7.2} a0^3,  3P0 = {:7.2} a0^3,  Delta alpha = {:+7.2} a0^3  (alpha_core = {:.2})",
                        res.alpha0_1s0_au, res.alpha0_3p0_au, res.delta_alpha0_au, res.alpha_core_0_au
                    );
                    if let Some(lam) = res.magic_wavelength_zero_shot_nm {
                        println!("  lambda_m  = {:.3} nm (pure ab initio zero-shot)", lam);
                    }
                    println!(
                        "  timing    : build = {:.2} s,  clock+RPA = {:.2} s,  total = {:.2} s",
                        build_s,
                        solve_s,
                        build_s + solve_s
                    );
                }
                return Ok(());
            }
            let z_net = ion_charge
                .checked_add(1)
                .ok_or_else(|| anyhow::anyhow!("--ion-charge value overflowed"))?;
            validate_closed_core(*z, z_net).map_err(|e| anyhow::anyhow!(e))?;
            ensure!(*n_spans >= 4, "--n-spans must be >= 4 for DKB B-spline cavity, got {n_spans}");
            ensure!(
                r_max.is_finite() && *r_max > 0.0,
                "--r-max must be finite and positive, got {r_max}"
            );
            ensure!(
                *l_max >= 1,
                "--l-max must be >= 1 to compute ns and np1/2,3/2 states, got {l_max}"
            );
            ensure!(
                *df_only || *n_virt >= 1,
                "--n-virt must be >= 1 when running LCCSD (or pass --df-only), got {n_virt}"
            );
            ensure!(core_min_ha.is_finite(), "--core-min-ha must be finite, got {core_min_ha}");
            let qed_norm = qed_model.to_lowercase();
            let parsed_qed_model = parse_qed_model(&qed_norm)?;

            let mut df_cfg = DcbConfig::standard(*z, *mass_number, z_net);
            if *ccsdpt {
                let l_eff = if *l_max == 4 { 6 } else { *l_max };
                let spans_eff = if *n_spans == 32 { 36 } else { *n_spans };
                let r_eff = if (*r_max - 45.0).abs() < 1.0e-9 {
                    45.0 / (z_net as f64).powf(0.45)
                } else {
                    *r_max
                };
                df_cfg.r_max = r_eff;
                df_cfg.n_spans = spans_eff;
                df_cfg.order_k = 8;
                df_cfg.n_gauss = 9;
                df_cfg.l_max = l_eff;
            } else {
                df_cfg.set_command_basis(*r_max, *n_spans, *l_max);
            }
            if *no_breit {
                df_cfg.breit_mode = BreitMode::None;
                df_cfg.breit_in_scf = false;
            } else if *gaunt_only {
                df_cfg.breit_mode = BreitMode::GauntOnly;
                df_cfg.breit_in_scf = true;
            }
            if *no_qed {
                df_cfg.qed = QedConfig::none();
                df_cfg.qed_in_scf = false;
            } else {
                df_cfg.qed.model = parsed_qed_model;
            }

            let t0 = std::time::Instant::now();
            let df = DiracFockAtom::solve(df_cfg.clone());
            let df_s = t0.elapsed().as_secs_f64();

            let (r_rms_fm, nuc_desc) = match df_cfg.nuclear {
                NuclearModel::Point => (0.0, "Point".to_string()),
                NuclearModel::Fermi { r_rms_fm, .. } => {
                    (r_rms_fm, format!("Fermi(r_rms={r_rms_fm:.4} fm)"))
                }
            };
            let breit_str = match df_cfg.breit_mode {
                BreitMode::None => "none",
                BreitMode::GauntOnly => "gaunt-scf",
                BreitMode::FullStaticBreit => "full-static-scf",
            };
            let qed_str = if *no_qed { "none" } else { qed_norm.as_str() };
            let ham_tag = match df_cfg.breit_mode {
                BreitMode::None => "DC",
                BreitMode::GauntOnly => "DC+Gaunt",
                BreitMode::FullStaticBreit => "DCB",
            };
            let qed_tag = if *no_qed { String::new() } else { format!("+QED({qed_norm})") };

            if *ccsdpt {
                let mut cc_cfg = Tier1CcsdptConfig::default();
                if *n_virt != 20 {
                    cc_cfg.n_virt_cc = *n_virt;
                }
                let t1 = std::time::Instant::now();
                let (sum, rpa_conv, c6_ground_au) = if *c6 {
                    let (s, curve) = compute_dcb_ccsdpt_imag_pol_and_c6(
                        &df,
                        &cc_cfg,
                        fugu::dcb::sigma_inf::DCB_CASIMIR_POLDER_NODES,
                    );
                    ensure!(
                        s.ccsd_converged && curve.all_rpa_converged,
                        "4c DCB CBS-EA-CCSD(T)+C6 failed to converge (Z={}, scf={}, ccsd={}, imag_rpa={})",
                        z,
                        s.scf_converged,
                        s.ccsd_converged,
                        curve.all_rpa_converged
                    );
                    (s, curve.all_rpa_converged, Some(curve.c6_homo_au))
                } else {
                    let rpa0 = Rpa4cSolution::solve(&df, 1, 0.0);
                    let s = try_run_tier1_monovalent_ccsdpt_with_rpa(&df, &rpa0, &cc_cfg)?;
                    (s, rpa0.converged, None)
                };
                let cc_s = t1.elapsed().as_secs_f64();
                let nuc_sens = compute_nuclear_radius_sensitivity(&df, *mass_number);
                let method_str = format!(
                    "4c-DKB-{ham_tag}{qed_tag}+CBS-EA-CCSD(T)+Brueckner+4c-RPA (zero empirical data)"
                );
                #[derive(Serialize)]
                struct DcbCcsdptJson {
                    z: u32,
                    mass_number: Option<u32>,
                    z_net: u32,
                    nucleus: String,
                    r_rms_fm: f64,
                    breit: String,
                    qed: String,
                    method: String,
                    l_max_full: usize,
                    l_cc: usize,
                    n_virt_cc: usize,
                    n_spans: usize,
                    r_max: f64,
                    scf_converged: bool,
                    rpa_converged: bool,
                    ccsd_converged: bool,
                    core_cc_iterations: usize,
                    core_cc_residual: f64,
                    i_s_df_cm: f64,
                    i_p1_df_cm: f64,
                    i_p3_df_cm: f64,
                    fs_df_cm: f64,
                    i_s_ccsdpt_cm: f64,
                    i_p1_ccsdpt_cm: f64,
                    i_p3_ccsdpt_cm: f64,
                    fs_ccsdpt_cm: f64,
                    d1_au: f64,
                    d2_au: f64,
                    d1_breakdown: fugu::CcsdptDipoleBreakdown,
                    d2_breakdown: fugu::CcsdptDipoleBreakdown,
                    lambda_bo: [f64; 3],
                    alpha_core_rpa_au: f64,
                    delta_alpha_vc_au: f64,
                    alpha_tail_au: f64,
                    alpha0_ccsdpt_au: f64,
                    #[serde(skip_serializing_if = "Option::is_none")]
                    c6_ground_au: Option<f64>,
                    nuclear_radius_sensitivity: Option<NuclearRadiusSensitivity>,
                    s_state: fugu::CbsSdptState,
                    p1_state: fugu::CbsSdptState,
                    p3_state: fugu::CbsSdptState,
                    df_time_s: f64,
                    ccsdpt_time_s: f64,
                }
                let i_s_df = -sum.s_state.e_dhf_au * HA_TO_CM;
                let i_p1_df = -sum.p1_state.e_dhf_au * HA_TO_CM;
                let i_p3_df = -sum.p3_state.e_dhf_au * HA_TO_CM;
                let i_s_cc = -sum.s_state.e_final_au * HA_TO_CM;
                let i_p1_cc = -sum.p1_state.e_final_au * HA_TO_CM;
                let i_p3_cc = -sum.p3_state.e_final_au * HA_TO_CM;
                let out = DcbCcsdptJson {
                    z: *z,
                    mass_number: *mass_number,
                    z_net,
                    nucleus: nuc_desc.clone(),
                    r_rms_fm,
                    breit: breit_str.to_string(),
                    qed: qed_str.to_string(),
                    method: method_str,
                    l_max_full: df_cfg.l_max,
                    l_cc: cc_cfg.l_cc.min(df_cfg.l_max),
                    n_virt_cc: cc_cfg.n_virt_cc,
                    n_spans: df_cfg.n_spans,
                    r_max: df_cfg.r_max,
                    scf_converged: df.scf_converged,
                    rpa_converged: rpa_conv,
                    ccsd_converged: sum.ccsd_converged,
                    core_cc_iterations: sum.core_cc_iterations,
                    core_cc_residual: sum.core_cc_residual,
                    i_s_df_cm: i_s_df,
                    i_p1_df_cm: i_p1_df,
                    i_p3_df_cm: i_p3_df,
                    fs_df_cm: i_p1_df - i_p3_df,
                    i_s_ccsdpt_cm: i_s_cc,
                    i_p1_ccsdpt_cm: i_p1_cc,
                    i_p3_ccsdpt_cm: i_p3_cc,
                    fs_ccsdpt_cm: i_p1_cc - i_p3_cc,
                    d1_au: sum.d1.d_ccsdpt_au.abs(),
                    d2_au: sum.d2.d_ccsdpt_au.abs(),
                    d1_breakdown: sum.d1.clone(),
                    d2_breakdown: sum.d2.clone(),
                    lambda_bo: [sum.lambda_bo_s, sum.lambda_bo_p1, sum.lambda_bo_p3],
                    alpha_core_rpa_au: sum.alpha_core_au,
                    delta_alpha_vc_au: sum.delta_alpha_vc_au,
                    alpha_tail_au: sum.alpha_tail_au,
                    alpha0_ccsdpt_au: sum.alpha0_ccsdpt_au,
                    c6_ground_au,
                    nuclear_radius_sensitivity: nuc_sens,
                    s_state: sum.s_state,
                    p1_state: sum.p1_state,
                    p3_state: sum.p3_state,
                    df_time_s: df_s,
                    ccsdpt_time_s: cc_s,
                };
                if cli.json {
                    let mut json = with_methods(&out, &[Method::CcsdPerturbativeTriples])?;
                    json["field_methods"] = serde_json::json!({
                        "i_s_df_cm": [Method::DiracFockRpa],
                        "i_p1_df_cm": [Method::DiracFockRpa],
                        "i_p3_df_cm": [Method::DiracFockRpa],
                        "fs_df_cm": [Method::DiracFockRpa],
                        "alpha_core_rpa_au": [Method::DiracFockRpa],
                        "delta_alpha_vc_au": [Method::DiracFockRpa],
                        "c6_ground_au": [Method::CcsdPerturbativeTriples, Method::CasimirPolder],
                    });
                    println!("{}", serde_json::to_string_pretty(&json)?);
                } else {
                    println!(
                        "4c DKB CBS-EA-CCSD(T) Ab Initio Structure: Z={} (Z_net={}, {}, Breit={}, QED={})",
                        out.z, out.z_net, out.nucleus, out.breit, out.qed
                    );
                    println!("──────────────────────────────────────────────────────────────────────────────");
                    println!("  {:18} {:>12} {:>14}", "Quantity", "DF [cm^-1]", "CCSD(T) [cm^-1]");
                    println!(
                        "  {:18} {:>12.2} {:>14.2}",
                        "I(ns1/2)", out.i_s_df_cm, out.i_s_ccsdpt_cm
                    );
                    println!(
                        "  {:18} {:>12.2} {:>14.2}",
                        "I(np1/2)", out.i_p1_df_cm, out.i_p1_ccsdpt_cm
                    );
                    println!(
                        "  {:18} {:>12.2} {:>14.2}",
                        "I(np3/2)", out.i_p3_df_cm, out.i_p3_ccsdpt_cm
                    );
                    println!(
                        "  {:18} {:>12.2} {:>14.2}",
                        "FS(np3/2 - np1/2)", out.fs_df_cm, out.fs_ccsdpt_cm
                    );
                    println!("──────────────────────────────────────────────────────────────────────────────");
                    println!(
                        "  |D1(ns-np1/2)|     {:.4} e a0  [DF={:.4}, RPA(DF)={:.4}, BO={:.4}]",
                        out.d1_au,
                        out.d1_breakdown.z_df.abs(),
                        out.d1_breakdown.z_rpa_df.abs(),
                        out.d1_breakdown.z_bo_bare.abs()
                    );
                    println!(
                        "  |D2(ns-np3/2)|     {:.4} e a0  [DF={:.4}, RPA(DF)={:.4}, BO={:.4}]",
                        out.d2_au,
                        out.d2_breakdown.z_df.abs(),
                        out.d2_breakdown.z_rpa_df.abs(),
                        out.d2_breakdown.z_bo_bare.abs()
                    );
                    println!(
                        "  alpha_core (4c)    {:.3} a0^3  (Delta_alpha_vc = {:+.3}, tail = {:.3} a0^3)",
                        out.alpha_core_rpa_au, out.delta_alpha_vc_au, out.alpha_tail_au
                    );
                    println!("  alpha_0 (CCSD(T))  {:.2} a0^3", out.alpha0_ccsdpt_au);
                    if let Some(c6_val) = out.c6_ground_au {
                        println!("  C6_ground (4c RPA) {:.2} E_h a0^6", c6_val);
                    }
                    if let Some(ref ns) = out.nuclear_radius_sensitivity {
                        println!(
                            "  nuclear r_rms 1σ   ±{:.4} fm  =>  dI(ns) = {:+.4} cm^-1,  dFS = {:+.4} cm^-1",
                            ns.r_rms_unc_fm, ns.di_s_cm, ns.dfs_p_cm
                        );
                    } else {
                        println!(
                            "  nuclear r_rms 1σ   unavailable (unlisted isotope or point nucleus)"
                        );
                    }
                    println!(
                        "  wall time          DF={:.2}s, CBS-EA-CCSD(T)+BO+RPA={:.2}s, total={:.2}s",
                        out.df_time_s,
                        out.ccsdpt_time_s,
                        out.df_time_s + out.ccsdpt_time_s
                    );
                }
                return Ok(());
            }
            let method_str = if *df_only {
                format!("4c-DKB-{ham_tag}{qed_tag}+RPA")
            } else {
                format!("4c-DKB-{ham_tag}{qed_tag}+RPA+LCCSD (zero lambda_l scaling)")
            };

            #[derive(Serialize)]
            struct DcbDipoleJson {
                z_df: f64,
                z_core_pol: f64,
                z_brueckner: f64,
                z_higher_and_sr: f64,
                norm_factor: f64,
                d_sd_au: f64,
            }
            #[derive(Serialize)]
            struct DcbOutputJson {
                z: u32,
                mass_number: Option<u32>,
                z_net: u32,
                nucleus: String,
                r_rms_fm: f64,
                breit: String,
                qed: String,
                method: String,
                l_max: usize,
                n_spans: usize,
                n_virt: usize,
                r_max: f64,
                core_min_ha: f64,
                scf_converged: bool,
                scf_iterations: usize,
                rpa_converged: bool,
                rpa_iterations: usize,
                lccsd_converged: Option<bool>,
                i_s_df_cm: f64,
                i_p1_df_cm: f64,
                i_p3_df_cm: f64,
                fs_df_cm: f64,
                i_s_sd_cm: Option<f64>,
                i_p1_sd_cm: Option<f64>,
                i_p3_sd_cm: Option<f64>,
                fs_sd_cm: Option<f64>,
                d1: Option<DcbDipoleJson>,
                d2: Option<DcbDipoleJson>,
                d1_rpa_au: f64,
                d2_rpa_au: f64,
                alpha_core_rpa_au: f64,
                delta_alpha_vc_au: f64,
                alpha0_sd_au: Option<f64>,
                df_time_s: f64,
                lccsd_time_s: f64,
            }

            let vs_df =
                df.lowest_valence(0, 0.5).ok_or_else(|| anyhow::anyhow!("missing valence s1/2"))?;
            let vp1_df =
                df.lowest_valence(1, 0.5).ok_or_else(|| anyhow::anyhow!("missing valence p1/2"))?;
            let vp3_df =
                df.lowest_valence(1, 1.5).ok_or_else(|| anyhow::anyhow!("missing valence p3/2"))?;
            let rpa0 = Rpa4cSolution::solve(&df, 1, 0.0);
            ensure!(df.scf_converged, "4c Dirac-Fock SCF failed to converge (Z={z})");
            ensure!(rpa0.converged, "4c static dipole TDHF-RPA failed to converge (Z={z})");
            let d1_rpa = rpa0.reduced_matrix_element(&df, vp1_df, vs_df).abs();
            let d2_rpa = rpa0.reduced_matrix_element(&df, vp3_df, vs_df).abs();
            let dvc_rpa = rpa0.delta_alpha_vc_au(&df, vs_df);

            let (lccsd_s, sum_opt) = if *df_only {
                (0.0, None)
            } else {
                let lcc_cfg = LccsdConfig {
                    breit_mode: BreitMode::None,
                    l_max: *l_max,
                    n_virt_per_kappa: *n_virt,
                    k_max: 2 * (*l_max),
                    kernel_rank_tol: 1.0e-10,
                    max_iters: 30,
                    tol: 1.0e-6,
                    mixing: 0.65,
                    core_min_energy_au: if *core_min_ha < 0.0 { Some(*core_min_ha) } else { None },
                    ..Default::default()
                };
                let t1 = std::time::Instant::now();
                let s = run_tier1_monovalent_with_rpa(&df, &rpa0, &lcc_cfg);
                ensure!(
                    s.lccsd_converged,
                    "4c DCB LCCSD failed to converge (Z={z}, core_res={:.3e}, s_res={:.3e}, p1_res={:.3e}, p3_res={:.3e})",
                    s.core_residual,
                    s.s_residual,
                    s.p1_residual,
                    s.p3_residual
                );
                (t1.elapsed().as_secs_f64(), Some(s))
            };

            let i_s_df = -vs_df.energy_au * HA_TO_CM;
            let i_p1_df = -vp1_df.energy_au * HA_TO_CM;
            let i_p3_df = -vp3_df.energy_au * HA_TO_CM;
            let fs_df = i_p1_df - i_p3_df;

            let out = DcbOutputJson {
                z: *z,
                mass_number: *mass_number,
                z_net,
                nucleus: nuc_desc.clone(),
                r_rms_fm,
                breit: breit_str.to_string(),
                qed: qed_str.to_string(),
                method: method_str,
                l_max: *l_max,
                n_spans: *n_spans,
                n_virt: *n_virt,
                r_max: *r_max,
                core_min_ha: *core_min_ha,
                scf_converged: df.scf_converged,
                scf_iterations: df.scf_iterations,
                rpa_converged: rpa0.converged,
                rpa_iterations: rpa0.iterations,
                lccsd_converged: sum_opt.as_ref().map(|s| s.lccsd_converged),
                i_s_df_cm: i_s_df,
                i_p1_df_cm: i_p1_df,
                i_p3_df_cm: i_p3_df,
                fs_df_cm: fs_df,
                i_s_sd_cm: sum_opt.as_ref().map(|s| -s.e_s_sd_au * HA_TO_CM),
                i_p1_sd_cm: sum_opt.as_ref().map(|s| -s.e_p1_sd_au * HA_TO_CM),
                i_p3_sd_cm: sum_opt.as_ref().map(|s| -s.e_p3_sd_au * HA_TO_CM),
                fs_sd_cm: sum_opt.as_ref().map(|s| (s.e_p3_sd_au - s.e_p1_sd_au) * HA_TO_CM),
                d1: sum_opt.as_ref().map(|s| DcbDipoleJson {
                    z_df: s.d1.z_df,
                    z_core_pol: s.d1.z_core_pol,
                    z_brueckner: s.d1.z_brueckner,
                    z_higher_and_sr: s.d1.z_higher_and_sr,
                    norm_factor: s.d1.norm_factor,
                    d_sd_au: s.d1.d_sd_au.abs(),
                }),
                d2: sum_opt.as_ref().map(|s| DcbDipoleJson {
                    z_df: s.d2.z_df,
                    z_core_pol: s.d2.z_core_pol,
                    z_brueckner: s.d2.z_brueckner,
                    z_higher_and_sr: s.d2.z_higher_and_sr,
                    norm_factor: s.d2.norm_factor,
                    d_sd_au: s.d2.d_sd_au.abs(),
                }),
                d1_rpa_au: d1_rpa,
                d2_rpa_au: d2_rpa,
                alpha_core_rpa_au: rpa0.alpha_core_au,
                delta_alpha_vc_au: dvc_rpa,
                alpha0_sd_au: sum_opt.as_ref().map(|s| s.alpha0_sd_au),
                df_time_s: df_s,
                lccsd_time_s: lccsd_s,
            };

            if cli.json {
                let method =
                    if sum_opt.is_some() { Method::LinearisedCcsd } else { Method::DiracFockRpa };
                let mut json = with_methods(&out, &[method])?;
                json["field_methods"] = serde_json::json!({
                    "i_s_df_cm": [Method::DiracFockRpa],
                    "i_p1_df_cm": [Method::DiracFockRpa],
                    "i_p3_df_cm": [Method::DiracFockRpa],
                    "fs_df_cm": [Method::DiracFockRpa],
                    "d1_rpa_au": [Method::DiracFockRpa],
                    "d2_rpa_au": [Method::DiracFockRpa],
                    "alpha_core_rpa_au": [Method::DiracFockRpa],
                    "delta_alpha_vc_au": [Method::DiracFockRpa],
                });
                println!("{}", serde_json::to_string_pretty(&json)?);
            } else {
                println!(
                    "4c DKB Ab Initio Atomic Structure: Z={} (Z_net={}, {}, Breit={}, QED={})",
                    out.z, out.z_net, out.nucleus, out.breit, out.qed
                );
                println!("──────────────────────────────────────────────────────────────────────────────");
                println!("  {:18} {:>12} {:>12}", "Quantity", "DF [cm^-1]", "LCCSD [cm^-1]");
                println!(
                    "  {:18} {:>12.2} {:>12}",
                    "I(ns1/2)",
                    out.i_s_df_cm,
                    out.i_s_sd_cm.map(|v| format!("{v:.2}")).unwrap_or_else(|| "-".into())
                );
                println!(
                    "  {:18} {:>12.2} {:>12}",
                    "I(np1/2)",
                    out.i_p1_df_cm,
                    out.i_p1_sd_cm.map(|v| format!("{v:.2}")).unwrap_or_else(|| "-".into())
                );
                println!(
                    "  {:18} {:>12.2} {:>12}",
                    "I(np3/2)",
                    out.i_p3_df_cm,
                    out.i_p3_sd_cm.map(|v| format!("{v:.2}")).unwrap_or_else(|| "-".into())
                );
                println!(
                    "  {:18} {:>12.2} {:>12}",
                    "FS(np3/2 - np1/2)",
                    out.fs_df_cm,
                    out.fs_sd_cm.map(|v| format!("{v:.2}")).unwrap_or_else(|| "-".into())
                );
                println!("──────────────────────────────────────────────────────────────────────────────");
                if let (Some(d1), Some(d2)) = (&out.d1, &out.d2) {
                    println!(
                        "  |D1(ns-np1/2)|     {:.4} e a0  [DF={:+.4}, CP={:+.4}, BO={:+.4}, SR={:+.4}, N={:.5}]",
                        d1.d_sd_au, d1.z_df, d1.z_core_pol, d1.z_brueckner, d1.z_higher_and_sr, d1.norm_factor
                    );
                    println!(
                        "  |D2(ns-np3/2)|     {:.4} e a0  [DF={:+.4}, CP={:+.4}, BO={:+.4}, SR={:+.4}, N={:.5}]",
                        d2.d_sd_au, d2.z_df, d2.z_core_pol, d2.z_brueckner, d2.z_higher_and_sr, d2.norm_factor
                    );
                } else {
                    println!("  |D1| (4c RPA)      {:.4} e a0", out.d1_rpa_au);
                    println!("  |D2| (4c RPA)      {:.4} e a0", out.d2_rpa_au);
                }
                println!(
                    "  alpha_core (4c)    {:.3} a0^3  (Delta_alpha_vc = {:+.3} a0^3)",
                    out.alpha_core_rpa_au, out.delta_alpha_vc_au
                );
                if let Some(a0) = out.alpha0_sd_au {
                    println!("  alpha_0 (ab init)  {:.2} a0^3", a0);
                }
                println!(
                    "  wall time          DF={:.2}s, LCCSD={:.2}s, total={:.2}s",
                    out.df_time_s,
                    out.lccsd_time_s,
                    out.df_time_s + out.lccsd_time_s
                );
            }
        }
        Commands::Ritz { z, mass_number, mass, ion_charge, method, l_cc, out } => {
            let z_net = ion_charge + 1;
            let mass_amu = mass.unwrap_or_else(|| {
                mass_number.map(|a| a as f64).unwrap_or_else(|| default_mass_for_z(*z))
            });
            let mut atom = fugu::AtomData::ab_initio(*z, mass_amu, *ion_charge)?;
            let kappas = [-1i32, 1, -2, 2, -3, 3, -4, 4, -5];
            let (tab, tag) = match method.to_ascii_lowercase().as_str() {
                "bloch-qdt" => (
                    fugu::try_compute_ab_initio_ritz_table_bloch_qdt(
                        *z,
                        *mass_number,
                        z_net,
                        &kappas,
                        None,
                    )?,
                    "4c DKB DCB+QED+Bloch-QDT+Sigma^(inf) (certified zero-fit)",
                ),
                "ccsdpt" => (
                    fugu::try_compute_ab_initio_ritz_table_bloch_qdt(
                        *z,
                        *mass_number,
                        z_net,
                        &kappas,
                        Some(BlochQdtCbsConfig::default()),
                    )?,
                    "4c DKB DCB+QED+Bloch-QDT+CBS-EA-CCSD(T) (certified zero-fit)",
                ),
                "direct-cc" => {
                    let mut cfg = DirectBlochCcConfig::default();
                    if let Some(lc) = l_cc {
                        cfg.l_cc = *lc;
                    }
                    (
                        fugu::try_compute_ab_initio_ritz_table_direct_bloch_cc(
                            *z,
                            *mass_number,
                            z_net,
                            &kappas,
                            &cfg,
                        )?,
                        "4c DKB Direct Threshold Bloch EA-CCSD(T)+PP (certified zero-fit)",
                    )
                }
                other => {
                    bail!("unknown --method '{other}'; expected bloch-qdt, ccsdpt, or direct-cc")
                }
            };
            let rmu_scale = atom.r_mu_cm.value / fugu::constants::R_INF_CM;
            let ha_mu_cm = HA_TO_CM * rmu_scale;
            let suffix = if *ion_charge == 1 { "+" } else { "" };
            atom.species = format!("Z{z}{suffix}(ritz-{method})");
            atom.alpha_d_core_au = fugu::atoms::Quantity {
                value: tab.alpha_d_core_au,
                unit: "a0^3".to_string(),
                source: "4c DKB TDHF-RPA".to_string(),
                uncertainty: None,
            };
            atom.alpha_q_core_au = fugu::atoms::Quantity {
                value: tab.alpha_q_core_au,
                unit: "a0^5".to_string(),
                source: "4c DKB TDHF-RPA".to_string(),
                uncertainty: None,
            };
            let mut low_n_anchors = std::collections::BTreeMap::new();
            for (ch_lbl, &(n0, e_au)) in &tab.ground_energies_au {
                let eb_cm = -e_au * ha_mu_cm;
                if eb_cm > 0.0 && eb_cm.is_finite() {
                    low_n_anchors.insert(format!("{n0}{ch_lbl}"), (eb_cm, tag.to_string()));
                    if ch_lbl == "S1/2" {
                        atom.ip_cm = fugu::atoms::Quantity {
                            value: eb_cm,
                            unit: "cm^-1".to_string(),
                            source: tag.to_string(),
                            uncertainty: None,
                        };
                    }
                }
            }
            let mut series = std::collections::BTreeMap::new();
            let mut n_min_by_series = std::collections::BTreeMap::new();
            let mut series_meta = std::collections::BTreeMap::new();
            for (lbl, ser) in &tab.series {
                series.insert(lbl.clone(), ser.ritz.to_vec());
                n_min_by_series.insert(lbl.clone(), ser.validated_n_min);
                series_meta.insert(
                    lbl.clone(),
                    fugu::SeriesMeta {
                        source: fugu::SeriesSource::Computed,
                        convention: fugu::atoms::RitzConvention::IterativeNStar,
                        sigma_mu: Some(ser.fit_rms_mu.max(5.0e-4)),
                        n_min: Some(ser.validated_n_min),
                        n_max: None,
                        threshold_cm: Some(atom.ip_cm.value),
                        threshold_unc_cm: atom.ip_cm.uncertainty,
                        citation: Some(tag.to_string()),
                    },
                );
            }
            atom.schema_version = fugu::ATOM_SCHEMA_VERSION;
            atom.quantum_defects = Some(fugu::atoms::QuantumDefectTable {
                source: tag.to_string(),
                convention: fugu::atoms::RitzConvention::IterativeNStar,
                n_min_by_series,
                series_meta,
                series,
                low_n_anchors,
                low_n_anchor_unc_cm: std::collections::BTreeMap::new(),
            });
            if let Some(out_path) = out {
                if let Some(parent) = out_path.parent() {
                    if !parent.as_os_str().is_empty() {
                        std::fs::create_dir_all(parent)?;
                    }
                }
                std::fs::write(out_path, format!("{}\n", serde_json::to_string_pretty(&atom)?))?;
            }
            if cli.json {
                let mut json = with_methods(&atom, &[Method::StoredCatalog])?;
                let methods = bloch_methods(!method.eq_ignore_ascii_case("bloch-qdt"), false);
                json["field_methods"] = serde_json::json!({
                    "Ip_cm": methods,
                    "quantum_defects": methods,
                    "alpha_d_core_au": [Method::DiracFockRpa],
                    "alpha_q_core_au": [Method::DiracFockRpa],
                });
                println!("{}", serde_json::to_string_pretty(&json)?);
            } else {
                println!(
                    "Certified 4c Ritz Table {}  (Z={}, Z_net={}, method={}, schema v{})",
                    atom.species, z, z_net, method, atom.schema_version
                );
                println!("──────────────────────────────────────────────────────────────────────");
                println!(
                    "  core RPA           alpha_d = {:.4} a0^3,  alpha_q = {:.4} a0^5",
                    tab.alpha_d_core_au, tab.alpha_q_core_au
                );
                println!("  Ip (S1/2)          {:.3} cm^-1", atom.ip_cm.value);
                println!(
                    "  {:<6} {:>11} {:>11} {:>11} {:>7} {:>10}",
                    "series", "delta_0", "delta_2", "delta_4", "n_min", "fit_rms"
                );
                for ser in tab.series.values() {
                    println!(
                        "  {:<6} {:>+11.6} {:>+11.5} {:>+11.4} {:>7} {:>10.2e}",
                        ser.label,
                        ser.ritz[0],
                        ser.ritz[1],
                        ser.ritz[2],
                        ser.validated_n_min,
                        ser.fit_rms_mu
                    );
                }
            }
        }
        Commands::Solve { problem, output } => {
            let raw = std::fs::read_to_string(problem).map_err(|e| {
                anyhow::anyhow!("cannot read problem file {}: {e}", problem.display())
            })?;
            let prob: fugu::SolveProblem = serde_json::from_str(&raw).map_err(|e| {
                anyhow::anyhow!("invalid SolveProblem JSON in {}: {e}", problem.display())
            })?;
            let out = fugu::execute_solve_problem(&prob)?;
            let serialized = serde_json::to_string_pretty(&out)?;
            if let Some(out_path) = output {
                if let Some(parent) = out_path.parent() {
                    if !parent.as_os_str().is_empty() {
                        std::fs::create_dir_all(parent)?;
                    }
                }
                std::fs::write(out_path, format!("{serialized}\n"))?;
            } else {
                println!("{serialized}");
            }
        }
        _ => unreachable!("run called with unrelated command"),
    }
    Ok(())
}

fn bloch_methods(ccsdpt: bool, iterative_triples: bool) -> Vec<Method> {
    let mut methods = vec![Method::DiracBlochQdt];
    if iterative_triples {
        methods.insert(0, Method::Ccsdt1b);
    } else if ccsdpt {
        methods.insert(0, Method::CcsdPerturbativeTriples);
    }
    methods
}

fn parse_qed_model(model: &str) -> Result<QedModel> {
    match model {
        "fg2005" => Ok(QedModel::FlambaumGinges2005),
        "gb2016" => Ok(QedModel::GingesBerengut2016),
        other => bail!("unknown --qed-model '{other}' (expected fg2005 or gb2016)"),
    }
}

fn print_cc_report(json: bool, report: &CcReport) -> Result<()> {
    if json {
        println!("{}", serde_json::to_string_pretty(report)?);
        return Ok(());
    }
    let is_composite = report.sector_kind == CcSectorKind::OneValenceEa
        && (report.triples_l_max.is_some() || report.triples_n_fno.is_some());
    let (method, energy) = match report.sector_kind {
        CcSectorKind::OneValenceEa if is_composite => {
            ("EA-EOM-CCSD + ΔCCSDT (composite)", "Binding")
        }
        CcSectorKind::OneValenceEa if report.methods.contains(&Method::Ccsdt) => {
            ("EA-EOM-CCSDT", "Binding")
        }
        CcSectorKind::OneValenceEa => ("EA-EOM-CCSD", "Binding"),
        CcSectorKind::ClosedShellEe => ("EE-EOM-CCSD", "Excitation"),
        CcSectorKind::TwoValenceDea => ("DEA-EOM-CCSD", "Excitation"),
    };
    println!(
        "{method}  Z={}  ion charge={}  {} active electrons  {} virtual radials  {:.2} s",
        report.z,
        report.ion_charge,
        report.active_core_electrons,
        report.n_virt_radials,
        report.wall_time_s
    );
    println!("Core correlation {:+.9} Ha", report.core_corr_au);
    if let (Some(ne), Some(shells)) =
        (report.triples_core_electrons, report.triples_core_shells.as_deref())
    {
        println!("Triples core: {ne} active electrons ({})", shells.join(", "));
    }
    if let (Some(tl), Some(tn), Some(tv)) =
        (report.triples_l_max, report.triples_n_fno, report.triples_n_virt_radials)
    {
        println!("Triples active basis: l_max={tl}  n_fno={tn}  {tv} virtual radials");
    } else if report.triples_virt_per_kappa.is_some() || report.triples_virt_l_max.is_some() {
        let cap =
            report.triples_virt_per_kappa.map_or_else(|| "all".to_string(), |v| v.to_string());
        let lcap = report.triples_virt_l_max.map_or_else(|| "all".to_string(), |v| v.to_string());
        let tv = report.triples_n_virt_radials.unwrap_or(0);
        let note = if tv < 2 && report.triples_virt_l_max == Some(0) {
            " (empty triples manifold: < 3 active virtual spin orbitals)"
        } else {
            ""
        };
        println!(
            "Triples projected virtuals: per_kappa={cap}  l_max={lcap}  {tv} virtual radials{note}"
        );
    }
    if let Some(((lo, hi), corr)) = report.cbs_l_pair.zip(report.core_corr_cbs_au) {
        println!("Core correlation (CBS l={lo},{hi}) {corr:+.9} Ha");
    }
    let show_cbs = report.cbs_l_pair.is_some();
    let show_triples_cbs =
        show_cbs && report.states.iter().any(|s| s.triples_cbs_shift_cm.is_some());
    let fmt = |x: Option<f64>| x.map_or_else(|| "—".into(), |x| format!("{x:.6e}"));
    if report.sector_kind == CcSectorKind::TwoValenceDea {
        println!("Ground α₀ (a₀³)  DEA {}", fmt(report.ground_alpha0_ccsd_au));
        if let Some(lambda_nm) = report.clock_magic_wavelength_nm {
            println!("Clock magic λ (nm)  {lambda_nm:.4}");
        }
    } else {
        println!(
            "Ground α₀ (a₀³)  EOM {}  CCSD {}",
            fmt(report.ground_alpha0_eom_au),
            fmt(report.ground_alpha0_ccsd_au)
        );
    }
    print!(
        "\n{:<17} {:>16} {:>13} {:>13} {:>13} {:>13} {:>13} {:>13}",
        "State",
        format!("{energy} cm⁻¹"),
        "g_J",
        "g_J relaxed",
        "α₀ a₀³",
        "α₂ a₀³",
        "τ s",
        "Δ(T) cm⁻¹"
    );
    if show_cbs {
        print!(" {:>16}", "Δ_CBS cm⁻¹");
        if show_triples_cbs {
            print!(" {:>16}", "Δ_CBS(T) cm⁻¹");
        }
        print!(" {:>16}", "E_CBS cm⁻¹");
    }
    println!();
    for s in &report.states {
        print!(
            "{:<17} {:>16.5} {:>13} {:>13} {:>13} {:>13} {:>13} {:>13}",
            s.label,
            s.energy_cm,
            fmt(s.g_j),
            fmt(s.g_j_relaxed),
            fmt(s.alpha0_au),
            fmt(s.alpha2_au),
            fmt(s.lifetime_s),
            fmt(s.triples_shift_cm)
        );
        if show_cbs {
            print!(" {:>16}", fmt(s.cbs_shift_cm));
            if show_triples_cbs {
                print!(" {:>16}", fmt(s.triples_cbs_shift_cm));
            }
            print!(" {:>16}", fmt(s.cbs_energy_cm));
        }
        println!();
    }
    println!(
        "\n{:<17} {:>13} {:>13} {:>13} {:>13} {:>13} {:>13}",
        "State", "A/g_I MHz", "B/Q MHz/b", "A MHz", "B MHz", "A fixed MHz", "B fixed MHz"
    );
    for s in &report.states {
        println!(
            "{:<17} {:>13} {:>13} {:>13} {:>13} {:>13} {:>13}",
            s.label,
            fmt(s.hfs_a_per_gi_mhz),
            fmt(s.hfs_b_per_q_mhz_per_barn),
            fmt(s.hfs_a_mhz),
            fmt(s.hfs_b_mhz),
            fmt(s.hfs_a_fixed_mhz),
            fmt(s.hfs_b_fixed_mhz)
        );
    }
    println!(
        "\n{:<17} {:<17} {:<4} {:>14} {:>15} {:>14} {:>13} {:>13}",
        "Upper", "Lower", "Type", "ω cm⁻¹", "λ nm", "Reduced ME", "Units", "A s⁻¹"
    );
    for t in &report.transitions {
        println!(
            "{:<17} {:<17} {:<4} {:>14.5} {:>15.6e} {:>14.6e} {:>13} {:>13.6e}",
            t.upper,
            t.lower,
            t.multipole,
            t.omega_cm,
            t.wavelength_nm,
            t.reduced_me,
            t.units,
            t.einstein_a_s_inv
        );
    }
    Ok(())
}
