//! Public API contract, resource budget, and spectrum-free provenance checks (#19, #20, #22).

use std::collections::BTreeMap;

use fugu::alkali::HydrogenSpectrum;
use fugu::dcb::all_order::{solve_ccsd_core, CoulombSpace, LccsdConfig};
use fugu::dcb::cc::{
    cc_dispersion_from_curves, check_cc_dispersion_budget, check_cc_properties_budget,
    compute_cc_imag_curves_bounded, compute_cc_properties_bounded,
    estimate_cc_dispersion_workspace, estimate_cc_properties_workspace, CancelToken, CcConfig,
    ResourceBudget, ResourceBudgetError,
};
use fugu::dcb::dirac_fock::{DcbConfig, DiracFockAtom};
use fugu::dcb::isotope_shift::{ccsd_isotope_shift, CcsdIsotopeConfig};
use fugu::provenance::{ElectronicDataSource, InputMode};
use fugu::solve::{
    execute_solve_problem, HyperfinePolicy, ProblemSpecies, SelfEnergyModel, SolveMode,
    SolveProblem, SolveTask, TrainingLevel,
};
use fugu::{AtomData, Method, StateSpec};

#[test]
fn test_public_api_contract_supported_missing_unsupported_and_nonconvergence() {
    // 1. Supported result: spectrum-free hydrogen level via SolveProblem.
    let mut species = BTreeMap::new();
    species.insert(
        "H_sample".to_string(),
        ProblemSpecies {
            z: 1,
            mass_amu: 1.007_825_032,
            mass_number: Some(1),
            charge: 0,
            valence_electrons: 1,
            nuclear_radius_fm: Some(0.8409),
            nuclear_radius_unc_fm: None,
            nuclear_spin_i: Some(0.5),
            nuclear_mu_n: None,
            nuclear_q_barn: None,
            ip_cm: None,
            training_levels: Vec::new(),
            self_energy_model: SelfEnergyModel::ZoraBrueckner,
        },
    );
    let problem = SolveProblem {
        schema_version: 1,
        mode: SolveMode::SpectrumFree,
        hyperfine_policy: HyperfinePolicy::ElectronicFactorsOnly,
        species,
        tasks: vec![SolveTask::Level {
            id: "h_2s".to_string(),
            species: "H_sample".to_string(),
            n: 2,
            l: 0,
            s: None,
            j: 0.5,
        }],
    };
    let out = execute_solve_problem(&problem).unwrap();
    assert_eq!(out.results.len(), 1);
    let r = &out.results[0];
    let eb = r.values["binding_energy_cm"].as_f64().unwrap();
    assert!((eb - 27_419.4).abs() < 1.0, "unexpected H 2S binding {eb}");
    assert_eq!(r.provenance.input_mode, InputMode::SpectrumFree);
    assert_eq!(r.provenance.electronic_data, ElectronicDataSource::PureAbInitio);
    assert!(!r.provenance.uses_measured_energies);
    assert!(!r.provenance.uses_empirical_amplitudes);
    assert_eq!(r.sigma["model_discrepancy_status"], "unquantified");

    // 2. Missing input: missing Bethe logarithm in experimental BoundQed never falls back.
    let h_ab = AtomData::ab_initio(1, 1.007_825_032, 0).unwrap();
    let err = HydrogenSpectrum::BoundQed
        .binding_cm(&h_ab, &StateSpec::parse("5S1/2").unwrap())
        .unwrap_err();
    assert!(err.to_string().contains("Bethe logarithm"));

    // 3. Unsupported state: invalid angular momentum / open-shell C6 / non-one-valence CCSD shift.
    assert!(HydrogenSpectrum::PointDirac
        .binding_cm(&h_ab, &StateSpec::parse("1P1/2").unwrap())
        .is_err());
    let open_shell_c6 =
        CcConfig { z: 3, ion_charge: 0, l_max: 1, n_fno: 2, n_spans: 16, ..Default::default() };
    assert!(estimate_cc_dispersion_workspace(&open_shell_c6)
        .unwrap_err()
        .to_string()
        .contains("closed-shell"));
    let mut he_like = AtomData::ab_initio(2, 4.0026, 0).unwrap();
    he_like.species = "4He".to_string();
    assert!(ccsd_isotope_shift(
        &he_like,
        3,
        [&StateSpec::parse("1S1/2").unwrap(), &StateSpec::parse("2P1/2").unwrap()],
        CcsdIsotopeConfig::default(),
    )
    .is_err());

    // 4. Non-convergence is reported explicitly (never masked as success).
    let mut cfg = DcbConfig::coulomb_only(2, Some(4), 0);
    cfg.set_command_basis(12.0, 14, 1);
    let df = DiracFockAtom::solve(cfg);
    let lcc_unconv = LccsdConfig {
        l_max: 1,
        n_virt_per_kappa: 3,
        k_max: 2,
        max_iters: 1,
        tol: 1.0e-15,
        ..Default::default()
    };
    let cs = CoulombSpace::build(&df, &lcc_unconv);
    let core = solve_ccsd_core(&cs, &lcc_unconv);
    assert!(!core.is_converged(), "1-iteration CCSD at tol 1e-15 must report non-convergence");
}

#[test]
fn test_bounded_cc_dispersion_preflight_cancellation_and_recovery() {
    let cfg = CcConfig {
        z: 2,
        mass_number: Some(4),
        ion_charge: 0,
        l_max: 1,
        n_fno: 3,
        n_spans: 18,
        r_max: Some(20.0),
        breit: fugu::BreitMode::None,
        qed: fugu::QedConfig::none(),
        ..Default::default()
    };

    // 1. Checked arithmetic rejects impossible/overflowing dimensions before allocation.
    let huge = CcConfig { l_max: usize::MAX, ..cfg.clone() };
    let mem_err = check_cc_dispersion_budget(&huge, ResourceBudget::default()).unwrap_err();
    assert!(mem_err.downcast_ref::<ResourceBudgetError>().is_some());

    // 2. Deliberately small memory limit fails preflight and names the limiting dimension.
    let tiny_mem =
        ResourceBudget { memory_limit_bytes: 1024 * 1024, wall_timeout_ms: Some(60_000) };
    let small_err = compute_cc_imag_curves_bounded(&cfg, None, tiny_mem, None).unwrap_err();
    let budget_err = small_err.downcast_ref::<ResourceBudgetError>().unwrap();
    assert!(matches!(budget_err, ResourceBudgetError::MemoryLimitExceeded { .. }));
    assert!(budget_err.to_string().contains("limiting dimension"));

    // 3. Cooperative cancellation stops before work and leaves NO partial cache record.
    let dir = std::env::temp_dir().join(format!("fugu-bounded-c6-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let cancel = CancelToken::new();
    cancel.cancel();
    let cancel_err =
        compute_cc_imag_curves_bounded(&cfg, Some(&dir), ResourceBudget::default(), Some(&cancel))
            .unwrap_err();
    assert!(matches!(
        cancel_err.downcast_ref::<ResourceBudgetError>(),
        Some(ResourceBudgetError::Cancelled { .. })
    ));
    assert!(!dir.exists(), "cancelled calculation must leave no partial cache directory/record");

    // 4. Recovery on the very next valid request: cold solve -> warm cache hit!
    let (cold_curves, cold_usage) =
        compute_cc_imag_curves_bounded(&cfg, Some(&dir), ResourceBudget::default(), None).unwrap();
    assert_eq!(cold_usage.cache_status, "cold");
    assert!(cold_usage.setup_time_s >= 0.0 && cold_usage.solve_time_s >= 0.0);
    assert!(cold_usage.wall_time_s >= 0.0);
    assert!(cold_usage.workers >= 1);
    assert_eq!(cold_usage.observables, 42);
    let disp_cold = cc_dispersion_from_curves(&cold_curves, &cold_curves).unwrap();
    assert!(disp_cold.c6_au > 0.0);

    let (warm_curves, warm_usage) =
        compute_cc_imag_curves_bounded(&cfg, Some(&dir), ResourceBudget::default(), None).unwrap();
    assert_eq!(warm_usage.cache_status, "warm");
    assert_eq!(warm_usage.setup_time_s, 0.0);
    assert_eq!(warm_usage.solve_time_s, 0.0);
    let disp_warm = cc_dispersion_from_curves(&warm_curves, &warm_curves).unwrap();
    assert_eq!(disp_warm.c6_au.to_bits(), disp_cold.c6_au.to_bits());
    let _ = std::fs::remove_dir_all(&dir);

    // 5. Preflight bounds, cancellation, and split setup/solve telemetry on compute_cc_properties_bounded.
    let ea_cfg = CcConfig {
        z: 3,
        mass_number: Some(7),
        ion_charge: 0,
        l_max: 1,
        n_fno: 2,
        n_spans: 16,
        r_max: Some(30.0),
        breit: fugu::BreitMode::None,
        qed: fugu::QedConfig::none(),
        include_relaxed_moments: false,
        include_polarizability: false,
        include_triples: false,
        ..Default::default()
    };
    let props_est = estimate_cc_properties_workspace(&ea_cfg).unwrap();
    assert!(props_est.total_bytes > 0);
    assert!(check_cc_properties_budget(&ea_cfg, tiny_mem).is_err());
    let cancel_props = CancelToken::new();
    cancel_props.cancel();
    let props_cancel_err =
        compute_cc_properties_bounded(&ea_cfg, ResourceBudget::default(), Some(&cancel_props))
            .unwrap_err();
    assert!(matches!(
        props_cancel_err.downcast_ref::<ResourceBudgetError>(),
        Some(ResourceBudgetError::Cancelled { .. })
    ));
    let (props_rep, props_usage) =
        compute_cc_properties_bounded(&ea_cfg, ResourceBudget::default(), None).unwrap();
    assert!(props_rep.setup_time_s.unwrap() >= 0.0);
    assert!(props_rep.solve_time_s.unwrap() >= 0.0);
    assert!(props_rep.max_valence_edge_weight.unwrap() >= 0.0);
    assert!(props_usage.observables >= props_rep.states.len());
}

#[test]
fn test_spectrum_free_behavioral_independence_and_measured_assisted_provenance() {
    let make_problem =
        |mode: SolveMode, mass_amu: f64, ip_cm: Option<f64>, training: Vec<TrainingLevel>| {
            let mut species = BTreeMap::new();
            species.insert(
                "X".to_string(),
                ProblemSpecies {
                    z: 1,
                    mass_amu,
                    mass_number: Some(1),
                    charge: 0,
                    valence_electrons: 1,
                    nuclear_radius_fm: Some(0.8409),
                    nuclear_radius_unc_fm: None,
                    nuclear_spin_i: Some(0.5),
                    nuclear_mu_n: None,
                    nuclear_q_barn: None,
                    ip_cm,
                    training_levels: training,
                    self_energy_model: SelfEnergyModel::ZoraBrueckner,
                },
            );
            SolveProblem {
                schema_version: 1,
                mode,
                hyperfine_policy: HyperfinePolicy::ElectronicFactorsOnly,
                species,
                tasks: vec![SolveTask::Level {
                    id: "lvl".to_string(),
                    species: "X".to_string(),
                    n: 3,
                    l: 0,
                    s: None,
                    j: 0.5,
                }],
            }
        };

    // Spectrum-free rejects empirical ip_cm and training levels, and responds visibly to nuclear mass.
    assert!(execute_solve_problem(&make_problem(
        SolveMode::SpectrumFree,
        1.007_825,
        Some(109_678.0),
        vec![],
    ))
    .is_err());
    let h1 = execute_solve_problem(&make_problem(SolveMode::SpectrumFree, 1.007_825, None, vec![]))
        .unwrap();
    let h2 = execute_solve_problem(&make_problem(SolveMode::SpectrumFree, 2.014_102, None, vec![]))
        .unwrap();
    let e1 = h1.results[0].values["binding_energy_cm"].as_f64().unwrap();
    let e2 = h2.results[0].values["binding_energy_cm"].as_f64().unwrap();
    assert!(e2 > e1, "heavier isotope must increase reduced-mass binding energy: {e2} vs {e1}");
    assert!(h1.results[0].provenance.nuclear_inputs.contains("1.007825"));
    assert!(h2.results[0].provenance.nuclear_inputs.contains("2.014102"));

    // Measured-assisted records supplied external substitutions and fit-propagated uncertainty.
    let assisted = execute_solve_problem(&make_problem(
        SolveMode::MeasuredAssisted,
        1.007_825,
        Some(109_678.77),
        vec![TrainingLevel {
            n: 3,
            l: 0,
            s: None,
            j: 0.5,
            binding_energy_cm: 12_186.4,
            uncertainty_cm: Some(0.01),
        }],
    ))
    .unwrap();
    let r = &assisted.results[0];
    assert_eq!(r.provenance.input_mode, InputMode::MeasuredAssisted);
    assert_eq!(r.provenance.electronic_data, ElectronicDataSource::SuppliedExternal);
    assert!(r.provenance.uses_measured_energies);
    assert_eq!(r.sigma["model_discrepancy_status"], "fit_residual_propagated");
    assert_eq!(r.values["method"], serde_json::json!([Method::StoredCatalog]));
}
