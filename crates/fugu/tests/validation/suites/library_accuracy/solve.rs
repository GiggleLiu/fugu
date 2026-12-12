use std::collections::BTreeMap;

use fugu::provenance::{ElectronicDataSource, InputMode};
use fugu::solve::{
    execute_solve_problem, HyperfinePolicy, ProblemSpecies, SelfEnergyModel, SolveMode,
    SolveProblem, SolveTask, TrainingLevel,
};

#[test]
fn test_solve_spectrum_free_li7_and_measured_assisted_external_levels() {
    // 1. Spectrum-free 7Li under anonymized token "anon_li"
    let mut sp_sf = BTreeMap::new();
    sp_sf.insert(
        "anon_li".to_string(),
        ProblemSpecies {
            z: 3,
            mass_amu: 7.016003437,
            mass_number: Some(7),
            charge: 0,
            valence_electrons: 1,
            nuclear_radius_fm: None,
            nuclear_radius_unc_fm: None,
            nuclear_spin_i: None,
            nuclear_mu_n: None,
            nuclear_q_barn: None,
            ip_cm: None,
            training_levels: vec![],
            self_energy_model: SelfEnergyModel::BlochQdt,
        },
    );
    let prob_sf = SolveProblem {
        schema_version: 1,
        mode: SolveMode::SpectrumFree,
        hyperfine_policy: HyperfinePolicy::ElectronicFactorsOnly,
        species: sp_sf,
        tasks: vec![
            SolveTask::Level {
                id: "li_30s".to_string(),
                species: "anon_li".to_string(),
                n: 30,
                l: 0,
                s: None,
                j: 0.5,
            },
            SolveTask::Ionization4c { id: "li_ip".to_string(), species: "anon_li".to_string() },
        ],
    };
    let out_sf = execute_solve_problem(&prob_sf).unwrap();
    assert_eq!(out_sf.results.len(), 2);
    assert_eq!(out_sf.results[0].provenance.input_mode, InputMode::SpectrumFree);
    assert!(!out_sf.results[0].provenance.uses_measured_energies);
    let qd = out_sf.results[0].values["quantum_defect"].as_f64().unwrap();
    assert!((qd - 0.3995).abs() < 0.015, "7Li 30S qd={qd}");
    let ip = out_sf.results[1].values["i_s_ccsdpt_cm"].as_f64().unwrap();
    assert!((ip - 43487.15).abs() < 50.0, "7Li 4c Ip={ip}");

    // 2. Measured-assisted anonymized species with externally supplied levels only
    let mut sp_ma = BTreeMap::new();
    sp_ma.insert(
        "anon_rb".to_string(),
        ProblemSpecies {
            z: 37,
            mass_amu: 86.909180531,
            mass_number: Some(87),
            charge: 0,
            valence_electrons: 1,
            nuclear_radius_fm: None,
            nuclear_radius_unc_fm: None,
            nuclear_spin_i: Some(1.5),
            nuclear_mu_n: None,
            nuclear_q_barn: None,
            ip_cm: Some(33690.80484),
            training_levels: vec![
                TrainingLevel {
                    n: 25,
                    l: 0,
                    s: None,
                    j: 0.5,
                    binding_energy_cm: 229.6694,
                    uncertainty_cm: Some(1e-4),
                },
                TrainingLevel {
                    n: 40,
                    l: 0,
                    s: None,
                    j: 0.5,
                    binding_energy_cm: 80.7357,
                    uncertainty_cm: Some(1e-4),
                },
                TrainingLevel {
                    n: 60,
                    l: 0,
                    s: None,
                    j: 0.5,
                    binding_energy_cm: 33.9410,
                    uncertainty_cm: Some(1e-4),
                },
            ],
            self_energy_model: SelfEnergyModel::ZoraBrueckner,
        },
    );
    let prob_ma = SolveProblem {
        schema_version: 1,
        mode: SolveMode::MeasuredAssisted,
        hyperfine_policy: HyperfinePolicy::ElectronicFactorsOnly,
        species: sp_ma,
        tasks: vec![SolveTask::Level {
            id: "rb_70s".to_string(),
            species: "anon_rb".to_string(),
            n: 70,
            l: 0,
            s: None,
            j: 0.5,
        }],
    };
    let out_ma = execute_solve_problem(&prob_ma).unwrap();
    assert_eq!(out_ma.results[0].provenance.input_mode, InputMode::MeasuredAssisted);
    assert_eq!(
        out_ma.results[0].provenance.electronic_data,
        ElectronicDataSource::SuppliedExternal
    );
    let eb70 = out_ma.results[0].values["binding_energy_cm"].as_f64().unwrap();
    assert!((eb70 - 24.5425).abs() < 0.01, "extrapolated 70S Eb={eb70}");
}
