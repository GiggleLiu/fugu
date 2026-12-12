use super::*;

#[test]
fn test_solve_rejects_empirical_inputs_in_spectrum_free_mode() {
    let mut species = BTreeMap::new();
    species.insert(
        "anon_0".to_string(),
        ProblemSpecies {
            z: 3,
            mass_amu: 7.016003,
            mass_number: Some(7),
            charge: 0,
            valence_electrons: 1,
            nuclear_radius_fm: None,
            nuclear_radius_unc_fm: None,
            nuclear_spin_i: None,
            nuclear_mu_n: None,
            nuclear_q_barn: None,
            ip_cm: Some(43487.15),
            training_levels: vec![],
            self_energy_model: SelfEnergyModel::BlochQdt,
        },
    );
    let prob = SolveProblem {
        schema_version: 1,
        mode: SolveMode::SpectrumFree,
        hyperfine_policy: HyperfinePolicy::ElectronicFactorsOnly,
        species,
        tasks: vec![SolveTask::Level {
            id: "t0".to_string(),
            species: "anon_0".to_string(),
            n: 20,
            l: 0,
            s: None,
            j: 0.5,
        }],
    };
    let err = execute_solve_problem(&prob).unwrap_err().to_string();
    assert!(err.contains("spectrum_free"), "unexpected err: {err}");
}
