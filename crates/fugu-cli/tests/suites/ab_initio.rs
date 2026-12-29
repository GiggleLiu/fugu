//! The routine suite checks the scorer without launching CC calculations.
#[path = "../support/ab_initio.rs"]
mod support;
use fugu::Method;
use std::collections::{BTreeMap, BTreeSet};
use support::{
    command_for, is_pure_ab_initio_method, regression, SolverKind, Targets, DEFAULT_DEA_L_MAX,
    DEFAULT_DEA_N_VIRT, DEFAULT_EA_L_MAX, DEFAULT_EA_N_VIRT,
};

#[test]
fn test_ab_initio_plans_use_zero_catalog_solvers_for_all_elements() {
    let dir =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../benchmarks/ground_truth");
    let table: BTreeMap<String, Targets> =
        serde_json::from_slice(&std::fs::read(dir.join("ab_initio/observables.json")).unwrap())
            .unwrap();
    assert!(!table.is_empty());
    for (element, targets) in table {
        let reference =
            serde_json::from_slice(&std::fs::read(dir.join(format!("{element}.json"))).unwrap())
                .unwrap();
        let (l_max, n_virt) = match targets.solver {
            SolverKind::Ea | SolverKind::Hydrogen => (DEFAULT_EA_L_MAX, DEFAULT_EA_N_VIRT),
            SolverKind::Dea => (DEFAULT_DEA_L_MAX, DEFAULT_DEA_N_VIRT),
        };
        let plan = targets.plan(&reference, &BTreeSet::new(), l_max, n_virt).unwrap();
        match targets.solver {
            SolverKind::Ea | SolverKind::Dea => assert_eq!(plan.commands().len(), 1),
            SolverKind::Hydrogen => assert!(!plan.commands().is_empty()),
        }
        assert!(targets.isotope.ends_with(&element));
    }
}

#[test]
fn test_pure_ab_initio_method_allowlist_rejects_empirical_methods() {
    for allowed in [
        Method::HydrogenAnalytic,
        Method::BoundStateQed,
        Method::DiracFock,
        Method::DiracFockRpa,
        Method::Ccsd,
        Method::Ccsdt,
        Method::CcsdResponse,
        Method::CcsdPerturbativeTriples,
        Method::EaEomCcsd,
        Method::EaEomCcsdt,
        Method::EaCcsdResponse,
        Method::EaCcsdtResponse,
        Method::EaEomCcsdTriples,
        Method::EeEomCcsd,
        Method::EeEomCcsdTriples,
        Method::DeaEomCcsd,
        Method::CbsExtrapolation,
        Method::DiracBlochQdt,
        Method::NormalMassShift,
        Method::SpecificMassShift,
        Method::AngularAlgebra,
    ] {
        assert!(is_pure_ab_initio_method(allowed), "{allowed:?} should be allowed");
    }
    for denied in [
        Method::StoredCatalog,
        Method::RitzQuantumDefect,
        Method::MqdtFit,
        Method::IsotopeFit,
        Method::OneElectronModelPotential,
        Method::SumOverStates,
        Method::CiRpa,
    ] {
        assert!(!is_pure_ab_initio_method(denied), "{denied:?} must be denied");
    }
}

#[test]
fn test_regression_three_sigma_pass_can_move_within_band() {
    let sigma = Some(1.0);
    assert!(!regression(12.5, 7.1, 10.0, sigma));
    assert!(!regression(10.0, 12.99, 10.0, sigma));
    assert!(!regression(7.1, 12.5, 10.0, sigma));
}

#[test]
fn test_regression_losing_three_sigma_pass_is_flagged() {
    assert!(regression(12.5, 13.1, 10.0, Some(1.0)));
    assert!(!regression(13.1, 12.5, 10.0, Some(1.0)));
    assert!(!regression(10.0, 1000.0, 10.0, None));
}

#[test]
fn test_regression_failing_result_tracks_absolute_error_growth() {
    assert!(!regression(150.0, 155.0, 100.0, Some(1.0)));
    assert!(regression(150.0, 155.1, 100.0, Some(1.0)));
    assert!(regression(90.0, 87.5, 100.0, Some(1.0)));
    assert!(!regression(90.0, 95.0, 100.0, Some(1.0)));
}

#[test]
fn test_command_builds_isotope_flags_without_catalog_data() {
    assert_eq!(
        command_for(SolverKind::Ea, "7Li", true, 2, 2),
        "dcb --cc --z 3 --mass-number 7 --ion-charge 0 --l-max 2 --n-virt 2 --n-spans 24 --core-min-ha=-50 --nuclear-spin=1.5 --nuclear-mu=3.256407 --nuclear-q=-0.04"
    );

    assert_eq!(
        command_for(SolverKind::Ea, "7Li", true, 3, 5),
        "dcb --cc --z 3 --mass-number 7 --ion-charge 0 --l-max 3 --n-virt 5 --n-spans 24 --core-min-ha=-50 --cbs --triples --triples-core-nl 2 --triples-virt-per-kappa 2 --triples-virt-l-max 2 --nuclear-spin=1.5 --nuclear-mu=3.256407 --nuclear-q=-0.04"
    );

    let no_pol = command_for(SolverKind::Ea, "7Li", false, 2, 2);
    assert_eq!(no_pol.matches("--no-pol").count(), 1);
    assert!(no_pol.split_whitespace().any(|token| token == "--no-pol"));

    let ca_ion = command_for(SolverKind::Ea, "40Ca+", true, 2, 2);
    assert_eq!(
        ca_ion,
        "dcb --cc --z 20 --mass-number 40 --ion-charge 1 --l-max 2 --n-virt 2 --n-spans 24 --core-min-ha=-50"
    );
    assert!(!ca_ion.contains("--nuclear"));

    assert_eq!(
        command_for(SolverKind::Dea, "40Ca", false, 3, 3),
        "dcb --cc --z 20 --mass-number 40 --ion-charge 0 --l-max 3 --n-virt 3 --n-spans 24 --core-min-ha=-5 --dea --cbs --no-pol"
    );
}

#[test]
fn test_ab_initio_plan_maps_ea_energy_field_at_l_max_2() {
    let dir =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../benchmarks/ground_truth");
    let targets: BTreeMap<String, Targets> =
        serde_json::from_slice(&std::fs::read(dir.join("ab_initio/observables.json")).unwrap())
            .unwrap();
    let reference: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("Li.json")).unwrap()).unwrap();
    let quantities = BTreeSet::from(["transition_frequency"]);

    let plan = targets["Li"].plan(&reference, &quantities, 2, 2).unwrap();
    let cmds = plan.commands();
    assert_eq!(cmds.len(), 1);
    let cmd = cmds.iter().next().unwrap();
    assert!(!cmd.iter().any(|tok| tok == "--cbs"), "unexpected --cbs in {cmd:?}");
    let mock_non_cbs = serde_json::json!({
        "method": ["ea_eom_ccsd"],
        "states": [
            {"label": "2S1/2", "energy_cm": 43487.0},
            {"label": "2P1/2", "energy_cm": 28583.0},
            {"label": "2P3/2", "energy_cm": 28582.0}
        ]
    });
    let scores = plan
        .score(
            &crate::ground_truth::ReferenceExclusions::default(),
            &mut crate::ground_truth::CommandCache::new(),
            &mut |_| Ok(mock_non_cbs.clone()),
        )
        .unwrap();
    assert!(!scores.is_empty());
    assert!(scores.iter().all(|s| s.calc.is_some()));
    let d1 = scores
        .iter()
        .find(|s| s.id == "li7.transition_frequency.2s1_2-2p1_2.sansonetti2011.via_nasiri2023")
        .unwrap();
    assert!((d1.calc.unwrap() - 14904.0).abs() < 1e-9);

    let cbs_plan = targets["Li"].plan(&reference, &quantities, 3, 3).unwrap();
    let cbs_cmds = cbs_plan.commands();
    assert_eq!(cbs_cmds.len(), 1);
    let cbs_cmd = cbs_cmds.iter().next().unwrap();
    assert!(cbs_cmd.iter().any(|tok| tok == "--cbs"), "missing --cbs in {cbs_cmd:?}");
    let mock_cbs = serde_json::json!({
        "method": ["ea_eom_ccsd"],
        "states": [
            {"label": "2S1/2", "energy_cm": 43487.0, "cbs_energy_cm": 43500.0},
            {"label": "2P1/2", "energy_cm": 28583.0, "cbs_energy_cm": 28590.0},
            {"label": "2P3/2", "energy_cm": 28582.0, "cbs_energy_cm": 28589.0}
        ]
    });
    let cbs_scores = cbs_plan
        .score(
            &crate::ground_truth::ReferenceExclusions::default(),
            &mut crate::ground_truth::CommandCache::new(),
            &mut |_| Ok(mock_cbs.clone()),
        )
        .unwrap();
    let d1_cbs = cbs_scores
        .iter()
        .find(|s| s.id == "li7.transition_frequency.2s1_2-2p1_2.sansonetti2011.via_nasiri2023")
        .unwrap();
    assert!((d1_cbs.calc.unwrap() - 14910.0).abs() < 1e-9);
}
