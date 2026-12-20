//! The routine suite checks the scorer without launching CC calculations.
#[path = "../support/ab_initio.rs"]
mod support;
use std::collections::{BTreeMap, BTreeSet};
use support::{command, regression, Targets};

#[test]
fn test_ab_initio_plans_use_one_solver_per_isotope() {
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
        let plan = targets.plan(&reference, &BTreeSet::new(), 2, 2).unwrap();
        assert_eq!(plan.commands().len(), 1);
        assert!(targets.isotope.ends_with(&element));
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
        command("7Li", true, 2, 2),
        "dcb --cc --z 3 --mass-number 7 --ion-charge 0 --l-max 2 --n-virt 2 --n-spans 24 --core-min-ha=-5 --nuclear-spin=1.5 --nuclear-mu=3.256407 --nuclear-q=-0.04"
    );

    let no_pol = command("7Li", false, 2, 2);
    assert_eq!(no_pol.matches("--no-pol").count(), 1);
    assert!(no_pol.split_whitespace().any(|token| token == "--no-pol"));

    let ca_ion = command("40Ca+", true, 2, 2);
    assert_eq!(
        ca_ion,
        "dcb --cc --z 20 --mass-number 40 --ion-charge 1 --l-max 2 --n-virt 2 --n-spans 24 --core-min-ha=-5"
    );
    assert!(!ca_ion.contains("--nuclear"));
}
