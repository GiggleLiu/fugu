//! Scorer contracts exercised with synthetic outputs.

use std::collections::BTreeMap;

#[path = "../support/ground_truth_io.rs"]
mod ground_truth_io;

use crate::ground_truth;
use ground_truth_io::GroundTruthCache;

use ground_truth::{
    check_open_failures, lookup, render_scorecard, render_snapshot, CommandCache, FailBound,
    OpenFailures, ReferenceExclusions, Score, Status,
};
use serde_json::{json, Value};

fn fixtures() -> (Value, Value) {
    (
        serde_json::from_str(include_str!("../data/ground_truth/reference.json")).unwrap(),
        serde_json::from_str(include_str!("../data/ground_truth/mapping.json")).unwrap(),
    )
}

fn score_mappings(
    reference: &Value,
    mapping: &Value,
    quantity: Option<&str>,
    exclusions: &ReferenceExclusions,
    cache: &mut CommandCache,
    run: &mut dyn FnMut(&[String]) -> Result<Value, String>,
) -> Result<Vec<Score>, String> {
    let filter = quantity.map(ground_truth::selection).transpose()?.unwrap_or_default();
    ground_truth::ScorePlan::select(reference, mapping, &filter)?.score(exclusions, cache, run)
}

fn score_all(
    reference: &Value,
    mapping: &Value,
    run: &mut dyn FnMut(&[String]) -> Result<Value, String>,
) -> Result<Vec<Score>, String> {
    score_mappings(
        reference,
        mapping,
        None,
        &ReferenceExclusions::default(),
        &mut CommandCache::new(),
        &mut |args| {
            let mut output = run(args)?;
            if let Some(fields) = output.as_object_mut() {
                fields.entry("method").or_insert_with(|| json!(["stored_catalog"]));
            }
            Ok(output)
        },
    )
}

fn check_accounting(reference: &Value, mapping: &Value) -> Result<(), String> {
    ground_truth::check_accounting(reference, mapping, &ReferenceExclusions::default())
}

fn score_one(mapping: &Value, output: Value) -> Score {
    let (reference, _) = fixtures();
    score_all(&reference, mapping, &mut |_| Ok(output.clone())).unwrap().remove(0)
}

#[test]
fn test_e1_scoring_stored_literature_is_information_only() {
    let (_, mapping) = fixtures();
    for stored in [false, true] {
        let score = score_one(
            &mapping,
            json!({
                "tau": 10.0,
                "uncertainty": {"tau_unc": 0.0},
                "stored_literature": stored,
                "stored_literature_fields": if stored { vec!["tau"] } else { vec![] },
            }),
        );
        assert_eq!(score.calc, Some(10.0));
        assert_eq!(score.status, if stored { Status::Info } else { Status::Pass });
        assert_eq!(score.judge, !stored);
        if stored {
            assert_eq!(score.message.as_deref(), Some("fugu returns a stored literature value"));
        }
    }
}

#[test]
fn test_e1_scoring_judges_frequency_and_excludes_the_stored_dipole() {
    let (mut reference, mut mapping) = fixtures();
    reference["rows"] = json!([
        {"id": "measured_frequency", "value": 10, "sigma": 1, "kind": "measured", "quantity": "frequency"},
        {"id": "input_frequency", "value": 10, "sigma": 1, "kind": "measured", "quantity": "frequency"},
        {"id": "measured_dipole", "value": 2, "sigma": 1, "kind": "measured", "quantity": "dipole"}
    ]);
    mapping["mappings"] = json!([
        {"id": "frequency", "row": "measured_frequency", "class": "transition_frequency", "basis": "model",
         "judge": true, "cmd": ["transition"], "value": "frequency", "scale": 1.0},
        {"id": "input", "row": "input_frequency", "class": "catalog_input", "basis": "catalog",
         "judge": false, "cmd": ["transition"], "value": "frequency", "scale": 1.0},
        {"id": "dipole", "row": "measured_dipole", "class": "reduced_e1", "basis": "model",
         "judge": true, "cmd": ["transition"], "value": "dipole", "scale": 1.0}
    ]);
    let mut calls = 0;
    let scores = score_all(&reference, &mapping, &mut |_| {
        calls += 1;
        Ok(json!({
            "frequency": 10.0,
            "dipole": 2.0,
            "stored_literature": true,
            "stored_literature_fields": ["dipole"],
        }))
    })
    .unwrap();
    assert_eq!(calls, 1);
    let score = |id| scores.iter().find(|row| row.id == id).unwrap();
    assert!(score("frequency").judge);
    assert_eq!(score("frequency").status, Status::Pass);
    assert_eq!(score("frequency").message, None);
    assert!(!score("input").judge);
    assert_eq!(score("input").status, Status::Info);
    assert!(!score("dipole").judge);
    assert_eq!(score("dipole").status, Status::Info);
    assert_eq!(score("dipole").message.as_deref(), Some("fugu returns a stored literature value"));
}

#[test]
fn test_e1_scoring_matches_only_the_fields_read_by_the_value_expression() {
    let (reference, mut mapping) = fixtures();
    let output = json!({
        "tau": 10.0,
        "stored_literature": true,
        "stored_literature_fields": ["top_channels.0.rate_s_inv"],
        "top_channels": [
            {"final_state": "ground", "frequency_ghz": 10.0, "rate_s_inv": 10.0},
            {"final_state": "other", "frequency_ghz": 10.0, "rate_s_inv": 10}
        ]
    });
    let row = &mut mapping["mappings"][0];
    row["cmds"] = json!({"a": "lifetime", "unused": "another-command"});
    for (expr, status) in [
        ("abs(-a.top_channels[final_state=ground].rate_s_inv)", Status::Info),
        ("100 / a.top_channels.0.rate_s_inv", Status::Info),
        ("a.top_channels[rate_s_inv=10.0].frequency_ghz", Status::Info),
        ("a.top_channels[final_state=ground].frequency_ghz", Status::Pass),
        ("a.top_channels[final_state=other].rate_s_inv", Status::Pass),
        ("a.tau", Status::Pass),
    ] {
        mapping["mappings"][0]["expr"] = json!(expr);
        let score = score_all(&reference, &mapping, &mut |args| {
            Ok(if args == ["lifetime"] {
                output.clone()
            } else {
                json!({"tau": 10.0, "stored_literature": true, "stored_literature_fields": ["tau"]})
            })
        })
        .unwrap()
        .remove(0);
        assert_eq!(score.calc, Some(10.0), "{expr}");
        assert_eq!(score.status, status, "{expr}");
    }
}

#[test]
fn test_e1_scoring_accepts_an_explicitly_unavailable_uncertainty() {
    let (_, mut mapping) = fixtures();
    mapping["mappings"][0]["sigma"] = json!("uncertainty.tau_radiative_us_unc");
    let score = score_one(
        &mapping,
        json!({"tau": 10.0, "uncertainty_note": fugu::uncertainty::E1_UNCERTAINTY_UNAVAILABLE}),
    );
    assert_eq!(score.status, Status::Pass);
    assert_eq!(score.s_calc, None);
}

#[test]
fn test_e1_scoring_reuses_the_build_cache() {
    let first = GroundTruthCache::create().unwrap();
    let second = GroundTruthCache::create().unwrap();
    assert_eq!(first.0, second.0);
    assert!(first.0.starts_with(env!("CARGO_TARGET_TMPDIR")) && first.0.is_dir());
    assert!(second
        .command()
        .get_envs()
        .any(|(name, value)| { name == "FUGU_CACHE_DIR" && value == Some(first.0.as_os_str()) }));
}

#[test]
fn test_distance_requires_a_value_and_positive_reference_sigma() {
    use ground_truth::distance;

    assert_eq!(distance(Some(6.0), 10.0, Some(2.0)), Some(2.0));
    assert_eq!(distance(Some(14.0), 10.0, Some(2.0)), Some(2.0));
    assert_eq!(distance(None, 10.0, Some(2.0)), None);
    assert_eq!(distance(Some(14.0), 10.0, None), None);
    assert_eq!(distance(Some(14.0), 10.0, Some(0.0)), None);
}

#[test]
fn test_unresolved_series_entry_is_no_answer_without_hiding_resolved_rows() {
    let (_, mut mapping) = fixtures();
    let source = &mut mapping["mappings"][0];
    source["cmd"] = json!(["series", "test"]);
    source["value"] = json!("[n=4].energy_cm");
    source["sigma"] = json!("[n=4].uncertainty.binding_energy_cm_unc");
    let series = json!([
        {"n": 4, "status": "unavailable", "reason": "no channel"},
        {"n": 5, "energy_cm": 10.0, "method": ["stored_catalog"],
         "uncertainty": {"binding_energy_cm_unc": 0.1}}
    ]);
    let missing = score_one(&mapping, series.clone());
    assert_eq!(missing.status, Status::NoAnswer);
    assert_eq!(missing.calc, None);
    mapping["mappings"][0]["value"] = json!("[n=5].energy_cm");
    mapping["mappings"][0]["sigma"] = json!("[n=5].uncertainty.binding_energy_cm_unc");
    assert_eq!(score_one(&mapping, series).calc, Some(10.0));
    assert!(lookup(&json!([{"n": 4}]), "[n=4].energy_cm").is_err());
}

#[test]
fn test_distance_rule_passes_at_three_and_fails_above() {
    let (_, mapping) = fixtures();
    let at_limit = score_one(&mapping, json!({"tau": 13, "uncertainty": {"tau_unc": 0}}));
    assert_eq!(at_limit.r, Some(3.0));
    assert_eq!(at_limit.status, Status::Pass);
    for tau in [13.01, 6.99] {
        let score = score_one(&mapping, json!({"tau": tau, "uncertainty": {"tau_unc": 0}}));
        assert_eq!(score.status, Status::Fail);
    }
}

#[test]
fn test_scale_applies_to_value_and_sigma() {
    let (_, mut mapping) = fixtures();
    mapping["mappings"][0]["scale"] = json!(1000);
    let score = score_one(&mapping, json!({"tau": 0.0282, "uncertainty": {"tau_unc": 0.0017}}));
    assert_eq!(score.calc, Some(28.2));
    assert_eq!(score.s_calc, Some(1.7));

    mapping["mappings"][0]["scale"] = json!(-1000);
    let score = score_one(&mapping, json!({"tau": 0.0282, "uncertainty": {"tau_unc": 0.0017}}));
    assert_eq!(score.calc, Some(-28.2));
    assert_eq!(score.s_calc, Some(1.7));
}

#[test]
fn test_abs_minus_and_divide_by() {
    let (reference, mut mapping) = fixtures();
    mapping["mappings"][0]["abs"] = json!(true);
    let score = score_one(&mapping, json!({"tau": -5.2, "uncertainty": {"tau_unc": 3}}));
    assert_eq!(score.calc, Some(5.2));

    mapping["mappings"][0]["minus"] =
        json!({"cmd": ["other"], "value": "tau", "sigma": "uncertainty.tau_unc"});
    let scores = score_all(&reference, &mapping, &mut |args| {
        let (tau, sigma) = match args {
            [cmd, state] if cmd == "lifetime" && state == "test" => (3, 3),
            [cmd] if cmd == "other" => (7, 4),
            _ => panic!("unexpected command {args:?}"),
        };
        Ok(json!({"tau": tau, "uncertainty": {"tau_unc": sigma}}))
    })
    .unwrap();
    assert_eq!(scores[0].calc, Some(4.0));
    assert_eq!(scores[0].s_calc, Some(5.0));

    mapping["mappings"][0].as_object_mut().unwrap().remove("minus");
    mapping["mappings"][0]["divide_by"] = json!("total");
    let output = json!({"tau": 1, "total": 4, "uncertainty": {"tau_unc": 3}});
    let error = score_all(&reference, &mapping, &mut |_| Ok(output.clone())).unwrap_err();
    assert!(error.contains("test.calc") && error.contains("divide_by"), "{error}");
    mapping["mappings"][0].as_object_mut().unwrap().remove("sigma");
    let score = score_one(&mapping, output);
    assert_eq!(score.calc, Some(0.25));
    assert_eq!(score.s_calc, None);
}

#[test]
fn test_null_value_or_failed_command_is_no_answer() {
    let (reference, mut mapping) = fixtures();
    let score = score_one(&mapping, json!({"tau": null, "uncertainty": {"tau_unc": null}}));
    assert_eq!(score.status, Status::NoAnswer);
    assert_eq!(score.calc, None);
    assert_eq!(score.r, None);
    assert!(score.message.unwrap().contains("tau"));

    let mut duplicate = mapping["mappings"][0].clone();
    duplicate["id"] = json!("test.duplicate");
    mapping["mappings"].as_array_mut().unwrap().push(duplicate);
    let mut calls = 0;
    let scores = score_all(&reference, &mapping, &mut |_| {
        calls += 1;
        Err("unknown state".into())
    })
    .unwrap();
    assert_eq!(calls, 1, "a rejected command should also be reused");
    assert!(scores.iter().all(|score| score.status == Status::NoAnswer
        && score.message.as_deref() == Some("unknown state")));
}

#[test]
fn test_filter_without_match_is_no_answer() {
    let (_, mut mapping) = fixtures();
    let path = "top_channels[final_state=5_3P2].rate_s_inv";
    mapping["mappings"][0]["value"] = json!(path);
    mapping["mappings"][0].as_object_mut().unwrap().remove("sigma");
    mapping["mappings"][0]["divide_by"] = json!("rate_radiative_s_inv");
    let score = score_one(&mapping, json!({"top_channels": [], "rate_radiative_s_inv": 0}));
    assert_eq!(score.status, Status::NoAnswer);
    assert!(score.message.unwrap().contains(path));

    let output = json!({"top_channels": [
        {"final_state": "5_3P1", "rate_s_inv": 1},
        {"final_state": "5_3P2", "rate_s_inv": 2},
        {"final_state": "5_3P2", "rate_s_inv": 3}
    ]});
    assert!(lookup(&output, path).unwrap_err().contains("multiple matching"));

    let (_, mut mapping) = fixtures();
    mapping["mappings"][0]["sigma"] = json!("top_channels[final_state=5_3P2].rate_unc");
    let score = score_one(&mapping, json!({"tau": 10, "top_channels": []}));
    assert_eq!(score.status, Status::Pass);
    assert_eq!(score.s_calc, None);
    let score = score_one(
        &mapping,
        json!({"tau": 10, "top_channels": [{"final_state": "5_3P2", "rate_unc": null}]}),
    );
    assert_eq!(score.status, Status::Pass);
    assert_eq!(score.s_calc, None);
}

#[test]
fn test_arithmetic_expressions_use_precedence_and_keep_operators_inside_filters() {
    use ground_truth::eval;
    let output = json!({"top_channels": [
        {"final_state": "4S1/2", "rate_s_inv": 3},
        {"final_state": "F=+3/-2", "rate_s_inv": 8}
    ]});
    let outputs = BTreeMap::from([("a", &output)]);
    for (expression, expected) in [
        ("1 + 2 * 3 - 8 / 4 / 2", 6.0),
        ("abs(-(2 + 3) * 2)", 10.0),
        ("1e-2 + 2E+1", 20.01),
        ("a.top_channels[final_state=4S1/2].rate_s_inv-1", 2.0),
        ("a.top_channels[final_state=F=+3/-2].rate_s_inv", 8.0),
        ("c_m_s", 299_792_458.0),
        ("h_j_s", 6.626_070_15e-34),
        ("hartree_j", 4.359_744_722_206_0e-18),
        ("bohr_m", 5.291_772_105_44e-11),
    ] {
        assert_eq!(eval(expression, &outputs).unwrap(), expected, "{expression}");
    }
}

#[test]
fn test_expression_errors_include_the_reason() {
    use ground_truth::eval;
    let output = json!({"items": [{"n": 1, "rate": 3}, {"n": 1, "rate": 4}], "zero": 0});
    let outputs = BTreeMap::from([("a", &output)]);
    for (expression, expected) in [
        ("a.items[n=2].rate", "no matching element"),
        ("a.items[n=1].rate", "multiple matching elements"),
        ("1/a.zero", "division by zero"),
        ("missing.rate", "unknown alias"),
        ("missing", "unknown constant"),
        ("1e309", "finite"),
        ("1 + 2 )", "unexpected"),
        ("a.items[n=1", "unclosed filter"),
    ] {
        let error = eval(expression, &outputs).unwrap_err();
        assert!(error.contains(expected), "{expression}: {error}");
    }
}

#[test]
fn test_an_expression_mapping_reuses_outputs_and_reports_no_answer_reasons() {
    let (reference, _) = fixtures();
    let mapping = |expr| {
        json!({
            "mappings": [{
                "id": "test.calc", "row": "test.ref", "class": "test", "basis": "test",
                "judge": true, "cmds": {"a": "lifetime test", "b": "level other"}, "expr": expr
            }],
            "skip": {}, "not_available": {}
        })
    };
    let run = |args: &[String]| match args {
        [cmd, state] if cmd == "lifetime" && state == "test" => Ok(json!({"p": 4, "q": 3})),
        [cmd, state] if cmd == "level" && state == "other" => Ok(json!({"p": 5, "q": 0})),
        _ => panic!("unexpected command {args:?}"),
    };
    let mut calls = Vec::new();
    let scores = score_all(&reference, &mapping("a.p + a.q + b.p"), &mut |args| {
        calls.push(args.to_vec());
        run(args)
    })
    .unwrap();
    assert_eq!(calls.len(), 2);
    assert_eq!(scores[0].calc, Some(12.0));
    assert_eq!(scores[0].s_calc, None);
    assert_eq!(scores[0].status, Status::Pass);

    let failed = mapping("a.p / b.q");
    for command_fails in [false, true] {
        let scores = score_all(&reference, &failed, &mut |args| {
            if command_fails {
                return Err("unknown state".into());
            }
            run(args)
        })
        .unwrap();
        let reason = if command_fails { "unknown state" } else { "division by zero" };
        assert_eq!(scores[0].status, Status::NoAnswer);
        assert_eq!(scores[0].calc, None);
        assert!(scores[0].message.as_deref().unwrap().contains(reason));
        let scorecard = render_scorecard(&reference, &failed, &scores, None);
        assert!(scorecard.contains(reason));
    }
}

#[test]
fn test_missing_key_is_a_hard_error() {
    let (reference, mapping) = fixtures();
    for (output, key) in [
        (json!({"tua": 10, "uncertainty": {"tau_unc": 1}}), "tau"),
        (json!({"tau": 10, "uncertainty": {}}), "tau_unc"),
    ] {
        let error = score_all(&reference, &mapping, &mut |_| Ok(output.clone())).unwrap_err();
        assert!(error.contains("test.calc") && error.contains(key), "{error}");
    }
}

#[test]
fn test_a_value_without_calculated_sigma_is_judged() {
    let (_, mut mapping) = fixtures();
    let score = score_one(&mapping, json!({"tau": 12, "uncertainty": {"tau_unc": null}}));
    assert_eq!(score.s_calc, None);
    assert_eq!(score.r, Some(2.0));
    assert_eq!(score.status, Status::Pass);

    mapping["mappings"][0].as_object_mut().unwrap().remove("sigma");
    let score = score_one(&mapping, json!({"tau": 12}));
    assert_eq!(score.s_calc, None);
    assert_eq!(score.r, Some(2.0));
    assert_eq!(score.status, Status::Pass);
}

#[test]
fn test_large_calculated_sigma_does_not_hide_a_failure() {
    let (_, mapping) = fixtures();
    let score = score_one(&mapping, json!({"tau": 60, "uncertainty": {"tau_unc": 1000}}));
    assert_eq!(score.s_calc, Some(1000.0));
    assert!(score.pull.unwrap().abs() < 1.0);
    assert_eq!(score.r, Some(50.0));
    assert_eq!(score.status, Status::Fail);
}

#[test]
fn test_null_or_zero_reference_sigma_is_informational() {
    let (mut reference, mapping) = fixtures();
    for sigma in [Value::Null, json!(0)] {
        reference["rows"][0]["sigma"] = sigma;
        let scores = score_all(&reference, &mapping, &mut |_| {
            Ok(json!({"tau": 12, "uncertainty": {"tau_unc": 1}}))
        })
        .unwrap();
        assert_eq!(scores[0].calc, Some(12.0));
        assert_eq!(scores[0].r, None);
        assert_eq!(scores[0].status, Status::Info);
    }
}

#[test]
fn test_can_select_a_series_level_and_both_forster_channel_states() {
    let series = json!([{"n": 20, "energy_cm": 100}, {"n": 21, "energy_cm": 102}]);
    assert_eq!(lookup(&series, "0.energy_cm").unwrap(), Some(&json!(100)));
    assert_eq!(lookup(&series, "[n=21].energy_cm").unwrap(), Some(&json!(102)));
    assert_eq!(lookup(&series, "[n=22].energy_cm").unwrap(), None);
    let scan = json!({"candidates": [
        {"state_a": "43P3/2", "state_b": "39F5/2", "defect": 10},
        {"state_a": "43P3/2", "state_b": "39F7/2", "defect": 12}
    ]});
    assert_eq!(
        lookup(&scan, "candidates[state_a=43P3/2&state_b=39F7/2].defect").unwrap(),
        Some(&json!(12))
    );
}

#[test]
fn test_reciprocal_conversion_uses_the_wavelength_sigma_and_printed_frequency_offset() {
    let (mut reference, mut mapping) = fixtures();
    reference["rows"][0]["unit"] = Value::Null;
    mapping["mappings"][0]["scale"] = json!(40000);
    mapping["mappings"][0]["offset"] = json!(1989);
    mapping["mappings"][0]["reciprocal"] = json!(true);
    let scores = score_all(&reference, &mapping, &mut |_| {
        Ok(json!({"tau": 20, "uncertainty": {"tau_unc": 0.02}}))
    })
    .unwrap();
    let score = &scores[0];
    assert_eq!(score.calc, Some(11.0));
    assert_eq!(score.s_calc, Some(2.0));
    assert_eq!(score.pull, Some(1.0 / 5.0_f64.sqrt()));
    assert!(render_scorecard(&reference, &mapping, &scores, None).contains("11.0000 | 1.00000 |"));
}

#[test]
fn test_judge_false_never_fails() {
    let (reference, mut mapping) = fixtures();
    mapping["mappings"][0]["judge"] = json!(false);
    let mut duplicate = mapping["mappings"][0].clone();
    duplicate["id"] = json!("test.duplicate");
    mapping["mappings"].as_array_mut().unwrap().push(duplicate);
    let mut calls = 0;
    let scores = score_all(&reference, &mapping, &mut |_| {
        calls += 1;
        Ok(json!({"tau": 1000, "uncertainty": {"tau_unc": 0}}))
    })
    .unwrap();
    assert_eq!(calls, 1);
    assert!(scores.iter().all(|score| score.status == Status::Info && score.pull == Some(990.0)));

    let scores = score_all(&reference, &mapping, &mut |_| Err("unknown state".into())).unwrap();
    assert_eq!(scores[0].status, Status::Info);
    assert_eq!(scores[0].message.as_deref(), Some("unknown state"));
}

#[test]
fn test_accounting_rejects_an_unaccounted_row() {
    let (reference, mut mapping) = fixtures();
    assert_eq!(check_accounting(&reference, &mapping), Ok(()));
    mapping["mappings"] = json!([]);
    let error = check_accounting(&reference, &mapping).unwrap_err();
    assert!(error.contains("test.ref"), "{error}");
    mapping["skip"]["test.ref"] = json!("duplicate measurement");
    assert_eq!(check_accounting(&reference, &mapping), Ok(()));
    mapping["skip"] = json!({});
    mapping["not_available"]["lifetime"] = json!("no fugu output");
    assert_eq!(check_accounting(&reference, &mapping), Ok(()));
}

#[test]
fn test_accounting_ignores_theory_defined_and_other_rows() {
    let (mut reference, mut mapping) = fixtures();
    mapping["mappings"] = json!([]);
    for (kind, quantity) in
        [("theory", "lifetime"), ("defined", "lifetime"), ("measured", "other:q")]
    {
        reference["rows"][0]["kind"] = json!(kind);
        reference["rows"][0]["quantity"] = json!(quantity);
        assert_eq!(check_accounting(&reference, &mapping), Ok(()));
    }
}

#[test]
fn test_mapping_to_unknown_row_is_a_hard_error() {
    let (reference, mut mapping) = fixtures();
    let mut run = |_: &[String]| panic!("invalid mapping should be rejected before the command");
    mapping["mappings"][0]["row"] = json!("unknown.ref");
    let error = score_all(&reference, &mapping, &mut run).unwrap_err();
    assert!(error.contains("test.calc") && error.contains("unknown.ref"), "{error}");
}

#[test]
fn test_judge_true_on_a_row_that_cannot_judge_is_a_hard_error() {
    let (reference, mut mapping) = fixtures();
    let row = "test.derived_with_theory";
    mapping["mappings"][0]["row"] = json!(row);
    let error = score_all(&reference, &mapping, &mut |_| {
        panic!("invalid mapping should be rejected before the command")
    })
    .unwrap_err();
    assert!(error.contains(row) && error.contains("cannot judge"), "{error}");
}

#[test]
fn test_disputed_reference_can_neither_pass_nor_fail() {
    let (reference, mut mapping) = fixtures();
    let exclusions = ReferenceExclusions {
        disputed: BTreeMap::from([("test.ref".into(), "disputed with test.other".into())]),
        ..Default::default()
    };
    let error = score_mappings(
        &reference,
        &mapping,
        None,
        &exclusions,
        &mut CommandCache::new(),
        &mut |_| panic!("a disputed judge should be rejected before the command"),
    )
    .unwrap_err();
    assert!(error.contains("test.ref") && error.contains("cannot judge"), "{error}");

    mapping["mappings"][0]["judge"] = json!(false);
    for (calc, pull) in [(10, 0.0), (100, 90.0)] {
        let scores = score_mappings(
            &reference,
            &mapping,
            None,
            &exclusions,
            &mut CommandCache::new(),
            &mut |_| Ok(json!({"tau": calc, "uncertainty": {"tau_unc": 0}, "method": ["stored_catalog"]})),
        )
        .unwrap();
        assert_eq!(scores[0].pull, Some(pull));
        assert_eq!(scores[0].status, Status::Info);
    }
}

#[test]
fn test_accounting_covers_rows_that_can_judge_only() {
    let (reference, mut mapping) = fixtures();
    assert_eq!(check_accounting(&reference, &mapping), Ok(()));
    mapping["not_available"] = json!({});
    let error = check_accounting(&reference, &mapping).unwrap_err();
    assert_eq!(error, "unaccounted reference rows: test.derived_from_measurements");
}

#[test]
fn test_unreviewed_rows_are_accounted_and_counted() {
    let (reference, mut mapping) = fixtures();
    mapping["not_available"] = json!({});
    mapping["unreviewed"] = json!({"test.derived_from_measurements": "mapping pending"});
    assert_eq!(check_accounting(&reference, &mapping), Ok(()));
    let scores = score_all(&reference, &mapping, &mut |_| {
        Ok(json!({"tau": 10, "uncertainty": {"tau_unc": 1}}))
    })
    .unwrap();
    let scorecard = render_scorecard(&reference, &mapping, &scores, None);
    assert!(scorecard.lines().next().unwrap().ends_with("1 not yet mapped."));
}

#[test]
fn test_unreviewed_row_that_is_also_mapped_is_a_hard_error() {
    let (reference, mapping) = fixtures();
    for status in ["mapped", "skip", "not_available"] {
        let mut mapping = mapping.clone();
        let row = if status == "mapped" { "test.ref" } else { "test.derived_from_measurements" };
        if status == "skip" {
            mapping["not_available"] = json!({});
            mapping["skip"][row] = json!("already reviewed");
        }
        mapping["unreviewed"] = json!({row: "mapping pending"});
        let error = check_accounting(&reference, &mapping).unwrap_err();
        assert!(
            error.contains(row) && error.contains("unreviewed") && error.contains(status),
            "{error}"
        );
    }
}

#[test]
fn test_a_single_unavailable_row_can_share_a_quantity_with_a_mapping() {
    let (mut reference, mut mapping) = fixtures();
    reference["rows"].as_array_mut().unwrap().truncate(1);
    let mut unavailable = reference["rows"][0].clone();
    unavailable["id"] = json!("test.unavailable");
    reference["rows"].as_array_mut().unwrap().push(unavailable);
    mapping["not_available"]["test.unavailable"] = json!("requires a tensor response");

    check_accounting(&reference, &mapping).unwrap();
    let scores = score_all(&reference, &mapping, &mut |_| {
        Ok(json!({"tau": 10, "uncertainty": {"tau_unc": 1}}))
    })
    .unwrap();
    let report = render_scorecard(&reference, &mapping, &scores, None);
    assert!(report.contains("`test.unavailable`. requires a tensor response"));
    assert!(report.contains("| lifetime | 2 | 1 | 0 | 1 row |"));

    mapping["unreviewed"]["test.unavailable"] = json!({"reason": "needs review"});
    assert!(check_accounting(&reference, &mapping).unwrap_err().contains("also"));

    mapping["not_available"]["test.ref"] = json!("cannot compute");
    assert!(check_accounting(&reference, &mapping).unwrap_err().contains("test.ref"));
}

#[test]
fn test_snapshot_is_sorted_stable_and_preserves_values() {
    let (mut reference, mut mapping) = fixtures();
    reference["rows"][0]["value"] = json!(10.00000001);
    let mut later = mapping["mappings"][0].clone();
    later["id"] = json!("test.z");
    later["cmd"] = json!(["lifetime", "unknown"]);
    mapping["mappings"].as_array_mut().unwrap().insert(0, later);
    let mut scores = score_all(&reference, &mapping, &mut |args| {
        if args[1] == "unknown" {
            return Err("unknown state".into());
        }
        Ok(json!({"tau": 1.23456789, "uncertainty": {"tau_unc": 0}}))
    })
    .unwrap();
    let first = render_snapshot("Sr", &scores);
    scores.reverse();
    assert_eq!(first, render_snapshot("Sr", &scores));
    assert!(first.ends_with('\n'));

    let snapshot: Value = serde_json::from_str(&first).unwrap();
    assert_eq!(snapshot["element"], "Sr");
    assert_eq!(snapshot["scores"][0]["id"], "test.calc");
    assert_eq!(snapshot["scores"][0]["calc"], 1.23456789);
    assert_eq!(snapshot["scores"][0]["reference"], 10.00000001);
    assert_eq!(snapshot["scores"][1]["id"], "test.z");
    assert_eq!(snapshot["scores"][0]["r"], 8.76543);
    assert_eq!(snapshot["scores"][0]["quantity"], "lifetime");
    assert_eq!(snapshot["scores"][0]["unit"], "ns");
    assert_eq!(snapshot["scores"][0]["absolute_miss"], 8.76543);
    assert_eq!(snapshot["scores"][1].get("r"), Some(&Value::Null));
    assert_eq!(snapshot["scores"][1].get("pull"), Some(&Value::Null));
}

#[test]
fn test_scorecard_is_deterministic() {
    let (mut reference, mut mapping) = fixtures();
    reference["built"] = json!("2999-05-23");
    let mut skipped = reference["rows"][0].clone();
    skipped["id"] = json!("test.skipped");
    let mut unavailable = reference["rows"][0].clone();
    unavailable["id"] = json!("test.unavailable");
    unavailable["quantity"] = json!("isotope_shift");
    reference["rows"].as_array_mut().unwrap().extend([skipped, unavailable]);
    mapping["skip"]["test.skipped"] = json!("duplicate measurement");
    mapping["not_available"]["isotope_shift"] = json!("no CLI output");

    let mut later = mapping["mappings"][0].clone();
    later["id"] = json!("test.z");
    mapping["mappings"].as_array_mut().unwrap().insert(0, later);
    let mut scores = score_all(&reference, &mapping, &mut |_| {
        Ok(json!({"tau": 10, "uncertainty": {"tau_unc": 1}}))
    })
    .unwrap();
    let first = render_scorecard(&reference, &mapping, &scores, None);
    assert_eq!(first, render_scorecard(&reference, &mapping, &scores, None));
    scores.reverse();
    assert_eq!(first, render_scorecard(&reference, &mapping, &scores, None));
    assert!(first.find("| test.calc |").unwrap() < first.find("| test.z |").unwrap());
    assert!(first.contains("| lifetime | 2 | 1 | 1 |"));
    assert!(!first.contains("| isotope_shift |"));
    assert!(first.contains("Unmapped quantities: 4. Unmapped measured rows: 3."));
    assert!(first.contains("`isotope_shift`. no CLI output"));
    assert!(first.contains("`test.skipped`. duplicate measurement"));
    assert!(!first.contains("2999-05-23") && !first.contains(env!("CARGO_MANIFEST_DIR")));
}

#[test]
fn test_scorecard_shows_distance_without_calculated_sigma() {
    let (reference, mut mapping) = fixtures();
    mapping["mappings"][0].as_object_mut().unwrap().remove("sigma");
    let scores = score_all(&reference, &mapping, &mut |_| Ok(json!({"tau": 12.345678}))).unwrap();
    let scorecard = render_scorecard(&reference, &mapping, &scores, None);
    assert!(
        scorecard.contains("| test.calc | 10 ns | 1.00000 | 12.3457 | 2.34568 | 2.34568 | pass |"),
        "{scorecard}"
    );
}

#[test]
fn test_scorecard_shows_counts_for_small_classes_and_shares_for_larger_classes() {
    let (reference, mut mapping) = fixtures();
    let original = mapping["mappings"][0].clone();
    mapping["mappings"] = json!((0..13)
        .map(|id| {
            let mut entry = original.clone();
            entry["id"] = json!(format!("test.{id}"));
            entry["class"] = json!(if id < 10 { "large" } else { "small" });
            entry["judge"] = json!(id != 11);
            entry["cmd"] = json!(["lifetime", id.to_string()]);
            entry
        })
        .collect::<Vec<_>>());
    let scores = score_all(&reference, &mapping, &mut |args| {
        let i = args[1].parse::<i32>().unwrap();
        if i == 12 {
            return Err("unavailable".into());
        }
        Ok(json!({"tau": 11 + i, "uncertainty": {"tau_unc": 0}}))
    })
    .unwrap();
    let card = render_scorecard(&reference, &mapping, &scores, None);
    assert!(card.contains("N = 10, median r = 5.50000, within 1: 1 (10.0%), within 3: 3 (30.0%), within 10: 10 (100.0%)"), "{card}");
    assert!(
        card.contains("N = 1, median r = 11.0000, within 1: 0, within 3: 0, within 10: 0"),
        "{card}"
    );
    assert!(card.contains("lifetime | rel 0.550000 | 0 | 0 | 0 | 1 | 9 |"), "{card}");
    assert!(card.contains("lifetime | rel 1.10000 | 0 | 0 | 0 | 0 | 1 |"), "{card}");
}

#[test]
fn test_relative_miss_bands_include_the_stated_edges() {
    use ground_truth::relative_miss_band;

    for (miss, band) in [
        (0.0, 0),
        (0.999e-6, 0),
        (1e-6, 1),
        (0.999e-4, 1),
        (1e-4, 2),
        (0.999e-2, 2),
        (1e-2, 3),
        (1e-1, 3),
        (0.10001, 4),
    ] {
        assert_eq!(relative_miss_band(miss), band, "{miss}");
    }
}

#[test]
fn test_scorecard_uses_absolute_miss_for_zero_isotope_shifts() {
    let (mut reference, mapping) = fixtures();
    reference["rows"][0]["quantity"] = json!("isotope_shift");
    reference["rows"][0]["value"] = json!(0);
    reference["rows"][0]["unit"] = json!("MHz");
    let scores = score_all(&reference, &mapping, &mut |_| {
        Ok(json!({"tau": 2, "uncertainty": {"tau_unc": 0}}))
    })
    .unwrap();
    let mut khz = score_all(&reference, &mapping, &mut |_| {
        Ok(json!({"tau": 4000, "uncertainty": {"tau_unc": 0}}))
    })
    .unwrap();
    khz[0].id = "test.khz".into();
    khz[0].unit = Some("kHz".into());
    let mut unconvertible = score_all(&reference, &mapping, &mut |_| {
        Ok(json!({"tau": 100, "uncertainty": {"tau_unc": 0}, "method": ["stored_catalog"]}))
    })
    .unwrap();
    unconvertible[0].id = "test.other".into();
    unconvertible[0].unit = Some("eV".into());
    let scores: Vec<_> = scores.into_iter().chain(khz).chain(unconvertible).collect();
    let card = render_scorecard(&reference, &mapping, &scores, None);
    assert!(card.contains("| isotope_shift | abs 3.00000 MHz | — | — | — | — | — | 1 |"), "{card}");
    assert!(!card.contains("| lifetime_without_sigma |"), "{card}");
    assert!(card.contains("Unmapped quantities: 3. Unmapped measured rows: 1."), "{card}");
}

#[test]
fn test_comparison_cells_do_not_change_any_status_or_the_snapshot() {
    let (reference, mut mapping) = fixtures();
    let original = mapping["mappings"][0].clone();
    mapping["mappings"] = json!(["pass", "fail", "no_answer", "info"].map(|label| {
        let mut entry = original.clone();
        entry["id"] = json!(label);
        entry["cmd"] = json!(["lifetime", label]);
        entry["judge"] = json!(label != "info");
        entry
    }));
    let scores = score_all(&reference, &mapping, &mut |args| {
        let value = match args[1].as_str() {
            "pass" => 10,
            "fail" | "info" => 100,
            "no_answer" => return Err("unknown state".into()),
            other => panic!("unexpected state {other}"),
        };
        Ok(json!({"tau": value, "uncertainty": {"tau_unc": 0}}))
    })
    .unwrap();
    let snapshot = render_snapshot("Test", &scores);
    let without = render_scorecard(&reference, &mapping, &scores, None);
    let comparisons = json!({"cells": {
        "pass": {"arc": {"value": 210, "unit": "ns", "basis": "stub"}},
        "fail": {"arc": {"value": 10, "unit": "ns", "basis": "table lookup"}},
        "no_answer": {"pairinteraction": {"value": 0.01, "unit": "us", "basis": "stub"}},
        "info": {"pairinteraction": {"value": null, "reason": "unsupported"}}
    }});
    let scorecard = render_scorecard(&reference, &mapping, &scores, Some(&comparisons));
    assert_eq!(
        scorecard.lines().next(),
        Some("3 judged: 1 pass, 1 fail, 1 no answer. 1 shown for information. 0 not yet mapped.")
    );
    assert!(scorecard.contains("| Status | ARC | PairInteraction |"));
    for (status, cells) in [
        ("pass", "200.00 |  |"),
        ("fail", "0.00 |  |"),
        ("no_answer", " | n/a |"),
        ("info", " | n/a |"),
    ] {
        let prefix = format!("| {status} |");
        let original = without.lines().find(|line| line.starts_with(&prefix)).unwrap();
        let rendered = scorecard.lines().find(|line| line.starts_with(&prefix)).unwrap();
        assert!(original.ends_with(&format!("| {status} |  |  |")));
        assert_eq!(rendered, format!("{} {cells}", original.strip_suffix("  |  |").unwrap()));
    }
    assert_eq!(render_snapshot("Test", &scores), snapshot);
    assert!(!snapshot.contains("pairinteraction") && !snapshot.contains("\"arc\""));
}

#[test]
fn test_scorecard_marks_comparison_values_with_notes() {
    let (reference, mapping) = fixtures();
    let scores = score_all(&reference, &mapping, &mut |_| {
        Ok(json!({"tau": 10, "uncertainty": {"tau_unc": 1}}))
    })
    .unwrap();
    let note = "the temperature matches, but direct blackbody photoionization is not covered";
    let comparisons = json!({"cells": {"test.calc": {
        "arc": {"value": 11, "unit": "ns", "basis": "model", "note": note},
        "pairinteraction": {"value": 9, "unit": "ns", "basis": "model", "note": note}
    }}});
    let scorecard = render_scorecard(&reference, &mapping, &scores, Some(&comparisons));
    assert!(scorecard.contains("| pass | 1.00[^1] | -1.00[^1] |"), "{scorecard}");
    assert_eq!(scorecard.matches(&format!("[^1]: {note}")).count(), 1);
}

#[test]
fn test_a_partial_reference_uncertainty_cannot_judge() {
    let (reference, mapping) = fixtures();
    let exclusions = ReferenceExclusions {
        partial_uncertainty: BTreeMap::from([("test.ref".into(), "only statistical".into())]),
        ..Default::default()
    };
    let scores = score_mappings(
        &reference,
        &mapping,
        None,
        &exclusions,
        &mut CommandCache::new(),
        &mut |_| {
            Ok(json!({"tau": 100, "uncertainty": {"tau_unc": 0}, "method": ["stored_catalog"]}))
        },
    )
    .unwrap();
    assert_eq!(scores[0].status, Status::Info);
    assert_eq!(scores[0].r, Some(90.0));
}

#[test]
fn test_ground_truth_command_cache_reuses_outputs_between_elements() {
    let (reference, mapping) = fixtures();
    let mut cache = ground_truth::CommandCache::new();
    let mut calls = 0;
    for _ in 0..2 {
        let scores = score_mappings(
            &reference,
            &mapping,
            None,
            &ReferenceExclusions::default(),
            &mut cache,
            &mut |_| {
                calls += 1;
                Ok(json!({"tau": 10, "uncertainty": {"tau_unc": 0}, "method": ["stored_catalog"]}))
            },
        )
        .unwrap();
        assert_eq!(scores[0].status, Status::Pass);
    }
    assert_eq!(calls, 1);
}

#[test]
fn test_scorer_requires_a_method_for_each_numeric_value() {
    let (reference, mapping) = fixtures();
    let error = score_mappings(
        &reference,
        &mapping,
        None,
        &ReferenceExclusions::default(),
        &mut CommandCache::new(),
        &mut |_| Ok(json!({"tau": 10, "uncertainty": {"tau_unc": 0}})),
    )
    .unwrap_err();
    assert!(error.contains("test.calc") && error.contains("method"), "{error}");
}

#[test]
fn test_scorer_collects_methods_from_filtered_fields_and_expression_operands() {
    let (reference, mut mapping) = fixtures();
    mapping["mappings"][0] = json!({
        "id": "test.calc",
        "row": "test.ref",
        "class": "low_lifetime",
        "basis": "model",
        "judge": true,
        "cmds": {"a": "lifetime A", "b": "level B"},
        "expr": "a.channels[kind=E1].rate + b.energy + a.total",
    });
    let scores = score_mappings(
        &reference,
        &mapping,
        None,
        &ReferenceExclusions::default(),
        &mut CommandCache::new(),
        &mut |args| match args[0].as_str() {
            "lifetime" => Ok(json!({
                "method": ["stored_catalog", "dcb_ci"],
                "channels": [
                    {"kind": "E2", "rate": 9, "method": ["angular_algebra"]},
                    {
                        "kind": "E1", "rate": 3, "method": ["stored_catalog", "dcb_ci"],
                        "field_methods": {"rate": ["two_electron_mqdt", "dcb_ci"]}
                    }
                ],
                "total": 5
            })),
            _ => Ok(json!({"method": ["isotope_fit"], "energy": 2})),
        },
    )
    .unwrap();
    assert_eq!(
        serde_json::to_value(&scores[0].method).unwrap(),
        json!(["two_electron_mqdt", "dcb_ci", "isotope_fit", "stored_catalog"])
    );
}

#[test]
fn test_score_mappings_filters_by_exact_quantity_without_running_other_commands() {
    let (reference, mut mapping) = fixtures();
    mapping["mappings"].as_array_mut().unwrap().push(json!({
        "id": "test.derived",
        "row": "test.derived_from_measurements",
        "class": "low_lifetime",
        "basis": "model",
        "judge": true,
        "cmd": ["derived", "other"],
        "value": "tau",
        "sigma": "uncertainty.tau_unc",
        "scale": 1
    }));

    let mut calls = Vec::new();
    let scores = score_mappings(
        &reference,
        &mapping,
        Some("lifetime"),
        &ReferenceExclusions::default(),
        &mut CommandCache::new(),
        &mut |args| {
            calls.push(args.to_vec());
            assert_eq!(args, ["lifetime", "test"]);
            Ok(json!({"tau": 10, "uncertainty": {"tau_unc": 0}, "method": ["stored_catalog"]}))
        },
    )
    .unwrap();
    assert_eq!(calls, vec![vec!["lifetime".to_string(), "test".to_string()]]);
    assert_eq!(scores.len(), 1);
    assert_eq!(scores[0].id, "test.calc");
    assert_eq!(scores[0].calc, Some(10.0));
    assert_eq!(scores[0].status, Status::Pass);

    for unmatched in ["life", "unknown_quantity"] {
        let scores = score_mappings(
            &reference,
            &mapping,
            Some(unmatched),
            &ReferenceExclusions::default(),
            &mut CommandCache::new(),
            &mut |args| panic!("unexpected command {args:?} for quantity {unmatched}"),
        )
        .unwrap();
        assert!(scores.is_empty(), "expected no scores for {unmatched}");
    }
}

#[test]
fn test_score_plan_matches_commands_across_selected_quantities() {
    let (reference, mut mapping) = fixtures();
    let rows = mapping["mappings"].as_array_mut().unwrap();
    rows[0]["minus"] = json!({"cmd": ["level", "B"], "value": "energy"});
    rows.push(json!({
        "id": "other", "row": "test.derived_from_measurements", "class": "test",
        "basis": "model", "judge": true, "cmds": {"base": "level B", "next": "level C"},
        "expr": "next.energy - base.energy"
    }));
    let filter = ground_truth::selection("lifetime, derived_lifetime,lifetime").unwrap();
    let plan = ground_truth::ScorePlan::select(&reference, &mapping, &filter).unwrap();
    assert_eq!(plan.quantities().collect::<Vec<_>>(), ["lifetime", "derived_lifetime"]);
    let mut called = Vec::new();
    let scores = plan.score(&ReferenceExclusions::default(), &mut CommandCache::new(), &mut |args| {
        called.push(args.to_vec());
        Ok(json!({"tau":10, "energy":2, "uncertainty":{"tau_unc":0},"method":["stored_catalog"]}))
    }).unwrap();
    assert_eq!(scores.len(), 2);
    assert_eq!(called.len(), 3);
    assert_eq!(plan.commands(), called.into_iter().collect());
    for names in ["", ",Sr", "Sr, ", "c6,,lifetime"] {
        assert!(ground_truth::selection(names).is_err());
    }
}

#[test]
fn test_score_cache_rejects_different_build_arguments_and_damaged_entries() {
    let root = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("cache-contract-{}", std::process::id()));
    let cache = GroundTruthCache::for_binary(&root, b"first");
    let args = ["atom".to_owned(), "show".to_owned(), "88Sr".to_owned()];
    cache.save(&args, br#"{"x":1.2345678901234567}"#).unwrap();
    let fresh = GroundTruthCache::for_binary(&root, b"first");
    assert_eq!(fresh.read(&args), Some(json!({"x":1.2345678901234567})));
    assert!(GroundTruthCache::for_binary(&root, b"second").read(&args).is_none());
    assert!(fresh.read(&["atom show".into(), "88Sr".into()]).is_none());
    let path = std::fs::read_dir(&cache.0).unwrap().next().unwrap().unwrap().path();
    let mut bytes = std::fs::read(&path).unwrap();
    bytes[13] = b'9';
    std::fs::write(&path, bytes).unwrap();
    assert!(fresh.read(&args).is_none());
    std::fs::write(&path, b"bad").unwrap();
    assert!(fresh.read(&args).is_none());
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn test_open_failures_ratchet_checks_sign_flip_regression_and_zero_ref() {
    let make_score = |id: &str, reference: f64, calc: f64, status: Status| Score {
        id: id.into(),
        row: id.into(),
        class: "hyperfine_constant".into(),
        basis: "model".into(),
        quantity: "hyperfine_constant".into(),
        unit: Some("MHz".into()),
        judge: true,
        status,
        reference,
        s_ref: Some(0.01),
        calc: Some(calc),
        method: vec![],
        s_calc: None,
        pull: None,
        r: Some((calc - reference).abs() / 0.01),
        e1_source: None,
        message: None,
    };

    let mut expected = OpenFailures::default();
    expected.fail.insert(
        "row.nonzero".into(),
        FailBound { max_rel_err: Some(0.05), max_abs_err: None, expected_sign: -1 },
    );
    expected.fail.insert(
        "row.zero".into(),
        FailBound { max_rel_err: None, max_abs_err: Some(0.20), expected_sign: 1 },
    );

    // Within 10% margin and matching sign -> passes.
    let ok_scores = vec![
        make_score("row.nonzero", -100.0, -105.4, Status::Fail), // rel_err = 0.054 <= 0.055
        make_score("row.zero", 0.0, 0.21, Status::Fail),         // abs_err = 0.21 <= 0.22
    ];
    assert!(check_open_failures(&ok_scores, &expected, false).is_ok());

    // > 10% relative regression on non-zero reference -> fails.
    let regressed_rel = vec![
        make_score("row.nonzero", -100.0, -106.0, Status::Fail), // rel_err = 0.060 > 0.055
        make_score("row.zero", 0.0, 0.20, Status::Fail),
    ];
    let err = check_open_failures(&regressed_rel, &expected, false).unwrap_err();
    assert!(err.contains("fail regressed row.nonzero"), "{err}");

    // > 10% absolute regression on zero reference -> fails.
    let regressed_abs = vec![
        make_score("row.nonzero", -100.0, -104.0, Status::Fail),
        make_score("row.zero", 0.0, 0.25, Status::Fail), // abs_err = 0.25 > 0.22
    ];
    let err = check_open_failures(&regressed_abs, &expected, false).unwrap_err();
    assert!(err.contains("fail regressed row.zero"), "{err}");

    // Sign flip even with small magnitude -> fails.
    let flipped = vec![
        make_score("row.nonzero", -100.0, 100.0, Status::Fail),
        make_score("row.zero", 0.0, -0.10, Status::Fail),
    ];
    let err = check_open_failures(&flipped, &expected, false).unwrap_err();
    assert!(err.contains("fail sign_flip row.nonzero"), "{err}");
    assert!(err.contains("fail sign_flip row.zero"), "{err}");

    // Previously failing row that now passes -> reported as `gone` so open_failures.json is tightened.
    let fixed = vec![
        make_score("row.nonzero", -100.0, -100.0, Status::Pass),
        make_score("row.zero", 0.0, 0.20, Status::Fail),
    ];
    let err = check_open_failures(&fixed, &expected, false).unwrap_err();
    assert!(err.contains("fail gone row.nonzero"), "{err}");

    // High-precision optical clock reference (e.g. 1e-16 relative error bound): the 10% ratchet
    // must hold without being masked by an additive floor.
    let mut clock_expected = OpenFailures::default();
    clock_expected.fail.insert(
        "row.clock".into(),
        FailBound { max_rel_err: Some(6.0e-16), max_abs_err: None, expected_sign: 1 },
    );
    let clock_ok = vec![make_score("row.clock", 4.11e14, 4.11e14 * (1.0 + 6.4e-16), Status::Fail)];
    assert!(check_open_failures(&clock_ok, &clock_expected, false).is_ok());
    let clock_regressed =
        vec![make_score("row.clock", 4.11e14, 4.11e14 * (1.0 + 1.0e-15), Status::Fail)];
    let err = check_open_failures(&clock_regressed, &clock_expected, false).unwrap_err();
    assert!(err.contains("fail regressed row.clock"), "{err}");
}

#[test]
fn test_ground_truth_snapshots_and_open_failures_freshness() {
    use std::collections::{BTreeMap, BTreeSet};
    use std::fs;
    use std::path::Path;

    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let gt_dir = root.join("benchmarks/ground_truth");

    // 1. Registered method tags from benchmarks/methods.json (deleted methods like `dcb_hyperfine`
    //    must not remain in any committed snapshot).
    let methods_doc: Value = serde_json::from_slice(
        &fs::read(root.join("benchmarks/methods.json")).expect("read benchmarks/methods.json"),
    )
    .expect("parse benchmarks/methods.json");
    let valid_methods: BTreeSet<String> =
        methods_doc.as_object().expect("methods object").keys().cloned().collect();
    assert!(!valid_methods.is_empty());

    // 2. Ratcheted open_failures.json parses against OpenFailures schema and contains valid bounds.
    let open_failures: BTreeMap<String, OpenFailures> = serde_json::from_slice(
        &fs::read(gt_dir.join("open_failures.json")).expect("read open_failures.json"),
    )
    .expect("benchmarks/ground_truth/open_failures.json must match ratcheted schema");
    assert_eq!(open_failures.len(), 18, "expected all 18 mapped ground-truth elements");

    // 3. Every committed *.scores.json snapshot has valid schema, non-empty registered method tags
    //    on every numeric calculation, and contains every tracked open_failures ID.
    let mut snapshot_count = 0usize;
    for entry in fs::read_dir(&gt_dir).expect("list benchmarks/ground_truth") {
        let path = entry.expect("dir entry").path();
        let Some(fname) = path.file_name().and_then(|s| s.to_str()) else { continue };
        let Some(element) = fname.strip_suffix(".scores.json") else { continue };
        snapshot_count += 1;

        let doc: Value = serde_json::from_slice(&fs::read(&path).expect("read snapshot"))
            .unwrap_or_else(|e| panic!("invalid JSON in {fname}: {e}"));
        let rows =
            doc["scores"].as_array().unwrap_or_else(|| panic!("{fname}: missing scores array"));
        let mut seen_ids = BTreeSet::new();
        for row in rows {
            let id = row["id"].as_str().unwrap_or_else(|| panic!("{fname}: row missing id"));
            seen_ids.insert(id.to_owned());
            let methods = row["method"].as_array();
            if row["calc"].as_f64().is_some() {
                let m = methods
                    .unwrap_or_else(|| panic!("{fname} {id}: numeric calc missing method array"));
                assert!(!m.is_empty(), "{fname} {id}: numeric calc has empty method list");
            }
            if let Some(m) = methods {
                for tag in m {
                    let tag = tag
                        .as_str()
                        .unwrap_or_else(|| panic!("{fname} {id}: non-string method tag {tag}"));
                    assert!(
                        valid_methods.contains(tag),
                        "{fname} {id}: stale/unregistered method tag `{tag}`"
                    );
                }
            }
        }
        if let Some(expected) = open_failures.get(element) {
            for (id, bound) in &expected.fail {
                assert!(
                    seen_ids.contains(id),
                    "{element}: open_failures fail `{id}` absent from {fname}"
                );
                assert!(
                    bound.max_rel_err.is_some() || bound.max_abs_err.is_some(),
                    "{element} {id}: FailBound must record max_rel_err or max_abs_err"
                );
            }
            for id in &expected.no_answer {
                assert!(
                    seen_ids.contains(id),
                    "{element}: open_failures no_answer `{id}` absent from {fname}"
                );
            }
        }
    }
    assert_eq!(snapshot_count, 18, "expected 18 *.scores.json snapshots");
}
