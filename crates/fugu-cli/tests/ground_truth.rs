//! Compare mapped fugu outputs with the frozen reference data.

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fmt::Write as _;
use std::fs;
use std::io;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;

#[path = "ground_truth/mod.rs"]
mod ground_truth;

use ground_truth::{
    lookup, render_scorecard, render_snapshot, CommandCache, ReferenceExclusions, Score, Status,
};
use serde::Deserialize;
use serde_json::{json, Value};

#[derive(Default, Deserialize)]
struct OpenFailures {
    fail: BTreeSet<String>,
    no_answer: BTreeSet<String>,
}

#[derive(Deserialize)]
struct KnownDisagreements {
    cannot_judge: BTreeMap<String, String>,
}

fn check_open_failures(scores: &[Score], expected: &OpenFailures) -> Result<(), String> {
    let by_id: BTreeMap<_, _> = scores.iter().map(|score| (score.id.as_str(), score)).collect();
    let mut differences = String::new();
    for (label, status, expected) in [
        ("fail", Status::Fail, &expected.fail),
        ("no_answer", Status::NoAnswer, &expected.no_answer),
    ] {
        let expected: BTreeSet<_> = expected.iter().map(String::as_str).collect();
        let actual: BTreeSet<_> =
            by_id.iter().filter(|(_, score)| score.status == status).map(|(&id, _)| id).collect();
        for (change, ids) in
            [("new", actual.difference(&expected)), ("gone", expected.difference(&actual))]
        {
            for &id in ids {
                write!(differences, "{label} {change} {id}").unwrap();
                if let Some(score) = by_id.get(id) {
                    let calc = score.calc.map_or_else(|| "none".into(), |calc| calc.to_string());
                    let r = score.r.map_or_else(|| "none".into(), |r| r.to_string());
                    write!(differences, " (ref {}, fugu {calc}, r {r})", score.reference).unwrap();
                    if let Some(message) = &score.message {
                        write!(differences, " {message}").unwrap();
                    }
                } else {
                    write!(differences, " (mapping absent, r none)").unwrap();
                }
                differences.push('\n');
            }
        }
    }
    if differences.is_empty() {
        return Ok(());
    }
    Err(differences)
}

struct GroundTruthCache(PathBuf);

impl GroundTruthCache {
    fn create() -> io::Result<Self> {
        let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join("ground-truth-cache");
        fs::create_dir_all(&path)?;
        Ok(Self(path))
    }

    fn command(&self) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_fugu"));
        command.arg("--json").env("FUGU_CACHE_DIR", &self.0);
        command
    }

    fn run_fugu(&self, args: &[String]) -> Result<Value, String> {
        let output = self
            .command()
            .args(args)
            .output()
            .unwrap_or_else(|err| panic!("could not execute fugu --json {args:?}: {err}"));
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(stderr.lines().next().map_or_else(
                || format!("fugu exited with {} and no stderr", output.status),
                str::to_owned,
            ));
        }
        Ok(serde_json::from_slice(&output.stdout)
            .unwrap_or_else(|err| panic!("invalid JSON from fugu --json {args:?}: {err}")))
    }
}

fn read_json(path: &Path) -> Result<Value, String> {
    let bytes =
        fs::read(path).map_err(|err| format!("could not read {}: {err}", path.display()))?;
    serde_json::from_slice(&bytes)
        .map_err(|err| format!("could not parse {}: {err}", path.display()))
}

fn read_comparisons(path: &Path) -> Option<Value> {
    match fs::read(path) {
        Ok(bytes) => match serde_json::from_slice(&bytes) {
            Ok(doc) => Some(doc),
            Err(err) => {
                eprintln!("could not parse {}: {err}", path.display());
                None
            }
        },
        Err(err) if err.kind() == io::ErrorKind::NotFound => None,
        Err(err) => {
            eprintln!("could not read {}: {err}", path.display());
            None
        }
    }
}

fn score_element(
    dir: &Path,
    element: &str,
    out: Option<&Path>,
    exclusions: &ReferenceExclusions,
    outputs: &mut CommandCache,
) -> Result<Vec<Score>, String> {
    let reference = read_json(&dir.join(format!("{element}.json")))?;
    let mapping = read_json(&dir.join(format!("{element}.fugu.json")))?;
    ground_truth::check_accounting(&reference, &mapping, exclusions)?;
    let cache = GroundTruthCache::create()
        .map_err(|err| format!("could not create the ground-truth cache: {err}"))?;
    let scores = ground_truth::score_all(&reference, &mapping, exclusions, outputs, &mut |args| {
        cache.run_fugu(args)
    })?;
    if let Some(out) = out {
        let comparisons = read_comparisons(&dir.join(format!("{element}.compare.json")));
        for (extension, contents) in [
            ("scorecard.md", render_scorecard(&reference, &mapping, &scores, comparisons.as_ref())),
            ("scores.json", render_snapshot(element, &scores)),
        ] {
            let path = out.join(format!("{element}.{extension}"));
            fs::write(&path, contents)
                .map_err(|err| format!("could not write {}: {err}", path.display()))?;
        }
    }
    Ok(scores)
}

#[test]
fn ground_truth_failing_sets_match_open_failures() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../benchmarks/ground_truth");
    let expected: BTreeMap<String, OpenFailures> = serde_json::from_value(
        read_json(&dir.join("open_failures.json")).unwrap_or_else(|err| panic!("{err}")),
    )
    .expect("invalid open_failures.json");
    let disagreements: KnownDisagreements = serde_json::from_value(
        read_json(&dir.join("known_disagreements.json")).unwrap_or_else(|err| panic!("{err}")),
    )
    .expect("invalid known_disagreements.json");
    let exclusions = ReferenceExclusions {
        disputed: disagreements.cannot_judge,
        partial_uncertainty: serde_json::from_value(
            read_json(&dir.join("partial_uncertainty.json")).unwrap_or_else(|err| panic!("{err}")),
        )
        .expect("invalid partial_uncertainty.json"),
    };
    let mut databases = BTreeSet::new();
    let mut mappings = BTreeSet::new();
    for entry in fs::read_dir(&dir).expect("could not list ground-truth files") {
        let name = entry.expect("could not read ground-truth directory entry").file_name();
        let Some(name) = name.to_str() else { continue };
        if let Some(element) = name.strip_suffix(".fugu.json") {
            mappings.insert(element.to_owned());
        } else if let Some(element) = name.strip_suffix(".json") {
            let symbol = element.strip_suffix('+').unwrap_or(element);
            if matches!(symbol.as_bytes(), [b'A'..=b'Z'] | [b'A'..=b'Z', b'a'..=b'z']) {
                databases.insert(element.to_owned());
            }
        }
    }
    for element in databases.difference(&mappings) {
        writeln!(io::stdout().lock(), "{element}: not scored (no mapping file)").unwrap();
    }
    if let Ok(element) = env::var("FUGU_GROUND_TRUTH_ELEMENT") {
        assert!(mappings.contains(&element), "no ground-truth mapping for {element}");
        mappings.retain(|mapped| mapped == &element);
    }

    let out = env::var_os("FUGU_GROUND_TRUTH_OUT").map(PathBuf::from);
    if let Some(out) = &out {
        fs::create_dir_all(out)
            .unwrap_or_else(|err| panic!("could not create {}: {err}", out.display()));
    }
    let empty = OpenFailures::default();
    let mut differences = String::new();
    let mut outputs = CommandCache::new();
    for element in mappings {
        let result = score_element(&dir, &element, out.as_deref(), &exclusions, &mut outputs)
            .and_then(|scores| {
                check_open_failures(&scores, expected.get(&element).unwrap_or(&empty))
            });
        if let Err(err) = result {
            writeln!(differences, "{element}:\n{}", err.trim_end()).unwrap();
        }
    }
    assert!(
        differences.is_empty(),
        "Ground-truth checks failed.\n{differences}\
         Remove an id by hand when a fix makes it pass. Add an id only with a reviewer's agreement."
    );
}

fn fixtures() -> (Value, Value) {
    (
        serde_json::from_str(include_str!("fixtures/ground_truth/reference.json")).unwrap(),
        serde_json::from_str(include_str!("fixtures/ground_truth/mapping.json")).unwrap(),
    )
}

fn score_all(
    reference: &Value,
    mapping: &Value,
    run: &mut dyn FnMut(&[String]) -> Result<Value, String>,
) -> Result<Vec<Score>, String> {
    ground_truth::score_all(
        reference,
        mapping,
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
fn e1_scoring_stored_literature_is_information_only() {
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
fn e1_scoring_judges_yb_frequency_and_excludes_the_stored_dipole() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../benchmarks/ground_truth");
    let reference = read_json(&dir.join("Yb.json")).unwrap();
    let mut mapping = read_json(&dir.join("Yb.fugu.json")).unwrap();
    let frequency = "yb174.transition_frequency.6s2_1s0-6s6p_1p1.nizamani2010.kleinert2016";
    let catalog_input = "yb174.transition_frequency.6s2_1s0-6s6p_1p1.kleinert2016";
    let dipole = "yb.reduced_e1.6s2_1s0-6s6p_1p1.baumann1966.porsev1999";
    mapping["mappings"]
        .as_array_mut()
        .unwrap()
        .retain(|row| row["id"] == frequency || row["id"] == catalog_input || row["id"] == dipole);
    let cache = GroundTruthCache::create().unwrap();
    let mut calls = 0;
    let scores = score_all(&reference, &mapping, &mut |args| {
        calls += 1;
        cache.run_fugu(args)
    })
    .unwrap();
    assert_eq!(calls, 1);
    let score = |id| scores.iter().find(|row| row.id == id).unwrap();
    assert!(score(frequency).judge);
    assert_eq!(score(frequency).status, Status::Pass);
    assert_eq!(score(frequency).message, None);
    assert!(!score(catalog_input).judge);
    assert_eq!(score(catalog_input).status, Status::Info);
    assert!(!score(dipole).judge);
    assert_eq!(score(dipole).status, Status::Info);
    assert_eq!(score(dipole).message.as_deref(), Some("fugu returns a stored literature value"));
}

#[test]
fn catalog_ritz_upper_range_survives_atom_show() {
    let atom = GroundTruthCache::create()
        .unwrap()
        .run_fugu(&["atom".into(), "show".into(), "87Rb".into()])
        .unwrap();
    let series = &atom["quantum_defects"]["series_meta"]["S1/2"];
    assert_eq!(series["n_min"], 19);
    assert_eq!(series["n_max"], 65);
}

#[test]
fn e1_scoring_matches_only_the_fields_read_by_the_value_expression() {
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
fn e1_scoring_accepts_an_explicitly_unavailable_uncertainty() {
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
fn e1_scoring_reuses_the_build_cache() {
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
fn distance_requires_a_value_and_positive_reference_sigma() {
    use ground_truth::distance;

    assert_eq!(distance(Some(6.0), 10.0, Some(2.0)), Some(2.0));
    assert_eq!(distance(Some(14.0), 10.0, Some(2.0)), Some(2.0));
    assert_eq!(distance(None, 10.0, Some(2.0)), None);
    assert_eq!(distance(Some(14.0), 10.0, None), None);
    assert_eq!(distance(Some(14.0), 10.0, Some(0.0)), None);
}

#[test]
fn distance_rule_passes_at_three_and_fails_above() {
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
fn scale_applies_to_value_and_sigma() {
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
fn abs_minus_and_divide_by() {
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
fn null_value_or_failed_command_is_no_answer() {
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
fn filter_without_match_is_no_answer() {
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
fn arithmetic_expressions_use_precedence_and_keep_operators_inside_filters() {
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
fn expression_errors_include_the_reason() {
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
fn an_expression_mapping_reuses_outputs_and_reports_no_answer_reasons() {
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
fn missing_key_is_a_hard_error() {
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
fn a_value_without_calculated_sigma_is_judged() {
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
fn large_calculated_sigma_does_not_hide_a_failure() {
    let (_, mapping) = fixtures();
    let score = score_one(&mapping, json!({"tau": 60, "uncertainty": {"tau_unc": 1000}}));
    assert_eq!(score.s_calc, Some(1000.0));
    assert!(score.pull.unwrap().abs() < 1.0);
    assert_eq!(score.r, Some(50.0));
    assert_eq!(score.status, Status::Fail);
}

#[test]
fn null_or_zero_reference_sigma_is_informational() {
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
fn can_select_a_series_level_and_both_forster_channel_states() {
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
fn reciprocal_conversion_uses_the_wavelength_sigma_and_printed_frequency_offset() {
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
fn judge_false_never_fails() {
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
fn accounting_rejects_an_unaccounted_row() {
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
fn accounting_ignores_theory_defined_and_other_rows() {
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
fn mapping_to_unknown_row_is_a_hard_error() {
    let (reference, mut mapping) = fixtures();
    let mut run = |_: &[String]| panic!("invalid mapping should be rejected before the command");
    mapping["mappings"][0]["row"] = json!("unknown.ref");
    let error = score_all(&reference, &mapping, &mut run).unwrap_err();
    assert!(error.contains("test.calc") && error.contains("unknown.ref"), "{error}");
}

#[test]
fn judge_true_on_a_row_that_cannot_judge_is_a_hard_error() {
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
fn disputed_reference_can_neither_pass_nor_fail() {
    let (reference, mut mapping) = fixtures();
    let exclusions = ReferenceExclusions {
        disputed: BTreeMap::from([("test.ref".into(), "disputed with test.other".into())]),
        ..Default::default()
    };
    let error = ground_truth::score_all(
        &reference,
        &mapping,
        &exclusions,
        &mut CommandCache::new(),
        &mut |_| panic!("a disputed judge should be rejected before the command"),
    )
    .unwrap_err();
    assert!(error.contains("test.ref") && error.contains("cannot judge"), "{error}");

    mapping["mappings"][0]["judge"] = json!(false);
    for (calc, pull) in [(10, 0.0), (100, 90.0)] {
        let scores = ground_truth::score_all(
            &reference,
            &mapping,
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
fn accounting_covers_rows_that_can_judge_only() {
    let (reference, mut mapping) = fixtures();
    assert_eq!(check_accounting(&reference, &mapping), Ok(()));
    mapping["not_available"] = json!({});
    let error = check_accounting(&reference, &mapping).unwrap_err();
    assert_eq!(error, "unaccounted reference rows: test.derived_from_measurements");
}

#[test]
fn unreviewed_rows_are_accounted_and_counted() {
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
fn unreviewed_row_that_is_also_mapped_is_a_hard_error() {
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
fn a_single_unavailable_row_can_share_a_quantity_with_a_mapping() {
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
fn snapshot_is_sorted_stable_and_preserves_values() {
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
fn scorecard_is_deterministic() {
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
fn scorecard_shows_distance_without_calculated_sigma() {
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
fn scorecard_shows_counts_for_small_classes_and_shares_for_larger_classes() {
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
fn relative_miss_bands_include_the_stated_edges() {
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
fn scorecard_uses_absolute_miss_for_zero_isotope_shifts() {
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
fn comparison_cells_do_not_change_any_status_or_the_snapshot() {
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
fn scorecard_marks_comparison_values_with_notes() {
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
fn a_partial_reference_uncertainty_cannot_judge() {
    let (reference, mapping) = fixtures();
    let exclusions = ReferenceExclusions {
        partial_uncertainty: BTreeMap::from([("test.ref".into(), "only statistical".into())]),
        ..Default::default()
    };
    let scores = ground_truth::score_all(
        &reference,
        &mapping,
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
fn ground_truth_command_cache_reuses_outputs_between_elements() {
    let (reference, mapping) = fixtures();
    let mut cache = ground_truth::CommandCache::new();
    let mut calls = 0;
    for _ in 0..2 {
        let scores = ground_truth::score_all(
            &reference,
            &mapping,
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
fn scorer_requires_a_method_for_each_numeric_value() {
    let (reference, mapping) = fixtures();
    let error = ground_truth::score_all(
        &reference,
        &mapping,
        &ReferenceExclusions::default(),
        &mut CommandCache::new(),
        &mut |_| Ok(json!({"tau": 10, "uncertainty": {"tau_unc": 0}})),
    )
    .unwrap_err();
    assert!(error.contains("test.calc") && error.contains("method"), "{error}");
}

#[test]
fn scorer_collects_methods_from_filtered_fields_and_expression_operands() {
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
    let scores = ground_truth::score_all(
        &reference,
        &mapping,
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
