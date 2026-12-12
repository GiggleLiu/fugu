//! Compare mapped fugu outputs with the frozen reference data.

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fmt::Write as _;
use std::fs;
use std::io;
use std::io::Write as _;
use std::path::{Path, PathBuf};

#[path = "mod.rs"]
pub mod ground_truth;

#[path = "../support/ground_truth_io.rs"]
mod ground_truth_io;

use ground_truth_io::GroundTruthCache;

use ground_truth::{
    render_scorecard, render_snapshot, CommandCache, ReferenceExclusions, Score, Status,
};
use serde::Deserialize;
use serde_json::Value;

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

fn run_fugu(cache: &GroundTruthCache, args: &[String]) -> Result<Value, String> {
    let output = cache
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
        run_fugu(&cache, args)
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
fn test_ground_truth_failing_sets_match_open_failures() {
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
