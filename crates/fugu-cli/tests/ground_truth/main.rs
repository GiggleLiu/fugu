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
use std::time::{Duration, Instant};

use ground_truth::{
    render_scorecard, render_snapshot, selection, CommandCache, ReferenceExclusions, Score,
    ScorePlan, Status,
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

fn check_open_failures(
    scores: &[Score],
    expected: &OpenFailures,
    partial: bool,
) -> Result<(), String> {
    let by_id: BTreeMap<_, _> = scores.iter().map(|score| (score.id.as_str(), score)).collect();
    let mut differences = String::new();
    for (label, status, expected) in [
        ("fail", Status::Fail, &expected.fail),
        ("no_answer", Status::NoAnswer, &expected.no_answer),
    ] {
        let expected: BTreeSet<_> = expected
            .iter()
            .map(String::as_str)
            .filter(|id| !partial || by_id.contains_key(id))
            .collect();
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

/// Only targeted development runs may reuse CLI stdout. Scores and reference
/// comparisons are always recomputed. Keep the exact JSON bytes to avoid rounding twice.
struct Runner {
    cache: GroundTruthCache,
    reuse: bool,
    hits: usize,
    timings: Vec<(Duration, Vec<String>)>,
}

impl Runner {
    fn new(partial: bool) -> io::Result<Self> {
        let cache = if partial {
            let binary = fs::read(env!("CARGO_BIN_EXE_fugu"))?;
            GroundTruthCache::for_binary(Path::new(env!("CARGO_TARGET_TMPDIR")), &binary)
        } else {
            GroundTruthCache::create()?
        };
        let reuse = partial && std::env::var_os("FUGU_SCORE_FRESH").is_none();
        Ok(Self { cache, reuse, hits: 0, timings: Vec::new() })
    }

    fn run(&mut self, args: &[String]) -> Result<Value, String> {
        let cache = &self.cache;
        if self.reuse {
            if let Some(value) = cache.read(args) {
                self.hits += 1;
                return Ok(value);
            }
        }
        let start = Instant::now();
        let output = cache
            .command()
            .args(args)
            .output()
            .unwrap_or_else(|err| panic!("could not execute fugu --json {args:?}: {err}"));
        self.timings.push((start.elapsed(), args.to_vec()));
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(stderr.lines().next().map_or_else(
                || format!("fugu exited with {} and no stderr", output.status),
                str::to_owned,
            ));
        }
        let value: Value = serde_json::from_slice(&output.stdout)
            .unwrap_or_else(|err| panic!("invalid JSON from fugu --json {args:?}: {err}"));
        if self.reuse && value.get("ok") != Some(&Value::Bool(false)) {
            if let Err(err) = cache.save(args, &output.stdout) {
                eprintln!("could not cache {args:?}: {err}");
            }
        }
        Ok(value)
    }

    fn report(&mut self) {
        eprintln!("Commands executed: {}, reused: {}", self.timings.len(), self.hits);
        self.timings.sort_by_key(|(elapsed, _)| std::cmp::Reverse(*elapsed));
        for (elapsed, args) in self.timings.iter().take(5) {
            eprintln!("{:.3}s  fugu --json {}", elapsed.as_secs_f64(), args.join(" "));
        }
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

#[test]
fn test_ground_truth_failing_sets_match_open_failures() {
    check_database(env::var("FUGU_GROUND_TRUTH_ELEMENT").ok(), None);
}

#[test]
#[ignore = "run with make score QUANTITY=c6 ELEMENT=Sr"]
fn test_ground_truth_quantity() {
    let quantity = env::var("QUANTITY").expect("specify a reference quantity");
    assert!(!quantity.trim().is_empty(), "specify a reference quantity");
    check_database(env::var("ELEMENT").ok(), Some(&quantity));
}

fn check_database(element_filter: Option<String>, quantity: Option<&str>) {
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
    if let Some(elements) = element_filter.as_deref() {
        let selected = selection(elements).unwrap();
        for name in &selected {
            assert!(mappings.contains(*name), "no ground-truth mapping for {name}");
        }
        mappings.retain(|mapped| selected.contains(mapped.as_str()));
    }

    let out = env::var_os("FUGU_GROUND_TRUTH_OUT").map(PathBuf::from);
    let partial = quantity.is_some();
    assert!(!partial || out.is_none(), "partial scores cannot replace full snapshots");
    let filter = quantity.map(selection).transpose().unwrap().unwrap_or_default();
    let mut plans = Vec::new();
    for element in mappings {
        let reference = read_json(&dir.join(format!("{element}.json"))).unwrap();
        let mapping = read_json(&dir.join(format!("{element}.fugu.json"))).unwrap();
        ground_truth::check_accounting(&reference, &mapping, &exclusions)
            .unwrap_or_else(|err| panic!("{element}: {err}"));
        let plan = ScorePlan::select(&reference, &mapping, &filter).unwrap();
        if partial && plan.quantities().next().is_none() {
            assert!(element_filter.is_none(), "no matching rows for {element}");
            continue;
        }
        plans.push((element, reference, mapping, plan));
    }
    if partial {
        let mut commands = BTreeSet::new();
        let mut found = BTreeSet::new();
        let mut count = 0;
        for (element, _, _, plan) in &plans {
            let calls = plan.commands();
            let rows = plan.quantities().count();
            println!("{element} rows: {rows}, commands: {}", calls.len());
            count += rows;
            commands.extend(calls);
            found.extend(plan.quantities());
        }
        if let Some(missing) = filter.difference(&found).next() {
            panic!("no mapped rows for quantity {missing:?}");
        }
        println!("Selected {count} mapped rows, {} unique commands", commands.len());
        if env::var_os("FUGU_SCORE_PLAN").is_some() {
            for args in commands {
                println!("fugu --json {}", args.join(" "));
            }
            return;
        }
    }
    if let Some(out) = &out {
        fs::create_dir_all(out)
            .unwrap_or_else(|err| panic!("could not create {}: {err}", out.display()));
    }
    let empty = OpenFailures::default();
    let mut differences = String::new();
    let mut outputs = CommandCache::new();
    let mut runner = Runner::new(partial).unwrap();
    for (element, reference, mapping, plan) in plans {
        let result = plan.score(&exclusions, &mut outputs, &mut |args| runner.run(args)).and_then(
            |scores| {
                if partial {
                    print!("{}", render_snapshot(&element, &scores));
                }
                if let Some(out) = &out {
                    let comparisons =
                        read_comparisons(&dir.join(format!("{element}.compare.json")));
                    for (extension, contents) in [
                        (
                            "scorecard.md",
                            render_scorecard(&reference, &mapping, &scores, comparisons.as_ref()),
                        ),
                        ("scores.json", render_snapshot(&element, &scores)),
                    ] {
                        let path = out.join(format!("{element}.{extension}"));
                        fs::write(&path, contents)
                            .map_err(|err| format!("could not write {}: {err}", path.display()))?;
                    }
                }
                check_open_failures(&scores, expected.get(&element).unwrap_or(&empty), partial)
            },
        );
        if let Err(err) = result {
            writeln!(differences, "{element}:\n{}", err.trim_end()).unwrap();
        }
    }
    if partial {
        runner.report();
    }
    assert!(
        differences.is_empty(),
        "Ground-truth checks failed.\n{differences}\
         Remove an id by hand when a fix makes it pass. Add an id only with a reviewer's agreement."
    );
}
