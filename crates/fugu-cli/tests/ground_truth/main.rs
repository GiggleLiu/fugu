//! Compare mapped fugu outputs with the frozen reference data.

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fmt::Write as _;
use std::fs;
use std::io;
use std::io::Write as _;
use std::path::{Path, PathBuf};

#[path = "../support/ab_initio.rs"]
mod ab_initio;

#[path = "mod.rs"]
pub mod ground_truth;

#[path = "../support/ground_truth_io.rs"]
mod ground_truth_io;

use ground_truth_io::GroundTruthCache;
use std::time::{Duration, Instant};

use ground_truth::{
    check_open_failures, render_scorecard, render_snapshot, selection, CommandCache, OpenFailures,
    ReferenceExclusions, ScorePlan, Status,
};
use serde::Deserialize;
use serde_json::Value;

#[derive(Deserialize)]
struct KnownDisagreements {
    cannot_judge: BTreeMap<String, String>,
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

const CANARY_ROWS: &[(&str, &[&str])] = &[
    ("K", &["k39.level_energy.14p1_2.lorenzen1983", "k.polarizability.4s.gregoire2015.au"]),
    (
        "Rb",
        &[
            "rb87.tuneout_wavelength.5s1_2f2.leonard2015",
            "rb.stark_polarizability.10s1_2.alpha0.fredriksson1977",
        ],
    ),
    ("Sr", &["sr87.level_energy.5s30s_3s1_f11_2.ding2018", "level.13_3S1"]),
    (
        "Yb",
        &[
            "yb174.stark_polarizability.6s31s_3s1.mj0.peper2025",
            "yb174.level_energy.6s20p_1p1.aymar1984",
        ],
    ),
    (
        "Ca+",
        &[
            "ca40+.reduced_e1.4s_2s1_2-4p_2p1_2.hettrich2015",
            "ca40+.reduced_e2.4s_2s1_2-3d_2d5_2.shao2017",
        ],
    ),
    (
        "H",
        &[
            "h1.transition_frequency.1s_1_2-2s_1_2.parthey2011",
            "h1.hyperfine_splitting.1s_1_2.ramsey1993",
        ],
    ),
];

#[derive(Deserialize)]
struct SnapshotDoc {
    scores: Vec<SnapshotRow>,
}

#[derive(Deserialize)]
struct SnapshotRow {
    id: String,
    status: String,
    calc: Option<f64>,
    #[serde(default)]
    method: Vec<String>,
}

fn status_name(status: Status) -> &'static str {
    match status {
        Status::Pass => "pass",
        Status::Fail => "fail",
        Status::NoAnswer => "no_answer",
        Status::Info => "info",
    }
}

/// Live 12-row ground-truth canary across K, Rb, Sr, Yb, Ca+, and H verifying that the current
/// `fugu` binary matches the committed `benchmarks/ground_truth/*.scores.json` snapshots.
#[test]
#[ignore = "run with make ground-truth-canary"]
fn test_ground_truth_canary() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../benchmarks/ground_truth");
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

    let mut outputs = CommandCache::new();
    // Always execute fresh CLI calls (never reuse persisted stdout from score-v1).
    let mut runner = Runner::new(false).unwrap();
    let empty_filter = BTreeSet::new();

    for &(element, row_ids) in CANARY_ROWS {
        let reference = read_json(&dir.join(format!("{element}.json"))).unwrap();
        let mut mapping = read_json(&dir.join(format!("{element}.fugu.json"))).unwrap();
        let wanted: BTreeSet<&str> = row_ids.iter().copied().collect();

        let mappings = mapping
            .get_mut("mappings")
            .and_then(Value::as_array_mut)
            .unwrap_or_else(|| panic!("{element}.fugu.json missing mappings array"));
        mappings.retain(|entry| {
            entry.get("id").and_then(Value::as_str).is_some_and(|id| wanted.contains(id))
        });
        assert_eq!(
            mappings.len(),
            wanted.len(),
            "{element}: missing one or more canary row IDs in {element}.fugu.json"
        );

        let snapshot: SnapshotDoc =
            serde_json::from_value(read_json(&dir.join(format!("{element}.scores.json"))).unwrap())
                .unwrap_or_else(|e| panic!("invalid {element}.scores.json: {e}"));
        let snap_by_id: BTreeMap<&str, &SnapshotRow> =
            snapshot.scores.iter().map(|r| (r.id.as_str(), r)).collect();

        let plan = ScorePlan::select(&reference, &mapping, &empty_filter)
            .unwrap_or_else(|e| panic!("{element}: ScorePlan::select failed: {e}"));
        let scores = plan
            .score(&exclusions, &mut outputs, &mut |args| runner.run(args))
            .unwrap_or_else(|e| panic!("{element}: scoring failed: {e}"));

        assert_eq!(scores.len(), wanted.len(), "{element}: unexpected scored row count");
        for score in scores {
            let live_calc = score.calc.filter(|v| v.is_finite()).unwrap_or_else(|| {
                panic!(
                    "{element} {}: live canary produced no finite calc ({:?})",
                    score.id, score.message
                )
            });
            let live_methods: Vec<String> =
                score.method.iter().map(|m| m.id().to_owned()).collect();
            let snap = snap_by_id.get(score.id.as_str()).unwrap_or_else(|| {
                panic!("{element}: canary row {} missing from {element}.scores.json", score.id)
            });
            assert_eq!(
                status_name(score.status),
                snap.status,
                "{element} {}: live status '{}' differs from committed snapshot '{}'",
                score.id,
                status_name(score.status),
                snap.status
            );
            assert_eq!(
                live_methods, snap.method,
                "{element} {}: live methods {:?} differ from committed snapshot {:?}",
                score.id, live_methods, snap.method
            );
            let snap_calc = snap
                .calc
                .unwrap_or_else(|| panic!("{element} {}: snapshot calc is null", score.id));
            let denom = snap_calc.abs().max(1.0e-12);
            let rel_diff = (live_calc - snap_calc).abs() / denom;
            assert!(
                rel_diff < 1.0e-4,
                "{element} {}: live calc {live_calc} drifted from committed snapshot {snap_calc} (rel_diff {rel_diff:.2e})",
                score.id
            );
        }
    }
    runner.report();
}

fn reference_exclusions(dir: &Path) -> ReferenceExclusions {
    let disagreements: KnownDisagreements = serde_json::from_value(
        read_json(&dir.join("known_disagreements.json")).unwrap_or_else(|err| panic!("{err}")),
    )
    .expect("invalid known_disagreements.json");
    ReferenceExclusions {
        disputed: disagreements.cannot_judge,
        partial_uncertainty: serde_json::from_value(
            read_json(&dir.join("partial_uncertainty.json")).unwrap_or_else(|err| panic!("{err}")),
        )
        .expect("invalid partial_uncertainty.json"),
    }
}

#[test]
#[ignore = "run with make score-ab-initio ELEMENT=Li"]
fn test_ab_initio_score() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let dir = root.join("benchmarks/ground_truth");
    let baseline = dir.join("ab_initio");
    let mut out = root.join("target/ab-initio");
    let manifest: BTreeMap<String, ab_initio::Targets> =
        serde_json::from_value(read_json(&baseline.join("observables.json")).unwrap()).unwrap();
    let elements = env::var("ELEMENT").ok();
    let elements = elements.as_deref().map(selection).transpose().unwrap().unwrap_or_default();
    let quantities = env::var("QUANTITY").ok();
    let quantities = quantities.as_deref().map(selection).transpose().unwrap().unwrap_or_default();
    let l_max_override = env::var("L_MAX").ok().map(|n| n.parse::<usize>().unwrap());
    let n_virt_override = env::var("N_VIRT").ok().map(|n| n.parse::<usize>().unwrap());
    let exploratory_override = l_max_override.is_some() || n_virt_override.is_some();
    if let (Some(l_max), Some(n_virt)) = (l_max_override, n_virt_override) {
        assert!(
            l_max >= 2 && n_virt >= 1,
            "ab initio benchmark requires l_max >= 2 and n_virt >= 1"
        );
        out.push(format!("l{l_max}-nv{n_virt}"));
    } else if exploratory_override {
        out.push(format!(
            "l{}-nv{}",
            l_max_override.unwrap_or(ab_initio::DEFAULT_EA_L_MAX),
            n_virt_override.unwrap_or(ab_initio::DEFAULT_EA_N_VIRT)
        ));
    }
    if !quantities.is_empty() {
        out.push("partial");
    }
    let preview = env::var_os("FUGU_SCORE_PLAN").is_some();
    let exclusions = reference_exclusions(&dir);
    let mut plans = BTreeMap::new();
    let mut found = BTreeSet::new();
    for name in &elements {
        assert!(manifest.contains_key(*name), "no ab initio targets for {name}");
    }
    for (element, targets) in manifest {
        if !elements.is_empty() && !elements.contains(element.as_str()) {
            continue;
        }
        let (def_l, def_nv) = match targets.solver {
            ab_initio::SolverKind::Ea | ab_initio::SolverKind::Hydrogen => {
                (ab_initio::DEFAULT_EA_L_MAX, ab_initio::DEFAULT_EA_N_VIRT)
            }
            ab_initio::SolverKind::Dea => {
                (ab_initio::DEFAULT_DEA_L_MAX, ab_initio::DEFAULT_DEA_N_VIRT)
            }
        };
        let l_max = l_max_override.unwrap_or(def_l);
        let n_virt = n_virt_override.unwrap_or(def_nv);
        assert!(
            l_max >= 2 && n_virt >= 1,
            "ab initio benchmark requires l_max >= 2 and n_virt >= 1"
        );
        let exploratory = (l_max, n_virt) != (def_l, def_nv);
        let reference = read_json(&dir.join(format!("{element}.json"))).unwrap();
        let plan = targets.plan(&reference, &quantities, l_max, n_virt).unwrap();
        found.extend(plan.quantities().map(str::to_owned));
        if let Some(args) = plan.commands().first() {
            let n_cmds = plan.commands().len();
            eprintln!(
                "{element} ({:?}): {} rows, {n_cmds} cmd(s), e.g. fugu --json {}",
                targets.solver,
                plan.quantities().count(),
                args.join(" ")
            );
            plans.insert(element, (plan, exploratory));
        }
    }
    for q in &quantities {
        assert!(found.contains(*q), "no selected ab initio measurement for {q}");
    }
    assert!(!plans.is_empty(), "empty ab initio selection");
    if preview {
        return;
    }
    fs::create_dir_all(&out).unwrap();
    let mut runner = Runner::new(true).unwrap();
    let mut cache = CommandCache::new();
    let mut errors = Vec::new();
    for (element, (plan, exploratory)) in plans {
        let scores = plan
            .score(&exclusions, &mut cache, &mut |args| {
                if runner.reuse || args.first().map(String::as_str) != Some("dcb") {
                    runner.run(args)
                } else {
                    let mut args = args.to_vec();
                    args.push("--no-cache".into());
                    runner.run(&args)
                }
            })
            .unwrap();
        for s in &scores {
            assert!(
                s.calc.is_some()
                    && !s.method.is_empty()
                    && s.e1_source.as_deref() != Some("stored_literature")
                    && s.method.iter().all(|&m| ab_initio::is_pure_ab_initio_method(m)),
                "{}: missing or non-ab-initio result {:?} e1_source={:?} {:?}",
                s.id,
                s.method,
                s.e1_source,
                s.message
            );
        }
        let path = format!("{element}.scores.json");
        let snapshot = render_snapshot(&element, &scores);
        fs::write(out.join(&path), &snapshot).unwrap();
        let passed = scores.iter().filter(|s| s.status == Status::Pass).count();
        let judged = scores.iter().filter(|s| s.judge).count();
        eprintln!(
            "{element}: {passed}/{judged} within 3 sigma, {} informational",
            scores.len() - judged
        );
        let Ok(previous) = read_json(&baseline.join(&path)) else {
            errors.push(format!("missing baseline for {element}"));
            continue;
        };
        let old: BTreeMap<_, _> = previous["scores"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| (row["id"].as_str().unwrap(), row))
            .collect();
        if quantities.is_empty() && old.len() != scores.len() {
            errors.push(format!("{element}: baseline coverage changed"));
        }
        let mut improved = 0;
        for score in &scores {
            let Some(row) = old.get(score.id.as_str()) else {
                errors.push(format!("{}: missing baseline row", score.id));
                continue;
            };
            if !exploratory && (row["basis"] != score.basis || row["judge"] != score.judge) {
                errors.push(format!("{}: changed solver input or eligibility", score.id));
            }
            let before = row["calc"].as_f64().unwrap();
            let after = score.calc.unwrap();
            improved +=
                usize::from((after - score.reference).abs() < (before - score.reference).abs());
            if !exploratory
                && score.judge
                && ab_initio::regression(before, after, score.reference, score.s_ref)
            {
                errors.push(format!(
                    "{}: {} -> {}, reference {}",
                    score.id, before, after, score.reference
                ));
            }
        }
        if exploratory {
            eprintln!(
                "{element}: exploratory basis, {improved}/{} closer to experiment",
                scores.len()
            );
        }
    }
    runner.report();
    assert!(errors.is_empty(), "{}", errors.join("\n"));
}

fn check_database(element_filter: Option<String>, quantity: Option<&str>) {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../benchmarks/ground_truth");
    let expected: BTreeMap<String, OpenFailures> = serde_json::from_value(
        read_json(&dir.join("open_failures.json")).unwrap_or_else(|err| panic!("{err}")),
    )
    .expect("invalid open_failures.json");
    let exclusions = reference_exclusions(&dir);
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
