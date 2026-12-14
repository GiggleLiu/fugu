//! Fast live ground-truth canary executed in CI (`make check`).
//!
//! Runs representative rows across `K`, `Rb`, `Sr`, `Yb`, `Ca+`, and `H` against the live
//! `fugu --json` binary and compares them with the committed `benchmarks/ground_truth/*.scores.json`
//! snapshots so solver regressions and stale snapshots fail CI in seconds.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::ground_truth::{CommandCache, OpenFailures, ReferenceExclusions, ScorePlan, Status};
use serde::Deserialize;
use serde_json::Value;

const CANARY_ROWS: &[(&str, &[&str])] = &[
    ("K", &["k.tuneout_wavelength.4s.trubko2017", "k.polarizability.4s.gregoire2015.au"]),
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

#[derive(Deserialize)]
struct KnownDisagreements {
    cannot_judge: BTreeMap<String, String>,
}

fn read_json(path: &Path) -> Value {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
    serde_json::from_slice(&bytes)
        .unwrap_or_else(|e| panic!("invalid JSON in {}: {e}", path.display()))
}

fn status_name(status: Status) -> &'static str {
    match status {
        Status::Pass => "pass",
        Status::Fail => "fail",
        Status::NoAnswer => "no_answer",
        Status::Info => "info",
    }
}

#[test]
fn test_live_ground_truth_canary_matches_committed_snapshots() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../benchmarks/ground_truth");

    // Verify ratcheted open_failures.json parses cleanly under CI as well.
    let open_failures: BTreeMap<String, OpenFailures> =
        serde_json::from_value(read_json(&dir.join("open_failures.json")))
            .expect("benchmarks/ground_truth/open_failures.json must match ratcheted schema");
    assert!(!open_failures.is_empty(), "open_failures.json should list tracked elements");

    let disagreements: KnownDisagreements =
        serde_json::from_value(read_json(&dir.join("known_disagreements.json")))
            .expect("invalid known_disagreements.json");
    let exclusions = ReferenceExclusions {
        disputed: disagreements.cannot_judge,
        partial_uncertainty: serde_json::from_value(read_json(
            &dir.join("partial_uncertainty.json"),
        ))
        .expect("invalid partial_uncertainty.json"),
    };

    let mut cache = CommandCache::new();
    let cache_dir = std::env::var_os("FUGU_CACHE_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| Path::new(env!("CARGO_TARGET_TMPDIR")).join("cli-test-cache"));
    fs::create_dir_all(&cache_dir).expect("create canary cache dir");
    let empty_filter = BTreeSet::new();

    for &(element, row_ids) in CANARY_ROWS {
        let reference = read_json(&dir.join(format!("{element}.json")));
        let mut mapping = read_json(&dir.join(format!("{element}.fugu.json")));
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
            serde_json::from_value(read_json(&dir.join(format!("{element}.scores.json"))))
                .unwrap_or_else(|e| panic!("invalid {element}.scores.json: {e}"));
        let snap_by_id: BTreeMap<&str, &SnapshotRow> =
            snapshot.scores.iter().map(|r| (r.id.as_str(), r)).collect();

        let plan = ScorePlan::select(&reference, &mapping, &empty_filter)
            .unwrap_or_else(|e| panic!("{element}: ScorePlan::select failed: {e}"));
        let scores = plan
            .score(&exclusions, &mut cache, &mut |args| {
                let out = Command::new(env!("CARGO_BIN_EXE_fugu"))
                    .arg("--json")
                    .args(args)
                    .env("FUGU_CACHE_DIR", &cache_dir)
                    .output()
                    .unwrap_or_else(|e| panic!("failed to run fugu --json {args:?}: {e}"));
                if !out.status.success() {
                    let stderr = String::from_utf8_lossy(&out.stderr);
                    return Err(format!("fugu exited with {}: {stderr}", out.status));
                }
                serde_json::from_slice(&out.stdout)
                    .map_err(|e| format!("invalid JSON from fugu --json {args:?}: {e}"))
            })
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
            assert!(
                !live_methods.iter().any(|m| m == "dcb_hyperfine"),
                "{element} {}: obsolete method dcb_hyperfine appeared",
                score.id
            );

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
}
