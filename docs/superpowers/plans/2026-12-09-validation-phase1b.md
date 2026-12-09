# Ground-truth regression report and comparison targets implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Score fugu against the frozen ground-truth database for Sr, Rb, Cs and Yb, report what moved since the last accepted run, and record ARC and PairInteraction values next to each score.

**Architecture:** The database files `benchmarks/ground_truth/<El>.json` are frozen data (schema version 2, checked by `validate.py` and `MANIFEST.json`). One mapping file per element, `<El>.fugu.json`, says which fugu command answers which row. The existing Rust integration test scores every element, writes a scorecard and a machine-readable snapshot per element, and fails when the failing set differs from `open_failures.json`. A small Python script compares two snapshots. A second Python script computes ARC and PairInteraction values for the same mappings; those values are shown and never judged.

**Tech stack:** Rust integration test in `crates/fugu-cli/tests/`, Python 3 standard library for the tools, the pinned ARC 3.10.2 and PairInteraction 2.7.0 environment of `tools/compare_baselines.py`.

**Spec:** `docs/superpowers/specs/2026-12-09-validation-strategy-design.md`. Phase 1 plan: `docs/superpowers/plans/2026-12-09-validation-phase1.md`.

## Global constraints

- One pass rule, unchanged: `|pull| <= 3.0` with `pull = (calc - ref) / sqrt(s_calc^2 + s_ref^2)`. No other tolerance anywhere.
- Never edit a database file `benchmarks/ground_truth/<El>.json`, `MANIFEST.json` or `validate.py`. If a row looks wrong, report it. Do not work around it.
- A reference row can judge only if `sigma` is not null and (`kind == "measured"` or (`kind == "derived"` and `theory_input == false`)).
- A mapping's `scale` is a unit conversion built from named constants. Never choose a scale, a state label, a flag or a `judge` value because of the pull it gives.
- ARC, PairInteraction and any other code's numbers are comparison targets. They never enter a database file and never decide pass or fail.
- Follow `AGENTS.md`: `make check` must pass, no loosened tolerances, no fabricated numbers, `benchmarks/precision_rows.json` untouched.
- No network and no git writes are available to the implementer. Report the commands that need network instead of running them.

## Review focus

- A `judge: true` mapping that points at a row which cannot judge must be a hard error naming the row, not a silent pass.
- A row listed in `unreviewed` and also mapped, skipped or covered by `not_available` must be a hard error, so that `unreviewed` cannot hide a failing row.
- An element with a database file and no mapping file must be reported in the test output as "not scored", not skipped silently.
- The snapshot must be byte-identical between two runs on the same machine, so that the regression report shows only real changes.
- The regression report must treat a mapping that disappeared from the new snapshot as a regression, not as "removed".

---

### Task 1: score every element, write snapshots, report regressions

**Files:**
- Modify: `crates/fugu-cli/tests/ground_truth/mod.rs`, `crates/fugu-cli/tests/ground_truth.rs`, `crates/fugu-cli/tests/fixtures/ground_truth/{reference,mapping}.json`
- Modify: `benchmarks/ground_truth/open_failures.json`, `benchmarks/ground_truth/Sr.fugu.json`, `benchmarks/ground_truth/README.md`, `Makefile`
- Create: `tools/ground_truth_report.py`, `pages/tests/test_ground_truth_report.py`
- Create (generated): `benchmarks/ground_truth/Sr.scores.json`, regenerated `benchmarks/ground_truth/Sr.scorecard.md`

**Interfaces:**
- Consumes: database rows with the schema-2 fields `theory_input` (bool or null), `conditions`, `sigma_printed`.
- Produces:
  - `ReferenceRow::can_judge(&self) -> bool` with the rule in Global constraints.
  - Mapping file gains an optional key `"unreviewed": {"<row id>": "<reason>"}` (default empty).
  - `open_failures.json` becomes `{"<El>": {"fail": [...], "no_answer": [...]}}`.
  - Environment variable `FUGU_GROUND_TRUTH_OUT=<dir>` replaces `FUGU_SCORECARD_OUT`. When set, the test writes `<dir>/<El>.scorecard.md` and `<dir>/<El>.scores.json` for every scored element.
  - Snapshot format, keys in this order, scores sorted by `id`, numbers rounded to six significant digits, file ends with a newline:
    `{"element": "Sr", "scores": [{"id", "row", "class", "basis", "judge", "status", "reference", "s_ref", "calc", "s_calc", "pull"}]}` with `null` for a missing `calc`, `s_calc` or `pull`, and `status` one of `pass`, `fail`, `no_answer`, `info`.
  - `python3 tools/ground_truth_report.py OLD_DIR NEW_DIR` prints a Markdown report and exits 1 if it lists a regression.

- [ ] **Step 1: failing unit tests for the new rules** in `ground_truth.rs`, using the fixtures (extend them with one derived row with `theory_input: true`, one derived row with `theory_input: false`, one measured row with `sigma: null`):
  - `judge_true_on_a_row_that_cannot_judge_is_a_hard_error`: mapping with `judge: true` to the `theory_input: true` row returns `Err` whose text contains the row id and the words `cannot judge`; the same for the `sigma: null` row.
  - `accounting_covers_rows_that_can_judge_only`: the unmapped `theory_input: true` row and the unmapped `sigma: null` row cause no error; the unmapped `theory_input: false` row does.
  - `unreviewed_rows_are_accounted_and_counted`: listing a row in `unreviewed` satisfies accounting; the scorecard header ends with `1 not yet mapped.`
  - `unreviewed_row_that_is_also_mapped_is_a_hard_error`.
  - `snapshot_is_sorted_rounded_and_stable`: two calls of `render_snapshot` on shuffled scores give identical strings; a value `1.23456789` appears as `1.23457`; a missing pull appears as `null`.
- [ ] **Step 2: run them, expect compile failures or FAIL.** `cargo test --release -p fugu-cli --test ground_truth`
- [ ] **Step 3: implement** `can_judge`, the `unreviewed` key, the hard errors, and `pub fn render_snapshot(element: &str, scores: &[Score]) -> String` in `mod.rs`. `check_accounting` now filters on `can_judge()` in place of `is_measured_or_derived()`.
- [ ] **Step 4: make the live test loop over elements.** Rename it `ground_truth_failing_sets_match_open_failures`. It lists `benchmarks/ground_truth/*.fugu.json` in sorted order, loads `<El>.json` for each, runs accounting and scoring, writes the two output files when `FUGU_GROUND_TRUTH_OUT` is set, collects the differences of all elements, and panics once at the end with all of them. It also prints one line per database file that has no mapping file: `<El>: not scored (no mapping file)`. An element missing from `open_failures.json` counts as two empty lists.
- [ ] **Step 5: bring Sr up to date.** In `Sr.fugu.json`, every `judge: true` mapping whose row cannot judge under the new rule gets `judge: false` and `why_not_judge: "reference row is derived with a calculated input"` (or `"reference row has no uncertainty"`). List every Sr row that can judge and is not accounted for under `unreviewed` with the reason `"added 2026-12-09, mapping pending (Task 2)"`. Move the two Sr lists in `open_failures.json` under the key `"Sr"`, and remove from them, by hand, only ids whose mapping you just changed to `judge: false`. Do not add any id.
- [ ] **Step 6: Makefile.** `ground-truth` runs the validator, then the test with `FUGU_GROUND_TRUTH_OUT="$(CURDIR)/benchmarks/ground_truth"`. New target `ground-truth-report` runs the test with `FUGU_GROUND_TRUTH_OUT="$(CURDIR)/target/ground-truth-new"` and then `$(PYTHON) tools/ground_truth_report.py benchmarks/ground_truth target/ground-truth-new`. Both appear in `make help`.
- [ ] **Step 7: failing tests for the report script** in `pages/tests/test_ground_truth_report.py` (same style and runner as the other files in `pages/tests/`), each building two small snapshot directories in a temporary folder:
  - `pass -> fail`, `pass -> no_answer`, `info -> anything` (not a regression), `fail -> pass` (listed under Fixed), a mapping present only in old (regression, "mapping disappeared"), a mapping present only in new (listed under New), a pull that moves from 0.4 to 1.1 with status `pass` both times (listed under Moved), a pull that moves from 0.4 to 0.6 (not listed), an element present only in new (listed under New elements).
  - Exit status is 1 exactly when the Regressions section is non-empty.
- [ ] **Step 8: implement `tools/ground_truth_report.py`.** Standard library only. Report sections in this order: one summary line per element (`Sr: 32 pass, 14 fail, 4 no answer, 11 info; was 33 pass, ...`), Regressions, Fixed, Moved (pull changed by more than 0.5, same status), New, New elements. Each table row shows id, old status, new status, old pull, new pull, old calc, new calc.
- [ ] **Step 9: run everything.** `make ground-truth` (expect the test to pass and `Sr.scores.json` to appear), `make ground-truth-report` (expect "no regressions" and exit 0), then `make check`.
- [ ] **Step 10: negative control.** In a scratch copy outside the repository, change one `pass` to `fail` in a copy of `Sr.scores.json` and run the report script on the pair. Expect the row under Regressions and exit status 1. Record the command and output in your final message.
- [ ] **Step 11: README.** Update the "Scoring fugu" section: the judge rule, `unreviewed`, the two make targets, the snapshot format, and the sentence "Run `make ground-truth-report` after each major change. Run `make ground-truth` only to accept the new numbers as the baseline."
- [ ] **Step 12: stop for review and commit.** Commit message: `test(ground-truth): score all elements, snapshot scores, report regressions`.

### Task 2: mapping files for the new Sr rows and for Rb, Cs and Yb

**Files:**
- Create: `benchmarks/ground_truth/{Rb,Cs,Yb}.fugu.json`, `tools/ground_truth_map.py`, `pages/tests/test_ground_truth_map.py`
- Modify: `benchmarks/ground_truth/Sr.fugu.json`, `benchmarks/ground_truth/open_failures.json`
- Create (generated): scorecards and snapshots for the three new elements

**Interfaces:**
- Consumes: Task 1's mapping format and `unreviewed` key.
- Produces: `python3 tools/ground_truth_map.py EL` rewrites `<El>.fugu.json` from a rule table in the script. A rule names a quantity, a state pattern, the fugu command, the JSON paths of value and sigma, the scale and its constants, and the mapping class. Rows that no rule covers stay in `unreviewed`. Hand-written entries of the existing `Sr.fugu.json` are kept as they are.

- [ ] **Step 1: inventory.** For each element, run the fugu commands that could answer its quantities (`level`, `series`, `transition`, `lifetime`, `pol`, `tuneout`, `stark`, `pair`, `forster`, `atom show`) on two states per quantity and record, in the final message, the output keys, units and uncertainty keys, and each quantity fugu cannot print for that element.
- [ ] **Step 2: failing tests** for the generator on a fixture database of ten rows: a level row maps to the right command and scale; a row whose state pattern no rule covers lands in `unreviewed`; a row that cannot judge gets no entry; a quantity listed as not available lands in `not_available` with its reason; running the generator twice gives the same bytes.
- [ ] **Step 3: implement the generator and the rule table.** One rule per (element family, quantity) where fugu prints the quantity. Each rule's docstring states the convention on both sides (for example reduced matrix element convention, Gamma against Gamma/2pi, the zero of a level energy, the hyperfine centre of gravity) and the unit conversion with its constants. If the conventions cannot be matched with certainty, set `judge: false` with `why_not_judge` and say so.
- [ ] **Step 4: generate, score, and write the first failing sets.** For the three new elements and for the new Sr mappings only, the first run's `fail` and `no_answer` ids go into `open_failures.json`. No existing Sr id may be added or removed in this step.
- [ ] **Step 5: one worked example per mapping class.** For each class, recompute one pull by hand from the fugu output and the reference row and show it in the final message, with the convention check.
- [ ] **Step 6: `make ground-truth`, `make check`, stop for review and commit.** Commit message: `test(ground-truth): mappings and first scorecards for Rb, Cs, Yb and the new Sr rows`.

### Task 3: ARC and PairInteraction values as comparison targets

**Files:**
- Create: `tools/compare_ground_truth.py`, `pages/tests/test_compare_ground_truth.py`
- Modify: `Makefile`, `crates/fugu-cli/tests/ground_truth/mod.rs` (scorecard columns), `benchmarks/ground_truth/README.md`
- Create (generated, by the reviewer, needs network): `benchmarks/ground_truth/<El>.compare.json`

**Interfaces:**
- Consumes: `<El>.fugu.json` mapping ids and classes, the adapters and protocol of `tools/compare_baselines.py`.
- Produces: `<El>.compare.json` = `{"run_date", "python", "tools": {"arc": "3.10.2", "pairinteraction": "2.7.0"}, "protocol": {...}, "cells": {"<mapping id>": {"arc": CELL, "pairinteraction": CELL}}}` where CELL is `{"value": number, "unit": str, "basis": str}` or `{"value": null, "reason": str}`. The scorecard gains two columns, `ARC` and `PairInteraction`, showing `(value - ref) / s_ref` to two decimals, `n/a` when the value is null, and nothing when the file is absent. These columns never change a status.

- [ ] **Step 1: failing tests** with stub adapters: a supported class gives a value cell; an unsupported class gives a null cell with a reason; a cell that only returns the tool's stored copy of a reference is labelled `"basis": "table lookup"`; the output is sorted and stable; the Rust scorecard test shows the two columns when the compare fixture exists and is unchanged otherwise; a status never depends on the compare file.
- [ ] **Step 2: implement**, reusing the protocol text and convergence rule of `tools/compare_baselines.py` without changing that script's output.
- [ ] **Step 3: Makefile target `compare-ground-truth`** that uses the existing `target/baselines-venv` recipe. Do not run it. State the exact command for the reviewer.
- [ ] **Step 4: `make check`, stop for review and commit.** Commit message: `test(ground-truth): ARC and PairInteraction values beside each score`.
