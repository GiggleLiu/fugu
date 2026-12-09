# Validation phase 1 (measure Sr) implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Score fugu as it is today against the Sr ground-truth database, and make the build fail when the set of failing rows changes.

**Architecture:** Two data files already exist and are frozen: `benchmarks/ground_truth/Sr.json` (published numbers) and `benchmarks/ground_truth/Sr.fugu.json` (which fugu call answers which row). This plan adds a runner that executes the mapped calls through the `fugu` binary, applies one rule (the pull), compares the failing set with a committed list, and writes a scorecard. No physics code changes.

**Tech stack:** Rust integration test in `crates/fugu-cli/tests`, `serde_json`, the `fugu` binary via `env!("CARGO_BIN_EXE_fugu")`. Python standard library for the existing validator.

**Spec:** `docs/superpowers/specs/2026-12-09-validation-strategy-design.md` (sections 2, 3 and 5; this plan is phase 1 only).

## Global constraints

- No change under `crates/fugu/src` or `crates/fugu-cli/src`. Phase 1 measures; it fixes nothing.
- Do not edit `benchmarks/ground_truth/Sr.json`, `Sr.fugu.json`, `validate.py` or `README.md` beyond the README section named in Task 2. If a mapping looks wrong, report it and leave it.
- The pass rule has one number in it: a row passes when `|pull| <= 3.0`. No other tolerance appears anywhere.
- Never add, drop or change a row or a mapping because of a score.
- Repository rules in `AGENTS.md` bind (no fabricated numbers, no loosened tolerances, `make check` before commit).
- Out of scope: the `unvalidated` label (spec part 3), the cross-method comparison (spec 2, extension), other elements.

## Review focus

1. A mapped command that fugu rejects (unknown state, null value). Expected: status `no_answer` with the first line of stderr, not a crash and not a pass.
2. A mapping whose JSON key does not exist in fugu's output. Expected: the test fails with the mapping id and the missing key. A typo must never look like `no_answer`.
3. A number fugu prints with no uncertainty. Expected: its sigma counts as zero, the entry is flagged `no_error_bar`, and the pull rule still decides.
4. A row of `Sr.json` that is neither mapped, skipped, nor in a not-available quantity. Expected: the test fails and names the row.
5. A stale CI+RPA disk cache (`~/.cache/fugu`). Expected: the runner never reads it; it points `FUGU_CACHE_DIR` at a fresh directory under `CARGO_TARGET_TMPDIR`.

Each line has a test in Task 1.

---

## File formats (inputs, frozen)

`Sr.json`: see `benchmarks/ground_truth/README.md`. The runner reads `id`, `value`, `sigma`, `unit`, `printed`, `kind`, `quantity` of each row.

`Sr.fugu.json`:

- `mappings[]`: `{id, row, class, basis, judge, why_not_judge?, cmd, value, sigma, scale, abs?, minus?, divide_by?, note?}`.
  - `cmd`: arguments after `fugu --json`.
  - `value`, `sigma`: paths into the JSON output. A path is dot-separated keys; one segment may carry a filter, `top_channels[final_state=5_3P2].rate_s_inv`, which selects the first array element whose field equals the text. `sigma` may be null.
  - `minus`: `{cmd, value, sigma}`. The fugu number is first minus second, sigmas added in quadrature.
  - `divide_by`: a path in the same output. The fugu number is `value / divide_by`. `sigma` must be null.
  - `abs`: compare the absolute value.
  - `scale`: multiply the fugu number and its sigma by this to reach the row's unit.
  - `basis`: `model`, `embedded_table`, `fitted_input` or `input_echo`. Reported, never used in the rule.
  - `judge`: false means the entry is scored and shown but can never fail the build.
- `skip`: row id to reason. `not_available`: quantity to reason.

## The rule

```
calc   = scale * value                      (after minus, divide_by, abs)
s_calc = |scale| * sigma                    (0 when fugu prints none; flag no_error_bar)
pull   = (calc - ref) / sqrt(s_calc^2 + s_ref^2)
```

Status of an entry: `pass` if `|pull| <= 3.0`, `fail` otherwise, `no_answer` if fugu exits non-zero, the value is JSON null, or a filter matches no element. A missing key is a hard error. An entry with `judge: false` gets the same computation and the status `info`.

---

### Task 1: runner and coverage test

**Files:**
- Create: `crates/fugu-cli/tests/ground_truth.rs`, `crates/fugu-cli/tests/ground_truth/mod.rs` (or one file if it stays under about 400 lines), `crates/fugu-cli/tests/fixtures/ground_truth/` (small fixture files), `benchmarks/ground_truth/open_failures.json`
- Modify: `.github/workflows/pages.yml` (add the test to the CI matrix)

**Interfaces (produces):**

```rust
pub enum Status { Pass, Fail, NoAnswer, Info }
pub struct Score { pub id: String, pub row: String, pub class: String, pub basis: String, pub judge: bool,
                   pub reference: f64, pub s_ref: f64, pub calc: Option<f64>, pub s_calc: Option<f64>,
                   pub pull: Option<f64>, pub no_error_bar: bool, pub status: Status, pub message: Option<String> }
/// `run` executes one fugu call and returns its parsed JSON, or Err(first stderr line) on non-zero exit.
pub fn score_all(ground_truth: &Value, mapping: &Value, run: &mut dyn FnMut(&[String]) -> Result<Value, String>)
    -> Result<Vec<Score>, String>;        // Err = hard error (missing key, unknown row, sigma with divide_by, ...)
pub fn check_accounting(ground_truth: &Value, mapping: &Value) -> Result<(), String>;
pub fn lookup(json: &Value, path: &str) -> Result<Option<&Value>, String>;  // Ok(None) = filter matched nothing; Err = missing key
```

`score_all` calls `run` once per distinct `cmd` and reuses the output.

- [ ] **Step 1: Write the failing unit tests** (canned JSON through the `run` closure; no binary needed).

```rust
#[test] fn pull_rule_passes_at_three_and_fails_above()        // ref 10 ± 1, calc 13 ± 0 -> pull 3.0 pass; calc 13.01 -> fail
#[test] fn scale_applies_to_value_and_sigma()                 // value 0.0282 us, sigma 0.0017, scale 1000 -> 28.2 ± 1.7
#[test] fn abs_minus_and_divide_by()                          // -5.2 with abs -> 5.2; minus adds sigmas in quadrature; divide_by gives a ratio
#[test] fn null_value_or_failed_command_is_no_answer()        // review focus 1
#[test] fn filter_without_match_is_no_answer()                // top_channels[final_state=5_3P2] on an empty list
#[test] fn missing_key_is_a_hard_error()                      // review focus 2; message names the mapping id and the key
#[test] fn missing_sigma_counts_as_zero_and_is_flagged()      // review focus 3
#[test] fn judge_false_never_fails()                          // huge pull, status Info
#[test] fn accounting_rejects_an_unaccounted_row()            // review focus 4; a measured row with no mapping, skip or not_available
#[test] fn accounting_ignores_theory_defined_and_other_rows()
#[test] fn mapping_to_unknown_row_or_null_reference_sigma_is_a_hard_error()   // a judge entry needs a reference sigma
```

- [ ] **Step 2: Run** `cargo test --release -p fugu-cli --test ground_truth`. Expected: compile failure, then failures.
- [ ] **Step 3: Implement** `lookup`, `score_all`, `check_accounting`.
- [ ] **Step 4: Add the live test.**

```rust
#[test] fn sr_ground_truth_failing_set_matches_open_failures()
```

It loads the two real files from `benchmarks/ground_truth/` (path from `CARGO_MANIFEST_DIR`), runs `check_accounting`, runs every mapping through the real binary with `--json` first and `FUGU_CACHE_DIR` set to a fresh directory under `env!("CARGO_TARGET_TMPDIR")` (review focus 5), and asserts that the sorted ids with status `Fail` and with status `NoAnswer` equal the two lists in `open_failures.json`:

```json
{"fail": ["..."], "no_answer": ["..."]}
```

On mismatch the message lists, for each list, the ids that are new and the ids that are gone, with pull values. It also says: remove an id by hand when a fix makes it pass; add one only with a reviewer's agreement.

- [ ] **Step 5: Create `open_failures.json`** from the first real run. Do not touch anything else to shorten it.
- [ ] **Step 6: Negative controls.** In a scratch copy of `Sr.json` (not the tracked file), change one passing reference by 100 sigma and one failing reference to fugu's value. Confirm the live test logic reports one new and one gone id. Report how you ran this.
- [ ] **Step 7:** Add `cargo test --release -p fugu-cli --test ground_truth` to the "Integration and CLI tests" entry of `.github/workflows/pages.yml`.
- [ ] **Step 8: Commit** `test(ground-truth): Sr coverage test against the ground-truth database` (the reviewer commits).

### Task 2: scorecard

**Files:**
- Create: `benchmarks/ground_truth/Sr.scorecard.md` (generated)
- Modify: `crates/fugu-cli/tests/ground_truth.rs`, `Makefile`, `benchmarks/ground_truth/README.md` (one new section, "Scoring fugu")

**Interfaces (consumes):** `score_all`, `Score` from Task 1.

```rust
pub fn render_scorecard(ground_truth: &Value, mapping: &Value, scores: &[Score]) -> String;
```

Content, in this order:

1. One line: date-free header with counts of judge entries by status, for example `52 judged: 31 pass, 18 fail, 3 no answer. 9 shown for information.`
2. One table per `class`: mapping id, reference as printed (`printed` of the row), fugu value ± sigma in the row's unit (`none` for a missing error bar), deviation in percent, pull, basis, status. Six significant digits. Rows sorted by id.
3. Coverage table: one line per `quantity` in `Sr.json` with the number of measured or derived rows, how many are mapped, how many skipped, and the not-available reason if any.
4. The list of skip reasons.

- [ ] **Step 1: Write the failing tests.**

```rust
#[test] fn scorecard_is_deterministic()               // same input twice gives identical text; no date, no path, no timing
#[test] fn scorecard_shows_none_for_missing_error_bar()
#[test] fn scorecard_counts_match_statuses()
```

- [ ] **Step 2: Run**, expect failures. **Step 3: Implement.** **Step 4: Run**, expect pass.
- [ ] **Step 5:** When the environment variable `FUGU_SCORECARD_OUT` is set, the live test writes the scorecard to that path. Add to `Makefile`:

```make
ground-truth:  ## Validate the ground-truth files and rewrite the Sr scorecard
	$(PYTHON) benchmarks/ground_truth/validate.py
	FUGU_SCORECARD_OUT=$(CURDIR)/benchmarks/ground_truth/Sr.scorecard.md cargo test --release -p fugu-cli --test ground_truth
```

and make `check` depend on a target that runs `validate.py`.

- [ ] **Step 6:** Run `make ground-truth` and keep the generated `Sr.scorecard.md`.
- [ ] **Step 7:** Add the README section "Scoring fugu": the rule in three lines, what `open_failures.json` is, how to regenerate the scorecard, and that a fix removes ids from the list by hand.
- [ ] **Step 8: Commit** `test(ground-truth): Sr scorecard and make target` (the reviewer commits).
