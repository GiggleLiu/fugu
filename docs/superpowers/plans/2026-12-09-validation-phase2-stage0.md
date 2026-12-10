# Validation phase 2, stage 0: distance to experiment and two bug fixes

> **For agentic workers:** execute task by task. Steps use checkbox (`- [ ]`) syntax. No git
> writes; the reviewer commits after each task.

**Goal:** judge fugu by its distance to experiment in units of the experimental uncertainty, and
fix two verified bugs in the polarizability code.

**Architecture:** the scoring test (`crates/fugu-cli/tests/ground_truth`) stops using fugu's own
error bar to judge. The judge is `r = |calc - ref| / s_ref`. The report tool
(`tools/ground_truth_report.py`) compares `r` between snapshots. The polarizability sum in
`crates/fugu/src/alkali.rs` is corrected at the two places the diagnosis found.

**Spec:** `docs/superpowers/specs/2026-12-09-validation-phase2-design.md`

## Global constraints

- Never edit `benchmarks/ground_truth/<El>.json`, `MANIFEST.json`, `ERRATA.md`, `left_out.json`,
  `known_disagreements.json` or `settled_disagreements.json`.
- A fix may not add a branch on a species or a state, and may not change a numeric constant so
  that a row passes. If a row still fails after a fix, it stays in `open_failures.json`.
- Do not loosen any tolerance. Do not touch `benchmarks/precision_rows.json`.
- `make check` exits 0 at the end of every task.
- Docs: sentence-case headings, plain words, no em dashes.

## Review focus

- A row whose `s_ref` is zero or null must stay information and never divide by zero.
- A class with fewer than 10 judged rows must not print a percentage as if it meant something.
  Print the counts.
- A row that fugu answers without an uncertainty is now judged. It must not stay "no answer".
- A state with no lower dipole-allowed level (a ground S state) must keep its current value.
- The tensor sign change must not flip states that are already right. Check J = 3/2 and J = 5/2.

---

### Task 1: judge by distance to experiment

**Files:** modify `crates/fugu-cli/tests/ground_truth/mod.rs`, `crates/fugu-cli/tests/ground_truth.rs`,
the tests beside them, `benchmarks/ground_truth/README.md`. Regenerate every `<El>.scores.json`,
`<El>.scorecard.md` and `open_failures.json`.

**Interfaces:** every score gains `r = |calc - ref| / s_ref` (null when `s_ref` is null or zero or
fugu gives no value). Status of a row that can judge: `pass` when `r <= 3`, `fail` when `r > 3`,
`no_answer` only when fugu gives no value. `pull` and `s_calc` stay in the snapshot as
information and no longer decide anything. Mapping fields that only served the old rule
(`require_sigma`, `sigma: null`) are removed.

- [ ] Failing tests for a pure function `distance(calc, reference, s_ref) -> Option<f64>` and for
  the status rule: value with no uncertainty and `r = 2` passes; value with a huge `s_calc` and
  `r = 50` fails; no value gives no answer; `s_ref` null gives information.
- [ ] Implement. Scorecard columns become: row, measured, uncertainty, fugu, miss, `r`, status,
  ARC, PairInteraction. Each section header gains one line with N, the median `r`, and the counts
  within 1, 3 and 10. Percentages only when N is at least 10.
- [ ] `open_failures.json` is rewritten from the new statuses. This is the one time its `fail`
  lists may grow. State the old and new totals in the final message.
- [ ] README: replace the pull rule with the distance rule, in five sentences.

### Task 2: the report compares distances

**Files:** modify `tools/ground_truth_report.py`, `pages/tests/test_ground_truth_report.py`.

- [ ] Failing tests: a regression is a row that goes from pass to fail, from a value to no value,
  or a failing row whose `r` grows by more than 10 %. An improvement is the reverse. The report
  exits 1 on any regression.
- [ ] The report prints one table over all elements, by quantity: N, median `r`, share within 1,
  3 and 10, and the median absolute miss with its unit (MHz for frequencies, percent otherwise).
- [ ] Run the report on the regenerated snapshots against themselves. Expected: no entries.

### Task 3: the polarizability sum includes every lower level

**Files:** modify `crates/fugu/src/alkali.rs` (the excited-state branch of
`AlkaliAtom::polarizability`, near line 1783), tests in the same crate,
`benchmarks/ground_truth/open_failures.json`, `sigma_changes.json` if needed.

Root cause, verified in the source: `n_lo = n.saturating_sub(14).max(self.data.n_base(0))` clamps
the lower limit of the sum to the lowest S shell for every partial wave. For Cs 6P this drops 5D,
which carries most of the polarizability.

- [ ] Failing structural test: for every alkali and alkali-like ion in the catalog and every
  state up to three shells above the ground state, the set of intermediate states used by the sum
  contains every bound level below the state with |dl| = 1 and allowed j. The test inspects the
  set of states, not a number.
- [ ] Failing value test from the frozen database: the Cs 6P1/2 scalar polarizability row
  (measured 196.81(9) Angstrom^3). State in the test where the number comes from.
- [ ] Implement: the lower limit is set per partial wave by `n_base(lp)` alone.
- [ ] Report the old and new values of the scalar polarizability for Cs 6P1/2, 6P3/2, 5D3/2,
  Rb 5P1/2, K 4P1/2, Na 3P1/2 (must not change) and every ground S state (must not change).
- [ ] `make ground-truth`, update `open_failures.json` only by removing ids that now pass, run the
  report. A row that still fails stays listed.

### Task 4: the sign of the tensor polarizability

**Files:** as task 4.

The diagnosis found the tensor part with the right magnitude and the opposite sign for Cs 6P3/2
once the 5D terms are included (measured -0.06529 h Hz/(V/cm)^2, about -262 a.u.).

- [ ] Before changing anything, derive the tensor formula from one named textbook or review
  source in `.knowledge` or the repository docs, write the formula and its source in a comment,
  and check the code's phase and prefactor against it term by term. If the code agrees with the
  source and the sign is right, stop and report; do not flip a sign to match one number.
- [ ] Failing tests: an analytic case with a known sign (hydrogen 2P3/2 static tensor
  polarizability from the closed-form sum over the n = 2 manifold neighbours, or a two-level toy
  with one J' for each of J' = J - 1, J, J + 1, whose signs follow from the 6j symbol alone), and
  the Cs 6P3/2 tensor row of the frozen database.
- [ ] Implement the correction the derivation calls for.
- [ ] Report old and new tensor values for Cs 6P3/2, Rb 5P3/2, a D5/2 state, and the tune-out and
  magic-wavelength outputs that use the tensor part. Those rows currently pass; if one fails
  after the change, stop and report.
- [ ] `make ground-truth`, failing sets, report, as in task 4.

### Task 5: list rows whose uncertainty is not a total uncertainty

**Files:** none in the repository. Write the list into the final message only.

The collection rule leaves out a number whose printed uncertainty is statistical or fit-only with
no total. Five Cs rows (`*.bai2020`) slipped through: their own note says "error bar is the
fitting error of Eq. 3". The reviewer decides what happens to such rows; this task only finds
them.

- [ ] Scan `note`, `sigma_printed`, `conditions` and `convention` of every row that can judge, in
  all 18 files, for wording that says the uncertainty is a fit error, a statistical error, a
  standard error of repeated runs, or excludes systematics. List id, value, printed, and the
  sentence, grouped by source. Do not edit any row.

## Final message, per task

Exit codes and last lines of `make ground-truth`, `make ground-truth-report` and `make check`;
every score that changed status with old and new status; every value reported above; files
changed.
