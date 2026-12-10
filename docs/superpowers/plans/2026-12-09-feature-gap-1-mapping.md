# Feature gap, step 1: score what fugu already computes

> **For agentic workers:** execute task by task. Steps use checkbox (`- [ ]`) syntax. No git
> writes; the reviewer commits after each task.

**Goal:** give fugu a score on C6 coefficients, tune-out wavelengths, branching ratios, and on the
rows whose species has no mass number, and turn silent wrong answers into errors.

**Architecture:** the mapping format gains one general way to compute a number from fugu output,
an arithmetic expression over named command outputs. The fixed fields it has today become
shorthand for the same expression tree. The mapping generator gains a unit table and one rule for
species without a mass number. Two fugu commands gain a guard that refuses to print a number the
model cannot support.

**Spec:** `docs/superpowers/specs/2026-12-09-feature-gap-design.md`, step 1. This plan assumes the
distance rule of `2026-12-09-validation-phase2-stage0.md` Task 1 is in the tree: a row is judged
by `r = |calc - ref| / s_ref` and fugu's own uncertainty decides nothing.

**Diagnosis used:** `/private/tmp/claude-501/s/121546893988/scratchpad/gap/` (row tables with
the command and fugu's value for every row; read `br_table.txt` and the scripts). Treat it as a
lead and re-run every command yourself.

## Global constraints

- Never edit `benchmarks/ground_truth/<El>.json`, `MANIFEST.json`, `ERRATA.md`, `left_out.json`,
  `known_disagreements.json` or `settled_disagreements.json`.
- No branch on a species, a state or a row id in code. A rule is general or it is not added. If a
  row seems to need its own rule, leave it unreviewed with the reason and say so.
- Do not change a physics constant or a tolerance so that a row passes. A row that fails stays in
  `open_failures.json`.
- A mapping states the convention of the source. When the source does not state what the mapping
  needs (an angle, an F, a sign), the row stays unreviewed with that reason. Do not guess.
- `make check` exits 0 at the end of every task.
- Docs: sentence-case headings, plain words, no em dashes.

## Review focus

- The refactor of the mapping fields must not change any existing score. Regenerate and diff.
- A path inside an expression may contain `/`, `+` and `-` inside brackets (`[final_state=4S1/2]`).
  The tokenizer must not read them as operators.
- A filter that matches no element or more than one must be an error, never a zero.
- Division by a zero output must give no answer with a reason, never infinity.
- A command that fails must give no answer with fugu's error text in the scorecard.

---

### Task 1: expressions in mappings

**Files:** modify `crates/fugu-cli/tests/ground_truth/mod.rs` and its tests,
`benchmarks/ground_truth/README.md`.

**Interfaces:** a mapping may hold, in place of `cmd` and `value`:

```json
{"cmds": {"a": "lifetime 40Ca+ 4P1/2 --temp 0"},
 "expr": "a.top_channels[final_state=4S1/2].rate_s_inv / a.rate_radiative_s_inv"}
```

Grammar: numbers, `+ - * /`, unary minus, parentheses, `abs( )`, and paths of the form
`<alias>.<json path>` with the existing filter syntax. Named constants from one table in the
module (`c_m_s`, `h_j_s`, `hartree_j`, `bohr_m`), each with its CODATA 2022 value. Each command
in `cmds` runs once per mapping. The result is `calc`; `s_calc` is null.

- [ ] Failing tests for a pure function `eval(expr, outputs) -> Result<f64, String>`: precedence,
  unary minus, a path with `/` inside a filter, a filter with no match, a filter with two
  matches, division by zero, an unknown alias, an unknown constant.
- [ ] Implement the parser and evaluator.
- [ ] Compile the existing fields (`value`, `minus`, `divide_by`, `reciprocal`, `scale`, `offset`,
  `abs`) into the same expression tree, keeping today's order of operations, so that one
  evaluator serves both forms. Remove the old evaluation code.
- [ ] Run `make ground-truth`. Every `<El>.scores.json` must be byte-identical to the committed
  one. If any differs, the refactor is wrong.
- [ ] README: the grammar, the constants, one example per operator.

### Task 2: refuse instead of printing a number the model cannot support

**Files:** `crates/fugu/src/` where the lifetime channels and the pair sum are built,
`crates/fugu-cli/src/main.rs`, tests beside them.

The diagnosis found these, each confirmed with the CLI:

- `lifetime` prints a zero radiative rate and an empty channel list for excited states the model
  has no decay channel for (`171Yb+ 2D5/2`, `88Sr 4_1D2`, `88Sr 5_3P2`, `24Mg 4_3S1`).
- `top_channels` is cut at 10 entries with no statement of how much of the rate they cover.
- `pair` for the ground state of a divalent atom returns a C6 about a million times too small
  (`pair 88Sr 5_1S0`), and for `174Yb 50_3S1` a value about 150 times below the measurement.

- [ ] Failing tests, then implement two general guards. An excited state whose total radiative
  rate is zero is an error with the text "no decay channel in the model for this state". The
  channel list is complete in `--json` output, or it carries `channels_listed_fraction`; choose
  the complete list unless it breaks a consumer, and say which you chose.
- [ ] For `pair`: find the root cause of the divalent ground-state result and of the Yb
  `50_3S1` result with CLI probes and code reading. Do not fix it in this task. Report file and
  line, what the sum contains and what it lacks. If one general completeness check would catch
  it (for example the same dipole sum reproduces the static polarizability that `pol` prints),
  describe the check in the final message; do not implement it.
- [ ] `make ground-truth`. A row that turns from a value into an error is expected; list each.

### Task 3: units and the rule for species without a mass number

**Files:** `tools/ground_truth_map.py`, `pages/tests/test_ground_truth_map.py`, README.

- [ ] One unit table as data at the top of the generator: for each fugu output unit, the factor
  from every source unit seen in the database for that quantity, each with the arithmetic in a
  comment. C6 needs atomic units, `10^-58 J m^6`, `cm^-1 A^6` and `THz um^6` to `GHz um^6`.
  Fractions need percent. A test checks every factor against the constants table by formula.
- [ ] Remove the generator's refusal of ground-state pairs and its missing rule for
  `branching_ratio`. The generator proposes; the mapping still needs the convention reviewed.
- [ ] Species without a mass number (904 rows). One rule: when the row's unit is not a frequency,
  an energy or a wavelength, the generator proposes the reference isotope of the element, which
  is the isotope of highest natural abundance that fugu's catalog holds. Take abundances from
  fugu's own atom data if present; if absent, stop and report, do not add a table from memory.
  Rows whose unit is a frequency, an energy or a wavelength stay unreviewed with the reason
  "needs the isotope-shift model", except quantum defects, which also stay.
- [ ] Tests for the rule on one row of each kind.

### Task 4: map the rows

**Files:** every `<El>.fugu.json` that gains mappings, then regenerate `<El>.scores.json`,
`<El>.scorecard.md`, `open_failures.json`.

- [ ] C6. fugu prints `c6_ghz_um6` with `V = +C6/R^6`, quantization axis along the pair axis by
  default. Map each row with the sign and unit of its source in the expression. Rows that state
  only `|C6|` use `abs`. The three `beguin2013` rows need the angle between the quantization axis
  and the pair axis: read the source in
  `/private/tmp/claude-501/s/121546893988/scratchpad/gt2/sources/` if it is there; if the angle
  is not stated, leave them unreviewed. Map the `other:blockade_radius` row with `--omega-mhz`.
- [ ] Tune-out wavelengths. Map the scalar alkali rows with `tuneout <species> --state <label>`.
  A row that does not state F stays unreviewed. Rows that need a tensor or polarization term, a
  line fugu does not resolve, or a divalent ground state go to `not_available` with that reason.
- [ ] Branching ratios. A fraction is the channel rate over the total radiative rate at zero
  temperature. Rows printed as odds, as a ratio of channels, or in percent use an expression.
  Read each row's id for which state is the upper one. Rows fugu errors on after Task 2 are
  mapped anyway, so the scorecard shows "no answer" with the reason.
- [ ] Rows without a mass number that Task 3 now proposes (about 530). Review the proposals in
  bulk by quantity; map those whose command already exists for the same quantity elsewhere.
- [ ] Regenerate. `python3 tools/ground_truth_report.py` against the previous snapshots must show
  no regression on rows that existed before.

## Final message, per task

Files changed, tests added, and the evidence. For Task 2 the root-cause report. For Task 4 a table
by quantity: rows mapped, judged, median `r`, share within 3, and the ten rows with the largest
`r` with fugu's value beside the measurement. Exit codes and last lines of `make ground-truth` and
`make check`. Anything you could not do, plainly.
