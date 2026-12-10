# Feature gap, step 4: isotope shifts from one fitted model per element

> **For agentic workers:** execute task by task. Steps use checkbox (`- [ ]`) syntax. No git
> writes; the reviewer commits after each task.

**Goal:** fugu prints the isotope shift of a transition for any pair of isotopes of an element,
from constants fitted to the measured shifts in the frozen database, and the ground-truth test
scores each measured row against a fit that did not see it.

**Architecture:** a build step collects the `isotope_shift` rows of an element and fits one
linear-in-mass, linear-in-radius model for all its levels at once. The constants, with the rows
that produced them, are written to a generated file in `atoms/`. One function applies the shift
to a level for alkalis, ions and divalent atoms alike. A CLI option refits without named rows,
which is how the scorer gets a prediction the row did not influence.

**Spec:** `docs/superpowers/specs/2026-12-09-feature-gap-design.md`, step 4. Needs
`atoms/nuclear.json` from the hyperfine plan, Task 1.

**Leads:** `/private/tmp/claude-501/s/121546893988/scratchpad/gap2/is_table.txt` (rows per
element, transition and isotope pair). The `isotope-shifts` branch
(`/Users/liujinguo/agentic/fugu-isotope-shifts`, read only) has a per-level shift table and the
code that adds a shift to a divalent transition (`divalent.rs` there, `TransitionIsotopeShift`).
Port what fits; its hand-entered table is replaced by the output of the fit.

## The model

For level `l` of an element and isotope `A`, relative to the reference isotope `R`:

```
shift(l, A) = K_l * (1/M_A - 1/M_R) + F_l * (lambda_A - lambda_R)
```

`K_l` and `F_l` are two constants per level. The ground level has both zero, so constants are
relative to it. `lambda_A` is one nuclear parameter per isotope. It is fitted, with the mean
square charge radius from the nuclear table and its uncertainty as a prior, because tabulated
radius differences are too uncertain to be used as fixed inputs. A measured row for transition
`l -> u` and pair `(A, A')` is `shift(u, A') - shift(u, A) - shift(l, A') + shift(l, A)`. The
fit is weighted least squares over all rows of the element at once.

## Global constraints

- Never edit `benchmarks/ground_truth/<El>.json`, `MANIFEST.json`, `ERRATA.md`, `left_out.json`,
  `known_disagreements.json` or `settled_disagreements.json`.
- No branch on an element, an isotope, a level or a row id in code. Which rows enter a fit is
  decided by rules on the row's fields, and the rules are written in the README.
- A row whose sign convention the source does not state does not enter the fit and is not
  scored. A row that gives a hyperfine-resolved component in place of a centre of gravity does
  not enter the fit and goes to `not_available`.
- A row never judges a fit that used it or any other row of the same transition and isotope
  pair.
- No hand-entered shift or constant anywhere. Every number in the generated file traces to row
  ids.
- Heavy cargo jobs one at a time. `make check` exits 0 at the end of every task.
- Docs: sentence-case headings, plain words, no em dashes.

## Review focus

- The model has a scale and offset freedom between `F` and `lambda`. The prior removes it. A
  prediction must not depend on how it is removed: test that two different priors give the same
  left-out prediction to within the fit tolerance.
- A level connected to the ground level by no chain of measured transitions has no constants.
  Asking for its shift is an error with that reason, never zero.
- An element with rows for only two isotopes has one pair. Its constants reproduce the input
  exactly and predict nothing. The output must say so and its rows are information.
- A left-out fit that no longer determines a constant (too few pairs left) gives no answer for
  that row, with the reason.
- Rydberg levels: the shift tends to the shift of the ionization limit plus the reduced-mass
  term fugu already applies. Do not count the reduced-mass term twice.

---

### Task 1: the fit

**Files:** create `crates/fugu/src/isotope_fit.rs` with tests; export from `lib.rs`.

**Interfaces:**

```rust
pub struct ShiftRow { pub id: String, pub lower: String, pub upper: String,
                      pub iso_a: u32, pub iso_b: u32, pub mhz: f64, pub sigma_mhz: f64 }
pub struct IsotopeFit { pub reference: u32, pub levels: BTreeMap<String, LevelConstants>,
                        pub lambda: BTreeMap<u32, f64>, pub chi2: f64, pub dof: usize,
                        pub rows_used: Vec<String> }
pub fn fit_isotope_shifts(rows: &[ShiftRow], nuclear: &NuclearData, z: u32,
                          holdout: &[String]) -> Result<IsotopeFit, String>;
impl IsotopeFit { pub fn shift_mhz(&self, lower: &str, upper: &str, a: u32, b: u32)
                      -> Result<(f64, f64), String>; }  // value and propagated sigma
```

- [ ] Failing tests on synthetic data generated from known constants: the fit recovers
  predictions for a left-out pair to within the noise; the two-prior invariance of Review focus;
  a disconnected level errors; a two-isotope element reproduces its input and reports zero
  degrees of freedom; the propagated sigma of a prediction covers the truth in a seeded Monte
  Carlo of 200 draws within the expected fraction.
- [ ] Implement with the linear algebra already in the crate (the singular-value guard used by
  the multichannel fit).

### Task 2: the build step and the generated file

**Files:** create `tools/build_isotope_shifts.py` with tests in `pages/tests/`; generated
`atoms/isotope_shifts/<El>.json`; `Makefile` target `isotope-shifts`; a check inside `make check`
that regenerating changes nothing.

- [ ] The tool reads the frozen database, selects rows of quantity `isotope_shift` that can judge
  or are measured, whose sign convention is stated and that give a centre-of-gravity shift, and
  writes per element the rows (id, levels, isotopes, value, sigma, sign as stored) in the form
  the fit reads. Level labels are normalised with the same function the mapping generator uses.
  Selection rules go into `benchmarks/ground_truth/README.md`.
- [ ] For each element, list the rows left out by each rule with counts.
- [ ] The generated file holds the rows, the fitted constants with uncertainties, chi-square,
  degrees of freedom, and the database freeze date. fugu loads it at start like the atom files.

### Task 3: one place applies the shift

**Files:** `crates/fugu/src/` (level and transition code for alkali, ion and divalent species),
`crates/fugu-cli/src/main.rs`, tests.

- [ ] `fugu transition <species> <lower> <upper>` gains JSON fields `isotope_shift_mhz`,
  `isotope_shift_reference`, `isotope_shift_sigma_mhz`, `isotope_shift_rows` (ids) and
  `isotope_shift_degrees_of_freedom`, or `isotope_shift_reason` when it has none. A global option
  `--holdout <row id,...>` refits without those rows before answering.
- [ ] The reported transition frequency of a non-reference isotope is the reference isotope's
  frequency plus the shift, for levels that have constants. State in the output which was used.
  Do not delete or edit existing isotope atom files in this task.
- [ ] Failing tests first: 86Sr against 88Sr on the 689 nm line is non-zero and has the sign of
  the measured row; with that row held out the answer changes and still exists; the same call
  for a level with no constants gives the reason.
- [ ] Report, do not change: for every isotope atom file that is a copy of another (85Rb, 6Li,
  40K, 41K, 84Sr, 86Sr, 172Yb and any other you find), the fields that differ from the reference
  isotope, and for five representative transitions the frequency today, the frequency with the
  new shift, and the measured value.

### Task 4: score the rows

**Files:** `tools/ground_truth_map.py` and tests, `<El>.fugu.json`, regenerated snapshots and
scorecards.

- [ ] Generator rule for `isotope_shift` rows: `transition <isotope> <lower> <upper> --holdout
  <ids of every row with the same transition and isotope pair>`, value `isotope_shift_mhz`,
  sign as the row states it. Rows the build step left out go to `not_available` or `unreviewed`
  with the rule that excluded them.
- [ ] Elements whose isotopes are missing from fugu's catalog (Ba, Ca, Mg, Fr and the ions) need
  the species to resolve. Add one rule to species resolution: an isotope that has a record in the
  nuclear table and whose element has a reference isotope in the catalog resolves to the
  reference isotope's electronic model with the nuclear data of the requested isotope. The output
  carries `isotope_model: "derived from <reference>"`. Test it on one isotope of each kind.
- [ ] Regenerate. Report against the previous snapshots must show no regression on rows that
  existed before.

## Final message, per task

Files changed, tests added, the evidence. Task 2: per element the rows used and left out by rule,
chi-square and degrees of freedom. Task 3: the copy report. Task 4: per element rows judged,
median `r`, share within 1 and 3, and the ten rows with the largest `r`. Exit codes and last
lines of `make ground-truth` and `make check`. Anything you could not do, plainly.
