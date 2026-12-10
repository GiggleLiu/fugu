# Feature gap, steps 2 and 3: nuclear data and a hyperfine command

> **For agentic workers:** execute task by task. Steps use checkbox (`- [ ]`) syntax. No git
> writes; the reviewer commits after each task.

**Goal:** fugu prints the hyperfine constant A of a state of a one-valence atom or ion from its
own four-component calculation, and the ground-truth test scores it against the measured rows.

**Architecture:** nuclear properties move into one data file that every part of fugu reads. A
library function wraps the existing `compute_hfs_a_4c` (`crates/fugu/src/dcb/hyperfine.rs:122`)
behind a species and a state label. A new CLI command prints its result. The state parser checks
F. The mapping generator learns the quantity.

**Spec:** `docs/superpowers/specs/2026-12-09-feature-gap-design.md`, steps 2 and 3.

**Inputs prepared by the reviewer:**
`/private/tmp/claude-501/s/121546893988/scratchpad/nuclear/nuclear_data.json` (51 isotopes: mass
from AME2020, spin from NUBASE2020, magnetic and quadrupole moments from the IAEA recommended
tables, charge radii from Angeli and Marinova 2013, natural abundance from NUBASE2020, each with
printed string and locator). The facts about today's code are in
`/private/tmp/claude-501/s/121546893988/scratchpad/gap2/` (tables `hfs_table.txt`,
`is_table.txt` and the classifier scripts). Treat both as leads and check them.

## Global constraints

- Never edit `benchmarks/ground_truth/<El>.json`, `MANIFEST.json`, `ERRATA.md`, `left_out.json`,
  `known_disagreements.json` or `settled_disagreements.json`.
- No branch on a species, an isotope or a state in code. Whether a species has one valence
  electron, which states the basis can represent, and which F values exist are computed from
  data, never listed.
- The value fugu reports is the highest level of theory it ran. Do not choose a level, a scaling
  or a basis parameter by looking at a measurement. Do not loosen a tolerance of an existing
  test. If an existing test fails after a change, stop and report.
- A number fugu cannot support is an error with a reason, never a number.
- Heavy cargo jobs one at a time. `make check` exits 0 at the end of every task.
- Docs: sentence-case headings, plain words, no em dashes.

## Review focus

- An isotope with spin zero must give an error for A, never zero.
- A state whose orbital does not fit inside the radial box must be refused. Derive the criterion
  from the computed orbital (for example the weight of the orbital near the box edge), and state
  it in the error.
- A core-polarization solve that did not converge must be an error.
- The sign of A must follow the sign of the nuclear moment. Check one isotope with a negative
  moment (87Sr+ or 43Ca+ in the test table).
- A stored measurement shown beside the calculation must be labelled as stored input and must
  never be the value the scorecard judges.

---

### Task 1: one nuclear data table

**Files:** create `atoms/nuclear.json` and a loader in `crates/fugu/src/` (new file
`nuclear_data.rs`); modify `crates/fugu/src/dcb/nucleus.rs`, `crates/fugu/src/atoms.rs`,
`crates/fugu/src/dcb/hyperfine/benchmarks.rs`; `atoms/README.md` if present.

**Interfaces:** `NuclearData::get(z: u32, a: u32) -> Option<&NuclearRecord>` with fields
`mass_u`, `spin`, `parity`, `mu_n`, `q_barn`, `r_rms_fm`, `abundance_percent`, each a value with
`sigma` where the source gives one and `source` (moments, radius and abundance are `Option`).

- [ ] Copy the prepared table into `atoms/nuclear.json`, keeping `printed` and `locator`.
- [ ] Failing tests: the loader returns 87Sr with spin 9/2 and a negative moment; an isotope
  absent from the table returns `None`; an I = 0 isotope has no moment.
- [ ] A consistency test over every file in `atoms/`: its mass and `nuclear_spin_I` agree with
  the table. List every disagreement in the final message. Do not edit an atom file to make the
  test pass; mark the test `#[ignore]` with the list if any disagree.
- [ ] Replace the per-isotope `match` tables of charge radius and its uncertainty in
  `dcb/nucleus.rs` with lookups in the table. Before removing them, a test compares every old
  entry with the table and prints differences. Where they differ, stop and report.
- [ ] The hyperfine test table in `benchmarks.rs` takes spins and moments from the table. Its
  measured A values stay where they are. If a benchmark then fails, stop and report the old and
  new moment and the size of the change.

### Task 2: library function

**Files:** create `crates/fugu/src/hyperfine_a.rs` with tests; export from `lib.rs`.

**Interfaces:**

```rust
pub struct HyperfineAOutput {
    pub species: String, pub state: String,
    pub a_mhz: f64,                       // highest level of theory
    pub levels_of_theory: HyperfineAResult,
    pub nuclear: NuclearInputs,           // spin, mu_n, sigma, source, magnetization model
    pub stored_measurement: Option<StoredHyperfine>, // from atom data, with its source
}
pub fn hyperfine_a(species: &str, state: &str) -> Result<HyperfineAOutput, String>;
```

- [ ] Failing tests: 87Rb 5S1/2, 133Cs 6S1/2 and 133Cs 6P1/2 return a value whose sign matches
  the moment and whose Dirac-Fock level lies between 35 % and 95 % of the final value (a
  structural check that needs no measurement); 88Sr returns the two-valence error; 88Sr+ returns
  the spin-zero error; a state far outside the box returns the range error.
- [ ] Implement. Whether a species has one valence electron comes from its electron count and
  closed-shell structure as the Dirac-Fock solver already determines it. The basis parameters
  are those of the existing `dcb` path for the species, not new ones.
- [ ] Measure and report wall time and peak memory for 7Li 2S, 87Rb 5S, 133Cs 6S and 133Cs 8P.
  If one call takes more than two minutes, say so before going on; the scorecard needs about a
  hundred distinct states.

### Task 3: `fugu hyperfine`

**Files:** `crates/fugu-cli/src/main.rs`, CLI tests, the manual page generated by
`fugu reference`.

- [ ] `fugu hyperfine <species> <state> [--json]`. JSON fields: `a_mhz`, `levels_of_theory`
  (five named values), `bohr_weisskopf_rel_shift`, `rpa_converged`, `nuclear`, `stored`
  (`a_mhz`, `source`, `kind: "stored measurement"`) when atom data holds one, and `b_mhz: null`
  with `b_reason: "quadrupole operator not implemented"`.
- [ ] Tests for the JSON shape, for each error text, and that `stored` never equals the value
  printed as `a_mhz` by construction (they come from different code paths).

### Task 4: F is checked

**Files:** the state-label parser and the alkali level code; tests.

Today `level 87Rb 20S1/2_F1` and `_F2` return the same energy, and `level 87Sr 50_F4` returns a
level although no such F exists.

- [ ] Failing tests, then implement one rule in the parser: F must lie between `|I - J|` and
  `I + J` in integer steps, with I from the nuclear table. Otherwise an error naming the allowed
  values.
- [ ] An alkali level with a valid F uses the hyperfine shift `A/2 * (F(F+1) - I(I+1) - J(J+1))`
  with A from the stored measurement when the state has one, else from `hyperfine_a`. When
  neither is available the command errors with "no hyperfine constant for this state; give the
  state without F for the centre of gravity". The output says which A it used.
- [ ] `make ground-truth`. Rows that change from a value to an error are expected. List each with
  its mapping; do not remap them in this task.

### Task 5: score the rows

**Files:** `tools/ground_truth_map.py` and its tests, every `<El>.fugu.json` that gains mappings,
regenerated snapshots and scorecards.

- [ ] The test harness runs each distinct command once per run and reuses the output. Add this
  as a general cache keyed by the command, with a test.
- [ ] Generator rule for `hyperfine_constant` rows of constant A whose species is in fugu's
  catalog and has one valence electron: `hyperfine <species> <state>`, value `a_mhz`, unit MHz
  through the unit table. Rows for B and C, for two-valence species, and for isotopes outside
  the catalog go to `not_available` with the reason.
- [ ] `hyperfine_splitting` rows of a J = 1/2 state map through an expression,
  `(I + 1/2) * a_mhz`, with I written as a number in the expression by the generator from the
  nuclear table. Intervals of states with J above 1/2 need B and stay `not_available`.
- [ ] Regenerate. Report against the previous snapshots must show no regression on rows that
  existed before.

### Task 6: rows whose species has no mass number

**Files:** `tools/ground_truth_map.py` and tests, `<El>.fugu.json`, regenerated snapshots.

Step 1 of the gap stopped here because fugu held no abundances: 479 rows wait for them.

- [ ] The generator takes the reference isotope of an element from `atoms/nuclear.json`: the
  isotope of highest natural abundance that fugu's catalog holds. An element with no abundance
  in the table has no reference isotope and its rows stay unreviewed.
- [ ] Apply the rule of step 1 (unit is not a frequency, an energy or a wavelength, and the
  quantity is not a quantum defect) and map the proposed rows whose command already exists for
  the same quantity. Regenerate. Report rows mapped per quantity with median `r` and share
  within 3.

## Final message, per task

Files changed, tests added, the evidence. Task 1: every disagreement between atom files, old
tables and the nuclear table. Task 2: the timing table. Task 5: rows mapped and judged, median
`r`, share within 3, and a table per element and state type (ground, low-lying S, P1/2, P3/2, D)
of the median relative miss in percent at each of the five levels of theory, so the reviewer can
see what each level of theory buys. Exit codes and last lines of `make ground-truth` and
`make check`. Anything you could not do, plainly.
