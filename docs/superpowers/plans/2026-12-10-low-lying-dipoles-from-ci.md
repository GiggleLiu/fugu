# Low-lying dipole elements of two-electron atoms from the CI table

> **For agentic workers:** execute task by task. Steps use checkbox (`- [ ]`) syntax.

**Goal:** `fugu transition`, `fugu lifetime` and every sum inside `DivalentAtom` use the
four-component CI amplitude for a pair of low-lying levels, so that Sr, Ca, Mg and Ba dipole
elements, lifetimes, decay rates and branching ratios are computed and not looked up.

**Architecture:** `dcb/divalent_e1.rs` already computes the amplitude table (`solve_low_n_e1`,
report `docs/superpowers/reports/2026-12-08-divalent-low-n-e1-referee.md`). Nothing uses it.
`DivalentAtom::reduced_e1` becomes the single place that chooses the source of an amplitude, by
one rule for every species. The table is solved once per isotope and cached on disk.

**Spec:** `docs/superpowers/specs/2026-12-09-validation-phase2-design.md`, sections "The target",
"Design principles" and WP3 "Sr and Yb decay". This plan replaces Tasks 4 and 5 of
`docs/superpowers/plans/2026-12-08-divalent-low-n-e1.md`, which were written before the target
changed. Where the two differ, this plan holds.

## Why

Today `reduced_e1` returns a hard-coded literature number for the two ground-state lines of five
atoms and a one-electron Coulomb integral for everything else. Against the frozen database:

| Sr quantity | Measured | fugu today | CI table (report) |
| --- | --- | --- | --- |
| 5s5p 3P0 to 5s6s 3S1 dipole | 1.970(17) | 1.354 | 1.954 |
| 5s6s 3S1 lifetime | 13.89(21) ns | 28.16 | 14.17 |
| 5s5p 1P1 to 5s4d 1D2 rate | 5.3(5)e3 /s | 138e3 | 8.0e3 |
| 5s4d 1D2 lifetime | 412(10) us | no answer | 319 |
| 5s2 1S0 to 5s5p 3P1 dipole | 0.15102(15) | 0.158 (stored) | 0.1493 |

## Global constraints

- Read `AGENTS.md`. No git writes; the reviewer commits. Do not loosen an existing tolerance. Do
  not edit `benchmarks/precision_rows.json`, `benchmarks/divalent_low_n_e1_referee.json`, or any
  of `benchmarks/ground_truth/<El>.json`, `MANIFEST.json`, `ERRATA.md`, `left_out.json`,
  `known_disagreements.json`, `settled_disagreements.json`, `partial_uncertainty.json`.
- One rule for all species. No branch on an atom, a state or a row in new code. Do not add an
  entry to `low_lying_resonance_e1` and do not add a Z to the list in `solve_low_n_e1`.
- No literature amplitude enters the source. Reference values in tests are rows of the frozen
  database, copied digit for digit, with the row id in a comment.
- No tuning. `LowNE1Config::default()` stays as it is. If a test of this plan fails on the
  physics, report the number and stop on that task.
- fugu states no error bar it cannot back (spec, "Available / Not available").
- This run shares the machine with another build. Use `-j 3`. Run only the tests named here.
  Never run `make check`, `make ground-truth` or the whole workspace suite. One CI solve takes
  about 46 s and 1.8 GB, so every test file solves each table once (a `OnceLock`) and tests that
  need two species run in sequence.

## Review focus

1. A consumer mixes CI and Coulomb amplitudes with inconsistent signs and a Stark map changes.
   Expected: one phase convention, tested in Task 1.
2. A CLI call recomputes the table every time (46 s per row of the ground-truth run). Expected:
   disk cache hit, tested in Task 1, and the ground-truth harness uses a writable cache folder.
3. A row passes because fugu echoes a stored literature number. Expected: such a row is
   information only, by a flag in fugu's output, Task 3.
4. A Rydberg value changes. Expected: bit-for-bit unchanged, tested in Task 1.
5. A species whose table cannot be solved (Yb) silently loses its lines. Expected: unchanged
   values and the source named in the output, tested in Task 1.

---

### Task 1: one source rule in `DivalentAtom::reduced_e1`

**Files:** modify `crates/fugu/src/dcb/divalent_e1.rs`, `crates/fugu/src/divalent.rs`,
`crates/fugu/src/lib.rs`; create `crates/fugu/tests/divalent_e1_dispatch.rs`.

**Interfaces produced:**

```rust
// dcb/divalent_e1.rs
/// True when the table can be solved for this nuclear charge. The single place that knows.
pub fn low_n_e1_supported(z: u32) -> bool;
pub fn solve_low_n_e1_cached(
    z: u32, mass_number: u32,
    low_n_levels_cm: Option<&BTreeMap<String, f64>>,
    cfg: &LowNE1Config, cache_dir: Option<&Path>,
) -> Result<LowNE1Table, String>;

// divalent.rs
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum E1Source { Ci, StoredLiterature, Coulomb, CoulombLowLevel }

impl DivalentAtom {
    pub fn with_cache_dir(self, dir: Option<PathBuf>) -> Self;
    pub fn e1_source(&self, lv1: &DivalentLevel, lv2: &DivalentLevel) -> E1Source;
}
```

The rule, in this order, after the existing selection-rule check:

1. `Ci`. Both levels carry a label of the catalog list `mqdt.low_n_levels_cm` and the table has
   the pair. The table is solved lazily, once per `DivalentAtom` (`OnceLock`), through the disk
   cache. A table that cannot be solved (unsupported charge, solver error) is `None`, the rule
   falls through, and the reason is kept for the output of Task 2.
2. `StoredLiterature`. `low_lying_resonance_e1` has the pair. Its value is unchanged.
3. `CoulombLowLevel`. At least one level carries a catalog low-n label. Value is the existing
   Coulomb integral, unchanged.
4. `Coulomb`. Everything else, unchanged.

Phase convention: the sign of a CI eigenvector is arbitrary, the Coulomb path has a fixed
convention, and some consumers (the Stark and Zeeman maps) diagonalize matrices built from signed
amplitudes of both kinds. The value returned for `Ci` is the CI magnitude with the sign of the
Coulomb-path value of the same pair, and positive when that value is zero. Say this in the doc
comment of `reduced_e1`.

After the rule is in, delete from `low_lying_resonance_e1` every entry that can no longer be
reached because the species has a table (`low_n_e1_supported`). Entries of species without a
table stay, untouched.

The cache file is `divalent_low_n_e1_v1_z{Z}_a{A}_{fnv1a of config and levels}.json` in the
directory given. A file that fails to parse is ignored and rewritten. `DivalentAtom::new` uses
`crate::core_df::default_cache_dir()`; `new_data_free` uses no cache directory.

- [ ] **Step 1: failing tests** in `crates/fugu/tests/divalent_e1_dispatch.rs`. Reference values
  are these rows of `benchmarks/ground_truth/Sr.json`; read value and sigma from the file in the
  test, do not retype them.

```rust
// one shared 88Sr atom with a temporary cache directory
#[test] fn sr_sources()
    // (5_3P0, 6_3S1) Ci; (5_1S0, 5_1P1) Ci; (5_1S0, 5_3P1) Ci; (4_1D2, 5_1P1) Ci;
    // (5_3P2, 7_3S1) CoulombLowLevel; (40_3S1, 41_3P0) Coulomb
#[test] fn sr_triplet_dipoles_match_the_database()
    // rows sr88.reduced_e1.5s5p_3p{0,1,2}-5s6s_3s1 and sr88.reduced_e1.5s2_1s0-5s5p_1p1:
    // |reduced_e1| within 3 sigma of the row
#[test] fn sr_3s1_lifetime_matches_the_database()
    // row sr88.lifetime.5s6s_3s1.table8: compute_lifetime(6,0,1,1.0,0.0) within 3 sigma
#[test] fn sr_1d2_has_a_lifetime()
    // compute_lifetime(4,2,0,2.0,0.0) is Ok, finite, positive, and lists 5_3P1 and 5_3P2
#[test] fn sr_1p1_decays_to_the_d_levels()
    // compute_lifetime(5,1,0,1.0,0.0) lists 4_1D2, 4_3D1 and 4_3D2 with positive rates
#[test] fn ci_sign_follows_the_coulomb_convention()
    // for every Ci pair of 88Sr whose Coulomb-path value is nonzero, the signs agree
#[test] fn rydberg_and_mixed_values_are_bitwise_unchanged()
    // (5_3P2, 7_3S1), (40_3S1, 41_3P0), (5_1P1, 30_1D2): capture the literals from the
    // release binary of HEAD before editing and assert to_bits equality
#[test] fn cache_roundtrip_and_corruption()
    // second solve_low_n_e1_cached under 2 s with an equal table; truncate the file,
    // it is recomputed and rewritten
#[test] fn species_without_a_table_keep_their_values()
    // 174Yb: (6_1S0, 6_1P1) and (6_1S0, 6_3P1) are StoredLiterature with bitwise the old values
#[test] fn stored_table_has_no_entry_a_table_replaces()
    // for every divalent species in the catalog with low_n_e1_supported(z): e1_source of the
    // ground to n 1P1 and n 3P1 pairs is never StoredLiterature
```

- [ ] **Step 2: run** `cargo test --release -j 3 -p fugu --test divalent_e1_dispatch`. Expected:
  compile errors for `E1Source`.
- [ ] **Step 3: implement.** Do not change `radial_e1_rydberg` or any caller's signature.
- [ ] **Step 4: run** the same test file, then `cargo test --release -j 3 -p fugu --test
  divalent_low_n_e1` and `cargo test --release -j 3 -p fugu divalent`. If an existing test
  asserts one of the deleted literature numbers, do not edit it. List it with old and new number
  in the report; the reviewer decides.

### Task 2: outputs name the source, and claim no error bar they cannot back

**Files:** modify `crates/fugu-cli/src/main.rs`, `crates/fugu/src/uncertainty.rs`,
`crates/fugu/src/fields.rs` if result structs live there, `crates/fugu-cli/tests/cli.rs`,
`docs/manual.typ`.

- `transition --json` gains `e1_source` (the enum) and `e1_note`: for `Ci` the basis and method
  in words, for `CoulombLowLevel` "one-electron Coulomb integral used for a low-lying level,
  outside its tested range", for `StoredLiterature` the citation already in the provenance, and
  the reason the table was not available when that is why the rule fell through.
- `lifetime --json`: every entry of `top_channels` gains `e1_source`.
- Both gain a top-level boolean `stored_literature`, true when the printed value depends on a
  `StoredLiterature` amplitude (for a lifetime: any channel that contributes to the rate).
- Uncertainty: for sources `Ci` and `CoulombLowLevel` the uncertainty fields of the amplitude,
  the rate and the lifetime are absent, with the sentence "uncertainty not available: no tested
  error model for this method". The fixed percentages stay for `Coulomb` only. No new constant.
- The human-readable output prints the source on one line.
- Manual: a short section "Where a two-electron dipole element comes from" with the rule of
  Task 1 and one example per source.

- [ ] Failing CLI tests first: `88Sr 5_3P0 6_3S1` reports `"e1_source": "ci"` and no uncertainty
  field; `88Sr lifetime 6_3S1 --temp 0` channels all `ci`, `stored_literature` false;
  `174Yb transition 6_1S0 6_1P1` reports `stored_literature` true; a Rydberg pair's JSON is
  unchanged except for the new keys.
- [ ] Implement, run `cargo test --release -j 3 -p fugu-cli --test cli`.

### Task 3: scoring follows the output

**Files:** modify `tools/ground_truth_map.py`, `crates/fugu-cli/tests/ground_truth/mod.rs`,
`pages/tests/test_ground_truth_map.py`, `benchmarks/ground_truth/README.md`, and the mapping
files `benchmarks/ground_truth/<El>.fugu.json` only through the generator or by the rule below.

- A row whose fugu output carries `stored_literature: true` is scored `info` with the reason
  "fugu returns a stored literature value". This is the only way a dipole, lifetime, decay-rate
  or branching row becomes information-only for this reason.
- The hand-written Sr mappings of classes `low_e1`, `low_decay`, `low_lifetime` and the
  branching rows carry `judge: false` on some rows. First list, for every such row, why it does
  not judge (stored value, a `cannot_judge` entry of the database, a theory row, something
  else). Then remove the flag where the only reason was that fugu echoed a stored or untrusted
  model value. A row that does not judge for a database reason stays as it is.
- The ground-truth harness passes a cache directory under the cargo target directory to every
  fugu call, so a table is solved once per isotope per build.
- Map the rows this change makes answerable and that the generator can express without a special
  case: lifetimes and decay rates of labelled low levels of Sr, Ca, Mg and Ba (for example
  `sr88.lifetime.5s4d_1d2`, `ca40.lifetime.4s4p_3p1.*`, `mg24.lifetime.3s3p_3p1.*`,
  `ba.decay_rate.6s6p_3p1-6s5d_3d1.*`). List rows you could not map and why.

- [ ] Failing mapper tests first (stored flag gives `info`; cache directory is passed).
- [ ] Implement. Regenerate mappings and score snapshots for Sr, Ca, Mg, Ba and Yb only, using
  the per-element entry point of the mapper or the harness, not `make ground-truth`.
- [ ] Do not touch `open_failures.json`. Write the candidate for these five elements to the
  working folder. The reviewer merges this branch with the other run and regenerates everything.

### Task 4: report

Write `docs/superpowers/reports/2026-12-10-low-lying-dipoles.md`, tables only plus one line of
context each:

- every scored row of Sr, Ca, Mg, Ba and Yb whose value or status changed: id, measured value and
  sigma, old value, new value, old r, new r, old and new status, `e1_source`;
- every row that moved from pass to fail or whose r grew, with the reason in one sentence. A row
  that passed only because fugu returned a stored literature number is such a reason; say which
  number;
- the Sr rows that still fail among dipole, lifetime, decay-rate and branching rows, grouped by
  source (`ci`, `coulomb_low_level`, `coulomb`), with median r per group;
- wall time and peak memory of the first and second call of `fugu lifetime 88Sr 6_3S1 --temp 0`.

## What this plan leaves out

- Lines to levels above the catalog's low-n list (5s6p, 5s5d, 5s7s, 4d5p, 5p2). The report of
  2026-12-08 shows the table is not converged there at the present box size.
- The basis-change diagnostic (`estimate_spread`), polarizabilities, tune-out wavelengths and C6
  from the table.
- A table for Yb, and a database-backed replacement for the two stored Yb numbers.
- E2 and M1 decay, so 5s5p 3P2 and 3P0 keep "no decay channel in the model".
