# Catalog Atomic-Property Data Sheets Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the qubit-oriented catalog with per-species atomic-property data sheets (Levels, Transitions, Polarizability, Rydberg series), every value fugu-computed with ±σ, a method tag, and a cited bracketed reference when the reference is more accurate.

**Architecture:** A new `crates/fugu-cli/src/datasheet/` module builds typed `Cell`s by calling the same library functions and uncertainty models the CLI commands use; `fugu catalog-export` writes the new JSON + CSV bundle; `pages/catalog.html` renders it. Each cell records the equivalent CLI command and JSON path; an integration test re-runs a sample of those commands and checks the values match.

**Tech Stack:** Rust (fugu, fugu-cli, rayon, serde_json), vanilla JS page, Python site builder + pytest, Node for the catalog JS tests, GitHub Actions.

**Spec:** `docs/superpowers/specs/2026-12-06-catalog-atom-properties-design.md`

## Global Constraints

- Primary value is always fugu's own computed value; a mode that returns a measured input unchanged (`method == "calibrated_anchor"`, divalent `low_n_levels_cm` energies, NIST transition wavelengths) is never a primary cell.
- Method tag is `ab_initio` or `semi_empirical`. `semi_empirical` = anything that uses measured energies, quantum defects, MQDT fits, or calibrated Brueckner scaling (`calibrate_brueckner = true`) as input. `ab_initio` = `level_ab_initio_dfcp`, zero-shot CI+RPA (`magic_wavelength_zero_shot_nm`, `e_1p1_cm`, `e_3p0_cm`, `alpha0_*` from an uncalibrated solve), and `ab_initio_*` method strings.
- Bracket iff reference σ is present AND fugu σ is present AND reference σ < fugu σ. Cells with no fugu σ show `σ n/a` and are never bracketed.
- Every bracket has a citation; citations containing `ARC` or `PairInteraction`/`pairinteraction` (word match, case-insensitive) are rejected at load.
- Same four sections for every class; ions get no Rydberg section. Divalent polarizabilities only for ¹S₀ and ³P₀.
- 138Ba: CI path only if `solve_divalent_ci_rpa_cached` accepts Z=56 and `ci_rpa_pol_unc` returns a finite σ; otherwise omit its clock cells (never fall back to lookups).
- Build time: warm local `make catalog` ≤ 10 min; cold CI ≤ 30 min. If over, Rydberg tables use n step 5 (30, 35, …, 100).
- `fugu-wasm` crate and its CI smoke test are not modified.
- Existing `make pages-test`, `cargo fmt --check`, `cargo clippy -D warnings`, and CLI tests stay green.

## Review Focus

1. A species where the ab initio solver fails for some state (returns `None`/positive eigenvalue) — the row must be omitted with a recorded reason, not crash the whole export or show 0.
2. Reference present but fugu σ missing (`σ n/a`) — no bracket, reference still in JSON under `reference`.
3. Divalent odd isotopes (87Sr, 171Yb, 173Yb) — Rydberg series must use the hyperfine (F) series path where the even-isotope (L,S,J) path is wrong; at minimum must not silently reuse even-isotope numbers.
4. CSV consumers: values with commas/unicode in labels (`5s5p ³P₀`, citations with commas) must be properly quoted.
5. An old cached `_site/catalog/*.json` with the previous schema loaded by the new page must show an empty-state message, not a JS exception.

---

### Task 1: Cell model, method classification, bracket rule, reference loader

**Files:**
- Create: `crates/fugu-cli/src/datasheet/mod.rs`, `crates/fugu-cli/src/datasheet/cell.rs`, `crates/fugu-cli/src/datasheet/refs.rs`
- Create: `atoms/refs/catalog_refs.json`
- Modify: `crates/fugu-cli/src/main.rs` (add `mod datasheet;`)

**Interfaces:**
- Produces:
  - `enum Method { AbInitio, SemiEmpirical }` (serde `snake_case`)
  - `fn classify_method(method: &str) -> Option<Method>` — `None` for input echoes (`"calibrated_anchor"`).
  - `struct Reference { value: f64, unc: Option<f64>, citation: String }`
  - `struct Cell { key: String, value: f64, unc: Option<f64>, unit: String, method: Method, cmd: String, json_path: String, reference: Option<Reference>, bracket: bool }`
  - `fn Cell::with_reference(self, r: Option<Reference>) -> Cell` — sets `reference` always, `bracket` per the Global rule.
  - `struct RefTable` with `fn load(path: &Path) -> Result<RefTable>` and `fn get(&self, species: &str, key: &str) -> Option<Reference>`.
  - Row-key convention used by all later tasks: `"<section>.<state-or-transition>.<quantity>"`, e.g. `levels.5P3/2.binding_energy_cm`, `transitions.5S1/2-5P3/2.reduced_e1_ea0`, `pol.5S1/2.alpha_scalar_au@1064`, `rydberg.S1/2.70.c6_ghz_um6`.

- [ ] **Step 1: Write failing unit tests in `cell.rs` / `refs.rs`**

```rust
#[test] fn classify_input_echo_is_none() { assert_eq!(classify_method("calibrated_anchor"), None); }
#[test] fn classify_ab_initio() { assert_eq!(classify_method("ab_initio_brueckner_fedvr"), Some(Method::AbInitio)); }
#[test] fn classify_ritz_is_semi() { assert_eq!(classify_method("calibrated_ritz_rmu"), Some(Method::SemiEmpirical)); }
#[test] fn bracket_when_ref_more_accurate() {
    let c = cell(817.22, Some(0.4)).with_reference(Some(r(813.428, Some(0.0005), "Ludlow 2006")));
    assert!(c.bracket);
}
#[test] fn no_bracket_when_ref_less_accurate() { /* ref unc 1.0 > 0.4 */ assert!(!c.bracket); }
#[test] fn no_bracket_without_fugu_sigma() { /* unc None */ assert!(!c.bracket && c.reference.is_some()); }
#[test] fn no_bracket_without_ref_sigma() { /* ref unc None */ assert!(!c.bracket); }
#[test] fn refs_reject_circular_citation() { /* "ARC 3.10 table" -> load() Err */ }
#[test] fn refs_allow_word_containing_arc() { /* "Search for dark matter" must load */ }
```

- [ ] **Step 2: Run** `cargo test -p fugu-cli --bin fugu datasheet` — Expected: FAIL (module missing).
- [ ] **Step 3: Implement.** `catalog_refs.json` schema: `{ "<species>": { "<row key>": {"value", "unc", "citation"} } }`. Seed it with the measured values already in `benchmarks/precision_rows.json` that map to catalog row keys (Rb/Cs/Li α₀, tune-outs, Sr/Yb magic, D-line reduced dipoles, Sr ³P₀ lifetime), each copied with its citation and `ref_unc`. NIST level energies are *not* stored here; Task 2 derives them from the calibrated level + `alkali_level_unc`.
- [ ] **Step 4: Run** the same command — Expected: PASS.
- [ ] **Step 5: Commit** `feat(datasheet): cell model, method tags, bracket rule, cited reference table`.

### Task 2: Levels and Transitions for alkalis and ions

**Files:**
- Create: `crates/fugu-cli/src/datasheet/one_valence.rs`
- Test: unit tests in that file

**Interfaces:**
- Consumes: Task 1 `Cell`, `RefTable`, `classify_method`.
- Produces: `fn one_valence_levels(atom: &AlkaliAtom, refs: &RefTable) -> Vec<LevelRow>` and `fn one_valence_transitions(atom: &AlkaliAtom, refs: &RefTable) -> Vec<TransitionRow>`; `struct LevelRow { state: String, cells: Vec<Cell>, omitted: Vec<(String, String)> }` (quantity, reason); `struct TransitionRow { lower: String, upper: String, multipole: String, wavelength_nm: f64 /* row label, not a Cell */, cells: Vec<Cell> }`.

Level set: every state in `atom.data.quantum_defects.low_n_anchors` with l ≤ 2. Per state: binding energy via `atom.level_ab_initio_dfcp(n,l,j)` (cmd `fugu level <sp> <state> --ab-initio --json`, path `binding_energy_cm`, σ from `alkali_level_unc`), bracket reference = calibrated `atom.level(n,l,j)` value with its `alkali_level_unc` σ, citation = the anchor's source tag from `atoms/<sp>.json`. Lifetime (T=0) via the Lifetime command path (`semi_empirical`, path `tau_radiative_us`). Transitions: all E1 pairs among the level set with Δl = 1 where the lower state is the ground or lowest P/D, plus E2 ground→lowest D; cells `reduced_e1_ea0` / `reduced_e2_ea02`, `einstein_a_s_inv`, `linewidth_mhz` = A/2π·1e-6 (σ propagated from A), `branching_ratio` from the upper state's lifetime decay channels (σ n/a). All tagged `semi_empirical` (calibrated Brueckner). Alkali g_J is omitted (textbook value, not a fugu computation).

- [ ] **Step 1: Failing tests** (run against real `87Rb` and `40Ca+` data):

```rust
#[test] fn rb_levels_have_ab_initio_primary_and_nist_bracket() {
    let rows = one_valence_levels(&rb(), &refs());
    let p32 = rows.iter().find(|r| r.state == "5P3/2").unwrap();
    let e = p32.cells.iter().find(|c| c.key.ends_with("binding_energy_cm")).unwrap();
    assert_eq!(e.method, Method::AbInitio);
    assert!(e.bracket);                                   // NIST σ ≪ ab initio σ
    assert!((e.reference.as_ref().unwrap().value - 12816.55).abs() > 0.0); // ref present
    assert!(e.cmd.contains("--ab-initio"));
}
#[test] fn rb_d2_transition_present() { /* 5S1/2-5P3/2, wavelength_nm within 0.01 of 780.24, reduced_e1 ≈ 5.97 ± 0.05 */ }
#[test] fn ca_ion_has_e2_ground_to_3d() { /* 4S1/2-3D5/2 multipole "e2" exists */ }
#[test] fn no_cell_is_input_echo() { /* no cell value equals calibrated anchor binding energy exactly */ }
```

- [ ] **Step 2: Run** `cargo test -p fugu-cli --bin fugu one_valence` — Expected: FAIL.
- [ ] **Step 3: Implement.** If the ab initio level returns no bound state, push to `omitted` with reason `"ab initio solver: no bound state"`.
- [ ] **Step 4: Run** — Expected: PASS.
- [ ] **Step 5: Commit** `feat(datasheet): ab initio levels and transitions for one-valence species`.

### Task 3: Polarizability section for alkalis and ions

**Files:** Create `crates/fugu-cli/src/datasheet/polarizability.rs` (tests inline).

**Interfaces:**
- Produces: `fn one_valence_pol(atom: &AlkaliAtom, refs: &RefTable) -> PolSection`; `struct PolSection { cells: Vec<Cell>, curve: Vec<(f64, f64, Option<f64>)>, markers: Vec<Marker> }` with `Marker { kind: "tune_out"|"magic", wavelength_nm: f64 }`.

Cells: ground state α scalar (and tensor if nonzero) at static and at each of 532, 780, 813, 852, 1064 nm that is not within 2 nm of a resonance used by the atom (cmd `fugu pol <sp> <ground> --wavelength <λ> --json`, path `alpha_scalar_au`, σ from `polarizability_unc`); same for the lowest P3/2 state statically; tune-out via `find_tune_out_nm` (cmd `fugu tuneout <sp> --json`). Curve: reuse the existing 500–1100 nm grid from the current export. All `semi_empirical`.

- [ ] **Step 1: Failing tests:** 87Rb static α key `pol.5S1/2.alpha_scalar_au@0` ≈ 319.7 ± 2, has Gregoire reference from Task 1 seed; 87Rb tune-out ≈ 790.03 nm, marker present; 40Ca+ has no tensor cell for 4S1/2.
- [ ] **Step 2: Run** `cargo test -p fugu-cli --bin fugu polarizability` — FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** — PASS.
- [ ] **Step 5: Commit** `feat(datasheet): polarizability, tune-out, and α(λ) curve section`.

### Task 4: Divalent Levels, Transitions, Polarizability via zero-shot CI+RPA

**Files:** Create `crates/fugu-cli/src/datasheet/divalent.rs` (tests inline).

**Interfaces:**
- Consumes: Tasks 1–3 types.
- Produces: `fn divalent_sections(data: &AtomData, cache: Option<&Path>, refs: &RefTable) -> Result<(Vec<LevelRow>, Vec<TransitionRow>, PolSection)>`.

Uses `solve_divalent_ci_rpa_cached(z, true, None, cache)` (zero-shot: `None` levels). Levels: ¹P₁ (`e_1p1_cm`) and ³P₀ (`e_3p0_cm`) energies above ground, `ab_initio`; bracket reference = NIST from `low_n_levels_cm` with σ = 0.01 cm⁻¹, citation `NIST ASD`. Other low-lying states listed in `low_n_levels_cm` appear with lifetime (`DivalentAtom::compute_lifetime`, `semi_empirical`) and Landé g_J (`DivalentLevel.lande_gj`, `semi_empirical`, σ n/a) and `omitted = [("energy", "input value (NIST); no ab initio mode")]`. Transitions: ¹S₀–¹P₁ reduced dipole `d_1s0_1p1_au` (`ab_initio`), plus `top_3p0_transitions`. Polarizability: `alpha0_1s0_au`, `alpha0_3p0_au` static and at 813/1064 nm via `dynamic_pol_au`, σ from `ci_rpa_pol_unc`; magic = `magic_wavelength_zero_shot_nm` (cmd `fugu tuneout <sp> --ab-initio-ci --zero-shot --json`), σ from `ci_rpa_magic_unc(&ci, false)`, bracket ref from Task 1 seed (Ludlow / Yb measured magic). 138Ba per Global rule; record the outcome as a ledger ruling.

- [ ] **Step 1: Failing tests:** 88Sr magic cell `ab_initio`, value within 5 nm of 817.22, bracket to 813.428 with Ludlow citation; 88Sr `levels.5_3P1` has energy in `omitted` and a lifetime cell; 174Yb has `pol.6_1S0.alpha_scalar_au@0` with finite σ; 138Ba either has full CI cells or has no clock cells at all (assert not mixed).
- [ ] **Step 2: Run** `cargo test --release -p fugu-cli --bin fugu divalent` — FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** — PASS.
- [ ] **Step 5: Commit** `feat(datasheet): zero-shot CI+RPA divalent levels, lines, and clock polarizability`.

### Task 5: Rydberg series tables

**Files:** Create `crates/fugu-cli/src/datasheet/rydberg.rs` (tests inline).

**Interfaces:**
- Produces: `fn rydberg_series(data: &AtomData, cache: Option<&Path>, n_step: usize) -> Result<Vec<SeriesTable>>`; `struct SeriesTable { series: String, intermediate: String, rows: Vec<SeriesRow> }`; `struct SeriesRow { n: usize, cells: Vec<Cell> }`; plus `fn representative_pair_curve(...) -> Vec<(f64,f64)>` reusing the current export's 70S (alkali) / 60 ¹S₀ (divalent) pair curve.

Series: alkalis S1/2, P3/2, D5/2 (intermediate = lowest P3/2 for S/D, ground for P); even divalents ¹S₀, ³S₁, ¹D₂ (intermediate ¹P₁ for ¹S₀/¹D₂, ³P₁ for ³S₁); odd divalents use `HyperfineMqdtAtom` F-series for l = 0 only (`fugu series <sp> --l 0 --f <F>`), intermediate n/a. n = 30..=100 step `n_step`. Cells per n: binding energy, quantum defect, τ at 0 K and 300 K, reduced dipole to intermediate, C₆ (from the same pair path the `pair` command uses, σ from `alkali_pair_unc`/`divalent_pair_ext_unc`), static α. All `semi_empirical`. Per-n failures go to the row's omitted list.

- [ ] **Step 1: Failing tests:** 87Rb S1/2 n=70 C₆ ≈ 862.6 GHz·µm⁶ within 2%; `n_step=5` yields 15 rows; 88Sr ¹S₀ n=60 binding energy ≈ 34.0966 cm⁻¹ within 0.01; 171Yb series are F-series (label contains `F=`); ions return empty.
- [ ] **Step 2: Run** `cargo test --release -p fugu-cli --bin fugu rydberg` — FAIL.
- [ ] **Step 3: Implement**, parallelizing over (series, n) with rayon.
- [ ] **Step 4: Run** — PASS.
- [ ] **Step 5: Commit** `feat(datasheet): Rydberg series tables with lifetimes, dipoles, and C6`.

### Task 6: Wire `catalog-export` to the new bundle; CSV; reproduction test

**Files:**
- Modify: `crates/fugu-cli/src/main.rs` (`CatalogExport` gains `--n-step <usize>` default 1; handler body replaced by `datasheet::export(out_dir, species, n_step, cache)`; the old record-building code is deleted)
- Create: `crates/fugu-cli/src/datasheet/export.rs`
- Modify: `crates/fugu-cli/tests/cli.rs` (replace `cli_catalog_export_emits_pulse_forster_and_uncertainties`)

**Interfaces:**
- Produces on disk: `catalog.json` `{schema: "datasheet-v1", fugu_version, commit, generated, species: [summary…]}`; `<file>.json` per species `{species, class, header{Z, mass, I, z_net}, levels, transitions, polarizability, rydberg, pair_curve}`; `<file>-levels.csv`, `-transitions.csv`, `-polarizability.csv`, `-rydberg.csv` with columns `key,label,value,unc,unit,method,reference_value,reference_unc,citation,bracket,cmd` (RFC 4180 quoting). File stem keeps the current `+`→`p` convention. `summary` per species carries the comparison-table fields (Task 7).

- [ ] **Step 1: Failing CLI tests:**

```rust
#[test] fn catalog_export_writes_datasheet_v1() { /* 87Rb,88Sr,40Ca+ --n-step 10; schema == "datasheet-v1"; 40Ca+ has no "rydberg" entries; no key contains "coherence"|"raman"|"cooling"|"breit_rabi" */ }
#[test] fn catalog_csv_quotes_commas() { /* a citation with a comma round-trips via a CSV parse of 87Rb-polarizability.csv */ }
#[test] fn catalog_cells_reproduce_via_cli() {
    // for up to 12 cells sampled deterministically (every k-th) from 87Rb and 88Sr:
    // run cell.cmd (split on spaces, drop leading "fugu"), read json_path, assert |Δ| ≤ 1e-9·max(1,|v|)
}
```

- [ ] **Step 2: Run** `cargo test --release -p fugu-cli --test cli catalog` — FAIL.
- [ ] **Step 3: Implement.** Commit hash from `FUGU_COMMIT` env var if set, else `git rev-parse --short HEAD`, else `"unknown"`.
- [ ] **Step 4: Run** — PASS. Then time `fugu catalog-export --species all` warm and record in the ledger; if > 10 min, set the Makefile/build.py default `--n-step 5` (ledger ruling).
- [ ] **Step 5: Commit** `feat(cli): catalog-export emits atomic-property data sheets (datasheet-v1)`.

### Task 7: Catalog page rewrite

**Files:**
- Modify: `pages/catalog.html`
- Modify: `pages/build.py` (pass `--n-step` if Task 6 ruled it; copy CSVs)
- Test: `pages/tests/test_catalog_plot.py` (extend), create `pages/tests/test_catalog_datasheet.py`

**Interfaces:**
- Consumes: Task 6 JSON/CSV.
- Produces (JS, exported for Node tests the same way `renderLinePlot` is): `renderCell(cell) -> string`, `renderSpecies(sp) -> string`, `renderCompare(rows) -> string`.

Tabs become: **Levels · Transitions · Polarizability · Rydberg series · Downloads & CLI · Live calculator**. `renderCell` output: `value(σ)` in parenthesis notation, then `<span class="tag ab">ab initio</span>` or `<span class="tag se">semi-empirical</span>`, then if `bracket`: `<span class="ref">[ref(σ); citation]</span>`; `σ n/a` when `unc` is null. Omitted quantities render as `—` with the reason as `title`. Rydberg tab: one table per series, the V(R) plot below. Polarizability tab: existing α(λ) plot with markers. Downloads tab: links to the four CSVs + JSON, and each table row's `cmd` in a copy button. Compare view columns: ground α₀(0), tune-out or magic λ, principal-line reduced dipole, lowest-P lifetime, C₆ at n=70 (alkali) / 60 (divalent). Live calculator: the request menu lists only `pol`, `rydberg_state`, `pair` (and their existing divalent variants); `coherence`, `breit_rabi`, `raman_gate`, `two_photon` removed from the UI only. Remove all cooling/qubit/pulse/Förster/overlap cards and the long prose basis paragraphs (keep one-line method note per section). Old-schema JSON (no `schema` key) → empty-state message.

- [ ] **Step 1: Failing tests** (Node via the existing harness): `renderCell` with bracket produces `[813.4280(5); Ludlow` and `ab initio`; with `unc: null` produces `σ n/a` and no `[`; `renderSpecies` of a 40Ca+ fixture has no "Rydberg series" table; old-schema fixture renders the empty-state string; built `_site/catalog/index.html` (pytest) contains none of `Raman`, `Breit`, `MOT`, `Coherence`.
- [ ] **Step 2: Run** `make pages-test` — FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `make pages-test` — PASS; build with `python3 pages/build.py` and screenshot 87Rb, 88Sr, 40Ca+ at 1280 px.
- [ ] **Step 5: Commit** `feat(pages): catalog renders atomic-property data sheets`.

### Task 8: CI cache, docs, final checks

**Files:** Modify `.github/workflows/pages.yml` (site job: `actions/cache@v4` on `~/.cache/fugu`, key `fugu-cache-${{ hashFiles('crates/fugu/src/ci_rpa.rs', 'crates/fugu/src/core_df.rs', 'atoms/*.json') }}`), `AGENTS.md` (catalog section: schema, refs file, frozen citation rule), `Makefile` (`catalog` target passes `--n-step` if ruled).

- [ ] **Step 1:** Add a pytest in `test_build.py` asserting `pages.yml` site job contains `actions/cache` with path `~/.cache/fugu` — run, FAIL.
- [ ] **Step 2:** Edit workflow/docs — run `make pages-test` — PASS.
- [ ] **Step 3:** Run `make check` — Expected: all green.
- [ ] **Step 4: Commit** `ci(pages): cache fugu cores and CI solutions; document datasheet catalog`.
