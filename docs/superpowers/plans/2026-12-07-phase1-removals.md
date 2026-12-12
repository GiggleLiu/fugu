# Phase 2 Removals Implementation Plan (formerly Phase 1, revised)

**Status:** revised after third-party audit. Execute **after** Phase 0 (correctness + paper pin `paper-2026-12` + `feat/website-precision` merge) and Phase 1 (tested DCB core).

**Goal:** Remove the `molecule`, `surface`, `coherence`, `raman-gate`, and `rabi` commands and the surface option of `pair`, with zero silent change to any surviving native or WASM output, zero lost atomic benchmarks, and green docs, WASM, and site CI.

**Architecture:** Each task removes one feature end to end: CLI variant and handler, library code, WASM request (including explicit rejection of retired payload fields), tests (relocating independent atomic benchmarks to surviving test suites), docs, and CI hooks. Before Task 1, freeze a machine-readable snapshot of surviving native and WASM outputs so parity is verified on full numerical precision, not just rounded display strings.

**Tech Stack:** Rust workspace (`crates/fugu`, `crates/fugu-cli`, `crates/fugu-wasm`), clap derive, Typst docs, `pages/build.py`, `pages/tests/`, `.github/workflows/pages.yml`.

**Spec:** `docs/note/autoresearch-problems.typ` (box "Decisions taken on 2026-12-07" and the Cut table). Program context: `docs/superpowers/plans/2026-12-07-polished-core-roadmap.md`.

## Global Constraints

- Base branch: `main` **after** tagging `paper-2026-12` at `04d348a1`, merging `feat/website-precision`, and landing Phase 0 + Phase 1 (`2026-12-07-phase0-correctness-and-core.md`).
- Run `make check` before every commit (`cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --release --workspace`).
- Do not fabricate numbers or loosen any physical benchmark tolerance. Every surviving reference and tolerance is copied unchanged.
- Keep machine-specific paths out of committed files.
- **Stay:** `cooling`, `breit-rabi`, `fit-mqdt`, and everything they call (`compute_cooling_properties`, `compute_breit_rabi`, `mqdt_fit.rs`, `breit_rabi_uncertainty`, and the `fit-mqdt` `verify` checks).
- **Stay in `crates/fugu/src/fields.rs`:** `clausius_mossotti`, `compute_stark_map`, `compute_zeeman_map`, `compute_bbr_photoionization_rate`, `compute_lifetime`, `compute_single_photon_drive`, `single_atom_dressed_energy_au`, and their result structs.
- `fugu verify --all` must keep every surviving check passing (same check count before and after Phase 2).
- Note public Rust API removals (`molecule`, `surface`, `FieldGeometry3D::surface`, `solve_single_atom_3d_with_surface`, lab calculators) in release/migration notes and reference git tag `paper-2026-12` for paper reproduction.

## Review Focus

1. Calling any removed CLI subcommand exits non-zero with clap's `unrecognized subcommand` error.
2. Calling `fugu pair` with **either** `--surface-z-um` or `--surface-material` exits non-zero with clap's `unexpected argument` error.
3. Calling `fugu-wasm` with a removed `op` returns `{"ok": false, "error": ...}` (`unknown variant`), **and** calling `fugu-wasm` with `{"op":"pair", ..., "surface_z_um": 5}` or `{"op":"pair", ..., "surface_material": "gold"}` returns an error rather than silently running a free-space pair calculation.
4. Independent atomic benchmarks embedded inside removed calculator tests (`173Yb` `-207.4 / +113 Hz/G` magnetic slopes, `Cs` `427.45 +- 1 Hz/G^2` Breit-Rabi check, and Rb/Sr intermediate-state linewidths `1.42 MHz` and `6.065 MHz`) survive in atomic test suites with identical references and tolerances.
5. Machine-readable native + WASM parity snapshot matches before and after Phase 2.
6. `make check`, `make docs`, compiled WASM Node smoke, `pytest pages/tests`, and release-strict catalog assembly all pass from clean outputs.

---

### Task 1: Freeze parity snapshot and remove `molecule`

**Files:**
- Modify: `crates/fugu-cli/tests/cli.rs`
- Modify: `crates/fugu-cli/src/main.rs` (`Commands::Molecule` variant and match arm)
- Delete: `crates/fugu/src/molecule.rs`
- Modify: `crates/fugu/src/lib.rs` (`pub mod molecule` and its re-exports)
- Modify: `crates/fugu-wasm/src/lib.rs` (`Request::Molecule` variant, handler, dead Serde default helpers, and positive molecule test)
- Delete: `crates/fugu/tests/molecule_fermi_omont.rs`
- Modify: `crates/fugu/tests/physics.rs` (receives moved hydrogen test + `RydbergRadialCache` import)
- Modify: `crates/fugu/tests/surface_and_greens_dimers.rs` (remove Green-function dimer test AND all imports from deleted `molecule` module)

**Interfaces:**
- Produces: `fn run_raw(args: &[&str]) -> std::process::Output` and `cli_removed_commands_are_rejected` in `crates/fugu-cli/tests/cli.rs`.
- Produces: `removed_ops_return_the_unknown_op_error` in `crates/fugu-wasm/src/lib.rs`.

- [ ] **Step 1: Record full baselines.** Run `cargo build --release` and save:
  - `./target/release/fugu verify --all --json > target/verify_before.json`
  - Machine-readable JSON outputs for representative surviving CLI commands (`level`, `transition`, `lifetime`, `pol`, `pair` collinear + 3D + heteronuclear, `forster`, `stark`, `zeeman`, `breit-rabi`, `cooling`, `dcb`) into `target/parity_before.json`.
- [ ] **Step 2: Write failing CLI and WASM rejection tests** for `molecule`. Confirm both fail before deletion.
- [ ] **Step 3: Move the generic hydrogen test cleanly.** Move `test_rydberg_radial_wf_and_derivative_match_exact_hydrogen` **along with its `use fugu::numerov::RydbergRadialCache;` import** into `crates/fugu/tests/physics.rs`, then delete `crates/fugu/tests/molecule_fermi_omont.rs`.
- [ ] **Step 4: Delete molecule code and clean all callers.** Remove `Commands::Molecule`, `molecule.rs`, `lib.rs` exports, `Request::Molecule` + handler + any now-unused Serde default helpers (`default_r_min`, etc. under `-D warnings`), update/remove the positive WASM molecule test in `crates/fugu-wasm/src/lib.rs`, and remove both `test_regularized_coulomb_green_pole_cancellation_and_exact_dimers` and its `molecule::*` imports from `crates/fugu/tests/surface_and_greens_dimers.rs`.
- [ ] **Step 5: Run `make check` and commit.**

---

### Task 2: Remove `surface` and the surface option of `pair`

**Files:**
- Modify: `crates/fugu-cli/tests/cli.rs`
- Modify: `crates/fugu-cli/src/main.rs` (`Commands::Surface`; `surface_z_um` and `surface_material` on `Commands::Pair` and its handler)
- Delete: `crates/fugu/src/surface.rs`
- Modify: `crates/fugu/src/pair_3d.rs` (remove `surface` import, `FieldGeometry3D::surface`, both one-atom image shift and pair image-dipole Green tensor branches while preserving free-space rotation and azimuth handling, and `solve_single_atom_3d_with_surface`)
- Modify: `crates/fugu/tests/pair_3d_heteronuclear.rs` (remove `surface: None` from `FieldGeometry3D` literals)
- Modify: `crates/fugu/src/lib.rs`
- Modify: `crates/fugu-wasm/src/lib.rs` (`Request::Surface`, remove surface args on `Request::Pair` AND add `#[serde(deny_unknown_fields)]` on `Request` / `Request::Pair` so legacy `surface_z_um` / `surface_material` payloads fail loudly instead of silently executing free-space; remove/update positive WASM surface test)
- Delete: `crates/fugu/tests/surface_and_greens_dimers.rs`

- [ ] **Step 1: Add failing tests.**
  - Add `&["surface", "87Rb"]` to `cli_removed_commands_are_rejected`.
  - Add `cli_pair_rejects_surface_flags` testing **both** `--surface-z-um 5` and `--surface-material gold` on otherwise valid pair invocations.
  - Add `"surface"` to `removed_ops_return_the_unknown_op_error`.
  - Add `wasm_pair_rejects_retired_surface_fields` passing valid `{"op":"pair", ...}` JSON payloads containing `"surface_z_um": 5.0` and `"surface_material": "gold"` and asserting `v["ok"] == false` (with error naming the unknown field).
- [ ] **Step 2: Run separate cargo filters** (`cargo test -p fugu-cli cli_removed`, `cargo test -p fugu-cli cli_pair_rejects_surface_flags`, `cargo test -p fugu-wasm removed_ops`, `cargo test -p fugu-wasm wasm_pair_rejects_retired_surface_fields`) and confirm failures.
- [ ] **Step 3: Remove surface code and update all struct literals.** Clean `surface.rs`, `pair_3d.rs` (both one-atom image shift and two-atom image Green tensor, preserving free-space geometry rotation and azimuth invariance), `pair_3d_heteronuclear.rs`, `lib.rs`, `main.rs`, `fugu-wasm/src/lib.rs`, and `surface_and_greens_dimers.rs`.
- [ ] **Step 4: Verify pair numerical parity** against `target/parity_before.json` and `target/verify_before.json` (collinear, 3D non-collinear, heteronuclear, order-5, and `forster` values identical).
- [ ] **Step 5: Run `make check` and commit.**

---

### Task 3: Remove `coherence` (preserving magnetic benchmarks and updating CI)

**Files:**
- Modify: `crates/fugu-cli/tests/cli.rs`
- Modify: `crates/fugu-cli/src/main.rs` (`Commands::Coherence` and arm)
- Modify: `crates/fugu/src/fields.rs` (`TweezerCoherenceResult`, `raman_hyperfine_branching_clock`, `compute_hyperfine_tweezer_coherence`; extract the `Cs` `427.45 +- 1 Hz/G^2` Breit-Rabi benchmark into a surviving `cs133_breit_rabi_clock_quadratic_zeeman` test before deleting `rb87_and_cs133_tweezer_coherence_matches_benchmarks`)
- Modify: `crates/fugu/src/divalent.rs` (`DivalentCoherenceResult`, `compute_clock_tweezer_coherence`, `divalent_clock_tweezer_coherence_matches_sr_and_yb_benchmarks`; keep `divalent_cooling_matches_broad_and_narrow_mot_benchmarks`)
- Modify: `crates/fugu/tests/divalent_short_range_high_l.rs` (remove the `compute_clock_tweezer_coherence` call and any unused `div` binding, while preserving the `173Yb` `-207.4` and `+113 Hz/G` differential Zeeman/nuclear-g checks as direct atomic tests)
- Modify: `crates/fugu/src/lib.rs`
- Modify: `crates/fugu-wasm/src/lib.rs` (`Request::Coherence` and positive coherence test)
- Modify: `.github/workflows/pages.yml` (replace the Node WASM smoke check's `op: "coherence"` call with a numerical assertion on a surviving browser operation such as `polarizability` or `level` on `87Sr`/`87Rb`)

- [ ] **Step 1: Add failing CLI and WASM rejection tests** for `coherence`.
- [ ] **Step 2: Relocate `Cs` quadratic Zeeman (`427.45 +- 1 Hz/G^2`) and `173Yb` nuclear magnetic slopes (`-207.4`, `+113 Hz/G`)** into surviving atomic tests so zero physics benchmarks are lost.
- [ ] **Step 3: Remove coherence code and update `.github/workflows/pages.yml` and WASM tests.**
- [ ] **Step 4: Search leftovers across `crates`, `pages`, and `.github`** (`*.rs`, `*.py`, `*.html`, `*.yml`, excluding test fixtures and intentional exclusion lists).
- [ ] **Step 5: Run `make check` and commit.**

---

### Task 4: Remove `raman-gate`

**Files:**
- Modify: `crates/fugu-cli/tests/cli.rs`
- Modify: `crates/fugu-cli/src/main.rs` (`Commands::RamanGate` and arm)
- Modify: `crates/fugu/src/fields.rs` (`RamanGateResult`, `compute_raman_gate`; trim `rb87_cooling_breit_rabi_and_raman_gate_match_steck` to `rb87_cooling_and_breit_rabi_match_steck` keeping every cooling and Breit-Rabi assertion unchanged)
- Modify: `crates/fugu/src/lib.rs`
- Modify: `crates/fugu-wasm/src/lib.rs` (`Request::RamanGate`)

- [ ] **Step 1: Add failing CLI and WASM rejection tests** for `raman-gate` / `raman_gate`.
- [ ] **Step 2: Remove `raman-gate` code** while keeping `cooling`, `breit-rabi`, and `breit_rabi_uncertainty` intact.
- [ ] **Step 3: Search leftovers across `crates`, `pages`, and `.github`**, run `make check`, and commit.

---

### Task 5: Remove `rabi` and preserve wavelengths, magnitudes, and linewidths

**Files:**
- Modify: `crates/fugu-cli/tests/cli.rs`
- Modify: `crates/fugu-cli/src/main.rs` (`Commands::Rabi` and arm; re-express the `87Rb 5S-6P3/2-70S ladder` `verify` check through `compute_single_photon_drive` with `command: "transition"`, exact predicates `(w1 - 420.298).abs() < 0.02 && (w2 - 1012.79).abs() < 0.05`, and accurate displayed tolerance `"± 0.02 / ± 0.05 nm"`)
- Modify: `crates/fugu/src/fields.rs` (`TwoPhotonResult`, `compute_two_photon_rabi`)
- Modify: `crates/fugu/src/divalent.rs` (`DivalentAtom::compute_two_photon_rabi`)
- Modify: `crates/fugu/src/uncertainty.rs` (`RabiUncertainty`, `rabi_unc`, `divalent_rabi_unc`)
- Modify: `crates/fugu/src/lib.rs`
- Modify: `crates/fugu-wasm/src/lib.rs` (`Request::TwoPhoton`)
- Modify: `crates/fugu/tests/benchmarks.rs`, `crates/fugu/tests/physics.rs`, `crates/fugu/tests/roadmap_targets.rs`

- [ ] **Step 1: Add failing CLI and WASM rejection tests** for `rabi` / `two_photon`.
- [ ] **Step 2: Re-express the `verify` check** through `compute_single_photon_drive`, confirming identical wavelengths (`420.2989` and `1012.7944 nm`) and check count.
- [ ] **Step 3: Rewrite the three test files accurately:**
  - Compare `reduced_me_au.abs()` where references are magnitudes (`compute_single_photon_drive` returns signed `reduced_me_au`, e.g., `-0.01827727` on `6P3/2 -> 70S1/2`).
  - Use `DivalentAtom` transition methods (`divalent.rs:693`) for Sr checks instead of the alkali signature.
  - Preserve intermediate-state linewidth benchmarks (`1.42 MHz` within 5% for `87Rb 6P3/2` and `6.065 MHz` within 1.5% for `88Sr 5s5p 3P1` / `1P1` as applicable) using total zero-temperature radiative rate divided by `2 * pi * 1e6`.
  - Delete only beam-power/waist/detuning-dependent assertions (`omega1_mhz`, `omega2_mhz`, `omega_eff_mhz`, `pi_pulse_us`, `scatter_prob_per_pi`, light shifts).
- [ ] **Step 4: Remove `rabi` code, search leftovers across `crates`, `pages`, `.github`, run `make check`, and commit.**

---

### Task 6: Docs, tutorial, site, WASM smoke, and final acceptance

**Files:**
- Modify: `README.md` (remove `fugu molecule` and `fugu surface` examples; note `paper-2026-12` tag for archived paper commands)
- Modify: `docs/manual.typ` (remove dictionary entries, API table listings around line 217, and conformance listings around line 264 for removed commands)
- Modify: `docs/tutorial.typ` and `tools/make_tutorial.py` (remove `rabi` and `coherence` sections/runs cleanly while preserving interleaved lifetime, E2, and microwave examples)
- Modify: `docs/note/note.typ` (where removed commands are presented as live CLI commands)
- Modify: `pages/home.html`, `pages/build.py`, `pages/catalog.html` (remove any surviving blurbs/controls referencing deleted commands, keeping `pages/tests/test_catalog_datasheet.py`'s intentional exclusion checks intact)

- [ ] **Step 1: Verify numerical parity** against `target/verify_before.json` and `target/parity_before.json` (every surviving number matches before/after).
- [ ] **Step 2: Update docs, tutorial runner, and site copy.**
- [ ] **Step 3: Run full acceptance suite from clean outputs:**
  - `make check`
  - `./target/release/fugu verify --all`
  - `make docs` (all three Typst PDFs compile cleanly with zero missing `#out(...)` or dictionary errors)
  - `python3 -m pytest pages/tests`
  - Compiled `wasm32-unknown-unknown` build + Node smoke check exercising surviving operations AND verifying retired ops and retired `pair` surface fields return `{"ok": false, ...}`.
  - Release-strict catalog/site build verification (confirming `pages/build.py` release mode succeeds without missing-CSV warnings/errors).
- [ ] **Step 4: Run targeted leftover search** across `README.md`, `docs`, `pages`, `tools`, `.github` (excluding `docs/superpowers`, `autoresearch-problems`, intentional exclusion tests, and CLI rejection tests).
- [ ] **Step 5: Commit.**
