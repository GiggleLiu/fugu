# Phase 0 & Phase 1 Implementation Plan: Correctness, Paper Pin, and Tested DCB Core

**Goal:** Fix live silent physics and reference bugs on `main`, archive an immutable paper tag (`paper-2026-12` at `04d348a1`), merge `feat/website-precision`, and harden the four-component DCB engine's tests, `verify --all` coverage, convergence failure handling, and nuclear-radius sensitivity before any command removal begins.

**Tech Stack:** Rust workspace (`crates/fugu`, `crates/fugu-cli`, `crates/fugu-wasm`), Python (`tools/build_atoms_db.py`, `pages/tests/`), GitHub Actions (`.github/workflows/pages.yml`).

**Program context:** `docs/superpowers/plans/2026-12-07-polished-core-roadmap.md` (Phases 0 and 1).

## Global Constraints

- Tag `04d348a1` as `paper-2026-12` before creating any new commits on `main`.
- Run `make check` before every commit.
- Run `pytest pages/tests` after merging `feat/website-precision` and after any datasheet/benchmark edit.
- Do not fabricate numbers or loosen existing physical benchmark tolerances.
- Keep machine-specific paths out of committed files.

---

### Task 0.1: Tag paper commit and merge `feat/website-precision`

- [ ] **Step 1:** Create annotated tag `paper-2026-12` on `04d348a1` so the published paper reproduction revision stays permanently addressable.
- [ ] **Step 2:** Merge `feat/website-precision` (`dcb75ee`) into `main`, carefully resolving the single merge conflict in `crates/fugu-cli/src/main.rs` so both the `04d348a1` fixes (azimuthal dispatch, full-exchange RPA, AM2013 radii, `verify` references) and `feat/website-precision` (`datasheet/`, `fit-mqdt --train-n-max`, updated `AGENTS.md`, `Makefile`, `pages/`) are preserved intact.
- [ ] **Step 3:** Run `make check` and `python3 -m pytest pages/tests`. Confirm all tests pass.

---

### Task 0.2: Fix `87Rb 7S1/2` and `85Rb` Ritz convention, validity floor, and anchors

**Files:**
- Modify: `crates/fugu/src/atoms.rs` (`QuantumDefectTable`: optional `ritz_convention` and `n_min_by_series` with serde defaults for backward compatibility)
- Modify: `crates/fugu/src/alkali.rs` (`AlkaliAtom::level` Ritz evaluator supporting fixed `n - delta_0` Mack convention vs iterative `n - delta(n)`, enforcing `n_min`, and flagging out-of-domain extrapolation in `method` / uncertainty)
- Modify: `crates/fugu/src/uncertainty.rs` (do not claim 0.22 ppm Ritz precision on out-of-domain extrapolations)
- Modify: `atoms/87Rb.json`, `atoms/85Rb.json`
- Modify: `tools/build_atoms_db.py` (separate `85Rb` from `87Rb` Mack coefficients, remove fabricated `delta_4 = -1.8`, add measured NIST/Sansonetti low-`n` anchors including `7S1/2` = `7379.3738 cm^-1` for `87Rb` and `7379.3679 cm^-1` for `85Rb`, and record `n_min` and convention)
- Modify: `crates/fugu/tests/physics.rs` (add independent public-entry-point tests for `87Rb 7S1/2`, `87Rb 60S1/2`, `85Rb` distinctness, and out-of-domain Ritz behavior)

**Verification:**
- `fugu level 87Rb 7S1/2` matches Sansonetti/NIST (`7379.3738 cm^-1`, binding energy within `0.01 cm^-1`) instead of `7346.32 cm^-1`.
- `fugu level 87Rb 60S1/2` stays within Mack et al. (2011) accuracy (`< 1 MHz`).
- `85Rb` uses Mack et al. Table I / Li et al. `85Rb` coefficients rather than silently inheriting `87Rb`.
- Out-of-domain Ritz evaluation (e.g., an unanchored state below `n_min`) is explicitly flagged in `method` and carries conservative uncertainty rather than claiming 0.22 ppm.

---

### Task 0.3: Wire `174Yb 1S0` through the 6-channel Fano MQDT model in `DivalentAtom`

**Files:**
- Modify: `crates/fugu/src/divalent.rs` (`DivalentAtom` struct gains `s0_singlet` populated from `build_yb174_fano_model(rmu, 0, 0, 0.0)` and on-demand Fano root resolution for `n` outside the pre-solved `nu` window; `DivalentAtom::level` dispatches `(l=0, s=0, j=0)` to `s0_singlet` before single-series fallback)
- Modify: `crates/fugu/tests/divalent_short_range_high_l.rs` (add public-entry-point test asserting `174Yb 50_1S0` against Lehec et al. Table VIII `50390.582772 cm^-1` / defect `4.275615`, plus `30_1S0`, `40_1S0`, `60_1S0`, `80_1S0`, channel weights, series limit, and low-`n` `6_1S0`/`7_1S0` anchors)

**Verification:**
- `fugu level 174Yb 50_1S0` agrees with Lehec Table VIII (`50390.582772 cm^-1`) to `< 0.01 cm^-1` (`< 0.3 GHz`), eliminating the `-25.08 GHz` error across levels, dipoles, lifetimes, and pair calculations.

---

### Task 0.4: Fix Ginges-Berengut 2016 `d`-wave QED coefficients

**Files:**
- Modify: `crates/fugu/src/dcb/qed.rs` (`fg_a_coeff` and `fg_b_coeff` for `QedModel::GingesBerengut2016` at `l == 2`: `A_d = 0.0`, `B_d = 0.056 + 0.050 * za + 0.195 * za * za`, per Eq. (7) of Ginges & Berengut, PRA 93, 052509 (2016), arXiv:1603.09116; update unit test and add tabulated shift check for `l = 2` on a hydrogenic/alkali ion)

**Verification:**
- `FlambaumGinges2005` default stays bit-identical (preserving paper numbers).
- `GingesBerengut2016` matches Eq. (7) analytically and reproduces a comparable published `d`-wave QED shift.

---

### Task 0.5: Reconcile Rb `F=2` tune-out reference

**Files:**
- Modify: `benchmarks/precision_rows.json` (update `rb87_tuneout_f2` from `790.032388` to Leonard et al. erratum `790.032326`, `ref_unc: 3.2e-5`, citing PRA 92, 052501 (2015) + Erratum PRA 95, 059901 (2017))
- Check `pages/tests/` and `crates/fugu-cli/src/main.rs` for consistency.

---

### Task 1.1: Default DCB heavy representative and CI wiring

**Files:**
- Modify: `crates/fugu/tests/dcb_ccsdpt_and_bloch.rs` (add a fast default heavy-atom DCB test, e.g. `23Na` or `39K` at standard grid so `make check` exercises a multi-shell core in under ~10 s, keeping the 8-species Table V suite under `#[ignore]`)
- Modify: `.github/workflows/pages.yml` (ensure CI explicitly runs `dcb_ccsdpt_and_bloch` and `dcb_clock_open_core` rather than skipping them)

---

### Task 1.2: Add `dcb` rows to `verify --all`

**Files:**
- Modify: `crates/fugu-cli/src/main.rs` (`Commands::Verify`: add `dcb` rows for `7Li` ionization energy, D1/D2 reduced dipoles, and static polarizability to `verify --all`, reusing the reference definitions from `dcb_ccsdpt_and_bloch.rs` and labeling experimental vs theoretical sources; keep fast `fugu verify` unchanged in runtime)

---

### Task 1.3: Propagate production DCB convergence failures as errors

**Files:**
- Modify: `crates/fugu/src/dcb/all_order.rs` (record `converged: bool` and `final_residual: f64` cleanly on `CcsdCoreSolution` and `CcsdValenceSolution`, checking `final_residual.is_finite() && final_residual <= cfg.tol` rather than `iterations < max_iters`)
- Modify: `crates/fugu/src/dcb/sigma_inf.rs` (introduce `Tier1ConvergenceStatus` / `try_run_tier1_monovalent_ccsdpt` returning `anyhow::Result<MonovalentCcsdptSummary>` with explicit checks for SCF, core CC, all requested valence CC states, missing orbitals instead of silent `filter_map`, non-finite residuals, and RPA convergence; keep `run_tier1_monovalent_ccsdpt` reporting exact `ccsd_converged` without the `iterations < 24` off-by-one bug)
- Modify: `crates/fugu-cli/src/main.rs` (`Commands::Dcb` uses `try_run_tier1_monovalent_ccsdpt` and exits non-zero on convergence failure)
- Modify: `crates/fugu/tests/dcb_ccsdpt_and_bloch.rs` (add unit/integration tests for forced `max_iters = 1` failure, non-finite residual rejection, and exact last-iteration convergence)

---

### Task 1.4: Production nuclear-radius uncertainty propagation

**Files:**
- Modify: `crates/fugu/src/dcb/sigma_inf.rs` (add `compute_nuclear_radius_sensitivity_cm(df, z, a, z_net) -> Option<NuclearRadiusSensitivity>` using `default_r_rms_unc_fm` and matched-grid centered DF differences, and attach `Option<NuclearRadiusSensitivity>` to DCB CLI JSON/text output with explicit `None` when the isotope is absent from the AM2013 uncertainty table)
- Modify: `crates/fugu/tests/dcb_ccsdpt_and_bloch.rs` (test both a tabulated isotope like `87Rb`/`223Fr` returning `Some(...)` with physical sign and magnitude, and an un-tabulated synthetic isotope returning `None`)

---

### Task 1.5: Per-call-site dead-code audit in `dcb/`

- Audit `crates/fugu/src/dcb/*.rs` for genuinely unused items (`#[allow(dead_code)]` helpers with zero live or test callers).
- Explicitly preserve live `PhBlock` `usize::MAX` sentinel indices (`all_order.rs:696,1770`) and the test-only determinant oracle (`all_order.rs:10912`).
- Re-run `make check` and `./target/release/fugu verify --all` to confirm zero numerical drift.
