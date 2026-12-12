# fugu polished core: program roadmap (revised)

**Date:** 2026-12-07 (revised after independent third-party code and physics audit)
**Spec:** `docs/note/autoresearch-problems.typ`, box "Decisions taken on 2026-12-07"
**Status:** approved revision, ready for phased implementation.

This file is the program-level plan. Task-level plans live alongside it:
- Phase 0 and Phase 1: `docs/superpowers/plans/2026-12-07-phase0-correctness-and-core.md`
- Phase 2 (removals, originally drafted as Phase 1): `docs/superpowers/plans/2026-12-07-phase1-removals.md`

## Decisions this plan implements

1. **Explicit input and provenance contract.** Measured energies and quantum defects may enter spectroscopy-assisted calculations; spectrum-free mode permits only fundamental constants and declared nuclear inputs (`Z`, `A`, nuclear charge radius, and nuclear moments where hyperfine constants are requested, otherwise electronic factors `A/g_I`, `B/Q`). Every returned observable carries provenance so downstream callers cannot silently inherit substituted literature amplitudes (such as `crates/fugu/src/divalent.rs:549`) or fitted multichannel parameters without labeling them.
2. **Ritz tables and validity domains.** Ritz tables record source (`measured`, `computed`, or `analytic`), convention (iterative `n - delta(n)` vs fixed `n - delta_0`), uncertainty `sigma`, and validity floor `n_min`. Out-of-domain queries either hit a measured low-`n` anchor, fall back to a validated solver, or return an explicit out-of-domain error rather than silently extrapolating.
3. **Cold-atom scope with generic solvers.** Catalog and benchmarks cover cold-atom species. Solver code is generic in `Z`, `A`, charge, and valence configuration. Atoms `fugu` cannot yet compute accurately are listed as research targets.
4. **Honest errors and fail-loud convergence.** Every shipped number carries a documented uncertainty status: derived numerical sensitivity plus input propagation where available, or explicitly labeled `"model discrepancy unquantified"` where uncalibrated. Every method class has a default test and `verify` coverage. A convergence failure is always an error.
5. **Single many-body engine and single pair engine behind strict gates.** The four-component engine becomes the sole many-body engine and one unified pair engine replaces the split collinear/3D pair engines only after matching current accuracy (frozen residuals, not loosened tolerances), order-5 multipole completeness, and native/WASM latency budgets.
6. **CLI and sweep ergonomics.** The CLI remains the reproducible entry point, backed by a fast cached/batch path for wavelength, field, and pair sweeps and for live WASM queries. Research candidates are data-free binaries built with explicit feature forwarding and verified behaviorally.
7. **Command cuts after correctness and paper pinning.** Archive an annotated git tag (`paper-2026-12`) at the paper commit (`04d348a1`) before removing `molecule`, `surface`, `coherence`, `raman-gate`, `rabi`, and the `pair` surface flags. Keep `cooling`, `breit-rabi`, and `fit-mqdt` (revisited in R2). Preserve independent atomic benchmarks (magnetic slopes, Breit-Rabi, intermediate-state linewidths) when deleting lab calculators.
8. **Research prioritization.** Start **R2** (predictive Sr/Yb MQDT) and **R4** (retrospective uncertainty calibration) immediately alongside core engineering, and run **R1** (open-core Yb operator/basis audit) and **R3/R6** (converged correlation scored on quantum defects) with fixed, non-gameable referees.

## Constraints from AGENTS.md

- Run `make check` before every commit.
- Do not fabricate numbers in docs or plots.
- Do not loosen physical benchmark tolerances to mask a regression.
- Keep machine-specific paths out of committed files.

## Verified repository baseline

- `main` is clean at `04d348a1` (already includes exact coupled `(u_+, v)` full-exchange finite-frequency 4c TDHF-RPA, collinear azimuthal dispatch, odd-parity `P_ex` test, and AM2013 radii for `48Ca` and `212Fr`). The paper repository pins `04d348a1` (`7ee6711`).
- `feat/website-precision` (`dcb75ee`, worktree `.worktrees/website-precision`) adds `crates/fugu-cli/src/datasheet/`, precision scoring, `pages/tests/`, and `fit-mqdt --train-n-max`. It merges cleanly into `main` aside from one small conflict in `crates/fugu-cli/src/main.rs`.
- `rydberg-autoresearch` coordinates with Phase 3; its benchmark governance defects (Campaign 2 `passed_goal: false` vs 3 nm builder tolerance, ARC `coarse_chi2_red` mislabeling, and unsealed spec printouts) must be repaired before promoting candidates.

## Revised phase order and dependencies

```
0 Correctness & pin ──► 1 Engine as tested core ──► 2 Removals ──► 4 Ritz generator ──► 5 One engine ──► 6 Derived sigma
                                  │                                        ▲                                    ▲
                                  └──► 3 Data-free build & Lab tracks ─────┴──► 7 Research campaigns ───────────┘
                                       (R2 & R4 start immediately after Phase 0/1)
```

---

## Phase 0. Scientific correctness, paper pin, and integration base

**Goal.** Fix live silent wrong answers and reference conflicts before removing a single command, and freeze a reproducible paper revision.

| # | Deliverable | Where | Acceptance |
|---|---|---|---|
| 0.1 | Paper pin and integration merge | git tag `paper-2026-12` at `04d348a1`; merge `feat/website-precision` into `main` | Tag `paper-2026-12` points to `04d348a1`. Merged `main` passes `make check` and `pytest pages/tests`. |
| 0.2 | Fix `87Rb 7S1/2` and `85Rb` Ritz defect bug | `crates/fugu/src/alkali.rs`, `crates/fugu/src/atoms.rs`, `atoms/87Rb.json`, `atoms/85Rb.json`, `tools/build_atoms_db.py` | Store Ritz formula convention (`n - delta_0` vs iterative `n - delta(n)`) and `n_min` validity floor; separate `85Rb` from `87Rb` Mack coefficients; remove fabricated `delta_4 = -1.8` from Mack fit and anchor `7S1/2` (and low-`n` penetrating states below `n_min`) against Sansonetti/NIST (`7379.37 cm^-1` for `87Rb 7S1/2`). Out-of-domain Ritz queries cannot silently extrapolate with bogus ppm `sigma`. Public-entry-point test asserts `level 87Rb 7S1/2` within `0.02 cm^-1` and `85Rb` distinctness. |
| 0.3 | Fix `174Yb 1S0` (`50_1S0`) dispatch in library | `crates/fugu/src/divalent.rs` (`DivalentAtom::new` and `level`) | Wire `build_yb174_fano_model(rmu, 0, 0, 0.0)` (Peper 2025 Table S1 6-channel model at `hyperfine_mqdt.rs:3452`) into `DivalentAtom` so levels, dipoles, lifetimes, and pair states all consume the 6-channel roots (including on-demand roots above the pre-solved range). Public test asserts `174Yb 50_1S0` against Lehec Table VIII (`50390.582772 cm^-1`, defect `4.275615`) and checks channel weights, series limit, and low-`n` anchors. |
| 0.4 | Fix Ginges-Berengut 2016 `d`-wave QED coefficients | `crates/fugu/src/dcb/qed.rs` | Implement Eq. (7) of arXiv:1603.09116 (`A_d = 0`, `B_d = 0.056 + 0.050 Z*alpha + 0.195 (Z*alpha)^2`). Keep historical `FlambaumGinges2005` default explicit so paper numbers stay stable until a dedicated regression decision. Pin `GingesBerengut2016` shift against a comparable published shift (`H`-like / alkali `d`-wave). |
| 0.5 | Reconcile Rb `F=2` tune-out reference | `benchmarks/precision_rows.json` and `crates/fugu-cli/src/main.rs` | Both use the Leonard et al. erratum `790.032326(32) nm` (PRA 95, 059901, 2017) instead of pre-erratum `790.032388 nm`. |

---

## Phase 1. Engine as tested core (formerly Phase 2)

**Goal.** Headline four-component numbers are covered in default tests, CI, and `verify --all`; production convergence failures are errors; nuclear-radius uncertainty has a production caller.

| # | Deliverable | Where | Acceptance |
|---|---|---|---|
| 1.1 | Default DCB coverage and CI wiring | `crates/fugu/tests/dcb_ccsdpt_and_bloch.rs`, `.github/workflows/pages.yml` | Keep fast `7Li` default test and add a heavy representative (`23Na` or `39K` fast default check, plus keep full 8-species benchmark behind `#[ignore]` at line 107). Ensure CI runs DCB integration targets explicitly (not skipped by a narrow `--test` list). |
| 1.2 | `dcb` checks in `verify --all` | `crates/fugu-cli/src/main.rs` | Add `dcb` rows to `--all` covering ionization energy, D-line dipole, and static polarizability (sharing references with `dcb_ccsdpt_and_bloch.rs`, explicitly labeling experimental vs theoretical references). Keep fast `fugu verify` under a few seconds. |
| 1.3 | Production convergence failure is an error | `crates/fugu/src/dcb/sigma_inf.rs`, `crates/fugu/src/dcb/all_order.rs`, `crates/fugu-cli/src/main.rs` | Propagate typed convergence outcomes from SCF, core CC, valence CC, and RPA through `run_tier1_monovalent_ccsdpt` (fixing `iterations < 24` off-by-one, `filter_map` silent drops, and `expect` panics). Return `Result` / non-zero CLI exit on non-convergence or non-finite residual. Test forced non-convergence (`max_iters = 1`), non-finite residual, and convergence on the final permitted iteration. |
| 1.4 | Nuclear-radius uncertainty in production | `crates/fugu/src/dcb/sigma_inf.rs`, `crates/fugu/src/dcb/nucleus.rs`, `crates/fugu-cli/src/main.rs` | Compute and report matched-grid one-sigma nuclear-radius energy sensitivity in production DCB output (`Option<f64>` with explicit `"unavailable"` / `None` status when `default_r_rms_unc_fm` returns `None`). |
| 1.5 | Per-call-site dead-code audit in `dcb/` | `crates/fugu/src/dcb/*.rs` | Delete only verified unused code after 1.1 to 1.4 are green. Do **not** delete live `PhBlock` `usize::MAX` sentinels (`all_order.rs:696,1770`) or the test-only determinant oracle (`all_order.rs:10912`). |

**Retired or deferred from the original Phase 2 list:**
- Old 2.4 (QED coefficients): moved to Phase 0.4.
- Old 2.5 (`lccsd_reduced_e1` swap): deferred to **R5** as a proper research campaign (true Lambda-CCSD(T) + triples + RPA de-duplication, never gated on accidental cancellation).
- Old 2.6 (two-amplitude finite-frequency 4c RPA): already landed on `main` (`04d348a1`); keep nonzero real- and imaginary-frequency regression tests pinned.

---

## Phase 2. Removals (formerly Phase 1)

**Goal.** Delete `molecule`, `surface`, `coherence`, `raman-gate`, `rabi`, and the `pair` surface flags without silently changing any surviving native or WASM calculation, losing embedded atomic benchmarks, or breaking docs or release CI.

**Deliverables.** See the repaired task-level plan in `docs/superpowers/plans/2026-12-07-phase1-removals.md`. Key additions over the original draft:
- Freeze a machine-readable JSON snapshot of representative surviving native and WASM outputs (units, signed amplitudes, non-collinear fields, heteronuclear pairs, order-5 potentials, selected-state overlaps) before any deletion.
- Explicitly reject retired `surface_z_um` / `surface_material` fields on `Request::Pair` in `fugu-wasm` so legacy payloads cannot silently execute as free-space pairs.
- Update `.github/workflows/pages.yml` Node WASM smoke check from `coherence` to a surviving browser operation.
- Relocate `173Yb` (`-207.4 / +113 Hz/G`), `Cs` (`427.45 +- 1 Hz/G^2`), and Rb/Sr intermediate-state linewidth (`1.42`, `6.065 MHz`) benchmarks into surviving atomic tests.
- Rewrite Rabi dipole tests with `.abs()` on signed `compute_single_photon_drive`, use `DivalentAtom` transition API for Sr, and keep wavelength predicates (`0.02`, `0.05 nm`).
- Update `docs/`, `tools/make_tutorial.py`, `pages/`, and `.github/workflows/pages.yml` cleanly and pass `make check`, `make docs`, compiled WASM Node smoke, `pytest pages/tests`, and release-strict catalog assembly.

---

## Phase 3. Data-free build and Lab tracks

**Goal.** A data-free `fugu` binary with an explicit input/provenance boundary can be scored by the Lab's sealed holdout in spectroscopy-assisted and spectrum-free modes.

| # | Deliverable | Where | Acceptance |
|---|---|---|---|
| 3.1 | Feature `embedded-data` with explicit forwarding | `Cargo.toml`, `crates/fugu/Cargo.toml`, `crates/fugu-cli/Cargo.toml`, `crates/fugu-wasm/Cargo.toml`, `crates/fugu/src/atoms.rs` | `cargo build -p fugu-cli --no-default-features` resolves with `fugu/embedded-data` disabled (verified via `cargo tree -e features`). In that build, `fugu level 87Rb 60S1/2` fails naming missing data while `--atom-file` works. |
| 3.2 | Typed input boundary and provenance audit | `crates/fugu/src/divalent.rs:549`, `hyperfine_mqdt.rs`, `fields.rs`, `crates/fugu-cli/src/datasheet/refs.rs` | Separate fundamental constants and declared nuclear inputs from empirical electronic data (including divalent literature E1 substitutions, Breit-Rabi empirical `ground_hfs`, MQDT tables, and `include_str!` refs). Verify via feature-graph audit and behavioral execution on controlled external inputs (not binary string `grep`). |
| 3.3 | Native problem-file entry point | `fugu solve --problem <json> --output <json>` | Defines supported tasks, representation for projected/energy-dependent self-energies, nuclear-moment vs `A/g_I` / `B/Q` hyperfine policy, machine-readable schema, and public conformance fixture against Lab V2. |
| 3.4 | Lab binary runner and controls | `rydberg-autoresearch/research/validator` | Executes native binary with per-invocation budget and native control cheaters; all existing control cheaters still fail. |
| 3.5 | Spectrum-free mode | Lab problem builder | Supplies `Z`, `A`, charge, nuclear radius (and nuclear spin/moments only when absolute hyperfine is scored). |
| 3.6 | Non-gameable uncertainty scoring | Lab scorer | Freezes evaluation records independently of candidate `sigma`. Reports proper interval scores, width, and coverage by species/property class with shared-source grouping. |
| 3.7 | Benchmark governance repair | `rydberg-autoresearch/campaigns/m4-two-electron`, `docs/note/autoresearch-problems.typ` | Preserve historical scorer/report while reconciling `GOAL.md` (0.05 nm) vs builder (3 nm); fix mislabeled ARC `coarse_chi2_red` (spectral residual, not interaction chi-squared); separate published benchmarks printed in the spec from genuinely blind holdout records; assign explicit owners for learning-curve (R2) and brute-force convergence (R3) tracks. |
| 3.8 | New sealed records | Lab database and vault | Lifetimes, branching ratios, hyperfine constants, `g` factors, ions, Fr, and Yb/Cd/Hg responses (including `199Hg` `362.5697(11) nm`, McFerran et al. 2012, labeled distinct from `200Hg`). |

---

## Phase 4. Ritz generator and stored tables

**Goal.** Complete inventory across all 28 built-in species (17 currently with Ritz tables, including `1H` and 6 ions) with versioned schema, self-contained regeneration, and honest error/domain reporting.

| # | Deliverable | Where | Acceptance |
|---|---|---|---|
| 4.1 | Versioned series metadata and migration | `atoms/*.json`, `crates/fugu/src/atoms.rs` | Each series records `source` (`measured`, `computed`, `analytic`, `multichannel`), `convention`, `sigma`, `n_min`, and covariance/threshold provenance. Existing `--atom-file` inputs receive a documented schema migration or versioned loader. |
| 4.2 | Self-contained database generator | `tools/build_atoms_db.py` | Remove external `dev_problem.json` dependency so canonical atom records are independently reproducible from tracked provenance inputs. |
| 4.3 | Certified `fugu ritz` generator | `crates/fugu/src/dcb/ritz_qdt.rs`, `crates/fugu/src/atoms.rs` | Specify whether `dcb --bloch-qdt --direct-cc` or `AtomData::ab_initio_dcb` is the certified generator; preserve series metadata on conversion; replace all silent fallbacks (not only the three named lines, also linear-solve fallbacks and silently dropped channels) with explicit flags/errors; validate `n_min` empirically rather than assuming first unoccupied `n`. |
| 4.4 | Stored computed tables and consumer parity | `atoms/`, `crates/fugu-cli/src/datasheet/` | Populate computed tables only where isolated Ritz series are physically valid (never at multichannel perturbers); verify ions, `138Ba`, and divalent Stark/polarizability consumers. Record wall-clock cost for on-demand runs. |
| 4.5 | Uncertainty check aligned with R4 | generator tests | Report calibrated residuals and coverage on independent series without a contradictory "9 of 10 inside 1 sigma" rule that fights R4's nominal 68% target. |

---

## Phase 5. One engine and experiment-facing improvements

**Goal.** Retire ZORA, duplicate pair engines, and tabulated clock shortcuts only when replacements meet frozen accuracy, physics completeness, and latency gates. Fold in the spec's high-value "Improve" items.

| # | Deliverable | Acceptance |
|---|---|---|
| 5.1 | Four-component route taking measured energies | Design doc reviewed first (energy-matched Brueckner vs scaled self-energy; explicit provenance). |
| 5.2 | Frozen-residual regression gate | Freeze current residuals AND tolerances separately (do not allow a `5 pm` Rb tune-out gate to mask a 7x regression from `0.7 pm`). Cover K/Rb/Cs D-lines, `alpha_0`, frequency-dependent `alpha(lambda)`, and high-`n` radial matrix elements. |
| 5.3 | Cached intermediate store & sweep/WASM budget | Measure cold start, repeated-query sweep latency, peak memory, and WASM bundle size. Cache stores solver version, input hash, basis, valid domain, and pole-safe interpolation. Support external `--atom-file` and arbitrary wavelengths/geometries. |
| 5.4 | Unified CLI ab initio flags | Collapse method selection (`--ab-initio-dcb`, `--ab-initio-ccsdpt`) separately from species specification (`--ab-initio-z <Z>`) and divalent modes. Delete ZORA only after 5.2 and 5.3 pass. |
| 5.5 | Unified pair engine | Preserve order-5 dipole-octupole `(1,3)+(3,1)` terms (currently in `pair.rs` but absent from `pair_3d.rs`), exact `P_ex` parity, `SO(3)`/polar invariance, non-collinear and heteronuclear cases, resonance tracking across `R`, basis/window convergence, and `forster` scans. Keep ground-state Casimir-Polder `C6` distinct from Rydberg pair diagonalization. |
| 5.6 | Clock path transition | Keep published-reference reproduction and predictive 4c CI (`811.20 nm` Sr, `744.03 nm` Yb today vs `0.02 nm` tabulated gate) as separately labeled modes until open-core CI (R1) earns the accuracy gate. |
| 5.7 | Typed provenance instead of fragile lint | Enforce input/species boundaries through types, provenance metadata, and behavioral tests (not a brittle `atomic_number() == literal` regex). |
| 5.8 | Experiment-facing spec "Improve" backlog | Implement real-frequency valence-core counterterm (`alkali.rs:1296`), non-zero ground-state vector polarizability (`alkali.rs:1678`), E2/M1 metastable lifetimes, hyperfine-resolved multichannel transition strengths, and document the BBR photoionization total-lifetime default (`fields.rs:715`). |

---

## Phase 6. Derived uncertainty (with R4 calibration in parallel)

**Goal.** Replace method-name lookup tables with numerical sensitivity plus correlated input propagation, without overclaiming predictive coverage where model discrepancy is unquantified.

| # | Deliverable | Acceptance |
|---|---|---|
| 6.1 | Convergence ladder (numerical sensitivity) | One call reports spread over successive `l_cc`, virtual count, and box radius, explicitly labeled as numerical/truncation sensitivity. |
| 6.2 | Correlated input propagation | Propagate nuclear-radius uncertainty, correlated Ritz covariance, and thresholds; propagate root distribution near poles, tangent crossings, or branch changes and allow an unresolved/pole-proximity status. |
| 6.3 | Replace lookup tables | Replace `crates/fugu/src/uncertainty.rs` static lookup tables while permitting `"model discrepancy unquantified"` where missing physics (such as core-hole sectors or operator truncations) is not yet calibrated. |
| 6.4 | No bug-hiding via widened `sigma` | Never satisfy coverage by inflating `sigma` around a known model defect (`87Rb 7S1/2` and `174Yb 50_1S0` are already fixed in Phase 0). |
| 6.5 | Stratified coverage reporting | Report RMS standardized residual and coverage stratified by experimental vs theoretical references (not pooled across 51 mixed checks). Run R4 alongside Phase 6. |

---

## Phase 7. Research campaigns

| Order | Campaign | Key referee/scope corrections | Needs |
|---|---|---|---|
| 1 (immediate) | **R2**: Predictive Sr and Yb MQDT | Fix zero-branch-swap diagnostic in `mqdt_fit.rs:1348,1677`; require serializable production model round-tripping through `level`, withheld perturbation regions, and at least one eigenvector-sensitive observable (dipoles/`g_J`). Build 0/3/10/all-line learning curve first. | Phase 0.3 |
| 1 (immediate) | **R4**: Calibrated uncertainties | Freeze evaluation set independent of candidate `sigma` (drop the gameable "5x tighter than candidate sigma" filter); score proper interval scores, width, and coverage by class and source group. | Phase 0 |
| 2 | **R1**: Open-core Yb (and Cd/Hg) | Audit basis, Hamiltonian, and dressed transition operator when unfreezing the `6s^2` spectator; gate jointly on intruder energy, oscillator-strength redistribution, and differential response. Use `199Hg` `362.5697(11) nm` (McFerran et al. 2012) with explicit isotope labeling vs `200Hg`. | Phase 1, 3.8 |
| 2 | **R3 + R6**: Converged correlation & ab initio defects | Fix Hamiltonian, electron count, nuclear model, and hardware/thread/time scope; support non-integer synthetic `Z` if using a `Z=37.05` twin (currently `u32` in `dirac_fock.rs:21`); score numerical convergence and experimental accuracy separately; specify `4D` vs high-`n` Rb `nD` ordering; score isotope-matched thresholds (`223Fr` vs `212Fr`). | Phase 1, Phase 3 |
| 3 | **R5**: Tune-out and dipole ratios | Split experiment: first score line-strength ratio `1.99217(3)` (amplitude ratio `1.41144`) with measured transition energies, explicit hyperfine state/polarization, and core/tail budget; score zero-shot wavelength (`790.032326(32) nm` erratum) separately since `0.2 pm` = ~96 MHz common line-center error. | Phase 0.5, Phase 1 |
