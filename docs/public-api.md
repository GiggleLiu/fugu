# Choosing a Fugu interface

Start with the observable and the source of the atom data. The tables below inventory the public exports in the [Rust library](../crates/fugu/src/lib.rs), [CLI commands](../crates/fugu-cli/src/main.rs), and [browser operations](../crates/fugu-wasm/src/lib.rs), separating **Supported** interfaces from **Experimental** research diagnostics.

## Supported public surface

| Request | Rust entry points (`fugu::`) | CLI | Browser JSON (`fugu-wasm`) | Status |
| --- | --- | --- | --- | --- |
| Catalog and core loading | `list_atoms`, `load_atom`, `load_atom_file`, `AtomData`, `AlkaliAtom::from_core_json`, `HAS_EMBEDDED_DATA`, `ATOM_SCHEMA_VERSION` | `atom list`, `atom show`, `--atom-file` | `list_atoms`, `load_core` | Supported |
| Levels, series, lifetimes | `AlkaliAtom`, `AlkaliLevel`, `DivalentAtom`, `DivalentLevel`, `HyperfineMqdtAtom`, `HyperfineMqdtLevel`, `StateSpec`, `compute_lifetime`, `DivalentAtom::series_results`, `DivalentAtom::compute_lifetime`, `LifetimeResult` | `level`, `series`, `lifetime` | `rydberg_state` | Supported |
| Light shifts and tune-out | `AlkaliAtom::polarizability`, `AlkaliAtom::sternheimer_polarizability`, `AlkaliAtom::find_tune_out_nm`, `PolarizabilityResult`, `TuneOutResult`, `TweezerBeam`, `TweezerPolarizabilityResult`, `ponderomotive_beam_overlaps`, `DivalentAtom::dynamic_polarizability_clock_au`, `clausius_mossotti` | `pol`, `tuneout` | `pol` | Supported |
| Transitions and cooling | `compute_single_photon_drive`, `compute_cooling_properties`, `SinglePhotonDriveResult`, `CoolingResult`, `CoolingTransition`, `E1Source` | `transition`, `cooling` | — | Supported |
| External fields | `compute_breit_rabi`, `compute_stark_map`, `compute_zeeman_map`, `single_atom_dressed_energy_au`, `BreitRabiResult`, `StarkResult`, `ZeemanResult` | `breit-rabi`, `stark`, `zeeman` | `breit_rabi` | Supported |
| Rydberg pair interactions | `compute_pair_interaction`, `compute_pair_interaction_ext`, `compute_resonant_c3`, `scan_forster_resonances`, `compute_pair_3d`, `solve_single_atom_3d`, `PairConfig`, `Pair3DConfig`, `DivalentPairConfig`, `HyperfinePairConfig`, `FieldGeometry3D`, `PairInteractionResult`, `ForsterScanResult` | `pair`, `forster` | `pair` | Supported |
| Hyperfine constants | `hyperfine_a`, `hyperfine_a_with_cache`, `HyperfineAOutput`, `NuclearInputs`, `StoredHyperfine` | `hyperfine` | — | Supported |
| Fitting | `fit_mqdt_pole_safe`, `assign_and_predict_queries`, `build_builtin_mqdt_fit_input`, `build_anchor_mqdt_fit_input`, `isotope_fit::fit_isotope_shifts` | `fit-mqdt`, `fit-isotope-shifts` | — | Supported (fitting) |
| Self-contained problem solver | `execute_solve_problem`, `SolveProblem`, `SolveMode`, `SolveTask`, `SolveOutput`, `ProblemSpecies`, `HyperfinePolicy`, `SelfEnergyModel` | `solve --problem` | — | Supported |
| Provenance, methods, uncertainty, cache | `Method`, `CalculationProvenance`, `ElectronicDataSource`, `InputMode`, `propagate_ritz_level_sigma`, `compute_stratified_coverage`, `ModelDiscrepancyStatus`, `PoleProximityStatus`, `UncertaintyComponents`, `DcbCacheKey`, `DcbCacheRecord`, `DcbCacheStore`, `PoleSpectrumCache` | `reference`, JSON `method`/`field_methods`/`provenance` | JSON `ok`/`error`/`uncertainty` | Supported |
| Data sheets | `fugu_cli::datasheet::export` | `catalog-export` | — | Supported |

For mixed odd-parity hyperfine levels, use `StateSpec::parse("33.0043773_ODD_F3/2")` with `HyperfineMqdtAtom::level_resolved`. The effective quantum number refers to the upper ionic threshold. Rust callers constructing `StateSpec` literals must set the new `odd_parity` field to `false` for existing labels. Older serialized states default to `false`.

## Experimental and specialist research surface

The following exports and flags are **Experimental**. They require explicit opt-in, carry `uncertainty_status: "unavailable"` or `uncertainty: null` where no calibrated error model exists, and **never** silently fall back to empirical fits or tabulated values on failure.

| Area | Rust entry points | CLI opt-in | Limitations / Notes |
| --- | --- | --- | --- |
| Closed-shell CCSD dispersion & bounds | `dcb::cc::{compute_cc_imag_curves, compute_cc_imag_curves_bounded, cc_dispersion_from_curves, estimate_cc_dispersion_workspace, check_cc_dispersion_budget, ResourceBudget, CancelToken, ResourceUsageReport, ResourceBudgetError}` | `dcb --cc --c6` (with `--c6-timeout-ms`, `--c6-memory-mib`) | Field-free homonuclear closed-shell ground states only; quadrature spread measures integration sensitivity only, not physical model error. |
| Four-component CC / EA / EE / IP / triples | `compute_cc_properties`, `compute_cc_properties_bounded`, `compute_cc_properties_cached`, `estimate_cc_properties_workspace`, `check_cc_properties_budget`, `solve_ccsd_core`, `solve_ccsd_valence`, `solve_lccsd_core`, `solve_lccsd_valence`, `eval_ea_ccsdt1b_feedback`, `solve_ip_eom_ccsd`, `solve_cbs_ip_ccsd_core_holes`, `run_tier1_monovalent*` | `dcb --cc`, `dcb --cc --triples`, `dcb --ccsdpt` | Research-grade 4c solvers with preflight workspace budgets, cooperative cancellation, split setup/solve telemetry, and cavity-wall localization diagnostics (`box_warning`). |
| One-valence EA dipole and Landé tables | `dcb::cc::{compute_ea_e1_table, compute_ea_gj_table, compute_ea_e1_table_bounded, compute_ea_gj_table_bounded}` | Library | Both tables default to a 3.5 GiB workspace estimate limit and a 300 s cooperative timeout on native targets. The bounded variants accept a custom `ResourceBudget` and optional `CancelToken`. |
| First-principles isotope shifts | `dcb::isotope_shift::{normal_mass_shift, field_shift, df_isotope_shift, ccsd_isotope_shift, ccsd_rydberg_isotope_derivatives, rydberg_isotope_derivatives_from_finite_field, rydberg_isotope_factors, rydberg_isotope_shift}` | `transition ... --normal-mass-shift-only`, `--field-shift-only`, `--df-isotope-shift`, `--cc-isotope-shift` | Separate from the empirical King fit (`isotope_fit`); never add a diagnostic component to a shift that already includes recoil. |
| Light one-electron point-Dirac & bound QED | `alkali::{point_dirac_binding_cm, point_dirac_level, HydrogenSpectrum}`, `fields::{point_dirac_drive, hydrogen_drive}` | `level ... --bound-qed`, `transition ... --bound-qed` | Leading recoil + one-loop QED through $\alpha(Z\alpha)^5$ for light $Z\alpha < 0.1$ states with tabulated Bethe logarithms; omits finite nuclear size and higher orders. |
| Two-electron CI+MBPT, clock, & Bloch-QDT | `ci_rpa::*`, `dcb::ci_mbpt::*`, `dcb::mqdt_bloch::*`, `dcb::ritz_qdt::*`, `dcb::sigma_inf::*`, `dcb::rpa4c::*` | `tuneout --ab-initio-ci`, `dcb --bloch-mqdt`, `dcb --divalent-clock`, `ritz` | Specialist active-space and 4c R-matrix/CI+MBPT engines; non-convergence and unresolved core-hole roots return explicit `Err`. |
| Two-electron DEA-EOM-CCSD low-$n$ E1 & $g_J$ | `dcb::divalent_e1::*` | `dcb --divalent-e1` | Unified `DEA-EOM-CCSD(2p+3p1h)+(4p2h)/CBS` solver on the closed-shell $X^{2+}$ reference (with exact coreless 2p FCI for He). |
| [Lab dynamics](lab.md) | `pulse::lab::{LabProblem, simulate, LabResult}` | `lab --problem` | One resolved clock pair with calibrated fields, noise and loss rates supplied by the caller. |
| Supplied multichannel divalent decay | `divalent::decay::*`, `DivalentAtom::compute_lifetime_with_supplied_channels` | Library opt-in | Requires complete signed channel amplitudes and continuum phase shifts; preserves `None` (unavailable) at $T > 0$ when missing. |

Use `fugu reference` for the exact command inventory in the installed binary. The [method registry](../benchmarks/methods.json) defines every identifier emitted in native JSON `method` and `field_methods`. Inspect field-specific methods where present: a catalog energy and a computed matrix element can appear in the same result.

## Selecting the atom and method

Species selection is separate from method selection, and contradictory combinations are rejected before any solver starts:

```sh
fugu --json level 1H 3S1/2
fugu --json --atom-file atoms/1H.json level 1H 3S1/2
fugu --json --ab-initio-z 1 --mass 1.007825 --ab-initio-mode zora level 3S1/2
```

- Supply **either** `--atom-file` **or** `--ab-initio-z`, never both.
- Existing aliases `--ab-initio-dcb` and `--ab-initio-ccsdpt` remain supported with `--ab-initio-z`; conflicting alias + `--ab-initio-mode` combinations are rejected before starting a solver.
- For self-contained calculations (`fugu solve --problem`), declare species and method inside the problem JSON and omit global source flags. In `spectrum_free` mode, supplied `ip_cm` or `training_levels` are rejected.

## Data-free builds, provenance, and unavailability

To test the CLI with the embedded atom catalog disabled:

```sh
cargo test --locked -p fugu-cli --no-default-features --test main test_solve_
```

- **Unavailable is never zero:** Missing divalent/hyperfine BBR photoionization at $T > 0$ is `None` in Rust and `null` (with `bbr_pi_reason`) in JSON, whereas $T = 0\text{ K}$ is exact `Some(0.0)` / `0.0`. Failed divalent `series` entries emit `{"n": ..., "status": "unavailable", "reason": "..."}` with no fabricated energy.
- **Uncertainty distinctions:** Calibrated or propagated uncertainties populate `uncertainty` / `sigma`; numerical integration spreads (such as `quadrature_spread_au` or finite-field `step_spread_*`) are labeled separately; unquantified models report `uncertainty: null` or `uncertainty_status: "unavailable"` with `model_discrepancy_status: "model_discrepancy_unquantified"`.
- **Error handling:** A failed CLI calculation exits nonzero before printing partial JSON. A failed browser WASM request returns `{"ok": false, "error": "..."}`.
- **Caching & engine consolidation:** All disk caches (`core_df`, `ci_rpa`, `dcb::cache`, `hyperfine_a`, `divalent_e1`, `cc::driver`, `cc::dispersion`) use atomic write-and-rename (`disk_cache::write_atomic`) and recover cleanly from corrupt entries. Low-$n$ divalent E1 and $g_J$ calculations run on unified `DEA-EOM-CCSD(2p+3p1h)+(4p2h)/CBS` inside `dcb::divalent_e1`, while ab initio R-matrix MQDT improvements focus on outer-region (`r > r_0`) multi-channel dipole coupling inside `dcb::mqdt_bloch`.
