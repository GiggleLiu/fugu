# Choosing a Fugu interface

Start with the observable and the source of the atom data. The table maps common calls in the [Rust library](../crates/fugu/src/lib.rs) to [CLI commands](../crates/fugu-cli/src/main.rs) and [browser operations](../crates/fugu-wasm/src/lib.rs). The browser exposes a subset of the native calculations. A shared row means related functionality. Check units and state selection in each result.

| Request | Rust entry points | CLI | Browser JSON operation |
| --- | --- | --- | --- |
| Catalog and core loading | `list_atoms`, `load_atom`, `load_atom_file`, `AlkaliAtom::from_core_json` | `atom list`, `atom show`, `--atom-file` | `list_atoms`, `load_core` |
| Levels and lifetimes | `AlkaliAtom::level_resolved`, `DivalentAtom::level`, `compute_lifetime`, `DivalentAtom::compute_lifetime` | `level`, `series`, `lifetime` | `rydberg_state` |
| Light shifts | `AlkaliAtom::polarizability`, `AlkaliAtom::find_tune_out_nm`, `DivalentAtom::dynamic_polarizability_clock_au` | `pol`, `tuneout` | `pol` |
| Transitions and cooling | `compute_single_photon_drive`, `compute_cooling_properties` | `transition`, `cooling` | — |
| External fields | `compute_breit_rabi`, `compute_stark_map`, `compute_zeeman_map` | `breit-rabi`, `stark`, `zeeman` | `breit_rabi` |
| Rydberg pairs | `compute_pair_interaction`, `compute_pair_3d`, `scan_forster_resonances` | `pair`, `forster` | `pair` |
| Hyperfine constants | `hyperfine_a`, `hyperfine_a_with_cache` | `hyperfine` | — |
| Fitting | `fit_mqdt_pole_safe`, `isotope_fit::fit_isotope_shifts` | `fit-mqdt`, `fit-isotope-shifts` | — |
| Specialist solvers | `compute_cc_properties`, `try_compute_ab_initio_ritz_table_bloch_qdt` | `dcb --cc`, `ritz` | — |
| Data sheets | `fugu_cli::datasheet::export` | `catalog-export` | — |
| Self-contained problems | `execute_solve_problem` with `SolveProblem` | `solve --problem` | — |

Use `fugu reference` for the command inventory in the installed binary. The [method registry](../benchmarks/methods.json) defines the identifiers in native JSON. Inspect field-specific methods where present. A catalog energy and a computed matrix element can appear in the same result. A missing uncertainty gives no evidence of zero error.

## Selecting the atom and method

For a quick check, these examples request the same hydrogen state from three sources. Run the file example at the repository root.

```sh
fugu --json level 1H 3S1/2
fugu --json --atom-file atoms/1H.json level 1H 3S1/2
fugu --json --ab-initio-z 1 --mass 1.007825 --ab-initio-mode zora level 3S1/2
```

Choose either an external atom file or an atomic number. Older commands that supplied both silently preferred the atomic number. Remove the unused option. The aliases `--ab-initio-dcb` and `--ab-initio-ccsdpt` still select `dcb` and `ccsdpt` with `--ab-initio-z`. If an alias disagrees with the explicit mode the CLI rejects the request before starting a solver.

For a self-contained calculation, declare the species and method in the problem file and omit the global source options. In `spectrum_free` mode the solver rejects a supplied ionization energy or training levels for a requested species. Inspect each task's `provenance` and `sigma` fields. Use `measured_assisted` when fitting supplied levels.

To check the CLI without its built-in catalog, select the CLI package alone so other workspace members cannot enable the catalog. This focused test also exercises a supplied atom file and a spectrum-free hydrogen level.

```sh
cargo test --locked -p fugu-cli --no-default-features --test main test_solve_
```

## Experimental calculations

- `dcb --cc --c6` computes field-free, identical closed-shell ground-state dispersion in atomic units. Its quadrature spread measures integration sensitivity. The uncertainty from the physical model is unknown. Keep the Rydberg `pair` interface for Rydberg interactions.
- The isotope diagnostics `--normal-mass-shift-only` and `--df-isotope-shift` expose selected recoil and field contributions. The fitted isotope prediction remains separate. Never add a diagnostic to a result that already includes that contribution.
- Use `fugu::dcb::active_ci` for small active-space studies. The module does not establish open-shell accuracy for the catalog. Keep non-convergence and resource errors visible to callers.

A failed CLI calculation returns a nonzero status. Check the exit status before reading JSON. For browser requests, check `ok` and handle `error` before accessing the result.
