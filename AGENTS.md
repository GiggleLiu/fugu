# fugu agent guide

`fugu` is a pure-Rust atomic structure library and CLI for Rydberg atom array scientists.

## Commands

- Build release binary: `make build`
- Formatting, Clippy, Rust correctness tests, site tests, and generated-file checks: `make check`
- Ground-truth and literature comparisons: `make validate`
- Fast built-in verification (6 core checks): `./target/release/fugu verify`
- Full user-case benchmark verification (36 checks across all commands): `./target/release/fugu verify --all`
- Rebuild live tutorial captures, SVG plots, and all three Typst PDFs: `make docs`
- Assemble the release site into `_site/` (unpacks the frozen catalog in <1 s): `make pages`
- Refresh the frozen `--n-step 5` catalog bundle `benchmarks/catalog_freeze.tar.gz`: `make freeze-catalog`
- Fast local site preview server (default port 8000): `make serve`
- Regenerate the ARC/PairInteraction comparison snapshot `benchmarks/baselines.json` (needs network; isolated venv under `target/`): `make compare-baselines`

## Repository structure

- `crates/fugu-core/`: Shared math, physical constants, nuclear data/models, FE-DVR, Numerov, Seaton R-matrix, provenance, and disk cache primitives.
- `crates/fugu-dcb/`: Four-component DKB Dirac-Coulomb-Breit, QED, 4c TDHF-RPA, CI+MBPT, and relativistic coupled-cluster (`CCSD`, `EA/EE/IP/DEA-EOM-CCSD`) engines.
- `crates/fugu/`: High-level physics library facade (ZORA Dirac-Fock, `j`-subshell RPA, Lu-Fano MQDT, external fields, pair interactions, optional `dcb` feature re-exporting `fugu-dcb`).
- `crates/fugu-cli/`: Primary `fugu` CLI binary and contract tests.
- `crates/fugu-wasm/`: Zero-dependency browser WebAssembly calculator module (compiles `fugu` without `dcb`).
- `atoms/`: Provenance-backed JSON database of 28 atoms and ions (alkali, alkaline-earth, Yb, and trapped ions) compiled into the binary.
- `docs/`: Typst sources for the API manual (`manual.typ`), worked tutorial (`tutorial.typ`), and researcher technical note (`note/note.typ`).
- `pages/`: GitHub Pages release site (`build.py`, `template.html`, `home.html`, `cards/` compact element cards, `calculator.html` embedded WASM workbench below each element card, `catalog.html` precomputed datasheets linked from element cards, `catalog_csv.py`, `precision.py`, `tests/`).
- `benchmarks/`: `precision_rows.json` (frozen comparison rows and experimental references), `baselines.json` (ARC/PairInteraction snapshot), `catalog_freeze.tar.gz` (frozen `--n-step 5` compact catalog JSONs), and `ground_truth/` (measured literature freeze and scores).
- `tools/`: Live tutorial capture runner (`make_tutorial.py`), figure generator (`make_figures.py`), atom database generator (`build_atoms_db.py`), and ARC/PairInteraction baseline runner (`compare_baselines.py`).

## Validation rules

- Run `make check` before every commit. For physics changes, validate the affected quantities and species.
- Keep benchmark-scale solves, database scoring and live documentation captures out of routine CI/CD. Use `make validate-physics` for the physics comparisons without database scoring, `make validate` for the full gate, and `make docs` to refresh live examples. The release job uses `make docs-ci`.
- During development, rerun only the quantities and species affected by changed code or data. Include downstream users of shared solvers. Compare affected rows against the committed `benchmarks/ground_truth/*.scores.json` snapshots and leave unrelated rows untouched.
- Preview affected commands with `make score-plan QUANTITY=c6,polarizability ELEMENT=Sr,Mg`. Use `make score` with the same filters to execute them together. Omit `ELEMENT` for all species. Include every affected quantity explicitly. Report the executed and reused command counts. Set `FUGU_SCORE_FRESH=1` to bypass cached CLI output. See `benchmarks/ground_truth/README.md` for solver timing and cache scope.
- Use `make score-ab-initio-plan ELEMENT=Li` and `make score-ab-initio ELEMENT=Li` for the separate zero-catalog EA benchmark. See `benchmarks/ground_truth/ab_initio/README.md` for its basis, filters and regression bounds.
- For a whole species, use `FUGU_GROUND_TRUTH_ELEMENT=Sr cargo test --release -p fugu-cli --test ground_truth` with the appropriate symbol. This filter runs every mapped quantity for that species.
- Reserve full database scoring for final physics validation, changes whose impact cannot be bounded, or an explicit request. Report the scope of targeted checks and identify any reused scores.
- Keep CI tests focused on correctness and under 5 seconds each in release. Put speed and convergence benchmarks in `benches/`, and experimental and literature comparisons in the opt-in validation targets.
- Put unit tests in `src/unit_tests/` with mirrored paths. Use a single `tests/main.rs` per crate for integration tests grouped by feature in `tests/suites/`. Store shared test data in `tests/data/` and name tests `test_<subject>_<behaviour>`.
- Do not fabricate numbers in docs or plots. Manual flags, conformance tables, tutorial outputs, and figures are generated directly from `./target/release/fugu`.
- Do not loosen physical benchmark tolerances to mask a regression; inspect the underlying physics first.
- Keep machine-specific paths out of committed files and Makefiles.
- The precision table's rows are fixed in `benchmarks/precision_rows.json`; never add, drop, or change a row because of its results. ARC and PairInteraction are used only by `tools/compare_baselines.py`, never by fugu.

## Physics and design taste

- Priority order: correctness and precision first, then performance, then simplicity.
- Use one unified, systematically improvable many-body method rather than Chimera algorithms that glue unrelated approximations together (such as mixing CI, separate self-energies, Schur double-counting counterterms, separate TDHF-RPA, and empirical scaling). If making one component more accurate degrades the final answer, treat that as a symptom of fragile error cancellation in a Chimera, not a reason to add another patch.
- Do not cherry-pick methods. Never sweep a matrix of hybrid variants or scaling combinations and select whichever happens to hit a benchmark. One physical prescription must apply uniformly across species with zero species-specific branching.
- Keep wavefunctions and properties mathematically consistent: compute observables via exact response or analytic derivatives (biorthogonal Hellmann-Feynman expectation values verified against finite-field or bitmask oracles) rather than feeding nonlinear amplitudes into mismatched linearized functionals.
- Respect the KISS principle: prefer the simplest direct formulation and code structure that preserves correctness, precision, and performance. Avoid unnecessary abstraction layers, speculative generality, or over-engineered machinery, and delete obsolete code paths once a cleaner replacement is verified.
- Solve root causes instead of monkey-patching: always fix the underlying physical, mathematical, or architectural issue with an elegant, principled solution rather than ad hoc workarounds or surface patches.

## Catalog (atomic-property data sheets)

- Element pages under `/cards/` are the primary atomic-property reference on the site (a compact element summary card with fixed properties and Grotrian diagram, an embedded WebAssembly calculator for arbitrary transitions, wavelengths, Rydberg states, pair potentials, and Breit-Rabi sweeps, followed by full web-native tables of all measured literature values with hover-only metadata and linked references); `/catalog/` is hidden from the two-tab top navigation (`Releases & Docs`, `Elements`) and linked below each element page for full precomputed static datasheets and CSV downloads. Shared WASM binaries and deduplicated one-valence cores live under `/wasm/`.
- `fugu catalog-export` writes one `datasheet-v1` JSON plus four CSVs per species (code in `crates/fugu-cli/src/datasheet/`); `--n-step` (default 1) sets the Rydberg-table n spacing, and `--cores-only` exports only the deduplicated one-valence cores for WASM. `benchmarks/catalog_freeze.tar.gz` freezes the `--n-step 5` compact JSONs (refreshed via `make freeze-catalog`), and `pages/build.py` unpacks them and emits the CSVs in Python. Cores and CI solutions are cached in `$FUGU_CACHE_DIR` or `~/.cache/fugu`, which the Pages `site` job caches.
- Method tag: `ab_initio` (no measured energies, quantum defects, MQDT fits, or calibrated Brueckner scaling as input) or `semi_empirical` (anything that uses them). A value that returns a measured input unchanged is never a primary cell.
- Bracket rule: a reference is bracketed only when its sigma is present, fugu's sigma is present, and the reference sigma is smaller than fugu's. Cells without a fugu sigma show `σ n/a` and are never bracketed.
- Bracket references live in `atoms/refs/catalog_refs.json` (embedded via `include_str!`) and must cite measurements or literature. Citations naming ARC or PairInteraction are rejected at load. A new reference needs a stated sigma to ever bracket.
