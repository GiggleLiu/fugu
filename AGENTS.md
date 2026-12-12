# fugu agent guide

`fugu` is a pure-Rust atomic structure library and CLI for Rydberg atom array scientists.

## Commands

- Build release binary: `make build`
- Formatting, Clippy, Rust correctness tests, site tests, and generated-file checks: `make check`
- Ground-truth and literature comparisons: `make validate`
- Fast built-in verification (6 core checks): `./target/release/fugu verify`
- Full user-case benchmark verification (36 checks across all commands): `./target/release/fugu verify --all`
- Rebuild live tutorial captures, SVG plots, and all three Typst PDFs: `make docs`
- Assemble the two-page release site into `_site/`: `make pages`
- Regenerate the ARC/PairInteraction comparison snapshot `benchmarks/baselines.json` (needs network; isolated venv under `target/`): `make compare-baselines`

## Repository structure

- `crates/fugu/`: Core physics library (FE-DVR, ZORA Dirac-Fock, `j`-subshell RPA, Seaton R-matrix, Numerov, Lu-Fano MQDT, external fields, pair interactions).
- `crates/fugu-cli/`: Primary `fugu` CLI binary and contract tests.
- `atoms/`: Provenance-backed JSON database of 28 atoms and ions (alkali, alkaline-earth, Yb, and trapped ions) compiled into the binary.
- `docs/`: Typst sources for the API manual (`manual.typ`), worked tutorial (`tutorial.typ`), and researcher technical note (`note/note.typ`).
- `pages/`: Two-page GitHub Pages release site (`build.py`, `home.html`, `catalog.html` (renders the atomic-property data sheets), `precision.py` comparison table, `tests/`).
- `benchmarks/`: `precision_rows.json` (frozen comparison rows and experimental references) and `baselines.json` (ARC/PairInteraction snapshot).
- `tools/`: Live tutorial capture runner (`make_tutorial.py`), figure generator (`make_figures.py`), atom database generator (`build_atoms_db.py`), and ARC/PairInteraction baseline runner (`compare_baselines.py`).

## Validation rules

- Run `make check` before every commit. Physics changes must also pass `make validate`.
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

- `fugu catalog-export` writes one `datasheet-v1` JSON plus four CSVs per species (code in `crates/fugu-cli/src/datasheet/`); `--n-step` (default 1) sets the Rydberg-table n spacing. `pages/catalog.html` renders the JSON. Cores and CI solutions are cached in `$FUGU_CACHE_DIR` or `~/.cache/fugu`, which the Pages `site` job caches.
- Method tag: `ab_initio` (no measured energies, quantum defects, MQDT fits, or calibrated Brueckner scaling as input) or `semi_empirical` (anything that uses them). A value that returns a measured input unchanged is never a primary cell.
- Bracket rule: a reference is bracketed only when its sigma is present, fugu's sigma is present, and the reference sigma is smaller than fugu's. Cells without a fugu sigma show `σ n/a` and are never bracketed.
- Bracket references live in `atoms/refs/catalog_refs.json` (embedded via `include_str!`) and must cite measurements or literature. Citations naming ARC or PairInteraction are rejected at load. A new reference needs a stated sigma to ever bracket.
