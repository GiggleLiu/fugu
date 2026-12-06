# fugu agent guide

`fugu` is a pure-Rust atomic structure library and CLI for Rydberg atom array scientists.

## Commands

- Build release binary: `make build`
- Format check, Clippy, all physics/benchmark/CLI tests, and site tests: `make check`
- Fast built-in verification (6 core checks): `./target/release/fugu verify`
- Full user-case benchmark verification (36 checks across all commands): `./target/release/fugu verify --all`
- Rebuild live tutorial captures, SVG plots, and all three Typst PDFs: `make docs`
- Assemble the two-page release site into `_site/`: `make pages`
- Regenerate the ARC/PairInteraction comparison snapshot `benchmarks/baselines.json` (needs network; isolated venv under `target/`): `make compare-baselines`

## Repository structure

- `crates/fugu/`: Core physics library (FE-DVR, ZORA Dirac-Fock, `j`-subshell RPA, Seaton R-matrix, Numerov, Lu-Fano MQDT, external fields, pair interactions) and integration benchmarks (`tests/physics.rs`, `tests/benchmarks.rs`).
- `crates/fugu-cli/`: Primary `fugu` CLI binary and contract tests (`tests/cli.rs`).
- `atoms/`: Provenance-backed JSON database of 28 atoms and ions (alkali, alkaline-earth, Yb, and trapped ions) compiled into the binary.
- `docs/`: Typst sources for the API manual (`manual.typ`), worked tutorial (`tutorial.typ`), and researcher technical note (`note/note.typ`).
- `pages/`: Two-page GitHub Pages release site (`build.py`, `home.html`, `catalog.html`, `precision.py` comparison table, `tests/`).
- `benchmarks/`: `precision_rows.json` (frozen comparison rows and experimental references) and `baselines.json` (ARC/PairInteraction snapshot).
- `tools/`: Live tutorial capture runner (`make_tutorial.py`), figure generator (`make_figures.py`), atom database generator (`build_atoms_db.py`), and ARC/PairInteraction baseline runner (`compare_baselines.py`).

## Validation rules

- Run `make check` before every commit. All formatting, Clippy warnings (`-D warnings`), physics tests, benchmark tests, and CLI contract tests must pass.
- Do not fabricate numbers in docs or plots. Manual flags, conformance tables, tutorial outputs, and figures are generated directly from `./target/release/fugu`.
- Do not loosen physical benchmark tolerances to mask a regression; inspect the underlying physics first.
- Keep machine-specific paths out of committed files and Makefiles.
- The precision table's rows are fixed in `benchmarks/precision_rows.json`; never add, drop, or change a row because of its results. ARC and PairInteraction are used only by `tools/compare_baselines.py`, never by fugu.
