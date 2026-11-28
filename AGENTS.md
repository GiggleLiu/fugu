# fugu agent guide

`fugu` is a pure-Rust atomic structure library and CLI for Rydberg atom array scientists.

## Commands

- Build release binary: `make build`
- Format check, Clippy, and all physics/benchmark/CLI tests: `make check`
- Fast built-in verification (6 core checks): `./target/release/fugu verify`
- Full user-case benchmark verification (36 checks across all commands): `./target/release/fugu verify --all`
- Rebuild live tutorial captures, SVG plots, and all three Typst PDFs: `make docs`
- Assemble the single-page release site into `_site/`: `make pages`

## Repository structure

- `crates/fugu/`: Core physics library (FE-DVR, ZORA Dirac-Fock, `j`-subshell RPA, Seaton R-matrix, Numerov, Lu-Fano MQDT, external fields, pair interactions) and integration benchmarks (`tests/physics.rs`, `tests/benchmarks.rs`).
- `crates/fugu-cli/`: Primary `fugu` CLI binary and contract tests (`tests/cli.rs`).
- `atoms/`: Provenance-backed JSON database of 13 alkali and alkaline-earth isotopes compiled into the binary.
- `docs/`: Typst sources for the API manual (`manual.typ`), worked tutorial (`tutorial.typ`), and researcher technical note (`note/note.typ`).
- `pages/`: Single-page GitHub Pages release site (`build.py`, `template.html`, `install.sh`, `install.ps1`).
- `tools/`: Live tutorial capture runner (`make_tutorial.py`), figure generator (`make_figures.py`), and atom database generator (`build_atoms_db.py`).

## Validation rules

- Run `make check` before every commit. All formatting, Clippy warnings (`-D warnings`), physics tests, benchmark tests, and CLI contract tests must pass.
- Do not fabricate numbers in docs or plots. Manual flags, conformance tables, tutorial outputs, and figures are generated directly from `./target/release/fugu`.
- Do not loosen physical benchmark tolerances to mask a regression; inspect the underlying physics first.
- Keep machine-specific paths out of committed files and Makefiles.
