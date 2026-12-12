# fugu: build, test, and documentation. Run from the repository root.
.PHONY: help build install uninstall test fmt fmt-check clippy check \
        manual tutorial note docs pages wasm catalog clean compare-baselines pages-test \
        validate ground-truth ground-truth-report validate-ground-truth compare-ground-truth baselines-venv \
        ground-truth-consistency check-ground-truth-consistency check-ground-truth-summary isotope-shifts

DOCS_OUT := docs/build
PYTHON ?= python3

help:  ## List targets
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-18s %s\n", $$1, $$2}'

build:  ## Build the fugu binary in release mode
	cargo build --release --workspace

install: build  ## Install `fugu` into ~/.cargo/bin
	cargo install --path crates/fugu-cli --force

uninstall:  ## Remove the installed binary
	cargo uninstall fugu-cli

test:  ## Run the Rust unit and integration test suite
	cargo test --release --workspace

fmt:  ## Format Rust sources
	cargo fmt --all

fmt-check:
	cargo fmt --all -- --check

clippy:
	cargo clippy --workspace --all-targets -- -D warnings

check: fmt-check clippy test pages-test check-ground-truth-consistency check-ground-truth-summary  ## Run correctness tests and check generated files
	$(PYTHON) tools/build_isotope_shifts.py --check
	$(PYTHON) tools/build_catalog_energies.py --check
	$(PYTHON) tools/build_atoms_db.py --check

validate: validate-ground-truth  ## Compare computed results with experimental and literature references
	cargo test --release -p fugu-cli --test ground_truth
	cargo test --release --test validation

validate-ground-truth:
	$(PYTHON) benchmarks/ground_truth/validate.py

ground-truth-consistency:  ## Regenerate the frozen database consistency report and flag list
	$(PYTHON) tools/ground_truth_consistency.py --regenerate

check-ground-truth-consistency:
	$(PYTHON) tools/ground_truth_consistency.py

isotope-shifts:  ## Regenerate isotope-shift fits with the catalog nuclear table
	cargo build --release -p fugu-cli
	$(PYTHON) tools/build_isotope_shifts.py

ground-truth: validate-ground-truth  ## Regenerate ground-truth scorecards, snapshots, and summary
	FUGU_GROUND_TRUTH_OUT="$(CURDIR)/benchmarks/ground_truth" cargo test --release -p fugu-cli --test ground_truth
	$(PYTHON) tools/ground_truth_report.py --write-summary benchmarks/ground_truth

check-ground-truth-summary:
	$(PYTHON) tools/ground_truth_report.py --check-summary benchmarks/ground_truth

ground-truth-report:  ## Compare fresh ground-truth scores with the baseline
	rm -f target/ground-truth-new/*.scorecard.md target/ground-truth-new/*.scores.json
	FUGU_GROUND_TRUTH_OUT="$(CURDIR)/target/ground-truth-new" cargo test --release -p fugu-cli --test ground_truth
	$(PYTHON) tools/ground_truth_report.py benchmarks/ground_truth target/ground-truth-new

pages-test:  ## Run the release-site Python tests (precision table, baselines, catalog plot)
	$(PYTHON) -m unittest discover -s pages/tests -t .

manual: build  ## Build docs/build/fugu-manual.pdf from live CLI reference and benchmarks
	@mkdir -p $(DOCS_OUT) target/manual
	./target/release/fugu reference > target/manual/cli-reference.json
	./target/release/fugu verify --all --json > target/manual/benchmarks.json
	typst compile --root . docs/manual.typ $(DOCS_OUT)/fugu-manual.pdf

tutorial: build  ## Build docs/build/fugu-tutorial.pdf from live CLI runs
	@mkdir -p $(DOCS_OUT) target/manual/tutorial
	$(PYTHON) tools/make_tutorial.py
	$(PYTHON) tools/make_figures.py
	typst compile --root . docs/tutorial.typ $(DOCS_OUT)/fugu-tutorial.pdf

note: tutorial  ## Build docs/build/fugu-note.pdf (technical note for researchers)
	@mkdir -p $(DOCS_OUT)
	typst compile --root . docs/note/note.typ $(DOCS_OUT)/fugu-note.pdf

docs: manual tutorial note  ## Build all three Typst documentation PDFs

pages: docs  ## Assemble the single-page release site and PDFs into _site/
	$(PYTHON) pages/build.py --docs-dir $(DOCS_OUT) --out _site

wasm:  ## Build zero-dependency browser WebAssembly calculator module
	cargo build --release --target wasm32-unknown-unknown -p fugu-wasm

catalog: build wasm  ## Assemble unified site and 28-species atomic-property data-sheet catalog + WASM into _site/
	$(PYTHON) pages/build.py --docs-dir $(DOCS_OUT) --out _site

clean:
	cargo clean
	rm -rf $(DOCS_OUT) target/manual _site

baselines-venv:
	$(PYTHON) -m venv target/baselines-venv
	target/baselines-venv/bin/pip install -q -r tools/baselines-requirements.txt

compare-baselines: baselines-venv  ## Regenerate benchmarks/baselines.json from pinned ARC/PairInteraction (needs network; isolated venv)
	target/baselines-venv/bin/python tools/compare_baselines.py --rows benchmarks/precision_rows.json --out benchmarks/baselines.json

compare-ground-truth: build baselines-venv  ## Generate ARC and PairInteraction comparison cells for every scored element (needs network)
	target/baselines-venv/bin/python tools/compare_ground_truth.py
