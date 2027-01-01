# fugu: build, test, and documentation. Run from the repository root.
.PHONY: help build install uninstall test fmt fmt-check clippy check \
        manual tutorial note docs docs-ci pages serve wasm catalog freeze-catalog clean compare-baselines pages-test \
        validate validate-physics score score-plan score-ab-initio score-ab-initio-plan ground-truth ground-truth-canary ground-truth-report validate-ground-truth compare-ground-truth baselines-venv \
        ground-truth-consistency check-ground-truth-consistency check-ground-truth-summary isotope-shifts \
        score-lab score-lab-plan check-lab

DOCS_OUT := docs/build
SERVE_PORT ?= 8000
CHECK_FUGU ?= $(or $(CARGO_TARGET_DIR),target)/fast-test/fugu
PYTHON ?= $(shell for py in python3.13 python3.12 python3.11 python3.10 python3; do command -v $$py >/dev/null 2>&1 && { echo $$py; break; }; done)

help:  ## List targets
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-18s %s\n", $$1, $$2}'

build:  ## Build the fugu binary in release mode
	cargo build --release --workspace

install: build  ## Install `fugu` into ~/.cargo/bin
	cargo install --path crates/fugu-cli --force

uninstall:  ## Remove the installed binary
	cargo uninstall fugu-cli

test:  ## Run the Rust unit and integration test suite
	cargo test --profile fast-test --workspace

fmt:  ## Format Rust sources
	cargo fmt --all

fmt-check:
	cargo fmt --all -- --check

clippy:
	cargo clippy --workspace --all-targets -- -D warnings

check: fmt-check clippy test pages-test check-ground-truth-consistency check-ground-truth-summary check-lab  ## Run correctness tests and check generated files
	$(PYTHON) tools/build_isotope_shifts.py --check --fugu "$(CHECK_FUGU)"
	$(PYTHON) tools/build_catalog_energies.py --check
	$(PYTHON) tools/build_atoms_db.py --check
	$(PYTHON) tools/freeze_catalog.py --check
	$(PYTHON) benchmarks/ground_truth/ab_initio/summary.py --check

score-lab-plan:  ## List frozen lab cases and time points without running simulations
	$(PYTHON) -B benchmarks/lab/score.py --plan $(if $(SUITE),--suite "$(SUITE)")

score-lab:  ## Compare lab trajectories with frozen data (SUITE=sr87, sr88, ramp or noise)
ifndef LAB_FUGU
	cargo build --release -p fugu-cli
endif
	$(PYTHON) -B benchmarks/lab/score.py --fugu "$(or $(LAB_FUGU),$(or $(CARGO_TARGET_DIR),target)/release/fugu)" $(if $(SUITE),--suite "$(SUITE)")

check-lab:  ## Check the lab data, scorecard and scorer without running simulations
	$(PYTHON) -B -m unittest discover -s benchmarks/lab

score-ab-initio-plan: export FUGU_SCORE_PLAN=1
score-ab-initio-plan: score-ab-initio  ## Preview the zero-catalog EA commands and row counts

score-ab-initio:  ## Compare pure EA-CCSD with measurements (ELEMENT=Li QUANTITY=transition_frequency)
	cargo test --release -p fugu-cli --test ground_truth -- --ignored --exact test_ab_initio_score --nocapture

score-plan: export FUGU_SCORE_PLAN=1
score-plan: score  ## Preview matching rows and unique commands without running solvers

score:  ## Score selected quantities and species (QUANTITY=c6 ELEMENT=Sr,Mg)
	@test -n "$$QUANTITY" || { echo 'Usage: make score QUANTITY=c6 [ELEMENT=Sr]' >&2; exit 2; }
	cargo test --release -p fugu-cli --test ground_truth -- --ignored --exact test_ground_truth_quantity --nocapture

validate: validate-ground-truth  ## Compare computed results with experimental and literature references
	cargo test --release -p fugu-cli --test ground_truth
	$(MAKE) validate-physics

validate-physics:  ## Run the all-species E1 sweep and physics comparisons without database scoring
	$(MAKE) score-lab
	cargo test --release -p fugu --lib -- --ignored --exact divalent::tests::test_stored_table_has_no_entry_a_table_replaces
	cargo test --release --test validation
	cargo test --release -p fugu-cli --test validation -- --ignored --exact hyperfine::test_potassium_quadrupole_b_and_excited_state_hyperfine_accuracy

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
	$(PYTHON) tools/benchmark_mosaic.py

check-ground-truth-summary:
	$(PYTHON) tools/ground_truth_report.py --check-summary benchmarks/ground_truth
	$(PYTHON) tools/benchmark_mosaic.py --check

ground-truth-canary:  ## Run the live 12-row cross-species canary against committed ground-truth snapshots
	cargo test --release -p fugu-cli --test ground_truth -- --ignored --exact test_ground_truth_canary --nocapture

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

# Use the packaged release binary for command metadata. Keep CI inputs separate
# from the locally generated numerical reports and live transcripts.
docs-ci:  ## Render release PDFs without running benchmarks or simulations
	@mkdir -p $(DOCS_OUT) target/manual-ci
	./target/release/fugu reference > target/manual-ci/cli-reference.json
	$(PYTHON) tools/make_tutorial.py --commands-only > target/manual-ci/commands.json
	typst compile --root . --input mode=ci --input artifacts=../target/manual-ci docs/manual.typ $(DOCS_OUT)/fugu-manual.pdf
	typst compile --root . --input mode=ci docs/tutorial.typ $(DOCS_OUT)/fugu-tutorial.pdf
	typst compile --root . docs/note/note.typ $(DOCS_OUT)/fugu-note.pdf

pages: docs  ## Assemble the release site and PDFs into _site/
	$(PYTHON) pages/build.py --docs-dir $(DOCS_OUT) --out _site

wasm:  ## Build zero-dependency browser WebAssembly calculator module
	cargo build --release --target wasm32-unknown-unknown -p fugu-wasm

catalog: build wasm  ## Assemble unified site with live 28-species catalog-export + WASM into _site/
	$(PYTHON) pages/build.py --docs-dir $(DOCS_OUT) --out _site --live-catalog

freeze-catalog: build  ## Refresh benchmarks/catalog_freeze.tar.gz (--n-step 5 compact JSONs)
	$(PYTHON) tools/freeze_catalog.py

serve:  ## Assemble a fast local preview of the site into _site/ and serve it on SERVE_PORT (default 8000)
	$(PYTHON) pages/build.py --docs-dir $(DOCS_OUT) --out _site --no-fugu --base-url http://localhost:$(SERVE_PORT)
	@echo "Serving http://localhost:$(SERVE_PORT) (Ctrl-C to stop)"
	cd _site && $(PYTHON) -m http.server $(SERVE_PORT)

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
