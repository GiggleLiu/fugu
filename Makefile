# fugu: build, test, and documentation. Run from the repository root.
.PHONY: help build install uninstall test fmt fmt-check clippy check \
        manual tutorial note docs pages clean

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

check: fmt-check clippy test  ## fmt, clippy, and tests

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

catalog: build  ## Export static AMO Atomic Properties Catalog into _site/catalog/
	@mkdir -p _site/catalog
	cp pages/catalog.html _site/catalog/index.html
	./target/release/fugu catalog-export --out-dir _site/catalog

clean:
	cargo clean
	rm -rf $(DOCS_OUT) target/manual _site
