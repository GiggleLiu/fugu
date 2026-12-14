# Release site cleanup, element-card redesign, frozen catalog, and function calculator

Date: 2026-12-13
Status: draft for approval

## Intent

The fugu release site (`giggleliu.github.io/fugu`, assembled by `pages/build.py`) currently mixes three distinct jobs into an overlapping navigation structure: **Releases & Docs** (`/`), **AMO Atom Catalog** (`/catalog/`), and **Element cards** (`/cards/`). The element cards were built to replace the dense catalog with a compact, high-signal static reference per element, yet commit `154f761` kept both in the top bar while leaving the interactive browser calculator buried as a tab inside `/catalog/`.

Separating the site along a clear functional boundary solves the clutter and fixes the missing data:

- **Static reference (constants and curated tables):** Compact **Element cards** (`/cards/`) are the primary atomic-data directory, with inline expansion for the full measured database in `<El>.card.json` and a **Details** link below each card into `/catalog/#<species>` for the frozen precomputed sheets, plots, and CSVs.
- **Interactive mappings (functions of user parameters):** A dedicated **Calculator** (`/calculator/`) backed by `fugu_wasm.wasm` handles calculations that do not belong in static tables, such as choosing any pair of levels to compute a transition or pair interaction, or choosing any laser frequency/wavelength or magnetic field to compute polarizability, light shifts, or Zeeman curves.

This redesign also fixes two technical issues:

1. **Missing data and slow builds.** Local `make serve` passes `--no-fugu`, skipping `fugu catalog-export`, so `/catalog/` ships empty. Running `fugu catalog-export` across all 28 isotopes takes 3 to 4 minutes of CPU and emits roughly 27 MB of pretty JSON, CSVs, and relativistic cores. Freezing `--n-step 5` compact JSONs in git (`benchmarks/catalog_freeze.tar.gz`, ~300 KB) and generating CSVs in Python makes every site build complete in under 2 seconds.
2. **Visual split.** Individual element cards currently bypass `pages/template.html`, dropping the site header, teal palette, and dark mode. The `/cards/` index is a flat ungrouped list of 18 boxes, and home page task cards stack in a single column while the hero CTA still points to `/catalog/`.

## Goals

- Clean top navigation with three non-overlapping tabs: **Releases & Docs** (`/`), **Elements** (`/cards/`), and **Calculator** (`/calculator/`). Remove `/catalog/` from the top navigation bar and point the home hero secondary button to `cards/`.
- Keep each element card compact on first load (high-signal overview plus clean single-page A4 print output), while letting readers expand the remaining measured rows from `<El>.card.json` right in place.
- Place a **Details** bar below each element card linking to:
  - Per-isotope frozen computed datasheets (`../catalog/#<species>`) for full static tables, polarizability and pair-potential plots, and CSV downloads.
  - The interactive calculator pre-selected to that element's isotope (`../calculator/#<species>`).
- Freeze the 28-species `fugu catalog-export --n-step 5` compact JSON bundle in `benchmarks/catalog_freeze.tar.gz` (~300 KB), refreshed via `make freeze-catalog`. Unpack JSONs and emit CSVs in Python inside `pages/build.py` so `make serve`, `make pages`, and CI produce populated `/catalog/` pages in under 2 seconds.
- Elevate the WebAssembly calculator into its own `/calculator/` page modeled explicitly as parameter-to-property functions, extending `fugu-wasm` to support arbitrary pair-of-levels transitions (`transition`) and arbitrary-state/frequency polarizability (`pol` with state and wavelength or frequency input), alongside `rydberg_state`, `pair` (homonuclear and heteronuclear level pairs), and `breit_rabi`.
- Add a fast `--cores-only` mode to `fugu catalog-export` so CI and local WASM builds emit the 12 one-valence core JSON files in ~1 second without running the slow Rydberg export loop.
- Unify Home, Elements index, Element Cards, Catalog details, and Calculator under `pages/template.html` with full light/dark mode support, including a theme-aware SVG Grotrian level diagram.

## Non-goals

- Changing the approved home-page narrative order or fixed comparison rows (`benchmarks/precision_rows.json` stays untouched; Precision table stays before Install; task cards stay after Install).
- Changing how `benchmarks/ground_truth/` or `pages/card_data.py` selects, deduplicates, or scores measured values.
- Adding new physics solvers or new species to `atoms/` (new WASM ops only wrap existing `fugu` library functions).
- Removing `fugu catalog-export` from the CLI or breaking standalone headless-Chrome A4 PDF generation in `pages/cards/render.py`.

## Anti-goals

- Keeping `/catalog/` in the top navigation bar or shipping an empty `/catalog/` in `make serve`.
- Committing 27 MB of pretty JSON, duplicate CSVs, or 7.5 MB of relativistic core files to git.
- Turning the default view of an element card into a long multi-screen wall of rows; compact overview comes first, full rows expand on demand.
- Mixing static lookup tables into the Calculator or hiding parameter-driven functions inside `/catalog/`.
- Breaking single-page A4 printing of element cards or leaving hardcoded light-only SVG colors in dark mode.

## Constraints

- `make check` must pass (Rust fmt, Clippy, Rust tests including `fugu-wasm`, Python `pages-test`, generated-file checks).
- `make serve` must assemble a working local site (Home, Elements index, all 18 Element cards, populated `/catalog/` detail views with CSVs, and `/calculator/` shell) in under 3 seconds without running full `fugu catalog-export`.
- `benchmarks/catalog_freeze.tar.gz` must be deterministic (sorted member paths, normalized tar and gzip timestamps `mtime=0`, compact JSON) so refreshing unchanged data produces zero spurious diff.
- Existing `fugu-wasm` JSON-RPC operations (`list_atoms`, `load_core`, `pol`, `breit_rabi`, `rydberg_state`, `pair`) must remain backward compatible with CI's Node.js WASM smoke test in `.github/workflows/pages.yml` (new fields on `pol` must be optional with defaults matching today's ground-state behavior).
- `pages/cards/render.py` standalone CLI (`python3 pages/cards/render.py <card-json-dir> <out-dir>`) and `pages/tests/test_cards_render.py` must continue working.
- No machine-specific paths in committed files or `Makefile`.

## Approaches considered

1. **Freeze compact `--n-step 5` catalog JSONs, make Element Cards the primary static reference, hide `/catalog/` behind a Details link below each card, and move WASM functions to `/calculator/` (chosen).**
   - Separates static lookup tables (Elements + Details) from parameter-driven functions (Calculator), eliminates top-nav duplication, keeps local `make serve` and CI fast and populated (~300 KB freeze in git), and supports `fugu_wasm.wasm` cores quickly via `--cores-only`.
   - Trade-off: adds ~300 KB of frozen catalog JSON in git refreshed via `make freeze-catalog`, and static Rydberg tables in `/catalog/` step by 5 in `n` (30, 35, ..., 100) while arbitrary `n` stays available live in `/calculator/`.
2. **Same card-first layout and Details link, but leave `/catalog/` unfrozen (CI and `make catalog` only).**
   - Zero frozen files in git, but local `make serve` has empty `/catalog/` pages and CI spends 3 to 4 minutes running `fugu catalog-export` on every deploy.
3. **Delete `/catalog/` and WASM from the website completely, keeping only Element Cards.**
   - Simplest possible build, but loses static polarizability/pair curves, CSV downloads, and all interactive browser calculations.

The user picked **Approach 1** and clarified that the Calculator exists for parameter-driven mappings/functions rather than static reference tables.

## Design

### 1. Site navigation and URL map

- Top navigation in `pages/template.html` has three links:
  - `Releases & Docs` -> `__HOME_HREF__` (`active_nav == "home"`)
  - `Elements` -> `__CARDS_HREF__` (`active_nav == "cards"`)
  - `Calculator` -> `__CALC_HREF__` (`active_nav == "calculator"`)
- `/catalog/` is omitted from the top navigation bar. When rendering `/catalog/index.html`, `active_nav` is `"cards"` (it acts as a deep detail view beneath Elements), and the page displays a contextual breadcrumb `<- Back to <El> element card` plus `All elements` and `Open in calculator ->`.
- Home hero CTAs:
  - Primary: `Install` -> `#install-heading`
  - Secondary: `Browse elements` -> `cards/`

### 2. Frozen catalog pipeline and fast core export

#### Freezing script (`tools/freeze_catalog.py` and `make freeze-catalog`)

- `make freeze-catalog` depends on `build` and runs `$(PYTHON) tools/freeze_catalog.py`.
- `tools/freeze_catalog.py`:
  1. Runs `./target/release/fugu catalog-export --n-step 5 --out-dir <tmpdir>` across all 28 built-in isotopes.
  2. Reads `catalog.json` and every `<stem>.json`, and normalizes metadata deterministically (builder call: if an existing `benchmarks/catalog_freeze.tar.gz` has identical 28 species sheets and `species` summaries ignoring `commit` and `generated`, preserve the prior `commit` and `generated` values so unchanged refreshes produce zero diff; when data changes, set `commit` to `git rev-parse --short HEAD` and `generated` to the UTC commit timestamp of `HEAD`).
  3. Re-serializes each JSON file compactly (`separators=(",", ":")`, `ensure_ascii=False`) and packs ONLY `catalog.json` and the 28 `<stem>.json` files into `benchmarks/catalog_freeze.tar.gz` (no CSVs, no `cores/`).
  4. Uses deterministic archive settings: sorted member names, `mtime=0`, `uid=0`, `gid=0`, `uname=""`, `gname=""`, `gzip.GzipFile(..., mtime=0)`.
  5. Supports `--check` to verify `benchmarks/catalog_freeze.tar.gz` exists, parses as `datasheet-v1`, and covers all 28 species in `atoms/[0-9]*.json`.
- Generate and commit the initial `benchmarks/catalog_freeze.tar.gz` during implementation.

#### Unpacking and Python CSV generation in `pages/build.py`

- Add CLI arguments to `pages/build.py`:
  - `--catalog-freeze <path>` (default `benchmarks/catalog_freeze.tar.gz`)
  - `--live-catalog` (opt-in flag to run live `fugu catalog-export` instead of the freeze)
- Default build flow for `_site/catalog/`:
  - Unpack `catalog.json` and all 28 `<stem>.json` files from `benchmarks/catalog_freeze.tar.gz`.
  - Generate all four CSV files per species (`<stem>-levels.csv`, `<stem>-transitions.csv`, `<stem>-polarizability.csv`, `<stem>-rydberg.csv`) in Python directly from the unpacked JSON, reproducing the exact 13-column `CSV_HEADER` schema from `crates/fugu-cli/src/datasheet/export.rs`:
    `key,label,value,unc,unit,method,reference_value,reference_unc,citation,bracket,cmd,json_path,omitted_reason`
    with RFC 4180 quoting and `\r\n` line endings, covering both computed cells and omitted quantities.
  - Validate completeness with `missing_catalog_csvs(cat_out)`.
- Because this needs no `fugu` binary and finishes in under 1 second, `make serve` (`--no-fugu`) always builds fully populated `/catalog/` detail pages and CSVs.

#### Fast `--cores-only` export (`crates/fugu-cli/src/datasheet/export.rs`)

- Add `#[arg(long)] cores_only: bool` to `Commands::CatalogExport` in `crates/fugu-cli/src/main.rs`.
- When `--cores-only` is set, `export_cores_only(out_dir, species, cache)` creates `<out_dir>/cores/`, loads each one-valence species via `AlkaliAtom::new_with_cache`, writes its deduplicated `core_v2_*.json` via existing `write_core`, and exits without computing levels, transitions, polarizability, Rydberg tables, or JSON/CSV sheets.
- In `pages/build.py`: copy `fugu_wasm.wasm` (when present) into `_site/calculator/fugu_wasm.wasm`, and when `fugu_bin` is available and `_site/calculator/cores` is missing, run `[fugu_bin, "catalog-export", "--cores-only", "--out-dir", str(calc_out)]` so the Calculator has all 12 precomputed alkali cores in ~1 second (warm cache) without running the full catalog export.

### 3. Home page design polish (`pages/home.html` and `pages/build.py`)

Keep the approved section order (`Precision table` -> `Install` -> `What you can compute` -> `Documentation`) and fixed precision rows (`benchmarks/precision_rows.json`):

- **Hero quick-access strip:** Below the `Install` and `Browse elements` CTAs, add a compact row of quick-jump pills for commonly used species (`Rb`, `Sr`, `Yb`, `Cs`, `Ca+`, `Ba+`, plus `All 18 ->`) linking to `cards/<El>.html` and `cards/`.
- **Precision table polish:** Cleaner table spacing, stronger visual hierarchy on group rows and `is-best` cells, and crisp horizontal scroll behavior on mobile.
- **Task cards ("What you can compute"):** Upgrade `.task-grid` from 1 column to a responsive 2x2 grid (`repeat(2, minmax(0, 1fr))` on desktop, `1fr` below `740px`), and add copy buttons to each `$ fugu ...` command bar.
- **Remove dead CSS:** Delete unused `.cap-grid`, `.cap-card`, `.quick-stack`, and `.scope-note` rules from `pages/home.html`.

### 4. Elements index redesign (`pages/cards/index.html` and `pages/build.py`)

- **Filter and search bar:** Class filter segmented control (`All`, `Alkali`, `Alkaline-earth & Yb`, `Trapped ions`) paired with instant search matching symbol, element name, or isotope label (`87Sr`, `40Ca+`, `Rubidium`).
- **Three grouped sections**, sorted by atomic number `Z` within each group (derived from `atoms/*.json` `atom_class` and card `charge`, zero element-name hardcoding):
  1. **Alkali metals** (including Hydrogen): `H`, `Li`, `Na`, `K`, `Rb`, `Cs`, `Fr`
  2. **Alkaline-earth & Ytterbium**: `Mg`, `Ca`, `Sr`, `Ba`, `Yb`
  3. **Trapped ions**: `Be+`, `Mg+`, `Ca+`, `Sr+`, `Ba+`, `Yb+`
- **Rich element tile:** Periodic badge (`Z`, serif symbol with superscript `+` when charged, atomic weight), element name, ground-state term, built-in fugu isotopes (`85Rb, 87Rb`), and measured-value / paper count (`527 values · 46 papers`).
- **Footer utility strip:** Discreet link to `../catalog/` for full precomputed datasheets and `../calculator/` for interactive calculations.

### 5. Element card redesign (`pages/cards/render.py`, `pages/cards/cards.css`, `pages/level_diagram.py`)

- **Unified template on screen, crisp A4 sheet in print:**
  - Add `web_fragment(card, *, catalog_species: list[str], prev_species: str | None, next_species: str | None) -> tuple[str, str, str]` to `pages/cards/render.py`, keeping standalone `page(card, caps)` / `build(card)` intact for A4 Chrome print fitting.
  - `pages/build.py` renders every `/cards/<El>.html` inside `pages/template.html` (`main_class="is-wide"`, `active_nav="cards"`), unifying colors to fugu's teal palette (`--accent`, `--surface`, `--ink`, `--rule`) and full dark mode.
  - `@media print` hides the site header, footer, card toolbar, details bar, and expanded drawers, resets colors for crisp print contrast on white, and prints `<article class="card">` on one A4 page.
- **Card toolbar:** `<- All elements`, compact prev/next element links, `Print A4 card` button (`window.print()`), and `Download JSON` (`<El>.card.json`).
- **Screen layout:** Keep the signature periodic tile + element title + isotope abundance/spin table header and hero band (SVG diagram beside `Optical lines and levels`). Replace CSS multi-column `columns: 2` on screen with a clean responsive 2-column CSS Grid of subtle section cards (reverting to tight 2-column flow in `@media print`).
- **Theme-aware Grotrian diagram (`pages/level_diagram.py`):** Use CSS custom properties with print-safe hex fallbacks (`var(--diag-ink, #1d2733)`, `var(--diag-muted, #66717d)`, `var(--diag-bg, #ffffff)`, `var(--diag-grid, #e6eaee)`, `var(--diag-ryd, #9aa5b0)`) inside the SVG `<style>`, and in dark mode adjust `--diag-*` tokens plus a mild brightness/saturation boost on transition lines and wavelength labels so colored lines stay legible against dark surfaces.
- **Compact by default, inline full-table expansion:** Keep the initial 3-row/series compact view per section. Turn the `"N more values in the database"` footer row into an interactive button (`Show all M values`) that fetches `<El>.card.json` once on click, renders all rows/series for that section in place (with an inline filter box for large sections > 15 rows and full source bibliography updates), and collapses cleanly back to the compact view.
- **Details bar below the card:**
  - Shows per-isotope links derived from `atoms/[0-9]*.json` matching that element and charge:
    - **Computed datasheets:** e.g. `85Rb datasheet ->` (`../catalog/#85Rb`), `87Rb datasheet ->` (`../catalog/#87Rb`)
    - **Interactive calculator:** `Open in calculator ->` (`../calculator/#<primary-isotope>`)
  - Secondary link to download `<El>.card.json`.

### 6. Catalog detail page (`/catalog/index.html`)

- **Hash deep-linking:** Read `location.hash` on load (`#87Rb`, `#40Ca+`, or element symbol `#Rb` resolving to its first isotope) and update hash on species switch.
- **Contextual breadcrumb bar:** Display `<- Back to <El> element card` (`../cards/<El>.html`), `All elements` (`../cards/`), and `Open in calculator ->` (`../calculator/#<active-species>`).
- **Remove the buried WASM tab from `/catalog/`:** `/catalog/` focuses strictly on static computed datasheets (Levels, Transitions, Polarizability, Rydberg series, Compare all, Downloads & CLI), while all interactive WASM calculations live on `/calculator/`.

### 7. Dedicated function-oriented Calculator (`/calculator/index.html` and `crates/fugu-wasm`)

#### New and upgraded WASM operations in `crates/fugu-wasm/src/lib.rs`

All new fields are optional so existing JSON-RPC calls (including the CI Node.js smoke test) keep working identically:

1. **`transition` (new):** Given `{ op: "transition", species, state1, state2, intensity_w_cm2? }`:
   - Parses `state1` and `state2` via `StateSpec::parse` (supports alkali e.g. `"5S1/2"`, `"5P3/2"`, `"70S1/2"` and divalent e.g. `"5_1S0"`, `"5_3P1"`, `"60_3S1"`).
   - Computes level energies, transition vacuum wavelength (nm), transition frequency (GHz / THz), multipole check (E1 via `compute_single_photon_drive` + reduced E1, Einstein A, natural linewidth, saturation intensity, Rabi frequency if `intensity_w_cm2` provided; or E2 fallback via `reduced_e2` + `einstein_a_e2` when `|Δl| in {0, 2}` and E1 is forbidden), with uncertainties where fugu provides them.
   - Works in milliseconds for all one-valence species (`AlkaliAtom`), `Yb`, and divalent Rydberg transitions (where at least one state lies outside `low_n_levels_cm`).
   - **Divalent low-`n` CI guard (Option A, user decision):** Before invoking `DivalentAtom::e1_dispatch`, check whether both states are in `low_n_levels_cm` and `low_n_e1_supported(z)` is true (`Mg`, `Ca`, `Sr`, `Ba`). If so, do not launch the 46-second uncached 4c-CI solve in WASM; instead return `ok: false` with a clear message naming the exact CLI command (`fugu transition <species> <state1> <state2>`) and noting that fixed low-lying lines are precomputed on the Element Card and Datasheet.
2. **`pol` (extended, backward compatible):** `{ op: "pol", species, wavelength_nm?, frequency_thz?, state?, intensity_w_cm2?, power_mw?, waist_um? }`:
   - Accepts either `wavelength_nm` (0 = DC) or `frequency_thz` (converted via `c / ν`).
   - **One-valence species:** Optional `state` string defaults to ground state when omitted (preserving exact existing behavior). When provided, parses `(n, l, j, f)` via `StateSpec` and calls `atom.polarizability(n, l, j, f, wl)` returning scalar, vector, and tensor polarizability plus uncertainty.
   - **Divalent species (Option A, user decision):** Keeps using `dynamic_polarizability_clock_au(wavelength_nm)` for the 8 `Sr` and `Yb` isotopes (`1S0` and `3P0`). When `state` is omitted, preserves the exact existing response shape `{ alpha_scalar_au, alpha_3p0_au }` for CI backward compatibility. When `state` names `<n0>_1S0` or `<n0>_3P0`, sets `selected_state` and `selected_alpha_au` to that clock state so AC Stark shift and trap depth apply to the requested state. For `24Mg`, `40Ca`, `138Ba` (which lack embedded clock polarizability tables) or non-clock divalent states, returns `ok: false` with a clear message naming `fugu pol <species> --ab-initio-ci` (and pointing to the precomputed Datasheet).
   - When `intensity_w_cm2` or both `power_mw` and `waist_um` (Gaussian peak intensity `I = 2P / (π w₀²)`) are provided, also returns scalar AC Stark shift in MHz and trap depth in µK derived from `selected_alpha_au` (or `alpha_scalar_au`) and `I`.
3. **`rydberg_state` (existing, exposed for both alkali and divalent):** `{ op: "rydberg_state", species, n, l, s?, j, temp_k }` — add optional `s` (0 or 1, default 0) for divalent species so users can query triplet (`3S1`, `3P`, `3D`) as well as singlet (`1S0`) Rydberg states.
4. **`pair` (existing):** Already supports homonuclear and heteronuclear pairs (`species`, `n, l, s, j`, `species2`, `n2, l2, s2, j2`), interatomic angle `theta_deg`, `e_field_v_cm`, `b_field_gauss`, `r_min`, `r_max`, `omega_mhz` — expose pair-of-levels controls cleanly in the UI (same-state default with an optional "Heteronuclear / different second state & fields" expandable section).
5. **`breit_rabi` (existing, previously hidden):** `{ op: "breit_rabi", species, b_min, b_max, steps }` — expose hyperfine Zeeman splitting vs magnetic field for alkali species, with an inline SVG plot of the magnetic sublevel energies.

#### Calculator page UI (`pages/calculator.html`)

- Uses `pages/template.html` (`main_class="is-wide"`, `active_nav="calculator"`).
- **Clean two-panel or stacked workbench:**
  - **Function selector tabs:**
    1. `Transition (Level 1 -> Level 2)` — pick species, pick or type `state1` & `state2` (populated with sensible preset dropdown options from the species' low-lying levels plus free input for arbitrary `n`), optional laser intensity `I (W/cm²)` -> wavelength, frequency, dipole matrix element, Einstein A, linewidth, `I_sat`, Rabi frequency, plus equivalent `fugu transition ...` CLI command.
    2. `Laser & Polarizability (λ or ν)` — pick species, state (ground or excited), enter wavelength (nm) OR frequency (THz) (toggled cleanly), optional laser power (mW) & beam waist (µm) -> `α_scalar`, `α_vector`, `α_tensor`, AC Stark shift (MHz), trap depth (µK), plus `fugu pol ...` CLI command.
    3. `Rydberg State (n, l, j, T)` — arbitrary quantum numbers + temperature -> binding energy, excitation energy, quantum defect, `τ(0 K)`, `τ(T)`, BBR decay rate, plus `fugu lifetime ...` CLI command.
    4. `Pair Interaction (State 1 + State 2)` — homonuclear or heteronuclear Rydberg pair + `R` range + optional angle/E/B fields -> `C_6`, blockade radius `R_b`, interactive SVG `V(R)` plot, plus `fugu pair ...` CLI command.
    5. `Zeeman / Breit-Rabi (B field)` — alkali species + `B_min..B_max` (Gauss) -> inline SVG Zeeman level diagram and clock-transition sensitivity table, plus `fugu breit-rabi ...` CLI command.
  - **Species selector & URL hash:** Reads `#<species>` on load (so `Open in calculator ->` from an element card lands straight on that isotope) and loads `fugu_wasm.wasm` + `cores/<core>.json` lazily on first calculation.
  - **Graceful fallback when WASM is absent:** `pages/build.py` injects `const HAS_WASM = true/false;` based on whether `fugu_wasm.wasm` was copied to `_site/calculator/`. When `false` (e.g. `make serve` before running `make wasm`), the Calculator page still shows its full interface, species presets, and live equivalent CLI command generator, with a clear info banner telling local users to run `make wasm` to enable in-browser execution.

### 8. Build, Makefile, CI, tests, and docs

- **`Makefile`:**
  - Add `freeze-catalog: build` running `$(PYTHON) tools/freeze_catalog.py`.
  - Update `catalog: build wasm` to pass `--live-catalog` for explicit full live rebuilds; `pages` and `serve` use `benchmarks/catalog_freeze.tar.gz` automatically.
- **`.github/workflows/pages.yml`:**
  - Extend the Node.js WASM smoke test in the `wasm` job to also verify `transition` (on a fast alkali pair such as `87Rb 5S1/2 -> 5P3/2`, a fast divalent Rydberg pair such as `88Sr 5_3P1 -> 60_3S1`, and confirming low-`n` `88Sr 5_1S0 -> 5_1P1` returns `ok: false` immediately without running CI) and `pol` with `frequency_thz` and `state`.
  - In the `site` job, `pages/build.py` receives `--wasm-file artifacts/wasm/fugu_wasm.wasm`, unpacks `benchmarks/catalog_freeze.tar.gz`, generates CSVs in Python, copies `fugu_wasm.wasm` to `_site/calculator/`, and runs `fugu catalog-export --cores-only --out-dir _site/calculator` (fast, ~1–5s using cached cores). Update the final `ls -lh` check to list `_site/calculator` alongside `_site/cards` and `_site/catalog`.
- **Tests (`pages/tests/` and Rust tests):**
  - Update `pages/tests/test_build.py` for the 3-tab nav (`Releases & Docs`, `Elements`, `Calculator`), hero CTA pointing to `cards/`, unified template on `/cards/<El>.html`, Details links to `../catalog/#<species>` and `../calculator/#<species>`, frozen catalog unpacking & CSV verification under `--no-fugu`, and `/calculator/` output.
  - Add unit test in `pages/tests/` verifying Python CSV generation matches `crates/fugu-cli/src/datasheet/export.rs` format (headers, quoting, omitted rows, CRLF) and validating `benchmarks/catalog_freeze.tar.gz`.
  - Add Rust unit tests in `crates/fugu-wasm/src/unit_tests/lib.rs` for `transition`, extended `pol`, and divalent `rydberg_state` with `s`, plus a Rust test for `catalog-export --cores-only`.
- **`AGENTS.md`:** Update the website and catalog sections to describe the three-tab structure (Releases & Docs, Elements, Calculator), hidden `/catalog/` detail pages, and `make freeze-catalog`.

## Calls made by the designer (for review)

- **Top navigation tabs:** `Releases & Docs` (`/`), `Elements` (`/cards/`), and `Calculator` (`/calculator/`), removing `/catalog/` from the top bar and linking it from the Details bar below each element card.
- **Deterministic freeze metadata:** When `make freeze-catalog` runs and all 28 species sheets and summaries are unchanged, keep the existing `commit` and `generated` values in `benchmarks/catalog_freeze.tar.gz` so the diff stays empty; when values change, stamp `HEAD` and its UTC commit timestamp with normalized tar/gzip headers (`mtime=0`).
- **Divalent `pol` state parameter:** When `state` is omitted on `Sr` or `Yb`, preserve the existing `{ alpha_scalar_au, alpha_3p0_au }` response shape; when `state` names `<n0>_1S0` or `<n0>_3P0`, report that state for AC Stark shift and trap depth calculations.
- **Theme-aware Grotrian diagram:** Drive SVG text, lines, and halos through CSS variables with light-mode hex fallbacks and brighten optical transition lines slightly in dark mode so diagrams work cleanly across light mode, dark mode, and A4 print.

## What's left to the builder

- Exact CSS spacing, responsive breakpoints, card padding, and hover transitions within `pages/template.html`'s existing CSS custom properties.
- Exact client-side formatting helpers in `pages/cards/` for expanded rows and in `pages/calculator.html` for rendering SVG plots (reusing `renderLinePlot` style) and CLI command strings.
- Exact preset level lists shown in the Calculator's `state1` / `state2` dropdowns (derived from each species' ground configuration and `atoms/` metadata rather than hardcoded element-by-element).
- Exact helper module split between `pages/build.py`, `pages/cards/render.py`, `pages/catalog_csv.py` (or inline helper), and `tools/freeze_catalog.py`.
