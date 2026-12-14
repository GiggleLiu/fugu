# Website Cleanup, Element-Card Redesign, Frozen Catalog, and Function Calculator Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Clean up the duplicate catalog/cards navigation into a unified 3-tab site (`Releases & Docs`, `Elements`, `Calculator`), hide `/catalog/` behind per-isotope Details links below compact expandable element cards, freeze the 28-species `--n-step 5` catalog JSON (~300 KB) for instant builds, and ship a dedicated function-oriented WebAssembly calculator.

**Architecture:** `fugu catalog-export` gains a fast `--cores-only` mode for WASM core generation, while `tools/freeze_catalog.py` packs compact `--n-step 5` JSONs into `benchmarks/catalog_freeze.tar.gz` and `pages/catalog_csv.py` unpacks them and emits all 112 RFC 4180 CSVs in Python in <1 s. `crates/fugu-wasm` adds `transition` (with a fast low-`n` divalent CI guard), extends `pol` (frequency/state/trap light shift), and adds divalent triplet `s` to `rydberg_state`. `pages/build.py` renders Home, grouped Elements index, unified theme-aware Element cards (with inline full-table expansion, Details bar, and A4 print CSS), hash-linked Catalog details, and the function-oriented Calculator through `pages/template.html`.

**Tech Stack:** Rust (`fugu`, `fugu-cli`, `fugu-wasm`, `wasm32-unknown-unknown`), Python 3 (`pages/`, `tools/`, `unittest`), vanilla HTML/CSS/JS, Node.js (JS unit/WASM smoke tests), GitHub Actions.

**Spec:** `docs/superpowers/specs/2026-12-13-website-cards-redesign-design.md`

## Global Constraints

- `make check` must pass (Rust fmt, Clippy, Rust tests including `fugu-wasm`, Python `pages-test`, generated-file checks).
- `make serve` must assemble a working local site (Home, Elements index, all 18 Element cards, populated `/catalog/` detail views with CSVs, and `/calculator/` shell) in under 3 seconds without running full `fugu catalog-export`.
- `benchmarks/catalog_freeze.tar.gz` must be deterministic (sorted member paths, normalized tar and gzip timestamps `mtime=0`, compact JSON) so refreshing unchanged data produces zero spurious diff.
- Existing `fugu-wasm` JSON-RPC operations (`list_atoms`, `load_core`, `pol`, `breit_rabi`, `rydberg_state`, `pair`) must remain backward compatible with CI's Node.js WASM smoke test in `.github/workflows/pages.yml`.
- `pages/cards/render.py` standalone CLI (`python3 pages/cards/render.py <card-json-dir> <out-dir>`) and `pages/tests/test_cards_render.py` must continue working.
- Home page keeps the approved section order (`Precision table` -> `Install` -> `What you can compute` -> `Documentation`) and fixed rows in `benchmarks/precision_rows.json`.
- No machine-specific paths in committed files or `Makefile`.

## Review Focus

- **Ion `+` signs in URL hashes and back-links (`#40Ca+`, `#171Yb+`, `#Ca+`):** Hash decoding must preserve `+`, never conflate `40Ca+` with `40Ca`, and derive `Ca+.html` (not `Ca.html`) for the back-to-card breadcrumb. (Pinned in Task 5 & Task 6.)
- **Divalent low-`n` CI hang/OOM in WASM `transition` and unsupported divalent `pol` (`24Mg`, `40Ca`, `138Ba`, `5_1P1`):** Must fail fast with `ok: false` and the exact `fugu` CLI command instead of launching uncached 4c-CI or panicking. (Pinned in Task 2.)
- **Invalid or conflicting laser inputs in WASM `pol` (`frequency_thz <= 0`, `wavelength_nm < 0`, both passed, `waist_um <= 0`):** Must return `ok: false` with a clear error instead of `NaN`/`Infinity`. (Pinned in Task 2.)
- **Sparse element cards without a diagram (`Ba+`) or missing sections (`Be+`, `H`):** Must render `.hero.nodiag`, omit empty sections, and keep inline expansion and Details links working with zero JS errors. (Pinned in Task 4 & Task 6.)
- **Local `make serve` (`--no-fugu`, no `fugu_wasm.wasm`) vs CI release build:** Frozen catalog JSON and all 112 CSVs must still be emitted under `--no-fugu`, `missing_catalog_csvs` must be empty, and `/calculator/` must handle `HAS_WASM = false` cleanly without broken fetches. (Pinned in Task 3, Task 5 & Task 6.)

---

### File Structure Map

- `crates/fugu-cli/src/main.rs`, `crates/fugu-cli/src/commands/spectroscopy.rs`, `crates/fugu-cli/src/datasheet/export.rs`, `crates/fugu-cli/src/unit_tests/datasheet/export.rs` — add `--cores-only` to `catalog-export`.
- `crates/fugu-wasm/src/lib.rs`, `crates/fugu-wasm/src/unit_tests/lib.rs` — add `transition`, extend `pol` and `rydberg_state`.
- `pages/catalog_csv.py`, `tools/freeze_catalog.py`, `benchmarks/catalog_freeze.tar.gz`, `pages/tests/test_catalog_freeze.py` — deterministic `--n-step 5` freeze archive, unpacker, and Python CSV generator matching `export.rs`.
- `pages/level_diagram.py`, `pages/cards/render.py`, `pages/cards/cards.css`, `pages/cards/index.html`, `pages/tests/test_cards_render.py` — theme-aware SVG diagram, unified screen + A4 print card fragment with inline full-table expansion and Details bar, grouped Elements index.
- `pages/calculator.html`, `pages/tests/test_calculator.py`, `pages/catalog.html`, `pages/tests/test_catalog_datasheet.py` — dedicated 5-function Calculator page, hash deep-linking + breadcrumb on Catalog details (removing buried WASM tab).
- `pages/template.html`, `pages/home.html`, `pages/build.py`, `pages/tests/test_build.py` — 3-tab nav (`Releases & Docs`, `Elements`, `Calculator`), hero quick-jump pills, 2x2 task grid with copy buttons, site build wiring.
- `.github/workflows/pages.yml`, `Makefile`, `AGENTS.md` — CI WASM smoke test + `--cores-only` site step, `freeze-catalog` target + `--check` in `check`, updated agent docs.

---

### Task 1: Fast `--cores-only` mode in `fugu catalog-export`

**Files:**
- Modify: `crates/fugu-cli/src/main.rs:200-212`
- Modify: `crates/fugu-cli/src/commands/spectroscopy.rs:835-865`
- Modify: `crates/fugu-cli/src/datasheet/export.rs:406-449`
- Test: `crates/fugu-cli/src/unit_tests/datasheet/export.rs`

**Interfaces:**
- Produces:
  - CLI flag `fugu catalog-export --cores-only --out-dir <DIR> [--species <LIST>]`
  - `pub fn export_cores_only(out_dir: &Path, species: &[String], cache: Option<&Path>) -> Result<(PathBuf, usize)>` returning `(cores_dir, unique_core_count)`

- [ ] **Step 1: Write the failing unit test in `crates/fugu-cli/src/unit_tests/datasheet/export.rs`**

```rust
#[test]
fn test_export_cores_only_writes_one_valence_cores_without_sheets() {
    let dir = tempfile::tempdir().unwrap();
    let species = vec!["1H".to_string(), "88Sr".to_string()];
    let (cores_dir, count) = export_cores_only(dir.path(), &species, None).unwrap();
    assert_eq!(cores_dir, dir.path().join("cores"));
    assert_eq!(count, 1);
    assert!(cores_dir.join("core_v2_z1_n175_r55.json").is_file());
    assert!(!dir.path().join("catalog.json").exists());
    assert!(!dir.path().join("1H.json").exists());
    assert!(!dir.path().join("88Sr.json").exists());
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test --release -p fugu-cli test_export_cores_only_writes_one_valence_cores_without_sheets`
Expected: FAIL with `cannot find function export_cores_only`

- [ ] **Step 3: Implement `export_cores_only` and wire `--cores-only`**

1. In `crates/fugu-cli/src/datasheet/export.rs`, implement `pub fn export_cores_only(out_dir: &Path, species: &[String], cache: Option<&Path>) -> Result<(PathBuf, usize)>`:
   - Create `let cores_dir = out_dir.join("cores"); std::fs::create_dir_all(&cores_dir)?;`
   - Filter `species` by `load_atom(name)?.is_one_valence()`, deduplicate by `(data.atomic_number(), data.z_net.max(1))`, solve each unique one-valence core in parallel via `AlkaliAtom::new_with_cache(data, cache)?`, write via existing `write_core(&atom, &cores_dir, &name)?`, and return `(cores_dir, written_count)`.
2. In `crates/fugu-cli/src/main.rs`, add `#[arg(long)] cores_only: bool` to `Commands::CatalogExport`.
3. In `crates/fugu-cli/src/commands/spectroscopy.rs`, branch on `*cores_only` inside `Commands::CatalogExport`: call `datasheet::export::export_cores_only(out_dir, &sp_list, cache.as_deref())?` and print either JSON (`{ "out_dir", "cores_dir", "core_count" }`) or human summary (`Exported {count} relativistic cores to {path}`).

- [ ] **Step 4: Run test to verify it passes**

Run: `cargo test --release -p fugu-cli test_export_cores_only`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add crates/fugu-cli/src/main.rs crates/fugu-cli/src/commands/spectroscopy.rs crates/fugu-cli/src/datasheet/export.rs crates/fugu-cli/src/unit_tests/datasheet/export.rs
git commit -m "feat(cli): add --cores-only mode to catalog-export for fast WASM builds"
```

---

### Task 2: Extended function-oriented RPC operations in `crates/fugu-wasm`

**Files:**
- Modify: `crates/fugu-wasm/src/lib.rs`
- Test: `crates/fugu-wasm/src/unit_tests/lib.rs`

**Interfaces:**
- Consumes: `fugu::{StateSpec, compute_single_photon_drive, low_n_e1_supported, AlkaliAtom, DivalentAtom}`, `fugu::uncertainty::{single_photon_drive_unc, divalent_single_photon_drive_unc, polarizability_unc}`
- Produces: JSON-RPC operations via `eval_json(input: &str) -> String`:
  - `{"op":"transition","species","state1","state2","multipole"?,"intensity_w_cm2"?,"e_field_v_m"?}` -> `{"ok":true,"kind":"alkali"|"divalent","result":SinglePhotonDriveResult,"linewidth_mhz":f64,"uncertainty":...}` (or `ok:false` fast guard on low-`n` `Mg`/`Ca`/`Sr`/`Ba` naming `fugu transition <species> <state1> <state2>`)
  - `{"op":"pol","species","wavelength_nm"?,"frequency_thz"?,"state"?,"intensity_w_cm2"?,"power_mw"?,"waist_um"?}` -> preserves existing `result` shape when optional fields omitted; adds `selected_state`, `selected_alpha_au`, and optional `light_shift_mhz` / `trap_depth_uk` when beam intensity or `(power_mw, waist_um)` is given; returns actionable CLI error for `24Mg`/`40Ca`/`138Ba` or non-clock divalent states or invalid/conflicting laser inputs
  - `{"op":"rydberg_state","species","n","l"?,"s"?,"j"?,"temp_k"?}` -> respects `s` (0 or 1) for divalent states

- [ ] **Step 1: Write failing unit tests in `crates/fugu-wasm/src/unit_tests/lib.rs`**

Add tests pinning every new operation and Review Focus failure mode:

```rust
#[test]
fn test_wasm_transition_alkali_divalent_rydberg_and_low_n_ci_guard() {
    // Fast one-valence E1 + optional laser intensity -> Rabi rate + linewidth
    let h_e1: Value = serde_json::from_str(&eval_json(
        r#"{"op":"transition","species":"1H","state1":"1S1/2","state2":"2P3/2","intensity_w_cm2":10.0}"#,
    )).unwrap();
    assert_eq!(h_e1["ok"], true, "got: {h_e1}");
    assert_eq!(h_e1["result"]["multipole"], "e1");
    assert!((h_e1["result"]["wavelength_nm"].as_f64().unwrap() - 121.567).abs() < 0.05);
    assert!(h_e1["result"]["omega_rabi_mhz"].as_f64().unwrap() > 0.0);
    assert!(h_e1["linewidth_mhz"].as_f64().unwrap() > 50.0);

    // Auto-detect E2 when E1 is forbidden (|dl| == 2)
    let h_e2: Value = serde_json::from_str(&eval_json(
        r#"{"op":"transition","species":"1H","state1":"1S1/2","state2":"3D5/2"}"#,
    )).unwrap();
    assert_eq!(h_e2["ok"], true, "got: {h_e2}");
    assert_eq!(h_e2["result"]["multipole"], "e2");

    // Fast divalent Rydberg transition (not both in low_n_levels_cm)
    let sr_ryd: Value = serde_json::from_str(&eval_json(
        r#"{"op":"transition","species":"88Sr","state1":"5_3P1","state2":"50_3S1"}"#,
    )).unwrap();
    assert_eq!(sr_ryd["ok"], true, "got: {sr_ryd}");
    assert!(sr_ryd["result"]["wavelength_nm"].as_f64().unwrap() > 300.0);

    // Guard low-n divalent Mg/Ca/Sr/Ba E1 without launching uncached 4c-CI
    let sr_low: Value = serde_json::from_str(&eval_json(
        r#"{"op":"transition","species":"88Sr","state1":"5_1S0","state2":"5_1P1"}"#,
    )).unwrap();
    assert_eq!(sr_low["ok"], false);
    assert!(sr_low["error"].as_str().unwrap().contains("fugu transition 88Sr 5_1S0 5_1P1"));
}

#[test]
fn test_wasm_pol_frequency_state_light_shift_and_validation() {
    // frequency_thz matches equivalent wavelength_nm = c / nu
    let wl = 1064.0_f64;
    let freq_thz = 299_792.458 / wl;
    let by_wl: Value = serde_json::from_str(&eval_json(
        &format!(r#"{{"op":"pol","species":"1H","wavelength_nm":{wl},"power_mw":50.0,"waist_um":1.0}}"#),
    )).unwrap();
    let by_freq: Value = serde_json::from_str(&eval_json(
        &format!(r#"{{"op":"pol","species":"1H","frequency_thz":{freq_thz},"state":"2P3/2"}}"#),
    )).unwrap();
    assert_eq!(by_wl["ok"], true, "got: {by_wl}");
    assert!(by_wl["trap_depth_uk"].as_f64().unwrap().is_finite());
    assert!(by_wl["light_shift_mhz"].as_f64().unwrap().is_finite());
    assert_eq!(by_freq["ok"], true, "got: {by_freq}");
    assert_eq!(by_freq["result"]["state"], "2P3/2");

    // Divalent clock state selection + Mg CLI error
    let sr_3p0: Value = serde_json::from_str(&eval_json(
        r#"{"op":"pol","species":"87Sr","wavelength_nm":813.427,"state":"5_3P0","intensity_w_cm2":1000.0}"#,
    )).unwrap();
    assert_eq!(sr_3p0["ok"], true, "got: {sr_3p0}");
    assert_eq!(sr_3p0["selected_state"], "5_3P0");
    assert_eq!(sr_3p0["selected_alpha_au"], sr_3p0["result"]["alpha_3p0_au"]);
    assert!(sr_3p0["light_shift_mhz"].is_number());

    let mg_pol: Value = serde_json::from_str(&eval_json(
        r#"{"op":"pol","species":"24Mg","wavelength_nm":1064.0}"#,
    )).unwrap();
    assert_eq!(mg_pol["ok"], false);
    assert!(mg_pol["error"].as_str().unwrap().contains("fugu pol 24Mg"));

    // Invalid/conflicting inputs fail cleanly
    for bad in [
        r#"{"op":"pol","species":"1H"}"#,
        r#"{"op":"pol","species":"1H","wavelength_nm":1064.0,"frequency_thz":281.7}"#,
        r#"{"op":"pol","species":"1H","frequency_thz":-10.0}"#,
        r#"{"op":"pol","species":"1H","wavelength_nm":-5.0}"#,
        r#"{"op":"pol","species":"1H","wavelength_nm":1064.0,"power_mw":10.0,"waist_um":0.0}"#,
        r#"{"op":"pol","species":"87Sr","wavelength_nm":813.427,"state":"5_1P1"}"#,
    ] {
        let v: Value = serde_json::from_str(&eval_json(bad)).unwrap();
        assert_eq!(v["ok"], false, "expected error for {bad}, got {v}");
    }
}

#[test]
fn test_wasm_rydberg_state_supports_divalent_triplet_spin() {
    let trip: Value = serde_json::from_str(&eval_json(
        r#"{"op":"rydberg_state","species":"88Sr","n":50,"l":0,"s":1,"j":1.0,"temp_k":300.0}"#,
    )).unwrap();
    assert_eq!(trip["ok"], true, "got: {trip}");
    assert_eq!(trip["level"]["s"], 1);
    assert_eq!(trip["level"]["j"], 1.0);
}
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test --release -p fugu-wasm`
Expected: FAIL (`unknown variant 'transition'`, `unknown field 'frequency_thz'`, `unknown field 's'`)

- [ ] **Step 3: Implement `Transition`, extended `Pol`, and divalent `s` in `crates/fugu-wasm/src/lib.rs`**

1. Add `Request::Transition { species, state1, state2, multipole: Option<String>, intensity_w_cm2: Option<f64>, e_field_v_m: Option<f64> }`:
   - Parse `state1` and `state2` with `StateSpec::parse_for_atom(raw, &data)?`. Reject identical states or conflicting `intensity_w_cm2` + `e_field_v_m` or negative intensity/field.
   - Convert `intensity_w_cm2` to electric field amplitude: `E_0 = (2.0 * intensity_w_cm2 * 1.0e4 / (C_SI * EPS0_SI)).sqrt()` (using `fugu::constants` SI constants `C_SI` and `EPS0_SI`, or exact CODATA `299_792_458.0` and `8.854_187_8188e-12`).
   - Select multipole: if `multipole` is provided, validate `"e1"` or `"e2"`; otherwise pick `"e1"` if `s1.l.abs_diff(s2.l) == 1 && (s1.j - s2.j).abs() <= 1.0 && !(s1.j == 0.0 && s2.j == 0.0)`, else `"e2"` if `matches!(s1.l.abs_diff(s2.l), 0 | 2) && (s1.j - s2.j).abs() <= 2.0`, else bail with a selection-rule error.
   - One-valence: call `compute_single_photon_drive(atom, (s1.n, s1.l, s1.j), (s2.n, s2.l, s2.j), mp, e_field)` and `single_photon_drive_unc(atom, s1, s2, mp, &res)`.
   - Divalent: compute `lv1 = atom.level(s1.n, s1.l, s1.s.round() as usize, s1.j)?` and `lv2 = atom.level(...)`. Before calling `compute_single_photon_drive`, check if `mp == "e1"` and `fugu::low_n_e1_supported(data.atomic_number())` and both `lv1.display_label()` and `lv2.display_label()` are present in `data.mqdt.as_ref().map(|m| &m.low_n_levels_cm)`. If so, bail with: `"Low-lying divalent CI+RPA E1 transitions for {} require native CLI: run `fugu transition {} {} {}` (fixed low-lying lines are also shown on the Element Card and Datasheet)."`. Otherwise call `atom.compute_single_photon_drive(&lv1, &lv2, mp, e_field)` and `divalent_single_photon_drive_unc(&atom.data, &lv1, &lv2, &res)`.
   - Return `linewidth_mhz = res.einstein_a_s_inv / (2.0 * std::f64::consts::PI * 1.0e6)` alongside `result` and `uncertainty`.
2. Extend `Request::Pol`:
   - Make `wavelength_nm: Option<f64>` and add `frequency_thz: Option<f64>`, `state: Option<String>`, `intensity_w_cm2: Option<f64>`, `power_mw: Option<f64>`, `waist_um: Option<f64>`.
   - Resolve `wl`: require exactly one of `wavelength_nm` (>= 0, finite) or `frequency_thz` (> 0, finite; `wl = 299_792.458 / frequency_thz`).
   - Resolve optional beam intensity `I_w_m2`: reject conflicting `intensity_w_cm2` with `power_mw`/`waist_um`, require both `power_mw` (> 0) and `waist_um` (> 0) if either is given (`I_w_m2 = 2.0 * (power_mw * 1e-3) / (PI * (waist_um * 1e-6)^2)`), or `intensity_w_cm2 * 1e4` (>= 0).
   - Compute scalar light shift when `I_w_m2` is present: `alpha_si = alpha_au * 1.648_777_274_36e-41` (C² m² / J), `u_j = -0.5 * alpha_si * I_w_m2 / (C_SI * EPS0_SI)` (time-averaged `<E²> = I / (c ε₀)` for optical beam; `ΔE = -1/2 α <E²>`), `light_shift_mhz = (u_j / H_SI) * 1e-6`, `trap_depth_uk = (-u_j / KB_SI) * 1e6`.
   - One-valence: if `state` is `Some(raw)`, parse via `StateSpec::parse_for_atom(raw, &data)?` and call `atom.polarizability(sp.n, sp.l, sp.j, sp.f, wl)`; else default to ground state `(n_s, 0, 0.5, None)`.
   - Divalent: if `dynamic_polarizability_clock_au(wl)` fails (e.g. `24Mg`, `40Ca`, `138Ba`), return error naming `fugu pol {species} --ab-initio-ci`. If `state` is `Some(raw)`, parse via `StateSpec::parse_for_atom(raw, &data)?`, accept only `(n0, 0, 0, 0.0)` (`1S0`) or `(n0, 1, 1, 0.0)` (`3P0`), set `selected_state` and `selected_alpha_au` accordingly, and reject other states with CLI guidance. When `state` is `None`, preserve exact existing JSON fields `{ ok, kind, result: { species, wavelength_nm, alpha_scalar_au, alpha_3p0_au }, uncertainty, uncertainty_status, uncertainty_note }` plus optional `light_shift_mhz` / `trap_depth_uk`.
3. Extend `Request::RydbergState`: add `#[serde(default)] s: usize` and pass `(n, l, s.min(1), j_div)` into both `atom.level(...)` and `atom.compute_lifetime(...)` for divalent atoms (using `j_div = if l == 0 && s == 0 { 0.0 } else { j.round() }`).

- [ ] **Step 4: Run tests to verify they pass**

Run: `cargo test --release -p fugu-wasm`
Expected: PASS (all existing + 3 new tests pass)

- [ ] **Step 5: Commit**

```bash
git add crates/fugu-wasm/src/lib.rs crates/fugu-wasm/src/unit_tests/lib.rs
git commit -m "feat(wasm): add transition op, extended pol inputs, and divalent triplet Rydberg support"
```

---

### Task 3: Frozen catalog tool, Python CSV generator, and `benchmarks/catalog_freeze.tar.gz`

**Files:**
- Create: `pages/catalog_csv.py`
- Create: `tools/freeze_catalog.py`
- Create: `benchmarks/catalog_freeze.tar.gz`
- Create: `pages/tests/test_catalog_freeze.py`
- Modify: `Makefile:114-125`

**Interfaces:**
- Consumes: `fugu catalog-export --n-step 5` JSON schema (`datasheet-v1`)
- Produces:
  - `pages/catalog_csv.py`:
    - `CSV_HEADER: str` (exact 13-column header from `crates/fugu-cli/src/datasheet/export.rs`)
    - `emit_species_csvs(sheet: dict, stem: str, out_dir: Path) -> None`
    - `unpack_frozen_catalog(archive: Path, out_dir: Path) -> int` (extracts `catalog.json` + all `<stem>.json` and emits all 4 CSVs per species; returns species count)
  - `tools/freeze_catalog.py`: CLI supporting `--out` (default `benchmarks/catalog_freeze.tar.gz`), `--fugu-bin`, `--n-step` (default `5`), and `--check`
  - Committed archive `benchmarks/catalog_freeze.tar.gz` (~300 KB)

- [ ] **Step 1: Write failing tests in `pages/tests/test_catalog_freeze.py`**

```python
import json, tarfile, tempfile, unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIX = Path(__file__).resolve().parent / "fixtures"

class CatalogCsvTest(unittest.TestCase):
    def test_emits_four_csvs_matching_export_rs_schema(self):
        from pages.catalog_csv import CSV_HEADER, emit_species_csvs
        for name in ("87Rb", "88Sr", "40Cap", "138Ba"):
            sheet = json.loads((FIX / f"{name}.json").read_text(encoding="utf-8"))
            out = Path(tempfile.mkdtemp(prefix="fugu-csv-"))
            emit_species_csvs(sheet, name, out)
            for kind in ("levels", "transitions", "polarizability", "rydberg"):
                raw = (out / f"{name}-{kind}.csv").read_bytes()
                self.assertTrue(raw.startswith((CSV_HEADER + "\r\n").encode("utf-8")))
            # Omitted rows preserve reason in column 13
            pol_csv = (out / "87Rb-polarizability.csv").read_text(encoding="utf-8") if name == "87Rb" else ""
            if name == "87Rb":
                self.assertIn("within 2 nm of the 780.24 nm E1 resonance", pol_csv)
            if name == "40Cap":
                ryd_lines = (out / "40Cap-rydberg.csv").read_text(encoding="utf-8").splitlines()
                self.assertEqual(len(ryd_lines), 1)

    def test_freeze_preserves_metadata_when_sheets_unchanged(self):
        from tools.freeze_catalog import pack_catalog_bundle
        src = Path(tempfile.mkdtemp(prefix="fugu-pack-"))
        for fname in ("catalog.json", "87Rb.json", "40Cap.json"):
            (src / fname).write_text((FIX / fname).read_text(encoding="utf-8"), encoding="utf-8")
        cat = json.loads((src / "catalog.json").read_text(encoding="utf-8"))
        cat["species"] = [s for s in cat["species"] if s["file"] in ("87Rb.json", "40Cap.json")]
        cat["commit"] = "abc1234"
        cat["generated"] = "2026-12-10T00:00:00Z"
        (src / "catalog.json").write_text(json.dumps(cat), encoding="utf-8")
        archive = src / "freeze.tar.gz"
        pack_catalog_bundle(src, archive)
        first_bytes = archive.read_bytes()
        # Mutate only commit and generated; re-packing must keep archive byte-identical
        cat["commit"] = "def5678"
        cat["generated"] = "2026-12-13T12:00:00Z"
        (src / "catalog.json").write_text(json.dumps(cat), encoding="utf-8")
        pack_catalog_bundle(src, archive)
        self.assertEqual(archive.read_bytes(), first_bytes)

class FrozenArchiveCheckTest(unittest.TestCase):
    def test_committed_freeze_covers_all_28_species_and_unpacks_cleanly(self):
        from pages.build import missing_catalog_csvs
        from pages.catalog_csv import unpack_frozen_catalog
        archive = ROOT / "benchmarks" / "catalog_freeze.tar.gz"
        self.assertTrue(archive.is_file(), "run make freeze-catalog")
        self.assertLess(archive.stat().st_size, 1_500_000)
        out = Path(tempfile.mkdtemp(prefix="fugu-unpack-"))
        count = unpack_frozen_catalog(archive, out)
        self.assertEqual(count, 28)
        self.assertEqual(missing_catalog_csvs(out), [])
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python3 -m unittest pages/tests/test_catalog_freeze.py`
Expected: FAIL with `ModuleNotFoundError: No module named 'pages.catalog_csv'`

- [ ] **Step 3: Implement `pages/catalog_csv.py`, `tools/freeze_catalog.py`, Makefile target, and generate `benchmarks/catalog_freeze.tar.gz`**

1. Create `pages/catalog_csv.py`:
   - Define `CSV_HEADER = "key,label,value,unc,unit,method,reference_value,reference_unc,citation,bracket,cmd,json_path,omitted_reason"`.
   - Implement RFC 4180 field formatting (`_csv_field`), number formatting (`""` if `None` else `repr(float)` / `str(v)` matching Rust `format!("{v}")`), cell row flattening matching `Sheet::level_cells`, `transition_cells`, `pol_cells`, and `rydberg_cells` in `crates/fugu-cli/src/datasheet/export.rs` (including omitted rows with `levels.<state>.<q>` and `rydberg.<series>.<n>.<q>` keys), and CRLF (`\r\n`) output.
   - Implement `unpack_frozen_catalog(archive: Path, out_dir: Path) -> int`: safely unpack only `.json` basenames from `archive` into `out_dir`, verify `catalog.json` has `schema == "datasheet-v1"`, emit the 4 CSVs for every species in `catalog["species"]`, and return `len(catalog["species"])`.
2. Create `tools/freeze_catalog.py`:
   - Implement `pack_catalog_bundle(src_dir: Path, out_archive: Path, *, commit: str | None = None, generated: str | None = None) -> bool`: reads `catalog.json` and every `sp["file"]` in `src_dir`; if `out_archive` already exists, compares all species JSON dicts and `catalog["species"]` against existing archive (ignoring `commit` and `generated`), returning `False` without rewriting if identical. When changed (or new), sets `commit` / `generated` if passed, serializes compact JSON (`separators=(",", ":")`, `ensure_ascii=False`), and writes a deterministic `.tar.gz` (lexicographically sorted names, `mtime=0`, `uid=0`, `gid=0`, `uname=""`, `gname=""`, `gzip.GzipFile(..., mtime=0)`).
   - Main CLI: `--check` verifies `benchmarks/catalog_freeze.tar.gz` contains valid `datasheet-v1` `catalog.json` and all 28 species matching `atoms/[0-9]*.json`; default mode runs `./target/release/fugu catalog-export --n-step 5 --out-dir <tmp>` and calls `pack_catalog_bundle` with `HEAD` short hash and `git show -s --format=%cI HEAD` UTC timestamp.
3. Add `freeze-catalog: build` to `Makefile` running `$(PYTHON) tools/freeze_catalog.py`.
4. Build release `fugu` (if binary older than sources) and run `make freeze-catalog` to generate `benchmarks/catalog_freeze.tar.gz`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python3 -m unittest pages/tests/test_catalog_freeze.py && python3 tools/freeze_catalog.py --check`
Expected: PASS; `benchmarks/catalog_freeze.tar.gz` is ~300 KB and `--check` exits 0.

- [ ] **Step 5: Commit**

```bash
git add pages/catalog_csv.py tools/freeze_catalog.py benchmarks/catalog_freeze.tar.gz pages/tests/test_catalog_freeze.py Makefile
git commit -m "feat(pages): freeze compact --n-step 5 catalog JSON and emit CSVs in Python"
```

---

### Task 4: Theme-aware level diagram, unified Element Card fragment, and grouped Elements index

**Files:**
- Modify: `pages/level_diagram.py:150-165`
- Modify: `pages/cards/render.py`
- Modify: `pages/cards/cards.css`
- Modify: `pages/cards/index.html`
- Test: `pages/tests/test_cards_render.py`

**Interfaces:**
- Produces:
  - `pages/cards/render.py`:
    - `web_fragment(card: dict, *, catalog_species: list[str] = (), prev_species: str | None = None, next_species: str | None = None) -> tuple[str, str, str]` returning `(styles, content, scripts)` ready for `pages/build.py`'s `render_page(...)`
    - `web_page(card: dict) -> str` (kept working if called directly) and standalone `page(card, caps)` / `build(card)` preserved unchanged for Chrome A4 PDF generation
  - `pages/cards/index.html`: fragment with `__ALKALI_CARDS__`, `__DIVALENT_CARDS__`, `__ION_CARDS__` slots + class filter segmented control + search input + footer links to `../catalog/` and `../calculator/`

- [ ] **Step 1: Write failing tests in `pages/tests/test_cards_render.py`**

Add tests covering theme-aware SVG CSS vars, `web_fragment` structure, inline expand buttons, Details bar isotope links, A4 print CSS, and diagram-less species (`Ba+`):

```python
    def test_diagram_uses_css_variables_with_print_fallbacks(self):
        lv = [LD.Level("g", 0.0, 2, 0, "1/2", "5s"), LD.Level("p", 12816.5, 2, 1, "3/2", "5p"),
              LD.Level("s", 20132.5, 2, 0, "1/2", "6s")]
        svg = LD.render(lv, [LD.Transition("g", "p", 780.2)], 33690.8)
        self.assertIn("var(--diag-ink,", svg)
        self.assertIn("var(--diag-bg,", svg)
        self.assertIn("var(--diag-grid,", svg)

    def test_web_fragment_has_toolbar_expand_controls_and_details_links(self):
        card = {
            "freeze_id": "test-freeze",
            "header": {
                "species": "Rb", "symbol": "Rb", "name": "Rubidium", "Z": 37, "charge": 0,
                "standard_atomic_weight": 85.468, "value_count": 10, "paper_count": 2,
                "ground_state": {"multiplicity": 2, "L": "S", "J": "1/2", "configuration": [{"n": 5, "orbital": "s", "occupation": 1}]},
                "isotopes": [{"A": 87, "abundance_percent": {"value": 27.83}, "spin": {"value": "3/2"}}],
            },
            "diagram": {"levels": [], "transitions": []},
            "sources": [{"number": 1, "citation": "Steck 2025"}],
            "sections": [{
                "id": "hyperfine",
                "rows": [
                    {"id": f"r{i}", "species": "87Rb", "quantity": "hyperfine_constant", "value": float(i + 1),
                     "uncertainty": 0.01, "unit": "MHz", "priority_rank": i, "source_number": 1,
                     "states": [{"multiplicity": 2, "L": "S", "J": "1/2", "n": 5 + i}],
                     "fugu": {"value": float(i + 1), "uncertainty": 0.1, "unit": "MHz", "method": []}}
                    for i in range(5)
                ],
                "groups": [],
            }],
        }
        styles, content, scripts = R.web_fragment(
            card, catalog_species=["85Rb", "87Rb"], prev_species="K", next_species="Sr"
        )
        self.assertIn("@media print", styles)
        self.assertIn('href="index.html"', content)
        self.assertIn('href="K.html"', content)
        self.assertIn('href="Sr.html"', content)
        self.assertIn('href="Rb.card.json"', content)
        self.assertIn('href="../catalog/#85Rb"', content)
        self.assertIn('href="../catalog/#87Rb"', content)
        self.assertIn('href="../calculator/#87Rb"', content)
        self.assertIn('class="hero nodiag"', content)
        self.assertIn('data-expand-section="hyperfine"', content)
        self.assertIn("Rb.card.json", scripts)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python3 -m unittest pages/tests/test_cards_render.py`
Expected: FAIL (`AssertionError: 'var(--diag-ink,' not found` and `AttributeError: module 'card_render' has no attribute 'web_fragment'`)

- [ ] **Step 3: Implement theme-aware diagram, `web_fragment`, unified `cards.css`, and grouped `pages/cards/index.html`**

1. In `pages/level_diagram.py`, replace hardcoded stroke/fill colors inside `css` (lines 153-159) with CSS variables + hex fallbacks:
   - `fill:var(--diag-ink,{o.level_color})`, `.mu{fill:var(--diag-muted,{o.muted})}`, `.halo{...stroke:var(--diag-bg,#fff)...}`, `.lv{stroke:var(--diag-ink,{o.level_color})...}`, `.fan{stroke:var(--diag-muted,{o.muted})...}`, `.ax{stroke:var(--diag-muted,{o.muted})...}`, `.grid{stroke:var(--diag-grid,#e6eaee)...}`, `.ryd{stroke:var(--diag-ryd,#9aa5b0)...}`, `.lim{stroke:var(--diag-muted,{o.muted})...}`, `.hd{...fill:var(--diag-muted,{o.muted})}`.
   - Add class `tr-lbl` on transition wavelength `<text>` elements so dark-mode CSS can lift `.tr, .tr-lbl` contrast cleanly (`filter: brightness(1.45) saturate(1.2)`) without altering print/light colors.
2. In `pages/cards/render.py`:
   - In `render_section` and `render_isotope_grid`, accept optional `interactive: bool = False`. When `interactive=True` and `rest > 0`, render the trailing `.more` row with an accessible `<button type="button" class="expand-btn" data-expand-section="{sid}" data-total="{total}">Show all {total} {what}</button>` instead of passive italic text.
   - Extract `_card_article(card, caps, *, interactive: bool = False) -> str` shared by standalone `page(card, caps)` and `web_fragment(...)`.
   - Implement `web_fragment(card, *, catalog_species=(), prev_species=None, next_species=None) -> tuple[str, str, str]`:
     - Builds card toolbar (`<- All elements`, prev/next element links when present, `Print A4 card` calling `window.print()`, `Download <species> JSON`).
     - Renders `<article class="card">` via `_card_article(card, {s["id"]: 3 for s in card["sections"]}, interactive=True)`.
     - Builds `<section class="card-details-bar">` below `</article>`: per-isotope pills `../catalog/#{sp}` (using `urllib.parse.quote(sp, safe='+')` or raw `#87Rb` / `#40Ca+` with `html.escape`) and `../calculator/#{primary}` where `primary` picks the highest-abundance isotope in `catalog_species` matching `header.isotopes` (or `catalog_species[-1]` fallback), plus a download link for `<species>.card.json`.
     - Includes scoped `<style>` rules (derived from `cards.css` with screen rules wired to `template.html` tokens `--surface`, `--ink`, `--accent`, `--rule`, 2-column `.flow` CSS Grid on screen, dark-mode `--diag-*` tokens, and `@media print` hiding site `header`, `footer`, `.card-toolbar`, `.card-details-bar`, `.expand-btn`, `.expanded-panel` and restoring single-page A4 print layout).
     - Includes compact inline `<script>` that lazily fetches `<species>.card.json` once on button click, renders all rows / isotope-grid lines / Rydberg series for that section inside a clean toggleable `.expanded-panel` (with a live text filter when row count > 15 and full source citations), and toggles cleanly back to compact mode.
3. Update `pages/cards/index.html`:
   - Add `.toolbar` with `.segmented` filter buttons (`All`, `Alkali`, `Alkaline-earth & Yb`, `Trapped ions`) and `#element-search` input.
   - Render 3 semantic groups (`__ALKALI_CARDS__`, `__DIVALENT_CARDS__`, `__ION_CARDS__`) with rich periodic-badge tile CSS (`Z`, serif symbol, weight, name, ground state, isotopes, value/paper counts) and client-side filtering script (matching `data-cls` and `data-search` attributes, hiding empty group headers).
   - Add discreet footer utility box linking to `../catalog/` and `../calculator/`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python3 -m unittest pages/tests/test_cards_render.py`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add pages/level_diagram.py pages/cards/render.py pages/cards/cards.css pages/cards/index.html pages/tests/test_cards_render.py
git commit -m "feat(pages): unify element cards into site theme, add inline expansion and grouped index"
```

---

### Task 5: Function-oriented Calculator page (`pages/calculator.html`) and Catalog detail updates (`pages/catalog.html`)

**Files:**
- Create: `pages/calculator.html`
- Create: `pages/tests/test_calculator.py`
- Modify: `pages/catalog.html`
- Modify: `pages/tests/test_catalog_datasheet.py`

**Interfaces:**
- Consumes:
  - `fugu_wasm.wasm` RPC ops from Task 2 (`list_atoms`, `load_core`, `transition`, `pol`, `rydberg_state`, `pair`, `breit_rabi`)
  - Frozen `../catalog/catalog.json` or build-injected `__SPECIES_META__` JSON list and `__HAS_WASM__` boolean
- Produces:
  - `pages/calculator.html`: fragment for `pages/template.html` (`__STYLES__`, `__CONTENT__`, `__SCRIPTS__`) with placeholders `__HAS_WASM__` and `__SPECIES_META__`, and a Node-testable `// BEGIN calc-helpers` ... `// END calc-helpers` block exporting `resolveHashSpecies`, `elementCardOf`, `buildRpcRequest`, `buildCliCommand`, `renderMultiLinePlot`
  - `pages/catalog.html`: static datasheet fragment with URL hash deep-linking (`resolveCatalogHash`), dynamic `<- Back to <El> element card` + `All elements` + `Open in calculator ->` breadcrumb bar, and the 5 static tabs (`Levels`, `Transitions`, `Polarizability`, `Rydberg series`, `Downloads & CLI`) without the old `Live calculator` tab

- [ ] **Step 1: Write failing tests in `pages/tests/test_calculator.py` and update `pages/tests/test_catalog_datasheet.py`**

In `pages/tests/test_calculator.py`, test the pure JS helpers under Node.js (pinning Review Focus items 1 & 5):

```python
import json, re, shutil, subprocess, unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CALC_PATH = ROOT / "pages" / "calculator.html"
SPECIES = [
    {"species": "87Rb", "class": "alkali", "z_net": 1, "n_s": 5, "n_p": 5, "core_file": "cores/core_v2_z37_n175_r55.json"},
    {"species": "88Sr", "class": "divalent", "z_net": 1, "n_s": 5, "n_p": 5, "core_file": None},
    {"species": "40Ca", "class": "divalent", "z_net": 1, "n_s": 4, "n_p": 4, "core_file": None},
    {"species": "40Ca+", "class": "ion", "z_net": 2, "n_s": 4, "n_p": 4, "core_file": "cores/core_v2_z20_zn2_n175_r55.json"},
]

def run_calc_js(expr: str, **data) -> str:
    raw = CALC_PATH.read_text(encoding="utf-8")
    m = re.search(r"// BEGIN calc-helpers\n(.*?)// END calc-helpers\n", raw, re.S)
    assert m, "calc-helpers block not found"
    consts = "".join(f"const {k} = {json.dumps(v)};\n" for k, v in data.items())
    js = m.group(1) + "\n" + consts + f"process.stdout.write(String({expr}));"
    return subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout

@unittest.skipUnless(shutil.which("node"), "node not installed")
class CalculatorHelpersTest(unittest.TestCase):
    def test_hash_resolution_preserves_ion_plus_sign(self):
        self.assertEqual(run_calc_js("resolveHashSpecies('#40Ca+', list)", list=SPECIES), "40Ca+")
        self.assertEqual(run_calc_js("resolveHashSpecies('#40Ca%2B', list)", list=SPECIES), "40Ca+")
        self.assertEqual(run_calc_js("resolveHashSpecies('#Ca+', list)", list=SPECIES), "40Ca+")
        self.assertEqual(run_calc_js("resolveHashSpecies('#40Ca', list)", list=SPECIES), "40Ca")
        self.assertEqual(run_calc_js("resolveHashSpecies('#Rb', list)", list=SPECIES), "87Rb")
        self.assertEqual(run_calc_js("elementCardOf('40Ca+')"), "Ca+")
        self.assertEqual(run_calc_js("elementCardOf('87Rb')"), "Rb")

    def test_builds_rpc_and_cli_for_all_five_functions(self):
        tr = json.loads(run_calc_js("JSON.stringify(buildRpcRequest('transition', {species:'87Rb', state1:'5S1/2', state2:'5P3/2', intensity_w_cm2:5}))"))
        self.assertEqual(tr, {"op": "transition", "species": "87Rb", "state1": "5S1/2", "state2": "5P3/2", "intensity_w_cm2": 5})
        self.assertEqual(run_calc_js("buildCliCommand('transition', {species:'87Rb', state1:'5S1/2', state2:'5P3/2'})"), "fugu transition 87Rb 5S1/2 5P3/2")
        pol = json.loads(run_calc_js("JSON.stringify(buildRpcRequest('pol', {species:'87Rb', mode:'freq', frequency_thz:281.76, state:'5S1/2'}))"))
        self.assertEqual(pol["op"], "pol")
        self.assertIn("frequency_thz", pol)
        self.assertNotIn("wavelength_nm", pol)

    def test_multi_line_svg_plot_renders_breit_rabi_curves(self):
        svg = run_calc_js("renderMultiLinePlot([{name:'a', points:[{x:0,y:-1},{x:10,y:-2}]}, {name:'b', points:[{x:0,y:1},{x:10,y:2.5}]}], 'B (G)', 'E (GHz)')")
        self.assertIn("<svg", svg)
        self.assertEqual(svg.count("<path"), 2)
```

In `pages/tests/test_catalog_datasheet.py`:
- Update `BuiltCatalogPageTest.test_tabs` to check the 5 static datasheet tabs (`Levels`, `Transitions`, `Polarizability`, `Rydberg series`, `Downloads &amp; CLI`), assert `"Live calculator"` is NOT a tab button in `catalog/index.html`, and assert the breadcrumb links to `../cards/` and `../calculator/`.
- Add a Node test `test_catalog_hash_resolution_handles_ions` verifying `#40Ca+` selects `40Ca+` and `elementCardOf("40Ca+") == "Ca+"`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `python3 -m unittest pages/tests/test_calculator.py pages/tests/test_catalog_datasheet.py`
Expected: FAIL (`FileNotFoundError` for `pages/calculator.html`, and old `test_tabs` expecting `Live calculator`)

- [ ] **Step 3: Implement `pages/calculator.html` and update `pages/catalog.html`**

1. Create `pages/calculator.html`:
   - Fragment with `<!--__STYLES__-->`, `<!--__CONTENT__-->`, `<!--__SCRIPTS__-->`.
   - Top bar with species selector dropdown (grouped by Alkali, Alkaline-earth & Yb, Trapped ions), quick back-link `<- <El> element card` (`../cards/<El>.html`), and `Computed datasheet ->` (`../catalog/#<species>`).
   - 5 function tabs (`Transition`, `Laser & Polarizability`, `Rydberg State`, `Pair Interaction`, `Zeeman / Breit-Rabi`) that adapt cleanly to species class (disabling Rydberg/Pair for ions and Breit-Rabi for spin-0 / divalent species with a brief note).
   - `// BEGIN calc-helpers` ... `// END calc-helpers`: pure functions `elementCardOf(species)`, `resolveHashSpecies(hash, speciesList)`, `buildRpcRequest(fn, form)`, `buildCliCommand(fn, form)`, `renderMultiLinePlot(series, xLabel, yLabel)` (reusing the crisp SVG plot style from `catalog.html`).
   - Live equivalent `fugu ...` CLI command bar (with copy button) updating dynamically as inputs change, even when `HAS_WASM === false`.
   - When `HAS_WASM === false`, display an unobtrusive status notice ("In-browser WASM execution is enabled in release builds or after running `make wasm`. Equivalent CLI commands update live below.") and disable only the `Run in browser` button.
   - When `HAS_WASM === true`, lazily instantiate `fugu_wasm.wasm`, preload `cores/<core>.json` for one-valence species, execute RPC, render structured result tables + SVG plots (`V(R)` for `pair`, sublevel curves for `breit_rabi`), plus expandable raw JSON.
2. Update `pages/catalog.html`:
   - Remove the `Live calculator` tab button, `renderWasmTab`, `ensureWasm`, `callWasmRaw`, and `ensureSpeciesCoreInWasm` (~160 lines of dead code moved to `pages/calculator.html`).
   - Add breadcrumb strip above `.toolbar`: `<nav class="cat-crumb"><a id="crumb-card" href="../cards/">← Back to element card</a><a href="../cards/">All elements</a><a id="crumb-calc" href="../calculator/">Open in calculator →</a></nav>`.
   - Add `elementCardOf(sp)` and `resolveCatalogHash(hash, species)` inside the `datasheet-render` block so Node tests can check `#40Ca+`, `#40Ca%2B`, `#Rb`, and `40Ca+ -> Ca+`.
   - On `catalog.json` load, apply initial hash via `resolveCatalogHash(location.hash, catalog.species)`, update `crumb-card` / `crumb-calc` links in `renderAll()`, and update `history.replaceState(null, "", "#" + activeSpecies)` on species switch.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python3 -m unittest pages/tests/test_calculator.py pages/tests/test_catalog_datasheet.py pages/tests/test_catalog_plot.py`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add pages/calculator.html pages/catalog.html pages/tests/test_calculator.py pages/tests/test_catalog_datasheet.py
git commit -m "feat(pages): add function-oriented WASM calculator and hash-linked catalog details"
```

---

### Task 6: Site shell unification, Home page polish, and `pages/build.py` assembly

**Files:**
- Modify: `pages/template.html`
- Modify: `pages/home.html`
- Modify: `pages/build.py`
- Modify: `pages/tests/test_build.py`

**Interfaces:**
- Consumes:
  - `pages/catalog_csv.py::unpack_frozen_catalog`
  - `pages/cards/render.py::web_fragment`
  - `pages/calculator.html`, `pages/catalog.html`, `pages/cards/index.html`
  - `fugu catalog-export --cores-only` (from Task 1)
- Produces:
  - Assembled `_site/` with:
    - `_site/index.html` (Home, 3-tab nav, hero CTA -> `cards/`, quick element pills, polished precision table, 2x2 task cards with copy buttons)
    - `_site/cards/index.html` (grouped Elements index) + `_site/cards/<El>.html` (unified template) + `_site/cards/<El>.card.json`
    - `_site/catalog/index.html` + unpacked frozen `catalog.json`, 28 `<stem>.json`, 112 CSVs (even under `--no-fugu`)
    - `_site/calculator/index.html` + optional `fugu_wasm.wasm` + `cores/`

- [ ] **Step 1: Update and expand tests in `pages/tests/test_build.py`**

Update `HomeBuildTest` assertions for the new design (pinning Review Focus items 1, 4, 5):
- Top nav has `Releases &amp; Docs`, `Elements`, `Calculator` and does NOT contain `AMO Atom Catalog` or `href="catalog/"` in `<nav>`.
- Hero secondary CTA links to `cards/`, and hero includes quick-jump element pills (`cards/Rb.html`, `cards/Sr.html`, `cards/Yb.html`, `cards/Ca+.html`).
- Task cards render with copy buttons (`data-copy="task-cmd-0"` etc.).
- Every `/cards/<El>.html` is rendered through `template.html` (contains `class="site-nav"`, `id="theme-toggle"`, `href="index.html"`, `href="<El>.card.json"`, `href="../catalog/#"`, `href="../calculator/#"`, and `Ba+.html` renders `class="hero nodiag"` cleanly).
- Under `--no-fugu`, `_site/catalog/` has `catalog.json`, all 28 species JSONs, and all 112 CSVs (`missing_catalog_csvs(out / "catalog") == []`).
- `_site/calculator/index.html` exists, has `const HAS_WASM = false;` under `--no-fugu`, and includes all 28 species in `SPECIES_META`.
- Add test `test_calculator_sets_has_wasm_true_when_wasm_file_provided` passing a dummy `--wasm-file` and confirming `_site/calculator/fugu_wasm.wasm` is copied and `const HAS_WASM = true;` appears.

- [ ] **Step 2: Run tests to verify they fail**

Run: `python3 -m unittest pages/tests/test_build.py`
Expected: FAIL on old 3-nav `AMO Atom Catalog`, old `href="catalog/"` hero CTA, standalone card HTML, and missing `_site/calculator/index.html`

- [ ] **Step 3: Update `pages/template.html`, `pages/home.html`, and `pages/build.py`**

1. In `pages/template.html`:
   - Replace the 3 `<nav class="site-nav">` links with:
     - `<a href="__HOME_HREF__" class="__NAV_HOME_CLASS__">Releases &amp; Docs</a>`
     - `<a href="__CARDS_HREF__" class="__NAV_CARDS_CLASS__">Elements</a>`
     - `<a href="__CALC_HREF__" class="__NAV_CALC_CLASS__">Calculator</a>`
2. In `pages/home.html`:
   - Remove unused `.cap-grid`, `.cap-card`, `.quick-stack`, `.scope-note` CSS.
   - Add `.hero-elements` quick-jump pill styles and `.task-grid` responsive 2-column grid (`grid-template-columns: repeat(2, minmax(0, 1fr))` collapsing to `1fr` below `740px`).
   - Polish `table.precision` header/row borders and `td.tool.is-best` styling.
3. In `pages/build.py`:
   - Update `render_page(...)` parameters: `cards_href`, `calc_href`, `active_nav` (`"home" | "cards" | "calculator"`), replacing `__CARDS_HREF__`, `__CALC_HREF__`, `__NAV_HOME_CLASS__`, `__NAV_CARDS_CLASS__`, `__NAV_CALC_CLASS__`.
   - Update `render_task_cards`: render each task command using `.terminal` + `.copy-btn` (`id="task-cmd-{i}"`, `data-copy="task-cmd-{i}"`) so the existing home copy-button script handles them automatically.
   - Update `home_lead`: secondary CTA `<a href="cards/">Browse elements</a>` plus quick-jump element pills `<span class="hero-elements">...Rb, Sr, Yb, Cs, Ca+, Ba+, All 18 ->...</span>`.
   - Update `build_element_cards`:
     - Map each `(symbol, charge)` element card to its matching built-in isotopes in `atoms/[0-9]*.json` and `atom_class` (`alkali`, `divalent`, `ion`).
     - Render each `<El>.html` via `web_fragment(card, catalog_species=..., prev_species=..., next_species=...)` wrapped in `render_page(base_tpl, ..., main_class="is-wide", active_nav="cards")`.
     - Build grouped periodic-badge tiles (`__ALKALI_CARDS__`, `__DIVALENT_CARDS__`, `__ION_CARDS__`) for `_site/cards/index.html` (`main_class="is-wide"`).
   - Add `--catalog-freeze` (default `ROOT / "benchmarks" / "catalog_freeze.tar.gz"`) and `--live-catalog` flags to `main()`.
   - For `_site/catalog/`: render `catalog.html` with `active_nav="cards"`; by default unpack `args.catalog_freeze` via `unpack_frozen_catalog(args.catalog_freeze, cat_out)` (unless `--live-catalog` is set and `fugu_bin` is available, in which case run `fugu catalog-export`). Run `missing_catalog_csvs(cat_out)` check.
   - Add `build_calculator(out_dir / "calculator", base_tpl, ...)`:
     - Copy `wasm_src` into `_site/calculator/fugu_wasm.wasm` if present (fail if `--require-releases` and missing); set `has_wasm = True/False`.
     - When `has_wasm` and `fugu_bin` is available and `(calc_out / "cores")` is missing, run `[str(fugu_bin), "catalog-export", "--cores-only", "--out-dir", str(calc_out)]`.
     - Build `SPECIES_META` JSON list from `atoms/[0-9]*.json` (species, class, atomic_number, z_net, nuclear_spin_i, ground `n_s`/`n_p`, and `core_file` path for one-valence species) and inject `__HAS_WASM__` and `__SPECIES_META__` into `pages/calculator.html`, rendered via `render_page(..., active_nav="calculator", main_class="is-wide")`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python3 -m unittest discover -s pages/tests -t .`
Expected: PASS (all Python site tests pass, including `test_build.py`, `test_cards_render.py`, `test_calculator.py`, `test_catalog_datasheet.py`, `test_catalog_freeze.py`, `test_catalog_plot.py`)

- [ ] **Step 5: Commit**

```bash
git add pages/template.html pages/home.html pages/build.py pages/tests/test_build.py
git commit -m "feat(pages): unify site shell, polish home, wire frozen catalog and calculator"
```

---

### Task 7: CI workflow, Makefile, AGENTS.md, and full gate verification

**Files:**
- Modify: `.github/workflows/pages.yml:178-272`
- Modify: `Makefile:35-39,111-125`
- Modify: `AGENTS.md`

**Interfaces:**
- Consumes: all CLI, WASM, freeze, and site build targets from Tasks 1–6
- Produces: green `make check`, green WASM smoke test (if `wasm32-unknown-unknown` installed), and up-to-date CI/docs

- [ ] **Step 1: Update `Makefile`, `.github/workflows/pages.yml`, and `AGENTS.md`**

1. In `Makefile`:
   - Add `$(PYTHON) tools/freeze_catalog.py --check` to the `check` target.
   - Update `catalog: build wasm` to pass `--live-catalog` to `pages/build.py`.
2. In `.github/workflows/pages.yml`:
   - Extend the `wasm` job's Node.js smoke test to verify:
     - `transition` on `1H` (`1S1/2 -> 2P3/2`) returns `ok: true` with `wavelength_nm` near `121.567`
     - `transition` on `88Sr` Rydberg (`5_3P1 -> 50_3S1`) returns `ok: true`
     - `transition` on low-`n` `88Sr` (`5_1S0 -> 5_1P1`) returns `ok: false` immediately
     - `pol` on `87Sr` with `state: "5_3P0"` and `intensity_w_cm2: 1000` returns `ok: true` with finite `light_shift_mhz`
   - In `site` job, update the final listing line to `ls -lh _site _site/docs _site/releases _site/cards _site/calculator _site/catalog`.
3. In `AGENTS.md`:
   - Update the `pages/` and `Catalog` sections to document the 3-tab structure (`Releases & Docs`, `Elements`, `Calculator`), hidden `/catalog/` detail pages linked from below each element card, `benchmarks/catalog_freeze.tar.gz`, `make freeze-catalog`, and `fugu catalog-export --cores-only`.

- [ ] **Step 2: Run full `make check` gate**

Run: `make check`
Expected: PASS (fmt-check, clippy `-D warnings`, full Rust workspace tests, full `pages-test`, consistency/summary/generated-file checks, and `freeze_catalog.py --check`).

- [ ] **Step 3: Smoke-test fast local site assembly and WASM build (if target available)**

Run: `time python3 pages/build.py --docs-dir docs/build --out _site --no-fugu --base-url http://localhost:8000`
Expected: completes in < 3 seconds, populates `_site/index.html`, `_site/cards/` (18 cards + index), `_site/catalog/` (28 JSONs + 112 CSVs + `catalog.json`), and `_site/calculator/index.html`.
If `wasm32-unknown-unknown` target is installed, also run `make wasm` and run the CI Node.js smoke test locally against `target/wasm32-unknown-unknown/release/fugu_wasm.wasm`.

- [ ] **Step 4: Commit**

```bash
git add .github/workflows/pages.yml Makefile AGENTS.md
git commit -m "chore(ci,docs): update Pages workflow, Makefile checks, and AGENTS.md for redesigned site"
```
