# Catalog from the database, step 1: stored energies point to rows

> **For agentic workers:** execute task by task. Steps use checkbox (`- [ ]`) syntax.

**Goal:** every ionization energy, low-n anchor level and published series coefficient in
`atoms/` is copied by a script from a row of the frozen database, carries that row's uncertainty
and id, and no longer comes from a hand-typed number.

**Architecture:** `atoms/sources/canonical_db.json` stays the hand-kept description of each
species (which series exist, which convention, structural data). A new build step,
`tools/build_catalog_energies.py`, overlays the energy numbers from
`benchmarks/ground_truth/<El>.json` by rule and writes a record of what it took and why. The
existing `tools/build_atoms_db.py` then writes the atom files. Both run inside `make check` as
staleness checks, like `build_isotope_shifts.py --check`.

**Spec:** `docs/superpowers/specs/2026-12-09-validation-phase2-design.md`, "Design principles"
and WP1. Facts this plan rests on:
`/private/tmp/claude-501/s/121546893988/scratchpad/catalog-facts/report.md` (how the catalog is
built today, the schema, the inventory of database rows per series, the failing rows per series).
Why: `docs/superpowers/reports/2026-12-10-why-rows-fail.md`, block "Stored energies".

## What this step does and does not do

It ports numbers that a paper already published and the database already holds. It does not fit
anything. Fitting series to level rows, with held-out sources, is step 2 and gets its own plan
after this one is reviewed.

## Global constraints

- Read `AGENTS.md`. No git writes; the reviewer commits. Do not loosen a tolerance. Never edit
  `benchmarks/ground_truth/<El>.json`, `MANIFEST.json`, `ERRATA.md`, `left_out.json`,
  `known_disagreements.json`, `settled_disagreements.json`, `partial_uncertainty.json`,
  `benchmarks/precision_rows.json`. Read database files as text or with `json.load`; never
  write them.
- A number is copied from the database as its printed string, digit for digit. No rounding, no
  unit conversion by hand: conversions go through one function with CODATA constants taken from
  `crates/fugu/src/constants.rs` values, and the record keeps the original string and unit.
- No species, state or row id in the code of the build step. Selection is by rule on row fields.
  Where the rule cannot decide, the number is not ported, the old value stays, and the record
  says why. Never pick a row because it brings fugu closer to another row.
- A row that feeds the catalog cannot judge it. Neither can any other row of the same paper for
  the same species and series, when that paper obtained the ported parameter from those rows.
- Theory rows and rows without an uncertainty are never ported.
- Speed: per task only the tests it touches. `make ground-truth` once after Task 4, `make check`
  once at the end.

## Review focus

1. A coefficient is ported in the wrong convention (the two Ritz forms differ in the
   denominator). Expected: the row's stated convention must equal the series' convention in the
   catalog, or the port converts by refitting nothing and is refused. Test in Task 2.
2. A ported ionization energy belongs to another isotope or to a hyperfine level instead of the
   centre of gravity. Expected: refused unless the row says isotope and reference level. Task 2.
3. Coefficients of one series come from two papers. Expected: a series is ported whole from one
   paper or not at all, together with the ionization energy that paper used if it states one.
4. A level that passed before now fails. Expected: listed with old and new numbers, and the port
   of that series is kept only if the rows that judge it independently got closer on median.
   Task 4 states the gate.
5. The scoreboard loses rows silently. Expected: every row that stops judging is listed with the
   reason. Task 3.

---

### Task 1: the catalog build is checked

**Files:** `Makefile`, `tools/build_atoms_db.py` (no logic change), a test in `pages/tests/`.

- [ ] Add `python3 tools/build_atoms_db.py --check` to `make check`, next to the isotope-shift
  check. Test: editing one digit of a file in `atoms/` in a temporary copy makes the check fail.

### Task 2: energy numbers come from rows

**Files:** create `tools/build_catalog_energies.py`, `pages/tests/test_build_catalog_energies.py`,
generated `atoms/sources/energy_provenance.json`; modify `atoms/sources/canonical_db.json` only
through the tool; modify `crates/fugu/src/atoms.rs` only as far as new optional fields need.

The tool reads the canonical file and the database and, per species:

1. **Ionization energy.** Candidates: rows of quantity `ionization_energy`, kind measured or
   derived from measurement, with an uncertainty, whose species names the isotope of the atom
   file (or the element, when the element has one stable isotope in `atoms/nuclear.json` with
   abundance above 99 %), and whose note or fields state the reference level (ground-state centre
   of gravity or a named hyperfine level; a named hyperfine level is converted with the stored
   ground hyperfine interval). Choose the smallest uncertainty. Skip rows listed in
   `known_disagreements.json` as `cannot_judge`.
2. **Series coefficients.** Candidates: rows of quantity `quantum_defect` that name a series
   (l, j or term), a coefficient order (0, 2, 4, ...) and a Ritz convention. A series is ported
   only as a complete set from one paper, using the supported Ritz convention stated by that
   paper. Evaluate the excitation energy at every integer n in the fitted range with the
   paper's constants and again with the catalog constants after the ionization-energy port.
   Use the same coefficients and Ritz form in both evaluations. A constant absent from the
   paper's rows contributes zero shift. If the rows omit the upper bound, check through
   `n_min + 60`. Require the shift to stay within `2 R sigma(delta_0) / nu^3` throughout.
   Record both sets of constants, the maximum ratio of shift to tolerance, and its n.
   Among compatible complete sets choose the one with the smallest leading-coefficient
   uncertainty. Record the fitted range in the catalog when the rows state it.
3. **Low-n anchors.** Candidates: rows of quantity `level_energy` or `transition_frequency` from
   the ground state, measured, with an uncertainty, for the species' isotope and a level that is
   an anchor in the canonical file today. Choose the smallest uncertainty. This task replaces
   existing anchors only; it does not add or remove any.

Each ported number becomes `{value, uncertainty, source, row}` in the canonical file, where
`row` is the database row id, and `energy_provenance.json` records per species and field: the
row chosen, its printed string and unit, the converted value, the old value, the difference, and
for every candidate not chosen or refused, the reason. The Rust loader accepts the optional
`row` and `uncertainty` fields; nothing else in Rust changes in this task.

- [ ] Failing tests first, on small synthetic databases: the smallest-uncertainty rule; a theory
  row and a row without uncertainty are never chosen; a series with a missing order is not
  ported; a convention mismatch is refused; two papers are never mixed in one series; a
  `cannot_judge` row is skipped; the tool is reproducible (`--check`); the printed string of the
  chosen row appears unchanged in the provenance record.
- [ ] Implement. Run the tool on the real database. Add its `--check` to `make check`.
- [ ] Write `catalog-step1/ported.md` in the working folder: per species, what was ported, old
  and new value, difference in MHz, and what was refused with reasons.

### Task 3: inputs do not judge

**Files:** `tools/ground_truth_map.py`, `crates/fugu-cli/tests/ground_truth/mod.rs` if needed,
`pages/tests/test_ground_truth_map.py`, `benchmarks/ground_truth/README.md`.

- A row named in `energy_provenance.json` is scored as information only through the existing
  `catalog_input` mechanism, with the reason "this row is the source of a catalog number".
- For a ported series, rows of quantity `level_energy` and `transition_frequency` of the same
  paper, species and series are information only too, with the reason "the catalog's series
  parameters were fitted to this paper's levels". Decide "same paper" from the row's source
  fields, as `mqdt_fit_input` already does for Yb; reuse that code path.
- [ ] Failing mapper tests first, then implement.
- [ ] List every row whose status becomes information only, with its old status and r.

### Task 4: regenerate and gate

- [ ] `make ground-truth` regeneration, then a comparison with the committed snapshots in
  `catalog-step1/changes.md`: every row whose status or r changed, grouped by species and series,
  with old and new value, r and status.
- [ ] Gate, per ported item (an ionization energy, a series, an anchor): the rows that still
  judge and depend on it must not get worse on median r. If they do, revert that one item in the
  canonical file through the tool's refusal list (a generated-file input named
  `atoms/sources/energy_port_refused.json` with item and reason, never a row id of a judging
  row), and say so in the report. Do not keep an item that only looks better because its judges
  became inputs.
- [ ] Install `open_failures.json` when no row moved from pass to fail except rows explained by
  a reverted or refused item, which you list.
- [ ] `make check`.

### Task 5: report

Write `docs/superpowers/reports/2026-12-10-catalog-step1.md`, tables only plus one line of
context each: what was ported per species; what was refused and why; pass, fail, no answer and
information-only counts before and after, per quantity; the rows that stopped judging; the five
largest remaining level and frequency misses per species with the series they belong to, as the
input for step 2.

## Left for step 2

- Fitting series that have level rows and no published coefficients in the database, with whole
  sources held out.
- Two-electron atoms (the multichannel parameters of Sr and Yb, the Sr 3D1 series used outside
  its fitted range).
- Hydrogen (analytic Dirac energies with recoil).
- Adding anchors for low levels where the series is poor, by a rule on the fitted range.
