# AMO Catalog: precision atomic-property data sheets

Date: 2026-12-06 · Status: draft for approval · Branch: `website-precision` (builds on the precision-first site)

## Intent

The catalog page (`pages/catalog.html`, data from `fugu catalog-export`) should show experimentalists
what they cannot get from ARC or PairInteraction: **high-precision, fugu-computed atomic properties
with uncertainties**, and give them a **downloadable data sheet** they can use directly for
experiment and pulse design.

Today the catalog reads as a qubit-design dashboard (cooling/MOT, Breit–Rabi, coherence ceilings,
Raman gates, clock coherence, two-photon pulse cards, Förster/overlap cards). Much of it is textbook
arithmetic on NIST/Steck inputs, and the divalent clock numbers (magic wavelength, α for all 8 Sr/Yb
isotopes) are Safronova 2013 / Beloy 2012 lookups rather than fugu output.

## Goals

- Each species page is a data sheet of **atom properties**, not qubit/gate budgets.
- Every number shows **value ± 1σ** and is fugu's own computed value.
- Every number carries a small **method tag**: `ab initio` or `semi-empirical`
  (semi-empirical = uses measured energies / quantum defects / MQDT fits as input).
- Where a measurement or literature value is **more accurate than fugu** (smaller σ), it is shown
  **in brackets with a proper citation** after fugu's value, e.g.
  `817.22(40) nm ab initio [813.4280(5) nm; Ludlow et al., PRL 96, 033003 (2006)]`.
- Full sheet downloadable as **CSV and JSON**, stamped with fugu version + commit, with the
  **equivalent CLI command per row** so any number can be reproduced or extended to another state.

## Non-goals

- Qubit, gate, or trap-budget design (coherence ceilings, Raman gate, Breit–Rabi curves,
  clock coherence, two-photon pulse budgets, cooling/MOT tables).
- Restating the precision-vs-ARC/PairInteraction comparison — that lives on the home page.
- New physics methods. The catalog exports what the library already computes.

## Anti-goals

- A reference value silently replacing fugu's number as the primary value.
- A bracket without a citation, or a citation to ARC/PairInteraction (circular).
- Implying a semi-empirical number is ab initio.

## Page structure (per species)

Four sections, same order for every species class:

1. **Levels** — low-lying states up to the first Rydberg-like n: energy, quantum defect (where
   meaningful), Landé g_J, radiative lifetime. Hyperfine constants only if fugu computes them
   (builder to check; omit otherwise).
2. **Transitions** — E1 among those levels, plus the main E2 and clock lines: vacuum wavelength,
   reduced matrix element, Einstein A, linewidth, branching ratio.
3. **Polarizability** — scalar (and tensor where nonzero) α of the ground state and key excited
   states, static and at standard laser wavelengths (532, 780/813, 852, 1064 nm as applicable);
   magic and tune-out wavelengths; the α(λ) curve with magic/tune-out markers (existing plot).
4. **Rydberg series** — alkalis and divalents only (not ions). Tables over n = 30–100 per major
   series: energy, quantum defect, lifetime at 0 K and 300 K, reduced dipole to the standard
   intermediate state, C₆, static α. Keep the V(R) pair-potential plot for one representative state.

Ions get sections 1–3 only. Divalent clock values switch from literature lookups to fugu's own
two-electron CI+MBPT+RPA (`--ab-initio-ci`, caches already exist for Mg, Ca, Sr, Yb); the
literature/measured values move into brackets.

Kept page features: cross-species comparison table (rebuilt on these atomic properties), downloads,
live WASM calculator. Removed: cooling/MOT block, the qubit tab, two-photon pulse cards, Förster
landscape and overlap cards, long prose "basis" paragraphs (shrink to one line per section).

Sketch:

```
87Rb ─────────────────────────────────────────────── [CSV] [JSON]
Levels       state   E (cm⁻¹)                          τ (ns)            g_J
             5P3/2   12816.6(x) s-emp [12816.549…; NIST]  26.2(1) ab initio …
Transitions  5S1/2–5P3/2  780.24 nm  ⟨‖d‖⟩ 5.97x(y) ea₀ ab initio [5.977(9); Steck]
Polariz.     5S1/2  α₀(0) 319.7(1.3) ab initio [319.8(3)?; Gregoire 2015]
Rydberg      nS1/2  n  E  δ  τ0K  τ300K  ⟨5P3/2‖d‖nS⟩  C₆  α₀
```

## Approaches considered

1. **Rewrite `fugu catalog-export` in Rust to emit the new schema** — one process, shares cached
   cores and CI+RPA solutions; each row records its equivalent CLI command; a test re-runs a sample
   of those commands and checks they reproduce the exported values. **Chosen** (user): the data
   sheet becomes a stable versioned output of fugu itself.
2. Python `build.py` calls individual CLI commands per row — literal provenance, little Rust, but
   thousands of process launches and physics choices living in the site builder.
3. Bolt new tables onto the existing export — smallest change, but two sources of truth and the
   old qubit fields stay.

## Decisions made with the user

- Two-page site kept; audience is experimentalists; precision is the selling point.
- Focus on atom properties, not existing qubit design.
- Primary value is fugu's best computed value with an `ab initio` / `semi-empirical` tag (option A,
  not strictly-ab-initio-only).
- More accurate references shown in brackets with citation.
- Same four sections for every class; Rydberg tables only where fugu supports them.
- Implementation via Rust `catalog-export` rewrite.

## Constraints

- Reference values must come from committed, cited sources (`atoms/*.json` provenance fields or a
  new committed reference file), never from ARC/PairInteraction.
- "More accurate" is decided mechanically: show the bracket iff the reference σ < fugu's σ. A
  reference with no stated σ is not bracketed (builder may record it in the JSON only).
- `make catalog` must stay practical locally and in Pages CI; measure build time before and after.
- Existing site tests (`make pages-test`) stay green; the catalog plot tests keep working.

## Rules settled after the builder check

- **Which fugu mode is primary (from the user's rule "show ab initio, bracket more accurate data").**
  A mode that returns a measured input unchanged (e.g. alkali low-lying `calibrated_anchor` levels,
  which are the NIST/Steck values themselves) is *not* fugu output. For those quantities the primary
  value is fugu's ab initio mode (`--ab-initio`, zero-shot CI), and the measured value goes in
  brackets. `semi-empirical` is reserved for quantities fugu genuinely derives from measured inputs
  (dipoles, lifetimes, C₆ and Rydberg energies from measured quantum defects / MQDT fits). For
  divalent CI, the primary is the zero-shot run; the NIST-calibrated run is not shown separately.
  *(Builder's call, following the user's rule.)*
- **Quantities without a fugu σ** (e.g. g_J, branching ratios, some Einstein A): shown without σ,
  marked "σ n/a", and never bracket-compared. No new uncertainty models. *(Builder's call.)*
- **Build time.** Pages CI caches `~/.cache/fugu` with `actions/cache`. Ceiling: warm local
  `make catalog` ≤ 10 min, cold CI ≤ 30 min. If the Rydberg tables exceed it, the export steps n by 5
  (30, 35, …, 100) rather than dropping columns. Measure before/after. *(Builder's call.)*
- **WASM calculator.** The `fugu-wasm` crate and its CI smoke test stay untouched; the catalog UI
  only exposes the crate's atom-property ops (levels, transitions, polarizability, pair) and drops
  qubit ops from the menu. *(Builder's call.)*
- **138Ba and divalent excited states.** Ba uses the CI solver if it accepts Ba and returns a σ;
  otherwise its clock values are omitted (not replaced by lookups). Divalent polarizabilities are
  shown for ¹S₀ and ³P₀ only, the states the CI path supports. *(Builder's call.)*

## Left to the builder

- Exact list of low-lying levels and transitions per species class (enough to cover the standard
  cooling, repump, intermediate and clock lines).
- The JSON/CSV schema (one flat CSV per section is fine), and how the CLI-command string is formed.
- Which intermediate state each Rydberg series uses for the dipole column (standard choice per atom).
- How to source and store bracket references; fill only those with a stated uncertainty.
- Visual styling of method tags and brackets, consistent with the existing site.
