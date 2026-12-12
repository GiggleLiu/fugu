# Atomic data wiki: design

Date: 2026-12-10. Approved direction: measured values with fugu's calculation beside each one.

## Intent

A reference site of measured atomic data for the species used in neutral-atom and trapped-ion
experiments, published as part of fugu's site (`giggleliu.github.io/fugu`, built by
`pages/build.py`). Every number on it comes from a paper, with its uncertainty and a link to the
paper. Next to each measured value the site shows fugu's calculation, the method that produced it,
and the miss in experimental error bars. Readers get the data they need to design an experiment,
and see where fugu can be trusted and where it cannot.

Readers: experimentalists planning tweezer, cooling, Rydberg and clock experiments; fugu users.

## Labels

fugu contains several engines. A fugu number is never labelled "fugu" alone: it is labelled
"fugu · <method>", for example "fugu · multichannel hyperfine theory", "fugu · four-component CI",
"fugu · one-electron model potential", "fugu · stored catalog (from <paper>)". The method comes from
fugu's own output for that calculation, recorded per scored row, never inferred by the site. Accuracy
is reported per method, across all species the method serves, and a species page links each fugu
value to its method page.

## Goals

- One page per species and one page per property, generated from the frozen database by script and
  rebuilt at each freeze. No hand-written numbers on any page.
- One page per fugu method: rows, share within three error bars and median miss, per species it
  serves.
- Coverage: about 35 species (the 28 in fugu's catalog, plus Er, Dy, Hg, Cd, Al+, In+, Lu+; open to
  correction), and the properties listed below. "Complete" means every published measured value with a
  stated uncertainty, for those species and properties. Where nothing has been measured, the page says
  "not measured" and, where fugu has a number, still shows it.
- The full database downloadable as JSON and CSV, with the citation of every row.

Properties: low-lying levels and lines; ionization energies; Rydberg series and quantum defects;
hyperfine constants and splittings; isotope shifts; lifetimes, decay rates, branching ratios, dipole
elements; static and dynamic polarizabilities, magic and tune-out wavelengths; C3, C6, Forster
defects; g-factors; Stark shifts; scattering lengths.

## Non-goals

- Numbers produced by codes (ARC, PairInteraction, fugu itself) as reference values. Codes and
  reviews serve only as pointers to the original papers.
- Theory values as references. A later version may show the best published calculation as a second
  comparison column.
- A wiki that people edit by hand.

## Anti-goals

- A number on the site that cannot be traced to a paper, a table and a row of the database.
- A page that makes fugu look better than its scores: failures and "no answer" are shown as plainly as
  passes, and rows fugu does not compute say so.

## Approaches

1. **Static pages generated from the database (chosen).** Extends `pages/build.py`; provenance is
   automatic, pages cannot drift from the data, and the existing scoring supplies the fugu column.
2. Wiki software with hand edits. Rejected: edits bypass double entry and break provenance.
3. A client-side app over one JSON file. Kept as a small addition for search and filtering on top of
   the static pages, not as the base.

## Data path

- The frozen database stays the single source. New rows enter through double entry, the validator and
  `ERRATA.md`, as today.
- Fast entry: 4,449 of the 5,918 current rows come from 243 papers with an arXiv version. A table
  extractor reads tables from the arXiv LaTeX source and proposes rows exactly as printed; an agent
  reading the PDF table is the second entry; a script compares the two. Accepted only after it
  reproduces, digit for digit, the existing rows of three papers (K 1907.02776, Sr 1808.05987,
  Yb 2406.01482).
- Low-lying levels and lines: the NIST atomic spectra database through its query interface, as rows
  citing NIST and, where NIST gives it, the original paper.
- Papers without arXiv source: PDF double entry as today.

## Update pipeline

Requirement (user, 2026-12-10): when a method changes, only the part of the scores that method
produces is regenerated, and the site shows the update without manual steps.

1. **Every fugu value names its method.** fugu reports a method identifier with each computed value
   (for example `two_electron_mqdt`, `hyperfine_mqdt`, `dcb_ci`, `isotope_fit`, `stored_catalog`), and
   the scorer stores it per row. This replaces the provisional class-to-method table.
2. **Methods know their code.** One table `benchmarks/methods.json` lists, per method, its display
   name and the source files it depends on (the crate modules it calls, found by a script from the
   module imports and checked in a test). Measured data never depends on code; a change to the
   database or the extractor marks only the rows it touched.
3. **Incremental regeneration.** `make ground-truth-changed` diffs the branch against the last
   committed snapshot, maps changed files to methods, and recomputes only the rows whose stored method
   is among them, plus rows whose database entry changed. Rows of other methods keep their committed
   values, byte for byte. `make ground-truth` (full) stays the safety net: CI runs it before a database
   freeze and on a weekly schedule, and fails if the incremental snapshots differ from the full run.
4. **Site rebuild.** `pages/build.py` generates every card from the committed database and snapshots.
   The existing Pages workflow rebuilds the site on every push to main, so a merged method change
   reaches the site with its regenerated rows. Cards carry the snapshot's commit and date.
5. **What changed.** Each regeneration writes a short change list (rows whose fugu value or method
   changed, per method and species) that goes into the commit message and a "recent changes" page.

The first public deployment, and any change to who can see the site, needs the user's approval.

## Phases

1. Site generator on the current 18 elements (pages, method pages, downloads), built locally.
2. Table extractor and NIST import, each validated on existing rows.
3. Fill Sr, Yb, Rb, Cs to the coverage definition; then the remaining species.
4. Publish. The first public push needs the user's explicit approval.

## Left to the builder

Page layout and styling within the existing site template; URL scheme; how the method name is
recorded per scored row (from fugu's own output fields where they exist).
