# Ground-truth database

Published measurements for atoms, one JSON file per element: `Cs.json`, `Rb.json`, `Sr.json`,
`Yb.json`. The files know nothing about fugu, so any tool can read them. A mapping file per element
(`Sr.fugu.json`) ties row ids to fugu calls.

Run `python3 benchmarks/ground_truth/validate.py` to check every file. It needs only the standard
library.

## What counts as ground truth

1. Measured numbers, and numbers derived from measurements alone. A calculation is never ground
   truth. Numbers produced by ARC, PairInteraction or any other code are not entered at all. They
   are comparison targets and live in separate files.
2. A calculated number that a paper prints next to its measurement may be entered as kind
   `theory`, for information only.
3. Every number is read from the downloaded document. Nothing is entered from memory, a search
   snippet or a summarising tool.
4. The primary paper comes first. A compilation or review that names the primary work is accepted
   when the primary is not open. Then `origin` names the primary.
5. Store what the source prints. No unit conversion, no change of sign convention, no averaging.
6. When two sources disagree, both rows stay. Nobody picks a winner here.
7. A printed value that looks wrong is entered as printed and flagged in `note`.
8. A bound (`>= 6.5 us`) is not a number with an uncertainty and is not entered.

## Row format

```json
{
  "id": "sr88.lifetime.5s6s_3s1.table8",
  "species": "88Sr",
  "quantity": "lifetime",
  "states": ["5s6s 3S1"],
  "value": 13.89,
  "sigma": 0.21,
  "unit": "ns",
  "printed": "13.89(21) ns",
  "sigma_printed": null,
  "kind": "measured",
  "theory_input": null,
  "conditions": null,
  "convention": null,
  "source": {"citation": "...", "identifier": "arXiv:2507.10487v2", "locator": "Table 8, row 'Lifetime excited state'"},
  "origin": "[42] Heinz et al., Phys. Rev. Lett. 124, 203201 (2020)",
  "note": null
}
```

- `value`, `sigma`, `unit` hold the number as the source prints it. A printed power of ten or a
  column offset stays in `unit`, for example `x10^3 s^-1`. `sigma` is one standard uncertainty, or
  null when the source gives none or gives unequal upper and lower bounds (then see `note`). When a
  source prints a statistical and a systematic part and no total, `sigma` is their sum in
  quadrature.
- `printed` is the same number as a string, read by a second reader who did not see `value`.
- `sigma_printed` is the second reading of an uncertainty that the source prints apart from the
  number, in a table column, a caption or a sentence. It is null when `printed` carries the
  uncertainty.
- `kind` is `measured` (the paper's own experiment, fits to its own data included), `derived`
  (computed from measured numbers), `theory` or `defined`.
- `theory_input` is set for `derived` rows only. It is true when any calculated quantity enters
  beyond fundamental constants and exact angular factors, for example a calculated branching ratio.
  When the source does not let a reader decide, it is true.
- `conditions` names what a user must match to compare: apparatus temperature, field, trap
  wavelength. Null when nothing matters or the source does not say.
- `convention` quotes the source's own definition where one is needed (matrix elements, linewidths,
  isotope-shift sign, polarizability units).
- `source.locator` is the table and row, or the section and sentence, where the number stands.
- `origin` names the original work when the source quotes someone else.

## How a number gets in

1. Reader 1 downloads the paper, reads the number and enters `value`, `sigma`, `unit`.
2. Reader 2 gets a form with the row id and the locator, and no values. Reader 2 reads the same
   paper and writes `printed`, and `sigma_printed` where the uncertainty stands apart.
3. `validate.py` fails if the two readings disagree. A row that fails stays out.
4. When the two readers disagree on `kind`, the more cautious label is kept (theory over derived
   over measured) and `note` says so.

## Which rows can judge a calculation

A row needs a `sigma` and must be either `measured` or `derived` with `theory_input` false to judge
a calculation. `validate.py` counts rows that meet these conditions. The scoring test also
checks for disputes. Ineligible rows are shown for information when mapped.

When a mapped command reports `stored_literature: true`, the scorer marks a row `info`
with the reason `fugu returns a stored literature value` if the row's value expression
reads a field in that command's `stored_literature_fields` list. The scorer still shows the value
and its distance from the reference. That distance uses the reference uncertainty, so a
computed value can judge even when fugu's method has no tested error model.

### Targeted development checks

First preview the work, then score the same selection. The preview builds the test harness if
needed and prints the number of selected rows and the distinct CLI invocations. It runs no
physics calculations. The count measures calls, not wall time. A single CCSD response can
dominate a run.

```sh
make score-plan QUANTITY=c6,polarizability ELEMENT=Sr,Mg
make score QUANTITY=c6,polarizability ELEMENT=Sr,Mg
make score QUANTITY=ionization_energy ELEMENT=Sr FUGU_SCORE_FRESH=1
```

Use exact reference quantity names and element file stems. Omit `ELEMENT` to include all
mapped elements. The selection is the union of the requested quantities within those elements.
Each requested quantity and explicit element must match at least one row in the selection.
Include downstream quantities when changing a shared solver. For example, a pair command can
supply a polarizability value. The preview includes subtraction operands and expression inputs.
Invalid selections fail before the first calculation.

`make score` runs each distinct command once and prints the selected scores, execution and reuse
counts, and up to five slowest calls. It compares the selected IDs with `open_failures.json`.
Only successful CLI output is reusable across targeted runs. The cache under the Cargo test
temporary directory (`score-v1`) is scoped to the executable contents and exact arguments.
Changing the executable, including embedded data, selects a different cache. Failed commands
are retried on the next run. Missing or corrupt entries are recomputed. The scorer always
rereads the references and mappings and calculates scores again.

Set `FUGU_SCORE_FRESH=1` to bypass stored CLI output. The solver's own intermediate caches
remain available. Full validation and snapshot generation bypass the targeted output cache
regardless of the selection variables. Targeted checks reject `FUGU_GROUND_TRUTH_OUT` so they
cannot overwrite full snapshots.

### Profiling a ground-state pair

The optional timing build prints elapsed seconds for the reference, response setup, static
response and the combined sweep over both quadrature grids to stderr on a cache miss. Set the environment variable on
the binary itself. Use a separate build directory when another comparison is running.

```sh
cargo build --release -p fugu-cli --features fugu/benchmark-timing --target-dir target/profile
FUGU_EE_TIMING=1 target/profile/release/fugu --ab-initio-z 2 --mass 4 --no-cache --json pair 1_1S0 --steps 2
```

### Full snapshots

Set `FUGU_GROUND_TRUTH_ELEMENT` to an element file stem to run the scoring test for a single
element. Set `FUGU_GROUND_TRUTH_OUT` to write the generated snapshots. The test passes a shared
cache under the Cargo target directory to each CLI invocation.

Before comparing, read `conditions`, `convention` and the isotope in `species`. Isotope-shift sign
conventions differ between papers, and each row states its own.

## Rows used for isotope-shift fits

Run `make isotope-shifts` to generate the files in
`atoms/isotope_shifts/`. Each species file contains an independent fit, the selected rows,
and the first rule that excluded each remaining row.
The builder fits by species because the library's optional shared-λ fit across charge states
improved no species' median absolute holdout error and raised Yb⁺'s from 1.2 to 27 kHz when
sub-kHz measurements that depart from the linear model pulled the shared parameters.
The rules, in order, are as follows.

1. Exclude resolved hyperfine components, identified by the states' `F=` or `F'=` labels or
   the convention text. When the convention names components only for odd isotopes, use the
   row's isotope to apply that qualifier. An explicit centroid annotation applies to its row.
   Exclude a specified Zeeman component at finite field.
2. Require a positive uncertainty and a measured value or a value derived from measurements
   alone, using the mapping generator's eligibility rule. A note that identifies a centroid
   computed with a second-order hyperfine correction also disqualifies that shift.
   [Zhang et al., Table I and Appendix D](https://arxiv.org/pdf/2306.11082)
3. Require an explicit direction for the frequency difference. Read named frequency
   subtractions, ordered pairs or frequency order in the convention, and reference isotope
   statements. The ordered pair can also come from the table locator when the convention
   defines the subscript order. Text that says the sign was unstated or implied is excluded.
   The printed value and its sign are retained, and the pair is ordered so that the value
   means frequency at `iso_b` minus frequency at `iso_a`.
4. Exclude pooled pair measurements where the note identifies correlated improved values
   using another direct pair or a sum of two measurements without independent pair data.
   A group holdout would otherwise reuse a measured shift through another pair's row.
5. Normalize the state labels with the mapping generator. Drop parity typography, expand
   ion term symbols missing a principal quantum number to the lowest catalog anchor with the
   matching term, and use configuration labels for identified levels outside the mapping
   grammar. An explicitly labeled upper-state optical shift uses the ground as its lower
   level. Require two identified levels and a convertible frequency unit.

The direction of the lighter/heavier notation follows Eq. (1) of
[Behrle et al.](https://arxiv.org/pdf/1103.2908). The signed between-isotope values follow the
frequency order used in [Halloran et al.](https://trinat.triumf.ca/publications-1/halloran405nmsms5p1-2_opticscommunications.pdf).
The upper-state optical shift label also appears in
[Barmes et al.](https://arxiv.org/pdf/1306.4368).

The fit minimizes the sum of squared standardized shift and radius residuals. The radius
prior is the squared RMS radius with standard uncertainty `2 r sigma_r`. The reported
degrees of freedom are the number of shift and prior residuals minus the Jacobian rank.
Level constants are relative to the catalog ground of their species, where K and F are zero.
The greatest input mass number sets the numerical origin of the fit, including in holdout fits. A disconnected component supplies
differences for the fit but has no ground-relative constants. Null uncertainties identify
underdetermined constants. If only one isotope pair was retained, the fit uses a mass-only
representative of the identifiable shift and marks its rows as information. Conflicting
repeated measurements of that shift contribute to chi-square.

Each species file reports the full fit's chi-square, degrees of freedom, and Birge ratio
`sqrt(chi2/dof)`, which is undefined at zero degrees of freedom. The leave-one-out TSV
repeats these statistics in footer lines starting with `# ` and multiplies every prediction
uncertainty for the species by its full-fit ratio when it exceeds one.
[Birge, Phys. Rev. 40, 207 (1932)](https://doi.org/10.1103/PhysRev.40.207)
[Particle Data Group scale factor](https://pdg.lbl.gov/2025/reviews/rpp2025-rev-rpp-intro.pdf#page=15)

The CLI takes `{"z": ..., "grounds": {"Sr": "...", "Sr+": "..."}, "rows": [...]}` as input.
Each row has a `species` field. The `grounds` map is optional. The CLI uses the nuclear data embedded from `atoms/nuclear.json`. With `--holdout id,...`, it removes every row sharing a species,
unordered isotope pair, and transition with any listed ID before fitting. The JSON includes each resulting
prediction or the reason the retained fit could not supply one. That diagnostic reports
the raw uncertainty from the joint linearized covariance of the electronic constants and
radii. The scorecard and transition output apply the species Birge factor. Row
uncertainties enter as independent weights. Repeated reports of the same measurement
carry separate weights in the full fit and share a single holdout group.

`fugu transition` reports a signed shift, relative by default to the catalog isotope that
participates in the most selected measurement groups. Ties favor the larger mass number and
the choice stays fixed across holdouts. For a non-reference isotope with both levels in the
fit, the displayed frequency uses the reference electronic model and the fitted shift.
`unshifted_frequency_ghz` gives the reference frequency. Levels outside the fit use the
electronic model, including its reduced-mass term. If the requested transition isotope has
evaluated nuclear data but no catalog record, the command uses the reference electronic model
with the requested mass and spin.

The scorecard calls `transition --isotope-shift-only` with the signed isotope pair from the
source and holds out all selected rows in its measurement group. The flag also supports
identified configurations outside the electronic state parser. An undetermined contrast
reports a reason. One-pair fits contribute informational rows. The score distance `r` uses
the reference uncertainty. The prediction uncertainty enters the separate pull statistic.

## Checking the database against itself

Run `make ground-truth-consistency` to compare rows for the same quantity and check whether
transition frequencies add up around loops of energy levels. The check uses the frozen rows
and their uncertainties. It needs neither fugu nor a download. Quantum-defect fit coefficients,
unclear labels and missing reference levels are listed in [consistency.md](consistency.md)
with the findings.

`make check` fails if a flag is new, a listed flag disappears, or the list of rows that cannot
judge is stale. The regeneration target updates `known_disagreements.json` and keeps the
review class and reason on flags that remain. New flags start with class `not reviewed`.

## Disputed measurements

A disputed measurement can appear in a scorecard for information only. For each flag,
every row in the disagreement loses the right to judge until the wrong side is identified.
Once the dispute is settled, only the rows identified as wrong lose that right for that
flag. Other rows from the same primary source with the same comparison key lose it too. This
includes different fits to the same data when the fit description is the only difference.

Flags classified as sign conventions, reused measurements (`not independent`), or check
artifacts leave judging unchanged. So do differences of less than five combined standard
uncertainties between copies of the same measurement. The check still lists these flags.

To settle a dispute, add the wrong row ID and a reason to
[`settled_disagreements.json`](settled_disagreements.json). Each ID there must appear in a
flag. Run `make ground-truth-consistency` to update
[`known_disagreements.json`](known_disagreements.json), then regenerate the mappings and
update any affected handwritten mappings. The frozen database files stay as they were.

## The database is frozen

`MANIFEST.json` holds the freeze date and the SHA-256 of every element file. `validate.py` fails
when a file differs from its frozen copy.

- A row is never changed or removed because a calculation disagrees with it.
- A row is corrected only when it misquotes its source. Write the correction in `ERRATA.md` with
  the date, the row id, the old and the new entry and the sentence of the source that proves it.
  Then run `python3 benchmarks/ground_truth/validate.py --freeze YYYY-MM-DD`.
- New rows and new elements go through double entry, get a dated line in `ERRATA.md`, and a new
  freeze.

## Contents (frozen 9 December 2026)

5918 rows from 317 source documents. 4834 rows can judge. Ions have their own files,
named with a trailing `+`.

| Element | Rows | Sources | Measured | Derived | Theory | Defined | Can judge | Largest groups |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Ba+ | 154 | 16 | 94 | 56 | 4 | 0 | 120 | hyperfine constants 32, lifetimes 23, branching ratios 21, reduced E1 matrix elements 17 |
| Ba | 169 | 8 | 152 | 13 | 4 | 0 | 90 | level energies 65, isotope shifts 47, decay rates 30, lifetimes 9 |
| Be+ | 41 | 4 | 22 | 19 | 0 | 0 | 38 | transition frequencies 20, hyperfine constants 10, isotope shifts 8, g factors 1 |
| Ca+ | 168 | 26 | 111 | 57 | 0 | 0 | 159 | level energies 36, transition frequencies 21, hyperfine constants 19, isotope shifts 14 |
| Ca | 146 | 19 | 90 | 55 | 1 | 0 | 83 | level energies 35, quantum defects 23, lifetimes 17, isotope shifts 15 |
| Cs | 670 | 30 | 561 | 107 | 1 | 1 | 581 | transition frequencies 191, hyperfine constants 170, quantum defects 84, lifetimes 64 |
| Fr | 246 | 14 | 231 | 15 | 0 | 0 | 242 | hyperfine constants 106, level energies 79, isotope shifts 20, lifetimes 14 |
| H | 48 | 12 | 38 | 8 | 2 | 0 | 41 | transition frequencies 30, hyperfine splittings 7, isotope shifts 1 |
| K | 342 | 16 | 307 | 31 | 4 | 0 | 322 | hyperfine constants 110, level energies 94, transition frequencies 46, quantum defects 26 |
| Li | 246 | 16 | 194 | 52 | 0 | 0 | 243 | hyperfine constants 94, transition frequencies 60, isotope shifts 16, lifetimes 12 |
| Mg+ | 41 | 5 | 25 | 16 | 0 | 0 | 35 | transition frequencies 24, lifetimes 4, linewidth 3, isotope shifts 3 |
| Mg | 156 | 11 | 137 | 16 | 3 | 0 | 83 | level energies 56, isotope shifts 25, lifetimes 25, transition frequencies 16 |
| Na | 343 | 11 | 237 | 105 | 1 | 0 | 273 | level energies 99, hyperfine constants 72, transition frequencies 41, quantum defects 30 |
| Rb | 795 | 46 | 590 | 192 | 13 | 0 | 702 | hyperfine constants 272, transition frequencies 191, lifetimes 97, quantum defects 61 |
| Sr+ | 127 | 13 | 90 | 37 | 0 | 0 | 120 | transition frequencies 40, isotope shifts 34, branching ratios 13, hyperfine constants 13 |
| Sr | 919 | 36 | 530 | 343 | 42 | 4 | 649 | level energies 233, quantum defects 93, transition frequencies 89, decay rates 71 |
| Yb+ | 102 | 11 | 88 | 14 | 0 | 0 | 99 | transition frequencies 43, hyperfine splittings 14, isotope shifts 14, lifetimes 7 |
| Yb | 1205 | 37 | 1054 | 121 | 30 | 0 | 954 | transition frequencies 293, level energies 181, Stark polarizabilities 172, g factors 155 |

Known gaps. No open source gave a measured C6, C3 or blockade shift for Cs, a measured Rydberg
Stark polarizability or tweezer C6 for Sr, any Rydberg data for 173Yb, Rydberg lifetimes or
interaction coefficients for Ca, Mg, Ba, Li or Na, or Rydberg levels of Sr+. Numbers from
paywalled papers are entered as quoted by a paper we could read, with `origin` naming the
original. `left_out.json` lists the numbers that were read and then left out, with the reason.

## Scoring fugu

The live test runs the CLI commands in each `<El>.fugu.json` and compares their outputs with
`<El>.json`. It reports any element that has a database but has no mapping file.

A reference can judge when it is measured or derived without theory input, has a positive
uncertainty, and is absent from `cannot_judge` in `known_disagreements.json`.
Rows with zero or missing reference uncertainty and mappings with `judge: false` are informational.
The test scores a judged value by its distance to the measurement,
`r = |calc - ref| / s_ref`, in units of the reference uncertainty.
A judged row passes at `r <= 3`, fails above 3, and has status `no_answer` if fugu gives no value.
The calculated uncertainty and signed pull remain in the snapshot as information.

Regenerate mappings for one element with `python3 tools/ground_truth_map.py EL`.
The `generated` flag identifies entries the generator can replace.
For optical frequency references, the generator can convert a vacuum wavelength by
`scale / wavelength - offset`, with `scale` based on the speed of light and `offset`
from the reference's printed unit. The uncertainty uses the derivative of that conversion.

A mapping can use `cmds` and `expr` in place of the fixed calculation fields.

```json
{
  "cmds": {"a": "lifetime 40Ca+ 4P1/2 --temp 0"},
  "expr": "a.top_channels[final_state=4S1/2].rate_s_inv / a.rate_radiative_s_inv"
}
```

Each alias names a command whose arguments are separated by whitespace. Repeated references to
an alias reuse the same JSON output. An expression gives `calc` and leaves `s_calc` null.
Operands are decimal numbers (including scientific notation), named constants, or paths of
the form `alias.path`. Paths use dot-separated keys or array indices. A segment can select a
unique element with `[key=value]`, or with multiple conditions joined by `&`.
An empty or ambiguous selection, division by zero, or a failed command gives no value and
the scorecard records the reason.

Unary minus binds first, then multiplication and division, then addition and subtraction.
Binary operators of equal precedence associate left to right. Parentheses set the order
explicitly, and `abs(...)` returns an absolute value.

| Operation | Example |
| --- | --- |
| Addition | `a.first + a.second` |
| Subtraction | `a.total - a.partial` |
| Multiplication | `100 * a.fraction` |
| Division | `a.rate / b.total` |
| Unary minus | `-a.c6_ghz_um6` |
| Grouping | `(a.first + a.second) / a.total` |
| Absolute value | `abs(a.c6_ghz_um6)` |

The named constants use [CODATA 2022](https://physics.nist.gov/cuu/pdf/RevModPhys.97.025002.pdf).

| Constant | Value |
| --- | --- |
| `c_m_s` | `299792458` m/s |
| `h_j_s` | `6.62607015e-34` J s |
| `hartree_j` | `4.3597447222060e-18` J |
| `bohr_m` | `5.29177210544e-11` m |

The generator stores unit factors from the printed source units to the CLI output units.
For example, the C6 factor for atomic units is `(E_h / h) / 1e9 * (a0 / 1e-6)^6` in
GHz um^6. Its proposal divides the output by that factor so the score uses the printed
reference units. Sign, geometry and the normalization of a branching ratio still require
source review.

A species label without a mass number can use the isotope with the highest natural abundance among
the matching catalog entries. This requires a natural-abundance fraction for each candidate
and a unique positive maximum. Frequency, energy and wavelength rows need an isotope-shift
model. Quantum-defect rows need isotope-specific defects.

The optional `unreviewed` object maps each pending row ID to a reason. The generator can refresh a
reason stored as a plain string. Store a source-reviewed reason as `{"reason": "..."}` to carry
the decision through regeneration, including for an informational row. The scorecard counts
these rows as not yet mapped. A `not_available` key can name a quantity or a row ID.
Use a row ID when another row for the same quantity can be mapped. The scorecard lists the
reason for each unavailable row. A row in `unreviewed` must be outside the mappings, `skip`
and all `not_available` entries. These four entries account for all rows that can judge,
with the existing exemption for quantities starting with `other:`.

`open_failures.json` records the current judged `fail` and `no_answer` IDs for each element.
Each `fail` entry maps a row ID to its ratcheted error bound (`max_rel_err` for non-zero
references or `max_abs_err` for zero references) and `expected_sign` (`-1`, `0`, or `1`).
The test fails if the failing or `no_answer` ID sets change, if a failing row's sign flips,
or if its error regresses by more than 10% above the recorded bound. When a fix makes a row
pass, remove its ID by hand. Also remove IDs whose scores become informational. Add an ID
only with a reviewer's agreement.

Four `23Na` bracketed `Sansonetti 2008` `nD` bounds (`11d2d3_2`, `11d2d5_2`, `12d2d3_2`,
`12d2d5_2`) were raised by 5.3–8.4× when replacing the truncated `Lorenzen & Niemax 1983`
coefficients with the published `Ciocca et al., Phys. Rev. A 45, 4720 (1992)` Ritz series.
The primary microwave measurements of `Dyubko et al., Phys. Rev. A 52, 514 (1995)` confirm
`δ₂ ≈ −0.0422` in agreement with `Ciocca 1992` and all measured `3D–10D` rows, whereas the
bracketed `11D–19D` entries in `Sansonetti 2008` Table 2 match a flat `δ₂ = 0`. The frozen
`Na.json` reference is kept unchanged.

Two `Yb+` `no_answer` rows moved into `fail` once `Commands::Lifetime` gained a scoped
`IsotopeShiftData::derive_atom` fallback (without altering `load_species` or transition
isotope-shift provenance): `yb174+.branching_ratio.2p1_2-2d3_2.olmschenk2007` (`9.74%`
residual, `r = 3.25`, open-`4f` mixing) and
`yb172+.branching_ratio.2d5_2-2s1_2.taylor1997.via_tan2021` (`99.95%` vs `17(4)%`,
`r = 20.7`, omitted `4f^13 6s^2 2F7/2` decay branch). One `Yb` row
(`yb172.transition_frequency.6s2_1s0-6s6p_3p0.ono2022`, `r = 3330.7`) entered `fail` after
regenerating `Yb.fugu.json` added the same-paper `--holdout` on
`yb172-174.isotope_shift.6s2_1s0-6s6p_3p0.ono2022`.

Kuroda et al. (2025) report mixed odd-parity `171Yb` levels in Tables S33 and S35.
The mapper selects the nearest unambiguous root at the reported upper-threshold
effective quantum number and fixed F, allowing both P and F orbital character.
It uses the measured g-factor only for scoring. The signed `174Yb` G4 labels in
Table S28 select the two jj-coupled branches. Together these tables add 56 judged
g-factors. The three new misses are the `171Yb` levels at ν = 40.5956832 (F = 3/2),
41.6750499 and 74.0757528 (both F = 5/2). The corresponding spectroscopy rows
from the model's fit tables remain informational.

The catalog energy build records its inputs in `atoms/sources/energy_provenance.json`.
The mapper scores each cited input, explicitly identified quotations of
ported or base catalog anchor measurements, and derived two-level intervals whose two catalog anchor
endpoints both come from the row's paper as `catalog_input` for information only.
This includes unit conversions of a catalog frequency in the same table for the
same isotope and states. Independent measurements in one paper remain eligible.
For example, the `88Sr+` clock anchor uses the TAI measurement in Lindvall et al.
(2025), Table IV. The comparison against a Cs fountain in Table III is separate.
The mapper also excludes level and frequency rows of
the same paper, isotope, and series when catalog coefficient provenance names
that paper or the MQDT fit-source table identifies the rows. Porting an ionization
energy gives no series-level exclusion. Handwritten mappings recover their original
classification and judging fields when a port is reverted.
Paper matching uses the source identifier without its version suffix, or the primary
citation for a quoted measurement.

For catalog ports, the regression gate uses independent database rows and tests
with stated measurement tolerances. A test that pins a previous fugu residual
can refresh the pin when the absolute residual stays the same or decreases.
Keep the existing tolerance width and record both residuals in the port report.

`make ground-truth` validates the frozen database and regenerates `<El>.scorecard.md` and
`<El>.scores.json` in this directory for each scored element. It also writes [SUMMARY.md](SUMMARY.md)
with one table across all elements and one per element. The measured count includes database
rows of kind `measured` with a stated uncertainty. The mapped count includes separate scores
for each mapping of the same measurement. The share within 3 uses judged answers, excluding
rows with no answer. `make check` checks the summary against the database and snapshots.

The scorecards, summary and comparison report show median miss for judged answers. Relative
miss is `|calc - ref| / |ref|` and excludes zero references. The bands are
`[0, 1e-6)`, `[1e-6, 1e-4)`, `[1e-4, 1e-2)`, `[1e-2, 1e-1]` and `(1e-1, ∞)`.
The [quantity policy](../../tools/ground_truth_miss.json) lists the quantities reported as
absolute miss. Their medians are grouped by the reference's printed unit.

Each snapshot contains an `element` and a `scores` array sorted by mapping ID. Each score
records `id`, `row`, `class`,
`basis`, `quantity`, `unit`, `judge`, `status`, `reference`, `s_ref`, `calc`, `s_calc`,
`pull`, `absolute_miss` in the reference unit, and `r`.
The snapshot writes `calc` and `reference` as the shortest decimals that round-trip to
their original binary64 values. The remaining numeric fields round to six significant
digits after scoring. Missing values are `null`.

`make ground-truth-canary` runs a 12-row live cross-species canary (`K`, `Rb`, `Sr`, `Yb`, `Ca+`, `H`)
against the committed `<El>.scores.json` snapshots without scoring the full database.

`make ground-truth-report` writes fresh outputs to `target/ground-truth-new`. After the live
test passes, it compares the fresh snapshots with the baseline and prints a Markdown report.
The comparison exits with status 1 if it finds a regression, including a disappeared mapping.

Run `make ground-truth-report` after each major change. Run `make ground-truth` only to accept the new numbers as the baseline.

## Comparison targets

Run `make compare-ground-truth` to generate `<El>.compare.json` for every mapped element.
It shares the `target/baselines-venv` environment and pins used by `make compare-baselines`
(ARC 3.10.2 and PairInteraction 2.7.0). Installing the packages and fetching any missing
PairInteraction data require network access. To use only the tables already on disk, run
`target/baselines-venv/bin/python tools/compare_ground_truth.py --offline` after building fugu.

The two scorecard columns show the tool value minus the measurement, divided by the
reference uncertainty and rounded to two decimal places. ARC covers ¹H, ⁶Li, ⁷Li, ²³Na, ³⁹K, ⁴⁰K, ⁴¹K,
⁸⁵Rb, ⁸⁷Rb, ¹³³Cs, ⁴⁰Ca, ⁸⁸Sr and ¹⁷⁴Yb. PairInteraction covers ¹H, ⁷Li, ²³Na, ³⁹K, ¹³³Cs,
⁸⁸Sr, ⁸⁸Sr⁺, ¹⁷¹Yb, ¹⁷³Yb and ¹⁷⁴Yb where the table and state are available. Its Rb
table is used where the isotope shift is small compared with the reference uncertainty.
Neither column judges fugu.

Each file records the run date, Python and tool versions, the comparison protocol, and
one cell per mapping ID and tool. A cell carries the value in the reference row's unit
and the method or basis used. A value taken from a tool's stored measurements has
basis `table lookup`. When the tool lacks the matching isotope, state or observable
convention, the value is null and the cell gives the reason. A value with a known
limitation can carry a note, which the scorecard shows as a footnote.

A null value, mismatched unit or missing reference uncertainty shows `n/a`. A missing
comparison file leaves the columns blank. Status, `open_failures.json`,
and the score snapshots depend solely on the frozen references and fugu outputs.
