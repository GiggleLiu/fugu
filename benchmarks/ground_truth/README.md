# Ground-truth database

Published numbers for atoms, one JSON file per element. `Sr.json` is the first. The files know
nothing about fugu, so any tool can read them. A later mapping file will tie row ids to fugu calls.

Run `python3 benchmarks/ground_truth/validate.py` to check every file. It needs only the standard
library.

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
  "kind": "measured",
  "convention": null,
  "source": {"citation": "...", "identifier": "arXiv:2507.10487v2", "locator": "Table 8, row 'Lifetime excited state'"},
  "origin": "[42] Heinz et al., Phys. Rev. Lett. 124, 203201 (2020)",
  "note": null
}
```

- `value`, `sigma`, `unit` hold the number as the source prints it. Nothing is converted. A printed
  power of ten stays in `unit`, for example `x10^3 s^-1`. `sigma` is one standard uncertainty, or
  null when the source gives none or gives unequal upper and lower bounds (then see `note`).
- `printed` is the same number as a string, read by a second person who did not see `value`.
- `kind` is `measured`, `derived` (computed in the source from measured values, fits included),
  `theory`, or `defined`.
- `convention` quotes the source's own definition where one is needed (matrix elements, linewidths,
  isotope-shift sign, polarizability units).
- `source.locator` is the table and row, or the section and sentence, where the number stands.
- `origin` names the original work when the source quotes someone else.

## Rules

1. Every number is read from the source text. Nothing is entered from memory.
2. Double entry. Two readers read each number from the source independently. `validate.py` fails if
   `value` or `sigma` disagrees with `printed`.
3. Store what the source prints. Unit and convention changes belong to the code that uses a row.
4. When two sources disagree, both rows stay. Nobody picks a winner here.
5. A row is never changed or removed because a calculation disagrees with it. Fix a row only when it
   misquotes its source.
6. When the two readers disagree on `kind`, the more cautious label is kept (theory over derived
   over measured) and `note` says so.

## Before you use a row as a judge

- Only `measured` rows, and `derived` rows whose inputs are all measured, can decide whether a
  calculation is right. Some `derived` rows mix in theory. Example: the 5s5p 3P_J to 5s6s 3S1 matrix
  elements in `Sr.json` combine a measured lifetime with calculated branching ratios. Read `note`
  and `origin` first.
- A row gives the isotope it was measured in. The 5s4d 3D1 lifetime of 2.18(1) µs is an 87Sr row.
- Isotope-shift sign conventions differ between papers. Each row states its own.

## What Sr.json holds (9 December 2026)

409 rows from 25 sources: the 88Sr reference-data compilation (arXiv:2507.10487v2, 225 rows) and 24
original papers (184 rows). 143 measured, 225 derived, 37 theory, 4 defined.

Not yet covered, because no open source gave a table: a measured ground-state static
polarizability, measured Rydberg Stark polarizabilities, measured Rydberg C6. Numbers from paywalled
papers (Husain and Roberts 1988, Kunze 1993, Hunter 1986, Miller 1992, Bushaw 1993 and 2000, and
others) are entered as quoted by a paper we could read, with `origin` naming the original.

## Scoring fugu

The live test runs the CLI commands in `Sr.fugu.json` and compares their outputs to `Sr.json`.

```text
calc   = scale * fugu value (after subtraction, division, or absolute value)
s_calc = |scale| * fugu sigma (0 when the error bar is absent)
pull   = (calc - ref) / sqrt(s_calc^2 + s_ref^2). Pass when |pull| <= 3.0.
```

`open_failures.json` records the current judged `fail` and `no_answer` IDs. The test requires both
lists to match the live results. When a fix makes a row pass, remove its ID by hand. Add an ID only
with a reviewer's agreement.

Run `make ground-truth` to validate the database and regenerate `Sr.scorecard.md`.
