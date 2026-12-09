# Errata and freeze log

Each entry gives the date, the row, the old and the new entry, and the evidence in the source.

## 2026-12-09, first freeze

Schema version 2. `Cs.json`, `Rb.json` and `Yb.json` added. `Sr.json` grows from 409 to 919 rows.
Every first-wave Sr row gains `theory_input`, `conditions` and `sigma_printed`. No `value`, `unit`
or `printed` of a first-wave row changed. Two first-wave rows were corrected.

- `sr88.lifetime.5s5p_3p2.table12`. `kind` was `measured`. It is now `derived` with
  `theory_input` true. The primary source (Yasuda and Katori, arXiv:physics/0310074, Eq. 3 and
  final paragraph) gives a zero-temperature value obtained with an LS-coupling factor and a
  blackbody model.
- `sr88.transition_frequency.5s4d_1d2-5s8p_1p1`. `sigma` was 4.0 MHz. It is now 25.32 MHz. The
  source prints `668917515.3 +- 4.0 +- 25 MHz`, two parts and no total, and the first part alone
  had been entered.

## 2026-12-09, second freeze

Fourteen element files added: `Ba+.json`, `Ba.json`, `Be+.json`, `Ca+.json`, `Ca.json`, `Fr.json`, `H.json`, `K.json`, `Li.json`, `Mg+.json`, `Mg.json`, `Na.json`, `Sr+.json`, `Yb+.json`. They hold 2329 rows, each read twice by
independent readers. No row of `Cs.json`, `Rb.json`, `Sr.json` or `Yb.json` changed, and their
checksums are the same as in the first freeze.

`validate.py` now reads ion file names with a trailing `+`, the prefixes `h x` and `2 pi x`, and a
magnitude printed between bars. `left_out.json` records 66 numbers that were read and left
out, each with its reason. The common reasons are a statistical uncertainty with no total, an
uncertainty quoted at 95 % confidence, a lower bound, and a number that its own source contradicts.
