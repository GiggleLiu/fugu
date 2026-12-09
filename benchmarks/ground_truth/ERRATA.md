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
