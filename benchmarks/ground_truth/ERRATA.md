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

## 2026-12-09, correction after the second freeze

- `sr88+.decay_rate.5p_2p3_2-5s_2s1_2.zhang2016` in `Sr+.json`. `unit` was `x10^6 s^-1`. It is now
  `x10^8 s^-1`. The source (Zhang et al., arXiv:1605.04210v1, p. 5) prints `1.425(15) x 10^8 s^-1`
  and the row's own `printed` field said so. The first reader took the unit from the neighbouring
  row and the second reading compared digits only. `value`, `sigma` and `printed` did not change.
  `validate.py` now fails when the power of ten in `unit` differs from the one in `printed`. That
  check passes on all other 277 rows that print a power of ten.

## 2026-12-09, disputed measurements

The pair check now sets aside quantum-defect fit coefficients. This removes the Fr delta4
and Cs delta0 flags. The check lists 117 pair flags and 10 Ritz closure flags, including
17 small differences between secondary copies. Flag counts by review class are
94 literature, 14 not independent, 11 undetermined, 4 sign convention, 2 source internal, 1 secondary typo, 1 database label, 0 check artifact, 0 not reviewed.

83 rows lost the right to judge. The list contains 23 rows identified
in settled disputes, 53 rows in unresolved disputes and 7 more
rows from the same primary source with the same comparison key. The frozen database files
and their checksums are unchanged.

### Settled rows

- `ca40+.transition_frequency.4s_2s1_2-3d_2d5_2.chwalla2009`. Contradicted by independent measurements that agree with one another: Huang 2016, Huang 2020, Guevara-Bertsch 2026 and Sokolik 2026 all give ...400 to ...402 Hz.
- `ca40+.transition_frequency.4s_2s1_2-3d_2d5_2.huang2012_june2011`. Contradicted by Guevara-Bertsch 2026 and replaced by the same group's later measurements, Huang 2016 and Huang 2020, which agree with Guevara-Bertsch and Sokolik 2026.
- `cs133.hyperfine_constant.6p_2p1_2.a.das2006b`. Contradicted by independent measurements that agree with one another: Gerginov 2006 and Truong 2015.
- `cs133.hyperfine_constant.9s_2s1_2.a.aao2022_rec9s`. The source contradicts itself. Allegrini 2022 Table VII prints 110.999(3) in the Recommended row and says in the text that the recommended value is the Morgenweg 2014 measurement, which the same table prints as 109.999(3).
- `k39.hyperfine_constant.4p1_2_a.banerjee2004`. Contradicted by independent measurements that agree with one another: Papuga 2014 and Falke 2006 (through Tiecke) give 27.8 MHz, and the weighted average of the Allegrini 2022 review, 27.793(71), leaves this value out.
- `k39.hyperfine_constant.4p1_2_a.das2008`. Contradicted by independent measurements that agree with one another: Papuga 2014 and Falke 2006 (through Tiecke) give 27.8 MHz, and the weighted average of the Allegrini 2022 review, 27.793(71), leaves this value out.
- `k39.hyperfine_constant.4s1_2_a.papuga2014`. Contradicted by independent measurements that agree with one another: six sources give 230.86 to 231.1 MHz. The review table prints 213.0(3), the digits of Touchard's 231.0(3) with two transposed. The primary paper is not in the source set.
- `k39.hyperfine_splitting.4s1_2.arias2019`. Contradicted by independent measurements that agree with one another: Chan 1970 and Beckmann 1974 give 461.719 720 MHz. Twice the A constant of the same paper (230.859858) is 461.719 716 MHz, so the printed 461.719 748 0 also disagrees with its own source.
- `li6.fine_structure_interval.2p.walls2003.via_brown2013`. Contradicted by independent measurements that agree with one another: Brown 2013, Das 2007, Li 2020, Noble 2006 and Sansonetti 2011.
- `li7.fine_structure_interval.2p.das2007.via_brown2013`. Contradicted by independent measurements that agree with one another: Brown 2013, Noble 2006, Orth 1975 and Sansonetti 2011.
- `li7.fine_structure_interval.2p.walls2003.via_brown2013`. Contradicted by independent measurements that agree with one another: Brown 2013, Noble 2006, Orth 1975 and Sansonetti 2011.
- `li7.hyperfine_constant.2p1_2.a.das2008.via_allegrini2022`. Contradicted by independent measurements that agree with one another: Huang 2013, Noble 2006 and Sansonetti 2011.
- `li7.hyperfine_constant.3s1_2.a.stevens1995.via_allegrini2022`. Contradicted by independent measurements that agree with one another: Bushaw 2003, Ewald 2004, Lien 2011 and Noertershaeuser 2011.
- `li7.hyperfine_splitting.3s1_2.stevens1995.via_kumar2017`. Contradicted by independent measurements that agree with one another: Bushaw 2003 and Kumar 2017.
- `li7.isotope_shift.2s1_2-2p3_2.das2007.via_brown2013`. Contradicted by independent measurements that agree with one another: Brown 2013, Noble 2006 and Sansonetti 2011.
- `li7.isotope_shift.2s1_2-2p3_2.walls2003.via_brown2013`. Contradicted by Sansonetti 2011, which agrees with Brown 2013 and Noble 2006. The only value it agrees with is Das 2007, itself contradicted by three sources. The fine-structure intervals of the same measurement series are contradicted by four sources in 7Li and five in 6Li.
- `rb85.hyperfine_constant.6p3_2.allegrini-zhang17-b`. Contradicted by independent measurements that agree with one another: Aivazyan 1977 and Glaser 2019 give 8.19 and 8.11 MHz.
- `rb85.hyperfine_constant.7s1_2.allegrini-krishna05-a`. Contradicted by independent measurements that agree with one another: Barmes 2013, Chui 2005, Morgenweg 2014, Snadden 1996 and Morzynski 2013.
- `rb87.hyperfine_constant.7s1_2.allegrini-krishna05-a`. Contradicted by independent measurements that agree with one another: Barmes 2013, Chui 2005, Marian 2005, Morgenweg 2014 and Morzynski 2013.
- `sr88+.transition_frequency.5s_2s1_2-4d_2d5_2.barwood2014`. Contradicted by independent measurements that agree with one another: Lindvall 2025 and Steinel 2023.
- `sr88.transition_frequency.5s5p_3p2-5s6s_3s1`. Fails Ritz closure by 2.765 GHz against three frequencies of the same source. The 3P0 to 3S1 leg is confirmed independently by Sansonetti and Nave Table 1 (441 332 751 300 kHz), and the two clock-state legs are frequency-comb values.
- `yb171.hyperfine_constant.6s6p_1p1.a.das2005.kleinert2016`. Contradicted by independent measurements that agree with one another: Budick 1969 and Kleinert 2016.
- `yb174.transition_frequency.6s2_1s0-6s6p_1p1.das2005.kleinert2016`. Contradicted by independent measurements that agree with one another: Kleinert 2016 and Nizamani 2010 both lie about 550 to 660 MHz above it.

### Rows in unresolved disputes

- `ba138+.reduced_e1.5d_5_2-6p_3_2.dutta2016`
- `ba138+.reduced_e1.5d_5_2-6p_3_2.zhang2020`
- `ca40+.ionization_energy.all.andrijauskas2021`
- `ca40+.ionization_energy.mokhberi2019`
- `ca40+.ionization_energy.nist.andrijauskas2021`
- `cs133.hyperfine_constant.6d_2d3_2.b.chen2018`
- `cs133.hyperfine_constant.6d_2d3_2.b.cheng2017`
- `cs133.hyperfine_constant.6p_2p3_2.a.das2005`
- `cs133.hyperfine_constant.6p_2p3_2.a.gerginov2003`
- `cs133.hyperfine_constant.6p_2p3_2.b.das2005`
- `cs133.hyperfine_constant.6p_2p3_2.b.gerginov2003`
- `cs133.hyperfine_constant.9s_2s1_2.a.jin2013`
- `cs133.hyperfine_constant.9s_2s1_2.a.morgenweg2014`
- `cs133.polarizability.7s_2s1_2.bennett1999_quirk`
- `cs133.polarizability.7s_2s1_2.watts2769_quirk`
- `cs133.stark_polarizability.6s_2s1_2-7s_2s1_2.bennett1999_quirk`
- `cs133.stark_polarizability.6s_2s1_2-7s_2s1_2.watts2769_quirk`
- `li6.transition_frequency.2s1_2-2p1_2.cog.li2020`
- `li6.transition_frequency.2s1_2-2p1_2.sansonetti2011.via_nasiri2023`
- `li7.isotope_shift.2s1_2-3s1_2.bushaw2003.via_noertershaeuser2011`
- `li7.isotope_shift.2s1_2-3s1_2.noertershaeuser2011`
- `na23.hyperfine_constant.3p1_2.allegrini-griffith1977`
- `na23.hyperfine_constant.3p1_2.das2008`
- `rb85.hyperfine_constant.4d5_2.allegrini-sinclair94-b`
- `rb85.hyperfine_constant.4d5_2.allegrini-wang14b-b`
- `rb85.hyperfine_constant.5p1_2.allegrini-banerjee04-a`
- `rb85.hyperfine_constant.5p1_2.allegrini-barwood91-a`
- `rb85.hyperfine_constant.5p1_2.allegrini-das06a-a`
- `rb85.hyperfine_constant.5p1_2.allegrini-maric08-a`
- `rb85.hyperfine_constant.5p3_2.allegrini-banerjee03-b`
- `rb85.hyperfine_constant.5p3_2.allegrini-barwood91-b`
- `rb85.hyperfine_constant.5p3_2.allegrini-das08-b`
- `rb85.hyperfine_constant.5p3_2.allegrini-rapol03-b`
- `rb87.hyperfine_constant.4d5_2.allegrini-leemoon15-b`
- `rb87.hyperfine_constant.4d5_2.allegrini-wang14b-b`
- `rb87.hyperfine_constant.5p1_2.allegrini-banerjee04-a`
- `rb87.hyperfine_constant.5p1_2.allegrini-barwood91-a`
- `rb87.hyperfine_constant.5p1_2.allegrini-das06a-a`
- `rb87.hyperfine_constant.5p1_2.allegrini-maric08-a`
- `rb87.hyperfine_constant.5p1_2.allegrini-neuzner15-a`
- `rb87.hyperfine_constant.7p1_2.allegrini-feiertag73-a`
- `rb87.hyperfine_constant.7p2p1_2.safronova2011`
- `yb168.isotope_shift.6s2_1s0-6s6p_1p1.das2005.kleinert2016`
- `yb168.isotope_shift.6s2_1s0-6s6p_1p1.kleinert2016`
- `yb171f32.isotope_shift.6s2_1s0-6s6p_1p1.das2005.kleinert2016`
- `yb171f32.isotope_shift.6s2_1s0-6s6p_1p1.kleinert2016`
- `yb172.isotope_shift.6s2_1s0-6s6p_1p1.das2005.kleinert2016`
- `yb172.isotope_shift.6s2_1s0-6s6p_1p1.kleinert2016`
- `yb173f52.isotope_shift.6s2_1s0-6s6p_1p1.banerjee2003`
- `yb173f52.isotope_shift.6s2_1s0-6s6p_1p1.das2005.kleinert2016`
- `yb173f52.isotope_shift.6s2_1s0-6s6p_1p1.kleinert2016`
- `yb173f72.isotope_shift.6s2_1s0-6s6p_1p1.das2005.kleinert2016`
- `yb173f72.isotope_shift.6s2_1s0-6s6p_1p1.kleinert2016`

### Rows from the same primary source

- `ca40+.ionization_energy.d.andrijauskas2021` shares the comparison key of `ca40+.ionization_energy.all.andrijauskas2021`.
- `ca40+.ionization_energy.highs.andrijauskas2021` shares the comparison key of `ca40+.ionization_energy.all.andrijauskas2021`.
- `ca40+.ionization_energy.s.andrijauskas2021` shares the comparison key of `ca40+.ionization_energy.all.andrijauskas2021`.
- `ca40+.transition_frequency.4s_2s1_2-3d_2d5_2.huang2012_may2011` shares the comparison key of `ca40+.transition_frequency.4s_2s1_2-3d_2d5_2.huang2012_june2011`.
- `ca40+.transition_frequency.4s_2s1_2-3d_2d5_2.huang2012_mean` shares the comparison key of `ca40+.transition_frequency.4s_2s1_2-3d_2d5_2.huang2012_june2011`.
- `na23.hyperfine_constant.3p1_2.allegrini-das2008` shares the comparison key of `na23.hyperfine_constant.3p1_2.das2008`.
- `na23.hyperfine_constant.3p2p1_2.sansonetti2008` shares the comparison key of `na23.hyperfine_constant.3p1_2.allegrini-griffith1977`.
