177 judged: 127 pass, 50 fail, 0 no answer. 8 shown for information. 88 not yet mapped.

Median miss is the absolute error divided by the reference magnitude (rel) for judged answers with a nonzero reference. The five bands count relative misses. Quantities listed in [the miss policy](../../tools/ground_truth_miss.json) use the absolute error in one common unit (abs). Other units counts judged answers excluded from the absolute median because their units could not be converted.

## catalog_input

Shown for information because the catalog's series parameters were fitted to this paper's levels or this row is the source of a catalog number.

N = 0, median r = n/a, within 1: 0, within 3: 0, within 10: 0.

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| level_energy | rel n/a | 0 | 0 | 0 | 0 | 0 | — |
| transition_frequency | rel n/a | 0 | 0 | 0 | 0 | 0 | — |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| na23.level_energy.11s2s1_2.sansonetti2008 | 40271.396 cm^-1 | 0.00200000 | 40271.4 | -0.000400007 | 0.200004 | info | -33.79 | -0.03 |
| na23.level_energy.12s2s1_2.sansonetti2008 | 40482.236 cm^-1 | 0.00200000 | 40482.2 | -0.000208998 | 0.104499 | info | -34.01 | -0.00 |
| na23.transition_frequency.3s1_2-3p1_2.mashburn2026 | 508333.152 GHz | 0.0250000 | 508333 | 5.82077e-11 | 2.32831e-9 | info | -59.08 | 1.75 |
| na23.transition_frequency.3s1_2-3p3_2.mashburn2026 | 508848.718 GHz | 0.0160000 | 508849 | 0.00000 | 0.00000 | info | -67.69 | -0.06 |

## differential_polarizability

N = 2, median r = 4.83676, within 1: 0, within 3: 0, within 10: 2.

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| polarizability | rel 0.0119238 | 0 | 0 | 1 | 1 | 0 | — |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| na23.polarizability.3s1_2-3p1_2.steck | 0.04927 Hz/(V/cm)^2 | 0.000150000 | 0.0488147 | -0.000455268 | 3.03512 | fail |  |  |
| na23.polarizability.3s1_2-3p3_2.steck | 0.04999 Hz/(V/cm)^2 | 0.000110000 | 0.0492598 | -0.000730224 | 6.63840 | fail |  |  |

## fine_structure_interval

N = 17, median r = 0.409752, within 1: 12 (70.6%), within 3: 17 (100.0%), within 10: 17 (100.0%).

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| other:fine_structure_interval | abs 1.70564 MHz | — | — | — | — | — | 0 |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| na23.other-fine_structure_interval.16p1_2-16p3_2.fabre-gallagher1977 | 1548.7 MHz | 2.00000 | 1544.04 | -4.65601 | 2.32800 | pass |  |  |
| na23.other-fine_structure_interval.17p1_2-17p3_2.fabre-gallagher1977 | 1279.2 MHz | 2.50000 | 1275.01 | -4.19349 | 1.67740 | pass |  |  |
| na23.other-fine_structure_interval.18p1_2-18p3_2.fabre-gallagher1977 | 1068.4 MHz | 1.50000 | 1064.99 | -3.40530 | 2.27020 | pass |  |  |
| na23.other-fine_structure_interval.19p1_2-19p3_2.fabre-gallagher1977 | 902.9 MHz | 1.50000 | 898.673 | -4.22660 | 2.81774 | pass |  |  |
| na23.other-fine_structure_interval.23p1_2-23p3_2.fabre1980-22d-23p | 487.4 MHz | 5.10000 | 494.720 | 7.31998 | 1.43529 | pass |  |  |
| na23.other-fine_structure_interval.23p1_2-23p3_2.fabre1980-23s-23p | 494.63 MHz | 1.20000 | 494.720 | 0.0899786 | 0.0749822 | pass |  |  |
| na23.other-fine_structure_interval.24p1_2-24p3_2.fabre1980-24s-24p | 433.2 MHz | 0.800000 | 433.381 | 0.180995 | 0.226243 | pass |  |  |
| na23.other-fine_structure_interval.25p1_2-25p3_2.fabre1980-24d-25p | 384.48 MHz | 6.60000 | 381.776 | -2.70436 | 0.409752 | pass |  |  |
| na23.other-fine_structure_interval.25p1_2-25p3_2.fabre1980-25s-25p | 380.07 MHz | 1.90000 | 381.776 | 1.70564 | 0.897703 | pass |  |  |
| na23.other-fine_structure_interval.27p1_2-27p3_2.fabre1980-26d-27p | 300.45 MHz | 5.40000 | 300.750 | 0.299565 | 0.0554749 | pass |  |  |
| na23.other-fine_structure_interval.28p1_2-28p3_2.fabre1980-27d-28p | 265.91 MHz | 4.10000 | 268.742 | 2.83201 | 0.690734 | pass |  |  |
| na23.other-fine_structure_interval.32p1_2-32p3_2.fabre1980-32s-32p | 175.8 MHz | 8.00000 | 177.970 | 2.16967 | 0.271208 | pass |  |  |
| na23.other-fine_structure_interval.33p1_2-33p3_2.fabre1980-33s-33p | 161.5 MHz | 1.00000 | 161.879 | 0.379297 | 0.379297 | pass |  |  |
| na23.other-fine_structure_interval.34p1_2-34p3_2.fabre1980-34s-34p | 147.4 MHz | 2.50000 | 147.671 | 0.271379 | 0.108552 | pass |  |  |
| na23.other-fine_structure_interval.35p1_2-35p3_2.fabre1980-34s-35p | 134.67 MHz | 0.600000 | 135.079 | 0.408506 | 0.680844 | pass |  |  |
| na23.other-fine_structure_interval.36p1_2-36p3_2.fabre1980-35s-36p | 124.2 MHz | 1.00000 | 123.878 | -0.322414 | 0.322414 | pass |  |  |
| na23.other-fine_structure_interval.36p1_2-36p3_2.fabre1980-36s-36p | 123.8 MHz | 1.30000 | 123.878 | 0.0775859 | 0.0596815 | pass |  |  |

## hyperfine_constant

N = 68, median r = 0.998633, within 1: 34 (50.0%), within 3: 52 (76.5%), within 10: 59 (86.8%).

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| hyperfine_constant | rel 0.00892071 | 0 | 0 | 42 | 22 | 4 | — |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| na23.hyperfine_constant.3d3_2.allegrini-burghardt1988 | 0.527 MHz | 0.0250000 | 0.533870 | 0.00687012 | 0.274805 | pass |  |  |
| na23.hyperfine_constant.3d5_2.allegrini-burghardt1988 | 0.1085 MHz | 0.00240000 | 0.115552 | 0.00705199 | 2.93833 | pass |  |  |
| na23.hyperfine_constant.3p1_2.allegrini-carlsson1992 | 94.42 MHz | 0.190000 | 93.5084 | -0.911599 | 4.79789 | fail |  |  |
| na23.hyperfine_constant.3p1_2.allegrini-das2008 | 94.349 MHz | 0.00700000 | 93.5084 | -0.840599 | 120.086 | info |  |  |
| na23.hyperfine_constant.3p1_2.allegrini-griffith1977 | 94.47 MHz | 0.0100000 | 93.5084 | -0.961599 | 96.1599 | info |  |  |
| na23.hyperfine_constant.3p1_2.allegrini-pescht1977 | 94.25 MHz | 0.150000 | 93.5084 | -0.741599 | 4.94399 | fail |  |  |
| na23.hyperfine_constant.3p1_2.allegrini-scherf1996 | 94.7 MHz | 0.200000 | 93.5084 | -1.19160 | 5.95799 | fail |  |  |
| na23.hyperfine_constant.3p1_2.allegrini-umfer1992 | 94.05 MHz | 0.200000 | 93.5084 | -0.541599 | 2.70799 | pass |  |  |
| na23.hyperfine_constant.3p1_2.allegrini-vanwijngaarden1994 | 94.44 MHz | 0.130000 | 93.5084 | -0.931599 | 7.16614 | fail |  |  |
| na23.hyperfine_constant.3p1_2.allegrini-wa | 94.39 MHz | 0.0200000 | 93.5084 | -0.881599 | 44.0799 | fail |  |  |
| na23.hyperfine_constant.3p1_2.das2008 | 94.3485 MHz | 0.00500000 | 93.5084 | -0.840099 | 168.020 | info |  |  |
| na23.hyperfine_constant.3p1_2.steck | 94.44 MHz | 0.130000 | 93.5084 | -0.931599 | 7.16614 | fail |  |  |
| na23.hyperfine_constant.3p2p1_2.sansonetti2008 | 94.465 MHz | 0.0100000 | 93.5084 | -0.956599 | 95.6599 | info |  |  |
| na23.hyperfine_constant.3p3_2.allegrini-carlsson1989 | 18.69 MHz | 0.0600000 | 18.5756 | -0.114417 | 1.90695 | pass |  |  |
| na23.hyperfine_constant.3p3_2.allegrini-carlsson1989-b | 2.83 MHz | 0.100000 | 2.72605 | -0.103952 | 1.03952 | pass |  |  |
| na23.hyperfine_constant.3p3_2.allegrini-das2006 | 18.53 MHz | 0.00300000 | 18.5756 | 0.0455830 | 15.1943 | fail |  |  |
| na23.hyperfine_constant.3p3_2.allegrini-das2006-b | 2.721 MHz | 0.00800000 | 2.72605 | 0.00504768 | 0.630960 | pass |  |  |
| na23.hyperfine_constant.3p3_2.allegrini-gangrsky1998 | 18.572 MHz | 0.0240000 | 18.5756 | 0.00358295 | 0.149290 | pass |  |  |
| na23.hyperfine_constant.3p3_2.allegrini-gangrsky1998-b | 2.723 MHz | 0.0550000 | 2.72605 | 0.00304768 | 0.0554124 | pass |  |  |
| na23.hyperfine_constant.3p3_2.allegrini-krist1977 | 18.64 MHz | 0.0600000 | 18.5756 | -0.0644170 | 1.07362 | pass |  |  |
| na23.hyperfine_constant.3p3_2.allegrini-krist1977-b | 2.77 MHz | 0.0600000 | 2.72605 | -0.0439523 | 0.732539 | pass |  |  |
| na23.hyperfine_constant.3p3_2.allegrini-scherf1996 | 18.8 MHz | 0.100000 | 18.5756 | -0.224417 | 2.24417 | pass |  |  |
| na23.hyperfine_constant.3p3_2.allegrini-scherf1996-b | 2.7 MHz | 0.200000 | 2.72605 | 0.0260477 | 0.130238 | pass |  |  |
| na23.hyperfine_constant.3p3_2.allegrini-umfer1992 | 18.78 MHz | 0.0800000 | 18.5756 | -0.204417 | 2.55521 | pass |  |  |
| na23.hyperfine_constant.3p3_2.allegrini-umfer1992-b | 2.6 MHz | 0.410000 | 2.72605 | 0.126048 | 0.307433 | pass |  |  |
| na23.hyperfine_constant.3p3_2.allegrini-vanwijngaarden1994 | 18.62 MHz | 0.210000 | 18.5756 | -0.0444170 | 0.211510 | pass |  |  |
| na23.hyperfine_constant.3p3_2.allegrini-vanwijngaarden1994-b | 2.11 MHz | 0.520000 | 2.72605 | 0.616048 | 1.18471 | pass |  |  |
| na23.hyperfine_constant.3p3_2.allegrini-volz1996 | 18.79 MHz | 0.120000 | 18.5756 | -0.214417 | 1.78681 | pass |  |  |
| na23.hyperfine_constant.3p3_2.allegrini-volz1996-b | 2.75 MHz | 0.120000 | 2.72605 | -0.0239523 | 0.199603 | pass |  |  |
| na23.hyperfine_constant.3p3_2.allegrini-wa | 18.532 MHz | 0.00600000 | 18.5756 | 0.0435830 | 7.26383 | fail |  |  |
| na23.hyperfine_constant.3p3_2.allegrini-wa-b | 2.722 MHz | 0.00700000 | 2.72605 | 0.00404768 | 0.578240 | pass |  |  |
| na23.hyperfine_constant.3p3_2.allegrini-yei1993 | 18.534 MHz | 0.0150000 | 18.5756 | 0.0415830 | 2.77220 | pass |  |  |
| na23.hyperfine_constant.3p3_2.allegrini-yei1993-b | 2.724 MHz | 0.0300000 | 2.72605 | 0.00204768 | 0.0682561 | pass |  |  |
| na23.hyperfine_constant.3p3_2.das2008 | 18.53 MHz | 0.00300000 | 18.5756 | 0.0455830 | 15.1943 | fail |  |  |
| na23.hyperfine_constant.3p3_2.das2008-b | 2.721 MHz | 0.00800000 | 2.72605 | 0.00504768 | 0.630960 | pass |  |  |
| na23.hyperfine_constant.3p3_2.steck | 18.534 MHz | 0.0150000 | 18.5756 | 0.0415830 | 2.77220 | pass |  |  |
| na23.hyperfine_constant.3p3_2.steck-b | 2.724 MHz | 0.0300000 | 2.72605 | 0.00204768 | 0.0682561 | pass |  |  |
| na23.hyperfine_constant.3s1_2.allegrini-aiv1977 | 885.8130644 MHz | 5.00000e-7 | 877.911 | -7.90208 | 1.58042e7 | fail |  |  |
| na23.hyperfine_constant.3s1_2.allegrini-kasevich1989 | 885.813065 MHz | 1.00000e-6 | 877.911 | -7.90208 | 7.90208e6 | fail |  |  |
| na23.hyperfine_constant.3s1_2.allegrini-pescht1977 | 885.7 MHz | 0.250000 | 877.911 | -7.78901 | 31.1561 | fail |  |  |
| na23.hyperfine_constant.3s1_2.allegrini-rec | 885.8130644 MHz | 5.00000e-7 | 877.911 | -7.90208 | 1.58042e7 | fail |  |  |
| na23.hyperfine_constant.3s1_2.steck | 885.8130644 MHz | 5.00000e-7 | 877.911 | -7.90208 | 1.58042e7 | fail |  |  |
| na23.hyperfine_constant.4d3_2.allegrini-biraben1978 | 0.23 MHz | 0.120000 | 0.219944 | -0.0100556 | 0.0837969 | pass |  |  |
| na23.hyperfine_constant.4d3_2.allegrini-burghardt1978 | 0.215 MHz | 0.0150000 | 0.219944 | 0.00494437 | 0.329625 | pass |  |  |
| na23.hyperfine_constant.4d5_2.allegrini-burghardt1978 | 0.029 MHz | 0.00600000 | 0.0279580 | -0.00104195 | 0.173659 | pass |  |  |
| na23.hyperfine_constant.4p1_2.allegrini-bhattacharya2003 | 30.6 MHz | 0.100000 | 30.2906 | -0.309449 | 3.09449 | fail |  |  |
| na23.hyperfine_constant.4p1_2.allegrini-grundevik1978 | 30.4 MHz | 0.500000 | 30.2906 | -0.109449 | 0.218897 | pass |  |  |
| na23.hyperfine_constant.4p3_2.allegrini-aiv1977 | 6.022 MHz | 0.0610000 | 5.98206 | -0.0399443 | 0.654825 | pass |  |  |
| na23.hyperfine_constant.4p3_2.allegrini-aiv1977-b | 0.97 MHz | 0.0600000 | 0.856527 | -0.113473 | 1.89121 | pass |  |  |
| na23.hyperfine_constant.4s1_2.allegrini-arqueros1988 | 203.6 MHz | 0.200000 | 203.034 | -0.565763 | 2.82882 | pass |  |  |
| na23.hyperfine_constant.5p1_2.allegrini-grundevik1978 | 13.3 MHz | 0.200000 | 13.3516 | 0.0516451 | 0.258225 | pass |  |  |
| na23.hyperfine_constant.5p1_2.allegrini-zhu1993 | 13.4687 MHz | 0.00420000 | 13.3516 | -0.117055 | 27.8702 | fail |  |  |
| na23.hyperfine_constant.5p3_2.allegrini-grundevik1979 | 2.64 MHz | 0.0100000 | 2.63702 | -0.00298135 | 0.298135 | pass |  |  |
| na23.hyperfine_constant.5p3_2.allegrini-grundevik1979-b | 0.38 MHz | 0.0300000 | 0.373727 | -0.00627267 | 0.209089 | pass |  |  |
| na23.hyperfine_constant.5p3_2.allegrini-zhu1993 | 2.636 MHz | 0.00230000 | 2.63702 | 0.00101865 | 0.442891 | pass |  |  |
| na23.hyperfine_constant.5p3_2.allegrini-zhu1993-b | 0.3704 MHz | 0.00770000 | 0.373727 | 0.00332733 | 0.432120 | pass |  |  |
| na23.hyperfine_constant.5s1_2.allegrini-marcassa1998 | 77.2 MHz | 0.200000 | 77.2659 | 0.0659159 | 0.329579 | pass |  |  |
| na23.hyperfine_constant.5s1_2.allegrini-tsekeris1976 | 77.6 MHz | 0.200000 | 77.2659 | -0.334084 | 1.67042 | pass |  |  |
| na23.hyperfine_constant.5s1_2.allegrini-wa | 77.4 MHz | 0.140000 | 77.2659 | -0.134084 | 0.957744 | pass |  |  |
| na23.hyperfine_constant.6p3_2.allegrini-grundevik1979 | 1.39 MHz | 0.0100000 | 1.37343 | -0.0165729 | 1.65729 | pass |  |  |
| na23.hyperfine_constant.6p3_2.allegrini-grundevik1979-b | 0.21 MHz | 0.0200000 | 0.194647 | -0.0153532 | 0.767660 | pass |  |  |
| na23.hyperfine_constant.6s1_2.allegrini-hawkins1977 | 34.5 MHz | 4.50000 | 37.4219 | 2.92188 | 0.649307 | pass |  |  |
| na23.hyperfine_constant.6s1_2.allegrini-lundberg1977 | 37.5 MHz | 0.200000 | 37.4219 | -0.0781179 | 0.390590 | pass |  |  |
| na23.hyperfine_constant.7p3_2.allegrini-jiang1982 | 0.82 MHz | 0.0100000 | 0.804709 | -0.0152908 | 1.52908 | pass |  |  |
| na23.hyperfine_constant.7p3_2.allegrini-jiang1982-b | 0.13 MHz | 0.0300000 | 0.114046 | -0.0159539 | 0.531795 | pass |  |  |
| na23.hyperfine_constant.7s1_2.allegrini-hawkins1977 | 23.3 MHz | 6.50000 | 20.8372 | -2.46282 | 0.378895 | pass |  |  |
| na23.hyperfine_constant.7s1_2.allegrini-lundberg1977 | 20.9 MHz | 0.100000 | 20.8372 | -0.0628175 | 0.628175 | pass |  |  |
| na23.hyperfine_constant.8p3_2.allegrini-jiang1982 | 0.535 MHz | 0.0150000 | 0.511463 | -0.0235366 | 1.56911 | pass |  |  |
| na23.hyperfine_constant.8p3_2.allegrini-jiang1982-b | 0.07 MHz | 0.0250000 | 0.0724863 | 0.00248634 | 0.0994537 | pass |  |  |
| na23.hyperfine_constant.8s1_2.allegrini-lundberg1977 | 12.85 MHz | 0.100000 | 12.7732 | -0.0767924 | 0.767924 | pass |  |  |
| na23.hyperfine_constant.9p3_2.allegrini-jiang1982 | 0.36 MHz | 0.0100000 | 0.345091 | -0.0149088 | 1.49088 | pass |  |  |
| na23.hyperfine_constant.9p3_2.allegrini-jiang1982-b | 0.045 MHz | 0.0150000 | 0.0489075 | 0.00390750 | 0.260500 | pass |  |  |

## hyperfine_splitting

N = 3, median r = 12.9815, within 1: 0, within 3: 0, within 10: 1.

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| hyperfine_splitting | rel 0.00250788 | 0 | 0 | 3 | 0 | 0 | — |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| na23.hyperfine_splitting.3p1_2f1-3p1_2f2.das2008 | 188.697 MHz | 0.0140000 | 187.017 | -1.68020 | 120.014 | fail |  |  |
| na23.hyperfine_splitting.3p3_2f1-3p3_2f2.das2008 | 34.339 MHz | 0.0110000 | 34.4251 | 0.0861182 | 7.82893 | fail |  |  |
| na23.hyperfine_splitting.3p3_2f2-3p3_2f3.das2008 | 58.31 MHz | 0.0110000 | 58.4528 | 0.142797 | 12.9815 | fail |  |  |

## lande_g_factor

N = 3, median r = 0.611270, within 1: 2, within 3: 3, within 10: 3.

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| g_factor | rel 7.71130e-5 | 1 | 1 | 1 | 0 | 0 | — |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| na23.g_factor.3p1_2.steck | 0.66581 | 0.000120000 | 0.665883 | 7.33524e-5 | 0.611270 | pass | 0.43 | n/a |
| na23.g_factor.3p3_2.steck | 1.3342 | 0.000200000 | 1.33410 | -0.000102884 | 0.514421 | pass | -0.55 | n/a |
| na23.g_factor.3s1_2.steck | 2.002296 | 7.00000e-7 | 2.00230 | 1.28112e-6 | 1.83018 | pass | 33.29 | n/a |

## level_energy

N = 66, median r = 1.10421, within 1: 29 (43.9%), within 3: 43 (65.2%), within 10: 56 (84.8%).

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| level_energy | rel 8.15863e-8 | 58 | 8 | 0 | 0 | 0 | — |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| na23.level_energy.10d2d3_2.sansonetti2008 | 40348.918 cm^-1 | 0.00200000 | 40348.9 | 0.00208946 | 1.04473 | pass | -65.20 | 0.05 |
| na23.level_energy.10d2d5_2.sansonetti2008 | 40348.915 cm^-1 | 0.00200000 | 40348.9 | 0.00199343 | 0.996717 | pass | -63.70 | 0.02 |
| na23.level_energy.10p2p1_2.sansonetti2008 | 40136.81 cm^-1 | 0.00200000 | 40136.8 | -0.00215698 | 1.07849 | pass | -29.03 | -0.04 |
| na23.level_energy.10p2p3_2.sansonetti2008 | 40137.043 cm^-1 | 0.00200000 | 40137.0 | -0.00236844 | 1.18422 | pass | -29.41 | 0.00 |
| na23.level_energy.10s2s1_2.sansonetti2008 | 39983.27 cm^-1 | 0.0200000 | 39983.3 | -0.00827368 | 0.413684 | pass | -3.72 | -0.03 |
| na23.level_energy.11d2d3_2.sansonetti2008 | 40540.095 cm^-1 | 0.00200000 | 40540.1 | 0.0538457 | 26.9229 | fail | -35.73 | -0.00 |
| na23.level_energy.11d2d5_2.sansonetti2008 | 40540.093 cm^-1 | 0.00200000 | 40540.1 | 0.0534980 | 26.7490 | fail | -34.73 | 0.01 |
| na23.level_energy.11p2p1_2.sansonetti2008 | 40382.925 cm^-1 | 0.00200000 | 40382.9 | -1.01649e-5 | 0.00508246 | pass | -29.49 | 0.02 |
| na23.level_energy.11p2p3_2.sansonetti2008 | 40383.097 cm^-1 | 0.00200000 | 40383.1 | -0.00126273 | 0.631367 | pass | -30.33 | -0.05 |
| na23.level_energy.12d2d3_2.sansonetti2008 | 40685.509 cm^-1 | 0.00200000 | 40685.5 | 0.0371113 | 18.5557 | fail | -40.33 | 0.01 |
| na23.level_energy.12d2d5_2.sansonetti2008 | 40685.509 cm^-1 | 0.00200000 | 40685.5 | 0.0352903 | 17.6451 | fail | -40.33 | 0.01 |
| na23.level_energy.12p2p1_2.sansonetti2008 | 40565.783 cm^-1 | 0.00200000 | 40565.8 | 0.000459806 | 0.229903 | pass | -30.37 | -0.02 |
| na23.level_energy.12p2p3_2.sansonetti2008 | 40565.913 cm^-1 | 0.00200000 | 40565.9 | -0.000617049 | 0.308525 | pass | -31.08 | -0.05 |
| na23.level_energy.13s2s1_2.sansonetti2008 | 40641.148 cm^-1 | 0.00200000 | 40641.1 | -0.000210204 | 0.105102 | pass | -34.20 | -0.04 |
| na23.level_energy.14d2d3_2.sansonetti2008 | 40888.387 cm^-1 | 0.00200000 | 40888.4 | 0.0168481 | 8.42407 | fail | -43.99 | -0.01 |
| na23.level_energy.14d2d5_2.sansonetti2008 | 40888.386 cm^-1 | 0.00200000 | 40888.4 | 0.0166903 | 8.34517 | fail | -43.49 | 0.05 |
| na23.level_energy.14p2p1_2.sansonetti2008 | 40814.273 cm^-1 | 0.00200000 | 40814.3 | 0.000692815 | 0.346407 | pass | -31.69 | 0.01 |
| na23.level_energy.14p2p3_2.sansonetti2008 | 40814.352 cm^-1 | 0.00200000 | 40814.4 | 0.000386465 | 0.193232 | pass | -31.96 | 0.02 |
| na23.level_energy.15s2s1_2.sansonetti2008 | 40860.648 cm^-1 | 0.00200000 | 40860.6 | -0.000413399 | 0.206699 | pass | -34.53 | 0.01 |
| na23.level_energy.16d2d3_2.sansonetti2008 | 41020.001 cm^-1 | 0.00200000 | 41020.0 | 0.00827813 | 4.13907 | fail | -43.56 | 16.18 |
| na23.level_energy.16d2d5_2.sansonetti2008 | 41020 cm^-1 | 0.00200000 | 41020.0 | 0.00849776 | 4.24888 | fail | -43.06 | 16.29 |
| na23.level_energy.16p2p1_2.sansonetti2008 | 40970.976 cm^-1 | 0.00200000 | 40971.0 | 0.000464984 | 0.232492 | pass | -32.65 | 12.42 |
| na23.level_energy.16p2p3_2.sansonetti2008 | 40971.028 cm^-1 | 0.00200000 | 40971.0 | -3.12525e-5 | 0.0156262 | pass | -32.97 | 12.25 |
| na23.level_energy.17s2s1_2.sansonetti2008 | 41001.515 cm^-1 | 0.00200000 | 41001.5 | -0.000472447 | 0.236223 | pass | -34.67 | 12.05 |
| na23.level_energy.18g2g7_2.sansonetti2008 | 41110.747 cm^-1 | 0.00200000 | 41110.7 | 0.00131889 | 0.659444 | pass | -26.29 | 12.53 |
| na23.level_energy.18g2g9_2.sansonetti2008 | 41110.748 cm^-1 | 0.00200000 | 41110.7 | 0.000368988 | 0.184494 | pass | -26.79 | 12.05 |
| na23.level_energy.18p2p1_2.sansonetti2008 | 41076.106 cm^-1 | 0.00200000 | 41076.1 | -0.000315030 | 0.157515 | pass | -33.55 | 12.05 |
| na23.level_energy.18p2p3_2.sansonetti2008 | 41076.141 cm^-1 | 0.00200000 | 41076.1 | 0.000209369 | 0.104685 | pass | -33.35 | 12.36 |
| na23.level_energy.19d2d3_2.sansonetti2008 | 41145 cm^-1 | 0.00200000 | 41145.0 | 0.00322818 | 1.61409 | pass | -41.51 | 13.74 |
| na23.level_energy.19d2d5_2.sansonetti2008 | 41144.999 cm^-1 | 0.00200000 | 41145.0 | 0.00375951 | 1.87975 | pass | -41.01 | 14.01 |
| na23.level_energy.19s2s1_2.sansonetti2008 | 41097.271 cm^-1 | 0.00200000 | 41097.3 | 0.000342622 | 0.171311 | pass | -34.32 | 12.45 |
| na23.level_energy.20p2p1_2.sansonetti2008 | 41150.04 cm^-1 | 0.00200000 | 41150.0 | 0.000419054 | 0.209527 | pass | -33.52 | 12.43 |
| na23.level_energy.20p2p3_2.sansonetti2008 | 41150.066 cm^-1 | 0.00200000 | 41150.1 | -5.49700e-5 | 0.0274850 | pass | -33.80 | 12.23 |
| na23.level_energy.20s2s1_2.sansonetti2008 | 41134.023 cm^-1 | 0.00200000 | 41134.0 | 0.000247599 | 0.123799 | pass | -34.39 | 12.40 |
| na23.level_energy.3d2d3_2.sansonetti2008 | 29172.887 cm^-1 | 0.00200000 | 29172.9 | -0.0140000 | 7.00000 | fail | -31.88 | -0.05 |
| na23.level_energy.3d2d5_2.sansonetti2008 | 29172.837 cm^-1 | 0.00200000 | 29172.8 | -0.0130000 | 6.50000 | fail | -6.88 | 0.04 |
| na23.level_energy.3p2p1_2.sansonetti2008 | 16956.17025 cm^-1 | 4.00000e-5 | 16956.2 | -0.00145939 | 36.4847 | fail | -1268.22 | -0.02 |
| na23.level_energy.3p2p3_2.sansonetti2008 | 16973.36619 cm^-1 | 5.00000e-5 | 16973.4 | 3.12410e-5 | 0.624819 | pass | -721.94 | -0.01 |
| na23.level_energy.4d2d3_2.sansonetti2008 | 34548.764 cm^-1 | 0.00200000 | 34548.8 | -0.0100526 | 5.02630 | fail | -108.22 | -0.04 |
| na23.level_energy.4d2d5_2.sansonetti2008 | 34548.729 cm^-1 | 0.00200000 | 34548.7 | -0.00933837 | 4.66919 | fail | -90.72 | 0.01 |
| na23.level_energy.4p2p1_2.sansonetti2008 | 30266.99 cm^-1 | 0.0200000 | 30266.3 | -0.688847 | 34.4423 | fail | -2.66 | -0.04 |
| na23.level_energy.4p2p3_2.sansonetti2008 | 30272.58 cm^-1 | 0.0200000 | 30271.9 | -0.691983 | 34.5991 | fail | -2.16 | -0.04 |
| na23.level_energy.4s2s1_2.sansonetti2008 | 25739.999 cm^-1 | 0.00300000 | 25740.0 | -0.0460000 | 15.3333 | fail | -32.84 | 0.01 |
| na23.level_energy.5d2d3_2.sansonetti2008 | 37036.772 cm^-1 | 0.00200000 | 37036.8 | 0.00243660 | 1.21830 | pass | 36.42 | 0.01 |
| na23.level_energy.5d2d5_2.sansonetti2008 | 37036.752 cm^-1 | 0.00200000 | 37036.8 | 0.00176240 | 0.881199 | pass | 46.42 | 0.02 |
| na23.level_energy.5p2p1_2.sansonetti2008 | 35040.38 cm^-1 | 0.0200000 | 35040.3 | -0.103681 | 5.18404 | fail | -3.47 | 0.01 |
| na23.level_energy.5p2p3_2.sansonetti2008 | 35042.85 cm^-1 | 0.0200000 | 35042.7 | -0.118751 | 5.93755 | fail | -4.13 | -0.03 |
| na23.level_energy.5s2s1_2.sansonetti2008 | 33200.673 cm^-1 | 0.00200000 | 33200.6 | -0.0565302 | 28.2651 | fail | -8.13 | 0.02 |
| na23.level_energy.6d2d3_2.sansonetti2008 | 38387.268 cm^-1 | 0.00200000 | 38387.3 | 0.00325194 | 1.62597 | pass | -16.03 | -0.05 |
| na23.level_energy.6d2d5_2.sansonetti2008 | 38387.255 cm^-1 | 0.00200000 | 38387.3 | 0.00331426 | 1.65713 | pass | -9.53 | -0.02 |
| na23.level_energy.6g2g7_2.sansonetti2008 | 38400.9 cm^-1 | 0.00200000 | 38400.9 | 0.0218880 | 10.9440 | fail | 147.86 | -0.05 |
| na23.level_energy.6g2g9_2.sansonetti2008 | 38400.904 cm^-1 | 0.00200000 | 38400.9 | 0.0192407 | 9.62034 | fail | 145.86 | 0.04 |
| na23.level_energy.6h2h11_2.sansonetti2008 | 38401.147 cm^-1 | 0.00200000 | 38401.2 | 0.00895308 | 4.47654 | fail | -33.15 | 0.02 |
| na23.level_energy.6h2h9_2.sansonetti2008 | 38401.153 cm^-1 | 0.00200000 | 38401.2 | 0.00205130 | 1.02565 | pass | -36.60 | -0.02 |
| na23.level_energy.6p2p1_2.sansonetti2008 | 37296.32 cm^-1 | 0.0200000 | 37296.3 | -0.0239358 | 1.19679 | pass | -2.24 | 0.03 |
| na23.level_energy.6p2p3_2.sansonetti2008 | 37297.61 cm^-1 | 0.0200000 | 37297.6 | -0.0225987 | 1.12993 | pass | -2.20 | 0.05 |
| na23.level_energy.6s2s1_2.sansonetti2008 | 36372.618 cm^-1 | 0.00200000 | 36372.6 | -0.00941144 | 4.70572 | fail | -21.24 | 0.04 |
| na23.level_energy.7p2p1_2.sansonetti2008 | 38540.18 cm^-1 | 0.0200000 | 38540.2 | -0.0289881 | 1.44941 | pass | -3.27 | -0.01 |
| na23.level_energy.7p2p3_2.sansonetti2008 | 38540.93 cm^-1 | 0.0200000 | 38540.9 | -0.0175573 | 0.877865 | pass | -2.75 | 0.02 |
| na23.level_energy.7s2s1_2.sansonetti2008 | 38012.042 cm^-1 | 0.00200000 | 38012.0 | -0.00281988 | 1.40994 | pass | -27.95 | 0.00 |
| na23.level_energy.8p2p1_2.sansonetti2008 | 39298.35 cm^-1 | 0.0200000 | 39298.3 | -0.0112930 | 0.564652 | pass | -2.84 | 0.03 |
| na23.level_energy.8p2p3_2.sansonetti2008 | 39298.84 cm^-1 | 0.0200000 | 39298.8 | -0.0152779 | 0.763893 | pass | -3.08 | -0.00 |
| na23.level_energy.8s2s1_2.sansonetti2008 | 38968.51 cm^-1 | 0.0200000 | 38968.5 | -0.00246341 | 0.123170 | pass | -3.16 | 0.05 |
| na23.level_energy.9p2p1_2.sansonetti2008 | 39794.479 cm^-1 | 0.00200000 | 39794.5 | 8.44106e-5 | 0.0422053 | pass | -25.76 | 0.05 |
| na23.level_energy.9p2p3_2.sansonetti2008 | 39794.81 cm^-1 | 0.00200000 | 39794.8 | -0.00202675 | 1.01338 | pass | -27.17 | 0.03 |
| na23.level_energy.9s2s1_2.sansonetti2008 | 39574.85 cm^-1 | 0.0200000 | 39574.8 | -0.00280916 | 0.140458 | pass | -3.36 | -0.05 |

## radiative_lifetime

N = 3, median r = 4.25858, within 1: 0, within 3: 0, within 10: 2.

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| lifetime | rel 0.00548685 | 0 | 0 | 3 | 0 | 0 | — |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| na23.lifetime.3p1_2.steck | 16.299 ns | 0.0210000 | 16.2096 | -0.0894302 | 4.25858 | fail | -2.81 | -7.18 |
| na23.lifetime.3p3_2.steck | 16.2492 ns | 0.00770000 | 16.1634 | -0.0858423 | 11.1484 | fail | -7.94 | -19.05 |
| na23.lifetime.3p3_2.steck-volz | 16.254 ns | 0.0220000 | 16.1634 | -0.0906423 | 4.12011 | fail | -3.00 | -6.89 |

## scalar_polarizability

N = 2, median r = 0.830558, within 1: 1, within 3: 2, within 10: 2.

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| polarizability | rel 0.00409865 | 0 | 0 | 2 | 0 | 0 | — |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| na23.polarizability.3s1_2.holmgren2010 | 24.11 x10^-24 cm^3 | 0.181100 | 24.2072 | 0.0971665 | 0.536535 | pass |  |  |
| na23.polarizability.3s1_2.steck | 0.04048 Hz/(V/cm)^2 | 0.000150000 | 0.0406487 | 0.000168687 | 1.12458 | pass |  |  |

## tensor_polarizability

N = 1, median r = 1.09040, within 1: 0, within 3: 1, within 10: 1.

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| polarizability | rel 0.00496312 | 0 | 0 | 1 | 0 | 0 | — |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| na23.polarizability.3p3_2.steck-tensor | -0.02197 Hz/(V/cm)^2 | 0.000100000 | -0.0218610 | 0.000109040 | 1.09040 | pass |  |  |

## transition_frequency

N = 12, median r = 0.780977, within 1: 7 (58.3%), within 3: 9 (75.0%), within 10: 9 (75.0%).

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| transition_frequency | rel 1.86136e-8 | 12 | 0 | 0 | 0 | 0 | — |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| na23.transition_frequency.32s1_2-33s1_2.fabre1980 | 217752809 kHz | 9.00000 | 2.17753e8 | -2.23419 | 0.248244 | pass | -14.04 | -1.82 |
| na23.transition_frequency.33s1_2-34s1_2.fabre1980 | 198053956 kHz | 12.0000 | 1.98054e8 | -0.114271 | 0.00952260 | pass | -9.07 | -1.08 |
| na23.transition_frequency.34s1_2-35s1_2.fabre1980 | 180661460 kHz | 7.00000 | 1.80661e8 | -5.57683 | 0.796689 | pass | -14.47 | -2.48 |
| na23.transition_frequency.36s1_2-37s1_2.fabre1980 | 151538237 kHz | 6.00000 | 1.51538e8 | -4.18308 | 0.697179 | pass | -13.21 | -2.34 |
| na23.transition_frequency.39s1_2-40s1_2.fabre1980 | 118520443 kHz | 4.00000 | 1.18520e8 | 3.06106 | 0.765265 | pass | -12.61 | -1.16 |
| na23.transition_frequency.3s1_2-3p1_2.steck | 508.3331958 THz | 1.30000e-6 | 508.333 | -4.38000e-5 | 33.6923 | fail | -1169.89 | -0.06 |
| na23.transition_frequency.3s1_2-3p1_2.steck.2 | 16956.17025 cm^-1 | 4.30000e-5 | 16956.2 | -0.00145939 | 33.9393 | fail | -1179.74 | -0.02 |
| na23.transition_frequency.3s1_2-3p3_2.steck | 508.8487162 THz | 1.30000e-6 | 508.849 | 1.80000e-6 | 1.38462 | pass | -831.77 | 0.65 |
| na23.transition_frequency.3s1_2-3p3_2.steck.2 | 16973.36616 cm^-1 | 4.30000e-5 | 16973.4 | 6.12410e-5 | 1.42421 | pass | -838.77 | 0.69 |
| na23.transition_frequency.3s2s1_2-3p2p1_2.murphy2014 | 16956.170247 cm^-1 | 4.30000e-5 | 16956.2 | -0.00145639 | 33.8695 | fail | -1179.67 | 0.05 |
| na23.transition_frequency.3s2s1_2-3p2p3_2.murphy2014 | 16973.366206 cm^-1 | 4.30000e-5 | 16973.4 | 1.52410e-5 | 0.354441 | pass | -839.84 | -0.38 |
| na23.transition_frequency.40s1_2-41s1_2.fabre1980 | 109666928 kHz | 4.00000 | 1.09667e8 | -1.25019 | 0.312547 | pass | -12.33 | -2.10 |

## Coverage

| Quantity | Measured or derived | Mapped | Skipped | Not available | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| g_factor | 4 | 3 | 0 |  | rel 7.71130e-5 | 1 | 1 | 1 | 0 | 0 | — |
| hyperfine_constant | 72 | 72 | 0 |  | rel 0.00892071 | 0 | 0 | 42 | 22 | 4 | — |
| hyperfine_splitting | 3 | 3 | 0 |  | rel 0.00250788 | 0 | 0 | 3 | 0 | 0 | — |
| level_energy | 99 | 68 | 0 |  | rel 8.15863e-8 | 58 | 8 | 0 | 0 | 0 | — |
| lifetime | 29 | 3 | 0 |  | rel 0.00548685 | 0 | 0 | 3 | 0 | 0 | — |
| other:fine_structure_interval | 17 | 17 | 0 |  | abs 1.70564 MHz | — | — | — | — | — | 0 |
| polarizability | 9 | 5 | 0 |  | rel 0.00496312 | 0 | 0 | 4 | 1 | 0 | — |
| transition_frequency | 41 | 14 | 0 |  | rel 1.86136e-8 | 12 | 0 | 0 | 0 | 0 | — |

Unmapped quantities: 12. Unmapped measured rows: 112.

## Skip reasons

