421 judged: 195 pass, 226 fail, 0 no answer. 45 shown for information. 235 not yet mapped.

Median miss is the absolute error divided by the reference magnitude (rel) for judged answers with a nonzero reference. The five bands count relative misses. Quantities listed in [the miss policy](../../tools/ground_truth_miss.json) use the absolute error in one common unit (abs). Other units counts judged answers excluded from the absolute median because their units could not be converted.

## catalog_input

Shown for information because this row is the source of a catalog number.

N = 0, median r = n/a, within 1: 0, within 3: 0, within 10: 0.

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| quantum_defect | rel n/a | 0 | 0 | 0 | 0 | 0 | — |
| transition_frequency | rel n/a | 0 | 0 | 0 | 0 | 0 | — |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| rb85.quantum_defect.nd3_2.delta0.li2003 | 1.3480917 dimensionless | 4.00000e-7 | 1.34809 | 0.00000 | 0.00000 | info |  |  |
| rb85.quantum_defect.nd3_2.delta2.li2003 | -0.6029 dimensionless | 0.000300000 | -0.602900 | 0.00000 | 0.00000 | info |  |  |
| rb85.quantum_defect.nd5_2.delta0.li2003 | 1.3464657 dimensionless | 3.00000e-7 | 1.34647 | 0.00000 | 0.00000 | info |  |  |
| rb85.quantum_defect.nd5_2.delta2.li2003 | -0.596 dimensionless | 0.000200000 | -0.596000 | 0.00000 | 0.00000 | info |  |  |
| rb85.quantum_defect.ns1_2.delta0.li2003 | 3.1311804 dimensionless | 1.00000e-6 | 3.13118 | 0.00000 | 0.00000 | info |  |  |
| rb85.quantum_defect.ns1_2.delta2.li2003 | 0.1784 dimensionless | 0.000600000 | 0.178400 | 0.00000 | 0.00000 | info |  |  |
| rb87.quantum_defect.nd3_2.delta0.mack2011 | 1.3480948 dimensionless | 1.10000e-6 | 1.34809 | 0.00000 | 0.00000 | info |  |  |
| rb87.quantum_defect.nd3_2.delta2.mack2011 | -0.6054 dimensionless | 0.000400000 | -0.605400 | 0.00000 | 0.00000 | info |  |  |
| rb87.quantum_defect.nd5_2.delta0.mack2011 | 1.3464622 dimensionless | 1.10000e-6 | 1.34646 | 0.00000 | 0.00000 | info |  |  |
| rb87.quantum_defect.nd5_2.delta2.mack2011 | -0.594 dimensionless | 0.000400000 | -0.594000 | 0.00000 | 0.00000 | info |  |  |
| rb87.quantum_defect.ns1_2.delta0.mack2011 | 3.1311807 dimensionless | 8.00000e-7 | 3.13118 | 0.00000 | 0.00000 | info |  |  |
| rb87.quantum_defect.ns1_2.delta2.mack2011 | 0.1787 dimensionless | 0.000200000 | 0.178700 | 0.00000 | 0.00000 | info |  |  |
| rb87.transition_frequency.5s1_2-5p3_2.steck | 384.2304844685 THz | 6.20000e-9 | 384.230 | 1.13687e-13 | 1.83366e-5 | info | -21171.39 | n/a |

## effective_lifetime

N = 47, median r = 1.06440, within 1: 21 (44.7%), within 3: 44 (93.6%), within 10: 47 (100.0%).

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| lifetime | rel 0.0451801 | 0 | 0 | 8 | 33 | 6 | — |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| rb.lifetime.30s1_2.nascimento2006 | 14.5 µs | 1.20000 | 15.4379 | 0.937901 | 0.781584 | pass |  |  |
| rb.lifetime.38d5_2.nascimento2006 | 30 µs | 2.00000 | 32.1641 | 2.16413 | 1.08206 | pass |  |  |
| rb85.lifetime.28s1_2.branden2010 | 15.2 µs | 0.700000 | 12.6515 | -2.54845 | 3.64065 | fail | -3.61[^1] | -3.46[^1] |
| rb85.lifetime.29d5_2.branden2010 | 13.5 µs | 0.700000 | 15.7076 | 2.20758 | 3.15368 | fail | 4.08[^2] | 3.25[^1] |
| rb85.lifetime.29s1_2.branden2010 | 14.9 µs | 0.800000 | 14.0047 | -0.895350 | 1.11919 | pass | -1.09[^1] | -0.94[^1] |
| rb85.lifetime.30d5_2.branden2010 | 15.8 µs | 0.500000 | 17.2067 | 1.40671 | 2.81342 | pass | 4.24[^2] | 2.98[^1] |
| rb85.lifetime.30s1_2.branden2010 | 18.9 µs | 0.800000 | 15.4379 | -3.46210 | 4.32762 | fail | -4.29[^1] | -4.13[^1] |
| rb85.lifetime.31d5_2.branden2010 | 19.5 µs | 1.50000 | 18.7862 | -0.713777 | 0.475851 | pass | 0.04[^2] | -0.41[^1] |
| rb85.lifetime.31s1_2.branden2010 | 17.9 µs | 0.800000 | 16.9522 | -0.947753 | 1.18469 | pass | -1.14[^1] | -0.97[^1] |
| rb85.lifetime.32d5_2.branden2010 | 19.9 µs | 1.20000 | 20.4470 | 0.547033 | 0.455861 | pass | 1.16[^2] | 0.55[^1] |
| rb85.lifetime.32s1_2.branden2010 | 18.1 µs | 0.500000 | 18.5486 | 0.448582 | 0.897165 | pass | 0.98[^1] | 1.28[^1] |
| rb85.lifetime.33d5_2.branden2010 | 20.5 µs | 2.30000 | 22.1900 | 1.69000 | 0.734781 | pass | 1.13[^2] | 0.79[^1] |
| rb85.lifetime.33s1_2.branden2010 | 20.1 µs | 0.800000 | 20.2277 | 0.127745 | 0.159681 | pass | 0.22[^2] | 0.42[^1] |
| rb85.lifetime.34d5_2.branden2010 | 24.1 µs | 0.600000 | 24.0159 | -0.0840755 | 0.140126 | pass | 1.50[^2] | 0.12[^1] |
| rb85.lifetime.34p3_2.branden2010 | 33.2 µs | 1.40000 | 34.6182 | 1.41823 | 1.01302 | pass | 0.80[^2] | 1.18[^1] |
| rb85.lifetime.34s1_2.branden2010 | 23.8 µs | 1.70000 | 21.9905 | -1.80947 | 1.06440 | pass | -1.03[^2] | -0.93[^1] |
| rb85.lifetime.35d5_2.branden2010 | 25.4 µs | 1.80000 | 25.9256 | 0.525586 | 0.291992 | pass | 0.88[^2] | 0.39[^1] |
| rb85.lifetime.35p3_2.branden2010 | 33.7 µs | 1.50000 | 37.1908 | 3.49082 | 2.32722 | pass | 2.13[^2] | 2.51[^1] |
| rb85.lifetime.35s1_2.branden2010 | 24.4 µs | 1.00000 | 23.8377 | -0.562327 | 0.562327 | pass | -0.50[^2] | -0.31[^1] |
| rb85.lifetime.36d5_2.branden2010 | 28.6 µs | 1.60000 | 27.9197 | -0.680283 | 0.425177 | pass | 0.29[^2] | -0.29[^1] |
| rb85.lifetime.36p3_2.branden2010 | 39.8 µs | 1.30000 | 39.8606 | 0.0605935 | 0.0466104 | pass | -0.18[^2] | 0.28[^1] |
| rb85.lifetime.36s1_2.branden2010 | 25.7 µs | 1.40000 | 25.7699 | 0.0698867 | 0.0499191 | pass | 0.10[^2] | 0.24[^1] |
| rb85.lifetime.37d5_2.branden2010 | 31.5 µs | 0.800000 | 29.9990 | -1.50100 | 1.87624 | pass | -0.35[^2] | -1.58[^1] |
| rb85.lifetime.37p3_2.branden2010 | 43.5 µs | 1.90000 | 42.6277 | -0.872305 | 0.459108 | pass | -0.61[^2] | -0.28[^1] |
| rb85.lifetime.37s1_2.branden2010 | 26.8 µs | 1.00000 | 27.7878 | 0.987838 | 0.987838 | pass | 1.07[^2] | 1.28[^1] |
| rb85.lifetime.38d5_2.branden2010 | 32.3 µs | 1.20000 | 32.1641 | -0.135874 | 0.113228 | pass | 0.98[^2] | 0.11[^1] |
| rb85.lifetime.38p3_2.branden2010 | 45.1 µs | 2.00000 | 45.4923 | 0.392275 | 0.196138 | pass | 0.05[^2] | 0.38[^1] |
| rb85.lifetime.38s1_2.branden2010 | 28.6 µs | 1.10000 | 29.8922 | 1.29215 | 1.17468 | pass | 1.26[^2] | 1.47[^1] |
| rb85.lifetime.39d5_2.branden2010 | 36.4 µs | 1.40000 | 34.4157 | -1.98429 | 1.41735 | pass | -0.42[^2] | -1.20[^1] |
| rb85.lifetime.39p3_2.branden2010 | 45.9 µs | 1.30000 | 48.4545 | 2.55447 | 1.96498 | pass | 1.75[^2] | 2.27[^1] |
| rb85.lifetime.39s1_2.branden2010 | 34.3 µs | 1.50000 | 32.0834 | -2.21657 | 1.47772 | pass | -1.41[^2] | -1.25[^1] |
| rb85.lifetime.40d5_2.branden2010 | 35 µs | 1.00000 | 36.7543 | 1.75435 | 1.75435 | pass | 3.24[^2] | 2.09[^1] |
| rb85.lifetime.40p3_2.branden2010 | 52.6 µs | 1.30000 | 51.5144 | -1.08560 | 0.835077 | pass | -1.05[^2] | -0.50[^1] |
| rb85.lifetime.40s1_2.branden2010 | 34.2 µs | 0.900000 | 34.3622 | 0.162220 | 0.180244 | pass | 0.32[^2] | 0.60[^1] |
| rb85.lifetime.41d5_2.branden2010 | 36.9 µs | 1.80000 | 39.1806 | 2.28062 | 1.26701 | pass | 2.15[^2] | 1.47[^1] |
| rb85.lifetime.41p3_2.branden2010 | 58.7 µs | 3.00000 | 54.6722 | -4.02783 | 1.34261 | pass | -1.43[^2] | -1.18[^1] |
| rb85.lifetime.41s1_2.branden2010 | 38.1 µs | 2.10000 | 36.7291 | -1.37093 | 0.652822 | pass | -0.59[^2] | -0.46[^1] |
| rb85.lifetime.42d5_2.branden2010 | 38.7 µs | 2.40000 | 41.6951 | 2.99506 | 1.24794 | pass | 1.95[^2] | 1.42[^1] |
| rb85.lifetime.42p3_2.branden2010 | 60.3 µs | 1.70000 | 57.9279 | -2.37209 | 1.39535 | pass | -1.55[^2] | -1.09[^1] |
| rb85.lifetime.42s1_2.branden2010 | 40.9 µs | 1.20000 | 39.1845 | -1.71551 | 1.42959 | pass | -1.31[^2] | -1.07[^1] |
| rb85.lifetime.43d5_2.branden2010 | 38.9 µs | 3.00000 | 44.2982 | 5.39818 | 1.79939 | pass | 2.39[^2] | 1.95[^1] |
| rb85.lifetime.43p3_2.branden2010 | 60.2 µs | 2.80000 | 61.2817 | 1.08170 | 0.386320 | pass | 0.30[^2] | 0.59[^1] |
| rb85.lifetime.43s1_2.branden2010 | 40.1 µs | 1.60000 | 41.7290 | 1.62896 | 1.01810 | pass | 1.12[^2] | 1.31[^1] |
| rb85.lifetime.44d5_2.branden2010 | 42 µs | 3.20000 | 46.9905 | 4.99052 | 1.55954 | pass | 2.15[^2] | 1.71[^1] |
| rb85.lifetime.44p3_2.branden2010 | 64.2 µs | 2.60000 | 64.7336 | 0.533638 | 0.205246 | pass | 0.11[^2] | 0.44[^1] |
| rb85.lifetime.44s1_2.branden2010 | 47 µs | 1.70000 | 44.3629 | -2.63707 | 1.55122 | pass | -1.45[^2] | -1.26[^1] |
| rb85.lifetime.45s1_2.branden2010 | 50.8 µs | 2.40000 | 47.0868 | -3.71316 | 1.54715 | pass | -1.47[^2] | -1.33[^1] |

## forster_defect

N = 6, median r = 1.56586, within 1: 1, within 3: 6, within 10: 6.

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| forster_defect | abs 3.13171 MHz | — | — | — | — | — | 0 |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| rb85.forster_defect.41d5_2x2-43p3_2+39f7_2.gomes2024 | 202 MHz | 2.00000 | 199.085 | -2.91529 | 1.45765 | pass | -1.46 | -1.22 |
| rb85.forster_defect.42d5_2x2-44p3_2+40f7_2.gomes2024 | 98 MHz | 2.00000 | 94.6519 | -3.34813 | 1.67407 | pass | -1.68 | -1.45 |
| rb85.forster_defect.43d5_2x2-45p3_2+41f7_2.gomes2024 | 11 MHz | 2.00000 | 8.33801 | -2.66199 | 1.33099 | pass | -1.33 | -1.12 |
| rb85.forster_defect.44d5_2x2-46p3_2+42f7_2.gomes2024 | 58 MHz | 2.00000 | 62.8718 | 4.87179 | 2.43589 | pass | 2.44 | 2.23 |
| rb85.forster_defect.45d5_2x2-47p3_2+43f7_2.gomes2024 | 117 MHz | 2.00000 | 121.463 | 4.46295 | 2.23148 | pass | 2.23 | 2.04 |
| rb85.forster_defect.46d5_2x2-48p3_2+44f7_2.gomes2024 | 168 MHz | 2.00000 | 169.491 | 1.49137 | 0.745683 | pass | 0.75 | 0.56 |

## hyperfine_constant

N = 246, median r = 6.79739, within 1: 56 (22.8%), within 3: 86 (35.0%), within 10: 141 (57.3%).

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| hyperfine_constant | rel 0.0456421 | 0 | 0 | 48 | 111 | 87 | — |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| rb85.hyperfine_constant.10d3_2.allegrini-gkm93-a | 0.393 MHz | 0.00800000 | 0.336880 | -0.0561204 | 7.01505 | fail |  |  |
| rb85.hyperfine_constant.10d3_2.allegrini-gkm93-b | 0.141 MHz | 0.0130000 | 0.130459 | -0.0105411 | 0.810853 | pass |  |  |
| rb85.hyperfine_constant.10s1_2.allegrini-otto02-a | 22.2 MHz | 1.60000 | 16.6679 | -5.53213 | 3.45758 | fail |  |  |
| rb85.hyperfine_constant.10s1_2.allegrini-sw79-a | 23 MHz | 3.00000 | 16.6679 | -6.33213 | 2.11071 | pass |  |  |
| rb85.hyperfine_constant.10s1_2.allegrini-wa-a | 22.4 MHz | 1.40000 | 16.6679 | -5.73213 | 4.09438 | fail |  |  |
| rb85.hyperfine_constant.11d3_2.allegrini-gkm93-a | 0.283 MHz | 0.00600000 | 0.242961 | -0.0400391 | 6.67318 | fail |  |  |
| rb85.hyperfine_constant.11d3_2.allegrini-gkm93-b | 0.1 MHz | 0.0110000 | 0.0940883 | -0.00591174 | 0.537431 | pass |  |  |
| rb85.hyperfine_constant.11s1_2.allegrini-otto02-a | 17.1 MHz | 1.90000 | 11.0764 | -6.02363 | 3.17033 | fail |  |  |
| rb85.hyperfine_constant.11s1_2.allegrini-sw79-a | 13 MHz | 6.00000 | 11.0764 | -1.92363 | 0.320605 | pass |  |  |
| rb85.hyperfine_constant.11s1_2.allegrini-wa-a | 16.7 MHz | 1.80000 | 11.0764 | -5.62363 | 3.12424 | fail |  |  |
| rb85.hyperfine_constant.12s1_2.allegrini-sw79-a | 7.3 MHz | 0.200000 | 7.73195 | 0.431948 | 2.15974 | pass |  |  |
| rb85.hyperfine_constant.13s1_2.allegrini-sw79-a | 8.3 MHz | 0.400000 | 5.60969 | -2.69031 | 6.72579 | fail |  |  |
| rb85.hyperfine_constant.4d3_2.allegrini-lam80-a | 7.3 MHz | 0.500000 | 6.54977 | -0.750232 | 1.50046 | pass |  |  |
| rb85.hyperfine_constant.4d3_2.allegrini-moon09-a | 7.329 MHz | 0.0350000 | 6.54977 | -0.779232 | 22.2638 | fail |  |  |
| rb85.hyperfine_constant.4d3_2.allegrini-moon09-b | 4.52 MHz | 0.230000 | 3.80055 | -0.719455 | 3.12806 | fail |  |  |
| rb85.hyperfine_constant.4d5_2.allegrini-lam80-a | -5.2 MHz | 0.300000 | -4.33259 | 0.867406 | 2.89135 | pass |  |  |
| rb85.hyperfine_constant.4d5_2.allegrini-leemoon15-a | -5.008 MHz | 0.00900000 | -4.33259 | 0.675406 | 75.0451 | fail |  |  |
| rb85.hyperfine_constant.4d5_2.allegrini-leemoon15-b | 7.15 MHz | 0.150000 | 5.51392 | -1.63608 | 10.9072 | fail |  |  |
| rb85.hyperfine_constant.4d5_2.allegrini-sinclair94-a | -5.06 MHz | 0.100000 | -4.33259 | 0.727406 | 7.27406 | fail |  |  |
| rb85.hyperfine_constant.4d5_2.allegrini-sinclair94-b | 7.42 MHz | 0.150000 | 5.51392 | -1.90608 | 12.7072 | info |  |  |
| rb85.hyperfine_constant.4d5_2.allegrini-wa-a | -4.983 MHz | 0.00700000 | -4.33259 | 0.650406 | 92.9152 | fail |  |  |
| rb85.hyperfine_constant.4d5_2.allegrini-wa-b | 6.7 MHz | 0.210000 | 5.51392 | -1.18608 | 5.64802 | fail |  |  |
| rb85.hyperfine_constant.4d5_2.allegrini-wang14b-a | -4.978 MHz | 0.00400000 | -4.33259 | 0.645406 | 161.352 | fail |  |  |
| rb85.hyperfine_constant.4d5_2.allegrini-wang14b-b | 6.56 MHz | 0.0520000 | 5.51392 | -1.04608 | 20.1170 | info |  |  |
| rb85.hyperfine_constant.5d3_2.allegrini-gabbanini99-a | 4.43 MHz | 0.280000 | 3.84734 | -0.582661 | 2.08093 | pass |  |  |
| rb85.hyperfine_constant.5d3_2.allegrini-gabbanini99-b | 1.7 MHz | 2.40000 | 1.67837 | -0.0216330 | 0.00901375 | pass |  |  |
| rb85.hyperfine_constant.5d3_2.allegrini-nez93-a | 4.2699 MHz | 0.000200000 | 3.84734 | -0.422561 | 2112.81 | fail |  |  |
| rb85.hyperfine_constant.5d3_2.allegrini-nez93-b | 1.9106 MHz | 0.000800000 | 1.67837 | -0.232233 | 290.291 | fail |  |  |
| rb85.hyperfine_constant.5d5_2.allegrini-gabbanini99-a | -2.31 MHz | 0.230000 | -1.97445 | 0.335548 | 1.45891 | pass |  |  |
| rb85.hyperfine_constant.5d5_2.allegrini-gabbanini99-b | 2.7 MHz | 2.70000 | 2.37580 | -0.324198 | 0.120073 | pass |  |  |
| rb85.hyperfine_constant.5d5_2.allegrini-grove95-a | -2.196 MHz | 0.0520000 | -1.97445 | 0.221548 | 4.26054 | fail |  |  |
| rb85.hyperfine_constant.5d5_2.allegrini-grove95-b | 2.51 MHz | 0.530000 | 2.37580 | -0.134198 | 0.253204 | pass |  |  |
| rb85.hyperfine_constant.5d5_2.allegrini-nez93-a | -2.2112 MHz | 0.00120000 | -1.97445 | 0.236748 | 197.290 | fail |  |  |
| rb85.hyperfine_constant.5d5_2.allegrini-nez93-b | 2.6804 MHz | 0.0200000 | 2.37580 | -0.304598 | 15.2299 | fail |  |  |
| rb85.hyperfine_constant.5d5_2.allegrini-yang17-a | -2.222 MHz | 0.0190000 | -1.97445 | 0.247548 | 13.0289 | fail |  |  |
| rb85.hyperfine_constant.5d5_2.allegrini-yang17-b | 2.664 MHz | 0.130000 | 2.37580 | -0.288198 | 2.21691 | pass |  |  |
| rb85.hyperfine_constant.5p1_2.allegrini-banerjee04-a | 120.64 MHz | 0.0200000 | 118.706 | -1.93441 | 96.7203 | info |  |  |
| rb85.hyperfine_constant.5p1_2.allegrini-barwood91-a | 120.499 MHz | 0.0100000 | 118.706 | -1.79341 | 179.341 | info |  |  |
| rb85.hyperfine_constant.5p1_2.allegrini-beacham71-a | 120.72 MHz | 0.250000 | 118.706 | -2.01441 | 8.05763 | fail |  |  |
| rb85.hyperfine_constant.5p1_2.allegrini-das06a-a | 120.645 MHz | 0.00500000 | 118.706 | -1.93941 | 387.881 | info |  |  |
| rb85.hyperfine_constant.5p1_2.allegrini-maric08-a | 120.5 MHz | 0.0130000 | 118.706 | -1.79441 | 138.031 | info |  |  |
| rb85.hyperfine_constant.5p1_2.allegrini-wa-a | 120.605 MHz | 0.0290000 | 118.706 | -1.89941 | 65.4968 | fail |  |  |
| rb85.hyperfine_constant.5p1_2.rupasinghe2022 | 120.79 MHz | 0.290000 | 118.706 | -2.08441 | 7.18761 | fail |  |  |
| rb85.hyperfine_constant.5p1_2.steck | 120.527 MHz | 0.0560000 | 118.706 | -1.82141 | 32.5251 | fail |  |  |
| rb85.hyperfine_constant.5p3_2.allegrini-aiv77-a | 25.009 MHz | 0.0220000 | 24.6045 | -0.404508 | 18.3867 | fail |  |  |
| rb85.hyperfine_constant.5p3_2.allegrini-aiv77-b | 25.88 MHz | 0.0300000 | 24.5811 | -1.29892 | 43.2973 | fail |  |  |
| rb85.hyperfine_constant.5p3_2.allegrini-banerjee03-a | 25.041 MHz | 0.00600000 | 24.6045 | -0.436508 | 72.7514 | fail |  |  |
| rb85.hyperfine_constant.5p3_2.allegrini-banerjee03-b | 26.013 MHz | 0.0250000 | 24.5811 | -1.43192 | 57.2768 | info |  |  |
| rb85.hyperfine_constant.5p3_2.allegrini-barwood91-a | 24.988 MHz | 0.0310000 | 24.6045 | -0.383508 | 12.3712 | fail |  |  |
| rb85.hyperfine_constant.5p3_2.allegrini-barwood91-b | 25.693 MHz | 0.0310000 | 24.5811 | -1.11192 | 35.8684 | info |  |  |
| rb85.hyperfine_constant.5p3_2.allegrini-das08-a | 25.0403 MHz | 0.00110000 | 24.6045 | -0.435808 | 396.189 | fail |  |  |
| rb85.hyperfine_constant.5p3_2.allegrini-das08-b | 26.0084 MHz | 0.00490000 | 24.5811 | -1.42732 | 291.290 | info |  |  |
| rb85.hyperfine_constant.5p3_2.allegrini-rapol03-a | 25.038 MHz | 0.00500000 | 24.6045 | -0.433508 | 86.7017 | fail |  |  |
| rb85.hyperfine_constant.5p3_2.allegrini-rapol03-b | 26.011 MHz | 0.0220000 | 24.5811 | -1.42992 | 64.9963 | info |  |  |
| rb85.hyperfine_constant.5p3_2.allegrini-thibault81b-a | 25.3 MHz | 0.400000 | 24.6045 | -0.695508 | 1.73877 | pass |  |  |
| rb85.hyperfine_constant.5p3_2.allegrini-thibault81b-b | 21.4 MHz | 4.00000 | 24.5811 | 3.18108 | 0.795270 | pass |  |  |
| rb85.hyperfine_constant.5p3_2.allegrini-wa-a | 25.0401 MHz | 0.00110000 | 24.6045 | -0.435608 | 396.008 | fail |  |  |
| rb85.hyperfine_constant.5p3_2.allegrini-wa-b | 26 MHz | 0.0220000 | 24.5811 | -1.41892 | 64.4963 | fail |  |  |
| rb85.hyperfine_constant.5p3_2.steck-a | 25.0354 MHz | 0.00690000 | 24.6045 | -0.430908 | 62.4505 | fail |  |  |
| rb85.hyperfine_constant.5p3_2.steck-b | 25.898 MHz | 0.0910000 | 24.5811 | -1.31692 | 14.4716 | fail |  |  |
| rb85.hyperfine_constant.5s1_2.allegrini-barwood91-a | 1011.894 MHz | 0.00900000 | 1016.01 | 4.11637 | 457.375 | fail |  |  |
| rb85.hyperfine_constant.5s1_2.allegrini-duong93-a | 1011.9108 MHz | 0.000300000 | 1016.01 | 4.09957 | 13665.2 | fail |  |  |
| rb85.hyperfine_constant.5s1_2.allegrini-shiner07-a | 1011.914 MHz | 0.0120000 | 1016.01 | 4.09637 | 341.364 | fail |  |  |
| rb85.hyperfine_constant.5s1_2.allegrini-tetu76-a | 1011.910813 MHz | 2.00000e-6 | 1016.01 | 4.09956 | 2.04978e6 | fail |  |  |
| rb85.hyperfine_constant.5s1_2.allegrini-wang19-a | 1011.9108149406 MHz | 1.00000e-10 | 1016.01 | 4.09956 | 4.09956e10 | fail |  |  |
| rb85.hyperfine_constant.5s1_2.steck | 1.011910813 GHz | 2.00000e-9 | 1.01601 | 0.00409956 | 2.04978e6 | fail |  |  |
| rb85.hyperfine_constant.6d3_2.allegrini-hogervorst75-a | 2.28 MHz | 0.0600000 | 2.11313 | -0.166873 | 2.78121 | pass |  |  |
| rb85.hyperfine_constant.6d3_2.allegrini-vwbh86-a | 2.32 MHz | 0.0600000 | 2.11313 | -0.206873 | 3.44788 | fail |  |  |
| rb85.hyperfine_constant.6d3_2.allegrini-vwbh86-b | 1.62 MHz | 0.0600000 | 0.818323 | -0.801677 | 13.3613 | fail |  |  |
| rb85.hyperfine_constant.6d3_2.allegrini-wa-a | 2.3 MHz | 0.0400000 | 2.11313 | -0.186873 | 4.67182 | fail |  |  |
| rb85.hyperfine_constant.6d5_2.allegrini-brandenberger15-a | -1.069 MHz | 0.0180000 | -0.940934 | 0.128066 | 7.11479 | fail |  |  |
| rb85.hyperfine_constant.6d5_2.allegrini-brandenberger15-b | -0.41 MHz | 0.410000 | 1.13607 | 1.54607 | 3.77090 | fail |  |  |
| rb85.hyperfine_constant.6p1_2.allegrini-feiertag73-a | 39.11 MHz | 0.0300000 | 38.6234 | -0.486550 | 16.2183 | fail |  |  |
| rb85.hyperfine_constant.6p1_2.allegrini-glaser20-a | 39.47 MHz | 0.0320000 | 38.6234 | -0.846550 | 26.4547 | fail |  |  |
| rb85.hyperfine_constant.6p1_2.allegrini-shiner07-a | 39.123 MHz | 0.00900000 | 38.6234 | -0.499550 | 55.5056 | fail |  |  |
| rb85.hyperfine_constant.6p1_2.allegrini-wa-a | 39.122 MHz | 0.00900000 | 38.6234 | -0.498550 | 55.3944 | fail |  |  |
| rb85.hyperfine_constant.6p1_2.glaser2019-a | 39.47 MHz | 0.500000 | 38.6234 | -0.846550 | 1.69310 | pass |  |  |
| rb85.hyperfine_constant.6p3_2.allegrini-aiv77-a | 8.179 MHz | 0.0120000 | 8.05145 | -0.127547 | 10.6289 | fail |  |  |
| rb85.hyperfine_constant.6p3_2.allegrini-aiv77-b | 8.19 MHz | 0.0490000 | 7.83774 | -0.352255 | 7.18888 | fail |  |  |
| rb85.hyperfine_constant.6p3_2.allegrini-glaser20-a | 8.1667 MHz | 0.00940000 | 8.05145 | -0.115247 | 12.2603 | fail |  |  |
| rb85.hyperfine_constant.6p3_2.allegrini-glaser20-b | 8.126 MHz | 0.0540000 | 7.83774 | -0.288255 | 5.33806 | fail |  |  |
| rb85.hyperfine_constant.6p3_2.allegrini-wa-a | 8.171 MHz | 0.00700000 | 8.05145 | -0.119547 | 17.0781 | fail |  |  |
| rb85.hyperfine_constant.6p3_2.allegrini-wa-b | 8.161 MHz | 0.0360000 | 7.83774 | -0.323255 | 8.97931 | fail |  |  |
| rb85.hyperfine_constant.6p3_2.allegrini-zhang17-a | 8.22 MHz | 0.00300000 | 8.05145 | -0.168547 | 56.1822 | fail |  |  |
| rb85.hyperfine_constant.6p3_2.allegrini-zhang17-b | 5.148 MHz | 0.00300000 | 7.83774 | 2.68974 | 896.582 | info |  |  |
| rb85.hyperfine_constant.6p3_2.glaser2019-a | 8.174 MHz | 0.119000 | 8.05145 | -0.122547 | 1.02980 | pass |  |  |
| rb85.hyperfine_constant.6p3_2.glaser2019-b | 8.113 MHz | 0.119000 | 7.83774 | -0.275255 | 2.31307 | pass |  |  |
| rb85.hyperfine_constant.6s1_2.allegrini-mclaughlin22-a | 239.057 MHz | 0.0100000 | 240.079 | 1.02204 | 102.204 | fail |  |  |
| rb85.hyperfine_constant.6s1_2.allegrini-orson21-a | 234 MHz | 30.0000 | 240.079 | 6.07904 | 0.202635 | pass |  |  |
| rb85.hyperfine_constant.6s1_2.allegrini-wa-a | 239.069 MHz | 0.0260000 | 240.079 | 1.01004 | 38.8476 | fail |  |  |
| rb85.hyperfine_constant.6s1_2.perezgalvan2008 | 239.18 MHz | 0.0300000 | 240.079 | 0.899038 | 29.9679 | fail |  |  |
| rb85.hyperfine_constant.7d3_2.allegrini-hogervorst75-a | 1.34 MHz | 0.0100000 | 1.19397 | -0.146031 | 14.6031 | fail |  |  |
| rb85.hyperfine_constant.7d3_2.allegrini-otto02-a | 1.4 MHz | 0.100000 | 1.19397 | -0.206031 | 2.06031 | pass |  |  |
| rb85.hyperfine_constant.7d3_2.allegrini-vws91a-a | 1.415 MHz | 0.0300000 | 1.19397 | -0.221031 | 7.36771 | fail |  |  |
| rb85.hyperfine_constant.7d3_2.allegrini-vws91a-b | 0.31 MHz | 0.0600000 | 0.462373 | 0.152373 | 2.53954 | pass |  |  |
| rb85.hyperfine_constant.7d3_2.allegrini-wa-a | 1.35 MHz | 0.0200000 | 1.19397 | -0.156031 | 7.80156 | fail |  |  |
| rb85.hyperfine_constant.7d5_2.allegrini-hogervorst75-a | -0.55 MHz | 0.100000 | -0.531660 | 0.0183403 | 0.183403 | pass |  |  |
| rb85.hyperfine_constant.7p1_2.allegrini-feiertag73-a | 17.68 MHz | 0.0800000 | 17.4437 | -0.236300 | 2.95375 | pass |  |  |
| rb85.hyperfine_constant.7p3_2.allegrini-bucka61-a | 3.71 MHz | 0.0100000 | 3.64379 | -0.0662063 | 6.62063 | fail |  |  |
| rb85.hyperfine_constant.7p3_2.allegrini-bucka61-b | 3.68 MHz | 0.0800000 | 3.51170 | -0.168304 | 2.10379 | pass |  |  |
| rb85.hyperfine_constant.7s1_2.allegrini-barmes13-a | 94.6807 MHz | 0.00370000 | 94.4677 | -0.212979 | 57.5619 | fail |  |  |
| rb85.hyperfine_constant.7s1_2.allegrini-chui05-a | 94.658 MHz | 0.0190000 | 94.4677 | -0.190279 | 10.0147 | fail |  |  |
| rb85.hyperfine_constant.7s1_2.allegrini-krishna05-a | 94.085 MHz | 0.0180000 | 94.4677 | 0.382721 | 21.2623 | info |  |  |
| rb85.hyperfine_constant.7s1_2.allegrini-morgenweg14-a | 94.684 MHz | 0.00200000 | 94.4677 | -0.216279 | 108.139 | fail |  |  |
| rb85.hyperfine_constant.7s1_2.allegrini-snadden96-a | 94.7 MHz | 0.100000 | 94.4677 | -0.232279 | 2.32279 | pass |  |  |
| rb85.hyperfine_constant.7s1_2.allegrini-wa-a | 94.6813 MHz | 0.00150000 | 94.4677 | -0.213579 | 142.386 | fail |  |  |
| rb85.hyperfine_constant.7s1_2.gomez2004 | 94.2 MHz | 0.600000 | 94.4677 | 0.267721 | 0.446202 | pass |  |  |
| rb85.hyperfine_constant.7s1_2.morzynski2013 | 94678.4 kHz | 2.30000 | 94467.7 | -210.679 | 91.5995 | fail |  |  |
| rb85.hyperfine_constant.8d3_2.allegrini-hogervorst75-a | 0.84 MHz | 0.0100000 | 0.737131 | -0.102869 | 10.2869 | fail |  |  |
| rb85.hyperfine_constant.8d3_2.allegrini-vwlk93-a | 0.879 MHz | 0.00800000 | 0.737131 | -0.141869 | 17.7337 | fail |  |  |
| rb85.hyperfine_constant.8d3_2.allegrini-vwlk93-b | 0.15 MHz | 0.0200000 | 0.285459 | 0.135459 | 6.77294 | fail |  |  |
| rb85.hyperfine_constant.8d3_2.allegrini-wa-a | 0.864 MHz | 0.0190000 | 0.737131 | -0.126869 | 6.67734 | fail |  |  |
| rb85.hyperfine_constant.8d5_2.allegrini-hogervorst75-a | -0.35 MHz | 0.0700000 | -0.328251 | 0.0217487 | 0.310696 | pass |  |  |
| rb85.hyperfine_constant.8p3_2.allegrini-zuputlitz68-a | 1.99 MHz | 0.0200000 | 1.94470 | -0.0452964 | 2.26482 | pass |  |  |
| rb85.hyperfine_constant.8p3_2.allegrini-zuputlitz68-b | 1.98 MHz | 0.120000 | 1.87420 | -0.105797 | 0.881642 | pass |  |  |
| rb85.hyperfine_constant.8s1_2.allegrini-gupta73-a | 45.2 MHz | 2.00000 | 47.0344 | 1.83444 | 0.917219 | pass |  |  |
| rb85.hyperfine_constant.8s1_2.allegrini-otto02-a | 47.1 MHz | 2.00000 | 47.0344 | -0.0655626 | 0.0327813 | pass |  |  |
| rb85.hyperfine_constant.8s1_2.allegrini-wa-a | 46.1 MHz | 1.40000 | 47.0344 | 0.934437 | 0.667455 | pass |  |  |
| rb85.hyperfine_constant.9d3_2.allegrini-km94-a | 0.561 MHz | 0.0110000 | 0.485960 | -0.0750402 | 6.82184 | fail |  |  |
| rb85.hyperfine_constant.9d3_2.allegrini-km94-b | 0.2 MHz | 0.0300000 | 0.188191 | -0.0118088 | 0.393626 | pass |  |  |
| rb85.hyperfine_constant.9s1_2.allegrini-otto02-a | 33.5 MHz | 1.50000 | 26.7667 | -6.73328 | 4.48886 | fail |  |  |
| rb85.hyperfine_constant.9s1_2.allegrini-sw79-a | 30 MHz | 2.00000 | 26.7667 | -3.23328 | 1.61664 | pass |  |  |
| rb85.hyperfine_constant.9s1_2.allegrini-wa-a | 32.2 MHz | 1.20000 | 26.7667 | -5.43328 | 4.52774 | fail |  |  |
| rb87.hyperfine_constant.10d3_2.allegrini-gkm91-a | 1.315 MHz | 0.0170000 | 1.14181 | -0.173195 | 10.1879 | fail |  |  |
| rb87.hyperfine_constant.10d3_2.allegrini-gkm91-b | 0.07 MHz | 0.0110000 | 0.0631098 | -0.00689021 | 0.626383 | pass |  |  |
| rb87.hyperfine_constant.10d5_2.allegrini-gkm87-a | -0.51 MHz | 0.0100000 | -0.508418 | 0.00158234 | 0.158234 | pass |  |  |
| rb87.hyperfine_constant.10d5_2.allegrini-gkm87-b | 0.098 MHz | 0.0110000 | 0.0876114 | -0.0103886 | 0.944419 | pass |  |  |
| rb87.hyperfine_constant.10p3_2.allegrini-bhs76b-a | 2.6 MHz | 0.0800000 | 2.52998 | -0.0700186 | 0.875232 | pass |  |  |
| rb87.hyperfine_constant.10s1_2.allegrini-ftg77-a | 56.3 MHz | 0.200000 | 56.4864 | 0.186441 | 0.932203 | pass |  |  |
| rb87.hyperfine_constant.10s1_2.allegrini-otto02-a | 56.1 MHz | 2.30000 | 56.4864 | 0.386441 | 0.168018 | pass |  |  |
| rb87.hyperfine_constant.10s1_2.allegrini-sw79-a | 70 MHz | 3.00000 | 56.4864 | -13.5136 | 4.50452 | fail |  |  |
| rb87.hyperfine_constant.11d3_2.allegrini-gkm91-a | 0.955 MHz | 0.0110000 | 0.823486 | -0.131514 | 11.9558 | fail |  |  |
| rb87.hyperfine_constant.11d3_2.allegrini-gkm91-b | 0.049 MHz | 0.00600000 | 0.0455156 | -0.00348435 | 0.580725 | pass |  |  |
| rb87.hyperfine_constant.11d5_2.allegrini-gkm89-a | -0.361 MHz | 0.00700000 | -0.366690 | -0.00568995 | 0.812850 | pass |  |  |
| rb87.hyperfine_constant.11d5_2.allegrini-gkm89-b | 0.071 MHz | 0.0110000 | 0.0631886 | -0.00781137 | 0.710124 | pass |  |  |
| rb87.hyperfine_constant.11s1_2.allegrini-ftg77-a | 37.4 MHz | 0.300000 | 37.5371 | 0.137112 | 0.457040 | pass |  |  |
| rb87.hyperfine_constant.11s1_2.allegrini-otto02-a | 37.2 MHz | 3.50000 | 37.5371 | 0.337112 | 0.0963177 | pass |  |  |
| rb87.hyperfine_constant.11s1_2.allegrini-sw79-a | 54 MHz | 10.0000 | 37.5371 | -16.4629 | 1.64629 | pass |  |  |
| rb87.hyperfine_constant.11s1_2.farley1977 | 37.4 MHz | 0.300000 | 37.5371 | 0.137112 | 0.457040 | pass |  |  |
| rb87.hyperfine_constant.12d3_2.allegrini-gkm91-a | 0.715 MHz | 0.0120000 | 0.613180 | -0.101820 | 8.48504 | fail |  |  |
| rb87.hyperfine_constant.12d3_2.allegrini-gkm91-b | 0.037 MHz | 0.00800000 | 0.0338916 | -0.00310838 | 0.388547 | pass |  |  |
| rb87.hyperfine_constant.12d5_2.allegrini-gkm89-a | -0.266 MHz | 0.00900000 | -0.273051 | -0.00705117 | 0.783463 | pass |  |  |
| rb87.hyperfine_constant.12d5_2.allegrini-gkm89-b | 0.063 MHz | 0.0140000 | 0.0470526 | -0.0159474 | 1.13910 | pass |  |  |
| rb87.hyperfine_constant.12s1_2.allegrini-sw79-a | 27 MHz | 8.00000 | 26.2031 | -0.796941 | 0.0996176 | pass |  |  |
| rb87.hyperfine_constant.13d5_2.allegrini-gkm89-a | -0.2 MHz | 0.0100000 | -0.208739 | -0.00873918 | 0.873918 | pass |  |  |
| rb87.hyperfine_constant.13d5_2.allegrini-gkm89-b | 0.05 MHz | 0.0200000 | 0.0359703 | -0.0140297 | 0.701486 | pass |  |  |
| rb87.hyperfine_constant.13s1_2.allegrini-sw79-a | 23 MHz | 8.00000 | 19.0108 | -3.98916 | 0.498645 | pass |  |  |
| rb87.hyperfine_constant.4d3_2.allegrini-lam80-a | 25.1 MHz | 0.900000 | 22.1972 | -2.90276 | 3.22528 | fail |  |  |
| rb87.hyperfine_constant.4d3_2.allegrini-moon09-a | 24.75 MHz | 0.120000 | 22.1972 | -2.55276 | 21.2730 | fail |  |  |
| rb87.hyperfine_constant.4d3_2.allegrini-moon09-b | 2.19 MHz | 0.110000 | 1.83814 | -0.351863 | 3.19876 | fail |  |  |
| rb87.hyperfine_constant.4d5_2.allegrini-lam80-a | -16.9 MHz | 0.600000 | -14.6833 | 2.21669 | 3.69448 | fail |  |  |
| rb87.hyperfine_constant.4d5_2.allegrini-leemoon15-a | -16.779 MHz | 0.00600000 | -14.6833 | 2.09569 | 349.282 | fail |  |  |
| rb87.hyperfine_constant.4d5_2.allegrini-leemoon15-b | 4.112 MHz | 0.0520000 | 2.66690 | -1.44510 | 27.7904 | info |  |  |
| rb87.hyperfine_constant.4d5_2.allegrini-leemoonsuh07-a | -16.747 MHz | 0.0100000 | -14.6833 | 2.06369 | 206.369 | fail |  |  |
| rb87.hyperfine_constant.4d5_2.allegrini-leemoonsuh07-b | 4.149 MHz | 0.0590000 | 2.66690 | -1.48210 | 25.1204 | fail |  |  |
| rb87.hyperfine_constant.4d5_2.allegrini-wa-a | -16.786 MHz | 0.0100000 | -14.6833 | 2.10269 | 210.269 | fail |  |  |
| rb87.hyperfine_constant.4d5_2.allegrini-wa-b | 3.82 MHz | 0.160000 | 2.66690 | -1.15310 | 7.20689 | fail |  |  |
| rb87.hyperfine_constant.4d5_2.allegrini-wang14b-a | -16.801 MHz | 0.00500000 | -14.6833 | 2.11769 | 423.538 | fail |  |  |
| rb87.hyperfine_constant.4d5_2.allegrini-wang14b-b | 3.645 MHz | 0.0300000 | 2.66690 | -0.978103 | 32.6034 | info |  |  |
| rb87.hyperfine_constant.5d2d3_2.safronova2011 | 14.43 MHz | 0.230000 | 13.0386 | -1.39135 | 6.04937 | fail |  |  |
| rb87.hyperfine_constant.5d2d5_2.safronova2011 | -7.44 MHz | 0.100000 | -6.69148 | 0.748516 | 7.48516 | fail |  |  |
| rb87.hyperfine_constant.5d3_2.allegrini-gabbanini99-a | 14.64 MHz | 0.300000 | 13.0386 | -1.60135 | 5.33785 | fail |  |  |
| rb87.hyperfine_constant.5d3_2.allegrini-gabbanini99-b | 0.8 MHz | 0.800000 | 0.811824 | 0.0118242 | 0.0147803 | pass |  |  |
| rb87.hyperfine_constant.5d3_2.allegrini-nez93-a | 14.4303 MHz | 0.000500000 | 13.0386 | -1.39165 | 2783.31 | fail |  |  |
| rb87.hyperfine_constant.5d3_2.allegrini-nez93-b | 0.932 MHz | 0.00170000 | 0.811824 | -0.120176 | 70.6916 | fail |  |  |
| rb87.hyperfine_constant.5d5_2.allegrini-gabbanini99-a | -7.51 MHz | 0.280000 | -6.69148 | 0.818516 | 2.92327 | pass |  |  |
| rb87.hyperfine_constant.5d5_2.allegrini-gabbanini99-b | 2.7 MHz | 2.40000 | 1.14916 | -1.55084 | 0.646182 | pass |  |  |
| rb87.hyperfine_constant.5d5_2.allegrini-grove95-a | -7.45 MHz | 0.210000 | -6.69148 | 0.758516 | 3.61198 | fail |  |  |
| rb87.hyperfine_constant.5d5_2.allegrini-grove95-b | 0.462 MHz | 1.08800 | 1.14916 | 0.687163 | 0.631584 | pass |  |  |
| rb87.hyperfine_constant.5d5_2.allegrini-nez93-a | -7.4605 MHz | 0.000300000 | -6.69148 | 0.769016 | 2563.39 | fail |  |  |
| rb87.hyperfine_constant.5d5_2.allegrini-nez93-b | 1.2713 MHz | 0.00200000 | 1.14916 | -0.122137 | 61.0686 | fail |  |  |
| rb87.hyperfine_constant.5p1_2.allegrini-banerjee04-a | 406.147 MHz | 0.0150000 | 402.290 | -3.85697 | 257.131 | info |  |  |
| rb87.hyperfine_constant.5p1_2.allegrini-barwood91-a | 408.328 MHz | 0.0150000 | 402.290 | -6.03797 | 402.531 | info |  |  |
| rb87.hyperfine_constant.5p1_2.allegrini-beacham71-a | 406.2 MHz | 0.800000 | 402.290 | -3.90997 | 4.88746 | fail |  |  |
| rb87.hyperfine_constant.5p1_2.allegrini-das06a-a | 406.119 MHz | 0.00700000 | 402.290 | -3.82897 | 546.995 | info |  |  |
| rb87.hyperfine_constant.5p1_2.allegrini-maric08-a | 408.33 MHz | 0.0560000 | 402.290 | -6.03997 | 107.857 | info |  |  |
| rb87.hyperfine_constant.5p1_2.allegrini-neuzner15-a | 408.3 MHz | 0.100000 | 402.290 | -6.00997 | 60.0997 | info |  |  |
| rb87.hyperfine_constant.5p1_2.allegrini-wa-a | 406.48 MHz | 0.330000 | 402.290 | -4.18997 | 12.6969 | fail |  |  |
| rb87.hyperfine_constant.5p1_2.rupasinghe2022 | 407.75 MHz | 0.500000 | 402.290 | -5.45997 | 10.9199 | fail |  |  |
| rb87.hyperfine_constant.5p1_2.steck | 407.25 MHz | 0.630000 | 402.290 | -4.95997 | 7.87297 | fail |  |  |
| rb87.hyperfine_constant.5p2p3_2.safronova2011 | 84.845 MHz | 0.0550000 | 83.3839 | -1.46105 | 26.5645 | fail |  |  |
| rb87.hyperfine_constant.5p3_2.allegrini-barwood91-a | 84.676 MHz | 0.0280000 | 83.3839 | -1.29205 | 46.1446 | fail |  |  |
| rb87.hyperfine_constant.5p3_2.allegrini-barwood91-b | 12.475 MHz | 0.0280000 | 11.8896 | -0.585405 | 20.9073 | fail |  |  |
| rb87.hyperfine_constant.5p3_2.allegrini-chang17-a | 84.745 MHz | 0.00600000 | 83.3839 | -1.36105 | 226.842 | fail |  |  |
| rb87.hyperfine_constant.5p3_2.allegrini-chang17-b | 12.528 MHz | 0.0100000 | 11.8896 | -0.638405 | 63.8405 | fail |  |  |
| rb87.hyperfine_constant.5p3_2.allegrini-das08-a | 84.72 MHz | 0.00160000 | 83.3839 | -1.33605 | 835.031 | fail |  |  |
| rb87.hyperfine_constant.5p3_2.allegrini-das08-b | 12.497 MHz | 0.00350000 | 11.8896 | -0.607405 | 173.544 | fail |  |  |
| rb87.hyperfine_constant.5p3_2.allegrini-gerginov09-a | 84.7189 MHz | 0.00220000 | 83.3839 | -1.33495 | 606.795 | fail |  |  |
| rb87.hyperfine_constant.5p3_2.allegrini-gerginov09-b | 12.4942 MHz | 0.00430000 | 11.8896 | -0.604605 | 140.606 | fail |  |  |
| rb87.hyperfine_constant.5p3_2.allegrini-thibault81b-a | 84.29 MHz | 0.500000 | 83.3839 | -0.906050 | 1.81210 | pass |  |  |
| rb87.hyperfine_constant.5p3_2.allegrini-thibault81b-b | 12.2 MHz | 2.00000 | 11.8896 | -0.310405 | 0.155203 | pass |  |  |
| rb87.hyperfine_constant.5p3_2.allegrini-wa-a | 84.72 MHz | 0.00300000 | 83.3839 | -1.33605 | 445.350 | fail |  |  |
| rb87.hyperfine_constant.5p3_2.allegrini-wa-b | 12.497 MHz | 0.00200000 | 11.8896 | -0.607405 | 303.703 | fail |  |  |
| rb87.hyperfine_constant.5p3_2.allegrini-ye96-a | 84.7185 MHz | 0.00200000 | 83.3839 | -1.33455 | 667.275 | fail |  |  |
| rb87.hyperfine_constant.5p3_2.allegrini-ye96-b | 12.4965 MHz | 0.00370000 | 11.8896 | -0.606905 | 164.028 | fail |  |  |
| rb87.hyperfine_constant.5p3_2.steck-a | 84.7185 MHz | 0.00200000 | 83.3839 | -1.33455 | 667.275 | fail |  |  |
| rb87.hyperfine_constant.5p3_2.steck-b | 12.4965 MHz | 0.00370000 | 11.8896 | -0.606905 | 164.028 | fail |  |  |
| rb87.hyperfine_constant.5s1_2.allegrini-barwood91-a | 3417.33 MHz | 0.00700000 | 3443.27 | 25.9387 | 3705.53 | fail |  |  |
| rb87.hyperfine_constant.5s1_2.allegrini-cctf12-a | 3417.341305452156 MHz | 4.00000e-12 | 3443.27 | 25.9274 | 6.48185e12 | fail |  |  |
| rb87.hyperfine_constant.5s1_2.allegrini-duong93-a | 3417.3415 MHz | 0.000500000 | 3443.27 | 25.9272 | 51854.4 | fail |  |  |
| rb87.hyperfine_constant.5s1_2.allegrini-guena14-a | 3417.341305452156 MHz | 3.00000e-12 | 3443.27 | 25.9274 | 8.64247e12 | fail |  |  |
| rb87.hyperfine_constant.5s1_2.allegrini-ovch15-a | 3417.341305452154 MHz | 2.00000e-12 | 3443.27 | 25.9274 | 1.29637e13 | fail |  |  |
| rb87.hyperfine_constant.5s1_2.allegrini-shiner07-a | 3417.353 MHz | 0.0190000 | 3443.27 | 25.9157 | 1363.99 | fail |  |  |
| rb87.hyperfine_constant.5s1_2.allegrini-wa-a | 3417.3413054521548 MHz | 1.50000e-12 | 3443.27 | 25.9274 | 1.72849e13 | fail |  |  |
| rb87.hyperfine_constant.5s1_2.steck | 3.417341305452145 GHz | 4.50000e-14 | 3.44327 | 0.0259274 | 5.76165e11 | fail |  |  |
| rb87.hyperfine_constant.6d3_2.allegrini-st75-a | 7.84 MHz | 0.0500000 | 7.16140 | -0.678603 | 13.5721 | fail |  |  |
| rb87.hyperfine_constant.6d3_2.allegrini-st75-b | 0.53 MHz | 0.0600000 | 0.395824 | -0.134176 | 2.23626 | pass |  |  |
| rb87.hyperfine_constant.6d5_2.allegrini-brandenberger15-a | -3.61 MHz | 0.0600000 | -3.18886 | 0.421141 | 7.01901 | fail |  |  |
| rb87.hyperfine_constant.6d5_2.allegrini-brandenberger15-b | -0.2 MHz | 0.200000 | 0.549510 | 0.749510 | 3.74755 | fail |  |  |
| rb87.hyperfine_constant.6d5_2.allegrini-hogervorst75-a | -3.4 MHz | 0.500000 | -3.18886 | 0.211141 | 0.422282 | pass |  |  |
| rb87.hyperfine_constant.6p1_2.allegrini-feiertag73-a | 132.56 MHz | 0.0300000 | 130.894 | -1.66614 | 55.5381 | fail |  |  |
| rb87.hyperfine_constant.6p1_2.allegrini-glaser20-a | 133.24 MHz | 0.280000 | 130.894 | -2.34614 | 8.37908 | fail |  |  |
| rb87.hyperfine_constant.6p1_2.allegrini-nyakango20-a | 132.583 MHz | 0.141000 | 130.894 | -1.68914 | 11.9797 | fail |  |  |
| rb87.hyperfine_constant.6p1_2.allegrini-shiner07-a | 132.559 MHz | 0.0130000 | 130.894 | -1.66514 | 128.088 | fail |  |  |
| rb87.hyperfine_constant.6p1_2.allegrini-wa-a | 132.569 MHz | 0.00900000 | 130.894 | -1.67514 | 186.127 | fail |  |  |
| rb87.hyperfine_constant.6p1_2.glaser2019-a | 132.83 MHz | 0.500000 | 130.894 | -1.93614 | 3.87228 | fail |  |  |
| rb87.hyperfine_constant.6p3_2.allegrini-aiv77-a | 27.7 MHz | 0.0170000 | 27.2862 | -0.413790 | 24.3406 | fail |  |  |
| rb87.hyperfine_constant.6p3_2.allegrini-aiv77-b | 3.953 MHz | 0.0240000 | 3.79108 | -0.161923 | 6.74678 | fail |  |  |
| rb87.hyperfine_constant.6p3_2.allegrini-glaser20-a | 27.71 MHz | 0.0150000 | 27.2862 | -0.423790 | 28.2527 | fail |  |  |
| rb87.hyperfine_constant.6p3_2.allegrini-glaser20-b | 4.03 MHz | 0.0420000 | 3.79108 | -0.238923 | 5.68863 | fail |  |  |
| rb87.hyperfine_constant.6p3_2.allegrini-wa-a | 27.706 MHz | 0.0110000 | 27.2862 | -0.419790 | 38.1627 | fail |  |  |
| rb87.hyperfine_constant.6p3_2.allegrini-wa-b | 3.972 MHz | 0.0330000 | 3.79108 | -0.180923 | 5.48250 | fail |  |  |
| rb87.hyperfine_constant.6p3_2.glaser2019-a | 27.716 MHz | 0.108000 | 27.2862 | -0.429790 | 3.97954 | fail |  |  |
| rb87.hyperfine_constant.6p3_2.glaser2019-b | 3.983 MHz | 0.108000 | 3.79108 | -0.191923 | 1.77706 | pass |  |  |
| rb87.hyperfine_constant.6s1_2.allegrini-mclaughlin22-a | 807.341 MHz | 0.0150000 | 813.631 | 6.28988 | 419.325 | fail |  |  |
| rb87.hyperfine_constant.6s1_2.allegrini-orson21-a | 797 MHz | 30.0000 | 813.631 | 16.6309 | 0.554363 | pass |  |  |
| rb87.hyperfine_constant.6s1_2.allegrini-wa-a | 807.35 MHz | 0.0400000 | 813.631 | 6.28088 | 157.022 | fail |  |  |
| rb87.hyperfine_constant.6s1_2.perezgalvan2008 | 807.66 MHz | 0.0800000 | 813.631 | 5.97088 | 74.6360 | fail |  |  |
| rb87.hyperfine_constant.7d3_2.allegrini-otto02-a | 4.69 MHz | 0.230000 | 4.04659 | -0.643413 | 2.79745 | pass |  |  |
| rb87.hyperfine_constant.7d3_2.allegrini-st75-a | 4.53 MHz | 0.0300000 | 4.04659 | -0.483413 | 16.1138 | fail |  |  |
| rb87.hyperfine_constant.7d3_2.allegrini-st75-b | 0.26 MHz | 0.0400000 | 0.223663 | -0.0363373 | 0.908433 | pass |  |  |
| rb87.hyperfine_constant.7d5_2.allegrini-hogervorst75-a | -2 MHz | 0.300000 | -1.80174 | 0.198265 | 0.660882 | pass |  |  |
| rb87.hyperfine_constant.7d5_2.allegrini-otto02-a | -1.85 MHz | 0.800000 | -1.80174 | 0.0482645 | 0.0603307 | pass |  |  |
| rb87.hyperfine_constant.7d5_2.allegrini-wa-a | -1.98 MHz | 0.280000 | -1.80174 | 0.178265 | 0.636659 | pass |  |  |
| rb87.hyperfine_constant.7p1_2.allegrini-feiertag73-a | 59.92 MHz | 0.0900000 | 59.1162 | -0.803755 | 8.93061 | info |  |  |
| rb87.hyperfine_constant.7p2p1_2.safronova2011 | 59.32 MHz | 0.0300000 | 59.1162 | -0.203755 | 6.79183 | info |  |  |
| rb87.hyperfine_constant.7p3_2.allegrini-aiv77-a | 12.57 MHz | 0.0100000 | 12.3487 | -0.221260 | 22.1260 | fail |  |  |
| rb87.hyperfine_constant.7p3_2.allegrini-aiv77-b | 1.762 MHz | 0.0160000 | 1.69859 | -0.0634092 | 3.96308 | fail |  |  |
| rb87.hyperfine_constant.7s1_2.allegrini-barmes13-a | 319.7518 MHz | 0.00510000 | 320.152 | 0.400680 | 78.5647 | fail |  |  |
| rb87.hyperfine_constant.7s1_2.allegrini-chui05-a | 319.759 MHz | 0.0280000 | 320.152 | 0.393480 | 14.0529 | fail |  |  |
| rb87.hyperfine_constant.7s1_2.allegrini-krishna05-a | 319.174 MHz | 0.0450000 | 320.152 | 0.978480 | 21.7440 | info |  |  |
| rb87.hyperfine_constant.7s1_2.allegrini-marian05-a | 319.702 MHz | 0.0650000 | 320.152 | 0.450480 | 6.93046 | fail |  |  |
| rb87.hyperfine_constant.7s1_2.allegrini-morgenweg14-a | 319.762 MHz | 0.00600000 | 320.152 | 0.390480 | 65.0800 | fail |  |  |
| rb87.hyperfine_constant.7s1_2.allegrini-snadden96-a | 319.7 MHz | 0.100000 | 320.152 | 0.452480 | 4.52480 | fail |  |  |
| rb87.hyperfine_constant.7s1_2.allegrini-wa-a | 319.75 MHz | 0.00200000 | 320.152 | 0.402480 | 201.240 | fail |  |  |
| rb87.hyperfine_constant.7s1_2.morzynski2013 | 319747.9 kHz | 2.30000 | 320152 | 404.580 | 175.904 | fail |  |  |
| rb87.hyperfine_constant.8d3_2.allegrini-bhs76b-a | 2.84 MHz | 0.0150000 | 2.49834 | -0.341658 | 22.7772 | fail |  |  |
| rb87.hyperfine_constant.8d3_2.allegrini-bhs76b-b | 0.17 MHz | 0.0200000 | 0.138088 | -0.0319118 | 1.59559 | pass |  |  |
| rb87.hyperfine_constant.8d5_2.allegrini-hogervorst75-a | -1.2 MHz | 0.150000 | -1.11238 | 0.0876165 | 0.584110 | pass |  |  |
| rb87.hyperfine_constant.8d5_2.allegrini-otto02-a | -1 MHz | 0.130000 | -1.11238 | -0.112383 | 0.864488 | pass |  |  |
| rb87.hyperfine_constant.8d5_2.allegrini-wa-a | -1.09 MHz | 0.100000 | -1.11238 | -0.0223835 | 0.223835 | pass |  |  |
| rb87.hyperfine_constant.8p1_2.allegrini-tfg75-a | 32.12 MHz | 0.110000 | 31.4984 | -0.621579 | 5.65072 | fail |  |  |
| rb87.hyperfine_constant.8p3_2.allegrini-aiv77-a | 6.739 MHz | 0.0150000 | 6.59056 | -0.148441 | 9.89604 | fail |  |  |
| rb87.hyperfine_constant.8p3_2.allegrini-aiv77-b | 0.935 MHz | 0.0220000 | 0.906543 | -0.0284570 | 1.29350 | pass |  |  |
| rb87.hyperfine_constant.8s1_2.allegrini-otto02-a | 159.3 MHz | 3.00000 | 159.398 | 0.0983284 | 0.0327761 | pass |  |  |
| rb87.hyperfine_constant.8s1_2.allegrini-tg75-a | 159.2 MHz | 1.50000 | 159.398 | 0.198328 | 0.132219 | pass |  |  |
| rb87.hyperfine_constant.8s1_2.allegrini-wa-a | 159.2 MHz | 1.30000 | 159.398 | 0.198328 | 0.152560 | pass |  |  |
| rb87.hyperfine_constant.9d3_2.allegrini-bhs76b-a | 1.9 MHz | 0.0100000 | 1.64708 | -0.252923 | 25.2923 | fail |  |  |
| rb87.hyperfine_constant.9d3_2.allegrini-bhs76b-b | 0.11 MHz | 0.0300000 | 0.0910372 | -0.0189628 | 0.632095 | pass |  |  |
| rb87.hyperfine_constant.9d3_2.allegrini-otto02-a | 2.01 MHz | 0.170000 | 1.64708 | -0.362923 | 2.13484 | pass |  |  |
| rb87.hyperfine_constant.9d5_2.allegrini-bhs76b-a | -0.8 MHz | 0.150000 | -0.733379 | 0.0666214 | 0.444143 | pass |  |  |
| rb87.hyperfine_constant.9d5_2.allegrini-gkm90-a | -0.74 MHz | 0.0120000 | -0.733379 | 0.00662143 | 0.551786 | pass |  |  |
| rb87.hyperfine_constant.9d5_2.allegrini-gkm90-b | 0.16 MHz | 0.0150000 | 0.126377 | -0.0336230 | 2.24153 | pass |  |  |
| rb87.hyperfine_constant.9p3_2.allegrini-bhs76b-a | 4.05 MHz | 0.0300000 | 3.92925 | -0.120747 | 4.02489 | fail |  |  |
| rb87.hyperfine_constant.9p3_2.allegrini-bhs76b-b | 0.55 MHz | 0.0300000 | 0.540476 | -0.00952431 | 0.317477 | pass |  |  |
| rb87.hyperfine_constant.9s1_2.allegrini-otto02-a | 91.6 MHz | 4.70000 | 90.7111 | -0.888895 | 0.189127 | pass |  |  |
| rb87.hyperfine_constant.9s1_2.allegrini-sw79-a | 106 MHz | 3.00000 | 90.7111 | -15.2889 | 5.09630 | fail |  |  |
| rb87.hyperfine_constant.9s1_2.allegrini-tg75-a | 90.9 MHz | 0.800000 | 90.7111 | -0.188895 | 0.236119 | pass |  |  |

## hyperfine_splitting

N = 17, median r = 7.27119, within 1: 3 (17.6%), within 3: 5 (29.4%), within 10: 10 (58.8%).

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| hyperfine_splitting | rel 0.0147919 | 0 | 0 | 6 | 11 | 0 | — |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| rb85.hyperfine_splitting.42p1_2.cardman2022 | 72.7 kHz | 0.600000 | 69.2513 | -3.44869 | 5.74781 | info |  |  |
| rb85.hyperfine_splitting.43p1_2.cardman2022 | 65.3 kHz | 0.600000 | 64.2284 | -1.07164 | 1.78606 | info |  |  |
| rb85.hyperfine_splitting.43s1_2.ramos2019 | 241.2 kHz | 0.600000 | 255.011 | 13.8106 | 23.0177 | info |  |  |
| rb85.hyperfine_splitting.44p1_2.cardman2022 | 60.1 kHz | 0.500000 | 59.6797 | -0.420328 | 0.840657 | info |  |  |
| rb85.hyperfine_splitting.44s1_2.ramos2019 | 223 kHz | 1.00000 | 236.745 | 13.7455 | 13.7455 | info |  |  |
| rb85.hyperfine_splitting.45s1_2.ramos2019 | 211 kHz | 2.00000 | 220.184 | 9.18385 | 4.59193 | info |  |  |
| rb85.hyperfine_splitting.46p1_2.cardman2022 | 54 kHz | 1.00000 | 51.7938 | -2.20625 | 2.20625 | info |  |  |
| rb85.hyperfine_splitting.46s1_2.ramos2019 | 196 kHz | 0.400000 | 205.132 | 9.13165 | 22.8291 | info |  |  |
| rb85.hyperfine_splitting.5p1_2.rupasinghe2022 | 362.37 MHz | 0.860000 | 356.117 | -6.25322 | 7.27119 | fail |  |  |
| rb85.hyperfine_splitting.5p1_2f2-f3.datar2017 | 361.53 MHz | 0.0780000 | 356.117 | -5.41322 | 69.4003 | fail |  |  |
| rb85.hyperfine_splitting.6p1_2f2-f3.glaser2019 | 118.4 MHz | 0.460000 | 115.870 | -2.52965 | 5.49924 | fail |  |  |
| rb85.hyperfine_splitting.6s1_2.perezgalvan2008 | 717.54 MHz | 0.100000 | 720.237 | 2.69711 | 26.9711 | fail |  |  |
| rb85.hyperfine_splitting.7s1_2.gomez2004 | 282.6 MHz | 1.60000 | 283.403 | 0.803163 | 0.501977 | pass |  |  |
| rb87.hyperfine_splitting.20s1_2.tauschinsky2013 | 7782 kHz | 57.1000 | 7607.64 | -174.360 | 3.05359 | fail |  |  |
| rb87.hyperfine_splitting.21s1_2.tauschinsky2013 | 6497 kHz | 40.1000 | 6400.35 | -96.6517 | 2.41027 | pass |  |  |
| rb87.hyperfine_splitting.22s1_2.tauschinsky2013 | 5442 kHz | 61.2000 | 5435.59 | -6.40926 | 0.104727 | pass |  |  |
| rb87.hyperfine_splitting.23s1_2.tauschinsky2013 | 4780 kHz | 106.000 | 4655.39 | -124.606 | 1.17553 | pass |  |  |
| rb87.hyperfine_splitting.24s1_2.tauschinsky2013 | 4229 kHz | 281.000 | 4017.65 | -211.349 | 0.752131 | pass |  |  |
| rb87.hyperfine_splitting.5p1_2.datar2017 | 816.68 MHz | 0.0380000 | 804.580 | -12.0999 | 318.419 | fail |  |  |
| rb87.hyperfine_splitting.5p1_2.rupasinghe2022 | 815.49 MHz | 1.00000 | 804.580 | -10.9099 | 10.9099 | fail |  |  |
| rb87.hyperfine_splitting.5p1_2f2-f1.banerjee2004 | 812.29 MHz | 0.0300000 | 804.580 | -7.70994 | 256.998 | fail |  |  |
| rb87.hyperfine_splitting.5p1_2f2-f1.barwood1991 | 816.66 MHz | 0.0300000 | 804.580 | -12.0799 | 402.665 | fail |  |  |
| rb87.hyperfine_splitting.5p1_2f2-f1.neuzner2015 | 816.6 MHz | 0.200000 | 804.580 | -12.0199 | 60.0997 | info |  |  |
| rb87.hyperfine_splitting.6p1_2f1-f2.glaser2019 | 265.15 MHz | 0.460000 | 261.788 | -3.36228 | 7.30931 | fail |  |  |
| rb87.hyperfine_splitting.6s1_2.perezgalvan2008 | 1615.32 MHz | 0.160000 | 1627.26 | 11.9418 | 74.6360 | fail |  |  |
| rb87.hyperfine_splitting.7s1_2.marian2005 | 639404 kHz | 130.000 | 640305 | 900.960 | 6.93046 | fail |  |  |

## ionization_energy

N = 3, median r = 2.80268, within 1: 1, within 3: 2, within 10: 3.

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ionization_energy | rel 2.21989e-8 | 3 | 0 | 0 | 0 | 0 | — |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| rb85.ionization_energy.5s1_2.johnson2010.m1 | 1010024719 MHz | 8.00000 | 1.01002e9 | 22.4215 | 2.80268 | pass | -2.38 | n/a |
| rb85.ionization_energy.5s1_2.johnson2010.m3 | 1010024717 MHz | 8.00000 | 1.01002e9 | 24.4215 | 3.05268 | fail | -2.13 | n/a |
| rb87.ionization_energy.5s1_2.steck | 33690.8048 cm^-1 | 0.000200000 | 33690.8 | 4.00000e-5 | 0.200000 | pass | -4.24 | n/a |

## isotope_shift

N = 5, median r = 663.208, within 1: 0, within 3: 0, within 10: 0.

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| isotope_shift | abs 10.2759 MHz | — | — | — | — | — | 0 |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| rb.isotope_shift.5s1_2-5p1_2.banerjee2002 | 77.586 MHz | 0.0700000 | 67.3101 | -10.2759 | 146.799 | fail |  |  |
| rb.isotope_shift.5s1_2-5p3_2.banerjee2002 | 77.94 MHz | 0.0500000 | 64.1162 | -13.8238 | 276.475 | fail |  |  |
| rb.isotope_shift.7s1_2.barmes2013 | 131533.2 kHz | 14.7900 | 121724 | -9808.85 | 663.208 | fail |  |  |
| rb87.isotope_shift.5s1_2-5p1_2.steck | 77.583 MHz | 0.0120000 | 67.3101 | -10.2729 | 856.079 | fail |  |  |
| rb87.isotope_shift.5s1_2-5p3_2.steck | 78.095 MHz | 0.0120000 | 64.1162 | -13.9788 | 1164.90 | fail |  |  |

## lande_g_factor

N = 2, median r = 226.278, within 1: 1, within 3: 1, within 10: 1.

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| g_factor | rel 5.34964e-6 | 0 | 2 | 0 | 0 | 0 | — |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| rb.g_factor.5p3_2.steck-gj | 1.3341 | 0.000200000 | 1.33411 | 6.43479e-6 | 0.0321739 | pass |  |  |
| rb.g_factor.5s1_2.steck-gj | 2.00233107 | 2.60000e-8 | 2.00232 | -1.17656e-5 | 452.525 | fail |  |  |

## radiative_lifetime

N = 31, median r = 1.23070, within 1: 15 (48.4%), within 3: 24 (77.4%), within 10: 31 (100.0%).

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| lifetime | rel 0.0138322 | 0 | 0 | 14 | 12 | 5 | — |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| rb.lifetime.4d3_2.safronova2011 | 86 ns | 6.00000 | 82.8325 | -3.16747 | 0.527912 | pass |  |  |
| rb.lifetime.4d5_2.safronova2011 | 94 ns | 6.00000 | 89.0711 | -4.92893 | 0.821488 | pass |  |  |
| rb.lifetime.5d3_2.safronova2011-tai | 205 ns | 40.0000 | 256.261 | 51.2606 | 1.28151 | pass |  |  |
| rb.lifetime.5p1_2.gutterres2002 | 27.75 ns | 0.0800000 | 27.5728 | -0.177242 | 2.21553 | pass |  |  |
| rb.lifetime.5p1_2.simsarian1998 | 27.64 ns | 0.0400000 | 27.5728 | -0.0672421 | 1.68105 | pass |  |  |
| rb.lifetime.5p1_2.steck | 27.679 ns | 0.0270000 | 27.5728 | -0.106242 | 3.93489 | fail |  |  |
| rb.lifetime.5p1_2.volz1996 | 27.7 ns | 0.0400000 | 27.5728 | -0.127242 | 3.18105 | fail |  |  |
| rb.lifetime.5p3_2.boesten1997 | 26.23 ns | 0.0600000 | 26.1758 | -0.0541811 | 0.903019 | pass |  |  |
| rb.lifetime.5p3_2.gomez2005-avg | 26.23 ns | 0.0900000 | 26.1758 | -0.0541811 | 0.602013 | pass |  |  |
| rb.lifetime.5p3_2.gutterres2002 | 26.25 ns | 0.0800000 | 26.1758 | -0.0741811 | 0.927264 | pass |  |  |
| rb.lifetime.5p3_2.simsarian1998 | 26.2 ns | 0.0900000 | 26.1758 | -0.0241811 | 0.268679 | pass |  |  |
| rb.lifetime.5p3_2.steck | 26.2348 ns | 0.00770000 | 26.1758 | -0.0589811 | 7.65989 | fail |  |  |
| rb.lifetime.5p3_2.volz1996 | 26.24 ns | 0.0400000 | 26.1758 | -0.0641811 | 1.60453 | pass |  |  |
| rb.lifetime.6d3_2.safronova2011 | 256 ns | 4.00000 | 261.634 | 5.63374 | 1.40843 | pass |  |  |
| rb.lifetime.6d3_2.vws1992 | 298 ns | 8.00000 | 261.634 | -36.3663 | 4.54578 | fail |  |  |
| rb.lifetime.6d5_2.safronova2011 | 249 ns | 5.00000 | 250.524 | 1.52428 | 0.304856 | pass |  |  |
| rb.lifetime.6p1_2.safronova2011 | 125 ns | 4.00000 | 123.271 | -1.72902 | 0.432255 | pass |  |  |
| rb.lifetime.6p3_2.safronova2011 | 112 ns | 3.00000 | 113.258 | 1.25762 | 0.419206 | pass |  |  |
| rb.lifetime.7d3_2.safronova2011 | 345 ns | 9.00000 | 338.903 | -6.09710 | 0.677455 | pass |  |  |
| rb.lifetime.7d5_2.safronova2011 | 325 ns | 22.0000 | 325.704 | 0.703510 | 0.0319777 | pass |  |  |
| rb.lifetime.7p1_2.safronova2011 | 272 ns | 15.0000 | 274.042 | 2.04184 | 0.136122 | pass |  |  |
| rb.lifetime.7p3_2.safronova2011 | 246 ns | 10.0000 | 252.650 | 6.65046 | 0.665046 | pass |  |  |
| rb.lifetime.8d3_2.safronova2011 | 515 ns | 30.0000 | 469.228 | -45.7715 | 1.52572 | pass |  |  |
| rb.lifetime.8d3_2.safronova2011-vws | 586 ns | 15.0000 | 469.228 | -116.772 | 7.78477 | fail |  |  |
| rb.lifetime.8d5_2.safronova2011 | 421 ns | 25.0000 | 454.021 | 33.0206 | 1.32082 | pass |  |  |
| rb.lifetime.8p3_2.safronova2011 | 400 ns | 80.0000 | 460.397 | 60.3969 | 0.754961 | pass |  |  |
| rb.lifetime.8s1_2.safronova2011 | 161 ns | 3.00000 | 159.727 | -1.27346 | 0.424488 | pass |  |  |
| rb.lifetime.9p3_2.safronova2011 | 665 ns | 40.0000 | 776.836 | 111.836 | 2.79591 | pass |  |  |
| rb.lifetime.9s1_2.safronova2011 | 253 ns | 14.0000 | 270.230 | 17.2298 | 1.23070 | pass |  |  |
| rb85.lifetime.7s1_2.gomez2004 | 88.07 ns | 0.400000 | 86.7035 | -1.36652 | 3.41629 | fail | 0.63 | -0.15 |
| rb87.lifetime.5d3_2.sheng2008 | 246.3 ns | 1.60000 | 256.260 | 9.95995 | 6.22497 | fail | -33.59 | -1.20 |

## reduced_e1

N = 2, median r = 2.93553, within 1: 0, within 3: 1, within 10: 2.

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| reduced_e1 | rel 0.00156774 | 0 | 0 | 2 | 0 | 0 | — |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| rb.reduced_e1.5s1_2-5p1_2.leonard2015-expavg | 4.233 a.u. | 0.00200000 | 4.24107 | 0.00806501 | 4.03251 | fail |  |  |
| rb.reduced_e1.5s1_2-5p3_2.leonard2015-expavg | 5.978 a.u. | 0.00400000 | 5.98535 | 0.00735423 | 1.83856 | pass |  |  |

## scalar_polarizability

N = 9, median r = 0.835412, within 1: 5, within 3: 8, within 10: 8.

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| polarizability | rel 0.00138076 | 0 | 0 | 7 | 2 | 0 | — |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| rb.polarizability.10s1_2.walls2001 | 1095310 a0^3 | 640.000 | 1.09384e6 | -1471.38 | 2.29902 | pass |  |  |
| rb.polarizability.5p1_2.gregoire2015 | 120.33 4 pi eps0 x Angstrom^3 | 0.0800000 | 118.287 | -2.04308 | 25.5385 | fail |  |  |
| rb.polarizability.5s1_2.hallzorn1974 | 329 a0^3 | 23.0000 | 319.231 | -9.76850 | 0.424718 | pass |  |  |
| rb.polarizability.5s1_2.molof1974 | 319 a0^3 | 6.00000 | 319.231 | 0.231496 | 0.0385827 | pass |  |  |
| rb.polarizability.5s1_2.steck | 0.0794 h Hz/(V/cm)^2 | 0.00160000 | 0.0794350 | 3.49628e-5 | 0.0218518 | pass |  |  |
| rb.polarizability.5s2s1_2.gregoire2015 | 47.39 4 pi eps0 x Angstrom^3 | 0.0800000 | 47.3052 | -0.0847729 | 1.05966 | pass |  |  |
| rb.polarizability.5s2s1_2.gregoire2015-au | 320.1 a.u. | 0.600000 | 319.231 | -0.868504 | 1.44751 | pass |  |  |
| rb.polarizability.9s1_2.walls2001 | 417040 a0^3 | 360.000 | 416739 | -300.748 | 0.835412 | pass |  |  |
| rb.polarizability.groundstate.holmgren2010 | 47.24 x10^-24 cm^3 | 0.436800 | 47.3052 | 0.0652271 | 0.149330 | pass |  |  |

## stark_polarizability

N = 6, median r = 1.75094, within 1: 2, within 3: 5, within 10: 6.

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| stark_polarizability | rel 0.00185796 | 0 | 0 | 4 | 2 | 0 | — |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| rb.stark_polarizability.10s1_2.alpha0.fredriksson1977 | 280 MHz/(kV/cm)^2 | 25.0000 | 272.049 | -7.95140 | 0.318056 | pass |  |  |
| rb.stark_polarizability.10s1_2.alpha0.walls2001 | 272.54 MHz/(kV/cm)^2 | 0.160000 | 272.049 | -0.491396 | 3.07122 | fail |  |  |
| rb.stark_polarizability.9s1_2.alpha0.fredriksson1977 | 102 MHz/(kV/cm)^2 | 9.00000 | 103.641 | 1.64062 | 0.182291 | pass |  |  |
| rb.stark_polarizability.9s1_2.alpha0.walls2001 | 103.77 MHz/(kV/cm)^2 | 0.0900000 | 103.641 | -0.129380 | 1.43756 | pass |  |  |
| rb85.stark_polarizability.10s1_2.alpha0.walls2001 | 272.57 MHz/(kV/cm)^2 | 0.220000 | 272.049 | -0.521396 | 2.36998 | pass |  |  |
| rb87.stark_polarizability.10s1_2.alpha0.walls2001 | 272.5 MHz/(kV/cm)^2 | 0.230000 | 272.025 | -0.474794 | 2.06432 | pass |  |  |

## tensor_polarizability

N = 1, median r = 0.295976, within 1: 1, within 3: 1, within 10: 1.

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| polarizability | rel 0.00583205 | 0 | 0 | 1 | 0 | 0 | — |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| rb.polarizability.5p3_2.steck-tensor | -0.0406 h Hz/(V/cm)^2 | 0.000800000 | -0.0408368 | -0.000236781 | 0.295976 | pass |  |  |

## transition_frequency

N = 45, median r = 445.406, within 1: 2 (4.4%), within 3: 12 (26.7%), within 10: 17 (37.8%).

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| transition_frequency | rel 6.77480e-8 | 45 | 0 | 0 | 0 | 0 | — |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| rb85.transition_frequency.5s1_2-100f7_2.johnson2010 | 1009695624 MHz | 8.00000 | 1.00970e9 | 26.5289 | 3.31611 | fail | -1.87 | n/a |
| rb85.transition_frequency.5s1_2-33f7_2.johnson2010 | 1007000764 MHz | 8.00000 | 1.00700e9 | 5.02777 | 0.628471 | pass | -4.55 | n/a |
| rb85.transition_frequency.5s1_2-35f7_2.johnson2010 | 1007336627 MHz | 8.00000 | 1.00734e9 | 16.6830 | 2.08537 | pass | -3.10 | n/a |
| rb85.transition_frequency.5s1_2-37f7_2.johnson2010 | 1007619503 MHz | 8.00000 | 1.00762e9 | 13.1332 | 1.64165 | pass | -3.54 | n/a |
| rb85.transition_frequency.5s1_2-40f7_2.johnson2010 | 1007966892 MHz | 8.00000 | 1.00797e9 | 15.1553 | 1.89442 | pass | -3.29 | n/a |
| rb85.transition_frequency.5s1_2-43f7_2.johnson2010 | 1008244119 MHz | 8.00000 | 1.00824e9 | 13.1896 | 1.64869 | pass | -3.53 | n/a |
| rb85.transition_frequency.5s1_2-46f7_2.johnson2010 | 1008468875 MHz | 8.00000 | 1.00847e9 | 14.5790 | 1.82237 | pass | -3.36 | n/a |
| rb85.transition_frequency.5s1_2-50f7_2.johnson2010 | 1008707917 MHz | 8.00000 | 1.00871e9 | 26.7075 | 3.33844 | fail | -1.84 | n/a |
| rb85.transition_frequency.5s1_2-55f7_2.johnson2010 | 1008936522 MHz | 8.00000 | 1.00894e9 | 21.9625 | 2.74531 | pass | -2.44 | n/a |
| rb85.transition_frequency.5s1_2-5p1_2.steck | 377.10738569 THz | 4.60000e-8 | 377.107 | 2.12381e-7 | 4.61699 | fail | 1033.76 | n/a |
| rb85.transition_frequency.5s1_2-5p3_2.steck | 384.230406373 THz | 1.40000e-8 | 384.230 | 8.94181e-9 | 0.638701 | pass | -3797.65 | n/a |
| rb85.transition_frequency.5s1_2-60f7_2.johnson2010 | 1009110376 MHz | 8.00000 | 1.00911e9 | 22.9140 | 2.86425 | pass | -2.32 | n/a |
| rb85.transition_frequency.5s1_2-65f7_2.johnson2010 | 1009245673 MHz | 8.00000 | 1.00925e9 | 16.6055 | 2.07568 | pass | -3.11 | n/a |
| rb85.transition_frequency.5s1_2-70f7_2.johnson2010 | 1009353011 MHz | 8.00000 | 1.00935e9 | 21.3136 | 2.66419 | pass | -2.52 | n/a |
| rb85.transition_frequency.5s1_2-80f7_2.johnson2010 | 1009510477 MHz | 8.00000 | 1.00951e9 | 17.4423 | 2.18028 | pass | -3.00 | n/a |
| rb85.transition_frequency.5s1_2-90f7_2.johnson2010 | 1009618416 MHz | 8.00000 | 1.00962e9 | 25.4554 | 3.18193 | fail | -2.00 | n/a |
| rb85.transition_frequency.5s1_2f2-6p1_2f2.glaser2019 | 710.96227673 THz | 4.50000e-7 | 710.962 | -0.000331011 | 735.580 | fail |  |  |
| rb85.transition_frequency.5s1_2f2-6p1_2f3.glaser2019 | 710.9623952 THz | 4.50000e-7 | 710.962 | -0.000333611 | 741.357 | fail |  |  |
| rb85.transition_frequency.5s1_2f2-6p3_2f1.glaser2019 | 713.285854135 THz | 1.80000e-8 | 713.286 | -0.000186267 | 10348.2 | fail |  |  |
| rb85.transition_frequency.5s1_2f2-6p3_2f2.glaser2019 | 713.285864366 THz | 1.80000e-8 | 713.286 | -0.000186665 | 10370.3 | fail |  |  |
| rb85.transition_frequency.5s1_2f2-6p3_2f3.glaser2019 | 713.285885399 THz | 1.80000e-8 | 713.286 | -0.000187071 | 10392.8 | fail |  |  |
| rb85.transition_frequency.5s1_2f3-5p1_2f3.banerjee2002 | 377106271.606 MHz | 0.0327000 | 3.77106e8 | 75.8226 | 2318.73 | fail |  |  |
| rb85.transition_frequency.5s1_2f3-6p1_2f2.glaser2019 | 710.9592422 THz | 4.50000e-7 | 710.959 | -0.000332214 | 738.253 | fail |  |  |
| rb85.transition_frequency.5s1_2f3-6p1_2f3.glaser2019 | 710.95936053 THz | 4.50000e-7 | 710.959 | -0.000334673 | 743.718 | fail |  |  |
| rb85.transition_frequency.5s1_2f3-6p3_2f2.glaser2019 | 713.282822529 THz | 1.60000e-8 | 713.283 | -0.000180561 | 11285.0 | fail |  |  |
| rb85.transition_frequency.5s1_2f3-6p3_2f3.glaser2019 | 713.282843436 THz | 1.60000e-8 | 713.283 | -0.000180840 | 11302.5 | fail |  |  |
| rb85.transition_frequency.5s1_2f3-6p3_2f4.glaser2019 | 713.282882547 THz | 1.60000e-8 | 713.283 | -0.000181475 | 11342.2 | fail |  |  |
| rb87.transition_frequency.5s1_2-5p1_2.steck | 377.10746338 THz | 1.10000e-8 | 377.107 | 1.05467e-7 | 9.58791 | fail | -2739.74 | n/a |
| rb87.transition_frequency.5s1_2f1-6p1_2f1.glaser2019 | 710.9648073 THz | 4.50000e-7 | 710.964 | -0.000455576 | 1012.39 | fail |  |  |
| rb87.transition_frequency.5s1_2f1-6p1_2f2.glaser2019 | 710.96507276 THz | 4.50000e-7 | 710.965 | -0.000459248 | 1020.55 | fail |  |  |
| rb87.transition_frequency.5s1_2f1-6p3_2f0.glaser2019 | 713.288419955 THz | 2.00000e-8 | 713.288 | -0.000310856 | 15542.8 | fail |  |  |
| rb87.transition_frequency.5s1_2f1-6p3_2f1.glaser2019 | 713.288442281 THz | 2.00000e-8 | 713.288 | -0.000309687 | 15484.3 | fail |  |  |
| rb87.transition_frequency.5s1_2f1-6p3_2f2.glaser2019 | 713.28849397 THz | 2.00000e-8 | 713.288 | -0.000310594 | 15529.7 | fail |  |  |
| rb87.transition_frequency.5s1_2f1-7s1_2f1.marian2005 | 788800964199 kHz | 122.000 | 7.88801e11 | -54339.6 | 445.406 | fail |  |  |
| rb87.transition_frequency.5s1_2f2-5p1_2f2.banerjee2002 | 377105205.093 MHz | 0.0350000 | 3.77105e8 | -2.89599 | 82.7425 | fail |  |  |
| rb87.transition_frequency.5s1_2f2-5p1_2f2.marian2005-1ph | 377105206563 kHz | 184.000 | 3.77105e11 | -4365.99 | 23.7282 | fail |  |  |
| rb87.transition_frequency.5s1_2f2-5p1_2f2.marian2005-2ph | 377105206939 kHz | 179.000 | 3.77105e11 | -4741.99 | 26.4916 | fail |  |  |
| rb87.transition_frequency.5s1_2f2-5p3_2f3.marian2005-1ph | 384228115271 kHz | 87.0000 | 3.84228e11 | -3222.19 | 37.0367 | fail |  |  |
| rb87.transition_frequency.5s1_2f2-5p3_2f3.marian2005-2ph | 384228115309 kHz | 63.0000 | 3.84228e11 | -3260.19 | 51.7491 | fail |  |  |
| rb87.transition_frequency.5s1_2f2-6p1_2f1.glaser2019 | 710.95797053 THz | 4.50000e-7 | 710.958 | -0.000453488 | 1007.75 | fail |  |  |
| rb87.transition_frequency.5s1_2f2-6p1_2f2.glaser2019 | 710.95823892 THz | 4.50000e-7 | 710.958 | -0.000460091 | 1022.42 | fail |  |  |
| rb87.transition_frequency.5s1_2f2-6p3_2f1.glaser2019 | 713.281601641 THz | 1.60000e-8 | 713.281 | -0.000303729 | 18983.1 | fail |  |  |
| rb87.transition_frequency.5s1_2f2-6p3_2f2.glaser2019 | 713.281653455 THz | 1.60000e-8 | 713.281 | -0.000304762 | 19047.6 | fail |  |  |
| rb87.transition_frequency.5s1_2f2-6p3_2f3.glaser2019 | 713.281740464 THz | 1.60000e-8 | 713.281 | -0.000306121 | 19132.6 | fail |  |  |
| rb87.transition_frequency.5s1_2f2-7s1_2f2.marian2005 | 788794768921 kHz | 44.0000 | 7.88795e11 | -53439.2 | 1214.53 | fail |  |  |

## tuneout_wavelength

N = 1, median r = 27.6019, within 1: 0, within 3: 0, within 10: 0.

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| tuneout_wavelength | rel 1.11801e-6 | 0 | 1 | 0 | 0 | 0 | — |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| rb87.tuneout_wavelength.5s1_2f2.leonard2015 | 790.032388 nm | 3.20000e-5 | 790.032 | -0.000883262 | 27.6019 | fail |  |  |
| rb87.tuneout_wavelength.5s1_2f2.leonard2015-theory | 790.0312 nm | 0.000700000 | 790.032 | 0.000304738 | 0.435340 | info |  |  |

## Coverage

| Quantity | Measured or derived | Mapped | Skipped | Not available | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| forster_defect | 6 | 6 | 0 |  | abs 3.13171 MHz | — | — | — | — | — | 0 |
| g_factor | 4 | 2 | 0 |  | rel 5.34964e-6 | 0 | 2 | 0 | 0 | 0 | — |
| hyperfine_constant | 272 | 268 | 0 |  | rel 0.0456421 | 0 | 0 | 48 | 111 | 87 | — |
| hyperfine_splitting | 32 | 26 | 0 |  | rel 0.0147919 | 0 | 0 | 6 | 11 | 0 | — |
| ionization_energy | 11 | 3 | 0 |  | rel 2.21989e-8 | 3 | 0 | 0 | 0 | 0 | — |
| isotope_shift | 9 | 5 | 0 | 2 rows | abs 10.2759 MHz | — | — | — | — | — | 0 |
| lifetime | 97 | 78 | 0 |  | rel 0.0368453 | 0 | 0 | 22 | 45 | 11 | — |
| polarizability | 22 | 10 | 0 |  | rel 0.00158480 | 0 | 0 | 8 | 2 | 0 | — |
| quantum_defect | 61 | 12 | 0 |  | rel n/a | 0 | 0 | 0 | 0 | 0 | — |
| reduced_e1 | 11 | 2 | 0 |  | rel 0.00156774 | 0 | 0 | 2 | 0 | 0 | — |
| stark_polarizability | 20 | 6 | 0 |  | rel 0.00185796 | 0 | 0 | 4 | 2 | 0 | — |
| transition_frequency | 191 | 46 | 0 |  | rel 6.77480e-8 | 45 | 0 | 0 | 0 | 0 | — |
| tuneout_wavelength | 5 | 1 | 0 | 3 rows | rel 1.11801e-6 | 0 | 1 | 0 | 0 | 0 | — |

Unmapped quantities: 16. Unmapped measured rows: 210.

## Skip reasons


## Why references are unavailable

- `other:hyperfine_scaling_coefficient`. No fitted hyperfine scaling coefficient output
- `rb.isotope_shift.5s-6p1_2.glaser2019`. requires a measurement-only value with positive sigma
- `rb.isotope_shift.5s-6p3_2.glaser2019`. requires a measurement-only value with positive sigma
- `rb87.other-hyperfine_constant_c.5p3_2.allegrini-gerginov09`. The magnetic-octupole operator for C is unavailable
- `rb87.tuneout_wavelength.5s.herold2012-421`. This crossing involves the 6P lines. tuneout finds the ground-state zero between the 5P D lines
- `rb87.tuneout_wavelength.5s.herold2012-423`. This crossing involves the 6P lines. tuneout finds the ground-state zero between the 5P D lines
- `rb87.tuneout_wavelength.5s1_2f1mf0.schmidt2016`. This F=1, mF=0 zero includes the tensor contribution. tuneout gives a scalar zero
- `rb87.tuneout_wavelength.5s1_2f1mf0.schmidt2016-model`. This F=1, mF=0 zero includes the tensor contribution. tuneout gives a scalar zero

[^1]: the temperature matches, but direct blackbody photoionization is not covered
[^2]: the temperature matches, but direct blackbody photoionization is not covered. The basis did not converge to 1/10 of the printed precision.
