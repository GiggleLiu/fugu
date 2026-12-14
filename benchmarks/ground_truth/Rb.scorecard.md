336 judged: 112 pass, 143 fail, 81 no answer. 36 shown for information. 252 not yet mapped.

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

N = 108, median r = 252.756, within 1: 6 (5.6%), within 3: 11 (10.2%), within 10: 24 (22.2%).

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| hyperfine_constant | rel 0.0552398 | 0 | 0 | 23 | 32 | 53 | — |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| rb85.hyperfine_constant.10d3_2.allegrini-gkm93-a | 0.393 MHz | 0.00800000 | n/a | n/a | n/a | no_answer |  |  |
| rb85.hyperfine_constant.10s1_2.allegrini-otto02-a | 22.2 MHz | 1.60000 | n/a | n/a | n/a | no_answer |  |  |
| rb85.hyperfine_constant.10s1_2.allegrini-sw79-a | 23 MHz | 3.00000 | n/a | n/a | n/a | no_answer |  |  |
| rb85.hyperfine_constant.10s1_2.allegrini-wa-a | 22.4 MHz | 1.40000 | n/a | n/a | n/a | no_answer |  |  |
| rb85.hyperfine_constant.11d3_2.allegrini-gkm93-a | 0.283 MHz | 0.00600000 | n/a | n/a | n/a | no_answer |  |  |
| rb85.hyperfine_constant.11s1_2.allegrini-otto02-a | 17.1 MHz | 1.90000 | n/a | n/a | n/a | no_answer |  |  |
| rb85.hyperfine_constant.11s1_2.allegrini-sw79-a | 13 MHz | 6.00000 | n/a | n/a | n/a | no_answer |  |  |
| rb85.hyperfine_constant.11s1_2.allegrini-wa-a | 16.7 MHz | 1.80000 | n/a | n/a | n/a | no_answer |  |  |
| rb85.hyperfine_constant.12s1_2.allegrini-sw79-a | 7.3 MHz | 0.200000 | n/a | n/a | n/a | no_answer |  |  |
| rb85.hyperfine_constant.13s1_2.allegrini-sw79-a | 8.3 MHz | 0.400000 | n/a | n/a | n/a | no_answer |  |  |
| rb85.hyperfine_constant.4d3_2.allegrini-lam80-a | 7.3 MHz | 0.500000 | 5.00868 | -2.29132 | 4.58265 | fail |  |  |
| rb85.hyperfine_constant.4d3_2.allegrini-moon09-a | 7.329 MHz | 0.0350000 | 5.00868 | -2.32032 | 66.2950 | fail |  |  |
| rb85.hyperfine_constant.4d5_2.allegrini-lam80-a | -5.2 MHz | 0.300000 | -8.15443 | -2.95443 | 9.84809 | fail |  |  |
| rb85.hyperfine_constant.4d5_2.allegrini-leemoon15-a | -5.008 MHz | 0.00900000 | -8.15443 | -3.14643 | 349.603 | fail |  |  |
| rb85.hyperfine_constant.4d5_2.allegrini-sinclair94-a | -5.06 MHz | 0.100000 | -8.15443 | -3.09443 | 30.9443 | fail |  |  |
| rb85.hyperfine_constant.4d5_2.allegrini-wa-a | -4.983 MHz | 0.00700000 | -8.15443 | -3.17143 | 453.061 | fail |  |  |
| rb85.hyperfine_constant.4d5_2.allegrini-wang14b-a | -4.978 MHz | 0.00400000 | -8.15443 | -3.17643 | 794.107 | fail |  |  |
| rb85.hyperfine_constant.5d3_2.allegrini-gabbanini99-a | 4.43 MHz | 0.280000 | 3.16997 | -1.26003 | 4.50010 | fail |  |  |
| rb85.hyperfine_constant.5d3_2.allegrini-nez93-a | 4.2699 MHz | 0.000200000 | 3.16997 | -1.09993 | 5499.64 | fail |  |  |
| rb85.hyperfine_constant.5d5_2.allegrini-gabbanini99-a | -2.31 MHz | 0.230000 | -3.85346 | -1.54346 | 6.71071 | fail |  |  |
| rb85.hyperfine_constant.5d5_2.allegrini-grove95-a | -2.196 MHz | 0.0520000 | -3.85346 | -1.65746 | 31.8743 | fail |  |  |
| rb85.hyperfine_constant.5d5_2.allegrini-nez93-a | -2.2112 MHz | 0.00120000 | -3.85346 | -1.64226 | 1368.55 | fail |  |  |
| rb85.hyperfine_constant.5d5_2.allegrini-yang17-a | -2.222 MHz | 0.0190000 | -3.85346 | -1.63146 | 85.8664 | fail |  |  |
| rb85.hyperfine_constant.5p1_2.allegrini-banerjee04-a | 120.64 MHz | 0.0200000 | 120.286 | -0.354372 | 17.7186 | info |  |  |
| rb85.hyperfine_constant.5p1_2.allegrini-barwood91-a | 120.499 MHz | 0.0100000 | 120.286 | -0.213372 | 21.3372 | info |  |  |
| rb85.hyperfine_constant.5p1_2.allegrini-beacham71-a | 120.72 MHz | 0.250000 | 120.286 | -0.434372 | 1.73749 | pass |  |  |
| rb85.hyperfine_constant.5p1_2.allegrini-das06a-a | 120.645 MHz | 0.00500000 | 120.286 | -0.359372 | 71.8743 | info |  |  |
| rb85.hyperfine_constant.5p1_2.allegrini-maric08-a | 120.5 MHz | 0.0130000 | 120.286 | -0.214372 | 16.4901 | info |  |  |
| rb85.hyperfine_constant.5p1_2.allegrini-wa-a | 120.605 MHz | 0.0290000 | 120.286 | -0.319372 | 11.0128 | fail |  |  |
| rb85.hyperfine_constant.5p1_2.rupasinghe2022 | 120.79 MHz | 0.290000 | 120.286 | -0.504372 | 1.73921 | pass |  |  |
| rb85.hyperfine_constant.5p1_2.steck | 120.527 MHz | 0.0560000 | 120.286 | -0.241372 | 4.31021 | fail |  |  |
| rb85.hyperfine_constant.5p3_2.allegrini-aiv77-a | 25.009 MHz | 0.0220000 | 28.9326 | 3.92357 | 178.344 | fail |  |  |
| rb85.hyperfine_constant.5p3_2.allegrini-banerjee03-a | 25.041 MHz | 0.00600000 | 28.9326 | 3.89157 | 648.595 | fail |  |  |
| rb85.hyperfine_constant.5p3_2.allegrini-barwood91-a | 24.988 MHz | 0.0310000 | 28.9326 | 3.94457 | 127.244 | fail |  |  |
| rb85.hyperfine_constant.5p3_2.allegrini-das08-a | 25.0403 MHz | 0.00110000 | 28.9326 | 3.89227 | 3538.43 | fail |  |  |
| rb85.hyperfine_constant.5p3_2.allegrini-rapol03-a | 25.038 MHz | 0.00500000 | 28.9326 | 3.89457 | 778.914 | fail |  |  |
| rb85.hyperfine_constant.5p3_2.allegrini-thibault81b-a | 25.3 MHz | 0.400000 | 28.9326 | 3.63257 | 9.08142 | fail |  |  |
| rb85.hyperfine_constant.5p3_2.allegrini-wa-a | 25.0401 MHz | 0.00110000 | 28.9326 | 3.89247 | 3538.61 | fail |  |  |
| rb85.hyperfine_constant.5p3_2.steck-a | 25.0354 MHz | 0.00690000 | 28.9326 | 3.89717 | 564.807 | fail |  |  |
| rb85.hyperfine_constant.5s1_2.allegrini-barwood91-a | 1011.894 MHz | 0.00900000 | 1020.74 | 8.84502 | 982.780 | fail |  |  |
| rb85.hyperfine_constant.5s1_2.allegrini-duong93-a | 1011.9108 MHz | 0.000300000 | 1020.74 | 8.82822 | 29427.4 | fail |  |  |
| rb85.hyperfine_constant.5s1_2.allegrini-shiner07-a | 1011.914 MHz | 0.0120000 | 1020.74 | 8.82502 | 735.419 | fail |  |  |
| rb85.hyperfine_constant.5s1_2.allegrini-tetu76-a | 1011.910813 MHz | 2.00000e-6 | 1020.74 | 8.82821 | 4.41411e6 | fail |  |  |
| rb85.hyperfine_constant.5s1_2.allegrini-wang19-a | 1011.9108149406 MHz | 1.00000e-10 | 1020.74 | 8.82821 | 8.82821e10 | fail |  |  |
| rb85.hyperfine_constant.5s1_2.steck | 1.011910813 GHz | 2.00000e-9 | 1.02074 | 0.00882821 | 4.41411e6 | fail |  |  |
| rb85.hyperfine_constant.6d3_2.allegrini-hogervorst75-a | 2.28 MHz | 0.0600000 | n/a | n/a | n/a | no_answer |  |  |
| rb85.hyperfine_constant.6d3_2.allegrini-vwbh86-a | 2.32 MHz | 0.0600000 | n/a | n/a | n/a | no_answer |  |  |
| rb85.hyperfine_constant.6d3_2.allegrini-wa-a | 2.3 MHz | 0.0400000 | n/a | n/a | n/a | no_answer |  |  |
| rb85.hyperfine_constant.6d5_2.allegrini-brandenberger15-a | -1.069 MHz | 0.0180000 | n/a | n/a | n/a | no_answer |  |  |
| rb85.hyperfine_constant.6p1_2.allegrini-feiertag73-a | 39.11 MHz | 0.0300000 | 39.0540 | -0.0560343 | 1.86781 | pass |  |  |
| rb85.hyperfine_constant.6p1_2.allegrini-glaser20-a | 39.47 MHz | 0.0320000 | 39.0540 | -0.416034 | 13.0011 | fail |  |  |
| rb85.hyperfine_constant.6p1_2.allegrini-shiner07-a | 39.123 MHz | 0.00900000 | 39.0540 | -0.0690343 | 7.67048 | fail |  |  |
| rb85.hyperfine_constant.6p1_2.allegrini-wa-a | 39.122 MHz | 0.00900000 | 39.0540 | -0.0680343 | 7.55937 | fail |  |  |
| rb85.hyperfine_constant.6p1_2.glaser2019-a | 39.47 MHz | 0.500000 | 39.0540 | -0.416034 | 0.832069 | pass |  |  |
| rb85.hyperfine_constant.6p3_2.allegrini-aiv77-a | 8.179 MHz | 0.0120000 | 9.43771 | 1.25871 | 104.892 | fail |  |  |
| rb85.hyperfine_constant.6p3_2.allegrini-glaser20-a | 8.1667 MHz | 0.00940000 | 9.43771 | 1.27101 | 135.213 | fail |  |  |
| rb85.hyperfine_constant.6p3_2.allegrini-wa-a | 8.171 MHz | 0.00700000 | 9.43771 | 1.26671 | 180.958 | fail |  |  |
| rb85.hyperfine_constant.6p3_2.allegrini-zhang17-a | 8.22 MHz | 0.00300000 | 9.43771 | 1.21771 | 405.902 | fail |  |  |
| rb85.hyperfine_constant.6p3_2.glaser2019-a | 8.174 MHz | 0.119000 | 9.43771 | 1.26371 | 10.6194 | fail |  |  |
| rb85.hyperfine_constant.6s1_2.allegrini-mclaughlin22-a | 239.057 MHz | 0.0100000 | 242.327 | 3.27048 | 327.048 | fail |  |  |
| rb85.hyperfine_constant.6s1_2.allegrini-orson21-a | 234 MHz | 30.0000 | 242.327 | 8.32748 | 0.277583 | pass |  |  |
| rb85.hyperfine_constant.6s1_2.allegrini-wa-a | 239.069 MHz | 0.0260000 | 242.327 | 3.25848 | 125.326 | fail |  |  |
| rb85.hyperfine_constant.6s1_2.perezgalvan2008 | 239.18 MHz | 0.0300000 | 242.327 | 3.14748 | 104.916 | fail |  |  |
| rb85.hyperfine_constant.7d3_2.allegrini-hogervorst75-a | 1.34 MHz | 0.0100000 | n/a | n/a | n/a | no_answer |  |  |
| rb85.hyperfine_constant.7d3_2.allegrini-otto02-a | 1.4 MHz | 0.100000 | n/a | n/a | n/a | no_answer |  |  |
| rb85.hyperfine_constant.7d3_2.allegrini-vws91a-a | 1.415 MHz | 0.0300000 | n/a | n/a | n/a | no_answer |  |  |
| rb85.hyperfine_constant.7d3_2.allegrini-wa-a | 1.35 MHz | 0.0200000 | n/a | n/a | n/a | no_answer |  |  |
| rb85.hyperfine_constant.7d5_2.allegrini-hogervorst75-a | -0.55 MHz | 0.100000 | n/a | n/a | n/a | no_answer |  |  |
| rb85.hyperfine_constant.7p1_2.allegrini-feiertag73-a | 17.68 MHz | 0.0800000 | n/a | n/a | n/a | no_answer |  |  |
| rb85.hyperfine_constant.7p3_2.allegrini-bucka61-a | 3.71 MHz | 0.0100000 | n/a | n/a | n/a | no_answer |  |  |
| rb85.hyperfine_constant.7s1_2.allegrini-barmes13-a | 94.6807 MHz | 0.00370000 | 99.4745 | 4.79381 | 1295.62 | fail |  |  |
| rb85.hyperfine_constant.7s1_2.allegrini-chui05-a | 94.658 MHz | 0.0190000 | 99.4745 | 4.81651 | 253.501 | fail |  |  |
| rb85.hyperfine_constant.7s1_2.allegrini-krishna05-a | 94.085 MHz | 0.0180000 | 99.4745 | 5.38951 | 299.417 | info |  |  |
| rb85.hyperfine_constant.7s1_2.allegrini-morgenweg14-a | 94.684 MHz | 0.00200000 | 99.4745 | 4.79051 | 2395.26 | fail |  |  |
| rb85.hyperfine_constant.7s1_2.allegrini-snadden96-a | 94.7 MHz | 0.100000 | 99.4745 | 4.77451 | 47.7451 | fail |  |  |
| rb85.hyperfine_constant.7s1_2.allegrini-wa-a | 94.6813 MHz | 0.00150000 | 99.4745 | 4.79321 | 3195.47 | fail |  |  |
| rb85.hyperfine_constant.7s1_2.gomez2004 | 94.2 MHz | 0.600000 | 99.4745 | 5.27451 | 8.79085 | fail |  |  |
| rb85.hyperfine_constant.7s1_2.morzynski2013 | 94678.4 kHz | 2.30000 | 99474.5 | 4796.11 | 2085.27 | fail |  |  |
| rb85.hyperfine_constant.8d3_2.allegrini-hogervorst75-a | 0.84 MHz | 0.0100000 | n/a | n/a | n/a | no_answer |  |  |
| rb85.hyperfine_constant.8d3_2.allegrini-vwlk93-a | 0.879 MHz | 0.00800000 | n/a | n/a | n/a | no_answer |  |  |
| rb85.hyperfine_constant.8d3_2.allegrini-wa-a | 0.864 MHz | 0.0190000 | n/a | n/a | n/a | no_answer |  |  |
| rb85.hyperfine_constant.8d5_2.allegrini-hogervorst75-a | -0.35 MHz | 0.0700000 | n/a | n/a | n/a | no_answer |  |  |
| rb85.hyperfine_constant.8p3_2.allegrini-zuputlitz68-a | 1.99 MHz | 0.0200000 | n/a | n/a | n/a | no_answer |  |  |
| rb85.hyperfine_constant.8s1_2.allegrini-gupta73-a | 45.2 MHz | 2.00000 | n/a | n/a | n/a | no_answer |  |  |
| rb85.hyperfine_constant.8s1_2.allegrini-otto02-a | 47.1 MHz | 2.00000 | n/a | n/a | n/a | no_answer |  |  |
| rb85.hyperfine_constant.8s1_2.allegrini-wa-a | 46.1 MHz | 1.40000 | n/a | n/a | n/a | no_answer |  |  |
| rb85.hyperfine_constant.9d3_2.allegrini-km94-a | 0.561 MHz | 0.0110000 | n/a | n/a | n/a | no_answer |  |  |
| rb85.hyperfine_constant.9s1_2.allegrini-otto02-a | 33.5 MHz | 1.50000 | n/a | n/a | n/a | no_answer |  |  |
| rb85.hyperfine_constant.9s1_2.allegrini-sw79-a | 30 MHz | 2.00000 | n/a | n/a | n/a | no_answer |  |  |
| rb85.hyperfine_constant.9s1_2.allegrini-wa-a | 32.2 MHz | 1.20000 | n/a | n/a | n/a | no_answer |  |  |
| rb87.hyperfine_constant.10d3_2.allegrini-gkm91-a | 1.315 MHz | 0.0170000 | n/a | n/a | n/a | no_answer |  |  |
| rb87.hyperfine_constant.10d5_2.allegrini-gkm87-a | -0.51 MHz | 0.0100000 | n/a | n/a | n/a | no_answer |  |  |
| rb87.hyperfine_constant.10p3_2.allegrini-bhs76b-a | 2.6 MHz | 0.0800000 | n/a | n/a | n/a | no_answer |  |  |
| rb87.hyperfine_constant.10s1_2.allegrini-ftg77-a | 56.3 MHz | 0.200000 | n/a | n/a | n/a | no_answer |  |  |
| rb87.hyperfine_constant.10s1_2.allegrini-otto02-a | 56.1 MHz | 2.30000 | n/a | n/a | n/a | no_answer |  |  |
| rb87.hyperfine_constant.10s1_2.allegrini-sw79-a | 70 MHz | 3.00000 | n/a | n/a | n/a | no_answer |  |  |
| rb87.hyperfine_constant.11d3_2.allegrini-gkm91-a | 0.955 MHz | 0.0110000 | n/a | n/a | n/a | no_answer |  |  |
| rb87.hyperfine_constant.11d5_2.allegrini-gkm89-a | -0.361 MHz | 0.00700000 | n/a | n/a | n/a | no_answer |  |  |
| rb87.hyperfine_constant.11s1_2.allegrini-ftg77-a | 37.4 MHz | 0.300000 | n/a | n/a | n/a | no_answer |  |  |
| rb87.hyperfine_constant.11s1_2.allegrini-otto02-a | 37.2 MHz | 3.50000 | n/a | n/a | n/a | no_answer |  |  |
| rb87.hyperfine_constant.11s1_2.allegrini-sw79-a | 54 MHz | 10.0000 | n/a | n/a | n/a | no_answer |  |  |
| rb87.hyperfine_constant.11s1_2.farley1977 | 37.4 MHz | 0.300000 | n/a | n/a | n/a | no_answer |  |  |
| rb87.hyperfine_constant.12d3_2.allegrini-gkm91-a | 0.715 MHz | 0.0120000 | n/a | n/a | n/a | no_answer |  |  |
| rb87.hyperfine_constant.12d5_2.allegrini-gkm89-a | -0.266 MHz | 0.00900000 | n/a | n/a | n/a | no_answer |  |  |
| rb87.hyperfine_constant.12s1_2.allegrini-sw79-a | 27 MHz | 8.00000 | n/a | n/a | n/a | no_answer |  |  |
| rb87.hyperfine_constant.13d5_2.allegrini-gkm89-a | -0.2 MHz | 0.0100000 | n/a | n/a | n/a | no_answer |  |  |
| rb87.hyperfine_constant.13s1_2.allegrini-sw79-a | 23 MHz | 8.00000 | n/a | n/a | n/a | no_answer |  |  |
| rb87.hyperfine_constant.4d3_2.allegrini-lam80-a | 25.1 MHz | 0.900000 | 16.9745 | -8.12547 | 9.02830 | fail |  |  |
| rb87.hyperfine_constant.4d3_2.allegrini-moon09-a | 24.75 MHz | 0.120000 | 16.9745 | -7.77547 | 64.7956 | fail |  |  |
| rb87.hyperfine_constant.4d5_2.allegrini-lam80-a | -16.9 MHz | 0.600000 | -27.6354 | -10.7354 | 17.8924 | fail |  |  |
| rb87.hyperfine_constant.4d5_2.allegrini-leemoon15-a | -16.779 MHz | 0.00600000 | -27.6354 | -10.8564 | 1809.40 | fail |  |  |
| rb87.hyperfine_constant.4d5_2.allegrini-leemoonsuh07-a | -16.747 MHz | 0.0100000 | -27.6354 | -10.8884 | 1088.84 | fail |  |  |
| rb87.hyperfine_constant.4d5_2.allegrini-wa-a | -16.786 MHz | 0.0100000 | -27.6354 | -10.8494 | 1084.94 | fail |  |  |
| rb87.hyperfine_constant.4d5_2.allegrini-wang14b-a | -16.801 MHz | 0.00500000 | -27.6354 | -10.8344 | 2166.89 | fail |  |  |
| rb87.hyperfine_constant.5d2d3_2.safronova2011 | 14.43 MHz | 0.230000 | 10.7431 | -3.68692 | 16.0301 | fail |  |  |
| rb87.hyperfine_constant.5d2d5_2.safronova2011 | -7.44 MHz | 0.100000 | -13.0594 | -5.61944 | 56.1944 | fail |  |  |
| rb87.hyperfine_constant.5d3_2.allegrini-gabbanini99-a | 14.64 MHz | 0.300000 | 10.7431 | -3.89692 | 12.9897 | fail |  |  |
| rb87.hyperfine_constant.5d3_2.allegrini-nez93-a | 14.4303 MHz | 0.000500000 | 10.7431 | -3.68722 | 7374.43 | fail |  |  |
| rb87.hyperfine_constant.5d5_2.allegrini-gabbanini99-a | -7.51 MHz | 0.280000 | -13.0594 | -5.54944 | 19.8194 | fail |  |  |
| rb87.hyperfine_constant.5d5_2.allegrini-grove95-a | -7.45 MHz | 0.210000 | -13.0594 | -5.60944 | 26.7116 | fail |  |  |
| rb87.hyperfine_constant.5d5_2.allegrini-nez93-a | -7.4605 MHz | 0.000300000 | -13.0594 | -5.59894 | 18663.1 | fail |  |  |
| rb87.hyperfine_constant.5p1_2.allegrini-banerjee04-a | 406.147 MHz | 0.0150000 | 407.644 | 1.49698 | 99.7990 | info |  |  |
| rb87.hyperfine_constant.5p1_2.allegrini-barwood91-a | 408.328 MHz | 0.0150000 | 407.644 | -0.684015 | 45.6010 | info |  |  |
| rb87.hyperfine_constant.5p1_2.allegrini-beacham71-a | 406.2 MHz | 0.800000 | 407.644 | 1.44398 | 1.80498 | pass |  |  |
| rb87.hyperfine_constant.5p1_2.allegrini-das06a-a | 406.119 MHz | 0.00700000 | 407.644 | 1.52498 | 217.855 | info |  |  |
| rb87.hyperfine_constant.5p1_2.allegrini-maric08-a | 408.33 MHz | 0.0560000 | 407.644 | -0.686015 | 12.2503 | info |  |  |
| rb87.hyperfine_constant.5p1_2.allegrini-neuzner15-a | 408.3 MHz | 0.100000 | 407.644 | -0.656015 | 6.56015 | info |  |  |
| rb87.hyperfine_constant.5p1_2.allegrini-wa-a | 406.48 MHz | 0.330000 | 407.644 | 1.16398 | 3.52723 | fail |  |  |
| rb87.hyperfine_constant.5p1_2.rupasinghe2022 | 407.75 MHz | 0.500000 | 407.644 | -0.106015 | 0.212030 | pass |  |  |
| rb87.hyperfine_constant.5p1_2.steck | 407.25 MHz | 0.630000 | 407.644 | 0.393985 | 0.625373 | pass |  |  |
| rb87.hyperfine_constant.5p2p3_2.safronova2011 | 84.845 MHz | 0.0550000 | 98.0518 | 13.2068 | 240.124 | fail |  |  |
| rb87.hyperfine_constant.5p3_2.allegrini-barwood91-a | 84.676 MHz | 0.0280000 | 98.0518 | 13.3758 | 477.708 | fail |  |  |
| rb87.hyperfine_constant.5p3_2.allegrini-chang17-a | 84.745 MHz | 0.00600000 | 98.0518 | 13.3068 | 2217.81 | fail |  |  |
| rb87.hyperfine_constant.5p3_2.allegrini-das08-a | 84.72 MHz | 0.00160000 | 98.0518 | 13.3318 | 8332.40 | fail |  |  |
| rb87.hyperfine_constant.5p3_2.allegrini-gerginov09-a | 84.7189 MHz | 0.00220000 | 98.0518 | 13.3329 | 6060.43 | fail |  |  |
| rb87.hyperfine_constant.5p3_2.allegrini-thibault81b-a | 84.29 MHz | 0.500000 | 98.0518 | 13.7618 | 27.5237 | fail |  |  |
| rb87.hyperfine_constant.5p3_2.allegrini-wa-a | 84.72 MHz | 0.00300000 | 98.0518 | 13.3318 | 4443.95 | fail |  |  |
| rb87.hyperfine_constant.5p3_2.allegrini-ye96-a | 84.7185 MHz | 0.00200000 | 98.0518 | 13.3333 | 6666.67 | fail |  |  |
| rb87.hyperfine_constant.5p3_2.steck-a | 84.7185 MHz | 0.00200000 | 98.0518 | 13.3333 | 6666.67 | fail |  |  |
| rb87.hyperfine_constant.5s1_2.allegrini-barwood91-a | 3417.33 MHz | 0.00700000 | 3459.29 | 41.9594 | 5994.20 | fail |  |  |
| rb87.hyperfine_constant.5s1_2.allegrini-cctf12-a | 3417.341305452156 MHz | 4.00000e-12 | 3459.29 | 41.9481 | 1.04870e13 | fail |  |  |
| rb87.hyperfine_constant.5s1_2.allegrini-duong93-a | 3417.3415 MHz | 0.000500000 | 3459.29 | 41.9479 | 83895.8 | fail |  |  |
| rb87.hyperfine_constant.5s1_2.allegrini-guena14-a | 3417.341305452156 MHz | 3.00000e-12 | 3459.29 | 41.9481 | 1.39827e13 | fail |  |  |
| rb87.hyperfine_constant.5s1_2.allegrini-ovch15-a | 3417.341305452154 MHz | 2.00000e-12 | 3459.29 | 41.9481 | 2.09741e13 | fail |  |  |
| rb87.hyperfine_constant.5s1_2.allegrini-shiner07-a | 3417.353 MHz | 0.0190000 | 3459.29 | 41.9364 | 2207.18 | fail |  |  |
| rb87.hyperfine_constant.5s1_2.allegrini-wa-a | 3417.3413054521548 MHz | 1.50000e-12 | 3459.29 | 41.9481 | 2.79654e13 | fail |  |  |
| rb87.hyperfine_constant.5s1_2.steck | 3.417341305452145 GHz | 4.50000e-14 | 3.45929 | 0.0419481 | 9.32180e11 | fail |  |  |
| rb87.hyperfine_constant.6d3_2.allegrini-st75-a | 7.84 MHz | 0.0500000 | n/a | n/a | n/a | no_answer |  |  |
| rb87.hyperfine_constant.6d5_2.allegrini-brandenberger15-a | -3.61 MHz | 0.0600000 | n/a | n/a | n/a | no_answer |  |  |
| rb87.hyperfine_constant.6d5_2.allegrini-hogervorst75-a | -3.4 MHz | 0.500000 | n/a | n/a | n/a | no_answer |  |  |
| rb87.hyperfine_constant.6p1_2.allegrini-feiertag73-a | 132.56 MHz | 0.0300000 | 132.353 | -0.207348 | 6.91160 | fail |  |  |
| rb87.hyperfine_constant.6p1_2.allegrini-glaser20-a | 133.24 MHz | 0.280000 | 132.353 | -0.887348 | 3.16910 | fail |  |  |
| rb87.hyperfine_constant.6p1_2.allegrini-nyakango20-a | 132.583 MHz | 0.141000 | 132.353 | -0.230348 | 1.63367 | pass |  |  |
| rb87.hyperfine_constant.6p1_2.allegrini-shiner07-a | 132.559 MHz | 0.0130000 | 132.353 | -0.206348 | 15.8729 | fail |  |  |
| rb87.hyperfine_constant.6p1_2.allegrini-wa-a | 132.569 MHz | 0.00900000 | 132.353 | -0.216348 | 24.0387 | fail |  |  |
| rb87.hyperfine_constant.6p1_2.glaser2019-a | 132.83 MHz | 0.500000 | 132.353 | -0.477348 | 0.954696 | pass |  |  |
| rb87.hyperfine_constant.6p3_2.allegrini-aiv77-a | 27.7 MHz | 0.0170000 | 31.9842 | 4.28419 | 252.011 | fail |  |  |
| rb87.hyperfine_constant.6p3_2.allegrini-glaser20-a | 27.71 MHz | 0.0150000 | 31.9842 | 4.27419 | 284.946 | fail |  |  |
| rb87.hyperfine_constant.6p3_2.allegrini-wa-a | 27.706 MHz | 0.0110000 | 31.9842 | 4.27819 | 388.927 | fail |  |  |
| rb87.hyperfine_constant.6p3_2.glaser2019-a | 27.716 MHz | 0.108000 | 31.9842 | 4.26819 | 39.5203 | fail |  |  |
| rb87.hyperfine_constant.6s1_2.allegrini-mclaughlin22-a | 807.341 MHz | 0.0150000 | 821.249 | 13.9083 | 927.223 | fail |  |  |
| rb87.hyperfine_constant.6s1_2.allegrini-orson21-a | 797 MHz | 30.0000 | 821.249 | 24.2493 | 0.808312 | pass |  |  |
| rb87.hyperfine_constant.6s1_2.allegrini-wa-a | 807.35 MHz | 0.0400000 | 821.249 | 13.8993 | 347.484 | fail |  |  |
| rb87.hyperfine_constant.6s1_2.perezgalvan2008 | 807.66 MHz | 0.0800000 | 821.249 | 13.5893 | 169.867 | fail |  |  |
| rb87.hyperfine_constant.7d3_2.allegrini-otto02-a | 4.69 MHz | 0.230000 | n/a | n/a | n/a | no_answer |  |  |
| rb87.hyperfine_constant.7d3_2.allegrini-st75-a | 4.53 MHz | 0.0300000 | n/a | n/a | n/a | no_answer |  |  |
| rb87.hyperfine_constant.7d5_2.allegrini-hogervorst75-a | -2 MHz | 0.300000 | n/a | n/a | n/a | no_answer |  |  |
| rb87.hyperfine_constant.7d5_2.allegrini-otto02-a | -1.85 MHz | 0.800000 | n/a | n/a | n/a | no_answer |  |  |
| rb87.hyperfine_constant.7d5_2.allegrini-wa-a | -1.98 MHz | 0.280000 | n/a | n/a | n/a | no_answer |  |  |
| rb87.hyperfine_constant.7p1_2.allegrini-feiertag73-a | 59.92 MHz | 0.0900000 | n/a | n/a | n/a | info |  |  |
| rb87.hyperfine_constant.7p2p1_2.safronova2011 | 59.32 MHz | 0.0300000 | n/a | n/a | n/a | info |  |  |
| rb87.hyperfine_constant.7p3_2.allegrini-aiv77-a | 12.57 MHz | 0.0100000 | n/a | n/a | n/a | no_answer |  |  |
| rb87.hyperfine_constant.7s1_2.allegrini-barmes13-a | 319.7518 MHz | 0.00510000 | 337.119 | 17.3677 | 3405.42 | fail |  |  |
| rb87.hyperfine_constant.7s1_2.allegrini-chui05-a | 319.759 MHz | 0.0280000 | 337.119 | 17.3605 | 620.016 | fail |  |  |
| rb87.hyperfine_constant.7s1_2.allegrini-krishna05-a | 319.174 MHz | 0.0450000 | 337.119 | 17.9455 | 398.788 | info |  |  |
| rb87.hyperfine_constant.7s1_2.allegrini-marian05-a | 319.702 MHz | 0.0650000 | 337.119 | 17.4175 | 267.961 | fail |  |  |
| rb87.hyperfine_constant.7s1_2.allegrini-morgenweg14-a | 319.762 MHz | 0.00600000 | 337.119 | 17.3575 | 2892.91 | fail |  |  |
| rb87.hyperfine_constant.7s1_2.allegrini-snadden96-a | 319.7 MHz | 0.100000 | 337.119 | 17.4195 | 174.195 | fail |  |  |
| rb87.hyperfine_constant.7s1_2.allegrini-wa-a | 319.75 MHz | 0.00200000 | 337.119 | 17.3695 | 8684.73 | fail |  |  |
| rb87.hyperfine_constant.7s1_2.morzynski2013 | 319747.9 kHz | 2.30000 | 337119 | 17371.6 | 7552.85 | fail |  |  |
| rb87.hyperfine_constant.8d3_2.allegrini-bhs76b-a | 2.84 MHz | 0.0150000 | n/a | n/a | n/a | no_answer |  |  |
| rb87.hyperfine_constant.8d5_2.allegrini-hogervorst75-a | -1.2 MHz | 0.150000 | n/a | n/a | n/a | no_answer |  |  |
| rb87.hyperfine_constant.8d5_2.allegrini-otto02-a | -1 MHz | 0.130000 | n/a | n/a | n/a | no_answer |  |  |
| rb87.hyperfine_constant.8d5_2.allegrini-wa-a | -1.09 MHz | 0.100000 | n/a | n/a | n/a | no_answer |  |  |
| rb87.hyperfine_constant.8p1_2.allegrini-tfg75-a | 32.12 MHz | 0.110000 | n/a | n/a | n/a | no_answer |  |  |
| rb87.hyperfine_constant.8p3_2.allegrini-aiv77-a | 6.739 MHz | 0.0150000 | n/a | n/a | n/a | no_answer |  |  |
| rb87.hyperfine_constant.8s1_2.allegrini-otto02-a | 159.3 MHz | 3.00000 | n/a | n/a | n/a | no_answer |  |  |
| rb87.hyperfine_constant.8s1_2.allegrini-tg75-a | 159.2 MHz | 1.50000 | n/a | n/a | n/a | no_answer |  |  |
| rb87.hyperfine_constant.8s1_2.allegrini-wa-a | 159.2 MHz | 1.30000 | n/a | n/a | n/a | no_answer |  |  |
| rb87.hyperfine_constant.9d3_2.allegrini-bhs76b-a | 1.9 MHz | 0.0100000 | n/a | n/a | n/a | no_answer |  |  |
| rb87.hyperfine_constant.9d3_2.allegrini-otto02-a | 2.01 MHz | 0.170000 | n/a | n/a | n/a | no_answer |  |  |
| rb87.hyperfine_constant.9d5_2.allegrini-bhs76b-a | -0.8 MHz | 0.150000 | n/a | n/a | n/a | no_answer |  |  |
| rb87.hyperfine_constant.9d5_2.allegrini-gkm90-a | -0.74 MHz | 0.0120000 | n/a | n/a | n/a | no_answer |  |  |
| rb87.hyperfine_constant.9p3_2.allegrini-bhs76b-a | 4.05 MHz | 0.0300000 | n/a | n/a | n/a | no_answer |  |  |
| rb87.hyperfine_constant.9s1_2.allegrini-otto02-a | 91.6 MHz | 4.70000 | n/a | n/a | n/a | no_answer |  |  |
| rb87.hyperfine_constant.9s1_2.allegrini-sw79-a | 106 MHz | 3.00000 | n/a | n/a | n/a | no_answer |  |  |
| rb87.hyperfine_constant.9s1_2.allegrini-tg75-a | 90.9 MHz | 0.800000 | n/a | n/a | n/a | no_answer |  |  |

## hyperfine_splitting

N = 12, median r = 23.2610, within 1: 2 (16.7%), within 3: 4 (33.3%), within 10: 6 (50.0%).

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| hyperfine_splitting | rel 0.00393319 | 0 | 0 | 7 | 5 | 0 | — |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| rb85.hyperfine_splitting.42p1_2.cardman2022 | 72.7 kHz | 0.600000 | n/a | n/a | n/a | info |  |  |
| rb85.hyperfine_splitting.43p1_2.cardman2022 | 65.3 kHz | 0.600000 | n/a | n/a | n/a | info |  |  |
| rb85.hyperfine_splitting.43s1_2.ramos2019 | 241.2 kHz | 0.600000 | n/a | n/a | n/a | info |  |  |
| rb85.hyperfine_splitting.44p1_2.cardman2022 | 60.1 kHz | 0.500000 | n/a | n/a | n/a | info |  |  |
| rb85.hyperfine_splitting.44s1_2.ramos2019 | 223 kHz | 1.00000 | n/a | n/a | n/a | info |  |  |
| rb85.hyperfine_splitting.45s1_2.ramos2019 | 211 kHz | 2.00000 | n/a | n/a | n/a | info |  |  |
| rb85.hyperfine_splitting.46p1_2.cardman2022 | 54 kHz | 1.00000 | n/a | n/a | n/a | info |  |  |
| rb85.hyperfine_splitting.46s1_2.ramos2019 | 196 kHz | 0.400000 | n/a | n/a | n/a | info |  |  |
| rb85.hyperfine_splitting.5p1_2.rupasinghe2022 | 362.37 MHz | 0.860000 | 360.857 | -1.51311 | 1.75944 | pass |  |  |
| rb85.hyperfine_splitting.5p1_2f2-f3.datar2017 | 361.53 MHz | 0.0780000 | 360.857 | -0.673115 | 8.62968 | fail |  |  |
| rb85.hyperfine_splitting.6p1_2f2-f3.glaser2019 | 118.4 MHz | 0.460000 | 117.162 | -1.23810 | 2.69153 | pass |  |  |
| rb85.hyperfine_splitting.6s1_2.perezgalvan2008 | 717.54 MHz | 0.100000 | 726.982 | 9.44245 | 94.4245 | fail |  |  |
| rb85.hyperfine_splitting.7s1_2.gomez2004 | 282.6 MHz | 1.60000 | 298.424 | 15.8235 | 9.88971 | fail |  |  |
| rb87.hyperfine_splitting.20s1_2.tauschinsky2013 | 7782 kHz | 57.1000 | n/a | n/a | n/a | no_answer |  |  |
| rb87.hyperfine_splitting.21s1_2.tauschinsky2013 | 6497 kHz | 40.1000 | n/a | n/a | n/a | no_answer |  |  |
| rb87.hyperfine_splitting.22s1_2.tauschinsky2013 | 5442 kHz | 61.2000 | n/a | n/a | n/a | no_answer |  |  |
| rb87.hyperfine_splitting.23s1_2.tauschinsky2013 | 4780 kHz | 106.000 | n/a | n/a | n/a | no_answer |  |  |
| rb87.hyperfine_splitting.24s1_2.tauschinsky2013 | 4229 kHz | 281.000 | n/a | n/a | n/a | no_answer |  |  |
| rb87.hyperfine_splitting.5p1_2.datar2017 | 816.68 MHz | 0.0380000 | 815.288 | -1.39203 | 36.6324 | fail |  |  |
| rb87.hyperfine_splitting.5p1_2.rupasinghe2022 | 815.49 MHz | 1.00000 | 815.288 | -0.202030 | 0.202030 | pass |  |  |
| rb87.hyperfine_splitting.5p1_2f2-f1.banerjee2004 | 812.29 MHz | 0.0300000 | 815.288 | 2.99797 | 99.9323 | fail |  |  |
| rb87.hyperfine_splitting.5p1_2f2-f1.barwood1991 | 816.66 MHz | 0.0300000 | 815.288 | -1.37203 | 45.7343 | fail |  |  |
| rb87.hyperfine_splitting.5p1_2f2-f1.neuzner2015 | 816.6 MHz | 0.200000 | 815.288 | -1.31203 | 6.56015 | info |  |  |
| rb87.hyperfine_splitting.6p1_2f1-f2.glaser2019 | 265.15 MHz | 0.460000 | 264.705 | -0.444696 | 0.966731 | pass |  |  |
| rb87.hyperfine_splitting.6s1_2.perezgalvan2008 | 1615.32 MHz | 0.160000 | 1642.50 | 27.1787 | 169.867 | fail |  |  |
| rb87.hyperfine_splitting.7s1_2.marian2005 | 639404 kHz | 130.000 | 674239 | 34834.9 | 267.961 | fail |  |  |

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

N = 5, median r = 565.131, within 1: 0, within 3: 0, within 10: 0.

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| isotope_shift | abs 8.65794 MHz | — | — | — | — | — | 0 |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| rb.isotope_shift.5s1_2-5p1_2.banerjee2002 | 77.586 MHz | 0.070000 | 68.9281 | 8.65794 | 123.685 | fail |  |  |
| rb.isotope_shift.5s1_2-5p3_2.banerjee2002 | 77.94 MHz | 0.050000 | 65.7460 | 12.1940 | 243.880 | fail |  |  |
| rb.isotope_shift.7s1_2.barmes2013 | 131533.2 kHz | 14.7900 | 123175 | 8358.29 | 565.131 | fail |  |  |
| rb87.isotope_shift.5s1_2-5p1_2.steck | 77.583 MHz | 0.012000 | 68.9281 | 8.65494 | 721.245 | fail |  |  |
| rb87.isotope_shift.5s1_2-5p3_2.steck | 78.095 MHz | 0.012000 | 65.7460 | 12.3490 | 1029.08 | fail |  |  |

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

N = 6, median r = 0.630065, within 1: 4, within 3: 5, within 10: 5.

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| polarizability | rel 0.00103452 | 0 | 0 | 4 | 2 | 0 | — |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| rb.polarizability.10s1_2.walls2001 | 1095310 a0^3 | 640.000 | 1.09384e6 | -1471.38 | 2.29902 | pass |  |  |
| rb.polarizability.5p1_2.gregoire2015 | 120.33 4 pi eps0 x Angstrom^3 | 0.0800000 | 118.287 | -2.04308 | 25.5385 | fail |  |  |
| rb.polarizability.5s1_2.hallzorn1974 | 329 a0^3 | 23.0000 | 319.231 | -9.76850 | 0.424718 | pass |  |  |
| rb.polarizability.5s1_2.molof1974 | 319 a0^3 | 6.00000 | 319.231 | 0.231496 | 0.0385827 | pass |  |  |
| rb.polarizability.5s1_2.steck | 0.0794 h Hz/(V/cm)^2 | 0.00160000 | 0.0794350 | 3.49628e-5 | 0.0218518 | pass |  |  |
| rb.polarizability.9s1_2.walls2001 | 417040 a0^3 | 360.000 | 416739 | -300.748 | 0.835412 | pass |  |  |

## tensor_polarizability

N = 1, median r = 0.295976, within 1: 1, within 3: 1, within 10: 1.

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| polarizability | rel 0.00583205 | 0 | 0 | 1 | 0 | 0 | — |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| rb.polarizability.5p3_2.steck-tensor | -0.0406 h Hz/(V/cm)^2 | 0.000800000 | -0.0408368 | -0.000236781 | 0.295976 | pass |  |  |

## transition_frequency

N = 31, median r = 3.33844, within 1: 2 (6.5%), within 3: 13 (41.9%), within 10: 19 (61.3%).

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| transition_frequency | rel 2.17680e-8 | 31 | 0 | 0 | 0 | 0 | — |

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
| rb85.transition_frequency.5s1_2f2-6p1_2f2.glaser2019 | 710.96227673 THz | 4.50000e-7 | 710.962 | -0.000331765 | 737.255 | fail |  |  |
| rb85.transition_frequency.5s1_2f2-6p1_2f3.glaser2019 | 710.9623952 THz | 4.50000e-7 | 710.962 | -0.000333073 | 740.162 | fail |  |  |
| rb85.transition_frequency.5s1_2f3-5p1_2f3.banerjee2002 | 377106271.606 MHz | 0.0327000 | 3.77106e8 | 77.7977 | 2379.13 | fail |  |  |
| rb85.transition_frequency.5s1_2f3-6p1_2f2.glaser2019 | 710.9592422 THz | 4.50000e-7 | 710.959 | -0.000332967 | 739.927 | fail |  |  |
| rb85.transition_frequency.5s1_2f3-6p1_2f3.glaser2019 | 710.95936053 THz | 4.50000e-7 | 710.959 | -0.000334135 | 742.523 | fail |  |  |
| rb87.transition_frequency.5s1_2-5p1_2.steck | 377.10746338 THz | 1.10000e-8 | 377.107 | 1.05467e-7 | 9.58791 | fail | -2739.74 | n/a |
| rb87.transition_frequency.5s1_2f1-6p1_2f1.glaser2019 | 710.9648073 THz | 4.50000e-7 | 710.964 | -0.000457399 | 1016.44 | fail |  |  |
| rb87.transition_frequency.5s1_2f1-6p1_2f2.glaser2019 | 710.96507276 THz | 4.50000e-7 | 710.965 | -0.000458154 | 1018.12 | fail |  |  |
| rb87.transition_frequency.5s1_2f1-7s1_2f1.marian2005 | 788800964199 kHz | 122.000 | 7.88801e11 | -75548.3 | 619.248 | fail |  |  |
| rb87.transition_frequency.5s1_2f2-5p1_2f2.banerjee2002 | 377105205.093 MHz | 0.0350000 | 3.77105e8 | 1.11948 | 31.9851 | fail |  |  |
| rb87.transition_frequency.5s1_2f2-5p1_2f2.marian2005-1ph | 377105206563 kHz | 184.000 | 3.77105e11 | -350.523 | 1.90502 | pass |  |  |
| rb87.transition_frequency.5s1_2f2-5p1_2f2.marian2005-2ph | 377105206939 kHz | 179.000 | 3.77105e11 | -726.523 | 4.05879 | fail |  |  |
| rb87.transition_frequency.5s1_2f2-6p1_2f1.glaser2019 | 710.95797053 THz | 4.50000e-7 | 710.958 | -0.000455312 | 1011.80 | fail |  |  |
| rb87.transition_frequency.5s1_2f2-6p1_2f2.glaser2019 | 710.95823892 THz | 4.50000e-7 | 710.958 | -0.000458996 | 1019.99 | fail |  |  |
| rb87.transition_frequency.5s1_2f2-7s1_2f2.marian2005 | 788794768921 kHz | 44.0000 | 7.88795e11 | -40714.0 | 925.318 | fail |  |  |

## tuneout_wavelength

N = 1, median r = 27.6018, within 1: 0, within 3: 0, within 10: 0.

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| tuneout_wavelength | rel 1.11800e-6 | 0 | 1 | 0 | 0 | 0 | — |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| rb87.tuneout_wavelength.5s1_2f2.leonard2015 | 790.032388 nm | 3.20000e-5 | 790.032 | -0.000883256 | 27.6018 | fail |  |  |
| rb87.tuneout_wavelength.5s1_2f2.leonard2015-theory | 790.0312 nm | 0.000700000 | 790.032 | 0.000304744 | 0.435348 | info |  |  |

## Coverage

| Quantity | Measured or derived | Mapped | Skipped | Not available | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| forster_defect | 6 | 6 | 0 |  | abs 3.13171 MHz | — | — | — | — | — | 0 |
| g_factor | 4 | 2 | 0 |  | rel 5.34964e-6 | 0 | 2 | 0 | 0 | 0 | — |
| hyperfine_constant | 272 | 197 | 0 | 71 rows | rel 0.0552398 | 0 | 0 | 23 | 32 | 53 | — |
| hyperfine_splitting | 32 | 26 | 0 | 6 rows | rel 0.00393319 | 0 | 0 | 7 | 5 | 0 | — |
| ionization_energy | 11 | 3 | 0 |  | rel 2.21989e-8 | 3 | 0 | 0 | 0 | 0 | — |
| isotope_shift | 9 | 5 | 0 | 2 rows | abs 8.65794 MHz | — | — | — | — | — | 0 |
| lifetime | 97 | 78 | 0 |  | rel 0.0368453 | 0 | 0 | 22 | 45 | 11 | — |
| polarizability | 22 | 7 | 0 |  | rel 0.00134334 | 0 | 0 | 5 | 2 | 0 | — |
| quantum_defect | 61 | 12 | 0 |  | rel n/a | 0 | 0 | 0 | 0 | 0 | — |
| reduced_e1 | 11 | 2 | 0 |  | rel 0.00156774 | 0 | 0 | 2 | 0 | 0 | — |
| transition_frequency | 191 | 32 | 0 |  | rel 2.17680e-8 | 31 | 0 | 0 | 0 | 0 | — |
| tuneout_wavelength | 5 | 1 | 0 | 3 rows | rel 1.11800e-6 | 0 | 1 | 0 | 0 | 0 | — |

Unmapped quantities: 17. Unmapped measured rows: 294.

## Skip reasons


## Why references are unavailable

- `other:hyperfine_scaling_coefficient`. No fitted hyperfine scaling coefficient output
- `rb.isotope_shift.5s-6p1_2.glaser2019`. requires a measurement-only value with positive sigma
- `rb.isotope_shift.5s-6p3_2.glaser2019`. requires a measurement-only value with positive sigma
- `rb85.hyperfine_constant.10d3_2.allegrini-gkm93-b`. The electric-quadrupole operator for B is unavailable
- `rb85.hyperfine_constant.11d3_2.allegrini-gkm93-b`. The electric-quadrupole operator for B is unavailable
- `rb85.hyperfine_constant.4d3_2.allegrini-moon09-b`. The electric-quadrupole operator for B is unavailable
- `rb85.hyperfine_constant.4d5_2.allegrini-leemoon15-b`. The electric-quadrupole operator for B is unavailable
- `rb85.hyperfine_constant.4d5_2.allegrini-sinclair94-b`. The electric-quadrupole operator for B is unavailable
- `rb85.hyperfine_constant.4d5_2.allegrini-wa-b`. The electric-quadrupole operator for B is unavailable
- `rb85.hyperfine_constant.4d5_2.allegrini-wang14b-b`. The electric-quadrupole operator for B is unavailable
- `rb85.hyperfine_constant.5d3_2.allegrini-gabbanini99-b`. The electric-quadrupole operator for B is unavailable
- `rb85.hyperfine_constant.5d3_2.allegrini-nez93-b`. The electric-quadrupole operator for B is unavailable
- `rb85.hyperfine_constant.5d5_2.allegrini-gabbanini99-b`. The electric-quadrupole operator for B is unavailable
- `rb85.hyperfine_constant.5d5_2.allegrini-grove95-b`. The electric-quadrupole operator for B is unavailable
- `rb85.hyperfine_constant.5d5_2.allegrini-nez93-b`. The electric-quadrupole operator for B is unavailable
- `rb85.hyperfine_constant.5d5_2.allegrini-yang17-b`. The electric-quadrupole operator for B is unavailable
- `rb85.hyperfine_constant.5p3_2.allegrini-aiv77-b`. The electric-quadrupole operator for B is unavailable
- `rb85.hyperfine_constant.5p3_2.allegrini-banerjee03-b`. The electric-quadrupole operator for B is unavailable
- `rb85.hyperfine_constant.5p3_2.allegrini-barwood91-b`. The electric-quadrupole operator for B is unavailable
- `rb85.hyperfine_constant.5p3_2.allegrini-das08-b`. The electric-quadrupole operator for B is unavailable
- `rb85.hyperfine_constant.5p3_2.allegrini-rapol03-b`. The electric-quadrupole operator for B is unavailable
- `rb85.hyperfine_constant.5p3_2.allegrini-thibault81b-b`. The electric-quadrupole operator for B is unavailable
- `rb85.hyperfine_constant.5p3_2.allegrini-wa-b`. The electric-quadrupole operator for B is unavailable
- `rb85.hyperfine_constant.5p3_2.steck-b`. The electric-quadrupole operator for B is unavailable
- `rb85.hyperfine_constant.6d3_2.allegrini-vwbh86-b`. The electric-quadrupole operator for B is unavailable
- `rb85.hyperfine_constant.6d5_2.allegrini-brandenberger15-b`. The electric-quadrupole operator for B is unavailable
- `rb85.hyperfine_constant.6p3_2.allegrini-aiv77-b`. The electric-quadrupole operator for B is unavailable
- `rb85.hyperfine_constant.6p3_2.allegrini-glaser20-b`. The electric-quadrupole operator for B is unavailable
- `rb85.hyperfine_constant.6p3_2.allegrini-wa-b`. The electric-quadrupole operator for B is unavailable
- `rb85.hyperfine_constant.6p3_2.allegrini-zhang17-b`. The electric-quadrupole operator for B is unavailable
- `rb85.hyperfine_constant.6p3_2.glaser2019-b`. The electric-quadrupole operator for B is unavailable
- `rb85.hyperfine_constant.7d3_2.allegrini-vws91a-b`. The electric-quadrupole operator for B is unavailable
- `rb85.hyperfine_constant.7p3_2.allegrini-bucka61-b`. The electric-quadrupole operator for B is unavailable
- `rb85.hyperfine_constant.8d3_2.allegrini-vwlk93-b`. The electric-quadrupole operator for B is unavailable
- `rb85.hyperfine_constant.8p3_2.allegrini-zuputlitz68-b`. The electric-quadrupole operator for B is unavailable
- `rb85.hyperfine_constant.9d3_2.allegrini-km94-b`. The electric-quadrupole operator for B is unavailable
- `rb85.hyperfine_splitting.6p3_2f1-f2.glaser2019`. Hyperfine intervals with J above 1/2 require the quadrupole operator
- `rb85.hyperfine_splitting.6p3_2f2-f3.glaser2019`. Hyperfine intervals with J above 1/2 require the quadrupole operator
- `rb85.hyperfine_splitting.6p3_2f3-f4.glaser2019`. Hyperfine intervals with J above 1/2 require the quadrupole operator
- `rb87.hyperfine_constant.10d3_2.allegrini-gkm91-b`. The electric-quadrupole operator for B is unavailable
- `rb87.hyperfine_constant.10d5_2.allegrini-gkm87-b`. The electric-quadrupole operator for B is unavailable
- `rb87.hyperfine_constant.11d3_2.allegrini-gkm91-b`. The electric-quadrupole operator for B is unavailable
- `rb87.hyperfine_constant.11d5_2.allegrini-gkm89-b`. The electric-quadrupole operator for B is unavailable
- `rb87.hyperfine_constant.12d3_2.allegrini-gkm91-b`. The electric-quadrupole operator for B is unavailable
- `rb87.hyperfine_constant.12d5_2.allegrini-gkm89-b`. The electric-quadrupole operator for B is unavailable
- `rb87.hyperfine_constant.13d5_2.allegrini-gkm89-b`. The electric-quadrupole operator for B is unavailable
- `rb87.hyperfine_constant.4d3_2.allegrini-moon09-b`. The electric-quadrupole operator for B is unavailable
- `rb87.hyperfine_constant.4d5_2.allegrini-leemoon15-b`. The electric-quadrupole operator for B is unavailable
- `rb87.hyperfine_constant.4d5_2.allegrini-leemoonsuh07-b`. The electric-quadrupole operator for B is unavailable
- `rb87.hyperfine_constant.4d5_2.allegrini-wa-b`. The electric-quadrupole operator for B is unavailable
- `rb87.hyperfine_constant.4d5_2.allegrini-wang14b-b`. The electric-quadrupole operator for B is unavailable
- `rb87.hyperfine_constant.5d3_2.allegrini-gabbanini99-b`. The electric-quadrupole operator for B is unavailable
- `rb87.hyperfine_constant.5d3_2.allegrini-nez93-b`. The electric-quadrupole operator for B is unavailable
- `rb87.hyperfine_constant.5d5_2.allegrini-gabbanini99-b`. The electric-quadrupole operator for B is unavailable
- `rb87.hyperfine_constant.5d5_2.allegrini-grove95-b`. The electric-quadrupole operator for B is unavailable
- `rb87.hyperfine_constant.5d5_2.allegrini-nez93-b`. The electric-quadrupole operator for B is unavailable
- `rb87.hyperfine_constant.5p3_2.allegrini-barwood91-b`. The electric-quadrupole operator for B is unavailable
- `rb87.hyperfine_constant.5p3_2.allegrini-chang17-b`. The electric-quadrupole operator for B is unavailable
- `rb87.hyperfine_constant.5p3_2.allegrini-das08-b`. The electric-quadrupole operator for B is unavailable
- `rb87.hyperfine_constant.5p3_2.allegrini-gerginov09-b`. The electric-quadrupole operator for B is unavailable
- `rb87.hyperfine_constant.5p3_2.allegrini-thibault81b-b`. The electric-quadrupole operator for B is unavailable
- `rb87.hyperfine_constant.5p3_2.allegrini-wa-b`. The electric-quadrupole operator for B is unavailable
- `rb87.hyperfine_constant.5p3_2.allegrini-ye96-b`. The electric-quadrupole operator for B is unavailable
- `rb87.hyperfine_constant.5p3_2.steck-b`. The electric-quadrupole operator for B is unavailable
- `rb87.hyperfine_constant.6d3_2.allegrini-st75-b`. The electric-quadrupole operator for B is unavailable
- `rb87.hyperfine_constant.6d5_2.allegrini-brandenberger15-b`. The electric-quadrupole operator for B is unavailable
- `rb87.hyperfine_constant.6p3_2.allegrini-aiv77-b`. The electric-quadrupole operator for B is unavailable
- `rb87.hyperfine_constant.6p3_2.allegrini-glaser20-b`. The electric-quadrupole operator for B is unavailable
- `rb87.hyperfine_constant.6p3_2.allegrini-wa-b`. The electric-quadrupole operator for B is unavailable
- `rb87.hyperfine_constant.6p3_2.glaser2019-b`. The electric-quadrupole operator for B is unavailable
- `rb87.hyperfine_constant.7d3_2.allegrini-st75-b`. The electric-quadrupole operator for B is unavailable
- `rb87.hyperfine_constant.7p3_2.allegrini-aiv77-b`. The electric-quadrupole operator for B is unavailable
- `rb87.hyperfine_constant.8d3_2.allegrini-bhs76b-b`. The electric-quadrupole operator for B is unavailable
- `rb87.hyperfine_constant.8p3_2.allegrini-aiv77-b`. The electric-quadrupole operator for B is unavailable
- `rb87.hyperfine_constant.9d3_2.allegrini-bhs76b-b`. The electric-quadrupole operator for B is unavailable
- `rb87.hyperfine_constant.9d5_2.allegrini-gkm90-b`. The electric-quadrupole operator for B is unavailable
- `rb87.hyperfine_constant.9p3_2.allegrini-bhs76b-b`. The electric-quadrupole operator for B is unavailable
- `rb87.hyperfine_splitting.6p3_2f0-f1.glaser2019`. Hyperfine intervals with J above 1/2 require the quadrupole operator
- `rb87.hyperfine_splitting.6p3_2f1-f2.glaser2019`. Hyperfine intervals with J above 1/2 require the quadrupole operator
- `rb87.hyperfine_splitting.6p3_2f2-f3.glaser2019`. Hyperfine intervals with J above 1/2 require the quadrupole operator
- `rb87.other-hyperfine_constant_c.5p3_2.allegrini-gerginov09`. The magnetic-octupole operator for C is unavailable
- `rb87.tuneout_wavelength.5s.herold2012-421`. This crossing involves the 6P lines. tuneout finds the ground-state zero between the 5P D lines
- `rb87.tuneout_wavelength.5s.herold2012-423`. This crossing involves the 6P lines. tuneout finds the ground-state zero between the 5P D lines
- `rb87.tuneout_wavelength.5s1_2f1mf0.schmidt2016`. This F=1, mF=0 zero includes the tensor contribution. tuneout gives a scalar zero
- `rb87.tuneout_wavelength.5s1_2f1mf0.schmidt2016-model`. This F=1, mF=0 zero includes the tensor contribution. tuneout gives a scalar zero

## No answer reasons

- `rb.isotope_shift.5s1_2-5p1_2.banerjee2002`. Error: Rb level 5P1/2 is not connected to ground 5S1/2 by retained transitions
- `rb.isotope_shift.5s1_2-5p3_2.banerjee2002`. Error: Rb level 5P3/2 is not connected to ground 5S1/2 by retained transitions
- `rb.isotope_shift.7s1_2.barmes2013`. Error: Rb level 7S1/2 is not connected to ground 5S1/2 by retained transitions
- `rb85.hyperfine_constant.10d3_2.allegrini-gkm93-a`. Error: 10D3/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 0.09803 Ha, probability 2.323e-2)
- `rb85.hyperfine_constant.10s1_2.allegrini-otto02-a`. Error: 10S1/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 0.03240 Ha, probability 1.057e-1)
- `rb85.hyperfine_constant.10s1_2.allegrini-sw79-a`. Error: 10S1/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 0.03240 Ha, probability 1.057e-1)
- `rb85.hyperfine_constant.10s1_2.allegrini-wa-a`. Error: 10S1/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 0.03240 Ha, probability 1.057e-1)
- `rb85.hyperfine_constant.11d3_2.allegrini-gkm93-a`. Error: 11D3/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 0.28855 Ha, probability 3.918e-3)
- `rb85.hyperfine_constant.11s1_2.allegrini-otto02-a`. Error: 11S1/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 0.07106 Ha, probability 5.311e-2)
- `rb85.hyperfine_constant.11s1_2.allegrini-sw79-a`. Error: 11S1/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 0.07106 Ha, probability 5.311e-2)
- `rb85.hyperfine_constant.11s1_2.allegrini-wa-a`. Error: 11S1/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 0.07106 Ha, probability 5.311e-2)
- `rb85.hyperfine_constant.12s1_2.allegrini-sw79-a`. Error: 12S1/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 0.30402 Ha, probability 4.421e-3)
- `rb85.hyperfine_constant.13s1_2.allegrini-sw79-a`. Error: 13S1/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 1.31443 Ha, probability 8.532e-4)
- `rb85.hyperfine_constant.6d3_2.allegrini-hogervorst75-a`. Error: 6D3/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy -0.01943 Ha, probability 7.056e-3)
- `rb85.hyperfine_constant.6d3_2.allegrini-vwbh86-a`. Error: 6D3/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy -0.01943 Ha, probability 7.056e-3)
- `rb85.hyperfine_constant.6d3_2.allegrini-wa-a`. Error: 6D3/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy -0.01943 Ha, probability 7.056e-3)
- `rb85.hyperfine_constant.6d5_2.allegrini-brandenberger15-a`. Error: 6D5/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy -0.01946 Ha, probability 7.036e-3)
- `rb85.hyperfine_constant.7d3_2.allegrini-hogervorst75-a`. Error: 7D3/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy -0.00300 Ha, probability 2.186e-2)
- `rb85.hyperfine_constant.7d3_2.allegrini-otto02-a`. Error: 7D3/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy -0.00300 Ha, probability 2.186e-2)
- `rb85.hyperfine_constant.7d3_2.allegrini-vws91a-a`. Error: 7D3/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy -0.00300 Ha, probability 2.186e-2)
- `rb85.hyperfine_constant.7d3_2.allegrini-wa-a`. Error: 7D3/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy -0.00300 Ha, probability 2.186e-2)
- `rb85.hyperfine_constant.7d5_2.allegrini-hogervorst75-a`. Error: 7D5/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy -0.00303 Ha, probability 2.185e-2)
- `rb85.hyperfine_constant.7p1_2.allegrini-feiertag73-a`. Error: 7P1/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy -0.02516 Ha, probability 3.888e-3)
- `rb85.hyperfine_constant.7p3_2.allegrini-bucka61-a`. Error: 7P3/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy -0.02499 Ha, probability 4.012e-3)
- `rb85.hyperfine_constant.8d3_2.allegrini-hogervorst75-a`. Error: 8D3/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 0.01855 Ha, probability 5.068e-2)
- `rb85.hyperfine_constant.8d3_2.allegrini-vwlk93-a`. Error: 8D3/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 0.01855 Ha, probability 5.068e-2)
- `rb85.hyperfine_constant.8d3_2.allegrini-wa-a`. Error: 8D3/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 0.01855 Ha, probability 5.068e-2)
- `rb85.hyperfine_constant.8d5_2.allegrini-hogervorst75-a`. Error: 8D5/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 0.01853 Ha, probability 5.066e-2)
- `rb85.hyperfine_constant.8p3_2.allegrini-zuputlitz68-a`. Error: 8P3/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy -0.00838 Ha, probability 1.969e-2)
- `rb85.hyperfine_constant.8s1_2.allegrini-gupta73-a`. Error: 8S1/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy -0.01629 Ha, probability 1.329e-2)
- `rb85.hyperfine_constant.8s1_2.allegrini-otto02-a`. Error: 8S1/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy -0.01629 Ha, probability 1.329e-2)
- `rb85.hyperfine_constant.8s1_2.allegrini-wa-a`. Error: 8S1/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy -0.01629 Ha, probability 1.329e-2)
- `rb85.hyperfine_constant.9d3_2.allegrini-km94-a`. Error: 9D3/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 0.04557 Ha, probability 1.038e-1)
- `rb85.hyperfine_constant.9s1_2.allegrini-otto02-a`. Error: 9S1/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 0.00441 Ha, probability 3.385e-2)
- `rb85.hyperfine_constant.9s1_2.allegrini-sw79-a`. Error: 9S1/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 0.00441 Ha, probability 3.385e-2)
- `rb85.hyperfine_constant.9s1_2.allegrini-wa-a`. Error: 9S1/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 0.00441 Ha, probability 3.385e-2)
- `rb85.hyperfine_splitting.42p1_2.cardman2022`. Error: 42P1/2 outside the radial box basis (maximum L = 4, 20 virtual orbitals per channel)
- `rb85.hyperfine_splitting.43p1_2.cardman2022`. Error: 43P1/2 outside the radial box basis (maximum L = 4, 20 virtual orbitals per channel)
- `rb85.hyperfine_splitting.43s1_2.ramos2019`. Error: 43S1/2 outside the radial box basis (maximum L = 4, 20 virtual orbitals per channel)
- `rb85.hyperfine_splitting.44p1_2.cardman2022`. Error: 44P1/2 outside the radial box basis (maximum L = 4, 20 virtual orbitals per channel)
- `rb85.hyperfine_splitting.44s1_2.ramos2019`. Error: 44S1/2 outside the radial box basis (maximum L = 4, 20 virtual orbitals per channel)
- `rb85.hyperfine_splitting.45s1_2.ramos2019`. Error: 45S1/2 outside the radial box basis (maximum L = 4, 20 virtual orbitals per channel)
- `rb85.hyperfine_splitting.46p1_2.cardman2022`. Error: 46P1/2 outside the radial box basis (maximum L = 4, 20 virtual orbitals per channel)
- `rb85.hyperfine_splitting.46s1_2.ramos2019`. Error: 46S1/2 outside the radial box basis (maximum L = 4, 20 virtual orbitals per channel)
- `rb87.hyperfine_constant.10d3_2.allegrini-gkm91-a`. Error: 10D3/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 0.09805 Ha, probability 2.322e-2)
- `rb87.hyperfine_constant.10d5_2.allegrini-gkm87-a`. Error: 10D5/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 0.09813 Ha, probability 2.323e-2)
- `rb87.hyperfine_constant.10p3_2.allegrini-bhs76b-a`. Error: 10P3/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 0.04309 Ha, probability 1.156e-1)
- `rb87.hyperfine_constant.10s1_2.allegrini-ftg77-a`. Error: 10S1/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 0.03240 Ha, probability 1.058e-1)
- `rb87.hyperfine_constant.10s1_2.allegrini-otto02-a`. Error: 10S1/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 0.03240 Ha, probability 1.058e-1)
- `rb87.hyperfine_constant.10s1_2.allegrini-sw79-a`. Error: 10S1/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 0.03240 Ha, probability 1.058e-1)
- `rb87.hyperfine_constant.11d3_2.allegrini-gkm91-a`. Error: 11D3/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 0.28866 Ha, probability 3.917e-3)
- `rb87.hyperfine_constant.11d5_2.allegrini-gkm89-a`. Error: 11D5/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 0.28961 Ha, probability 3.908e-3)
- `rb87.hyperfine_constant.11s1_2.allegrini-ftg77-a`. Error: 11S1/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 0.07107 Ha, probability 5.308e-2)
- `rb87.hyperfine_constant.11s1_2.allegrini-otto02-a`. Error: 11S1/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 0.07107 Ha, probability 5.308e-2)
- `rb87.hyperfine_constant.11s1_2.allegrini-sw79-a`. Error: 11S1/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 0.07107 Ha, probability 5.308e-2)
- `rb87.hyperfine_constant.11s1_2.farley1977`. Error: 11S1/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 0.07107 Ha, probability 5.308e-2)
- `rb87.hyperfine_constant.12d3_2.allegrini-gkm91-a`. Error: 12D3/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 0.86756 Ha, probability 1.139e-3)
- `rb87.hyperfine_constant.12d5_2.allegrini-gkm89-a`. Error: 12D5/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 0.87139 Ha, probability 1.134e-3)
- `rb87.hyperfine_constant.12s1_2.allegrini-sw79-a`. Error: 12S1/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 0.30418 Ha, probability 4.419e-3)
- `rb87.hyperfine_constant.13d5_2.allegrini-gkm89-a`. Error: 13D5/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 2.59338 Ha, probability 3.682e-4)
- `rb87.hyperfine_constant.13s1_2.allegrini-sw79-a`. Error: 13S1/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 1.31539 Ha, probability 8.529e-4)
- `rb87.hyperfine_constant.6d3_2.allegrini-st75-a`. Error: 6D3/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy -0.01943 Ha, probability 7.058e-3)
- `rb87.hyperfine_constant.6d5_2.allegrini-brandenberger15-a`. Error: 6D5/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy -0.01946 Ha, probability 7.038e-3)
- `rb87.hyperfine_constant.6d5_2.allegrini-hogervorst75-a`. Error: 6D5/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy -0.01946 Ha, probability 7.038e-3)
- `rb87.hyperfine_constant.7d3_2.allegrini-otto02-a`. Error: 7D3/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy -0.00300 Ha, probability 2.187e-2)
- `rb87.hyperfine_constant.7d3_2.allegrini-st75-a`. Error: 7D3/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy -0.00300 Ha, probability 2.187e-2)
- `rb87.hyperfine_constant.7d5_2.allegrini-hogervorst75-a`. Error: 7D5/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy -0.00303 Ha, probability 2.185e-2)
- `rb87.hyperfine_constant.7d5_2.allegrini-otto02-a`. Error: 7D5/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy -0.00303 Ha, probability 2.185e-2)
- `rb87.hyperfine_constant.7d5_2.allegrini-wa-a`. Error: 7D5/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy -0.00303 Ha, probability 2.185e-2)
- `rb87.hyperfine_constant.7p1_2.allegrini-feiertag73-a`. Error: 7P1/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy -0.02516 Ha, probability 3.890e-3)
- `rb87.hyperfine_constant.7p2p1_2.safronova2011`. Error: 7P1/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy -0.02516 Ha, probability 3.890e-3)
- `rb87.hyperfine_constant.7p3_2.allegrini-aiv77-a`. Error: 7P3/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy -0.02499 Ha, probability 4.013e-3)
- `rb87.hyperfine_constant.8d3_2.allegrini-bhs76b-a`. Error: 8D3/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 0.01855 Ha, probability 5.070e-2)
- `rb87.hyperfine_constant.8d5_2.allegrini-hogervorst75-a`. Error: 8D5/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 0.01853 Ha, probability 5.068e-2)
- `rb87.hyperfine_constant.8d5_2.allegrini-otto02-a`. Error: 8D5/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 0.01853 Ha, probability 5.068e-2)
- `rb87.hyperfine_constant.8d5_2.allegrini-wa-a`. Error: 8D5/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 0.01853 Ha, probability 5.068e-2)
- `rb87.hyperfine_constant.8p1_2.allegrini-tfg75-a`. Error: 8P1/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy -0.00860 Ha, probability 1.949e-2)
- `rb87.hyperfine_constant.8p3_2.allegrini-aiv77-a`. Error: 8P3/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy -0.00838 Ha, probability 1.969e-2)
- `rb87.hyperfine_constant.8s1_2.allegrini-otto02-a`. Error: 8S1/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy -0.01629 Ha, probability 1.330e-2)
- `rb87.hyperfine_constant.8s1_2.allegrini-tg75-a`. Error: 8S1/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy -0.01629 Ha, probability 1.330e-2)
- `rb87.hyperfine_constant.8s1_2.allegrini-wa-a`. Error: 8S1/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy -0.01629 Ha, probability 1.330e-2)
- `rb87.hyperfine_constant.9d3_2.allegrini-bhs76b-a`. Error: 9D3/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 0.04557 Ha, probability 1.038e-1)
- `rb87.hyperfine_constant.9d3_2.allegrini-otto02-a`. Error: 9D3/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 0.04557 Ha, probability 1.038e-1)
- `rb87.hyperfine_constant.9d5_2.allegrini-bhs76b-a`. Error: 9D5/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 0.04556 Ha, probability 1.039e-1)
- `rb87.hyperfine_constant.9d5_2.allegrini-gkm90-a`. Error: 9D5/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 0.04556 Ha, probability 1.039e-1)
- `rb87.hyperfine_constant.9p3_2.allegrini-bhs76b-a`. Error: 9P3/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 0.01402 Ha, probability 4.813e-2)
- `rb87.hyperfine_constant.9s1_2.allegrini-otto02-a`. Error: 9S1/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 0.00441 Ha, probability 3.386e-2)
- `rb87.hyperfine_constant.9s1_2.allegrini-sw79-a`. Error: 9S1/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 0.00441 Ha, probability 3.386e-2)
- `rb87.hyperfine_constant.9s1_2.allegrini-tg75-a`. Error: 9S1/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 0.00441 Ha, probability 3.386e-2)
- `rb87.hyperfine_splitting.20s1_2.tauschinsky2013`. Error: 20S1/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 8438.00708 Ha, probability 5.650e-8)
- `rb87.hyperfine_splitting.21s1_2.tauschinsky2013`. Error: 21S1/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 18259.59229 Ha, probability 1.784e-8)
- `rb87.hyperfine_splitting.22s1_2.tauschinsky2013`. Error: 22S1/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 35634.57337 Ha, probability 5.507e-9)
- `rb87.hyperfine_splitting.23s1_2.tauschinsky2013`. Error: 23S1/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 64188.02961 Ha, probability 1.718e-9)
- `rb87.hyperfine_splitting.24s1_2.tauschinsky2013`. Error: 24S1/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 109596.86673 Ha, probability 5.666e-10)
- `rb87.isotope_shift.5s1_2-5p1_2.steck`. Error: Rb level 5P1/2 is not connected to ground 5S1/2 by retained transitions
- `rb87.isotope_shift.5s1_2-5p3_2.steck`. Error: Rb level 5P3/2 is not connected to ground 5S1/2 by retained transitions

[^1]: the temperature matches, but direct blackbody photoionization is not covered
[^2]: the temperature matches, but direct blackbody photoionization is not covered. The basis did not converge to 1/10 of the printed precision.
