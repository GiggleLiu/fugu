421 judged: 199 pass, 222 fail, 0 no answer. 45 shown for information. 235 not yet mapped.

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
| rb87.transition_frequency.5s1_2-5p3_2.steck | 384.2304844685 THz | 6.20000e-9 | 384.230 | 5.68434e-14 | 9.16829e-6 | info | -21171.39 | n/a |

## effective_lifetime

N = 47, median r = 1.06441, within 1: 21 (44.7%), within 3: 44 (93.6%), within 10: 47 (100.0%).

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| lifetime | rel 0.0451792 | 0 | 0 | 8 | 33 | 6 | — |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| rb.lifetime.30s1_2.nascimento2006 | 14.5 µs | 1.20000 | 15.4379 | 0.937886 | 0.781572 | pass |  |  |
| rb.lifetime.38d5_2.nascimento2006 | 30 µs | 2.00000 | 32.1639 | 2.16395 | 1.08197 | pass |  |  |
| rb85.lifetime.28s1_2.branden2010 | 15.2 µs | 0.700000 | 12.6515 | -2.54847 | 3.64067 | fail | -3.61[^1] | -3.46[^1] |
| rb85.lifetime.29d5_2.branden2010 | 13.5 µs | 0.700000 | 15.7075 | 2.20746 | 3.15352 | fail | 4.08[^2] | 3.25[^1] |
| rb85.lifetime.29s1_2.branden2010 | 14.9 µs | 0.800000 | 14.0046 | -0.895364 | 1.11920 | pass | -1.09[^1] | -0.94[^1] |
| rb85.lifetime.30d5_2.branden2010 | 15.8 µs | 0.500000 | 17.2066 | 1.40658 | 2.81317 | pass | 4.24[^2] | 2.98[^1] |
| rb85.lifetime.30s1_2.branden2010 | 18.9 µs | 0.800000 | 15.4379 | -3.46211 | 4.32764 | fail | -4.29[^1] | -4.13[^1] |
| rb85.lifetime.31d5_2.branden2010 | 19.5 µs | 1.50000 | 18.7861 | -0.713907 | 0.475938 | pass | 0.04[^2] | -0.41[^1] |
| rb85.lifetime.31s1_2.branden2010 | 17.9 µs | 0.800000 | 16.9522 | -0.947769 | 1.18471 | pass | -1.14[^1] | -0.97[^1] |
| rb85.lifetime.32d5_2.branden2010 | 19.9 µs | 1.20000 | 20.4469 | 0.546897 | 0.455748 | pass | 1.16[^2] | 0.55[^1] |
| rb85.lifetime.32s1_2.branden2010 | 18.1 µs | 0.500000 | 18.5486 | 0.448565 | 0.897129 | pass | 0.98[^1] | 1.28[^1] |
| rb85.lifetime.33d5_2.branden2010 | 20.5 µs | 2.30000 | 22.1899 | 1.68985 | 0.734719 | pass | 1.13[^2] | 0.79[^1] |
| rb85.lifetime.33s1_2.branden2010 | 20.1 µs | 0.800000 | 20.2277 | 0.127725 | 0.159656 | pass | 0.22[^2] | 0.42[^1] |
| rb85.lifetime.34d5_2.branden2010 | 24.1 µs | 0.600000 | 24.0158 | -0.0842265 | 0.140377 | pass | 1.50[^2] | 0.12[^1] |
| rb85.lifetime.34p3_2.branden2010 | 33.2 µs | 1.40000 | 34.6180 | 1.41802 | 1.01287 | pass | 0.80[^2] | 1.18[^1] |
| rb85.lifetime.34s1_2.branden2010 | 23.8 µs | 1.70000 | 21.9905 | -1.80950 | 1.06441 | pass | -1.03[^2] | -0.93[^1] |
| rb85.lifetime.35d5_2.branden2010 | 25.4 µs | 1.80000 | 25.9254 | 0.525428 | 0.291905 | pass | 0.88[^2] | 0.39[^1] |
| rb85.lifetime.35p3_2.branden2010 | 33.7 µs | 1.50000 | 37.1906 | 3.49060 | 2.32707 | pass | 2.13[^2] | 2.51[^1] |
| rb85.lifetime.35s1_2.branden2010 | 24.4 µs | 1.00000 | 23.8376 | -0.562350 | 0.562350 | pass | -0.50[^2] | -0.31[^1] |
| rb85.lifetime.36d5_2.branden2010 | 28.6 µs | 1.60000 | 27.9196 | -0.680448 | 0.425280 | pass | 0.29[^2] | -0.29[^1] |
| rb85.lifetime.36p3_2.branden2010 | 39.8 µs | 1.30000 | 39.8604 | 0.0603590 | 0.0464300 | pass | -0.18[^2] | 0.28[^1] |
| rb85.lifetime.36s1_2.branden2010 | 25.7 µs | 1.40000 | 25.7699 | 0.0698644 | 0.0499031 | pass | 0.10[^2] | 0.24[^1] |
| rb85.lifetime.37d5_2.branden2010 | 31.5 µs | 0.800000 | 29.9988 | -1.50117 | 1.87646 | pass | -0.35[^2] | -1.58[^1] |
| rb85.lifetime.37p3_2.branden2010 | 43.5 µs | 1.90000 | 42.6274 | -0.872551 | 0.459238 | pass | -0.61[^2] | -0.28[^1] |
| rb85.lifetime.37s1_2.branden2010 | 26.8 µs | 1.00000 | 27.7878 | 0.987813 | 0.987813 | pass | 1.07[^2] | 1.28[^1] |
| rb85.lifetime.38d5_2.branden2010 | 32.3 µs | 1.20000 | 32.1639 | -0.136055 | 0.113379 | pass | 0.98[^2] | 0.11[^1] |
| rb85.lifetime.38p3_2.branden2010 | 45.1 µs | 2.00000 | 45.4920 | 0.392017 | 0.196008 | pass | 0.05[^2] | 0.38[^1] |
| rb85.lifetime.38s1_2.branden2010 | 28.6 µs | 1.10000 | 29.8921 | 1.29213 | 1.17466 | pass | 1.26[^2] | 1.47[^1] |
| rb85.lifetime.39d5_2.branden2010 | 36.4 µs | 1.40000 | 34.4155 | -1.98448 | 1.41749 | pass | -0.42[^2] | -1.20[^1] |
| rb85.lifetime.39p3_2.branden2010 | 45.9 µs | 1.30000 | 48.4542 | 2.55420 | 1.96477 | pass | 1.75[^2] | 2.27[^1] |
| rb85.lifetime.39s1_2.branden2010 | 34.3 µs | 1.50000 | 32.0834 | -2.21660 | 1.47774 | pass | -1.41[^2] | -1.25[^1] |
| rb85.lifetime.40d5_2.branden2010 | 35 µs | 1.00000 | 36.7542 | 1.75415 | 1.75415 | pass | 3.24[^2] | 2.09[^1] |
| rb85.lifetime.40p3_2.branden2010 | 52.6 µs | 1.30000 | 51.5141 | -1.08588 | 0.835293 | pass | -1.05[^2] | -0.50[^1] |
| rb85.lifetime.40s1_2.branden2010 | 34.2 µs | 0.900000 | 34.3622 | 0.162190 | 0.180211 | pass | 0.32[^2] | 0.60[^1] |
| rb85.lifetime.41d5_2.branden2010 | 36.9 µs | 1.80000 | 39.1804 | 2.28041 | 1.26690 | pass | 2.15[^2] | 1.47[^1] |
| rb85.lifetime.41p3_2.branden2010 | 58.7 µs | 3.00000 | 54.6719 | -4.02812 | 1.34271 | pass | -1.43[^2] | -1.18[^1] |
| rb85.lifetime.41s1_2.branden2010 | 38.1 µs | 2.10000 | 36.7290 | -1.37096 | 0.652838 | pass | -0.59[^2] | -0.46[^1] |
| rb85.lifetime.42d5_2.branden2010 | 38.7 µs | 2.40000 | 41.6948 | 2.99485 | 1.24785 | pass | 1.95[^2] | 1.42[^1] |
| rb85.lifetime.42p3_2.branden2010 | 60.3 µs | 1.70000 | 57.9276 | -2.37240 | 1.39553 | pass | -1.55[^2] | -1.09[^1] |
| rb85.lifetime.42s1_2.branden2010 | 40.9 µs | 1.20000 | 39.1845 | -1.71554 | 1.42962 | pass | -1.31[^2] | -1.07[^1] |
| rb85.lifetime.43d5_2.branden2010 | 38.9 µs | 3.00000 | 44.2980 | 5.39796 | 1.79932 | pass | 2.39[^2] | 1.95[^1] |
| rb85.lifetime.43p3_2.branden2010 | 60.2 µs | 2.80000 | 61.2814 | 1.08138 | 0.386206 | pass | 0.30[^2] | 0.59[^1] |
| rb85.lifetime.43s1_2.branden2010 | 40.1 µs | 1.60000 | 41.7289 | 1.62892 | 1.01808 | pass | 1.12[^2] | 1.31[^1] |
| rb85.lifetime.44d5_2.branden2010 | 42 µs | 3.20000 | 46.9903 | 4.99029 | 1.55946 | pass | 2.15[^2] | 1.71[^1] |
| rb85.lifetime.44p3_2.branden2010 | 64.2 µs | 2.60000 | 64.7333 | 0.533308 | 0.205119 | pass | 0.11[^2] | 0.44[^1] |
| rb85.lifetime.44s1_2.branden2010 | 47 µs | 1.70000 | 44.3629 | -2.63711 | 1.55124 | pass | -1.45[^2] | -1.26[^1] |
| rb85.lifetime.45s1_2.branden2010 | 50.8 µs | 2.40000 | 47.0868 | -3.71320 | 1.54717 | pass | -1.47[^2] | -1.33[^1] |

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

N = 246, median r = 6.70001, within 1: 56 (22.8%), within 3: 88 (35.8%), within 10: 145 (58.9%).

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| hyperfine_constant | rel 0.0466386 | 0 | 0 | 57 | 101 | 88 | — |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| rb85.hyperfine_constant.10d3_2.allegrini-gkm93-a | 0.393 MHz | 0.00800000 | 0.336668 | -0.0563320 | 7.04150 | fail |  |  |
| rb85.hyperfine_constant.10d3_2.allegrini-gkm93-b | 0.141 MHz | 0.0130000 | 0.129552 | -0.0114481 | 0.880625 | pass |  |  |
| rb85.hyperfine_constant.10s1_2.allegrini-otto02-a | 22.2 MHz | 1.60000 | 16.6968 | -5.50315 | 3.43947 | fail |  |  |
| rb85.hyperfine_constant.10s1_2.allegrini-sw79-a | 23 MHz | 3.00000 | 16.6968 | -6.30315 | 2.10105 | pass |  |  |
| rb85.hyperfine_constant.10s1_2.allegrini-wa-a | 22.4 MHz | 1.40000 | 16.6968 | -5.70315 | 4.07368 | fail |  |  |
| rb85.hyperfine_constant.11d3_2.allegrini-gkm93-a | 0.283 MHz | 0.00600000 | 0.242808 | -0.0401917 | 6.69861 | fail |  |  |
| rb85.hyperfine_constant.11d3_2.allegrini-gkm93-b | 0.1 MHz | 0.0110000 | 0.0934341 | -0.00656590 | 0.596900 | pass |  |  |
| rb85.hyperfine_constant.11s1_2.allegrini-otto02-a | 17.1 MHz | 1.90000 | 11.0956 | -6.00437 | 3.16020 | fail |  |  |
| rb85.hyperfine_constant.11s1_2.allegrini-sw79-a | 13 MHz | 6.00000 | 11.0956 | -1.90437 | 0.317395 | pass |  |  |
| rb85.hyperfine_constant.11s1_2.allegrini-wa-a | 16.7 MHz | 1.80000 | 11.0956 | -5.60437 | 3.11354 | fail |  |  |
| rb85.hyperfine_constant.12s1_2.allegrini-sw79-a | 7.3 MHz | 0.200000 | 7.74539 | 0.445392 | 2.22696 | pass |  |  |
| rb85.hyperfine_constant.13s1_2.allegrini-sw79-a | 8.3 MHz | 0.400000 | 5.61944 | -2.68056 | 6.70140 | fail |  |  |
| rb85.hyperfine_constant.4d3_2.allegrini-lam80-a | 7.3 MHz | 0.500000 | 6.54886 | -0.751137 | 1.50227 | pass |  |  |
| rb85.hyperfine_constant.4d3_2.allegrini-moon09-a | 7.329 MHz | 0.0350000 | 6.54886 | -0.780137 | 22.2896 | fail |  |  |
| rb85.hyperfine_constant.4d3_2.allegrini-moon09-b | 4.52 MHz | 0.230000 | 3.77808 | -0.741923 | 3.22575 | fail |  |  |
| rb85.hyperfine_constant.4d5_2.allegrini-lam80-a | -5.2 MHz | 0.300000 | -4.33513 | 0.864875 | 2.88292 | pass |  |  |
| rb85.hyperfine_constant.4d5_2.allegrini-leemoon15-a | -5.008 MHz | 0.00900000 | -4.33513 | 0.672875 | 74.7639 | fail |  |  |
| rb85.hyperfine_constant.4d5_2.allegrini-leemoon15-b | 7.15 MHz | 0.150000 | 5.50090 | -1.64910 | 10.9940 | fail |  |  |
| rb85.hyperfine_constant.4d5_2.allegrini-sinclair94-a | -5.06 MHz | 0.100000 | -4.33513 | 0.724875 | 7.24875 | fail |  |  |
| rb85.hyperfine_constant.4d5_2.allegrini-sinclair94-b | 7.42 MHz | 0.150000 | 5.50090 | -1.91910 | 12.7940 | info |  |  |
| rb85.hyperfine_constant.4d5_2.allegrini-wa-a | -4.983 MHz | 0.00700000 | -4.33513 | 0.647875 | 92.5535 | fail |  |  |
| rb85.hyperfine_constant.4d5_2.allegrini-wa-b | 6.7 MHz | 0.210000 | 5.50090 | -1.19910 | 5.70998 | fail |  |  |
| rb85.hyperfine_constant.4d5_2.allegrini-wang14b-a | -4.978 MHz | 0.00400000 | -4.33513 | 0.642875 | 160.719 | fail |  |  |
| rb85.hyperfine_constant.4d5_2.allegrini-wang14b-b | 6.56 MHz | 0.0520000 | 5.50090 | -1.05910 | 20.3672 | info |  |  |
| rb85.hyperfine_constant.5d3_2.allegrini-gabbanini99-a | 4.43 MHz | 0.280000 | 3.85191 | -0.578086 | 2.06459 | pass |  |  |
| rb85.hyperfine_constant.5d3_2.allegrini-gabbanini99-b | 1.7 MHz | 2.40000 | 1.67525 | -0.0247550 | 0.0103146 | pass |  |  |
| rb85.hyperfine_constant.5d3_2.allegrini-nez93-a | 4.2699 MHz | 0.000200000 | 3.85191 | -0.417986 | 2089.93 | fail |  |  |
| rb85.hyperfine_constant.5d3_2.allegrini-nez93-b | 1.9106 MHz | 0.000800000 | 1.67525 | -0.235355 | 294.194 | fail |  |  |
| rb85.hyperfine_constant.5d5_2.allegrini-gabbanini99-a | -2.31 MHz | 0.230000 | -1.97467 | 0.335330 | 1.45796 | pass |  |  |
| rb85.hyperfine_constant.5d5_2.allegrini-gabbanini99-b | 2.7 MHz | 2.70000 | 2.37761 | -0.322388 | 0.119403 | pass |  |  |
| rb85.hyperfine_constant.5d5_2.allegrini-grove95-a | -2.196 MHz | 0.0520000 | -1.97467 | 0.221330 | 4.25636 | fail |  |  |
| rb85.hyperfine_constant.5d5_2.allegrini-grove95-b | 2.51 MHz | 0.530000 | 2.37761 | -0.132388 | 0.249788 | pass |  |  |
| rb85.hyperfine_constant.5d5_2.allegrini-nez93-a | -2.2112 MHz | 0.00120000 | -1.97467 | 0.236530 | 197.109 | fail |  |  |
| rb85.hyperfine_constant.5d5_2.allegrini-nez93-b | 2.6804 MHz | 0.0200000 | 2.37761 | -0.302788 | 15.1394 | fail |  |  |
| rb85.hyperfine_constant.5d5_2.allegrini-yang17-a | -2.222 MHz | 0.0190000 | -1.97467 | 0.247330 | 13.0174 | fail |  |  |
| rb85.hyperfine_constant.5d5_2.allegrini-yang17-b | 2.664 MHz | 0.130000 | 2.37761 | -0.286388 | 2.20298 | pass |  |  |
| rb85.hyperfine_constant.5p1_2.allegrini-banerjee04-a | 120.64 MHz | 0.0200000 | 119.086 | -1.55359 | 77.6795 | info |  |  |
| rb85.hyperfine_constant.5p1_2.allegrini-barwood91-a | 120.499 MHz | 0.0100000 | 119.086 | -1.41259 | 141.259 | info |  |  |
| rb85.hyperfine_constant.5p1_2.allegrini-beacham71-a | 120.72 MHz | 0.250000 | 119.086 | -1.63359 | 6.53436 | fail |  |  |
| rb85.hyperfine_constant.5p1_2.allegrini-das06a-a | 120.645 MHz | 0.00500000 | 119.086 | -1.55859 | 311.718 | info |  |  |
| rb85.hyperfine_constant.5p1_2.allegrini-maric08-a | 120.5 MHz | 0.0130000 | 119.086 | -1.41359 | 108.738 | info |  |  |
| rb85.hyperfine_constant.5p1_2.allegrini-wa-a | 120.605 MHz | 0.0290000 | 119.086 | -1.51859 | 52.3652 | fail |  |  |
| rb85.hyperfine_constant.5p1_2.rupasinghe2022 | 120.79 MHz | 0.290000 | 119.086 | -1.70359 | 5.87445 | fail |  |  |
| rb85.hyperfine_constant.5p1_2.steck | 120.527 MHz | 0.0560000 | 119.086 | -1.44059 | 25.7248 | fail |  |  |
| rb85.hyperfine_constant.5p3_2.allegrini-aiv77-a | 25.009 MHz | 0.0220000 | 24.6855 | -0.323477 | 14.7035 | fail |  |  |
| rb85.hyperfine_constant.5p3_2.allegrini-aiv77-b | 25.88 MHz | 0.0300000 | 24.5679 | -1.31211 | 43.7371 | fail |  |  |
| rb85.hyperfine_constant.5p3_2.allegrini-banerjee03-a | 25.041 MHz | 0.00600000 | 24.6855 | -0.355477 | 59.2462 | fail |  |  |
| rb85.hyperfine_constant.5p3_2.allegrini-banerjee03-b | 26.013 MHz | 0.0250000 | 24.5679 | -1.44511 | 57.8045 | info |  |  |
| rb85.hyperfine_constant.5p3_2.allegrini-barwood91-a | 24.988 MHz | 0.0310000 | 24.6855 | -0.302477 | 9.75734 | fail |  |  |
| rb85.hyperfine_constant.5p3_2.allegrini-barwood91-b | 25.693 MHz | 0.0310000 | 24.5679 | -1.12511 | 36.2939 | info |  |  |
| rb85.hyperfine_constant.5p3_2.allegrini-das08-a | 25.0403 MHz | 0.00110000 | 24.6855 | -0.354777 | 322.525 | fail |  |  |
| rb85.hyperfine_constant.5p3_2.allegrini-das08-b | 26.0084 MHz | 0.00490000 | 24.5679 | -1.44051 | 293.982 | info |  |  |
| rb85.hyperfine_constant.5p3_2.allegrini-rapol03-a | 25.038 MHz | 0.00500000 | 24.6855 | -0.352477 | 70.4955 | fail |  |  |
| rb85.hyperfine_constant.5p3_2.allegrini-rapol03-b | 26.011 MHz | 0.0220000 | 24.5679 | -1.44311 | 65.5960 | info |  |  |
| rb85.hyperfine_constant.5p3_2.allegrini-thibault81b-a | 25.3 MHz | 0.400000 | 24.6855 | -0.614477 | 1.53619 | pass |  |  |
| rb85.hyperfine_constant.5p3_2.allegrini-thibault81b-b | 21.4 MHz | 4.00000 | 24.5679 | 3.16789 | 0.791972 | pass |  |  |
| rb85.hyperfine_constant.5p3_2.allegrini-wa-a | 25.0401 MHz | 0.00110000 | 24.6855 | -0.354577 | 322.343 | fail |  |  |
| rb85.hyperfine_constant.5p3_2.allegrini-wa-b | 26 MHz | 0.0220000 | 24.5679 | -1.43211 | 65.0960 | fail |  |  |
| rb85.hyperfine_constant.5p3_2.steck-a | 25.0354 MHz | 0.00690000 | 24.6855 | -0.349877 | 50.7069 | fail |  |  |
| rb85.hyperfine_constant.5p3_2.steck-b | 25.898 MHz | 0.0910000 | 24.5679 | -1.33011 | 14.6166 | fail |  |  |
| rb85.hyperfine_constant.5s1_2.allegrini-barwood91-a | 1011.894 MHz | 0.00900000 | 1017.83 | 5.93229 | 659.143 | fail |  |  |
| rb85.hyperfine_constant.5s1_2.allegrini-duong93-a | 1011.9108 MHz | 0.000300000 | 1017.83 | 5.91549 | 19718.3 | fail |  |  |
| rb85.hyperfine_constant.5s1_2.allegrini-shiner07-a | 1011.914 MHz | 0.0120000 | 1017.83 | 5.91229 | 492.691 | fail |  |  |
| rb85.hyperfine_constant.5s1_2.allegrini-tetu76-a | 1011.910813 MHz | 2.00000e-6 | 1017.83 | 5.91548 | 2.95774e6 | fail |  |  |
| rb85.hyperfine_constant.5s1_2.allegrini-wang19-a | 1011.9108149406 MHz | 1.00000e-10 | 1017.83 | 5.91548 | 5.91548e10 | fail |  |  |
| rb85.hyperfine_constant.5s1_2.steck | 1.011910813 GHz | 2.00000e-9 | 1.01783 | 0.00591548 | 2.95774e6 | fail |  |  |
| rb85.hyperfine_constant.6d3_2.allegrini-hogervorst75-a | 2.28 MHz | 0.0600000 | 2.11180 | -0.168200 | 2.80333 | pass |  |  |
| rb85.hyperfine_constant.6d3_2.allegrini-vwbh86-a | 2.32 MHz | 0.0600000 | 2.11180 | -0.208200 | 3.47000 | fail |  |  |
| rb85.hyperfine_constant.6d3_2.allegrini-vwbh86-b | 1.62 MHz | 0.0600000 | 0.812633 | -0.807367 | 13.4561 | fail |  |  |
| rb85.hyperfine_constant.6d3_2.allegrini-wa-a | 2.3 MHz | 0.0400000 | 2.11180 | -0.188200 | 4.70500 | fail |  |  |
| rb85.hyperfine_constant.6d5_2.allegrini-brandenberger15-a | -1.069 MHz | 0.0180000 | -0.945016 | 0.123984 | 6.88800 | fail |  |  |
| rb85.hyperfine_constant.6d5_2.allegrini-brandenberger15-b | -0.41 MHz | 0.410000 | 1.13913 | 1.54913 | 3.77837 | fail |  |  |
| rb85.hyperfine_constant.6p1_2.allegrini-feiertag73-a | 39.11 MHz | 0.0300000 | 38.7620 | -0.347972 | 11.5991 | fail |  |  |
| rb85.hyperfine_constant.6p1_2.allegrini-glaser20-a | 39.47 MHz | 0.0320000 | 38.7620 | -0.707972 | 22.1241 | fail |  |  |
| rb85.hyperfine_constant.6p1_2.allegrini-shiner07-a | 39.123 MHz | 0.00900000 | 38.7620 | -0.360972 | 40.1080 | fail |  |  |
| rb85.hyperfine_constant.6p1_2.allegrini-wa-a | 39.122 MHz | 0.00900000 | 38.7620 | -0.359972 | 39.9969 | fail |  |  |
| rb85.hyperfine_constant.6p1_2.glaser2019-a | 39.47 MHz | 0.500000 | 38.7620 | -0.707972 | 1.41594 | pass |  |  |
| rb85.hyperfine_constant.6p3_2.allegrini-aiv77-a | 8.179 MHz | 0.0120000 | 8.07016 | -0.108837 | 9.06972 | fail |  |  |
| rb85.hyperfine_constant.6p3_2.allegrini-aiv77-b | 8.19 MHz | 0.0490000 | 7.83658 | -0.353425 | 7.21275 | fail |  |  |
| rb85.hyperfine_constant.6p3_2.allegrini-glaser20-a | 8.1667 MHz | 0.00940000 | 8.07016 | -0.0965367 | 10.2699 | fail |  |  |
| rb85.hyperfine_constant.6p3_2.allegrini-glaser20-b | 8.126 MHz | 0.0540000 | 7.83658 | -0.289425 | 5.35972 | fail |  |  |
| rb85.hyperfine_constant.6p3_2.allegrini-wa-a | 8.171 MHz | 0.00700000 | 8.07016 | -0.100837 | 14.4052 | fail |  |  |
| rb85.hyperfine_constant.6p3_2.allegrini-wa-b | 8.161 MHz | 0.0360000 | 7.83658 | -0.324425 | 9.01180 | fail |  |  |
| rb85.hyperfine_constant.6p3_2.allegrini-zhang17-a | 8.22 MHz | 0.00300000 | 8.07016 | -0.149837 | 49.9456 | fail |  |  |
| rb85.hyperfine_constant.6p3_2.allegrini-zhang17-b | 5.148 MHz | 0.00300000 | 7.83658 | 2.68858 | 896.192 | info |  |  |
| rb85.hyperfine_constant.6p3_2.glaser2019-a | 8.174 MHz | 0.119000 | 8.07016 | -0.103837 | 0.872577 | pass |  |  |
| rb85.hyperfine_constant.6p3_2.glaser2019-b | 8.113 MHz | 0.119000 | 7.83658 | -0.276425 | 2.32290 | pass |  |  |
| rb85.hyperfine_constant.6s1_2.allegrini-mclaughlin22-a | 239.057 MHz | 0.0100000 | 240.511 | 1.45365 | 145.365 | fail |  |  |
| rb85.hyperfine_constant.6s1_2.allegrini-orson21-a | 234 MHz | 30.0000 | 240.511 | 6.51065 | 0.217022 | pass |  |  |
| rb85.hyperfine_constant.6s1_2.allegrini-wa-a | 239.069 MHz | 0.0260000 | 240.511 | 1.44165 | 55.4482 | fail |  |  |
| rb85.hyperfine_constant.6s1_2.perezgalvan2008 | 239.18 MHz | 0.0300000 | 240.511 | 1.33065 | 44.3551 | fail |  |  |
| rb85.hyperfine_constant.7d3_2.allegrini-hogervorst75-a | 1.34 MHz | 0.0100000 | 1.19322 | -0.146781 | 14.6781 | fail |  |  |
| rb85.hyperfine_constant.7d3_2.allegrini-otto02-a | 1.4 MHz | 0.100000 | 1.19322 | -0.206781 | 2.06781 | pass |  |  |
| rb85.hyperfine_constant.7d3_2.allegrini-vws91a-a | 1.415 MHz | 0.0300000 | 1.19322 | -0.221781 | 7.39270 | fail |  |  |
| rb85.hyperfine_constant.7d3_2.allegrini-vws91a-b | 0.31 MHz | 0.0600000 | 0.459158 | 0.149158 | 2.48596 | pass |  |  |
| rb85.hyperfine_constant.7d3_2.allegrini-wa-a | 1.35 MHz | 0.0200000 | 1.19322 | -0.156781 | 7.83905 | fail |  |  |
| rb85.hyperfine_constant.7d5_2.allegrini-hogervorst75-a | -0.55 MHz | 0.100000 | -0.533966 | 0.0160338 | 0.160338 | pass |  |  |
| rb85.hyperfine_constant.7p1_2.allegrini-feiertag73-a | 17.68 MHz | 0.0800000 | 17.5029 | -0.177081 | 2.21351 | pass |  |  |
| rb85.hyperfine_constant.7p3_2.allegrini-bucka61-a | 3.71 MHz | 0.0100000 | 3.65406 | -0.0559373 | 5.59373 | fail |  |  |
| rb85.hyperfine_constant.7p3_2.allegrini-bucka61-b | 3.68 MHz | 0.0800000 | 3.51131 | -0.168689 | 2.10861 | pass |  |  |
| rb85.hyperfine_constant.7s1_2.allegrini-barmes13-a | 94.6807 MHz | 0.00370000 | 94.6320 | -0.0487247 | 13.1688 | fail |  |  |
| rb85.hyperfine_constant.7s1_2.allegrini-chui05-a | 94.658 MHz | 0.0190000 | 94.6320 | -0.0260247 | 1.36972 | pass |  |  |
| rb85.hyperfine_constant.7s1_2.allegrini-krishna05-a | 94.085 MHz | 0.0180000 | 94.6320 | 0.546975 | 30.3875 | info |  |  |
| rb85.hyperfine_constant.7s1_2.allegrini-morgenweg14-a | 94.684 MHz | 0.00200000 | 94.6320 | -0.0520247 | 26.0124 | fail |  |  |
| rb85.hyperfine_constant.7s1_2.allegrini-snadden96-a | 94.7 MHz | 0.100000 | 94.6320 | -0.0680247 | 0.680247 | pass |  |  |
| rb85.hyperfine_constant.7s1_2.allegrini-wa-a | 94.6813 MHz | 0.00150000 | 94.6320 | -0.0493247 | 32.8832 | fail |  |  |
| rb85.hyperfine_constant.7s1_2.gomez2004 | 94.2 MHz | 0.600000 | 94.6320 | 0.431975 | 0.719959 | pass |  |  |
| rb85.hyperfine_constant.7s1_2.morzynski2013 | 94678.4 kHz | 2.30000 | 94632.0 | -46.4247 | 20.1847 | fail |  |  |
| rb85.hyperfine_constant.8d3_2.allegrini-hogervorst75-a | 0.84 MHz | 0.0100000 | 0.736668 | -0.103332 | 10.3332 | fail |  |  |
| rb85.hyperfine_constant.8d3_2.allegrini-vwlk93-a | 0.879 MHz | 0.00800000 | 0.736668 | -0.142332 | 17.7916 | fail |  |  |
| rb85.hyperfine_constant.8d3_2.allegrini-vwlk93-b | 0.15 MHz | 0.0200000 | 0.283474 | 0.133474 | 6.67371 | fail |  |  |
| rb85.hyperfine_constant.8d3_2.allegrini-wa-a | 0.864 MHz | 0.0190000 | 0.736668 | -0.127332 | 6.70171 | fail |  |  |
| rb85.hyperfine_constant.8d5_2.allegrini-hogervorst75-a | -0.35 MHz | 0.0700000 | -0.329675 | 0.0203247 | 0.290352 | pass |  |  |
| rb85.hyperfine_constant.8p3_2.allegrini-zuputlitz68-a | 1.99 MHz | 0.0200000 | 1.95018 | -0.0398158 | 1.99079 | pass |  |  |
| rb85.hyperfine_constant.8p3_2.allegrini-zuputlitz68-b | 1.98 MHz | 0.120000 | 1.87400 | -0.106003 | 0.883356 | pass |  |  |
| rb85.hyperfine_constant.8s1_2.allegrini-gupta73-a | 45.2 MHz | 2.00000 | 47.1162 | 1.91622 | 0.958109 | pass |  |  |
| rb85.hyperfine_constant.8s1_2.allegrini-otto02-a | 47.1 MHz | 2.00000 | 47.1162 | 0.0162177 | 0.00810886 | pass |  |  |
| rb85.hyperfine_constant.8s1_2.allegrini-wa-a | 46.1 MHz | 1.40000 | 47.1162 | 1.01622 | 0.725870 | pass |  |  |
| rb85.hyperfine_constant.9d3_2.allegrini-km94-a | 0.561 MHz | 0.0110000 | 0.485655 | -0.0753454 | 6.84958 | fail |  |  |
| rb85.hyperfine_constant.9d3_2.allegrini-km94-b | 0.2 MHz | 0.0300000 | 0.186883 | -0.0131172 | 0.437240 | pass |  |  |
| rb85.hyperfine_constant.9s1_2.allegrini-otto02-a | 33.5 MHz | 1.50000 | 26.8133 | -6.68674 | 4.45783 | fail |  |  |
| rb85.hyperfine_constant.9s1_2.allegrini-sw79-a | 30 MHz | 2.00000 | 26.8133 | -3.18674 | 1.59337 | pass |  |  |
| rb85.hyperfine_constant.9s1_2.allegrini-wa-a | 32.2 MHz | 1.20000 | 26.8133 | -5.38674 | 4.48895 | fail |  |  |
| rb87.hyperfine_constant.10d3_2.allegrini-gkm91-a | 1.315 MHz | 0.0170000 | 1.14109 | -0.173911 | 10.2301 | fail |  |  |
| rb87.hyperfine_constant.10d3_2.allegrini-gkm91-b | 0.07 MHz | 0.0110000 | 0.0626707 | -0.00732927 | 0.666297 | pass |  |  |
| rb87.hyperfine_constant.10d5_2.allegrini-gkm87-a | -0.51 MHz | 0.0100000 | -0.510623 | -0.000623379 | 0.0623379 | pass |  |  |
| rb87.hyperfine_constant.10d5_2.allegrini-gkm87-b | 0.098 MHz | 0.0110000 | 0.0878474 | -0.0101526 | 0.922964 | pass |  |  |
| rb87.hyperfine_constant.10p3_2.allegrini-bhs76b-a | 2.6 MHz | 0.0800000 | 2.53711 | -0.0628887 | 0.786108 | pass |  |  |
| rb87.hyperfine_constant.10s1_2.allegrini-ftg77-a | 56.3 MHz | 0.200000 | 56.5847 | 0.284656 | 1.42328 | pass |  |  |
| rb87.hyperfine_constant.10s1_2.allegrini-otto02-a | 56.1 MHz | 2.30000 | 56.5847 | 0.484656 | 0.210720 | pass |  |  |
| rb87.hyperfine_constant.10s1_2.allegrini-sw79-a | 70 MHz | 3.00000 | 56.5847 | -13.4153 | 4.47178 | fail |  |  |
| rb87.hyperfine_constant.11d3_2.allegrini-gkm91-a | 0.955 MHz | 0.0110000 | 0.822969 | -0.132031 | 12.0028 | fail |  |  |
| rb87.hyperfine_constant.11d3_2.allegrini-gkm91-b | 0.049 MHz | 0.00600000 | 0.0451990 | -0.00380100 | 0.633501 | pass |  |  |
| rb87.hyperfine_constant.11d5_2.allegrini-gkm89-a | -0.361 MHz | 0.00700000 | -0.368281 | -0.00728080 | 1.04011 | pass |  |  |
| rb87.hyperfine_constant.11d5_2.allegrini-gkm89-b | 0.071 MHz | 0.0110000 | 0.0633589 | -0.00764115 | 0.694650 | pass |  |  |
| rb87.hyperfine_constant.11s1_2.allegrini-ftg77-a | 37.4 MHz | 0.300000 | 37.6024 | 0.202379 | 0.674597 | pass |  |  |
| rb87.hyperfine_constant.11s1_2.allegrini-otto02-a | 37.2 MHz | 3.50000 | 37.6024 | 0.402379 | 0.114965 | pass |  |  |
| rb87.hyperfine_constant.11s1_2.allegrini-sw79-a | 54 MHz | 10.0000 | 37.6024 | -16.3976 | 1.63976 | pass |  |  |
| rb87.hyperfine_constant.11s1_2.farley1977 | 37.4 MHz | 0.300000 | 37.6024 | 0.202379 | 0.674597 | pass |  |  |
| rb87.hyperfine_constant.12d3_2.allegrini-gkm91-a | 0.715 MHz | 0.0120000 | 0.612795 | -0.102205 | 8.51711 | fail |  |  |
| rb87.hyperfine_constant.12d3_2.allegrini-gkm91-b | 0.037 MHz | 0.00800000 | 0.0336558 | -0.00334416 | 0.418020 | pass |  |  |
| rb87.hyperfine_constant.12d5_2.allegrini-gkm89-a | -0.266 MHz | 0.00900000 | -0.274236 | -0.00823577 | 0.915086 | pass |  |  |
| rb87.hyperfine_constant.12d5_2.allegrini-gkm89-b | 0.063 MHz | 0.0140000 | 0.0471794 | -0.0158206 | 1.13004 | pass |  |  |
| rb87.hyperfine_constant.12s1_2.allegrini-sw79-a | 27 MHz | 8.00000 | 26.2486 | -0.751381 | 0.0939226 | pass |  |  |
| rb87.hyperfine_constant.13d5_2.allegrini-gkm89-a | -0.2 MHz | 0.0100000 | -0.209645 | -0.00964477 | 0.964477 | pass |  |  |
| rb87.hyperfine_constant.13d5_2.allegrini-gkm89-b | 0.05 MHz | 0.0200000 | 0.0360672 | -0.0139328 | 0.696641 | pass |  |  |
| rb87.hyperfine_constant.13s1_2.allegrini-sw79-a | 23 MHz | 8.00000 | 19.0439 | -3.95611 | 0.494513 | pass |  |  |
| rb87.hyperfine_constant.4d3_2.allegrini-lam80-a | 25.1 MHz | 0.900000 | 22.1942 | -2.90583 | 3.22870 | fail |  |  |
| rb87.hyperfine_constant.4d3_2.allegrini-moon09-a | 24.75 MHz | 0.120000 | 22.1942 | -2.55583 | 21.2986 | fail |  |  |
| rb87.hyperfine_constant.4d3_2.allegrini-moon09-b | 2.19 MHz | 0.110000 | 1.82726 | -0.362738 | 3.29762 | fail |  |  |
| rb87.hyperfine_constant.4d5_2.allegrini-lam80-a | -16.9 MHz | 0.600000 | -14.6919 | 2.20812 | 3.68021 | fail |  |  |
| rb87.hyperfine_constant.4d5_2.allegrini-leemoon15-a | -16.779 MHz | 0.00600000 | -14.6919 | 2.08712 | 347.854 | fail |  |  |
| rb87.hyperfine_constant.4d5_2.allegrini-leemoon15-b | 4.112 MHz | 0.0520000 | 2.66059 | -1.45141 | 27.9117 | info |  |  |
| rb87.hyperfine_constant.4d5_2.allegrini-leemoonsuh07-a | -16.747 MHz | 0.0100000 | -14.6919 | 2.05512 | 205.512 | fail |  |  |
| rb87.hyperfine_constant.4d5_2.allegrini-leemoonsuh07-b | 4.149 MHz | 0.0590000 | 2.66059 | -1.48841 | 25.2272 | fail |  |  |
| rb87.hyperfine_constant.4d5_2.allegrini-wa-a | -16.786 MHz | 0.0100000 | -14.6919 | 2.09412 | 209.412 | fail |  |  |
| rb87.hyperfine_constant.4d5_2.allegrini-wa-b | 3.82 MHz | 0.160000 | 2.66059 | -1.15941 | 7.24629 | fail |  |  |
| rb87.hyperfine_constant.4d5_2.allegrini-wang14b-a | -16.801 MHz | 0.00500000 | -14.6919 | 2.10912 | 421.825 | fail |  |  |
| rb87.hyperfine_constant.4d5_2.allegrini-wang14b-b | 3.645 MHz | 0.0300000 | 2.66059 | -0.984407 | 32.8136 | info |  |  |
| rb87.hyperfine_constant.5d2d3_2.safronova2011 | 14.43 MHz | 0.230000 | 13.0541 | -1.37585 | 5.98196 | fail |  |  |
| rb87.hyperfine_constant.5d2d5_2.safronova2011 | -7.44 MHz | 0.100000 | -6.69222 | 0.747779 | 7.47779 | fail |  |  |
| rb87.hyperfine_constant.5d3_2.allegrini-gabbanini99-a | 14.64 MHz | 0.300000 | 13.0541 | -1.58585 | 5.28617 | fail |  |  |
| rb87.hyperfine_constant.5d3_2.allegrini-gabbanini99-b | 0.8 MHz | 0.800000 | 0.810312 | 0.0103119 | 0.0128899 | pass |  |  |
| rb87.hyperfine_constant.5d3_2.allegrini-nez93-a | 14.4303 MHz | 0.000500000 | 13.0541 | -1.37615 | 2752.30 | fail |  |  |
| rb87.hyperfine_constant.5d3_2.allegrini-nez93-b | 0.932 MHz | 0.00170000 | 0.810312 | -0.121688 | 71.5812 | fail |  |  |
| rb87.hyperfine_constant.5d5_2.allegrini-gabbanini99-a | -7.51 MHz | 0.280000 | -6.69222 | 0.817779 | 2.92064 | pass |  |  |
| rb87.hyperfine_constant.5d5_2.allegrini-gabbanini99-b | 2.7 MHz | 2.40000 | 1.15004 | -1.54996 | 0.645818 | pass |  |  |
| rb87.hyperfine_constant.5d5_2.allegrini-grove95-a | -7.45 MHz | 0.210000 | -6.69222 | 0.757779 | 3.60847 | fail |  |  |
| rb87.hyperfine_constant.5d5_2.allegrini-grove95-b | 0.462 MHz | 1.08800 | 1.15004 | 0.688038 | 0.632387 | pass |  |  |
| rb87.hyperfine_constant.5d5_2.allegrini-nez93-a | -7.4605 MHz | 0.000300000 | -6.69222 | 0.768279 | 2560.93 | fail |  |  |
| rb87.hyperfine_constant.5d5_2.allegrini-nez93-b | 1.2713 MHz | 0.00200000 | 1.15004 | -0.121262 | 60.6312 | fail |  |  |
| rb87.hyperfine_constant.5p1_2.allegrini-banerjee04-a | 406.147 MHz | 0.0150000 | 403.581 | -2.56634 | 171.089 | info |  |  |
| rb87.hyperfine_constant.5p1_2.allegrini-barwood91-a | 408.328 MHz | 0.0150000 | 403.581 | -4.74734 | 316.489 | info |  |  |
| rb87.hyperfine_constant.5p1_2.allegrini-beacham71-a | 406.2 MHz | 0.800000 | 403.581 | -2.61934 | 3.27418 | fail |  |  |
| rb87.hyperfine_constant.5p1_2.allegrini-das06a-a | 406.119 MHz | 0.00700000 | 403.581 | -2.53834 | 362.620 | info |  |  |
| rb87.hyperfine_constant.5p1_2.allegrini-maric08-a | 408.33 MHz | 0.0560000 | 403.581 | -4.74934 | 84.8097 | info |  |  |
| rb87.hyperfine_constant.5p1_2.allegrini-neuzner15-a | 408.3 MHz | 0.100000 | 403.581 | -4.71934 | 47.1934 | info |  |  |
| rb87.hyperfine_constant.5p1_2.allegrini-wa-a | 406.48 MHz | 0.330000 | 403.581 | -2.89934 | 8.78588 | fail |  |  |
| rb87.hyperfine_constant.5p1_2.rupasinghe2022 | 407.75 MHz | 0.500000 | 403.581 | -4.16934 | 8.33868 | fail |  |  |
| rb87.hyperfine_constant.5p1_2.steck | 407.25 MHz | 0.630000 | 403.581 | -3.66934 | 5.82435 | fail |  |  |
| rb87.hyperfine_constant.5p2p3_2.safronova2011 | 84.845 MHz | 0.0550000 | 83.6585 | -1.18645 | 21.5719 | fail |  |  |
| rb87.hyperfine_constant.5p3_2.allegrini-barwood91-a | 84.676 MHz | 0.0280000 | 83.6585 | -1.01745 | 36.3377 | fail |  |  |
| rb87.hyperfine_constant.5p3_2.allegrini-barwood91-b | 12.475 MHz | 0.0280000 | 11.8832 | -0.591788 | 21.1353 | fail |  |  |
| rb87.hyperfine_constant.5p3_2.allegrini-chang17-a | 84.745 MHz | 0.00600000 | 83.6585 | -1.08645 | 181.076 | fail |  |  |
| rb87.hyperfine_constant.5p3_2.allegrini-chang17-b | 12.528 MHz | 0.0100000 | 11.8832 | -0.644788 | 64.4788 | fail |  |  |
| rb87.hyperfine_constant.5p3_2.allegrini-das08-a | 84.72 MHz | 0.00160000 | 83.6585 | -1.06145 | 663.409 | fail |  |  |
| rb87.hyperfine_constant.5p3_2.allegrini-das08-b | 12.497 MHz | 0.00350000 | 11.8832 | -0.613788 | 175.368 | fail |  |  |
| rb87.hyperfine_constant.5p3_2.allegrini-gerginov09-a | 84.7189 MHz | 0.00220000 | 83.6585 | -1.06035 | 481.979 | fail |  |  |
| rb87.hyperfine_constant.5p3_2.allegrini-gerginov09-b | 12.4942 MHz | 0.00430000 | 11.8832 | -0.610988 | 142.090 | fail |  |  |
| rb87.hyperfine_constant.5p3_2.allegrini-thibault81b-a | 84.29 MHz | 0.500000 | 83.6585 | -0.631455 | 1.26291 | pass |  |  |
| rb87.hyperfine_constant.5p3_2.allegrini-thibault81b-b | 12.2 MHz | 2.00000 | 11.8832 | -0.316788 | 0.158394 | pass |  |  |
| rb87.hyperfine_constant.5p3_2.allegrini-wa-a | 84.72 MHz | 0.00300000 | 83.6585 | -1.06145 | 353.818 | fail |  |  |
| rb87.hyperfine_constant.5p3_2.allegrini-wa-b | 12.497 MHz | 0.00200000 | 11.8832 | -0.613788 | 306.894 | fail |  |  |
| rb87.hyperfine_constant.5p3_2.allegrini-ye96-a | 84.7185 MHz | 0.00200000 | 83.6585 | -1.05995 | 529.977 | fail |  |  |
| rb87.hyperfine_constant.5p3_2.allegrini-ye96-b | 12.4965 MHz | 0.00370000 | 11.8832 | -0.613288 | 165.753 | fail |  |  |
| rb87.hyperfine_constant.5p3_2.steck-a | 84.7185 MHz | 0.00200000 | 83.6585 | -1.05995 | 529.977 | fail |  |  |
| rb87.hyperfine_constant.5p3_2.steck-b | 12.4965 MHz | 0.00370000 | 11.8832 | -0.613288 | 165.753 | fail |  |  |
| rb87.hyperfine_constant.5s1_2.allegrini-barwood91-a | 3417.33 MHz | 0.00700000 | 3449.42 | 32.0928 | 4584.69 | fail |  |  |
| rb87.hyperfine_constant.5s1_2.allegrini-cctf12-a | 3417.341305452156 MHz | 4.00000e-12 | 3449.42 | 32.0815 | 8.02039e12 | fail |  |  |
| rb87.hyperfine_constant.5s1_2.allegrini-duong93-a | 3417.3415 MHz | 0.000500000 | 3449.42 | 32.0813 | 64162.7 | fail |  |  |
| rb87.hyperfine_constant.5s1_2.allegrini-guena14-a | 3417.341305452156 MHz | 3.00000e-12 | 3449.42 | 32.0815 | 1.06938e13 | fail |  |  |
| rb87.hyperfine_constant.5s1_2.allegrini-ovch15-a | 3417.341305452154 MHz | 2.00000e-12 | 3449.42 | 32.0815 | 1.60408e13 | fail |  |  |
| rb87.hyperfine_constant.5s1_2.allegrini-shiner07-a | 3417.353 MHz | 0.0190000 | 3449.42 | 32.0698 | 1687.89 | fail |  |  |
| rb87.hyperfine_constant.5s1_2.allegrini-wa-a | 3417.3413054521548 MHz | 1.50000e-12 | 3449.42 | 32.0815 | 2.13877e13 | fail |  |  |
| rb87.hyperfine_constant.5s1_2.steck | 3.417341305452145 GHz | 4.50000e-14 | 3.44942 | 0.0320815 | 7.12923e11 | fail |  |  |
| rb87.hyperfine_constant.6d3_2.allegrini-st75-a | 7.84 MHz | 0.0500000 | 7.15690 | -0.683099 | 13.6620 | fail |  |  |
| rb87.hyperfine_constant.6d3_2.allegrini-st75-b | 0.53 MHz | 0.0600000 | 0.393071 | -0.136929 | 2.28216 | pass |  |  |
| rb87.hyperfine_constant.6d5_2.allegrini-brandenberger15-a | -3.61 MHz | 0.0600000 | -3.20269 | 0.407306 | 6.78844 | fail |  |  |
| rb87.hyperfine_constant.6d5_2.allegrini-brandenberger15-b | -0.2 MHz | 0.200000 | 0.550990 | 0.750990 | 3.75495 | fail |  |  |
| rb87.hyperfine_constant.6d5_2.allegrini-hogervorst75-a | -3.4 MHz | 0.500000 | -3.20269 | 0.197306 | 0.394613 | pass |  |  |
| rb87.hyperfine_constant.6p1_2.allegrini-feiertag73-a | 132.56 MHz | 0.0300000 | 131.364 | -1.19649 | 39.8830 | fail |  |  |
| rb87.hyperfine_constant.6p1_2.allegrini-glaser20-a | 133.24 MHz | 0.280000 | 131.364 | -1.87649 | 6.70175 | fail |  |  |
| rb87.hyperfine_constant.6p1_2.allegrini-nyakango20-a | 132.583 MHz | 0.141000 | 131.364 | -1.21949 | 8.64886 | fail |  |  |
| rb87.hyperfine_constant.6p1_2.allegrini-shiner07-a | 132.559 MHz | 0.0130000 | 131.364 | -1.19549 | 91.9607 | fail |  |  |
| rb87.hyperfine_constant.6p1_2.allegrini-wa-a | 132.569 MHz | 0.00900000 | 131.364 | -1.20549 | 133.943 | fail |  |  |
| rb87.hyperfine_constant.6p1_2.glaser2019-a | 132.83 MHz | 0.500000 | 131.364 | -1.46649 | 2.93298 | pass |  |  |
| rb87.hyperfine_constant.6p3_2.allegrini-aiv77-a | 27.7 MHz | 0.0170000 | 27.3496 | -0.350387 | 20.6110 | fail |  |  |
| rb87.hyperfine_constant.6p3_2.allegrini-aiv77-b | 3.953 MHz | 0.0240000 | 3.79051 | -0.162490 | 6.77044 | fail |  |  |
| rb87.hyperfine_constant.6p3_2.allegrini-glaser20-a | 27.71 MHz | 0.0150000 | 27.3496 | -0.360387 | 24.0258 | fail |  |  |
| rb87.hyperfine_constant.6p3_2.allegrini-glaser20-b | 4.03 MHz | 0.0420000 | 3.79051 | -0.239490 | 5.70215 | fail |  |  |
| rb87.hyperfine_constant.6p3_2.allegrini-wa-a | 27.706 MHz | 0.0110000 | 27.3496 | -0.356387 | 32.3988 | fail |  |  |
| rb87.hyperfine_constant.6p3_2.allegrini-wa-b | 3.972 MHz | 0.0330000 | 3.79051 | -0.181490 | 5.49971 | fail |  |  |
| rb87.hyperfine_constant.6p3_2.glaser2019-a | 27.716 MHz | 0.108000 | 27.3496 | -0.366387 | 3.39247 | fail |  |  |
| rb87.hyperfine_constant.6p3_2.glaser2019-b | 3.983 MHz | 0.108000 | 3.79051 | -0.192490 | 1.78232 | pass |  |  |
| rb87.hyperfine_constant.6s1_2.allegrini-mclaughlin22-a | 807.341 MHz | 0.0150000 | 815.094 | 7.75264 | 516.842 | fail |  |  |
| rb87.hyperfine_constant.6s1_2.allegrini-orson21-a | 797 MHz | 30.0000 | 815.094 | 18.0936 | 0.603121 | pass |  |  |
| rb87.hyperfine_constant.6s1_2.allegrini-wa-a | 807.35 MHz | 0.0400000 | 815.094 | 7.74364 | 193.591 | fail |  |  |
| rb87.hyperfine_constant.6s1_2.perezgalvan2008 | 807.66 MHz | 0.0800000 | 815.094 | 7.43364 | 92.9205 | fail |  |  |
| rb87.hyperfine_constant.7d3_2.allegrini-otto02-a | 4.69 MHz | 0.230000 | 4.04405 | -0.645953 | 2.80849 | pass |  |  |
| rb87.hyperfine_constant.7d3_2.allegrini-st75-a | 4.53 MHz | 0.0300000 | 4.04405 | -0.485953 | 16.1984 | fail |  |  |
| rb87.hyperfine_constant.7d3_2.allegrini-st75-b | 0.26 MHz | 0.0400000 | 0.222107 | -0.0378933 | 0.947333 | pass |  |  |
| rb87.hyperfine_constant.7d5_2.allegrini-hogervorst75-a | -2 MHz | 0.300000 | -1.80955 | 0.190448 | 0.634826 | pass |  |  |
| rb87.hyperfine_constant.7d5_2.allegrini-otto02-a | -1.85 MHz | 0.800000 | -1.80955 | 0.0404479 | 0.0505599 | pass |  |  |
| rb87.hyperfine_constant.7d5_2.allegrini-wa-a | -1.98 MHz | 0.280000 | -1.80955 | 0.170448 | 0.608742 | pass |  |  |
| rb87.hyperfine_constant.7p1_2.allegrini-feiertag73-a | 59.92 MHz | 0.0900000 | 59.3169 | -0.603061 | 6.70068 | info |  |  |
| rb87.hyperfine_constant.7p2p1_2.safronova2011 | 59.32 MHz | 0.0300000 | 59.3169 | -0.00306129 | 0.102043 | info |  |  |
| rb87.hyperfine_constant.7p3_2.allegrini-aiv77-a | 12.57 MHz | 0.0100000 | 12.3835 | -0.186460 | 18.6460 | fail |  |  |
| rb87.hyperfine_constant.7p3_2.allegrini-aiv77-b | 1.762 MHz | 0.0160000 | 1.69840 | -0.0635960 | 3.97475 | fail |  |  |
| rb87.hyperfine_constant.7s1_2.allegrini-barmes13-a | 319.7518 MHz | 0.00510000 | 320.709 | 0.957340 | 187.714 | fail |  |  |
| rb87.hyperfine_constant.7s1_2.allegrini-chui05-a | 319.759 MHz | 0.0280000 | 320.709 | 0.950140 | 33.9336 | fail |  |  |
| rb87.hyperfine_constant.7s1_2.allegrini-krishna05-a | 319.174 MHz | 0.0450000 | 320.709 | 1.53514 | 34.1142 | info |  |  |
| rb87.hyperfine_constant.7s1_2.allegrini-marian05-a | 319.702 MHz | 0.0650000 | 320.709 | 1.00714 | 15.4945 | fail |  |  |
| rb87.hyperfine_constant.7s1_2.allegrini-morgenweg14-a | 319.762 MHz | 0.00600000 | 320.709 | 0.947140 | 157.857 | fail |  |  |
| rb87.hyperfine_constant.7s1_2.allegrini-snadden96-a | 319.7 MHz | 0.100000 | 320.709 | 1.00914 | 10.0914 | fail |  |  |
| rb87.hyperfine_constant.7s1_2.allegrini-wa-a | 319.75 MHz | 0.00200000 | 320.709 | 0.959140 | 479.570 | fail |  |  |
| rb87.hyperfine_constant.7s1_2.morzynski2013 | 319747.9 kHz | 2.30000 | 320709 | 961.240 | 417.930 | fail |  |  |
| rb87.hyperfine_constant.8d3_2.allegrini-bhs76b-a | 2.84 MHz | 0.0150000 | 2.49677 | -0.343227 | 22.8818 | fail |  |  |
| rb87.hyperfine_constant.8d3_2.allegrini-bhs76b-b | 0.17 MHz | 0.0200000 | 0.137128 | -0.0328725 | 1.64362 | pass |  |  |
| rb87.hyperfine_constant.8d5_2.allegrini-hogervorst75-a | -1.2 MHz | 0.150000 | -1.11721 | 0.0827906 | 0.551937 | pass |  |  |
| rb87.hyperfine_constant.8d5_2.allegrini-otto02-a | -1 MHz | 0.130000 | -1.11721 | -0.117209 | 0.901611 | pass |  |  |
| rb87.hyperfine_constant.8d5_2.allegrini-wa-a | -1.09 MHz | 0.100000 | -1.11721 | -0.0272094 | 0.272094 | pass |  |  |
| rb87.hyperfine_constant.8p1_2.allegrini-tfg75-a | 32.12 MHz | 0.110000 | 31.6054 | -0.514645 | 4.67859 | fail |  |  |
| rb87.hyperfine_constant.8p3_2.allegrini-aiv77-a | 6.739 MHz | 0.0150000 | 6.60913 | -0.129867 | 8.65781 | fail |  |  |
| rb87.hyperfine_constant.8p3_2.allegrini-aiv77-b | 0.935 MHz | 0.0220000 | 0.906443 | -0.0285567 | 1.29803 | pass |  |  |
| rb87.hyperfine_constant.8s1_2.allegrini-otto02-a | 159.3 MHz | 3.00000 | 159.675 | 0.375480 | 0.125160 | pass |  |  |
| rb87.hyperfine_constant.8s1_2.allegrini-tg75-a | 159.2 MHz | 1.50000 | 159.675 | 0.475480 | 0.316986 | pass |  |  |
| rb87.hyperfine_constant.8s1_2.allegrini-wa-a | 159.2 MHz | 1.30000 | 159.675 | 0.475480 | 0.365754 | pass |  |  |
| rb87.hyperfine_constant.9d3_2.allegrini-bhs76b-a | 1.9 MHz | 0.0100000 | 1.64604 | -0.253957 | 25.3957 | fail |  |  |
| rb87.hyperfine_constant.9d3_2.allegrini-bhs76b-b | 0.11 MHz | 0.0300000 | 0.0904038 | -0.0195962 | 0.653206 | pass |  |  |
| rb87.hyperfine_constant.9d3_2.allegrini-otto02-a | 2.01 MHz | 0.170000 | 1.64604 | -0.363957 | 2.14092 | pass |  |  |
| rb87.hyperfine_constant.9d5_2.allegrini-bhs76b-a | -0.8 MHz | 0.150000 | -0.736560 | 0.0634397 | 0.422932 | pass |  |  |
| rb87.hyperfine_constant.9d5_2.allegrini-gkm90-a | -0.74 MHz | 0.0120000 | -0.736560 | 0.00343975 | 0.286646 | pass |  |  |
| rb87.hyperfine_constant.9d5_2.allegrini-gkm90-b | 0.16 MHz | 0.0150000 | 0.126717 | -0.0332825 | 2.21884 | pass |  |  |
| rb87.hyperfine_constant.9p3_2.allegrini-bhs76b-a | 4.05 MHz | 0.0300000 | 3.94033 | -0.109673 | 3.65578 | fail |  |  |
| rb87.hyperfine_constant.9p3_2.allegrini-bhs76b-b | 0.55 MHz | 0.0300000 | 0.540416 | -0.00958375 | 0.319458 | pass |  |  |
| rb87.hyperfine_constant.9s1_2.allegrini-otto02-a | 91.6 MHz | 4.70000 | 90.8688 | -0.731173 | 0.155569 | pass |  |  |
| rb87.hyperfine_constant.9s1_2.allegrini-sw79-a | 106 MHz | 3.00000 | 90.8688 | -15.1312 | 5.04372 | fail |  |  |
| rb87.hyperfine_constant.9s1_2.allegrini-tg75-a | 90.9 MHz | 0.800000 | 90.8688 | -0.0311727 | 0.0389659 | pass |  |  |

## hyperfine_splitting

N = 17, median r = 5.94275, within 1: 3 (17.6%), within 3: 6 (35.3%), within 10: 10 (58.8%).

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| hyperfine_splitting | rel 0.0116311 | 0 | 0 | 7 | 10 | 0 | — |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| rb85.hyperfine_splitting.42p1_2.cardman2022 | 72.7 kHz | 0.600000 | 69.4864 | -3.21359 | 5.35598 | info |  |  |
| rb85.hyperfine_splitting.43p1_2.cardman2022 | 65.3 kHz | 0.600000 | 64.4464 | -0.853593 | 1.42265 | info |  |  |
| rb85.hyperfine_splitting.43s1_2.ramos2019 | 241.2 kHz | 0.600000 | 255.454 | 14.2540 | 23.7567 | info |  |  |
| rb85.hyperfine_splitting.44p1_2.cardman2022 | 60.1 kHz | 0.500000 | 59.8823 | -0.217725 | 0.435450 | info |  |  |
| rb85.hyperfine_splitting.44s1_2.ramos2019 | 223 kHz | 1.00000 | 237.157 | 14.1571 | 14.1571 | info |  |  |
| rb85.hyperfine_splitting.45s1_2.ramos2019 | 211 kHz | 2.00000 | 220.567 | 9.56669 | 4.78335 | info |  |  |
| rb85.hyperfine_splitting.46p1_2.cardman2022 | 54 kHz | 1.00000 | 51.9696 | -2.03042 | 2.03042 | info |  |  |
| rb85.hyperfine_splitting.46s1_2.ramos2019 | 196 kHz | 0.400000 | 205.488 | 9.48832 | 23.7208 | info |  |  |
| rb85.hyperfine_splitting.5p1_2.rupasinghe2022 | 362.37 MHz | 0.860000 | 357.259 | -5.11077 | 5.94275 | fail |  |  |
| rb85.hyperfine_splitting.5p1_2f2-f3.datar2017 | 361.53 MHz | 0.0780000 | 357.259 | -4.27077 | 54.7535 | fail |  |  |
| rb85.hyperfine_splitting.6p1_2f2-f3.glaser2019 | 118.4 MHz | 0.460000 | 116.286 | -2.11392 | 4.59547 | fail |  |  |
| rb85.hyperfine_splitting.6s1_2.perezgalvan2008 | 717.54 MHz | 0.100000 | 721.532 | 3.99196 | 39.9196 | fail |  |  |
| rb85.hyperfine_splitting.7s1_2.gomez2004 | 282.6 MHz | 1.60000 | 283.896 | 1.29593 | 0.809954 | pass |  |  |
| rb87.hyperfine_splitting.20s1_2.tauschinsky2013 | 7782 kHz | 57.1000 | 7620.87 | -161.132 | 2.82193 | pass |  |  |
| rb87.hyperfine_splitting.21s1_2.tauschinsky2013 | 6497 kHz | 40.1000 | 6411.48 | -85.5232 | 2.13275 | pass |  |  |
| rb87.hyperfine_splitting.22s1_2.tauschinsky2013 | 5442 kHz | 61.2000 | 5445.04 | 3.04178 | 0.0497023 | pass |  |  |
| rb87.hyperfine_splitting.23s1_2.tauschinsky2013 | 4780 kHz | 106.000 | 4663.49 | -116.511 | 1.09916 | pass |  |  |
| rb87.hyperfine_splitting.24s1_2.tauschinsky2013 | 4229 kHz | 281.000 | 4024.64 | -204.363 | 0.727271 | pass |  |  |
| rb87.hyperfine_splitting.5p1_2.datar2017 | 816.68 MHz | 0.0380000 | 807.161 | -9.51868 | 250.492 | fail |  |  |
| rb87.hyperfine_splitting.5p1_2.rupasinghe2022 | 815.49 MHz | 1.00000 | 807.161 | -8.32868 | 8.32868 | fail |  |  |
| rb87.hyperfine_splitting.5p1_2f2-f1.banerjee2004 | 812.29 MHz | 0.0300000 | 807.161 | -5.12868 | 170.956 | fail |  |  |
| rb87.hyperfine_splitting.5p1_2f2-f1.barwood1991 | 816.66 MHz | 0.0300000 | 807.161 | -9.49868 | 316.623 | fail |  |  |
| rb87.hyperfine_splitting.5p1_2f2-f1.neuzner2015 | 816.6 MHz | 0.200000 | 807.161 | -9.43868 | 47.1934 | info |  |  |
| rb87.hyperfine_splitting.6p1_2f1-f2.glaser2019 | 265.15 MHz | 0.460000 | 262.727 | -2.42298 | 5.26734 | fail |  |  |
| rb87.hyperfine_splitting.6s1_2.perezgalvan2008 | 1615.32 MHz | 0.160000 | 1630.19 | 14.8673 | 92.9205 | fail |  |  |
| rb87.hyperfine_splitting.7s1_2.marian2005 | 639404 kHz | 130.000 | 641418 | 2014.28 | 15.4945 | fail |  |  |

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

N = 5, median r = 283.998, within 1: 0, within 3: 0, within 10: 0.

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| isotope_shift | abs 10.8262 MHz | — | — | — | — | — | 0 |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| rb.isotope_shift.5s1_2-5p1_2.banerjee2002 | 77.586 MHz | 0.0700000 | 66.6375 | -10.9485 | 156.407 | fail |  |  |
| rb.isotope_shift.5s1_2-5p3_2.banerjee2002 | 77.94 MHz | 0.0500000 | 67.2688 | -10.6712 | 213.424 | fail |  |  |
| rb.isotope_shift.7s1_2.barmes2013 | 131533.2 kHz | 14.7900 | 127333 | -4200.33 | 283.998 | fail |  |  |
| rb87.isotope_shift.5s1_2-5p1_2.steck | 77.583 MHz | 0.0120000 | 66.6375 | -10.9455 | 912.122 | fail |  |  |
| rb87.isotope_shift.5s1_2-5p3_2.steck | 78.095 MHz | 0.0120000 | 67.2688 | -10.8262 | 902.183 | fail |  |  |

## lande_g_factor

N = 2, median r = 85.2156, within 1: 1, within 3: 1, within 10: 1.

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| g_factor | rel 3.39780e-6 | 0 | 2 | 0 | 0 | 0 | — |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| rb.g_factor.5p3_2.steck-gj | 1.3341 | 0.000200000 | 1.33409 | -6.11415e-6 | 0.0305708 | pass |  |  |
| rb.g_factor.5s1_2.steck-gj | 2.00233107 | 2.60000e-8 | 2.00233 | -4.43042e-6 | 170.401 | fail |  |  |

## radiative_lifetime

N = 31, median r = 1.09967, within 1: 15 (48.4%), within 3: 24 (77.4%), within 10: 31 (100.0%).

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
| rb.lifetime.5p3_2.boesten1997 | 26.23 ns | 0.0600000 | 26.1758 | -0.0541811 | 0.903018 | pass |  |  |
| rb.lifetime.5p3_2.gomez2005-avg | 26.23 ns | 0.0900000 | 26.1758 | -0.0541811 | 0.602012 | pass |  |  |
| rb.lifetime.5p3_2.gutterres2002 | 26.25 ns | 0.0800000 | 26.1758 | -0.0741811 | 0.927263 | pass |  |  |
| rb.lifetime.5p3_2.simsarian1998 | 26.2 ns | 0.0900000 | 26.1758 | -0.0241811 | 0.268679 | pass |  |  |
| rb.lifetime.5p3_2.steck | 26.2348 ns | 0.00770000 | 26.1758 | -0.0589811 | 7.65988 | fail |  |  |
| rb.lifetime.5p3_2.volz1996 | 26.24 ns | 0.0400000 | 26.1758 | -0.0641811 | 1.60453 | pass |  |  |
| rb.lifetime.6d3_2.safronova2011 | 256 ns | 4.00000 | 261.634 | 5.63374 | 1.40843 | pass |  |  |
| rb.lifetime.6d3_2.vws1992 | 298 ns | 8.00000 | 261.634 | -36.3663 | 4.54578 | fail |  |  |
| rb.lifetime.6d5_2.safronova2011 | 249 ns | 5.00000 | 250.524 | 1.52428 | 0.304857 | pass |  |  |
| rb.lifetime.6p1_2.safronova2011 | 125 ns | 4.00000 | 123.271 | -1.72902 | 0.432255 | pass |  |  |
| rb.lifetime.6p3_2.safronova2011 | 112 ns | 3.00000 | 113.258 | 1.25762 | 0.419206 | pass |  |  |
| rb.lifetime.7d3_2.safronova2011 | 345 ns | 9.00000 | 338.780 | -6.22040 | 0.691155 | pass |  |  |
| rb.lifetime.7d5_2.safronova2011 | 325 ns | 22.0000 | 325.597 | 0.597407 | 0.0271549 | pass |  |  |
| rb.lifetime.7p1_2.safronova2011 | 272 ns | 15.0000 | 274.042 | 2.04184 | 0.136122 | pass |  |  |
| rb.lifetime.7p3_2.safronova2011 | 246 ns | 10.0000 | 252.650 | 6.65046 | 0.665046 | pass |  |  |
| rb.lifetime.8d3_2.safronova2011 | 515 ns | 30.0000 | 464.516 | -50.4844 | 1.68281 | pass |  |  |
| rb.lifetime.8d3_2.safronova2011-vws | 586 ns | 15.0000 | 464.516 | -121.484 | 8.09896 | fail |  |  |
| rb.lifetime.8d5_2.safronova2011 | 421 ns | 25.0000 | 448.492 | 27.4917 | 1.09967 | pass |  |  |
| rb.lifetime.8p3_2.safronova2011 | 400 ns | 80.0000 | 460.404 | 60.4036 | 0.755045 | pass |  |  |
| rb.lifetime.8s1_2.safronova2011 | 161 ns | 3.00000 | 159.727 | -1.27342 | 0.424473 | pass |  |  |
| rb.lifetime.9p3_2.safronova2011 | 665 ns | 40.0000 | 776.840 | 111.840 | 2.79599 | pass |  |  |
| rb.lifetime.9s1_2.safronova2011 | 253 ns | 14.0000 | 270.230 | 17.2296 | 1.23069 | pass |  |  |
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

N = 9, median r = 0.835412, within 1: 5, within 3: 9, within 10: 9.

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| polarizability | rel 0.00134334 | 0 | 0 | 8 | 1 | 0 | — |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| rb.polarizability.10s1_2.walls2001 | 1095310 a0^3 | 640.000 | 1.09384e6 | -1471.38 | 2.29902 | pass |  |  |
| rb.polarizability.5p1_2.gregoire2015 | 120.33 4 pi eps0 x Angstrom^3 | 0.0800000 | 120.198 | -0.131904 | 1.64881 | pass |  |  |
| rb.polarizability.5s1_2.hallzorn1974 | 329 a0^3 | 23.0000 | 319.232 | -9.76848 | 0.424716 | pass |  |  |
| rb.polarizability.5s1_2.molof1974 | 319 a0^3 | 6.00000 | 319.232 | 0.231523 | 0.0385872 | pass |  |  |
| rb.polarizability.5s1_2.steck | 0.0794 h Hz/(V/cm)^2 | 0.00160000 | 0.0794350 | 3.49695e-5 | 0.0218560 | pass |  |  |
| rb.polarizability.5s2s1_2.gregoire2015 | 47.39 4 pi eps0 x Angstrom^3 | 0.0800000 | 47.3052 | -0.0847689 | 1.05961 | pass |  |  |
| rb.polarizability.5s2s1_2.gregoire2015-au | 320.1 a.u. | 0.600000 | 319.232 | -0.868477 | 1.44746 | pass |  |  |
| rb.polarizability.9s1_2.walls2001 | 417040 a0^3 | 360.000 | 416739 | -300.748 | 0.835412 | pass |  |  |
| rb.polarizability.groundstate.holmgren2010 | 47.24 x10^-24 cm^3 | 0.436800 | 47.3052 | 0.0652311 | 0.149339 | pass |  |  |

## stark_polarizability

N = 6, median r = 1.75094, within 1: 2, within 3: 5, within 10: 6.

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| stark_polarizability | rel 0.00185796 | 0 | 0 | 4 | 2 | 0 | — |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| rb.stark_polarizability.10s1_2.alpha0.fredriksson1977 | 280 MHz/(kV/cm)^2 | 25.0000 | 272.049 | -7.95140 | 0.318056 | pass |  |  |
| rb.stark_polarizability.10s1_2.alpha0.walls2001 | 272.54 MHz/(kV/cm)^2 | 0.160000 | 272.049 | -0.491396 | 3.07123 | fail |  |  |
| rb.stark_polarizability.9s1_2.alpha0.fredriksson1977 | 102 MHz/(kV/cm)^2 | 9.00000 | 103.641 | 1.64062 | 0.182291 | pass |  |  |
| rb.stark_polarizability.9s1_2.alpha0.walls2001 | 103.77 MHz/(kV/cm)^2 | 0.0900000 | 103.641 | -0.129381 | 1.43756 | pass |  |  |
| rb85.stark_polarizability.10s1_2.alpha0.walls2001 | 272.57 MHz/(kV/cm)^2 | 0.220000 | 272.049 | -0.521396 | 2.36998 | pass |  |  |
| rb87.stark_polarizability.10s1_2.alpha0.walls2001 | 272.5 MHz/(kV/cm)^2 | 0.230000 | 272.025 | -0.474794 | 2.06432 | pass |  |  |

## tensor_polarizability

N = 1, median r = 0.880994, within 1: 1, within 3: 1, within 10: 1.

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| polarizability | rel 0.0173595 | 0 | 0 | 0 | 1 | 0 | — |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| rb.polarizability.5p3_2.steck-tensor | -0.0406 h Hz/(V/cm)^2 | 0.000800000 | -0.0413048 | -0.000704795 | 0.880994 | pass |  |  |

## transition_frequency

N = 45, median r = 451.110, within 1: 2 (4.4%), within 3: 12 (26.7%), within 10: 17 (37.8%).

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| transition_frequency | rel 6.72187e-8 | 45 | 0 | 0 | 0 | 0 | — |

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
| rb85.transition_frequency.5s1_2-5p3_2.steck | 384.230406373 THz | 1.40000e-8 | 384.230 | 8.94170e-9 | 0.638693 | pass | -3797.65 | n/a |
| rb85.transition_frequency.5s1_2-60f7_2.johnson2010 | 1009110376 MHz | 8.00000 | 1.00911e9 | 22.9140 | 2.86425 | pass | -2.32 | n/a |
| rb85.transition_frequency.5s1_2-65f7_2.johnson2010 | 1009245673 MHz | 8.00000 | 1.00925e9 | 16.6055 | 2.07568 | pass | -3.11 | n/a |
| rb85.transition_frequency.5s1_2-70f7_2.johnson2010 | 1009353011 MHz | 8.00000 | 1.00935e9 | 21.3136 | 2.66419 | pass | -2.52 | n/a |
| rb85.transition_frequency.5s1_2-80f7_2.johnson2010 | 1009510477 MHz | 8.00000 | 1.00951e9 | 17.4423 | 2.18028 | pass | -3.00 | n/a |
| rb85.transition_frequency.5s1_2-90f7_2.johnson2010 | 1009618416 MHz | 8.00000 | 1.00962e9 | 25.4554 | 3.18193 | fail | -2.00 | n/a |
| rb85.transition_frequency.5s1_2f2-6p1_2f2.glaser2019 | 710.96227673 THz | 4.50000e-7 | 710.962 | -0.000331254 | 736.119 | fail |  |  |
| rb85.transition_frequency.5s1_2f2-6p1_2f3.glaser2019 | 710.9623952 THz | 4.50000e-7 | 710.962 | -0.000333438 | 740.973 | fail |  |  |
| rb85.transition_frequency.5s1_2f2-6p3_2f1.glaser2019 | 713.285854135 THz | 1.80000e-8 | 713.286 | -0.000186366 | 10353.7 | fail |  |  |
| rb85.transition_frequency.5s1_2f2-6p3_2f2.glaser2019 | 713.285864366 THz | 1.80000e-8 | 713.286 | -0.000186726 | 10373.7 | fail |  |  |
| rb85.transition_frequency.5s1_2f2-6p3_2f3.glaser2019 | 713.285885399 THz | 1.80000e-8 | 713.286 | -0.000187075 | 10393.0 | fail |  |  |
| rb85.transition_frequency.5s1_2f3-5p1_2f3.banerjee2002 | 377106271.606 MHz | 0.0327000 | 3.77106e8 | 76.2987 | 2333.29 | fail |  |  |
| rb85.transition_frequency.5s1_2f3-6p1_2f2.glaser2019 | 710.9592422 THz | 4.50000e-7 | 710.959 | -0.000332456 | 738.791 | fail |  |  |
| rb85.transition_frequency.5s1_2f3-6p1_2f3.glaser2019 | 710.95936053 THz | 4.50000e-7 | 710.959 | -0.000334500 | 743.333 | fail |  |  |
| rb85.transition_frequency.5s1_2f3-6p3_2f2.glaser2019 | 713.282822529 THz | 1.60000e-8 | 713.283 | -0.000180621 | 11288.8 | fail |  |  |
| rb85.transition_frequency.5s1_2f3-6p3_2f3.glaser2019 | 713.282843436 THz | 1.60000e-8 | 713.283 | -0.000180844 | 11302.8 | fail |  |  |
| rb85.transition_frequency.5s1_2f3-6p3_2f4.glaser2019 | 713.282882547 THz | 1.60000e-8 | 713.283 | -0.000181405 | 11337.8 | fail |  |  |
| rb87.transition_frequency.5s1_2-5p1_2.steck | 377.10746338 THz | 1.10000e-8 | 377.107 | 1.05467e-7 | 9.58790 | fail | -2739.74 | n/a |
| rb87.transition_frequency.5s1_2f1-6p1_2f1.glaser2019 | 710.9648073 THz | 4.50000e-7 | 710.964 | -0.000456163 | 1013.69 | fail |  |  |
| rb87.transition_frequency.5s1_2f1-6p1_2f2.glaser2019 | 710.96507276 THz | 4.50000e-7 | 710.965 | -0.000458896 | 1019.77 | fail |  |  |
| rb87.transition_frequency.5s1_2f1-6p3_2f0.glaser2019 | 713.288419955 THz | 2.00000e-8 | 713.288 | -0.000311094 | 15554.7 | fail |  |  |
| rb87.transition_frequency.5s1_2f1-6p3_2f1.glaser2019 | 713.288442281 THz | 2.00000e-8 | 713.288 | -0.000309861 | 15493.1 | fail |  |  |
| rb87.transition_frequency.5s1_2f1-6p3_2f2.glaser2019 | 713.28849397 THz | 2.00000e-8 | 713.288 | -0.000310641 | 15532.1 | fail |  |  |
| rb87.transition_frequency.5s1_2f1-7s1_2f1.marian2005 | 788800964199 kHz | 122.000 | 7.88801e11 | -55035.4 | 451.110 | fail |  |  |
| rb87.transition_frequency.5s1_2f2-5p1_2f2.banerjee2002 | 377105205.093 MHz | 0.0350000 | 3.77105e8 | -1.92802 | 55.0862 | fail |  |  |
| rb87.transition_frequency.5s1_2f2-5p1_2f2.marian2005-1ph | 377105206563 kHz | 184.000 | 3.77105e11 | -3398.02 | 18.4675 | fail |  |  |
| rb87.transition_frequency.5s1_2f2-5p1_2f2.marian2005-2ph | 377105206939 kHz | 179.000 | 3.77105e11 | -3774.02 | 21.0839 | fail |  |  |
| rb87.transition_frequency.5s1_2f2-5p3_2f3.marian2005-1ph | 384228115271 kHz | 87.0000 | 3.84228e11 | -2605.95 | 29.9534 | fail |  |  |
| rb87.transition_frequency.5s1_2f2-5p3_2f3.marian2005-2ph | 384228115309 kHz | 63.0000 | 3.84228e11 | -2643.95 | 41.9674 | fail |  |  |
| rb87.transition_frequency.5s1_2f2-6p1_2f1.glaser2019 | 710.95797053 THz | 4.50000e-7 | 710.958 | -0.000454075 | 1009.06 | fail |  |  |
| rb87.transition_frequency.5s1_2f2-6p1_2f2.glaser2019 | 710.95823892 THz | 4.50000e-7 | 710.958 | -0.000459738 | 1021.64 | fail |  |  |
| rb87.transition_frequency.5s1_2f2-6p3_2f1.glaser2019 | 713.281601641 THz | 1.60000e-8 | 713.281 | -0.000303904 | 18994.0 | fail |  |  |
| rb87.transition_frequency.5s1_2f2-6p3_2f2.glaser2019 | 713.281653455 THz | 1.60000e-8 | 713.281 | -0.000304809 | 19050.6 | fail |  |  |
| rb87.transition_frequency.5s1_2f2-6p3_2f3.glaser2019 | 713.281740464 THz | 1.60000e-8 | 713.281 | -0.000305979 | 19123.7 | fail |  |  |
| rb87.transition_frequency.5s1_2f2-7s1_2f2.marian2005 | 788794768921 kHz | 44.0000 | 7.88795e11 | -53021.7 | 1205.04 | fail |  |  |

## tuneout_wavelength

N = 1, median r = 27.6167, within 1: 0, within 3: 0, within 10: 0.

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| tuneout_wavelength | rel 1.11860e-6 | 0 | 1 | 0 | 0 | 0 | — |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| rb87.tuneout_wavelength.5s1_2f2.leonard2015 | 790.032388 nm | 3.20000e-5 | 790.032 | -0.000883733 | 27.6167 | fail |  |  |
| rb87.tuneout_wavelength.5s1_2f2.leonard2015-theory | 790.0312 nm | 0.000700000 | 790.032 | 0.000304267 | 0.434667 | info |  |  |

## Coverage

| Quantity | Measured or derived | Mapped | Skipped | Not available | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| forster_defect | 6 | 6 | 0 |  | abs 3.13171 MHz | — | — | — | — | — | 0 |
| g_factor | 4 | 2 | 0 |  | rel 3.39780e-6 | 0 | 2 | 0 | 0 | 0 | — |
| hyperfine_constant | 272 | 268 | 0 |  | rel 0.0466386 | 0 | 0 | 57 | 101 | 88 | — |
| hyperfine_splitting | 32 | 26 | 0 |  | rel 0.0116311 | 0 | 0 | 7 | 10 | 0 | — |
| ionization_energy | 11 | 3 | 0 |  | rel 2.21989e-8 | 3 | 0 | 0 | 0 | 0 | — |
| isotope_shift | 9 | 5 | 0 | 2 rows | abs 10.8262 MHz | — | — | — | — | — | 0 |
| lifetime | 97 | 78 | 0 |  | rel 0.0368449 | 0 | 0 | 22 | 45 | 11 | — |
| polarizability | 22 | 10 | 0 |  | rel 0.00136209 | 0 | 0 | 8 | 2 | 0 | — |
| quantum_defect | 61 | 12 | 0 |  | rel n/a | 0 | 0 | 0 | 0 | 0 | — |
| reduced_e1 | 11 | 2 | 0 |  | rel 0.00156774 | 0 | 0 | 2 | 0 | 0 | — |
| stark_polarizability | 20 | 6 | 0 |  | rel 0.00185796 | 0 | 0 | 4 | 2 | 0 | — |
| transition_frequency | 191 | 46 | 0 |  | rel 6.72187e-8 | 45 | 0 | 0 | 0 | 0 | — |
| tuneout_wavelength | 5 | 1 | 0 | 3 rows | rel 1.11860e-6 | 0 | 1 | 0 | 0 | 0 | — |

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
