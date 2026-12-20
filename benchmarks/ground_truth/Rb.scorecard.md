421 judged: 196 pass, 225 fail, 0 no answer. 45 shown for information. 235 not yet mapped.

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

N = 47, median r = 1.06441, within 1: 21 (44.7%), within 3: 44 (93.6%), within 10: 47 (100.0%).

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| lifetime | rel 0.0451792 | 0 | 0 | 8 | 33 | 6 | — |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| rb.lifetime.30s1_2.nascimento2006 | 14.5 µs | 1.20000 | 15.4379 | 0.937886 | 0.781572 | pass |  |  |
| rb.lifetime.38d5_2.nascimento2006 | 30 µs | 2.00000 | 32.1639 | 2.16394 | 1.08197 | pass |  |  |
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
| rb85.lifetime.34d5_2.branden2010 | 24.1 µs | 0.600000 | 24.0158 | -0.0842265 | 0.140378 | pass | 1.50[^2] | 0.12[^1] |
| rb85.lifetime.34p3_2.branden2010 | 33.2 µs | 1.40000 | 34.6180 | 1.41802 | 1.01287 | pass | 0.80[^2] | 1.18[^1] |
| rb85.lifetime.34s1_2.branden2010 | 23.8 µs | 1.70000 | 21.9905 | -1.80950 | 1.06441 | pass | -1.03[^2] | -0.93[^1] |
| rb85.lifetime.35d5_2.branden2010 | 25.4 µs | 1.80000 | 25.9254 | 0.525428 | 0.291905 | pass | 0.88[^2] | 0.39[^1] |
| rb85.lifetime.35p3_2.branden2010 | 33.7 µs | 1.50000 | 37.1906 | 3.49060 | 2.32707 | pass | 2.13[^2] | 2.51[^1] |
| rb85.lifetime.35s1_2.branden2010 | 24.4 µs | 1.00000 | 23.8376 | -0.562350 | 0.562350 | pass | -0.50[^2] | -0.31[^1] |
| rb85.lifetime.36d5_2.branden2010 | 28.6 µs | 1.60000 | 27.9196 | -0.680448 | 0.425280 | pass | 0.29[^2] | -0.29[^1] |
| rb85.lifetime.36p3_2.branden2010 | 39.8 µs | 1.30000 | 39.8604 | 0.0603590 | 0.0464300 | pass | -0.18[^2] | 0.28[^1] |
| rb85.lifetime.36s1_2.branden2010 | 25.7 µs | 1.40000 | 25.7699 | 0.0698643 | 0.0499031 | pass | 0.10[^2] | 0.24[^1] |
| rb85.lifetime.37d5_2.branden2010 | 31.5 µs | 0.800000 | 29.9988 | -1.50117 | 1.87646 | pass | -0.35[^2] | -1.58[^1] |
| rb85.lifetime.37p3_2.branden2010 | 43.5 µs | 1.90000 | 42.6274 | -0.872552 | 0.459238 | pass | -0.61[^2] | -0.28[^1] |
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
| rb85.lifetime.43d5_2.branden2010 | 38.9 µs | 3.00000 | 44.2980 | 5.39795 | 1.79932 | pass | 2.39[^2] | 1.95[^1] |
| rb85.lifetime.43p3_2.branden2010 | 60.2 µs | 2.80000 | 61.2814 | 1.08138 | 0.386206 | pass | 0.30[^2] | 0.59[^1] |
| rb85.lifetime.43s1_2.branden2010 | 40.1 µs | 1.60000 | 41.7289 | 1.62892 | 1.01808 | pass | 1.12[^2] | 1.31[^1] |
| rb85.lifetime.44d5_2.branden2010 | 42 µs | 3.20000 | 46.9903 | 4.99029 | 1.55946 | pass | 2.15[^2] | 1.71[^1] |
| rb85.lifetime.44p3_2.branden2010 | 64.2 µs | 2.60000 | 64.7333 | 0.533308 | 0.205118 | pass | 0.11[^2] | 0.44[^1] |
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

N = 246, median r = 6.79281, within 1: 55 (22.4%), within 3: 86 (35.0%), within 10: 141 (57.3%).

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| hyperfine_constant | rel 0.0466655 | 0 | 0 | 48 | 109 | 89 | — |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| rb85.hyperfine_constant.10d3_2.allegrini-gkm93-a | 0.393 MHz | 0.00800000 | 0.335881 | -0.0571193 | 7.13991 | fail |  |  |
| rb85.hyperfine_constant.10d3_2.allegrini-gkm93-b | 0.141 MHz | 0.0130000 | 0.129662 | -0.0113376 | 0.872122 | pass |  |  |
| rb85.hyperfine_constant.10s1_2.allegrini-otto02-a | 22.2 MHz | 1.60000 | 16.6675 | -5.53252 | 3.45783 | fail |  |  |
| rb85.hyperfine_constant.10s1_2.allegrini-sw79-a | 23 MHz | 3.00000 | 16.6675 | -6.33252 | 2.11084 | pass |  |  |
| rb85.hyperfine_constant.10s1_2.allegrini-wa-a | 22.4 MHz | 1.40000 | 16.6675 | -5.73252 | 4.09466 | fail |  |  |
| rb85.hyperfine_constant.11d3_2.allegrini-gkm93-a | 0.283 MHz | 0.00600000 | 0.242241 | -0.0407595 | 6.79325 | fail |  |  |
| rb85.hyperfine_constant.11d3_2.allegrini-gkm93-b | 0.1 MHz | 0.0110000 | 0.0935138 | -0.00648618 | 0.589653 | pass |  |  |
| rb85.hyperfine_constant.11s1_2.allegrini-otto02-a | 17.1 MHz | 1.90000 | 11.0761 | -6.02389 | 3.17047 | fail |  |  |
| rb85.hyperfine_constant.11s1_2.allegrini-sw79-a | 13 MHz | 6.00000 | 11.0761 | -1.92389 | 0.320649 | pass |  |  |
| rb85.hyperfine_constant.11s1_2.allegrini-wa-a | 16.7 MHz | 1.80000 | 11.0761 | -5.62389 | 3.12438 | fail |  |  |
| rb85.hyperfine_constant.12s1_2.allegrini-sw79-a | 7.3 MHz | 0.200000 | 7.73177 | 0.431767 | 2.15883 | pass |  |  |
| rb85.hyperfine_constant.13s1_2.allegrini-sw79-a | 8.3 MHz | 0.400000 | 5.60955 | -2.69045 | 6.72612 | fail |  |  |
| rb85.hyperfine_constant.4d3_2.allegrini-lam80-a | 7.3 MHz | 0.500000 | 6.53497 | -0.765030 | 1.53006 | pass |  |  |
| rb85.hyperfine_constant.4d3_2.allegrini-moon09-a | 7.329 MHz | 0.0350000 | 6.53497 | -0.794030 | 22.6866 | fail |  |  |
| rb85.hyperfine_constant.4d3_2.allegrini-moon09-b | 4.52 MHz | 0.230000 | 3.78084 | -0.739160 | 3.21374 | fail |  |  |
| rb85.hyperfine_constant.4d5_2.allegrini-lam80-a | -5.2 MHz | 0.300000 | -4.33422 | 0.865783 | 2.88594 | pass |  |  |
| rb85.hyperfine_constant.4d5_2.allegrini-leemoon15-a | -5.008 MHz | 0.00900000 | -4.33422 | 0.673783 | 74.8647 | fail |  |  |
| rb85.hyperfine_constant.4d5_2.allegrini-leemoon15-b | 7.15 MHz | 0.150000 | 5.50340 | -1.64660 | 10.9773 | fail |  |  |
| rb85.hyperfine_constant.4d5_2.allegrini-sinclair94-a | -5.06 MHz | 0.100000 | -4.33422 | 0.725783 | 7.25783 | fail |  |  |
| rb85.hyperfine_constant.4d5_2.allegrini-sinclair94-b | 7.42 MHz | 0.150000 | 5.50340 | -1.91660 | 12.7773 | info |  |  |
| rb85.hyperfine_constant.4d5_2.allegrini-wa-a | -4.983 MHz | 0.00700000 | -4.33422 | 0.648783 | 92.6832 | fail |  |  |
| rb85.hyperfine_constant.4d5_2.allegrini-wa-b | 6.7 MHz | 0.210000 | 5.50340 | -1.19660 | 5.69810 | fail |  |  |
| rb85.hyperfine_constant.4d5_2.allegrini-wang14b-a | -4.978 MHz | 0.00400000 | -4.33422 | 0.643783 | 160.946 | fail |  |  |
| rb85.hyperfine_constant.4d5_2.allegrini-wang14b-b | 6.56 MHz | 0.0520000 | 5.50340 | -1.05660 | 20.3193 | info |  |  |
| rb85.hyperfine_constant.5d3_2.allegrini-gabbanini99-a | 4.43 MHz | 0.280000 | 3.84212 | -0.587880 | 2.09957 | pass |  |  |
| rb85.hyperfine_constant.5d3_2.allegrini-gabbanini99-b | 1.7 MHz | 2.40000 | 1.67594 | -0.0240604 | 0.0100252 | pass |  |  |
| rb85.hyperfine_constant.5d3_2.allegrini-nez93-a | 4.2699 MHz | 0.000200000 | 3.84212 | -0.427780 | 2138.90 | fail |  |  |
| rb85.hyperfine_constant.5d3_2.allegrini-nez93-b | 1.9106 MHz | 0.000800000 | 1.67594 | -0.234660 | 293.326 | fail |  |  |
| rb85.hyperfine_constant.5d5_2.allegrini-gabbanini99-a | -2.31 MHz | 0.230000 | -1.97489 | 0.335109 | 1.45700 | pass |  |  |
| rb85.hyperfine_constant.5d5_2.allegrini-gabbanini99-b | 2.7 MHz | 2.70000 | 2.37826 | -0.321741 | 0.119163 | pass |  |  |
| rb85.hyperfine_constant.5d5_2.allegrini-grove95-a | -2.196 MHz | 0.0520000 | -1.97489 | 0.221109 | 4.25211 | fail |  |  |
| rb85.hyperfine_constant.5d5_2.allegrini-grove95-b | 2.51 MHz | 0.530000 | 2.37826 | -0.131741 | 0.248568 | pass |  |  |
| rb85.hyperfine_constant.5d5_2.allegrini-nez93-a | -2.2112 MHz | 0.00120000 | -1.97489 | 0.236309 | 196.925 | fail |  |  |
| rb85.hyperfine_constant.5d5_2.allegrini-nez93-b | 2.6804 MHz | 0.0200000 | 2.37826 | -0.302141 | 15.1071 | fail |  |  |
| rb85.hyperfine_constant.5d5_2.allegrini-yang17-a | -2.222 MHz | 0.0190000 | -1.97489 | 0.247109 | 13.0058 | fail |  |  |
| rb85.hyperfine_constant.5d5_2.allegrini-yang17-b | 2.664 MHz | 0.130000 | 2.37826 | -0.285741 | 2.19801 | pass |  |  |
| rb85.hyperfine_constant.5p1_2.allegrini-banerjee04-a | 120.64 MHz | 0.0200000 | 118.686 | -1.95388 | 97.6942 | info |  |  |
| rb85.hyperfine_constant.5p1_2.allegrini-barwood91-a | 120.499 MHz | 0.0100000 | 118.686 | -1.81288 | 181.288 | info |  |  |
| rb85.hyperfine_constant.5p1_2.allegrini-beacham71-a | 120.72 MHz | 0.250000 | 118.686 | -2.03388 | 8.13553 | fail |  |  |
| rb85.hyperfine_constant.5p1_2.allegrini-das06a-a | 120.645 MHz | 0.00500000 | 118.686 | -1.95888 | 391.777 | info |  |  |
| rb85.hyperfine_constant.5p1_2.allegrini-maric08-a | 120.5 MHz | 0.0130000 | 118.686 | -1.81388 | 139.529 | info |  |  |
| rb85.hyperfine_constant.5p1_2.allegrini-wa-a | 120.605 MHz | 0.0290000 | 118.686 | -1.91888 | 66.1684 | fail |  |  |
| rb85.hyperfine_constant.5p1_2.rupasinghe2022 | 120.79 MHz | 0.290000 | 118.686 | -2.10388 | 7.25477 | fail |  |  |
| rb85.hyperfine_constant.5p1_2.steck | 120.527 MHz | 0.0560000 | 118.686 | -1.84088 | 32.8729 | fail |  |  |
| rb85.hyperfine_constant.5p3_2.allegrini-aiv77-a | 25.009 MHz | 0.0220000 | 24.6176 | -0.391437 | 17.7926 | fail |  |  |
| rb85.hyperfine_constant.5p3_2.allegrini-aiv77-b | 25.88 MHz | 0.0300000 | 24.5674 | -1.31262 | 43.7540 | fail |  |  |
| rb85.hyperfine_constant.5p3_2.allegrini-banerjee03-a | 25.041 MHz | 0.00600000 | 24.6176 | -0.423437 | 70.5729 | fail |  |  |
| rb85.hyperfine_constant.5p3_2.allegrini-banerjee03-b | 26.013 MHz | 0.0250000 | 24.5674 | -1.44562 | 57.8248 | info |  |  |
| rb85.hyperfine_constant.5p3_2.allegrini-barwood91-a | 24.988 MHz | 0.0310000 | 24.6176 | -0.370437 | 11.9496 | fail |  |  |
| rb85.hyperfine_constant.5p3_2.allegrini-barwood91-b | 25.693 MHz | 0.0310000 | 24.5674 | -1.12562 | 36.3103 | info |  |  |
| rb85.hyperfine_constant.5p3_2.allegrini-das08-a | 25.0403 MHz | 0.00110000 | 24.6176 | -0.422737 | 384.307 | fail |  |  |
| rb85.hyperfine_constant.5p3_2.allegrini-das08-b | 26.0084 MHz | 0.00490000 | 24.5674 | -1.44102 | 294.086 | info |  |  |
| rb85.hyperfine_constant.5p3_2.allegrini-rapol03-a | 25.038 MHz | 0.00500000 | 24.6176 | -0.420437 | 84.0875 | fail |  |  |
| rb85.hyperfine_constant.5p3_2.allegrini-rapol03-b | 26.011 MHz | 0.0220000 | 24.5674 | -1.44362 | 65.6191 | info |  |  |
| rb85.hyperfine_constant.5p3_2.allegrini-thibault81b-a | 25.3 MHz | 0.400000 | 24.6176 | -0.682437 | 1.70609 | pass |  |  |
| rb85.hyperfine_constant.5p3_2.allegrini-thibault81b-b | 21.4 MHz | 4.00000 | 24.5674 | 3.16738 | 0.791845 | pass |  |  |
| rb85.hyperfine_constant.5p3_2.allegrini-wa-a | 25.0401 MHz | 0.00110000 | 24.6176 | -0.422537 | 384.125 | fail |  |  |
| rb85.hyperfine_constant.5p3_2.allegrini-wa-b | 26 MHz | 0.0220000 | 24.5674 | -1.43262 | 65.1191 | fail |  |  |
| rb85.hyperfine_constant.5p3_2.steck-a | 25.0354 MHz | 0.00690000 | 24.6176 | -0.417837 | 60.5561 | fail |  |  |
| rb85.hyperfine_constant.5p3_2.steck-b | 25.898 MHz | 0.0910000 | 24.5674 | -1.33062 | 14.6222 | fail |  |  |
| rb85.hyperfine_constant.5s1_2.allegrini-barwood91-a | 1011.894 MHz | 0.00900000 | 1016.03 | 4.13833 | 459.814 | fail |  |  |
| rb85.hyperfine_constant.5s1_2.allegrini-duong93-a | 1011.9108 MHz | 0.000300000 | 1016.03 | 4.12153 | 13738.4 | fail |  |  |
| rb85.hyperfine_constant.5s1_2.allegrini-shiner07-a | 1011.914 MHz | 0.0120000 | 1016.03 | 4.11833 | 343.194 | fail |  |  |
| rb85.hyperfine_constant.5s1_2.allegrini-tetu76-a | 1011.910813 MHz | 2.00000e-6 | 1016.03 | 4.12151 | 2.06076e6 | fail |  |  |
| rb85.hyperfine_constant.5s1_2.allegrini-wang19-a | 1011.9108149406 MHz | 1.00000e-10 | 1016.03 | 4.12151 | 4.12151e10 | fail |  |  |
| rb85.hyperfine_constant.5s1_2.steck | 1.011910813 GHz | 2.00000e-9 | 1.01603 | 0.00412151 | 2.06076e6 | fail |  |  |
| rb85.hyperfine_constant.6d3_2.allegrini-hogervorst75-a | 2.28 MHz | 0.0600000 | 2.10686 | -0.173138 | 2.88564 | pass |  |  |
| rb85.hyperfine_constant.6d3_2.allegrini-vwbh86-a | 2.32 MHz | 0.0600000 | 2.10686 | -0.213138 | 3.55231 | fail |  |  |
| rb85.hyperfine_constant.6d3_2.allegrini-vwbh86-b | 1.62 MHz | 0.0600000 | 0.813327 | -0.806673 | 13.4446 | fail |  |  |
| rb85.hyperfine_constant.6d3_2.allegrini-wa-a | 2.3 MHz | 0.0400000 | 2.10686 | -0.193138 | 4.82846 | fail |  |  |
| rb85.hyperfine_constant.6d5_2.allegrini-brandenberger15-a | -1.069 MHz | 0.0180000 | -0.945272 | 0.123728 | 6.87379 | fail |  |  |
| rb85.hyperfine_constant.6d5_2.allegrini-brandenberger15-b | -0.41 MHz | 0.410000 | 1.13943 | 1.54943 | 3.77910 | fail |  |  |
| rb85.hyperfine_constant.6p1_2.allegrini-feiertag73-a | 39.11 MHz | 0.0300000 | 38.6318 | -0.478154 | 15.9385 | fail |  |  |
| rb85.hyperfine_constant.6p1_2.allegrini-glaser20-a | 39.47 MHz | 0.0320000 | 38.6318 | -0.838154 | 26.1923 | fail |  |  |
| rb85.hyperfine_constant.6p1_2.allegrini-shiner07-a | 39.123 MHz | 0.00900000 | 38.6318 | -0.491154 | 54.5726 | fail |  |  |
| rb85.hyperfine_constant.6p1_2.allegrini-wa-a | 39.122 MHz | 0.00900000 | 38.6318 | -0.490154 | 54.4615 | fail |  |  |
| rb85.hyperfine_constant.6p1_2.glaser2019-a | 39.47 MHz | 0.500000 | 38.6318 | -0.838154 | 1.67631 | pass |  |  |
| rb85.hyperfine_constant.6p3_2.allegrini-aiv77-a | 8.179 MHz | 0.0120000 | 8.04802 | -0.130976 | 10.9147 | fail |  |  |
| rb85.hyperfine_constant.6p3_2.allegrini-aiv77-b | 8.19 MHz | 0.0490000 | 7.83633 | -0.353669 | 7.21773 | fail |  |  |
| rb85.hyperfine_constant.6p3_2.allegrini-glaser20-a | 8.1667 MHz | 0.00940000 | 8.04802 | -0.118676 | 12.6251 | fail |  |  |
| rb85.hyperfine_constant.6p3_2.allegrini-glaser20-b | 8.126 MHz | 0.0540000 | 7.83633 | -0.289669 | 5.36424 | fail |  |  |
| rb85.hyperfine_constant.6p3_2.allegrini-wa-a | 8.171 MHz | 0.00700000 | 8.04802 | -0.122976 | 17.5680 | fail |  |  |
| rb85.hyperfine_constant.6p3_2.allegrini-wa-b | 8.161 MHz | 0.0360000 | 7.83633 | -0.324669 | 9.01857 | fail |  |  |
| rb85.hyperfine_constant.6p3_2.allegrini-zhang17-a | 8.22 MHz | 0.00300000 | 8.04802 | -0.171976 | 57.3254 | fail |  |  |
| rb85.hyperfine_constant.6p3_2.allegrini-zhang17-b | 5.148 MHz | 0.00300000 | 7.83633 | 2.68833 | 896.110 | info |  |  |
| rb85.hyperfine_constant.6p3_2.glaser2019-a | 8.174 MHz | 0.119000 | 8.04802 | -0.125976 | 1.05862 | pass |  |  |
| rb85.hyperfine_constant.6p3_2.glaser2019-b | 8.113 MHz | 0.119000 | 7.83633 | -0.276669 | 2.32495 | pass |  |  |
| rb85.hyperfine_constant.6s1_2.allegrini-mclaughlin22-a | 239.057 MHz | 0.0100000 | 240.084 | 1.02698 | 102.698 | fail |  |  |
| rb85.hyperfine_constant.6s1_2.allegrini-orson21-a | 234 MHz | 30.0000 | 240.084 | 6.08398 | 0.202799 | pass |  |  |
| rb85.hyperfine_constant.6s1_2.allegrini-wa-a | 239.069 MHz | 0.0260000 | 240.084 | 1.01498 | 39.0376 | fail |  |  |
| rb85.hyperfine_constant.6s1_2.perezgalvan2008 | 239.18 MHz | 0.0300000 | 240.084 | 0.903977 | 30.1326 | fail |  |  |
| rb85.hyperfine_constant.7d3_2.allegrini-hogervorst75-a | 1.34 MHz | 0.0100000 | 1.19043 | -0.149571 | 14.9571 | fail |  |  |
| rb85.hyperfine_constant.7d3_2.allegrini-otto02-a | 1.4 MHz | 0.100000 | 1.19043 | -0.209571 | 2.09571 | pass |  |  |
| rb85.hyperfine_constant.7d3_2.allegrini-vws91a-a | 1.415 MHz | 0.0300000 | 1.19043 | -0.224571 | 7.48571 | fail |  |  |
| rb85.hyperfine_constant.7d3_2.allegrini-vws91a-b | 0.31 MHz | 0.0600000 | 0.459550 | 0.149550 | 2.49249 | pass |  |  |
| rb85.hyperfine_constant.7d3_2.allegrini-wa-a | 1.35 MHz | 0.0200000 | 1.19043 | -0.159571 | 7.97857 | fail |  |  |
| rb85.hyperfine_constant.7d5_2.allegrini-hogervorst75-a | -0.55 MHz | 0.100000 | -0.534111 | 0.0158893 | 0.158893 | pass |  |  |
| rb85.hyperfine_constant.7p1_2.allegrini-feiertag73-a | 17.68 MHz | 0.0800000 | 17.4440 | -0.235962 | 2.94953 | pass |  |  |
| rb85.hyperfine_constant.7p3_2.allegrini-bucka61-a | 3.71 MHz | 0.0100000 | 3.64407 | -0.0659259 | 6.59259 | fail |  |  |
| rb85.hyperfine_constant.7p3_2.allegrini-bucka61-b | 3.68 MHz | 0.0800000 | 3.51119 | -0.168814 | 2.11017 | pass |  |  |
| rb85.hyperfine_constant.7s1_2.allegrini-barmes13-a | 94.6807 MHz | 0.00370000 | 94.4655 | -0.215199 | 58.1618 | fail |  |  |
| rb85.hyperfine_constant.7s1_2.allegrini-chui05-a | 94.658 MHz | 0.0190000 | 94.4655 | -0.192499 | 10.1315 | fail |  |  |
| rb85.hyperfine_constant.7s1_2.allegrini-krishna05-a | 94.085 MHz | 0.0180000 | 94.4655 | 0.380501 | 21.1390 | info |  |  |
| rb85.hyperfine_constant.7s1_2.allegrini-morgenweg14-a | 94.684 MHz | 0.00200000 | 94.4655 | -0.218499 | 109.249 | fail |  |  |
| rb85.hyperfine_constant.7s1_2.allegrini-snadden96-a | 94.7 MHz | 0.100000 | 94.4655 | -0.234499 | 2.34499 | pass |  |  |
| rb85.hyperfine_constant.7s1_2.allegrini-wa-a | 94.6813 MHz | 0.00150000 | 94.4655 | -0.215799 | 143.866 | fail |  |  |
| rb85.hyperfine_constant.7s1_2.gomez2004 | 94.2 MHz | 0.600000 | 94.4655 | 0.265501 | 0.442502 | pass |  |  |
| rb85.hyperfine_constant.7s1_2.morzynski2013 | 94678.4 kHz | 2.30000 | 94465.5 | -212.899 | 92.5646 | fail |  |  |
| rb85.hyperfine_constant.8d3_2.allegrini-hogervorst75-a | 0.84 MHz | 0.0100000 | 0.734945 | -0.105055 | 10.5055 | fail |  |  |
| rb85.hyperfine_constant.8d3_2.allegrini-vwlk93-a | 0.879 MHz | 0.00800000 | 0.734945 | -0.144055 | 18.0069 | fail |  |  |
| rb85.hyperfine_constant.8d3_2.allegrini-vwlk93-b | 0.15 MHz | 0.0200000 | 0.283716 | 0.133716 | 6.68580 | fail |  |  |
| rb85.hyperfine_constant.8d3_2.allegrini-wa-a | 0.864 MHz | 0.0190000 | 0.734945 | -0.129055 | 6.79237 | fail |  |  |
| rb85.hyperfine_constant.8d5_2.allegrini-hogervorst75-a | -0.35 MHz | 0.0700000 | -0.329765 | 0.0202354 | 0.289078 | pass |  |  |
| rb85.hyperfine_constant.8p3_2.allegrini-zuputlitz68-a | 1.99 MHz | 0.0200000 | 1.94485 | -0.0451467 | 2.25734 | pass |  |  |
| rb85.hyperfine_constant.8p3_2.allegrini-zuputlitz68-b | 1.98 MHz | 0.120000 | 1.87393 | -0.106069 | 0.883912 | pass |  |  |
| rb85.hyperfine_constant.8s1_2.allegrini-gupta73-a | 45.2 MHz | 2.00000 | 47.0333 | 1.83333 | 0.916666 | pass |  |  |
| rb85.hyperfine_constant.8s1_2.allegrini-otto02-a | 47.1 MHz | 2.00000 | 47.0333 | -0.0666678 | 0.0333339 | pass |  |  |
| rb85.hyperfine_constant.8s1_2.allegrini-wa-a | 46.1 MHz | 1.40000 | 47.0333 | 0.933332 | 0.666666 | pass |  |  |
| rb85.hyperfine_constant.9d3_2.allegrini-km94-a | 0.561 MHz | 0.0110000 | 0.484519 | -0.0764811 | 6.95283 | fail |  |  |
| rb85.hyperfine_constant.9d3_2.allegrini-km94-b | 0.2 MHz | 0.0300000 | 0.187042 | -0.0129578 | 0.431925 | pass |  |  |
| rb85.hyperfine_constant.9s1_2.allegrini-otto02-a | 33.5 MHz | 1.50000 | 26.7661 | -6.73391 | 4.48928 | fail |  |  |
| rb85.hyperfine_constant.9s1_2.allegrini-sw79-a | 30 MHz | 2.00000 | 26.7661 | -3.23391 | 1.61696 | pass |  |  |
| rb85.hyperfine_constant.9s1_2.allegrini-wa-a | 32.2 MHz | 1.20000 | 26.7661 | -5.43391 | 4.52826 | fail |  |  |
| rb87.hyperfine_constant.10d3_2.allegrini-gkm91-a | 1.315 MHz | 0.0170000 | 1.13842 | -0.176580 | 10.3871 | fail |  |  |
| rb87.hyperfine_constant.10d3_2.allegrini-gkm91-b | 0.07 MHz | 0.0110000 | 0.0627242 | -0.00727579 | 0.661436 | pass |  |  |
| rb87.hyperfine_constant.10d5_2.allegrini-gkm87-a | -0.51 MHz | 0.0100000 | -0.510762 | -0.000761551 | 0.0761551 | pass |  |  |
| rb87.hyperfine_constant.10d5_2.allegrini-gkm87-b | 0.098 MHz | 0.0110000 | 0.0878706 | -0.0101294 | 0.920850 | pass |  |  |
| rb87.hyperfine_constant.10p3_2.allegrini-bhs76b-a | 2.6 MHz | 0.0800000 | 2.53018 | -0.0698241 | 0.872801 | pass |  |  |
| rb87.hyperfine_constant.10s1_2.allegrini-ftg77-a | 56.3 MHz | 0.200000 | 56.4851 | 0.185113 | 0.925567 | pass |  |  |
| rb87.hyperfine_constant.10s1_2.allegrini-otto02-a | 56.1 MHz | 2.30000 | 56.4851 | 0.385113 | 0.167441 | pass |  |  |
| rb87.hyperfine_constant.10s1_2.allegrini-sw79-a | 70 MHz | 3.00000 | 56.4851 | -13.5149 | 4.50496 | fail |  |  |
| rb87.hyperfine_constant.11d3_2.allegrini-gkm91-a | 0.955 MHz | 0.0110000 | 0.821044 | -0.133956 | 12.1778 | fail |  |  |
| rb87.hyperfine_constant.11d3_2.allegrini-gkm91-b | 0.049 MHz | 0.00600000 | 0.0452376 | -0.00376244 | 0.627073 | pass |  |  |
| rb87.hyperfine_constant.11d5_2.allegrini-gkm89-a | -0.361 MHz | 0.00700000 | -0.368380 | -0.00738045 | 1.05435 | pass |  |  |
| rb87.hyperfine_constant.11d5_2.allegrini-gkm89-b | 0.071 MHz | 0.0110000 | 0.0633756 | -0.00762438 | 0.693126 | pass |  |  |
| rb87.hyperfine_constant.11s1_2.allegrini-ftg77-a | 37.4 MHz | 0.300000 | 37.5362 | 0.136230 | 0.454100 | pass |  |  |
| rb87.hyperfine_constant.11s1_2.allegrini-otto02-a | 37.2 MHz | 3.50000 | 37.5362 | 0.336230 | 0.0960657 | pass |  |  |
| rb87.hyperfine_constant.11s1_2.allegrini-sw79-a | 54 MHz | 10.0000 | 37.5362 | -16.4638 | 1.64638 | pass |  |  |
| rb87.hyperfine_constant.11s1_2.farley1977 | 37.4 MHz | 0.300000 | 37.5362 | 0.136230 | 0.454100 | pass |  |  |
| rb87.hyperfine_constant.12d3_2.allegrini-gkm91-a | 0.715 MHz | 0.0120000 | 0.611362 | -0.103638 | 8.63653 | fail |  |  |
| rb87.hyperfine_constant.12d3_2.allegrini-gkm91-b | 0.037 MHz | 0.00800000 | 0.0336846 | -0.00331545 | 0.414431 | pass |  |  |
| rb87.hyperfine_constant.12d5_2.allegrini-gkm89-a | -0.266 MHz | 0.00900000 | -0.274310 | -0.00830998 | 0.923331 | pass |  |  |
| rb87.hyperfine_constant.12d5_2.allegrini-gkm89-b | 0.063 MHz | 0.0140000 | 0.0471919 | -0.0158081 | 1.12915 | pass |  |  |
| rb87.hyperfine_constant.12s1_2.allegrini-sw79-a | 27 MHz | 8.00000 | 26.2024 | -0.797556 | 0.0996945 | pass |  |  |
| rb87.hyperfine_constant.13d5_2.allegrini-gkm89-a | -0.2 MHz | 0.0100000 | -0.209702 | -0.00970150 | 0.970150 | pass |  |  |
| rb87.hyperfine_constant.13d5_2.allegrini-gkm89-b | 0.05 MHz | 0.0200000 | 0.0360767 | -0.0139233 | 0.696164 | pass |  |  |
| rb87.hyperfine_constant.13s1_2.allegrini-sw79-a | 23 MHz | 8.00000 | 19.0104 | -3.98961 | 0.498701 | pass |  |  |
| rb87.hyperfine_constant.4d3_2.allegrini-lam80-a | 25.1 MHz | 0.900000 | 22.1471 | -2.95291 | 3.28101 | fail |  |  |
| rb87.hyperfine_constant.4d3_2.allegrini-moon09-a | 24.75 MHz | 0.120000 | 22.1471 | -2.60291 | 21.6909 | fail |  |  |
| rb87.hyperfine_constant.4d3_2.allegrini-moon09-b | 2.19 MHz | 0.110000 | 1.82860 | -0.361401 | 3.28546 | fail |  |  |
| rb87.hyperfine_constant.4d5_2.allegrini-lam80-a | -16.9 MHz | 0.600000 | -14.6888 | 2.21120 | 3.68533 | fail |  |  |
| rb87.hyperfine_constant.4d5_2.allegrini-leemoon15-a | -16.779 MHz | 0.00600000 | -14.6888 | 2.09020 | 348.367 | fail |  |  |
| rb87.hyperfine_constant.4d5_2.allegrini-leemoon15-b | 4.112 MHz | 0.0520000 | 2.66180 | -1.45020 | 27.8884 | info |  |  |
| rb87.hyperfine_constant.4d5_2.allegrini-leemoonsuh07-a | -16.747 MHz | 0.0100000 | -14.6888 | 2.05820 | 205.820 | fail |  |  |
| rb87.hyperfine_constant.4d5_2.allegrini-leemoonsuh07-b | 4.149 MHz | 0.0590000 | 2.66180 | -1.48720 | 25.2068 | fail |  |  |
| rb87.hyperfine_constant.4d5_2.allegrini-wa-a | -16.786 MHz | 0.0100000 | -14.6888 | 2.09720 | 209.720 | fail |  |  |
| rb87.hyperfine_constant.4d5_2.allegrini-wa-b | 3.82 MHz | 0.160000 | 2.66180 | -1.15820 | 7.23875 | fail |  |  |
| rb87.hyperfine_constant.4d5_2.allegrini-wang14b-a | -16.801 MHz | 0.00500000 | -14.6888 | 2.11220 | 422.440 | fail |  |  |
| rb87.hyperfine_constant.4d5_2.allegrini-wang14b-b | 3.645 MHz | 0.0300000 | 2.66180 | -0.983199 | 32.7733 | info |  |  |
| rb87.hyperfine_constant.5d2d3_2.safronova2011 | 14.43 MHz | 0.230000 | 13.0210 | -1.40904 | 6.12627 | fail |  |  |
| rb87.hyperfine_constant.5d2d5_2.safronova2011 | -7.44 MHz | 0.100000 | -6.69297 | 0.747030 | 7.47030 | fail |  |  |
| rb87.hyperfine_constant.5d3_2.allegrini-gabbanini99-a | 14.64 MHz | 0.300000 | 13.0210 | -1.61904 | 5.39681 | fail |  |  |
| rb87.hyperfine_constant.5d3_2.allegrini-gabbanini99-b | 0.8 MHz | 0.800000 | 0.810648 | 0.0106479 | 0.0133098 | pass |  |  |
| rb87.hyperfine_constant.5d3_2.allegrini-nez93-a | 14.4303 MHz | 0.000500000 | 13.0210 | -1.40934 | 2818.68 | fail |  |  |
| rb87.hyperfine_constant.5d3_2.allegrini-nez93-b | 0.932 MHz | 0.00170000 | 0.810648 | -0.121352 | 71.3836 | fail |  |  |
| rb87.hyperfine_constant.5d5_2.allegrini-gabbanini99-a | -7.51 MHz | 0.280000 | -6.69297 | 0.817030 | 2.91796 | pass |  |  |
| rb87.hyperfine_constant.5d5_2.allegrini-gabbanini99-b | 2.7 MHz | 2.40000 | 1.15035 | -1.54965 | 0.645687 | pass |  |  |
| rb87.hyperfine_constant.5d5_2.allegrini-grove95-a | -7.45 MHz | 0.210000 | -6.69297 | 0.757030 | 3.60490 | fail |  |  |
| rb87.hyperfine_constant.5d5_2.allegrini-grove95-b | 0.462 MHz | 1.08800 | 1.15035 | 0.688350 | 0.632675 | pass |  |  |
| rb87.hyperfine_constant.5d5_2.allegrini-nez93-a | -7.4605 MHz | 0.000300000 | -6.69297 | 0.767530 | 2558.43 | fail |  |  |
| rb87.hyperfine_constant.5d5_2.allegrini-nez93-b | 1.2713 MHz | 0.00200000 | 1.15035 | -0.120950 | 60.4748 | fail |  |  |
| rb87.hyperfine_constant.5p1_2.allegrini-banerjee04-a | 406.147 MHz | 0.0150000 | 402.224 | -3.92297 | 261.531 | info |  |  |
| rb87.hyperfine_constant.5p1_2.allegrini-barwood91-a | 408.328 MHz | 0.0150000 | 402.224 | -6.10397 | 406.931 | info |  |  |
| rb87.hyperfine_constant.5p1_2.allegrini-beacham71-a | 406.2 MHz | 0.800000 | 402.224 | -3.97597 | 4.96996 | fail |  |  |
| rb87.hyperfine_constant.5p1_2.allegrini-das06a-a | 406.119 MHz | 0.00700000 | 402.224 | -3.89497 | 556.424 | info |  |  |
| rb87.hyperfine_constant.5p1_2.allegrini-maric08-a | 408.33 MHz | 0.0560000 | 402.224 | -6.10597 | 109.035 | info |  |  |
| rb87.hyperfine_constant.5p1_2.allegrini-neuzner15-a | 408.3 MHz | 0.100000 | 402.224 | -6.07597 | 60.7597 | info |  |  |
| rb87.hyperfine_constant.5p1_2.allegrini-wa-a | 406.48 MHz | 0.330000 | 402.224 | -4.25597 | 12.8969 | fail |  |  |
| rb87.hyperfine_constant.5p1_2.rupasinghe2022 | 407.75 MHz | 0.500000 | 402.224 | -5.52597 | 11.0519 | fail |  |  |
| rb87.hyperfine_constant.5p1_2.steck | 407.25 MHz | 0.630000 | 402.224 | -5.02597 | 7.97773 | fail |  |  |
| rb87.hyperfine_constant.5p2p3_2.safronova2011 | 84.845 MHz | 0.0550000 | 83.4282 | -1.41677 | 25.7595 | fail |  |  |
| rb87.hyperfine_constant.5p3_2.allegrini-barwood91-a | 84.676 MHz | 0.0280000 | 83.4282 | -1.24777 | 44.5633 | fail |  |  |
| rb87.hyperfine_constant.5p3_2.allegrini-barwood91-b | 12.475 MHz | 0.0280000 | 11.8830 | -0.592034 | 21.1441 | fail |  |  |
| rb87.hyperfine_constant.5p3_2.allegrini-chang17-a | 84.745 MHz | 0.00600000 | 83.4282 | -1.31677 | 219.462 | fail |  |  |
| rb87.hyperfine_constant.5p3_2.allegrini-chang17-b | 12.528 MHz | 0.0100000 | 11.8830 | -0.645034 | 64.5034 | fail |  |  |
| rb87.hyperfine_constant.5p3_2.allegrini-das08-a | 84.72 MHz | 0.00160000 | 83.4282 | -1.29177 | 807.357 | fail |  |  |
| rb87.hyperfine_constant.5p3_2.allegrini-das08-b | 12.497 MHz | 0.00350000 | 11.8830 | -0.614034 | 175.438 | fail |  |  |
| rb87.hyperfine_constant.5p3_2.allegrini-gerginov09-a | 84.7189 MHz | 0.00220000 | 83.4282 | -1.29067 | 586.669 | fail |  |  |
| rb87.hyperfine_constant.5p3_2.allegrini-gerginov09-b | 12.4942 MHz | 0.00430000 | 11.8830 | -0.611234 | 142.147 | fail |  |  |
| rb87.hyperfine_constant.5p3_2.allegrini-thibault81b-a | 84.29 MHz | 0.500000 | 83.4282 | -0.861771 | 1.72354 | pass |  |  |
| rb87.hyperfine_constant.5p3_2.allegrini-thibault81b-b | 12.2 MHz | 2.00000 | 11.8830 | -0.317034 | 0.158517 | pass |  |  |
| rb87.hyperfine_constant.5p3_2.allegrini-wa-a | 84.72 MHz | 0.00300000 | 83.4282 | -1.29177 | 430.590 | fail |  |  |
| rb87.hyperfine_constant.5p3_2.allegrini-wa-b | 12.497 MHz | 0.00200000 | 11.8830 | -0.614034 | 307.017 | fail |  |  |
| rb87.hyperfine_constant.5p3_2.allegrini-ye96-a | 84.7185 MHz | 0.00200000 | 83.4282 | -1.29027 | 645.136 | fail |  |  |
| rb87.hyperfine_constant.5p3_2.allegrini-ye96-b | 12.4965 MHz | 0.00370000 | 11.8830 | -0.613534 | 165.820 | fail |  |  |
| rb87.hyperfine_constant.5p3_2.steck-a | 84.7185 MHz | 0.00200000 | 83.4282 | -1.29027 | 645.136 | fail |  |  |
| rb87.hyperfine_constant.5p3_2.steck-b | 12.4965 MHz | 0.00370000 | 11.8830 | -0.613534 | 165.820 | fail |  |  |
| rb87.hyperfine_constant.5s1_2.allegrini-barwood91-a | 3417.33 MHz | 0.00700000 | 3443.34 | 26.0131 | 3716.16 | fail |  |  |
| rb87.hyperfine_constant.5s1_2.allegrini-cctf12-a | 3417.341305452156 MHz | 4.00000e-12 | 3443.34 | 26.0018 | 6.50045e12 | fail |  |  |
| rb87.hyperfine_constant.5s1_2.allegrini-duong93-a | 3417.3415 MHz | 0.000500000 | 3443.34 | 26.0016 | 52003.2 | fail |  |  |
| rb87.hyperfine_constant.5s1_2.allegrini-guena14-a | 3417.341305452156 MHz | 3.00000e-12 | 3443.34 | 26.0018 | 8.66727e12 | fail |  |  |
| rb87.hyperfine_constant.5s1_2.allegrini-ovch15-a | 3417.341305452154 MHz | 2.00000e-12 | 3443.34 | 26.0018 | 1.30009e13 | fail |  |  |
| rb87.hyperfine_constant.5s1_2.allegrini-shiner07-a | 3417.353 MHz | 0.0190000 | 3443.34 | 25.9901 | 1367.90 | fail |  |  |
| rb87.hyperfine_constant.5s1_2.allegrini-wa-a | 3417.3413054521548 MHz | 1.50000e-12 | 3443.34 | 26.0018 | 1.73345e13 | fail |  |  |
| rb87.hyperfine_constant.5s1_2.steck | 3.417341305452145 GHz | 4.50000e-14 | 3.44334 | 0.0260018 | 5.77818e11 | fail |  |  |
| rb87.hyperfine_constant.6d3_2.allegrini-st75-a | 7.84 MHz | 0.0500000 | 7.14017 | -0.699835 | 13.9967 | fail |  |  |
| rb87.hyperfine_constant.6d3_2.allegrini-st75-b | 0.53 MHz | 0.0600000 | 0.393406 | -0.136594 | 2.27657 | pass |  |  |
| rb87.hyperfine_constant.6d5_2.allegrini-brandenberger15-a | -3.61 MHz | 0.0600000 | -3.20356 | 0.406440 | 6.77399 | fail |  |  |
| rb87.hyperfine_constant.6d5_2.allegrini-brandenberger15-b | -0.2 MHz | 0.200000 | 0.551136 | 0.751136 | 3.75568 | fail |  |  |
| rb87.hyperfine_constant.6d5_2.allegrini-hogervorst75-a | -3.4 MHz | 0.500000 | -3.20356 | 0.196440 | 0.392879 | pass |  |  |
| rb87.hyperfine_constant.6p1_2.allegrini-feiertag73-a | 132.56 MHz | 0.0300000 | 130.922 | -1.63768 | 54.5892 | fail |  |  |
| rb87.hyperfine_constant.6p1_2.allegrini-glaser20-a | 133.24 MHz | 0.280000 | 130.922 | -2.31768 | 8.27742 | fail |  |  |
| rb87.hyperfine_constant.6p1_2.allegrini-nyakango20-a | 132.583 MHz | 0.141000 | 130.922 | -1.66068 | 11.7779 | fail |  |  |
| rb87.hyperfine_constant.6p1_2.allegrini-shiner07-a | 132.559 MHz | 0.0130000 | 130.922 | -1.63668 | 125.898 | fail |  |  |
| rb87.hyperfine_constant.6p1_2.allegrini-wa-a | 132.569 MHz | 0.00900000 | 130.922 | -1.64668 | 182.964 | fail |  |  |
| rb87.hyperfine_constant.6p1_2.glaser2019-a | 132.83 MHz | 0.500000 | 130.922 | -1.90768 | 3.81535 | fail |  |  |
| rb87.hyperfine_constant.6p3_2.allegrini-aiv77-a | 27.7 MHz | 0.0170000 | 27.2746 | -0.425418 | 25.0246 | fail |  |  |
| rb87.hyperfine_constant.6p3_2.allegrini-aiv77-b | 3.953 MHz | 0.0240000 | 3.79039 | -0.162609 | 6.77536 | fail |  |  |
| rb87.hyperfine_constant.6p3_2.allegrini-glaser20-a | 27.71 MHz | 0.0150000 | 27.2746 | -0.435418 | 29.0278 | fail |  |  |
| rb87.hyperfine_constant.6p3_2.allegrini-glaser20-b | 4.03 MHz | 0.0420000 | 3.79039 | -0.239609 | 5.70497 | fail |  |  |
| rb87.hyperfine_constant.6p3_2.allegrini-wa-a | 27.706 MHz | 0.0110000 | 27.2746 | -0.431418 | 39.2198 | fail |  |  |
| rb87.hyperfine_constant.6p3_2.allegrini-wa-b | 3.972 MHz | 0.0330000 | 3.79039 | -0.181609 | 5.50329 | fail |  |  |
| rb87.hyperfine_constant.6p3_2.glaser2019-a | 27.716 MHz | 0.108000 | 27.2746 | -0.441418 | 4.08720 | fail |  |  |
| rb87.hyperfine_constant.6p3_2.glaser2019-b | 3.983 MHz | 0.108000 | 3.79039 | -0.192609 | 1.78341 | pass |  |  |
| rb87.hyperfine_constant.6s1_2.allegrini-mclaughlin22-a | 807.341 MHz | 0.0150000 | 813.648 | 6.30663 | 420.442 | fail |  |  |
| rb87.hyperfine_constant.6s1_2.allegrini-orson21-a | 797 MHz | 30.0000 | 813.648 | 16.6476 | 0.554921 | pass |  |  |
| rb87.hyperfine_constant.6s1_2.allegrini-wa-a | 807.35 MHz | 0.0400000 | 813.648 | 6.29763 | 157.441 | fail |  |  |
| rb87.hyperfine_constant.6s1_2.perezgalvan2008 | 807.66 MHz | 0.0800000 | 813.648 | 5.98763 | 74.8454 | fail |  |  |
| rb87.hyperfine_constant.7d3_2.allegrini-otto02-a | 4.69 MHz | 0.230000 | 4.03459 | -0.655410 | 2.84961 | pass |  |  |
| rb87.hyperfine_constant.7d3_2.allegrini-st75-a | 4.53 MHz | 0.0300000 | 4.03459 | -0.495410 | 16.5137 | fail |  |  |
| rb87.hyperfine_constant.7d3_2.allegrini-st75-b | 0.26 MHz | 0.0400000 | 0.222296 | -0.0377038 | 0.942596 | pass |  |  |
| rb87.hyperfine_constant.7d5_2.allegrini-hogervorst75-a | -2 MHz | 0.300000 | -1.81004 | 0.189958 | 0.633194 | pass |  |  |
| rb87.hyperfine_constant.7d5_2.allegrini-otto02-a | -1.85 MHz | 0.800000 | -1.81004 | 0.0399582 | 0.0499478 | pass |  |  |
| rb87.hyperfine_constant.7d5_2.allegrini-wa-a | -1.98 MHz | 0.280000 | -1.81004 | 0.169958 | 0.606994 | pass |  |  |
| rb87.hyperfine_constant.7p1_2.allegrini-feiertag73-a | 59.92 MHz | 0.0900000 | 59.1174 | -0.802610 | 8.91789 | info |  |  |
| rb87.hyperfine_constant.7p2p1_2.safronova2011 | 59.32 MHz | 0.0300000 | 59.1174 | -0.202610 | 6.75366 | info |  |  |
| rb87.hyperfine_constant.7p3_2.allegrini-aiv77-a | 12.57 MHz | 0.0100000 | 12.3497 | -0.220311 | 22.0311 | fail |  |  |
| rb87.hyperfine_constant.7p3_2.allegrini-aiv77-b | 1.762 MHz | 0.0160000 | 1.69834 | -0.0636566 | 3.97854 | fail |  |  |
| rb87.hyperfine_constant.7s1_2.allegrini-barmes13-a | 319.7518 MHz | 0.00510000 | 320.145 | 0.393158 | 77.0897 | fail |  |  |
| rb87.hyperfine_constant.7s1_2.allegrini-chui05-a | 319.759 MHz | 0.0280000 | 320.145 | 0.385958 | 13.7842 | fail |  |  |
| rb87.hyperfine_constant.7s1_2.allegrini-krishna05-a | 319.174 MHz | 0.0450000 | 320.145 | 0.970958 | 21.5768 | info |  |  |
| rb87.hyperfine_constant.7s1_2.allegrini-marian05-a | 319.702 MHz | 0.0650000 | 320.145 | 0.442958 | 6.81473 | fail |  |  |
| rb87.hyperfine_constant.7s1_2.allegrini-morgenweg14-a | 319.762 MHz | 0.00600000 | 320.145 | 0.382958 | 63.8263 | fail |  |  |
| rb87.hyperfine_constant.7s1_2.allegrini-snadden96-a | 319.7 MHz | 0.100000 | 320.145 | 0.444958 | 4.44958 | fail |  |  |
| rb87.hyperfine_constant.7s1_2.allegrini-wa-a | 319.75 MHz | 0.00200000 | 320.145 | 0.394958 | 197.479 | fail |  |  |
| rb87.hyperfine_constant.7s1_2.morzynski2013 | 319747.9 kHz | 2.30000 | 320145 | 397.058 | 172.634 | fail |  |  |
| rb87.hyperfine_constant.8d3_2.allegrini-bhs76b-a | 2.84 MHz | 0.0150000 | 2.49093 | -0.349065 | 23.2710 | fail |  |  |
| rb87.hyperfine_constant.8d3_2.allegrini-bhs76b-b | 0.17 MHz | 0.0200000 | 0.137245 | -0.0327555 | 1.63777 | pass |  |  |
| rb87.hyperfine_constant.8d5_2.allegrini-hogervorst75-a | -1.2 MHz | 0.150000 | -1.11751 | 0.0824883 | 0.549922 | pass |  |  |
| rb87.hyperfine_constant.8d5_2.allegrini-otto02-a | -1 MHz | 0.130000 | -1.11751 | -0.117512 | 0.903936 | pass |  |  |
| rb87.hyperfine_constant.8d5_2.allegrini-wa-a | -1.09 MHz | 0.100000 | -1.11751 | -0.0275117 | 0.275117 | pass |  |  |
| rb87.hyperfine_constant.8p1_2.allegrini-tfg75-a | 32.12 MHz | 0.110000 | 31.4990 | -0.620969 | 5.64517 | fail |  |  |
| rb87.hyperfine_constant.8p3_2.allegrini-aiv77-a | 6.739 MHz | 0.0150000 | 6.59107 | -0.147934 | 9.86225 | fail |  |  |
| rb87.hyperfine_constant.8p3_2.allegrini-aiv77-b | 0.935 MHz | 0.0220000 | 0.906411 | -0.0285890 | 1.29950 | pass |  |  |
| rb87.hyperfine_constant.8s1_2.allegrini-otto02-a | 159.3 MHz | 3.00000 | 159.395 | 0.0945832 | 0.0315277 | pass |  |  |
| rb87.hyperfine_constant.8s1_2.allegrini-tg75-a | 159.2 MHz | 1.50000 | 159.395 | 0.194583 | 0.129722 | pass |  |  |
| rb87.hyperfine_constant.8s1_2.allegrini-wa-a | 159.2 MHz | 1.30000 | 159.395 | 0.194583 | 0.149679 | pass |  |  |
| rb87.hyperfine_constant.9d3_2.allegrini-bhs76b-a | 1.9 MHz | 0.0100000 | 1.64219 | -0.257806 | 25.7806 | fail |  |  |
| rb87.hyperfine_constant.9d3_2.allegrini-bhs76b-b | 0.11 MHz | 0.0300000 | 0.0904809 | -0.0195191 | 0.650635 | pass |  |  |
| rb87.hyperfine_constant.9d3_2.allegrini-otto02-a | 2.01 MHz | 0.170000 | 1.64219 | -0.367806 | 2.16356 | pass |  |  |
| rb87.hyperfine_constant.9d5_2.allegrini-bhs76b-a | -0.8 MHz | 0.150000 | -0.736760 | 0.0632404 | 0.421603 | pass |  |  |
| rb87.hyperfine_constant.9d5_2.allegrini-gkm90-a | -0.74 MHz | 0.0120000 | -0.736760 | 0.00324044 | 0.270036 | pass |  |  |
| rb87.hyperfine_constant.9d5_2.allegrini-gkm90-b | 0.16 MHz | 0.0150000 | 0.126751 | -0.0332490 | 2.21660 | pass |  |  |
| rb87.hyperfine_constant.9p3_2.allegrini-bhs76b-a | 4.05 MHz | 0.0300000 | 3.92956 | -0.120445 | 4.01482 | fail |  |  |
| rb87.hyperfine_constant.9p3_2.allegrini-bhs76b-b | 0.55 MHz | 0.0300000 | 0.540397 | -0.00960302 | 0.320101 | pass |  |  |
| rb87.hyperfine_constant.9s1_2.allegrini-otto02-a | 91.6 MHz | 4.70000 | 90.7090 | -0.891027 | 0.189580 | pass |  |  |
| rb87.hyperfine_constant.9s1_2.allegrini-sw79-a | 106 MHz | 3.00000 | 90.7090 | -15.2910 | 5.09701 | fail |  |  |
| rb87.hyperfine_constant.9s1_2.allegrini-tg75-a | 90.9 MHz | 0.800000 | 90.7090 | -0.191027 | 0.238783 | pass |  |  |

## hyperfine_splitting

N = 17, median r = 7.18555, within 1: 3 (17.6%), within 3: 5 (29.4%), within 10: 10 (58.8%).

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| hyperfine_splitting | rel 0.0148995 | 0 | 0 | 6 | 11 | 0 | — |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| rb85.hyperfine_splitting.42p1_2.cardman2022 | 72.7 kHz | 0.600000 | 69.2527 | -3.44735 | 5.74558 | info |  |  |
| rb85.hyperfine_splitting.43p1_2.cardman2022 | 65.3 kHz | 0.600000 | 64.2296 | -1.07040 | 1.78399 | info |  |  |
| rb85.hyperfine_splitting.43s1_2.ramos2019 | 241.2 kHz | 0.600000 | 255.005 | 13.8047 | 23.0078 | info |  |  |
| rb85.hyperfine_splitting.44p1_2.cardman2022 | 60.1 kHz | 0.500000 | 59.6808 | -0.419174 | 0.838347 | info |  |  |
| rb85.hyperfine_splitting.44s1_2.ramos2019 | 223 kHz | 1.00000 | 236.740 | 13.7399 | 13.7399 | info |  |  |
| rb85.hyperfine_splitting.45s1_2.ramos2019 | 211 kHz | 2.00000 | 220.179 | 9.17868 | 4.58934 | info |  |  |
| rb85.hyperfine_splitting.46p1_2.cardman2022 | 54 kHz | 1.00000 | 51.7948 | -2.20524 | 2.20524 | info |  |  |
| rb85.hyperfine_splitting.46s1_2.ramos2019 | 196 kHz | 0.400000 | 205.127 | 9.12683 | 22.8171 | info |  |  |
| rb85.hyperfine_splitting.5p1_2.rupasinghe2022 | 362.37 MHz | 0.860000 | 356.058 | -6.31165 | 7.33913 | fail |  |  |
| rb85.hyperfine_splitting.5p1_2f2-f3.datar2017 | 361.53 MHz | 0.0780000 | 356.058 | -5.47165 | 70.1494 | fail |  |  |
| rb85.hyperfine_splitting.6p1_2f2-f3.glaser2019 | 118.4 MHz | 0.460000 | 115.896 | -2.50446 | 5.44448 | fail |  |  |
| rb85.hyperfine_splitting.6s1_2.perezgalvan2008 | 717.54 MHz | 0.100000 | 720.252 | 2.71193 | 27.1193 | fail |  |  |
| rb85.hyperfine_splitting.7s1_2.gomez2004 | 282.6 MHz | 1.60000 | 283.397 | 0.796504 | 0.497815 | pass |  |  |
| rb87.hyperfine_splitting.20s1_2.tauschinsky2013 | 7782 kHz | 57.1000 | 7607.46 | -174.539 | 3.05672 | fail |  |  |
| rb87.hyperfine_splitting.21s1_2.tauschinsky2013 | 6497 kHz | 40.1000 | 6400.20 | -96.8021 | 2.41402 | pass |  |  |
| rb87.hyperfine_splitting.22s1_2.tauschinsky2013 | 5442 kHz | 61.2000 | 5435.46 | -6.53698 | 0.106813 | pass |  |  |
| rb87.hyperfine_splitting.23s1_2.tauschinsky2013 | 4780 kHz | 106.000 | 4655.28 | -124.715 | 1.17656 | pass |  |  |
| rb87.hyperfine_splitting.24s1_2.tauschinsky2013 | 4229 kHz | 281.000 | 4017.56 | -211.443 | 0.752467 | pass |  |  |
| rb87.hyperfine_splitting.5p1_2.datar2017 | 816.68 MHz | 0.0380000 | 804.448 | -12.2319 | 321.893 | fail |  |  |
| rb87.hyperfine_splitting.5p1_2.rupasinghe2022 | 815.49 MHz | 1.00000 | 804.448 | -11.0419 | 11.0419 | fail |  |  |
| rb87.hyperfine_splitting.5p1_2f2-f1.banerjee2004 | 812.29 MHz | 0.0300000 | 804.448 | -7.84194 | 261.398 | fail |  |  |
| rb87.hyperfine_splitting.5p1_2f2-f1.barwood1991 | 816.66 MHz | 0.0300000 | 804.448 | -12.2119 | 407.065 | fail |  |  |
| rb87.hyperfine_splitting.5p1_2f2-f1.neuzner2015 | 816.6 MHz | 0.200000 | 804.448 | -12.1519 | 60.7597 | info |  |  |
| rb87.hyperfine_splitting.6p1_2f1-f2.glaser2019 | 265.15 MHz | 0.460000 | 261.845 | -3.30535 | 7.18555 | fail |  |  |
| rb87.hyperfine_splitting.6s1_2.perezgalvan2008 | 1615.32 MHz | 0.160000 | 1627.30 | 11.9753 | 74.8454 | fail |  |  |
| rb87.hyperfine_splitting.7s1_2.marian2005 | 639404 kHz | 130.000 | 640290 | 885.915 | 6.81473 | fail |  |  |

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
| rb.lifetime.5p3_2.boesten1997 | 26.23 ns | 0.0600000 | 26.1758 | -0.0541811 | 0.903019 | pass |  |  |
| rb.lifetime.5p3_2.gomez2005-avg | 26.23 ns | 0.0900000 | 26.1758 | -0.0541811 | 0.602013 | pass |  |  |
| rb.lifetime.5p3_2.gutterres2002 | 26.25 ns | 0.0800000 | 26.1758 | -0.0741811 | 0.927264 | pass |  |  |
| rb.lifetime.5p3_2.simsarian1998 | 26.2 ns | 0.0900000 | 26.1758 | -0.0241811 | 0.268679 | pass |  |  |
| rb.lifetime.5p3_2.steck | 26.2348 ns | 0.00770000 | 26.1758 | -0.0589811 | 7.65989 | fail |  |  |
| rb.lifetime.5p3_2.volz1996 | 26.24 ns | 0.0400000 | 26.1758 | -0.0641811 | 1.60453 | pass |  |  |
| rb.lifetime.6d3_2.safronova2011 | 256 ns | 4.00000 | 261.634 | 5.63374 | 1.40843 | pass |  |  |
| rb.lifetime.6d3_2.vws1992 | 298 ns | 8.00000 | 261.634 | -36.3663 | 4.54578 | fail |  |  |
| rb.lifetime.6d5_2.safronova2011 | 249 ns | 5.00000 | 250.524 | 1.52428 | 0.304857 | pass |  |  |
| rb.lifetime.6p1_2.safronova2011 | 125 ns | 4.00000 | 123.271 | -1.72902 | 0.432255 | pass |  |  |
| rb.lifetime.6p3_2.safronova2011 | 112 ns | 3.00000 | 113.258 | 1.25762 | 0.419206 | pass |  |  |
| rb.lifetime.7d3_2.safronova2011 | 345 ns | 9.00000 | 338.780 | -6.22040 | 0.691155 | pass |  |  |
| rb.lifetime.7d5_2.safronova2011 | 325 ns | 22.0000 | 325.597 | 0.597406 | 0.0271548 | pass |  |  |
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
| rb.stark_polarizability.10s1_2.alpha0.walls2001 | 272.54 MHz/(kV/cm)^2 | 0.160000 | 272.049 | -0.491396 | 3.07122 | fail |  |  |
| rb.stark_polarizability.9s1_2.alpha0.fredriksson1977 | 102 MHz/(kV/cm)^2 | 9.00000 | 103.641 | 1.64062 | 0.182291 | pass |  |  |
| rb.stark_polarizability.9s1_2.alpha0.walls2001 | 103.77 MHz/(kV/cm)^2 | 0.0900000 | 103.641 | -0.129380 | 1.43756 | pass |  |  |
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

N = 45, median r = 445.329, within 1: 2 (4.4%), within 3: 12 (26.7%), within 10: 17 (37.8%).

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| transition_frequency | rel 6.77551e-8 | 45 | 0 | 0 | 0 | 0 | — |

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
| rb85.transition_frequency.5s1_2f2-6p1_2f2.glaser2019 | 710.96227673 THz | 4.50000e-7 | 710.962 | -0.000331026 | 735.613 | fail |  |  |
| rb85.transition_frequency.5s1_2f2-6p1_2f3.glaser2019 | 710.9623952 THz | 4.50000e-7 | 710.962 | -0.000333600 | 741.334 | fail |  |  |
| rb85.transition_frequency.5s1_2f2-6p3_2f1.glaser2019 | 713.285854135 THz | 1.80000e-8 | 713.286 | -0.000186250 | 10347.2 | fail |  |  |
| rb85.transition_frequency.5s1_2f2-6p3_2f2.glaser2019 | 713.285864366 THz | 1.80000e-8 | 713.286 | -0.000186654 | 10369.7 | fail |  |  |
| rb85.transition_frequency.5s1_2f2-6p3_2f3.glaser2019 | 713.285885399 THz | 1.80000e-8 | 713.286 | -0.000187069 | 10392.7 | fail |  |  |
| rb85.transition_frequency.5s1_2f3-5p1_2f3.banerjee2002 | 377106271.606 MHz | 0.0327000 | 3.77106e8 | 75.7983 | 2317.99 | fail |  |  |
| rb85.transition_frequency.5s1_2f3-6p1_2f2.glaser2019 | 710.9592422 THz | 4.50000e-7 | 710.959 | -0.000332228 | 738.285 | fail |  |  |
| rb85.transition_frequency.5s1_2f3-6p1_2f3.glaser2019 | 710.95936053 THz | 4.50000e-7 | 710.959 | -0.000334663 | 743.695 | fail |  |  |
| rb85.transition_frequency.5s1_2f3-6p3_2f2.glaser2019 | 713.282822529 THz | 1.60000e-8 | 713.283 | -0.000180549 | 11284.3 | fail |  |  |
| rb85.transition_frequency.5s1_2f3-6p3_2f3.glaser2019 | 713.282843436 THz | 1.60000e-8 | 713.283 | -0.000180839 | 11302.4 | fail |  |  |
| rb85.transition_frequency.5s1_2f3-6p3_2f4.glaser2019 | 713.282882547 THz | 1.60000e-8 | 713.283 | -0.000181488 | 11343.0 | fail |  |  |
| rb87.transition_frequency.5s1_2-5p1_2.steck | 377.10746338 THz | 1.10000e-8 | 377.107 | 1.05467e-7 | 9.58791 | fail | -2739.74 | n/a |
| rb87.transition_frequency.5s1_2f1-6p1_2f1.glaser2019 | 710.9648073 THz | 4.50000e-7 | 710.964 | -0.000455611 | 1012.47 | fail |  |  |
| rb87.transition_frequency.5s1_2f1-6p1_2f2.glaser2019 | 710.96507276 THz | 4.50000e-7 | 710.965 | -0.000459227 | 1020.50 | fail |  |  |
| rb87.transition_frequency.5s1_2f1-6p3_2f0.glaser2019 | 713.288419955 THz | 2.00000e-8 | 713.288 | -0.000310813 | 15540.7 | fail |  |  |
| rb87.transition_frequency.5s1_2f1-6p3_2f1.glaser2019 | 713.288442281 THz | 2.00000e-8 | 713.288 | -0.000309655 | 15482.7 | fail |  |  |
| rb87.transition_frequency.5s1_2f1-6p3_2f2.glaser2019 | 713.28849397 THz | 2.00000e-8 | 713.288 | -0.000310585 | 15529.3 | fail |  |  |
| rb87.transition_frequency.5s1_2f1-7s1_2f1.marian2005 | 788800964199 kHz | 122.000 | 7.88801e11 | -54330.2 | 445.329 | fail |  |  |
| rb87.transition_frequency.5s1_2f2-5p1_2f2.banerjee2002 | 377105205.093 MHz | 0.0350000 | 3.77105e8 | -2.94549 | 84.1569 | fail |  |  |
| rb87.transition_frequency.5s1_2f2-5p1_2f2.marian2005-1ph | 377105206563 kHz | 184.000 | 3.77105e11 | -4415.49 | 23.9972 | fail |  |  |
| rb87.transition_frequency.5s1_2f2-5p1_2f2.marian2005-2ph | 377105206939 kHz | 179.000 | 3.77105e11 | -4791.49 | 26.7681 | fail |  |  |
| rb87.transition_frequency.5s1_2f2-5p3_2f3.marian2005-1ph | 384228115271 kHz | 87.0000 | 3.84228e11 | -3124.22 | 35.9106 | fail |  |  |
| rb87.transition_frequency.5s1_2f2-5p3_2f3.marian2005-2ph | 384228115309 kHz | 63.0000 | 3.84228e11 | -3162.22 | 50.1940 | fail |  |  |
| rb87.transition_frequency.5s1_2f2-6p1_2f1.glaser2019 | 710.95797053 THz | 4.50000e-7 | 710.958 | -0.000453524 | 1007.83 | fail |  |  |
| rb87.transition_frequency.5s1_2f2-6p1_2f2.glaser2019 | 710.95823892 THz | 4.50000e-7 | 710.958 | -0.000460069 | 1022.38 | fail |  |  |
| rb87.transition_frequency.5s1_2f2-6p3_2f1.glaser2019 | 713.281601641 THz | 1.60000e-8 | 713.281 | -0.000303697 | 18981.1 | fail |  |  |
| rb87.transition_frequency.5s1_2f2-6p3_2f2.glaser2019 | 713.281653455 THz | 1.60000e-8 | 713.281 | -0.000304753 | 19047.0 | fail |  |  |
| rb87.transition_frequency.5s1_2f2-6p3_2f3.glaser2019 | 713.281740464 THz | 1.60000e-8 | 713.281 | -0.000306148 | 19134.2 | fail |  |  |
| rb87.transition_frequency.5s1_2f2-7s1_2f2.marian2005 | 788794768921 kHz | 44.0000 | 7.88795e11 | -53444.9 | 1214.66 | fail |  |  |

## tuneout_wavelength

N = 1, median r = 27.6163, within 1: 0, within 3: 0, within 10: 0.

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| tuneout_wavelength | rel 1.11859e-6 | 0 | 1 | 0 | 0 | 0 | — |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| rb87.tuneout_wavelength.5s1_2f2.leonard2015 | 790.032388 nm | 3.20000e-5 | 790.032 | -0.000883721 | 27.6163 | fail |  |  |
| rb87.tuneout_wavelength.5s1_2f2.leonard2015-theory | 790.0312 nm | 0.000700000 | 790.032 | 0.000304279 | 0.434684 | info |  |  |

## Coverage

| Quantity | Measured or derived | Mapped | Skipped | Not available | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| forster_defect | 6 | 6 | 0 |  | abs 3.13171 MHz | — | — | — | — | — | 0 |
| g_factor | 4 | 2 | 0 |  | rel 5.34964e-6 | 0 | 2 | 0 | 0 | 0 | — |
| hyperfine_constant | 272 | 268 | 0 |  | rel 0.0466655 | 0 | 0 | 48 | 109 | 89 | — |
| hyperfine_splitting | 32 | 26 | 0 |  | rel 0.0148995 | 0 | 0 | 6 | 11 | 0 | — |
| ionization_energy | 11 | 3 | 0 |  | rel 2.21989e-8 | 3 | 0 | 0 | 0 | 0 | — |
| isotope_shift | 9 | 5 | 0 | 2 rows | abs 10.2759 MHz | — | — | — | — | — | 0 |
| lifetime | 97 | 78 | 0 |  | rel 0.0368449 | 0 | 0 | 22 | 45 | 11 | — |
| polarizability | 22 | 10 | 0 |  | rel 0.00136209 | 0 | 0 | 8 | 2 | 0 | — |
| quantum_defect | 61 | 12 | 0 |  | rel n/a | 0 | 0 | 0 | 0 | 0 | — |
| reduced_e1 | 11 | 2 | 0 |  | rel 0.00156774 | 0 | 0 | 2 | 0 | 0 | — |
| stark_polarizability | 20 | 6 | 0 |  | rel 0.00185796 | 0 | 0 | 4 | 2 | 0 | — |
| transition_frequency | 191 | 46 | 0 |  | rel 6.77551e-8 | 45 | 0 | 0 | 0 | 0 | — |
| tuneout_wavelength | 5 | 1 | 0 | 3 rows | rel 1.11859e-6 | 0 | 1 | 0 | 0 | 0 | — |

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
