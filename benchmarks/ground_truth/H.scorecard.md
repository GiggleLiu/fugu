30 judged: 17 pass, 13 fail, 0 no answer. 0 shown for information. 11 not yet mapped.

Median miss is the absolute error divided by the reference magnitude (rel) for judged answers with a nonzero reference. The five bands count relative misses. Quantities listed in [the miss policy](../../tools/ground_truth_miss.json) use the absolute error in one common unit (abs). Other units counts judged answers excluded from the absolute median because their units could not be converted.

## hyperfine_splitting

N = 6, median r = 2729.95, within 1: 0, within 3: 0, within 10: 0.

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| hyperfine_splitting | rel 0.000142383 | 0 | 1 | 5 | 0 | 0 | — |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| h1.hyperfine_splitting.1s_1_2.ramsey1993 | 1420405751.768 Hz | 0.00100000 | 1.42034e9 | -66831.7 | 6.68317e7 | fail |  |  |
| h1.hyperfine_splitting.2s_1_2.bullis2023 | 177556838.87 Hz | 0.850000 | 1.77532e8 | -25283.3 | 29745.1 | fail |  |  |
| h1.hyperfine_splitting.2s_1_2.heberle1956 | 177556860 Hz | 50.0000 | 1.77532e8 | -25304.4 | 506.089 | fail |  |  |
| h1.hyperfine_splitting.2s_1_2.kolachevsky2004 | 177556860 Hz | 15.0000 | 1.77532e8 | -25304.4 | 1686.96 | fail |  |  |
| h1.hyperfine_splitting.2s_1_2.kolachevsky2009 | 177556834.3 Hz | 6.70000 | 1.77532e8 | -25278.7 | 3772.95 | fail |  |  |
| h1.hyperfine_splitting.2s_1_2.rothery2000 | 177556785 Hz | 29.0000 | 1.77532e8 | -25229.4 | 869.981 | fail |  |  |

## isotope_shift

N = 1, median r = 4.47114, within 1: 0, within 3: 0, within 10: 1.

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| isotope_shift | abs 6.70670e-5 MHz | — | — | — | — | — | 0 |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| h2.isotope_shift.1s_1_2-2s_1_2.d_minus_h.parthey2010 | 670994334.606 kHz | 0.0150000 | 6.70994e8 | -0.0670670 | 4.47114 | fail |  |  |

## transition_frequency

N = 23, median r = 1.41476, within 1: 7 (30.4%), within 3: 17 (73.9%), within 10: 20 (87.0%).

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| transition_frequency | rel 6.87233e-12 | 20 | 3 | 0 | 0 | 0 | — |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| h1.transition_frequency.1s_1_2-2s_1_2.matveev2013 | 2466061413187.018 kHz | 0.0110000 | 2.46606e12 | 1.40039 | 127.308 | fail | -1881405.01 | -2089954548.38 |
| h1.transition_frequency.1s_1_2-2s_1_2.parthey2011 | 2466061413187.035 kHz | 0.0100000 | 2.46606e12 | 1.38330 | 138.330 | fail | -2069547.22 | -2298950004.93 |
| h1.transition_frequency.1s_1_2-2s_1_2.parthey2011.primary | 2466061413187035 Hz | 10.0000 | 2.46606e15 | 1383.50 | 138.350 | fail | -2069547.20 | -2298950004.90 |
| h1.transition_frequency.1s_1_2-3s_1_2.fleurbaey2018 | 2922743278671.5 kHz | 2.60000 | 2.92274e12 | -5.48389 | 2.10919 | pass | -9720.91 | -11951084.71 |
| h1.transition_frequency.1s_1_2-3s_1_2.fleurbaey2018.mean | 2922743278671.5 kHz | 2.60000 | 2.92274e12 | -5.48389 | 2.10919 | pass | -9720.91 | -11951084.71 |
| h1.transition_frequency.1s_1_2-3s_1_2.fleurbaey2018.session2013 | 2922743278671.6 kHz | 2.80000 | 2.92274e12 | -5.58398 | 1.99428 | pass | -9026.60 | -11097435.84 |
| h1.transition_frequency.1s_1_2-3s_1_2.fleurbaey2018.session2017 | 2922743278671 kHz | 4.90000 | 2.92274e12 | -4.98389 | 1.01712 | pass | -5157.93 | -6341391.79 |
| h1.transition_frequency.1s_1_2-3s_1_2.grinin2020 | 2922743278665.79 kHz | 0.720000 | 2.92274e12 | 0.226074 | 0.313992 | pass | -35095.36 | -43156686.87 |
| h1.transition_frequency.1s_1_2_f1-3s_1_2_f1.grinin2020 | 2922742936716.72 kHz | 0.720000 | 2.92274e12 | 0.132324 | 0.183784 | pass |  |  |
| h1.transition_frequency.2p_1_2-2s_1_2.bezginov2019 | 1057829.8 kHz | 3.20000 | 1.05783e6 | 2.46713 | 0.770977 | pass | 390.47 | -330571.81 |
| h1.transition_frequency.2p_1_2-2s_1_2.lundeen1981 | 1057845 kHz | 9.00000 | 1.05783e6 | -12.7329 | 1.41476 | pass | 137.14 | -117538.33 |
| h1.transition_frequency.2p_1_2-2s_1_2.newton1979 | 1057862 kHz | 20.0000 | 1.05783e6 | -29.7329 | 1.48664 | pass | 60.86 | -52893.10 |
| h1.transition_frequency.2s_1_2-12d_3_2.schwob1999 | 799191710472.7 kHz | 9.40000 | 7.99192e11 | -5.49231 | 0.584288 | pass | -34243.83 | -1339540.98 |
| h1.transition_frequency.2s_1_2-12d_5_2.schwob1999 | 799191727403.7 kHz | 7.00000 | 7.99192e11 | -9.34839 | 1.33548 | pass | -48403.29 | -1801230.89 |
| h1.transition_frequency.2s_1_2-2p_3_2.hagley1994 | 9911200 kHz | 12.0000 | 9.91121e6 | 9.26224 | 0.771854 | pass | 11.49 | -825933.33 |
| h1.transition_frequency.2s_1_2-8d_3_2.debeauvoir1997 | 770649504450 kHz | 8.30000 | 7.70650e11 | -14.6941 | 1.77037 | pass | -27379.83 | -1505668.41 |
| h1.transition_frequency.2s_1_2-8d_5_2.brandt2022 | 770649561570.9 kHz | 2.00000 | 7.70650e11 | -6.44348 | 3.22174 | fail | -142186.76 | -6277084.36 |
| h1.transition_frequency.2s_1_2-8d_5_2.brandt2022.primary | 770649561570.9 kHz | 2.00000 | 7.70650e11 | -6.44348 | 3.22174 | fail | -142186.76 | -6277084.36 |
| h1.transition_frequency.2s_1_2-8d_5_2.debeauvoir1997 | 770649561584.2 kHz | 6.40000 | 7.70650e11 | -19.7434 | 3.08491 | fail | -44435.44 | -1961590.94 |
| h1.transition_frequency.2s_1_2-8s_1_2.debeauvoir1997 | 770649350012 kHz | 8.60000 | 7.70649e11 | -9.84778 | 1.14509 | pass | -8466.82 | -1435187.19 |
| h1.transition_frequency.2s_1_2_f0-2p_1_2_f1.bezginov2019 | 909.8717 MHz | 0.00320000 | 909.872 | 0.000167509 | 0.0523464 | pass |  |  |
| h1.transition_frequency.2s_1_2_f0-4p_1_2_f1.beyer2017 | 616520152555.1 kHz | 3.00000 | 6.16520e11 | 3.21619 | 1.07206 | pass |  |  |
| h1.transition_frequency.2s_1_2_f0-4p_3_2_f1.beyer2017 | 616521519990.8 kHz | 3.00000 | 6.16522e11 | -0.0974121 | 0.0324707 | pass |  |  |

## Coverage

| Quantity | Measured or derived | Mapped | Skipped | Not available | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| hyperfine_splitting | 7 | 6 | 0 |  | rel 0.000142383 | 0 | 1 | 5 | 0 | 0 | — |
| isotope_shift | 1 | 1 | 0 |  | abs 6.70670e-5 MHz | — | — | — | — | — | 0 |
| transition_frequency | 29 | 23 | 0 |  | rel 6.87233e-12 | 20 | 3 | 0 | 0 | 0 | — |

Unmapped quantities: 3. Unmapped measured rows: 9.

## Skip reasons

