29 judged: 0 pass, 27 fail, 2 no answer. 1 shown for information. 11 not yet mapped.

Median miss is the absolute error divided by the reference magnitude (rel) for judged answers with a nonzero reference. The five bands count relative misses. Quantities listed in [the miss policy](../../tools/ground_truth_miss.json) use the absolute error in one common unit (abs). Other units counts judged answers excluded from the absolute median because their units could not be converted.

## hyperfine_splitting

N = 6, median r = 3872.97, within 1: 0, within 3: 0, within 10: 0.

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| hyperfine_splitting | rel 0.000202011 | 0 | 1 | 5 | 0 | 0 | — |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| h1.hyperfine_splitting.1s_1_2.ramsey1993 | 1420405751.768 Hz | 0.00100000 | 1.42032e9 | -89251.4 | 8.92514e7 | fail |  |  |
| h1.hyperfine_splitting.2s_1_2.bullis2023 | 177556838.87 Hz | 0.850000 | 1.77521e8 | -35870.7 | 42200.8 | fail |  |  |
| h1.hyperfine_splitting.2s_1_2.heberle1956 | 177556860 Hz | 50.0000 | 1.77521e8 | -35891.8 | 717.837 | fail |  |  |
| h1.hyperfine_splitting.2s_1_2.kolachevsky2004 | 177556860 Hz | 15.0000 | 1.77521e8 | -35891.8 | 2392.79 | fail |  |  |
| h1.hyperfine_splitting.2s_1_2.kolachevsky2009 | 177556834.3 Hz | 6.70000 | 1.77521e8 | -35866.1 | 5353.15 | fail |  |  |
| h1.hyperfine_splitting.2s_1_2.rothery2000 | 177556785 Hz | 29.0000 | 1.77521e8 | -35816.8 | 1235.06 | fail |  |  |

## isotope_shift

N = 0, median r = n/a, within 1: 0, within 3: 0, within 10: 0.

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| isotope_shift | abs n/a | — | — | — | — | — | 0 |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| h2.isotope_shift.1s_1_2-2s_1_2.d_minus_h.parthey2010 | 670994334.606 kHz | 0.0150000 | n/a | n/a | n/a | info |  |  |

## transition_frequency

N = 21, median r = 6.27709e6, within 1: 0 (0.0%), within 3: 0 (0.0%), within 10: 0 (0.0%).

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| transition_frequency | rel 1.57767e-5 | 0 | 16 | 0 | 0 | 5 | — |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| h1.transition_frequency.1s_1_2-2s_1_2.matveev2013 | 2466061413187.018 kHz | 0.0110000 | 2.46604e12 | -2.29895e7 | 2.08996e9 | fail | -1881405.01 | -2089954548.38 |
| h1.transition_frequency.1s_1_2-2s_1_2.parthey2011 | 2466061413187.035 kHz | 0.0100000 | 2.46604e12 | -2.29895e7 | 2.29895e9 | fail | -2069547.22 | -2298950004.93 |
| h1.transition_frequency.1s_1_2-2s_1_2.parthey2011.primary | 2466061413187035 Hz | 10.0000 | 2.46604e15 | -2.29895e10 | 2.29895e9 | fail | -2069547.20 | -2298950004.90 |
| h1.transition_frequency.1s_1_2-3s_1_2.fleurbaey2018 | 2922743278671.5 kHz | 2.60000 | 2.92271e12 | -3.10728e7 | 1.19511e7 | fail | -9720.91 | -11951084.71 |
| h1.transition_frequency.1s_1_2-3s_1_2.fleurbaey2018.mean | 2922743278671.5 kHz | 2.60000 | 2.92271e12 | -3.10728e7 | 1.19511e7 | fail | -9720.91 | -11951084.71 |
| h1.transition_frequency.1s_1_2-3s_1_2.fleurbaey2018.session2013 | 2922743278671.6 kHz | 2.80000 | 2.92271e12 | -3.10728e7 | 1.10974e7 | fail | -9026.60 | -11097435.84 |
| h1.transition_frequency.1s_1_2-3s_1_2.fleurbaey2018.session2017 | 2922743278671 kHz | 4.90000 | 2.92271e12 | -3.10728e7 | 6.34140e6 | fail | -5157.93 | -6341391.79 |
| h1.transition_frequency.1s_1_2-3s_1_2.grinin2020 | 2922743278665.79 kHz | 0.720000 | 2.92271e12 | -3.10728e7 | 4.31567e7 | fail | -35095.36 | -43156686.87 |
| h1.transition_frequency.1s_1_2_f1-3s_1_2_f1.grinin2020 | 2922742936716.72 kHz | 0.720000 | 2.92271e12 | -3.10728e7 | 4.31567e7 | fail |  |  |
| h1.transition_frequency.2p_1_2-2s_1_2.bezginov2019 | 1057829.8 kHz | 3.20000 | 0.00000 | -1.05783e6 | 330572 | fail | 390.47 | -330571.81 |
| h1.transition_frequency.2p_1_2-2s_1_2.lundeen1981 | 1057845 kHz | 9.00000 | 0.00000 | -1.05784e6 | 117538 | fail | 137.14 | -117538.33 |
| h1.transition_frequency.2p_1_2-2s_1_2.newton1979 | 1057862 kHz | 20.0000 | 0.00000 | -1.05786e6 | 52893.1 | fail | 60.86 | -52893.10 |
| h1.transition_frequency.2s_1_2-12d_3_2.schwob1999 | 799191710472.7 kHz | 9.40000 | 7.99179e11 | -1.25917e7 | 1.33954e6 | fail | -34243.83 | -1339540.98 |
| h1.transition_frequency.2s_1_2-12d_5_2.schwob1999 | 799191727403.7 kHz | 7.00000 | 7.99179e11 | -1.26086e7 | 1.80123e6 | fail | -48403.29 | -1801230.89 |
| h1.transition_frequency.2s_1_2-2p_3_2.hagley1994 | 9911200 kHz | 12.0000 | 0.00000 | -9.91120e6 | 825933 | fail | 11.49 | -825933.33 |
| h1.transition_frequency.2s_1_2-8d_3_2.debeauvoir1997 | 770649504450 kHz | 8.30000 | 7.70637e11 | -1.24971e7 | 1.50567e6 | fail | -27379.83 | -1505668.41 |
| h1.transition_frequency.2s_1_2-8d_5_2.brandt2022 | 770649561570.9 kHz | 2.00000 | 7.70637e11 | -1.25542e7 | 6.27709e6 | fail | -142186.76 | -6277084.36 |
| h1.transition_frequency.2s_1_2-8d_5_2.brandt2022.primary | 770649561570.9 kHz | 2.00000 | 7.70637e11 | -1.25542e7 | 6.27709e6 | fail | -142186.76 | -6277084.36 |
| h1.transition_frequency.2s_1_2-8d_5_2.debeauvoir1997 | 770649561584.2 kHz | 6.40000 | 7.70637e11 | -1.25542e7 | 1.96159e6 | fail | -44435.44 | -1961590.94 |
| h1.transition_frequency.2s_1_2-8s_1_2.debeauvoir1997 | 770649350012 kHz | 8.60000 | 7.70637e11 | -1.23426e7 | 1.43519e6 | fail | -8466.82 | -1435187.19 |
| h1.transition_frequency.2s_1_2_f0-2p_1_2_f1.bezginov2019 | 909.8717 MHz | 0.00320000 | 147.946 | -761.926 | 238102 | fail |  |  |
| h1.transition_frequency.2s_1_2_f0-4p_1_2_f1.beyer2017 | 616520152555.1 kHz | 3.00000 | n/a | n/a | n/a | no_answer |  |  |
| h1.transition_frequency.2s_1_2_f0-4p_3_2_f1.beyer2017 | 616521519990.8 kHz | 3.00000 | n/a | n/a | n/a | no_answer |  |  |

## Coverage

| Quantity | Measured or derived | Mapped | Skipped | Not available | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| hyperfine_splitting | 7 | 6 | 0 |  | rel 0.000202011 | 0 | 1 | 5 | 0 | 0 | — |
| isotope_shift | 1 | 1 | 0 |  | abs n/a | — | — | — | — | — | 0 |
| transition_frequency | 29 | 23 | 0 |  | rel 1.57767e-5 | 0 | 16 | 0 | 0 | 5 | — |

Unmapped quantities: 3. Unmapped measured rows: 9.

## Skip reasons


## No answer reasons

- `h1.transition_frequency.2s_1_2_f0-4p_1_2_f1.beyer2017`. Error: no hyperfine constant for this state; give the state without F for the centre of gravity (4P1/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy -0.03107 Ha, probability 1.533e-3))
- `h1.transition_frequency.2s_1_2_f0-4p_3_2_f1.beyer2017`. Error: no hyperfine constant for this state; give the state without F for the centre of gravity (4P3/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy -0.03107 Ha, probability 1.533e-3))
- `h2.isotope_shift.1s_1_2-2s_1_2.d_minus_h.parthey2010`. Error: no isotope-shift rows remain in the fit
