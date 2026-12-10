17 judged: 4 pass, 13 fail, 0 no answer. 2 shown for information. 56 not yet mapped.

Median miss is the absolute error divided by the reference magnitude (rel) for judged answers with a nonzero reference, or the absolute error in each printed unit (abs) for quantities listed in [the miss policy](../../tools/ground_truth_miss.json).

## c6

N = 0, median r = n/a, within 1: 0, within 3: 0, within 10: 0.

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| c6 | rel n/a | 0 | 0 | 0 | 0 | 0 |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| ca40.c6.1s0_1s0.allard | 1.0023 x10^7 cm^-1 A^6 | n/a | 2.53332e-7 | -1.00230 | n/a | info |  |  |
| ca40.c6.1s0_1s0.pachomow2017 | 1.0348 x10^7 cm^-1 A^6 | n/a | 2.53332e-7 | -1.03480 | n/a | info |  |  |

## radiative_lifetime

N = 11, median r = 4.95466, within 1: 2 (18.2%), within 3: 4 (36.4%), within 10: 6 (54.5%).

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lifetime | rel 0.291451 | 0 | 0 | 0 | 4 | 7 |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| ca.lifetime.3d4s_1d2.husain1986 | 1.71 x10^6 ns | 0.0300000 | 2.81081 | 1.10081 | 36.6937 | fail |  |  |
| ca.lifetime.3d4s_1d2.pasternack1980 | 2.3 x10^6 ns | 0.500000 | 2.81081 | 0.510812 | 1.02162 | pass |  |  |
| ca.lifetime.4s4d_3d1.jonsson1984 | 13 ns | 0.500000 | 18.3976 | 5.39757 | 10.7951 | fail |  |  |
| ca.lifetime.4s4d_3d2.jonsson1984 | 13 ns | 0.500000 | 18.4555 | 5.45545 | 10.9109 | fail |  |  |
| ca.lifetime.4s4d_3d3.jonsson1984 | 13 ns | 0.500000 | 18.5876 | 5.58758 | 11.1752 | fail |  |  |
| ca.lifetime.4s4p_1p1.salumbides2011_mean | 4.6 ns | 0.140000 | 4.65438 | 0.0543822 | 0.388444 | pass |  |  |
| ca.lifetime.4s4p_3p1.drozdowski1997 | 3.4 x10^5 ns | 0.200000 | 4.39093 | 0.990932 | 4.95466 | fail |  |  |
| ca.lifetime.4s8s_3s1.hansen1983 | 118.3 ns | 6.30000 | 200.012 | 81.7123 | 12.9702 | fail |  |  |
| ca40.lifetime.4s4p_1p1.zinner2000 | 4.535 ns | 0.0280000 | 4.65438 | 0.119382 | 4.26365 | fail | n/a | n/a |
| ca40.lifetime.4s4p_3p1.degenhardt2005 | 425 us | 10.0000 | 439.093 | 14.0932 | 1.40932 | pass |  |  |
| ca40.lifetime.4s4p_3p1.degenhardt2005_fig15 | 430 us | 10.0000 | 439.093 | 9.09325 | 0.909325 | pass |  |  |

## transition_frequency

N = 6, median r = 291849, within 1: 0, within 3: 0, within 10: 0.

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| transition_frequency | abs 2.31837e7 Hz, 191.250 MHz, 230011 kHz | — | — | — | — | — |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| ca40.transition_frequency.1s0-1p1.salumbides2011 | 709078373.01 MHz | 0.350000 | 7.09078e8 | -137.658 | 393.308 | fail | -393.40 | n/a |
| ca40.transition_frequency.1s0-3p1.udem2001 | 455986240494158 Hz | 26.0000 | 4.55986e14 | -2.31837e7 | 891680 | fail | -892439.05 | n/a |
| ca40.transition_frequency.1s0-3p1.udem2001_hggap | 455986240494143 Hz | 40.0000 | 4.55986e14 | -2.31837e7 | 579591 | fail | -580085.01 | n/a |
| ca40.transition_frequency.1s0-3p1.wilpers2007 | 455986240494135.8 Hz | 3.40000 | 4.55986e14 | -2.31837e7 | 6.81872e6 | fail | -6824527.37 | n/a |
| ca40.transition_frequency.4s4p_3p1-4s5s_3s1.stalnaker2007 | 489544285713 kHz | 56.0000 | 4.89544e11 | -230011 | 4107.33 | fail | -4107.71 | n/a |
| ca40.transition_frequency.4s4p_3p2-4s5s_3s1.stalnaker2007 | 486370098 MHz | 9.00000 | 4.86370e8 | -244.843 | 27.2048 | fail | -27.21 | n/a |

## Coverage

| Quantity | Measured or derived | Mapped | Skipped | Not available | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| c3 | 1 | 0 | 0 |  | rel n/a | 0 | 0 | 0 | 0 | 0 |
| c6 | 2 | 2 | 0 |  | rel n/a | 0 | 0 | 0 | 0 | 0 |
| decay_rate | 1 | 0 | 0 |  | rel n/a | 0 | 0 | 0 | 0 | 0 |
| hyperfine_constant | 10 | 0 | 0 | 10 rows | abs n/a | — | — | — | — | — |
| ionization_energy | 4 | 0 | 0 |  | rel n/a | 0 | 0 | 0 | 0 | 0 |
| isotope_shift | 15 | 0 | 0 |  | abs n/a | — | — | — | — | — |
| level_energy | 35 | 0 | 0 |  | abs n/a | — | — | — | — | — |
| lifetime | 17 | 11 | 0 |  | rel 0.291451 | 0 | 0 | 0 | 4 | 7 |
| linewidth | 2 | 0 | 0 |  | rel n/a | 0 | 0 | 0 | 0 | 0 |
| magic_wavelength | 3 | 0 | 0 |  | abs n/a | — | — | — | — | — |
| other:ac_stark_coefficient | 1 | 0 | 0 |  | abs n/a | — | — | — | — | — |
| other:dc_stark_shift_rate | 1 | 0 | 0 |  | rel n/a | 0 | 0 | 0 | 0 | 0 |
| other:einstein_a_multiplet | 6 | 0 | 0 |  | rel n/a | 0 | 0 | 0 | 0 | 0 |
| other:molecular_binding_energy | 4 | 0 | 0 |  | rel n/a | 0 | 0 | 0 | 0 | 0 |
| other:quadratic_zeeman_coefficient | 1 | 0 | 0 |  | rel n/a | 0 | 0 | 0 | 0 | 0 |
| polarizability | 7 | 0 | 0 |  | abs n/a | — | — | — | — | — |
| quantum_defect | 23 | 0 | 0 |  | abs n/a | — | — | — | — | — |
| scattering_length | 1 | 0 | 0 |  | rel n/a | 0 | 0 | 0 | 0 | 0 |
| transition_frequency | 11 | 6 | 0 |  | abs 2.31837e7 Hz, 191.250 MHz, 230011 kHz | — | — | — | — | — |

## Skip reasons


## Why rows are unavailable

- `ca43.hyperfine_constant.3d4s_1d2_a.tang2025`. The magnetic-dipole calculation requires one valence electron
- `ca43.hyperfine_constant.3d4s_1d2_b.tang2025`. The magnetic-dipole calculation requires one valence electron
- `ca43.hyperfine_constant.4s4p_1p1_a.nortershauser1998`. The magnetic-dipole calculation requires one valence electron
- `ca43.hyperfine_constant.4s4p_1p1_b.nortershauser1998`. The magnetic-dipole calculation requires one valence electron
- `ca43.hyperfine_constant.4s4p_3p1_a.tang2025`. The magnetic-dipole calculation requires one valence electron
- `ca43.hyperfine_constant.4s4p_3p1_b.tang2025`. The magnetic-dipole calculation requires one valence electron
- `ca43.hyperfine_constant.4s4p_3p2_a.tang2025`. The magnetic-dipole calculation requires one valence electron
- `ca43.hyperfine_constant.4s4p_3p2_b.tang2025`. The magnetic-dipole calculation requires one valence electron
- `ca43.hyperfine_constant.4s5p_1p1_a.mortensen2004`. The magnetic-dipole calculation requires one valence electron
- `ca43.hyperfine_constant.4s5p_1p1_b.mortensen2004`. The magnetic-dipole calculation requires one valence electron
