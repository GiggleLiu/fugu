| 24Mg referee row | Reference | σ | Calculated | Δ (%) | Δ/σ | Gate | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| mg_1s0_1p1 (e a₀) | 4.12 | n/a | 4.03102572 | -2.15957 | n/a | 3% | pass |
| mg_1s0_3p1 (e a₀) | 0.00561 | n/a | 0.0055958439 | -0.25234 | n/a | report | reported |

| 40Ca referee row | Reference | σ | Calculated | Δ (%) | Δ/σ | Gate | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ca_1s0_1p1 (e a₀) | 4.94 | n/a | 4.90322995 | -0.74433 | n/a | 3% | pass |
| ca_1s0_3p1 (e a₀) | 0.0315 | n/a | 0.0309565396 | -1.72527 | n/a | report | reported |

| 88Sr referee row | Reference | σ | Calculated | Δ (%) | Δ/σ | Gate | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| sr_1s0_1p1 (e a₀) | 5.252 | 0.006 | 5.25557025 | +0.06798 | +0.595 | 3% | pass |
| sr_1s0_3p1 (e a₀) | 0.15102 | 0.00015 | 0.149326219 | -1.12156 | -11.292 | 20% | pass |
| sr_3s1_tau (ns) | 13.89 | 0.21 | 14.1718336 | +2.02904 | +1.342 | 5% | pass |
| sr_3s1_beta ³P₀ | 0.1161 | 0.001 | 0.116554134 | +0.39116 | +0.454 | report | reported |
| sr_3s1_beta ³P₁ | 0.3405 | 0.0024 | 0.341271383 | +0.22654 | +0.321 | report | reported |
| sr_3s1_beta ³P₂ | 0.5432 | 0.0025 | 0.542048892 | -0.21191 | -0.460 | report | reported |
| sr_1d2_tau (µs) | 412 | 10 | 319.432345 | -22.46788 | -9.257 | report | reported |
| sr_1p1_1d2 Okamoto (s⁻¹) | 5300 | 500 | 8000.22274 | +50.94760 | +5.400 | report | reported |
| sr_1p1_1d2 Cooper (s⁻¹) | 9250 | 400 | 8000.22274 | -13.51111 | -3.124 | report | reported |
| sr_1p1_1d2 inverse branch Okamoto | 36000 | 3000 | 23822.5511 | -33.82625 | -4.059 | report | reported |
| sr_1p1_1d2 inverse branch Cooper | 20500 | 900 | 23822.5511 | +16.20757 | +3.692 | report | reported |
| sr_1d2_beta Okamoto | 0.177 | 0.004 | 0.182541437 | +3.13076 | +1.385 | report | reported |
| sr_1d2_beta theory | 0.196 | 0.056 | 0.182541437 | -6.86661 | -0.240 | report | reported |

| 138Ba referee row | Reference | σ | Calculated | Δ (%) | Δ/σ | Gate | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ba_1s0_1p1 (e a₀) | 5.47 | n/a | 5.3682662 | -1.85985 | n/a | 3% | pass |
| ba_1s0_3p1 (e a₀) | 0.517 | n/a | 0.488232167 | -5.56438 | n/a | report | reported |

| Gated class | Frozen rows | Scored rows | RMS of scored relative deviations | Full-class RMS |
| --- | --- | --- | --- | --- |
| Resonance E1 | 4 | 4 | 1.473214% | 1.473214% |
| Intercombination E1 | 1 | 1 | 1.121561% | 1.121561% |
| ³S₁ lifetime | 1 | 1 | 2.029040% | 2.029040% |

| Rate or comparison | Convention |
| --- | --- |
| Δ | Calculated minus reference. Relative deviations use the reference as denominator. |
| Einstein A | Measured catalog wavenumber and the compute_lifetime prefactor. Each total sums all E1-allowed lower labelled states. |
| sr_3s1_tau and branching | 5_3P0, 5_3P1, 5_3P2 and 5_1P1 enter the total. |
| sr_1d2_tau and branching | 5_3P1 and 5_3P2 enter the E1 total. E2 decay to the ground state is neglected. |
| sr_1p1_1d2 and sr_1d2_beta | Separate comparisons for both published values. Source confirmation flagged in the referee. |

| Sr run (R, spans, orbitals) | Catalog | RPA | CLI wall (s) | Maximum resident set size (bytes) | Data |
| --- | --- | --- | --- | --- | --- |
| 26, 36, 12 | 88Sr | static | 46 | 1788870656 | [sr-26-36-12-labelled.json](data/sr-26-36-12-labelled.json) |
| 26, 36, 12 | none | static | 54 | 2480701440 | [sr-26-36-12-all.json](data/sr-26-36-12-all.json) |
| 26, 36, 12 | 88Sr | transition | 71 | 1342652416 | [sr-26-36-12-rpa-transition.json](data/sr-26-36-12-rpa-transition.json) |
| 34, 44, 14 | 88Sr | static | 98 | 1618853888 | [sr-34-44-14-labelled.json](data/sr-34-44-14-labelled.json) |
| 34, 44, 14 | none | static | 71 | 1994948608 | [sr-34-44-14-all.json](data/sr-34-44-14-all.json) |
| 42, 52, 16 | 88Sr | static | 113 | 2054635520 | [sr-42-52-16-labelled.json](data/sr-42-52-16-labelled.json) |
| 42, 52, 16 | none | static | 99 | 2349301760 | [sr-42-52-16-all.json](data/sr-42-52-16-all.json) |

Runs were made one at a time on 8 cores with `/usr/bin/time -l`. Wall time includes process start and JSON output.

| Sr CI excitation energy (cm⁻¹) | Catalog | 26/36/12 | 34/44/14 | 42/52/16 | 42/52/16 minus catalog |
| --- | --- | --- | --- | --- | --- |
| 5_1S0 | 0.0 | 0.000 | 0.000 | 0.000 | +0.0 |
| 5_3P0 | 14317.507 | 14076.429 | 14085.604 | 14081.144 | -236.4 |
| 5_3P1 | 14504.334 | 14261.526 | 14267.183 | 14263.140 | -241.2 |
| 5_3P2 | 14898.545 | 14649.568 | 14647.421 | 14644.364 | -254.2 |
| 4_3D1 | 18159.04 | 17852.919 | 17913.396 | 17954.937 | -204.1 |
| 4_3D2 | 18218.784 | 17893.690 | 17953.549 | 17994.847 | -223.9 |
| 4_3D3 | 18319.261 | 18010.950 | 18071.038 | 18112.527 | -206.7 |
| 4_1D2 | 20149.685 | 19798.025 | 19915.581 | 19984.438 | -165.2 |
| 5_1P1 | 21698.452 | 21430.653 | 21434.227 | 21432.849 | -265.6 |
| 6_3S1 | 29038.773 | 28989.793 | 28974.802 | 28971.035 | -67.7 |
| 6_1S0 | 30591.825 | 30570.294 | 30539.887 | 30535.608 | -56.2 |

| Signed ⟨first‖D‖second⟩ (e a₀) | 26/36/12 | 34/44/14 | 42/52/16 | 34 vs 26 (%) | 42 vs 34 (%) | Transition RPA vs static at 26 (%) |
| --- | --- | --- | --- | --- | --- | --- |
| 5_1S0 / 5_3P1 | -0.149326 | -0.146164 | -0.146294 | -2.118 | +0.089 | -0.024 |
| 5_1S0 / 5_1P1 | +5.255570 | +5.256506 | +5.255742 | +0.018 | -0.015 | -0.043 |
| 5_3P0 / 4_3D1 | -2.657076 | -2.666494 | -2.670690 | +0.354 | +0.157 | -0.001 |
| 5_3P0 / 6_3S1 | +1.953711 | +1.950901 | +1.950763 | -0.144 | -0.007 | +0.005 |
| 5_3P1 / 4_3D1 | +2.306750 | +2.314941 | +2.318658 | +0.355 | +0.161 | -0.001 |
| 5_3P1 / 4_3D2 | -3.992740 | -4.007500 | -4.014068 | +0.370 | +0.164 | -0.001 |
| 5_3P1 / 4_1D2 | -0.187352 | -0.179740 | -0.177012 | -4.063 | -1.518 | -0.002 |
| 5_3P1 / 6_3S1 | +3.407743 | +3.402666 | +3.402475 | -0.149 | -0.006 | +0.005 |
| 5_3P1 / 6_1S0 | -0.051449 | -0.050478 | -0.050468 | -1.888 | -0.019 | +0.014 |
| 5_3P2 / 4_3D1 | -0.599054 | -0.601184 | -0.602201 | +0.356 | +0.169 | -0.001 |
| 5_3P2 / 4_3D2 | +2.319206 | +2.327797 | +2.331838 | +0.370 | +0.174 | -0.001 |
| 5_3P2 / 4_3D3 | -5.492382 | -5.512665 | -5.522000 | +0.369 | +0.169 | -0.001 |
| 5_3P2 / 4_1D2 | +0.098688 | +0.093458 | +0.090964 | -5.299 | -2.669 | -0.001 |
| 5_3P2 / 6_3S1 | +4.475576 | +4.467735 | +4.467661 | -0.175 | -0.002 | +0.005 |
| 4_3D1 / 5_1P1 | +0.057980 | +0.057125 | +0.057419 | -1.474 | +0.515 | -0.001 |
| 4_3D2 / 5_1P1 | +0.092416 | +0.092996 | +0.095418 | +0.628 | +2.604 | -0.001 |
| 4_1D2 / 5_1P1 | +1.785662 | +1.804745 | +1.803802 | +1.069 | -0.052 | +0.000 |
| 5_1P1 / 6_3S1 | +0.182147 | +0.178396 | +0.178722 | -2.060 | +0.183 | +0.000 |
| 5_1P1 / 6_1S0 | +3.653254 | +3.647986 | +3.647404 | -0.144 | -0.016 | +0.002 |

Relative changes compare magnitudes. All signs agree across the four runs: true.

| Derived with catalog frequencies | 26/36/12 | 34/44/14 | 42/52/16 | Reference |
| --- | --- | --- | --- | --- |
| 6_3S1 lifetime (ns) | 14.1718 | 14.2181 | 14.2191 | 13.89(21) |
| 4_1D2 lifetime (µs) | 319.43 | 348.69 | 361.02 | 412(10) |
| A(5_1P1 → 4_1D2) (s⁻¹) | 8000.2 | 8172.1 | 8163.6 | 5.3(5)e3 and 9.25(40)e3 |
| 4_1D2 branching to 5_3P2 | 0.1825 | 0.1787 | 0.1753 | 0.177(4) |

All retained roots, 42/52/16 against 34/44/14, states matched by (J, parity, root index). ν is the larger effective quantum number of the pair, from ν = sqrt(R / (IP − E_CI)) with the catalog IP and Rydberg constant. Pairs with |d| above 0.05 e a₀.

| ν of the higher state | Pairs | Median change (%) | Largest change (%) | Pairs within 1 % | Pairs with \|d\| > 1 within 1 % |
| --- | --- | --- | --- | --- | --- |
| 0.0 to 2.0 | 7 | 0.16 | 0.2 | 7 of 7 | 5 of 5 |
| 2.0 to 2.7 | 12 | 0.04 | 2.7 | 9 of 12 | 6 of 6 |
| 2.7 to 3.0 | 20 | 0.29 | 8.4 | 12 of 20 | 10 of 13 |
| 3.0 to 3.3 | 88 | 0.68 | 34.4 | 53 of 88 | 38 of 44 |
| 3.3 to 3.6 | 64 | 1.90 | 13.2 | 23 of 64 | 16 of 33 |
| 3.6 to 4.2 | 65 | 6.45 | 4552.8 | 9 of 65 | 7 of 34 |
| above 4.2 | 34 | 33.84 | 3935.6 | 0 of 34 | 0 of 11 |

Largest ν below which every pair changes by less than 1 % between the last two sizes: 1.99. The first pairs above 1 % are the weak 5_3P1,2 to 4_1D2 lines at ν = 2.06 (1.5 % and 2.7 %). Among the labelled states every amplitude with |d| above 1 e a₀ changes by less than 0.2 %.

## What the convergence runs show

The default size (26/36/12) is converged for the strong lines and not for the D states.

- Lines among 5s², 5s5p and 5s6s change by less than 0.2 % from 26/36/12 to 42/52/16. The ³S₁ lifetime moves from 14.172 ns to 14.219 ns.
- The 5s4d energies still rise with basis size. 4_1D2 moves 19798 → 19916 → 19984 cm⁻¹ against 20149.7 cm⁻¹ in the catalog, and the ³D levels move by about 100 cm⁻¹. The strong ³P to ³D amplitudes move by 0.5 % over the ladder.
- The weak ³P to ¹D₂ amplitudes, which set the ¹D₂ lifetime, fall by 5.5 % and 7.8 % over the ladder and have not settled. The ¹D₂ lifetime goes 319 → 349 → 361 µs against 412(10) µs measured. Part of the 22 % miss at the default size is basis error, and the largest basis still misses by 12 %.
- The intercombination amplitude 5_1S0 / 5_3P1 drops 2.1 % at the first step and then holds (0.1463). The converged value sits 3.1 % below the 0.15102(15) reference, further away than the default-size value.
- Agreement between the last two sizes degrades above ν ≈ 3 and is lost above ν ≈ 4. A state's outer turning point is near 2ν² a₀, which is 32 a₀ at ν = 4, the edge of the 34 a₀ box. The table is usable for the labelled states up to 6s (ν ≤ 2.7) and should not be extended upward by adding roots at these box sizes.
- RPA at the transition frequency changes no amplitude by more than 0.05 %.

Consequence for the next tasks: wire the resonance, intercombination and 5s5p to 5s6s lines from this table. Report D-state lines as unvalidated until the 5s4d energies converge or the table uses measured energies for them.

## Negative control

With the `sr_3s1_tau` reference changed from 13.89 to 12.0 ns, `referee_sr_3s1_lifetime` fails. The file was restored afterwards (byte-identical).

## Source check for the two flagged rows

`sr_1p1_1d2` and `sr_1d2_beta` carry `confirm_source: true`. A later double-entry reading of the papers settled both. The referee file is left unchanged.

- Cooper et al. (arXiv:1810.06537, Appendix V.D) present A(¹P₁ → ¹D₂) = 9.25(40)×10³ s⁻¹ as a calculation. It is not a measurement and should not judge this table.
- Okamoto et al. (arXiv:2510.22184, Table I) give 5.3(5)×10³ s⁻¹, derived from their measurements. Against it this table's 8.0×10³ s⁻¹ is 51 % high.
- The same Table I gives the ¹D₂ → ³P₂ branching ratio 0.177(4), which this table reproduces (0.1825 at the default size).
