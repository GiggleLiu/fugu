# Catalog from the database, step 1

## Round 3 corrections

| Item | Decision |
| --- | --- |
| Fit constants | Compare the level shift from replacing the paper's constants with the catalog constants after the ionization-energy port, at every integer n in the fitted range. The tolerance is 2 R σ(δ₀)/ν³. Missing constants use the catalog value. For missing upper bounds use n_min + 60, and use the existing catalog minimum when the rows give neither bound. |
| Ground energy zero | Same-paper fit thresholds are taken from the fit text or linked ionization rows when the fit identifies them. A series-specific threshold used for the comparison can be ineligible to replace the catalog's global limit. |
| Gate | Trial medians use paired independent judges and the second run as their reference. Rows with two trial series were reevaluated one series at a time. The final pass-to-fail check uses c5ca1ef. |
| Computed series | Corrected the 35 series labels in 9Be+, 24Mg+, 88Sr+, 138Ba+, and 171Yb+. The atom generator reads the corrected canonical data. |

## Series newly ported

None.

## Constants-based refusals

| Species | Series | Printed threshold and R | Largest ratio | n | Reason |
| --- | --- | --- | --- | --- | --- |
| 133Cs | series/D3/2 | ('31406.46775148(28) cm^-1', '109736.8627304 cm^-1') | 446.0254420803944 | 90 | fit constants shift level beyond uncertainty |
| 133Cs | series/D5/2 | ('31406.46775168(26) cm^-1', '109736.8627304 cm^-1') | 418.66192597122665 | 90 | fit constants shift level beyond uncertainty |
| 133Cs | series/F5/2 | ('31406.46775152(25) cm^-1', '109736.8627304 cm^-1') | 151.16189852853952 | 68 | fit constants shift level beyond uncertainty |
| 133Cs | series/F7/2 | ('31406.46775146(26) cm^-1', '109736.8627304 cm^-1') | 142.75334444821343 | 68 | fit constants shift level beyond uncertainty |
| 133Cs | series/S1/2 | ('31406.46775136(21) cm^-1', '109736.8627304 cm^-1') | 320.96442913769204 | 90 | fit constants shift level beyond uncertainty |

## Catalog ports

The catalog stores energies in cm⁻¹ and dimensionless Ritz coefficients.

| Species | Item | Database row | Printed | Old value | New value | Old minus new (MHz) | Ritz form | Fit n range |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 6Li | anchor/2P3/2 | li6.transition_frequency.2s1_2-2p3_2.cog.li2020 | 446 799 648.889 8(16) MHz | 28583.159 | 28583.482138322186 | -9687.443188226383 | — | — |
| 6Li | anchor/3S1/2 | li6.transition_frequency.2s1_2-3s1_2.sanchez2009 | 815 606 727.71 +- 0.24 MHz | 16281.07 | 16281.402183388833 | -9958.60746450367 | — | — |
| 7Li | anchor/2P3/2 | li7.transition_frequency.2s1_2-2p3_2.cog.brown2013 | 446810183.163(16) MHz | 28583.159 | 28583.17595279133 | -508.23189831648324 | — | — |
| 7Li | anchor/3S1/2 | li7.transition_frequency.2s1_2-3s1_2.sanchez2009 | 815 618 181.57 +- 0.18 MHz | 16281.07 | 16281.065323744082 | 140.19062558131958 | — | — |
| 23Na | anchor/3P1/2 | na23.transition_frequency.3s1_2-3p1_2.mashburn2026 | 508,333.152(25) GHz | 24493.282 | 24493.28220938953 | -6.277340215912645 | — | — |
| 23Na | anchor/3P3/2 | na23.transition_frequency.3s1_2-3p3_2.mashburn2026 | 508,848.718(16) GHz | 24476.086 | 24476.08477875904 | 36.611882925330725 | — | — |
| 39K | Ip_cm | k39.ionization_energy.4s1_2.peper2019 | 35 009.813 971 0(22)sys (3)stat cm^-1 | 35009.813971 | 35009.813971 | 0.0 | — | — |
| 39K | anchor/4P1/2 | k39.transition_frequency.4s1_2-4p1_2.tiecke | 389.286058716(62) THz | 22024.628247 | 22024.62877611428 | -15.862447075978093 | — | — |
| 39K | anchor/4P3/2 | k39.level_energy.4p3_2.falke2006 | 13 042.895 496 4(39) cm^-1 | 21966.917944 | 21966.918474600003 | -15.906987884247735 | — | — |
| 39K | anchor/5P1/2 | k39.level_energy.5p1_2.johansson1972 | 24 701.382(5) cm^-1 | 10308.431971 | 10308.431971000002 | -5.4531930436496624e-08 | — | — |
| 39K | anchor/5P3/2 | k39.level_energy.5p3_2.johansson1972 | 24 720.139(5) cm^-1 | 10289.674971 | 10289.674971000004 | -1.0906386087299325e-07 | — | — |
| 40K | anchor/4P1/2 | k40.transition_frequency.4s1_2-4p1_2.tiecke | 389.286184353(73) THz | 22024.628247 | 22024.624614315053 | 108.905154959886 | — | — |
| 40K | anchor/4P3/2 | k40.transition_frequency.4s1_2-4p3_2.tiecke | 391.016296050(88) THz | 21966.917944 | 21966.9143000349 | 109.24332545605976 | — | — |
| 41K | anchor/4P1/2 | k41.transition_frequency.4s1_2-4p1_2.tiecke | 389.286294205(62) THz | 22024.628247 | 22024.620950046752 | 218.75715502615571 | — | — |
| 41K | anchor/4P3/2 | k41.transition_frequency.4s1_2-4p3_2.tiecke | 391.01640621(12) THz | 21966.917944 | 21966.910625492827 | 219.4033254645422 | — | — |
| 85Rb | series/D3/2 | rb85.quantum_defect.nd3_2.delta0.li2003 | 1.348 091 7(4) | 1.3480917 | 1.3480917 | — | fixed_n_minus_delta0 | 32–37 |
| 85Rb | series/D3/2 | rb85.quantum_defect.nd3_2.delta2.li2003 | -0.602 9(3) | -0.6029 | -0.6029 | — | fixed_n_minus_delta0 | 32–37 |
| 85Rb | series/D5/2 | rb85.quantum_defect.nd5_2.delta0.li2003 | 1.346 465 7(3) | 1.3464657 | 1.3464657 | — | fixed_n_minus_delta0 | 32–37 |
| 85Rb | series/D5/2 | rb85.quantum_defect.nd5_2.delta2.li2003 | -0.596 0(2) | -0.596 | -0.596 | — | fixed_n_minus_delta0 | 32–37 |
| 85Rb | series/S1/2 | rb85.quantum_defect.ns1_2.delta0.li2003 | 3.131 180 4(10) | 3.1311804 | 3.1311804 | — | fixed_n_minus_delta0 | 32–37 |
| 85Rb | series/S1/2 | rb85.quantum_defect.ns1_2.delta2.li2003 | 0.178 4(6) | 0.1784 | 0.1784 | — | fixed_n_minus_delta0 | 32–37 |
| 87Rb | anchor/5P3/2 | rb87.transition_frequency.5s1_2-5p3_2.steck | 384.230 484 468 5(62) THz | 20874.25545 | 20874.255450071716 | -0.002149975889389316 | — | — |
| 87Rb | series/D3/2 | rb87.quantum_defect.nd3_2.delta0.mack2011 | 1.348 094 8(11) | 1.3480948 | 1.3480948 | — | fixed_n_minus_delta0 | 19–57 |
| 87Rb | series/D3/2 | rb87.quantum_defect.nd3_2.delta2.mack2011 | -0.605 4(4) | -0.6054 | -0.6054 | — | fixed_n_minus_delta0 | 19–57 |
| 87Rb | series/D5/2 | rb87.quantum_defect.nd5_2.delta0.mack2011 | 1.346 462 2(11) | 1.3464622 | 1.3464622 | — | fixed_n_minus_delta0 | 19–57 |
| 87Rb | series/D5/2 | rb87.quantum_defect.nd5_2.delta2.mack2011 | -0.594 0(4) | -0.594 | -0.594 | — | fixed_n_minus_delta0 | 19–57 |
| 87Rb | series/S1/2 | rb87.quantum_defect.ns1_2.delta0.mack2011 | 3.131 180 7(8) | 3.1311807 | 3.1311807 | — | fixed_n_minus_delta0 | 19–65 |
| 87Rb | series/S1/2 | rb87.quantum_defect.ns1_2.delta2.mack2011 | 0.178 7(2) | 0.1787 | 0.1787 | — | fixed_n_minus_delta0 | 19–65 |
| 133Cs | Ip_cm | cs133.ionization_energy.6s_2s1_2.deiglmayr2016 | 31 406.467 732 5(14) cm^-1 | 31406.4677325 | 31406.4677325 | 0.0 | — | — |
| 133Cs | anchor/6P1/2 | cs133.transition_frequency.6s_2s1_2-6p_2p1_2.gerginov2006 | 335 116 048 748.1(2.4) kHz | 20228.199574 | 20228.199573796024 | 0.006114992551426985 | — | — |
| 133Cs | anchor/6P3/2 | cs133.transition_frequency.6s_2s1_2-6p_2p3_2.udem2000 | 351.725 718 50(11) THz | 19674.160628 | 19674.160627562756 | 0.013108276374464186 | — | — |
| 133Cs | series/F5/2 | cs133.quantum_defect.nf5_2.d0.bai2023 | 0.03341537(70) | 0.03341537 | 0.03341537 | — | fixed_n_minus_delta0 | 45–50 |
| 133Cs | series/F5/2 | cs133.quantum_defect.nf5_2.d2.bai2023 | -0.2014(16) | -0.2014 | -0.2014 | — | fixed_n_minus_delta0 | 45–50 |
| 133Cs | series/F7/2 | cs133.quantum_defect.nf7_2.d0.bai2023 | 0.0335646(13) | 0.0335646 | 0.0335646 | — | fixed_n_minus_delta0 | 45–50 |
| 133Cs | series/F7/2 | cs133.quantum_defect.nf7_2.d2.bai2023 | -0.2052(29) | -0.2052 | -0.2052 | — | fixed_n_minus_delta0 | 45–50 |
| 24Mg | anchor/3_3P1 | mg24.transition_frequency.3s2_1s0-3s3p_3p1.friebe2011 | 655 659 923 839 730 (48) Hz | 21870.464 | 21870.460925328884 | 92.1763211508397 | — | — |
| 40Ca | anchor/4_1P1 | ca40.transition_frequency.1s0-1p1.salumbides2011 | 709 078 373.01(35) MHz | 23652.304 | 23652.30859176584 | -137.6576767432846 | — | — |
| 40Ca | anchor/4_3P1 | ca40.transition_frequency.1s0-3p1.wilpers2007 | 455 986 240 494 135.8 Hz +- 3.4 Hz | 15210.063 | 15210.063773323338 | -23.183650428373667 | — | — |
| 88Sr | Ip_cm | sr88.ionization_energy.couturier2019 | 1 377 012 721(10) MHz | 45932.2002 | 45932.20023567104 | -1.0693910054823776 | — | — |
| 88Sr | anchor/5_3P0 | sr88.transition_frequency.5s2_1s0-5s5p_3p0 | 2pi x 429.22806641800701(9) THz | 14317.507 | 14317.507160837482 | -4.8217864165137465 | — | — |
| 88Sr | anchor/5_3P1 | sr88.transition_frequency.5s2_1s0-5s5p_3p1 | 2pi x 434.829121309(9) THz | 14504.334 | 14504.338241524409 | -127.1577027916308 | — | — |
| 88Sr | anchor/5_3P2 | sr88.transition_frequency.5s2_1s0-5s5p_3p2 | 2pi x 446.647242704(2) THz | 14898.545 | 14898.548338530918 | -100.08663900078503 | — | — |
| 171Yb | Ip_cm | yb171.ionization_energy.6s2_1s0.kroeze2025 | 50 443.0676(12) cm^-1 | 50443.07 | 50443.0676 | 71.9501898474071 | — | — |
| 171Yb | anchor/6_3P0 | yb171.transition_frequency.6s2_1s0-6s6p_3p0.goti2023 | 518 295 836 590 863.44(14) Hz | 17288.439 | 17288.488177740062 | -1474.311557264065 | — | — |
| 174Yb | anchor/6_1P1 | yb174.transition_frequency.6s2_1s0-6s6p_1p1.kleinert2016 | 751 526 533.49(33) MHz | 25068.222 | 25068.22681609956 | -144.3830324316156 | — | — |
| 174Yb | anchor/6_3P0 | yb174.transition_frequency.6s2_1s0-6s6p_3p0.poli2008.ono2022 | 518 294 025 309 217.8(0.9) Hz | 17288.439 | 17288.427759887738 | 336.9700882791046 | — | — |
| 9Be+ | anchor/2P1/2 | be9+.transition_frequency.2s_2s1_2-2p_1_2.krieger2016 | 957 199 553.28 (0.12)(0.52) MHz | 114954.1 | 114954.09970860815 | 8.73570813209454 | — | — |
| 24Mg+ | anchor/3P3/2 | mg24+.transition_frequency.3s1_2-3p3_2.herrmann2009 | 1 072 082 934.33(16) MHz | 85506.76 | 85506.80260328337 | -1277.2143042884682 | — | — |
| 40Ca+ | anchor/3D5/2 | ca40+.transition_frequency.4s_2s1_2-3d_2d5_2.zhang2023 | 411042129776400.26(13) Hz | 82040.99 | 82040.98038928137 | 288.1220964241957 | — | — |
| 40Ca+ | anchor/4P1/2 | ca40+.transition_frequency.4s_2s1_2-4p_2p1_2.wolf2008 | 755 222 766.2(1.7) MHz | 70560.36 | 70560.35013194515 | 295.8368420494622 | — | — |
| 88Sr+ | anchor/4D5/2 | sr88+.transition_frequency.5s_2s1_2-4d_2d5_2.lindvall2025_tai | 444 779 044 095 485.373(44) Hz | 74128.94 | 74128.94805931904 | -241.6123063598143 | — | — |
| 88Sr+ | anchor/5P1/2 | sr88+.transition_frequency.5s_2s1_2-5p_2p1_2.palmes2026 | 710 962 838.3(6) MHz | 65249.99 | 65250.01241229504 | -671.9037019019363 | — | — |

## Refusals

Counts are catalog species and database row pairs.

| Species | Reason | Detail | Rows |
| --- | --- | --- | --- |
| 133Cs | different reference level | resolved component or partial interval | 4 |
| 133Cs | fit constants shift level beyond uncertainty | ratio 142.753 at n=68 | 3 |
| 133Cs | fit constants shift level beyond uncertainty | ratio 151.162 at n=68 | 3 |
| 133Cs | fit constants shift level beyond uncertainty | ratio 320.964 at n=90 | 3 |
| 133Cs | fit constants shift level beyond uncertainty | ratio 418.662 at n=90 | 3 |
| 133Cs | fit constants shift level beyond uncertainty | ratio 446.025 at n=90 | 3 |
| 133Cs | gate reverted | median r worsened from 24.1464 to 49.6911 on 20 independent judges | 3 |
| 133Cs | gate reverted | median r worsened from 27.3082 to 88.955 on 21 independent judges | 3 |
| 133Cs | gate reverted | median r worsened from 34.3429 to 88.5196 on 23 independent judges | 3 |
| 133Cs | gate reverted | median r worsened from 4.26101 to 4.28225 on 5 independent judges | 5 |
| 133Cs | gate reverted | no independent judges with paired r values | 5 |
| 133Cs | higher leading uncertainty |  | 6 |
| 133Cs | higher uncertainty |  | 1 |
| 133Cs | no existing Ritz series |  | 6 |
| 133Cs | no uncertainty |  | 17 |
| 133Cs | refused: not stated | ground hyperfine centroid or named F level and interval | 23 |
| 133Cs | refused: not stated | last fitted Ritz order | 9 |
| 133Cs | refused: not stated | supported Ritz denominator and coefficient powers | 8 |
| 138Ba | refused: not stated | excited anchor level | 1 |
| 138Ba | refused: not stated | isotope | 12 |
| 138Ba | unsupported unit | 'MHz, offset from the I2 P(52)(0-15) a1 line at 12636.64357(1) cm^-1' | 1 |
| 138Ba+ | no uncertainty |  | 1 |
| 138Ba+ | refused: not stated | isotope | 2 |
| 171Yb | anchor is not measured |  | 8 |
| 171Yb | different isotope | 168Yb | 1 |
| 171Yb | different isotope | 170Yb | 1 |
| 171Yb | different isotope | 172Yb | 1 |
| 171Yb | different isotope | 173Yb | 2 |
| 171Yb | different isotope | 174Yb | 56 |
| 171Yb | different isotope | 176Yb | 2 |
| 171Yb | different reference level | resolved component or partial interval | 3 |
| 171Yb | higher uncertainty |  | 1 |
| 171Yb | no uncertainty |  | 6 |
| 171Yb | refused: not stated | excited anchor level | 3 |
| 171Yb | refused: not stated | isotope | 8 |
| 172Yb | anchor is not measured |  | 1 |
| 172Yb | different isotope | 168Yb | 1 |
| 172Yb | different isotope | 170Yb | 1 |
| 172Yb | different isotope | 171Yb | 20 |
| 172Yb | different isotope | 173Yb | 2 |
| 172Yb | different isotope | 174Yb | 56 |
| 172Yb | different isotope | 176Yb | 2 |
| 172Yb | refused: not stated | excited anchor level | 1 |
| 172Yb | refused: not stated | isotope | 8 |
| 173Yb | different isotope | 168Yb | 1 |
| 173Yb | different isotope | 170Yb | 1 |
| 173Yb | different isotope | 171Yb | 20 |
| 173Yb | different isotope | 172Yb | 1 |
| 173Yb | different isotope | 174Yb | 56 |
| 173Yb | different isotope | 176Yb | 2 |
| 173Yb | different reference level | resolved component or partial interval | 1 |
| 173Yb | gate reverted | no independent judges with paired r values | 1 |
| 173Yb | refused: not stated | excited anchor level | 6 |
| 173Yb | refused: not stated | isotope | 8 |
| 174Yb | anchor is not measured |  | 1 |
| 174Yb | cannot judge | settled: Contradicted by independent measurements that agree with one another: Kleinert 2016 and Nizamani 2010 both lie about 550 to 660 MHz above it. | 1 |
| 174Yb | different isotope | 168Yb | 1 |
| 174Yb | different isotope | 170Yb | 1 |
| 174Yb | different isotope | 171Yb | 20 |
| 174Yb | different isotope | 172Yb | 1 |
| 174Yb | different isotope | 173Yb | 2 |
| 174Yb | different isotope | 176Yb | 2 |
| 174Yb | higher uncertainty |  | 1 |
| 174Yb | no existing Ritz series |  | 7 |
| 174Yb | no uncertainty |  | 39 |
| 174Yb | not measurement-only |  | 3 |
| 174Yb | refused: not stated | excited anchor level | 1 |
| 174Yb | refused: not stated | ground reference level | 2 |
| 174Yb | refused: not stated | isotope | 8 |
| 223Fr | different isotope | 212Fr | 13 |
| 223Fr | different isotope | 221Fr | 3 |
| 23Na | anchor is not measured |  | 6 |
| 23Na | no uncertainty |  | 17 |
| 23Na | not measurement-only |  | 2 |
| 23Na | refused: not stated | ground energy zero | 5 |
| 23Na | refused: not stated | ground hyperfine centroid or named F level and interval | 4 |
| 23Na | refused: not stated | series with resolved j or term | 5 |
| 23Na | unsupported Ritz convention |  | 6 |
| 24Mg | anchor is not measured |  | 2 |
| 24Mg | different isotope | 25Mg | 1 |
| 24Mg | different isotope | 26Mg | 1 |
| 24Mg | different reference level | transition does not name the ground endpoint | 2 |
| 24Mg | higher uncertainty |  | 1 |
| 24Mg | refused: not stated | ground energy zero | 1 |
| 24Mg | refused: not stated | isotope | 21 |
| 24Mg+ | anchor is not measured |  | 1 |
| 24Mg+ | different isotope | 25Mg+ | 8 |
| 24Mg+ | different isotope | 26Mg+ | 4 |
| 24Mg+ | gate reverted | median r worsened from 3459.2367 to 7257.313 on 2 independent judges | 2 |
| 24Mg+ | higher uncertainty |  | 2 |
| 24Mg+ | quotes selected measurement |  | 1 |
| 24Mg+ | refused: not stated | isotope | 2 |
| 39K | anchor is not measured |  | 1 |
| 39K | different isotope | 40K | 2 |
| 39K | different isotope | 41K | 2 |
| 39K | different reference level | resolved component or partial interval | 1 |
| 39K | gate reverted | no independent judges with paired r values | 20 |
| 39K | higher uncertainty |  | 3 |
| 39K | incomplete series | each fitted order must have exactly one eligible row in this model | 2 |
| 39K | not measurement-only |  | 1 |
| 39K | refused: not stated | ground energy zero | 3 |
| 39K | refused: not stated | ground hyperfine centroid or named F level and interval | 1 |
| 39K | refused: not stated | series with resolved j or term | 4 |
| 40Ca | anchor is not measured |  | 2 |
| 40Ca | different reference level | resolved component or partial interval | 1 |
| 40Ca | different reference level | transition does not name the ground endpoint | 1 |
| 40Ca | gate reverted | no independent judges with paired r values | 1 |
| 40Ca | higher uncertainty |  | 1 |
| 40Ca | no existing Ritz series |  | 2 |
| 40Ca | refused: not stated | isotope | 38 |
| 40Ca+ | anchor is not measured |  | 1 |
| 40Ca+ | cannot judge | disputed with ca40+.ionization_energy.all.andrijauskas2021 | 2 |
| 40Ca+ | cannot judge | disputed with ca40+.ionization_energy.mokhberi2019, ca40+.ionization_energy.nist.andrijauskas2021 | 1 |
| 40Ca+ | cannot judge | same primary source and comparison key as ca40+.ionization_energy.all.andrijauskas2021 | 3 |
| 40Ca+ | cannot judge | same primary source and comparison key as ca40+.transition_frequency.4s_2s1_2-3d_2d5_2.huang2012_june2011 | 2 |
| 40Ca+ | cannot judge | settled: Contradicted by Guevara-Bertsch 2026 and replaced by the same group's later measurements, Huang 2016 and Huang 2020, which agree with Guevara-Bertsch and Sokolik 2026. | 1 |
| 40Ca+ | cannot judge | settled: Contradicted by independent measurements that agree with one another: Huang 2016, Huang 2020, Guevara-Bertsch 2026 and Sokolik 2026 all give ...400 to ...402 Hz. | 1 |
| 40Ca+ | different reference level | transition does not name the ground endpoint | 1 |
| 40Ca+ | higher uncertainty |  | 7 |
| 40Ca+ | refused: not stated | isotope | 3 |
| 40Ca+ | unsupported Ritz convention |  | 4 |
| 40K | different isotope | 39K | 41 |
| 40K | different isotope | 41K | 2 |
| 41K | different isotope | 39K | 41 |
| 41K | different isotope | 40K | 2 |
| 6Li | anchor is not measured |  | 1 |
| 6Li | cannot judge | disputed with li6.transition_frequency.2s1_2-2p1_2.cog.li2020 | 1 |
| 6Li | cannot judge | disputed with li6.transition_frequency.2s1_2-2p1_2.sansonetti2011.via_nasiri2023 | 1 |
| 6Li | different isotope | 7Li | 35 |
| 6Li | different reference level | resolved component or partial interval | 5 |
| 6Li | different reference level | transition does not name the ground endpoint | 16 |
| 6Li | higher uncertainty |  | 4 |
| 6Li | refused: not stated | hyperfine centroid of the excitation | 4 |
| 7Li | anchor is not measured |  | 1 |
| 7Li | different isotope | 6Li | 34 |
| 7Li | different reference level | transition does not name the ground endpoint | 16 |
| 7Li | higher uncertainty |  | 3 |
| 7Li | refused: not stated | ground hyperfine centroid or named F level and interval | 1 |
| 7Li | refused: not stated | hyperfine centroid of the excitation | 4 |
| 7Li | refused: not stated | series with resolved j or term | 8 |
| 84Sr | different isotope | 88Sr | 76 |
| 84Sr | no existing Ritz series |  | 12 |
| 84Sr | refused: not stated | isotope | 26 |
| 85Rb | anchor is not measured |  | 4 |
| 85Rb | different isotope | 87Rb | 114 |
| 85Rb | different reference level | resolved component or partial interval | 11 |
| 85Rb | gate reverted | no independent judges with paired r values after excluding the source paper | 3 |
| 85Rb | not measurement-only |  | 11 |
| 85Rb | refused: not stated | coefficient order | 2 |
| 85Rb | refused: not stated | excited anchor level | 4 |
| 85Rb | refused: not stated | ground hyperfine centroid or named F level and interval | 1 |
| 85Rb | refused: not stated | isotope | 7 |
| 85Rb | refused: not stated | series with resolved j or term | 18 |
| 85Rb | refused: not stated | supported Ritz denominator and coefficient powers | 4 |
| 85Rb | tied minimum uncertainty |  | 2 |
| 86Sr | different isotope | 84Sr | 12 |
| 86Sr | different isotope | 88Sr | 76 |
| 86Sr | refused: not stated | isotope | 26 |
| 87Rb | anchor is not measured |  | 2 |
| 87Rb | different isotope | 85Rb | 62 |
| 87Rb | different reference level | ground reference level | 2 |
| 87Rb | different reference level | hyperfine series | 1 |
| 87Rb | different reference level | resolved component or partial interval | 92 |
| 87Rb | gate reverted | independent Steck threshold r worsened from 0.2 to 4.23898, crossing 3 after the anchor rebase | 2 |
| 87Rb | higher leading uncertainty |  | 6 |
| 87Rb | refused: not stated | excited anchor level | 6 |
| 87Rb | refused: not stated | ground hyperfine centroid or named F level and interval | 1 |
| 87Rb | refused: not stated | isotope | 7 |
| 87Rb | unsupported unit | 'nm' | 1 |
| 87Sr | different isotope | 84Sr | 12 |
| 87Sr | different isotope | 88Sr | 76 |
| 87Sr | refused: not stated | isotope | 26 |
| 88Sr | anchor is not measured |  | 3 |
| 88Sr | cannot judge | settled: Fails Ritz closure by 2.765 GHz against three frequencies of the same source. The 3P0 to 3S1 leg is confirmed independently by Sansonetti and Nave Table 1 (441 332 751 300 kHz), and the two clock-state legs are frequency-comb values. | 1 |
| 88Sr | different isotope | 84Sr | 12 |
| 88Sr | different reference level | transition does not name the ground endpoint | 11 |
| 88Sr | higher uncertainty |  | 2 |
| 88Sr | no existing Ritz series |  | 12 |
| 88Sr | no uncertainty |  | 12 |
| 88Sr | not measurement-only |  | 4 |
| 88Sr | refused: not stated | isotope | 26 |
| 88Sr | refused: not stated | series with resolved j or term | 27 |
| 88Sr+ | anchor is not measured |  | 4 |
| 88Sr+ | cannot judge | settled: Contradicted by independent measurements that agree with one another: Lindvall 2025 and Steinel 2023. | 1 |
| 88Sr+ | different isotope | 84Sr+ | 7 |
| 88Sr+ | different isotope | 86Sr+ | 8 |
| 88Sr+ | different isotope | 87Sr+ | 8 |
| 88Sr+ | different reference level | transition does not name the ground endpoint | 2 |
| 88Sr+ | gate reverted | median r worsened from 1.06067 to 1.061 on 13 independent judges | 1 |
| 88Sr+ | higher uncertainty |  | 6 |
| 9Be+ | anchor is not measured |  | 3 |
| 9Be+ | different isotope | 10Be+ | 3 |
| 9Be+ | different isotope | 11Be+ | 3 |
| 9Be+ | different isotope | 12Be+ | 3 |
| 9Be+ | different isotope | 7Be+ | 3 |
| 9Be+ | gate reverted | no independent judges with paired r values | 1 |
| 9Be+ | refused: not stated | hyperfine centroid of the excitation | 3 |

## Gate decisions

| Species | Series | Leading coefficient row | Paper identifier | Terms | Ritz form | Largest ratio | n |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 39K | series/D3/2 | k39.quantum_defect.d3_2.delta0.peper2019 | arXiv:1907.02776 | 4 | fixed_n_minus_delta0 | 0.005662399490726043 | 67 |
| 39K | series/D5/2 | k39.quantum_defect.d5_2.delta0.peper2019 | arXiv:1907.02776 | 4 | fixed_n_minus_delta0 | 0.007684665148402463 | 67 |
| 39K | series/P1/2 | k39.quantum_defect.p1_2.delta0.peper2019 | arXiv:1907.02776 | 4 | fixed_n_minus_delta0 | 0.017608660144299237 | 100 |
| 39K | series/P3/2 | k39.quantum_defect.p3_2.delta0.peper2019 | arXiv:1907.02776 | 4 | fixed_n_minus_delta0 | 0.019810356911642683 | 100 |
| 39K | series/S1/2 | k39.quantum_defect.s1_2.delta0.peper2019 | arXiv:1907.02776 | 4 | fixed_n_minus_delta0 | 0.021225759280291842 | 68 |
| 133Cs | series/P1/2 | cs133.quantum_defect.np1_2.d0.deiglmayr2016 | arXiv:1601.08005 | 2 | fixed_n_minus_delta0 | 0.0037965053465811227 | 74 |
| 133Cs | series/P3/2 | cs133.quantum_defect.np3_2.d0.deiglmayr2016 | arXiv:1601.08005 | 2 | fixed_n_minus_delta0 | 0.0037982587121851903 | 74 |

| Species | Item | Row | Paired judges | Run 2 median r | Trial median r | Constants ratio | Worst n | Decision | Pass-to-fail |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 39K | series/D3/2 | k39.quantum_defect.d3_2.delta0.peper2019 | 0 | — | — | 0.005662399490726043 | 67 | no independent judges with paired r values |  |
| 39K | series/D5/2 | k39.quantum_defect.d5_2.delta0.peper2019 | 0 | — | — | 0.007684665148402463 | 67 | no independent judges with paired r values |  |
| 39K | series/P1/2 | k39.quantum_defect.p1_2.delta0.peper2019 | 0 | — | — | 0.017608660144299237 | 100 | no independent judges with paired r values |  |
| 39K | series/P3/2 | k39.quantum_defect.p3_2.delta0.peper2019 | 0 | — | — | 0.019810356911642683 | 100 | no independent judges with paired r values |  |
| 39K | series/S1/2 | k39.quantum_defect.s1_2.delta0.peper2019 | 0 | — | — | 0.021225759280291842 | 68 | no independent judges with paired r values |  |
| 133Cs | series/P1/2 | cs133.quantum_defect.np1_2.d0.deiglmayr2016 | 0 | — | — | 0.0037965053465811227 | 74 | no independent judges with paired r values |  |
| 133Cs | series/P3/2 | cs133.quantum_defect.np3_2.d0.deiglmayr2016 | 5 | 4.26101 | 4.28225 | 0.0037982587121851903 | 74 | median r worsened from 4.26101 to 4.28225 on 5 independent judges |  |

### Trial input-row residuals

The series trial classified these fitted level and frequency rows as information only. The gate used the independent rows in the preceding table.

| Species | Quantity | Paper identifier | Rows | Run 2 median r | Trial median r |
| --- | --- | --- | --- | --- | --- |
| 133Cs | transition_frequency | arXiv:1601.08005 | 32 | 0.5120815 | 0.485809 |
| 39K | level_energy | arXiv:1907.02776 | 30 | 21.08315 | 0.6319859999999999 |

### Active gate reversals

| Species | Item | Reason |
| --- | --- | --- |
| 40Ca | Ip_cm | no independent judges with paired r values |
| 173Yb | anchor/6_3P0 | no independent judges with paired r values |
| 9Be+ | anchor/2P3/2 | no independent judges with paired r values |
| 24Mg+ | anchor/3P1/2 | median r worsened from 3459.2367 to 7257.313 on 2 independent judges |
| 88Sr+ | anchor/5P3/2 | median r worsened from 1.06067 to 1.061 on 13 independent judges |
| 133Cs | series/D3/2 | median r worsened from 27.3082 to 88.955 on 21 independent judges |
| 133Cs | series/D5/2 | median r worsened from 34.3429 to 88.5196 on 23 independent judges |
| 133Cs | series/S1/2 | median r worsened from 24.1464 to 49.6911 on 20 independent judges |
| 87Rb | Ip_cm | independent Steck threshold r worsened from 0.2 to 4.23898, crossing 3 after the anchor rebase |
| 85Rb | series/F7/2 | no independent judges with paired r values after excluding the source paper |
| 39K | series/D3/2 | no independent judges with paired r values |
| 39K | series/D5/2 | no independent judges with paired r values |
| 39K | series/P1/2 | no independent judges with paired r values |
| 39K | series/P3/2 | no independent judges with paired r values |
| 39K | series/S1/2 | no independent judges with paired r values |
| 133Cs | series/P1/2 | no independent judges with paired r values |
| 133Cs | series/P3/2 | median r worsened from 4.26101 to 4.28225 on 5 independent judges |

### Earlier review decisions

| Item | Decision |
| --- | --- |
| Judging | A threshold port makes its own row informational. Level and frequency rows require same-paper coefficient provenance or an entry in the existing MQDT fit-source table. This restores 30 Peper level failures and 11 handwritten Sr levels to judging. |
| Ritz series | Nonempty coefficient lists use increasing even powers. The catalog evaluates the paper's per-series convention and preserves the three-term arithmetic. |
| Unported anchors | Previously the tool held the old binding energy fixed, moving the level above ground by the threshold change. Now it re-expresses the old excitation as a binding energy under the candidate threshold. The 87Rb trial shifted the threshold from 33690.80484 to 33690.80395220493 cm⁻¹ and preserved all 21 unported excitations. The Steck value 33 690.804 80(20) cm⁻¹ moved from r = 0.2 to r = 4.23898, so the gate restored 33690.80484 cm⁻¹. With rebasing, the 85Rb Steck D₂ comparison stayed passing (r = 0.792271 before, 0.638685 on the trial). |
| K 4P anchors | Both ports are retained. The potassium_budget snapshot pin moved from −0.622393 to −0.5910765 pm, toward the measured tune-out wavelength. |
| Citation audit | The pre-port audit found 21 strict citation mismatches, including four attributable to trailing catalog zero padding, and five atom files with measured metadata on computed series. |

### Tune-out snapshot

| Test | Old residual (pm) | New residual (pm) | Tolerance width (pm) |
| --- | --- | --- | --- |
| potassium_budget | -0.622393 | -0.5910765 | 0.002 |

### Sr E1 snapshots

The original snapshots now use the c5ca1ef atom file as a fixture, so the expected values still check the computation on the original inputs. Live dispatch continues to be checked with the current catalog. The published Sr dipole and lifetime tolerances were applied to live values.

| Snapshot | Field | Original input | Ported input |
| --- | --- | --- | --- |
| rydberg_and_mixed_values_are_bitwise_unchanged | 5_3P2 → 7_3S1 E1 (ea₀) | -0.8751154599402995 | -0.8751156645668426 |
| divalent_e1_json_preserves_rydberg_transition | 40_3S1 → 41_3P0 E1 (ea₀) | 109.95464927459031 | 109.95464923234346 |
| divalent_e1_json_preserves_rydberg_transition | 40_3S1 → 41_3P0 frequency (GHz) | 187.05452973682588 | 187.05452972286557 |

## Computed-label counterfactual

| Consumer | Effect of the label |
| --- | --- |
| crates/fugu/src/alkali.rs · AlkaliAtom level evaluation | The series label controls the reported method. Computed series use ab_initio_4c_bloch_qdt or its extrapolated variant. The value still uses the same coefficients and Ritz evaluator. |
| crates/fugu/src/uncertainty.rs · level and transition uncertainty | The method selects the computed-series uncertainty and model-discrepancy handling. |
| crates/fugu-cli/src/datasheet/cell.rs · classify_method | The reported method changes the catalog method classification to ab_initio. |
| crates/fugu/src/atoms.rs · legacy migration | The derived source selects default sigma for legacy entries with missing metadata. These entries already carry versioned metadata and keep their sigma. |
| crates/fugu/src/uncertainty.rs · analytic series | The Analytic branch is specific to analytic metadata. |

No label-only score rows changed across the 211 scored rows of the five ions.

## Score counts against c5ca1ef

| Quantity | Old pass | Old fail | Old info | Old no answer | New pass | New fail | New info | New no answer |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| branching_ratio | 12 | 18 | 21 | 2 | 12 | 18 | 21 | 2 |
| c6 | 1 | 2 | 2 | 0 | 1 | 2 | 2 | 0 |
| decay_rate | 18 | 46 | 6 | 2 | 18 | 46 | 6 | 2 |
| forster_defect | 6 | 0 | 0 | 0 | 6 | 0 | 0 | 0 |
| g_factor | 35 | 74 | 0 | 0 | 35 | 74 | 0 | 0 |
| hyperfine_constant | 84 | 356 | 28 | 207 | 84 | 356 | 28 | 207 |
| hyperfine_splitting | 4 | 37 | 11 | 5 | 4 | 37 | 11 | 5 |
| ionization_energy | 8 | 2 | 6 | 0 | 4 | 2 | 10 | 0 |
| isotope_shift | 130 | 74 | 31 | 14 | 130 | 74 | 31 | 14 |
| level_energy | 100 | 132 | 44 | 12 | 101 | 131 | 47 | 12 |
| lifetime | 131 | 59 | 23 | 1 | 131 | 59 | 23 | 1 |
| magic_wavelength | 0 | 5 | 0 | 0 | 0 | 5 | 0 | 0 |
| other:blockade_radius | 1 | 0 | 0 | 0 | 1 | 0 | 0 | 0 |
| other:level_separation | 25 | 10 | 0 | 12 | 25 | 10 | 0 | 12 |
| other:magic_frequency | 0 | 1 | 0 | 0 | 0 | 1 | 0 | 0 |
| other:transition_energy | 1 | 5 | 0 | 0 | 4 | 2 | 0 | 0 |
| other:wavenumber_vacuum | 1 | 5 | 0 | 0 | 4 | 2 | 0 | 0 |
| polarizability | 16 | 7 | 2 | 0 | 16 | 7 | 2 | 0 |
| quantum_defect | 5 | 1 | 0 | 0 | 5 | 1 | 24 | 0 |
| reduced_e1 | 10 | 3 | 11 | 0 | 10 | 3 | 11 | 0 |
| reduced_e2 | 0 | 1 | 0 | 0 | 0 | 1 | 0 | 0 |
| stark_polarizability | 15 | 59 | 5 | 0 | 15 | 59 | 5 | 0 |
| transition_frequency | 88 | 263 | 164 | 11 | 120 | 201 | 194 | 11 |
| tuneout_wavelength | 0 | 2 | 1 | 0 | 0 | 2 | 1 | 0 |
| Total | 691 | 1162 | 355 | 266 | 726 | 1093 | 416 | 266 |

## Score counts against the second run

| Quantity | Old pass | Old fail | Old info | Old no answer | New pass | New fail | New info | New no answer |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| branching_ratio | 12 | 18 | 21 | 2 | 12 | 18 | 21 | 2 |
| c6 | 1 | 2 | 2 | 0 | 1 | 2 | 2 | 0 |
| decay_rate | 18 | 46 | 6 | 2 | 18 | 46 | 6 | 2 |
| forster_defect | 6 | 0 | 0 | 0 | 6 | 0 | 0 | 0 |
| g_factor | 35 | 74 | 0 | 0 | 35 | 74 | 0 | 0 |
| hyperfine_constant | 84 | 356 | 28 | 207 | 84 | 356 | 28 | 207 |
| hyperfine_splitting | 4 | 37 | 11 | 5 | 4 | 37 | 11 | 5 |
| ionization_energy | 4 | 2 | 10 | 0 | 4 | 2 | 10 | 0 |
| isotope_shift | 130 | 74 | 31 | 14 | 130 | 74 | 31 | 14 |
| level_energy | 101 | 131 | 47 | 12 | 101 | 131 | 47 | 12 |
| lifetime | 131 | 59 | 23 | 1 | 131 | 59 | 23 | 1 |
| magic_wavelength | 0 | 5 | 0 | 0 | 0 | 5 | 0 | 0 |
| other:blockade_radius | 1 | 0 | 0 | 0 | 1 | 0 | 0 | 0 |
| other:level_separation | 25 | 10 | 0 | 12 | 25 | 10 | 0 | 12 |
| other:magic_frequency | 0 | 1 | 0 | 0 | 0 | 1 | 0 | 0 |
| other:transition_energy | 4 | 2 | 0 | 0 | 4 | 2 | 0 | 0 |
| other:wavenumber_vacuum | 4 | 2 | 0 | 0 | 4 | 2 | 0 | 0 |
| polarizability | 16 | 7 | 2 | 0 | 16 | 7 | 2 | 0 |
| quantum_defect | 5 | 1 | 24 | 0 | 5 | 1 | 24 | 0 |
| reduced_e1 | 10 | 3 | 11 | 0 | 10 | 3 | 11 | 0 |
| reduced_e2 | 0 | 1 | 0 | 0 | 0 | 1 | 0 | 0 |
| stark_polarizability | 15 | 59 | 5 | 0 | 15 | 59 | 5 | 0 |
| transition_frequency | 120 | 201 | 194 | 11 | 120 | 201 | 194 | 11 |
| tuneout_wavelength | 0 | 2 | 1 | 0 | 0 | 2 | 1 | 0 |
| Total | 726 | 1093 | 416 | 266 | 726 | 1093 | 416 | 266 |

## K and Cs level and frequency judges

The old counts use c5ca1ef. Judged counts include no-answer rows. Median r uses numerical r values.

| Element | Scope | Quantity | Paper | Old judged | Old pass | Old fail | Old median r | New judged | New pass | New fail | New median r |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| K | element | level_energy | Peper | 30 | 0 | 30 | 21.08315 | 30 | 0 | 30 | 21.08315 |
| K | element | level_energy | Other than Peper | 0 | 0 | 0 | — | 0 | 0 | 0 | — |
| K | element | transition_frequency | Peper | 0 | 0 | 0 | — | 0 | 0 | 0 | — |
| K | element | transition_frequency | Other than Peper | 7 | 0 | 7 | 255.846 | 2 | 1 | 1 | 1.94020271 |
| K | element | combined | Peper | 30 | 0 | 30 | 21.08315 | 30 | 0 | 30 | 21.08315 |
| K | element | combined | Other than Peper | 7 | 0 | 7 | 255.846 | 2 | 1 | 1 | 1.94020271 |
| K | 39K | level_energy | Peper | 30 | 0 | 30 | 21.08315 | 30 | 0 | 30 | 21.08315 |
| K | 39K | level_energy | Other than Peper | 0 | 0 | 0 | — | 0 | 0 | 0 | — |
| K | 39K | transition_frequency | Peper | 0 | 0 | 0 | — | 0 | 0 | 0 | — |
| K | 39K | transition_frequency | Other than Peper | 3 | 0 | 3 | 132.561 | 2 | 1 | 1 | 1.94020271 |
| K | 39K | combined | Peper | 30 | 0 | 30 | 21.08315 | 30 | 0 | 30 | 21.08315 |
| K | 39K | combined | Other than Peper | 3 | 0 | 3 | 132.561 | 2 | 1 | 1 | 1.94020271 |
| Cs | element | level_energy | Deiglmayr | 0 | 0 | 0 | — | 0 | 0 | 0 | — |
| Cs | element | level_energy | Bai | 0 | 0 | 0 | — | 0 | 0 | 0 | — |
| Cs | element | level_energy | Other than Deiglmayr | 0 | 0 | 0 | — | 0 | 0 | 0 | — |
| Cs | element | level_energy | Other than Bai | 0 | 0 | 0 | — | 0 | 0 | 0 | — |
| Cs | element | transition_frequency | Deiglmayr | 32 | 32 | 0 | 0.5120815 | 32 | 32 | 0 | 0.5120815 |
| Cs | element | transition_frequency | Bai | 0 | 0 | 0 | — | 0 | 0 | 0 | — |
| Cs | element | transition_frequency | Other than Deiglmayr | 92 | 5 | 87 | 47.52335 | 90 | 3 | 87 | 64.1717 |
| Cs | element | transition_frequency | Other than Bai | 124 | 37 | 87 | 27.54365 | 122 | 35 | 87 | 27.78355 |
| Cs | element | combined | Deiglmayr | 32 | 32 | 0 | 0.5120815 | 32 | 32 | 0 | 0.5120815 |
| Cs | element | combined | Bai | 0 | 0 | 0 | — | 0 | 0 | 0 | — |
| Cs | element | combined | Other than Deiglmayr | 92 | 5 | 87 | 47.52335 | 90 | 3 | 87 | 64.1717 |
| Cs | element | combined | Other than Bai | 124 | 37 | 87 | 27.54365 | 122 | 35 | 87 | 27.78355 |
| Cs | 133Cs | level_energy | Deiglmayr | 0 | 0 | 0 | — | 0 | 0 | 0 | — |
| Cs | 133Cs | level_energy | Bai | 0 | 0 | 0 | — | 0 | 0 | 0 | — |
| Cs | 133Cs | level_energy | Other than Deiglmayr | 0 | 0 | 0 | — | 0 | 0 | 0 | — |
| Cs | 133Cs | level_energy | Other than Bai | 0 | 0 | 0 | — | 0 | 0 | 0 | — |
| Cs | 133Cs | transition_frequency | Deiglmayr | 32 | 32 | 0 | 0.5120815 | 32 | 32 | 0 | 0.5120815 |
| Cs | 133Cs | transition_frequency | Bai | 0 | 0 | 0 | — | 0 | 0 | 0 | — |
| Cs | 133Cs | transition_frequency | Other than Deiglmayr | 92 | 5 | 87 | 47.52335 | 90 | 3 | 87 | 64.1717 |
| Cs | 133Cs | transition_frequency | Other than Bai | 124 | 37 | 87 | 27.54365 | 122 | 35 | 87 | 27.78355 |
| Cs | 133Cs | combined | Deiglmayr | 32 | 32 | 0 | 0.5120815 | 32 | 32 | 0 | 0.5120815 |
| Cs | 133Cs | combined | Bai | 0 | 0 | 0 | — | 0 | 0 | 0 | — |
| Cs | 133Cs | combined | Other than Deiglmayr | 92 | 5 | 87 | 47.52335 | 90 | 3 | 87 | 64.1717 |
| Cs | 133Cs | combined | Other than Bai | 124 | 37 | 87 | 27.54365 | 122 | 35 | 87 | 27.78355 |

## Rows that moved from pass to fail against c5ca1ef

None.

## Rows that stopped judging against c5ca1ef

| Species | Series | Mapping | Old status | Old r | Reason |
| --- | --- | --- | --- | --- | --- |
| 133Cs | Ip | cs133.ionization_energy.6s_2s1_2.deiglmayr2016 | pass | 0.0 | this row is the source of a catalog number |
| 133Cs | P1/2 | cs133.transition_frequency.6s_2s1_2-6p_2p1_2.gerginov2006 | pass | 2.54789 | this row is the source of a catalog number |
| 133Cs | P3/2 | cs133.transition_frequency.6s_2s1_2-6p_2p3_2.udem2000 | pass | 0.119166 | this row is the source of a catalog number |
| 133Cs | f5/2 | cs133.quantum_defect.nf5_2.d0.allinson2025 | — | — | embedded catalog input |
| 133Cs | f5/2 | cs133.quantum_defect.nf5_2.d0.bai2023 | — | — | this row is the source of a catalog number |
| 133Cs | f5/2 | cs133.quantum_defect.nf5_2.d0.shen2025 | — | — | embedded catalog input |
| 133Cs | f5/2 | cs133.quantum_defect.nf5_2.d2.allinson2025 | — | — | embedded catalog input |
| 133Cs | f5/2 | cs133.quantum_defect.nf5_2.d2.bai2023 | — | — | this row is the source of a catalog number |
| 133Cs | f5/2 | cs133.quantum_defect.nf5_2.d2.shen2025 | — | — | embedded catalog input |
| 133Cs | f7/2 | cs133.quantum_defect.nf7_2.d0.allinson2025 | — | — | embedded catalog input |
| 133Cs | f7/2 | cs133.quantum_defect.nf7_2.d0.bai2023 | — | — | this row is the source of a catalog number |
| 133Cs | f7/2 | cs133.quantum_defect.nf7_2.d0.shen2025 | — | — | embedded catalog input |
| 133Cs | f7/2 | cs133.quantum_defect.nf7_2.d2.allinson2025 | — | — | embedded catalog input |
| 133Cs | f7/2 | cs133.quantum_defect.nf7_2.d2.bai2023 | — | — | this row is the source of a catalog number |
| 133Cs | f7/2 | cs133.quantum_defect.nf7_2.d2.shen2025 | — | — | embedded catalog input |
| 171Yb | 3P0 | yb171.transition_frequency.6s2_1s0-6s6p_3p0.goti2023 | fail | 2406930000.0 | this row is the source of a catalog number |
| 171Yb | Ip | yb171.ionization_energy.6s2_1s0.kroeze2025 | pass | 2.0 | this row is the source of a catalog number |
| 174Yb | 1P1 | yb174.transition_frequency.6s2_1s0-6s6p_1p1.kleinert2016 | fail | 437.524 | this row is the source of a catalog number |
| 174Yb | 3P0 | yb174.transition_frequency.6s2_1s0-6s6p_3p0.poli2008.ono2022 | fail | 374411000.0 | this row is the source of a catalog number |
| 23Na | P1/2 | na23.transition_frequency.3s1_2-3p1_2.mashburn2026 | pass | 0.251094 | this row is the source of a catalog number |
| 23Na | P3/2 | na23.transition_frequency.3s1_2-3p3_2.mashburn2026 | pass | 2.28824 | this row is the source of a catalog number |
| 24Mg | 3P1 | mg24.transition_frequency.3s2_1s0-3s3p_3p1.friebe2011 | fail | 1920340.0 | this row is the source of a catalog number |
| 24Mg+ | P3/2 | mg24+.transition_frequency.3s1_2-3p3_2.batteiger2009 | fail | 7982.59 | this row quotes the measurement used by the catalog |
| 24Mg+ | P3/2 | mg24+.transition_frequency.3s1_2-3p3_2.herrmann2009 | fail | 7982.59 | this row is the source of a catalog number |
| 39K | Ip | k39.ionization_energy.4s1_2.peper2019 | pass | 0.0 | this row is the source of a catalog number |
| 39K | P1/2 | k39.level_energy.5p1_2.johansson1972 | — | — | this row is the source of a catalog number |
| 39K | P1/2 | k39.transition_frequency.4s1_2-4p1_2.tiecke | fail | 255.846 | this row is the source of a catalog number |
| 39K | P3/2 | k39.level_energy.4p3_2.falke2006 | — | — | this row is the source of a catalog number |
| 39K | P3/2 | k39.level_energy.5p3_2.johansson1972 | — | — | this row is the source of a catalog number |
| 40Ca | 1P1 | ca40.transition_frequency.1s0-1p1.salumbides2011 | fail | 393.308 | this row is the source of a catalog number |
| 40Ca | 3P1 | ca40.transition_frequency.1s0-3p1.wilpers2007 | fail | 6818720.0 | this row is the source of a catalog number |
| 40Ca+ | D5/2 | ca40+.transition_frequency.4s_2s1_2-3d_2d5_2.zhang2023 | fail | 2216320000.0 | this row is the source of a catalog number |
| 40Ca+ | P1/2 | ca40+.transition_frequency.4s_2s1_2-4p_2p1_2.wolf2008 | fail | 174.022 | this row is the source of a catalog number |
| 40K | P1/2 | k40.transition_frequency.4s1_2-4p1_2.tiecke | fail | 1503.76 | this row is the source of a catalog number |
| 40K | P3/2 | k40.transition_frequency.4s1_2-4p3_2.tiecke | fail | 1251.28 | this row is the source of a catalog number |
| 41K | P1/2 | k41.transition_frequency.4s1_2-4p1_2.tiecke | fail | 252.314 | this row is the source of a catalog number |
| 41K | P3/2 | k41.transition_frequency.4s1_2-4p3_2.tiecke | fail | 1828.36 | this row is the source of a catalog number |
| 6Li | P3/2 | li6.transition_frequency.2s1_2-2p3_2.cog.li2020 | fail | 317658.0 | this row is the source of a catalog number |
| 6Li | S1/2 | li6.transition_frequency.2s1_2-3s1_2.sanchez2009 | fail | 584.047 | this row is the source of a catalog number |
| 7Li | P3/2 | li7.transition_frequency.2s1_2-2p3_2.cog.brown2013 | fail | 31764.5 | this row is the source of a catalog number |
| 7Li | S1/2 | li7.transition_frequency.2s1_2-3s1_2.sanchez2009 | fail | 778.837 | this row is the source of a catalog number |
| 85Rb | D3/2 | rb85.quantum_defect.nd3_2.delta0.li2003 | — | — | this row is the source of a catalog number |
| 85Rb | D3/2 | rb85.quantum_defect.nd3_2.delta2.li2003 | — | — | this row is the source of a catalog number |
| 85Rb | D5/2 | rb85.quantum_defect.nd5_2.delta0.li2003 | — | — | this row is the source of a catalog number |
| 85Rb | D5/2 | rb85.quantum_defect.nd5_2.delta2.li2003 | — | — | this row is the source of a catalog number |
| 85Rb | S1/2 | rb85.quantum_defect.ns1_2.delta0.li2003 | — | — | this row is the source of a catalog number |
| 85Rb | S1/2 | rb85.quantum_defect.ns1_2.delta2.li2003 | — | — | this row is the source of a catalog number |
| 87Rb | D3/2 | rb87.quantum_defect.nd3_2.delta0.mack2011 | — | — | this row is the source of a catalog number |
| 87Rb | D3/2 | rb87.quantum_defect.nd3_2.delta2.mack2011 | — | — | this row is the source of a catalog number |
| 87Rb | D5/2 | rb87.quantum_defect.nd5_2.delta0.mack2011 | — | — | this row is the source of a catalog number |
| 87Rb | D5/2 | rb87.quantum_defect.nd5_2.delta2.mack2011 | — | — | this row is the source of a catalog number |
| 87Rb | P3/2 | rb87.transition_frequency.5s1_2-5p3_2.steck | pass | 0.346772 | this row is the source of a catalog number |
| 87Rb | S1/2 | rb87.quantum_defect.ns1_2.delta0.mack2011 | — | — | this row is the source of a catalog number |
| 87Rb | S1/2 | rb87.quantum_defect.ns1_2.delta2.mack2011 | — | — | this row is the source of a catalog number |
| 88Sr | 3P0 | freq.5_1S0-5_3P0 | fail | 53575400.0 | this row is the source of a catalog number |
| 88Sr | 3P1 | freq.5_1S0-5_3P1 | fail | 14128.6 | this row is the source of a catalog number |
| 88Sr | 3P2 | freq.5_1S0-5_3P2 | fail | 50043.3 | this row is the source of a catalog number |
| 88Sr | Ip | ip.couturier | pass | 0.106939 | this row is the source of a catalog number |
| 88Sr+ | D5/2 | sr88+.transition_frequency.5s_2s1_2-4d_2d5_2.lindvall2025_tai | fail | 5491190000.0 | this row is the source of a catalog number |
| 88Sr+ | P1/2 | sr88+.transition_frequency.5s_2s1_2-5p_2p1_2.palmes2026 | fail | 1119.84 | this row is the source of a catalog number |
| 9Be+ | P1/2 | be9+.transition_frequency.2s_2s1_2-2p_1_2.krieger2016 | fail | 16.3682 | this row is the source of a catalog number |

## Largest remaining level and frequency misses

| Species | Series | Mapping | r | Fugu | Reference | Unit |
| --- | --- | --- | --- | --- | --- | --- |
| 133Cs | F7/2 | cs133.transition_frequency.6s1_2f3-32f7_2.shen2025 | 239371.0 | 938327953909.3461 | 938322783490.2 | kHz |
| 133Cs | F7/2 | cs133.transition_frequency.6s1_2f3-55f7_2.shen2025 | 239362.0 | 940458514236.0719 | 940453344017.7 | kHz |
| 133Cs | F7/2 | cs133.transition_frequency.6s1_2f3-58f7_2.shen2025 | 233949.0 | 940568304554.7463 | 940563134272.9 | kHz |
| 133Cs | F7/2 | cs133.transition_frequency.6s1_2f3-40f7_2.shen2025 | 230819.0 | 939487802191.402 | 939482631848.9 | kHz |
| 133Cs | F7/2 | cs133.transition_frequency.6s1_2f3-35f7_2.shen2025 | 224804.0 | 938856680070.037 | 938851509582.6 | kHz |
| 171Yb | 3P1 | yb171.transition_frequency.6s2_1s0-6s6p_3p1.kroeze2025 | 1660.31 | 539.3886260768459 | 539.38842684 | THz |
| 171Yb | .7034283_S / .5615357_S | yb171.transition_frequency.s_f1-2.nu41.7034283-s_f3-2.nu42.5615357.peper2025 | 82.4829 | 75502.24170644725 | 75510.49 | MHz |
| 171Yb | .2815828_D / .5614817_S | yb171.transition_frequency.d_f5-2.nu42.2815828-s_f3-2.nu43.5614817.peper2025 | 11.0905 | 106548.9109488376 | 106550.02 | MHz |
| 171Yb | .2815256_D / .5614339_S | yb171.transition_frequency.d_f5-2.nu43.2815256-s_f3-2.nu44.5614339.peper2025 | 5.27136 | 99434.7171364086 | 99434.19 | MHz |
| 171Yb | 1P1 | yb171.transition_frequency.6s2_1s0-6s6p_1p1.kroeze2025 | 3.579 | 751.5274739631961 | 751.5274711 | THz |
| 173Yb | 3P0 | yb173.transition_frequency.6s2_1s0-6s6p_3p0.clivati2016.ono2022 | 39046.0 | 518294577235728.3 | 518294576845268.0 | Hz |
| 174Yb | 1S0 / 3P1 | yb174.transition_frequency.6s53s_1s0-6s55p_3p1.lehec2017thesis | 98541.2 | 139969.7773819706 | 90699.2 | MHz |
| 174Yb | 1S0 / 3P1 | yb174.transition_frequency.6s62s_1s0-6s65p_3p1.lehec2017thesis | 58199.8 | 111970.49935738336 | 82870.6 | MHz |
| 174Yb | 3D2 / 3P2 | yb174.transition_frequency.6s30d_3d2-6s31p_3p2.peper2025 | 38665.9 | -51090.80640187817 | -54957.4 | MHz |
| 174Yb | 3D2 / 3P2 | yb174.transition_frequency.6s34d_3d2-6s36p_3p2.peper2025 | 28278.1 | 174906.54750141097 | 172078.74 | MHz |
| 174Yb | 3D2 / 3P0 | yb174.transition_frequency.6s30d_3d2-6s31p_3p0.peper2025 | 27218.2 | -245649.1949158443 | -218431.0 | MHz |
| 1H | S1/2 | h1.transition_frequency.1s_1_2-2s_1_2.parthey2011.primary | 2298950000.0 | 2466038423667923.5 | 2466061413187035.0 | Hz |
| 1H | S1/2 | h1.transition_frequency.1s_1_2-2s_1_2.parthey2011 | 2298950000.0 | 2466038423667.9233 | 2466061413187.035 | kHz |
| 1H | S1/2 | h1.transition_frequency.1s_1_2-2s_1_2.matveev2013 | 2089960000.0 | 2466038423667.9233 | 2466061413187.018 | kHz |
| 1H | S1/2 | h1.transition_frequency.1s_1_2_f1-3s_1_2_f1.grinin2020 | 43156700.0 | 2922711863872.156 | 2922742936716.72 | kHz |
| 1H | S1/2 | h1.transition_frequency.1s_1_2-3s_1_2.grinin2020 | 43156700.0 | 2922712205828.65 | 2922743278665.79 | kHz |
| 23Na | D5/2 | na23.level_energy.4d2d5_2.sansonetti2008 | 3627.82 | 34555.98464014623 | 34548.729 | cm^-1 |
| 23Na | D3/2 | na23.level_energy.4d2d3_2.sansonetti2008 | 3610.32 | 34555.98464014623 | 34548.764 | cm^-1 |
| 23Na | D5/2 | na23.level_energy.5d2d5_2.sansonetti2008 | 983.59 | 37038.71918092495 | 37036.752 | cm^-1 |
| 23Na | D3/2 | na23.level_energy.5d2d3_2.sansonetti2008 | 973.59 | 37038.71918092495 | 37036.772 | cm^-1 |
| 23Na | D5/2 | na23.level_energy.6d2d5_2.sansonetti2008 | 296.351 | 38387.847701122526 | 38387.255 | cm^-1 |
| 24Mg | 3P0 / 3P1 | mg24.transition_frequency.3s3p_3p0-3s3p_3p1.godone.kulosa2015 | 156427000.0 | 601261515180.9619 | 601277157870.0 | Hz |
| 24Mg | 3P0 / 3P1 | mg24.transition_frequency.3s3p_3p0-3s3p_3p1.godone.friebe2008 | 26071100.0 | -601261515181.0823 | -601277157869.1 | Hz |
| 24Mg | 3P0 | mg24.transition_frequency.3s2_1s0-3s3p_3p0.friebe2011 | 325889.0 | 655058662324549.1 | 655058646681861.0 | Hz |
| 24Mg | 3P0 | mg24.transition_frequency.3s2_1s0-3s3p_3p0.friebe2008 | 9776.78 | 655058662324.5492 | 655058646681.7 | kHz |
| 24Mg+ | P1/2 / P3/2 | mg24+.transition_frequency.3p1_2-3p3_2.batteiger2009 | 7607.31 | 2743922.323602061 | 2744591.767 | MHz |
| 24Mg+ | P1/2 | mg24+.transition_frequency.3s1_2-3p1_2.batteiger2009 | 4184.04 | 1069339012.0063978 | 1069338342.56 | MHz |
| 24Mg+ | P1/2 | mg24+.transition_frequency.3s1_2-3p1_2.pickering.via_batteiger2009 | 11.9834 | 1069339012.0063978 | 1069338293.0 | MHz |
| 39K | P1/2 | k39.level_energy.22p1_2.peper2019 | 498.589 | 34743.14341472689 | 34743.1426469 | cm^-1 |
| 39K | P3/2 | k39.level_energy.22p3_2.peper2019 | 384.745 | 34743.223303391525 | 34743.2226878 | cm^-1 |
| 39K | P1/2 | k39.level_energy.25p1_2.peper2019 | 316.166 | 34807.432628397015 | 34807.4321004 | cm^-1 |
| 39K | P3/2 | k39.level_energy.23p3_2.peper2019 | 311.226 | 34767.681680257985 | 34767.6811325 | cm^-1 |
| 39K | P3/2 | k39.level_energy.25p3_2.peper2019 | 261.249 | 34807.48546628587 | 34807.48503 | cm^-1 |
| 40Ca | 3P1 / 3S1 | ca40.transition_frequency.4s4p_3p1-4s5s_3s1.stalnaker2007 | 4521.33 | 489544032518.7353 | 489544285713.0 | kHz |
| 40Ca | 3P2 / 3S1 | ca40.transition_frequency.4s4p_3p2-4s5s_3s1.stalnaker2007 | 27.2048 | 486369853.1570816 | 486370098.0 | MHz |
| 40Ca+ | P3/2 | ca40+.level_energy.5p_2p3_2.andrijauskas2021 | 437855.0 | 1830216.9025649668 | 1817081.257 | GHz |
| 40Ca+ | P3/2 | ca40+.transition_frequency.4s_2s1_2-4p_2p3_2.shi2017 | 5144.47 | 761904544459.5199 | 761905012606.0 | kHz |
| 40Ca+ | D3/2 / P1/2 | ca40+.transition_frequency.3d_2d3_2-4p_2p1_2.gebert2015 | 1355.27 | 346000364973.29803 | 346000234867.0 | kHz |
| 40Ca+ | P3/2 | ca40+.transition_frequency.4s_2s1_2-4p_2p3_2.wolf2009 | 936.481 | 761904544.4595199 | 761905012.7 | MHz |
| 40Ca+ | P1/2 | ca40+.level_energy.23p_2p1_2.mokhberi2019 | 414.217 | 94807.63311332071 | 94807.7988 | cm^-1 |
| 6Li | P1/2 | li6.transition_frequency.2s1_2_f1_2-2p1_2_f3_2.li2020 | 12121700.0 | 446799454.2981859 | 446789756.9439 | MHz |
| 6Li | P1/2 | li6.transition_frequency.2s1_2_f3_2-2p1_2_f3_2.li2020 | 10774800.0 | 446799226.0929267 | 446789528.7442 | MHz |
| 6Li | P1/2 | li6.transition_frequency.2s1_2_f3_2-2p1_2_f1_2.li2020 | 10774300.0 | 446799199.4658231 | 446789502.6393 | MHz |
| 6Li | P1/2 | li6.transition_frequency.2s1_2_f1_2-2p1_2_f1_2.li2020 | 4216010.0 | 446799427.6710823 | 446789730.8424 | MHz |
| 6Li | P1/2 | li6.transition_frequency.2s1_2_f3_2-2p1_2_f3_2.sansonetti2011.via_li2020 | 969738.0 | 446799226.0929267 | 446789528.716 | MHz |
| 7Li | P1/2 | li7.transition_frequency.2s1_2-2p1_2.sansonetti2011.via_nasiri2023 | 86497.5 | 14903.665400000004 | 14903.6481005 | cm^-1 |
| 85Rb | P1/2 | rb85.transition_frequency.5s1_2f3-5p1_2f3.banerjee2002 | 2379.13 | 377106349.4036752 | 377106271.606 | MHz |
| 85Rb | P1/2 | rb85.transition_frequency.5s1_2f3-6p1_2f3.glaser2019 | 742.523 | 710.9590263948509 | 710.95936053 | THz |
| 85Rb | P1/2 | rb85.transition_frequency.5s1_2f2-6p1_2f3.glaser2019 | 740.162 | 710.9620621272899 | 710.9623952 | THz |
| 85Rb | P1/2 | rb85.transition_frequency.5s1_2f3-6p1_2f2.glaser2019 | 739.927 | 710.9589092329538 | 710.9592422 | THz |
| 85Rb | P1/2 | rb85.transition_frequency.5s1_2f2-6p1_2f2.glaser2019 | 737.255 | 710.9619449653926 | 710.96227673 | THz |
| 87Rb | P1/2 | rb87.transition_frequency.5s1_2f2-6p1_2f2.glaser2019 | 1019.99 | 710.9577799235897 | 710.95823892 | THz |
| 87Rb | P1/2 | rb87.transition_frequency.5s1_2f1-6p1_2f2.glaser2019 | 1018.12 | 710.9646146062005 | 710.96507276 | THz |
| 87Rb | P1/2 | rb87.transition_frequency.5s1_2f1-6p1_2f1.glaser2019 | 1016.44 | 710.9643499008967 | 710.9648073 | THz |
| 87Rb | P1/2 | rb87.transition_frequency.5s1_2f2-6p1_2f1.glaser2019 | 1011.8 | 710.9575152182858 | 710.95797053 | THz |
| 87Rb | S1/2 | rb87.transition_frequency.5s1_2f2-7s1_2f2.marian2005 | 925.318 | 788794728206.9963 | 788794768921.0 | kHz |
| 87Sr | 3D3 | sr87.level_energy.5s50d_3d3_f11_2.ding2018 | 47.4244 | 45883.28056632539 | 45883.3849 | cm^-1 |
| 87Sr | 3D3 | sr87.level_energy.5s60d_3d3_f9_2.ding2018 | 43.7172 | 45898.847022205926 | 45898.9432 | cm^-1 |
| 87Sr | 3D2 | sr87.level_energy.5s60d_3d2_f9_2.ding2018 | 37.6872 | 45898.942311769504 | 45898.8594 | cm^-1 |
| 87Sr | 3D3 | sr87.level_energy.5s50d_3d3_f7_2.ding2018 | 25.3228 | 45883.381689837806 | 45883.4374 | cm^-1 |
| 87Sr | 3D3 | sr87.level_energy.5s98d_3d3_f13_2.ding2018 | 14.6377 | 45920.059397098186 | 45920.0916 | cm^-1 |
| 88Sr | 3P0 / 3D1 | freq.5_3P0-6_3D1 | 23896800.0 | 761121828.2552035 | 760524409.251 | MHz |
| 88Sr | 3P2 / 3D1 | freq.5_3P2-5_3D1 | 2227830.0 | 607289585.703596 | 602833924.9 | MHz |
| 88Sr | 3P2 / 3D2 | freq.5_3P2-6_3D2 | 1412070.0 | 746077091.7884898 | 743252960.0 | MHz |
| 88Sr | 3P2 / 3D3 | freq.5_3P2-5_3D3 | 148498.0 | 604273502.1728303 | 603976506.6 | MHz |
| 88Sr | 3P2 / 3D1 | freq.5_3P2-6_3D1 | 119495.0 | 743702651.9692104 | 743105177.0 | MHz |
| 88Sr+ | D5/2 / P3/2 | sr88+.transition_frequency.4d_2d5_2-5p_2p3_2.palmes2026 | 1420.08 | 290211632.44708467 | 290210780.4 | MHz |
| 88Sr+ | P3/2 | sr88+.transition_frequency.5s_2s1_2-5p_2p3_2.palmes2026 | 1420.07 | 734990676.5425698 | 734989824.5 | MHz |
| 88Sr+ | D3/2 | sr88+.transition_frequency.5s_2s1_2-4d_2d3_2.palmes2026 | 1343.71 | 436374903.9402195 | 436373694.6 | MHz |
| 88Sr+ | D3/2 / P1/2 | sr88+.transition_frequency.4d_2d3_2-5p_2p1_2.palmes2026 | 1099.4 | 274587934.35978025 | 274589143.7 | MHz |
| 88Sr+ | D3/2 / P3/2 | sr88+.transition_frequency.4d_2d3_2-5p_2p3_2.palmes2026 | 595.496 | 298615772.60235023 | 298616129.9 | MHz |
| 9Be+ | P3/2 | be9+.transition_frequency.2s_2s1_2-2p_3_2.krieger2016 | 93.2659 | 957396807.9816556 | 957396616.6 | MHz |

## Final validation

| Command | Exit | Last output line |
| --- | --- | --- |
| make ground-truth | 0 | test result: ok. 40 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 339.26s |
| make check | 0 | OK: 28 atom files and index.json match canonical_db.json |
