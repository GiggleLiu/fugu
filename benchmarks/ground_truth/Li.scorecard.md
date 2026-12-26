138 judged: 61 pass, 77 fail, 0 no answer. 19 shown for information. 85 not yet mapped.

Median miss is the absolute error divided by the reference magnitude (rel) for judged answers with a nonzero reference. The five bands count relative misses. Quantities listed in [the miss policy](../../tools/ground_truth_miss.json) use the absolute error in one common unit (abs). Other units counts judged answers excluded from the absolute median because their units could not be converted.

## catalog_input

Shown for information because this derived interval is the difference of catalog anchor inputs or this row is the source of a catalog number or this row quotes the measurement used by the catalog.

N = 0, median r = n/a, within 1: 0, within 3: 0, within 10: 0.

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| other:fine_structure_interval | abs n/a | — | — | — | — | — | 0 |
| transition_frequency | rel n/a | 0 | 0 | 0 | 0 | 0 | — |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| li6.fine_structure_interval.2p.li2020 | 10052.7804 MHz | 0.00180000 | 10052.8 | 1.96231e-7 | 0.000109017 | info |  |  |
| li6.transition_frequency.2s1_2-2p1_2.cog.li2020 | 446789596.1094 MHz | 0.000800000 | 4.46790e8 | 0.00000 | 0.00000 | info | 13510505.43 | n/a |
| li6.transition_frequency.2s1_2-2p3_2.cog.li2020 | 446799648.8898 MHz | 0.00160000 | 4.46800e8 | 2.38419e-7 | 0.000149012 | info | 6819486.72 | n/a |
| li6.transition_frequency.2s1_2-3s1_2.sanchez2009 | 815606727.71 MHz | 0.240000 | 8.15607e8 | 0.00000 | 0.00000 | info | 50981.96 | n/a |
| li7.fine_structure_interval.2p.brown2013 | 10053.31 MHz | 0.0170000 | 10053.3 | -1.49245e-5 | 0.000877911 | info |  |  |
| li7.transition_frequency.2s1_2-2p1_2.sansonetti2011.via_nasiri2023 | 14903.6481005 cm^-1 | 2.00000e-7 | 14903.6 | 4.38377e-6 | 21.9189 | info | 45830.40 | 90821.54 |
| li7.transition_frequency.2s1_2-2p3_2.cog.brown2013 | 446810183.163 MHz | 0.0160000 | 4.46810e8 | -5.96046e-8 | 3.72529e-6 | info | 23556.60 | 22539.80 |
| li7.transition_frequency.2s1_2-3s1_2.sanchez2009 | 815618181.57 MHz | 0.180000 | 8.15618e8 | 1.19209e-7 | 6.62274e-7 | info | 4343.40 | 4184.18 |

## differential_polarizability

N = 3, median r = 0.636733, within 1: 2, within 3: 2, within 10: 2.

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| polarizability | rel 0.00468750 | 0 | 1 | 2 | 0 | 0 | — |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| li7.polarizability_difference.2s-2p1_2.hunter1991 | -37.146 a.u. | 0.0170000 | -37.3201 | -0.174122 | 10.2425 | fail |  |  |
| li7.polarizability_difference.2s-2p1_2.windholz1992 | -37.11 a.u. | 0.330000 | -37.3201 | -0.210122 | 0.636733 | pass |  |  |
| li7.polarizability_difference.2s-2p3_2.windholz1992 | -37.3 a.u. | 0.420000 | -37.2991 | 0.000863816 | 0.00205671 | pass |  |  |

## fine_structure_interval

N = 9, median r = 2.17216, within 1: 3, within 3: 6, within 10: 9.

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| other:fine_structure_interval | abs 0.0830149 MHz | — | — | — | — | — | 0 |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| li6.fine_structure_interval.2p.brog1967.via_brown2013 | 10052.76 MHz | 0.220000 | 10052.8 | 0.0204002 | 0.0927282 | pass |  |  |
| li6.fine_structure_interval.2p.brown2013 | 10052.779 MHz | 0.0170000 | 10052.8 | 0.00140020 | 0.0823645 | pass |  |  |
| li6.fine_structure_interval.2p.das2007.via_brown2013 | 10052.862 MHz | 0.0410000 | 10052.8 | -0.0815998 | 1.99024 | pass |  |  |
| li6.fine_structure_interval.2p.noble2006.via_brown2013 | 10052.964 MHz | 0.0500000 | 10052.8 | -0.183600 | 3.67200 | fail |  |  |
| li6.fine_structure_interval.2p.sansonetti2011.via_brown2013 | 10052.799 MHz | 0.0220000 | 10052.8 | -0.0185998 | 0.845446 | pass |  |  |
| li6.fine_structure_interval.2p.walls2003.via_brown2013 | 10052.044 MHz | 0.0910000 | 10052.8 | 0.736400 | 8.09231 | info |  |  |
| li7.fine_structure_interval.10p.oxley2010 | 74.97 MHz | 0.740000 | 76.7320 | 1.76201 | 2.38110 | pass |  |  |
| li7.fine_structure_interval.2p.das2007.via_brown2013 | 10051.999 MHz | 0.0410000 | 10053.3 | 1.31099 | 31.9752 | info |  |  |
| li7.fine_structure_interval.2p.noble2006.via_brown2013 | 10053.119 MHz | 0.0580000 | 10053.3 | 0.190985 | 3.29285 | fail |  |  |
| li7.fine_structure_interval.2p.orth1975.via_brown2013 | 10053.184 MHz | 0.0580000 | 10053.3 | 0.125985 | 2.17216 | pass |  |  |
| li7.fine_structure_interval.2p.sansonetti2011.via_brown2013 | 10053.393 MHz | 0.0210000 | 10053.3 | -0.0830149 | 3.95309 | fail |  |  |
| li7.fine_structure_interval.2p.walls2003.via_brown2013 | 10052.37 MHz | 0.110000 | 10053.3 | 0.939985 | 8.54532 | info |  |  |

## hyperfine_constant

N = 90, median r = 7.47066, within 1: 30 (33.3%), within 3: 41 (45.6%), within 10: 49 (54.4%).

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| hyperfine_constant | rel 0.0157893 | 0 | 0 | 13 | 51 | 26 | — |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| li6.hyperfine_constant.2p1_2.a.das2008.via_allegrini2022 | 17.394 MHz | 0.00400000 | 17.1322 | -0.261845 | 65.4612 | fail |  |  |
| li6.hyperfine_constant.2p1_2.a.li2020rui2021.via_allegrini2022 | 17.4021 MHz | 0.000900000 | 17.1322 | -0.269945 | 299.939 | fail |  |  |
| li6.hyperfine_constant.2p1_2.a.li2021.via_allegrini2022 | 17.408 MHz | 0.0130000 | 17.1322 | -0.275845 | 21.2188 | fail |  |  |
| li6.hyperfine_constant.2p1_2.a.nagourney1978.via_allegrini2022 | 17.8 MHz | 0.300000 | 17.1322 | -0.667845 | 2.22615 | pass |  |  |
| li6.hyperfine_constant.2p1_2.a.noble2006.via_allegrini2022 | 17.407 MHz | 0.0370000 | 17.1322 | -0.274845 | 7.42824 | fail |  |  |
| li6.hyperfine_constant.2p1_2.a.orth1974.via_allegrini2022 | 17.375 MHz | 0.0180000 | 17.1322 | -0.242845 | 13.4914 | fail |  |  |
| li6.hyperfine_constant.2p1_2.a.sansonetti2011.via_allegrini2022 | 17.407 MHz | 0.0100000 | 17.1322 | -0.274845 | 27.4845 | fail |  |  |
| li6.hyperfine_constant.2p1_2.a.walls2003.via_allegrini2022 | 17.386 MHz | 0.0310000 | 17.1322 | -0.253845 | 8.18854 | fail |  |  |
| li6.hyperfine_constant.2p1_2.a.wavg.allegrini2022 | 17.4017 MHz | 0.000900000 | 17.1322 | -0.269545 | 299.494 | fail |  |  |
| li6.hyperfine_constant.2p1_2.a.windholz1990.via_allegrini2022 | 16.81 MHz | 0.700000 | 17.1322 | 0.322155 | 0.460222 | pass |  |  |
| li6.hyperfine_constant.2p3_2.a.orth1974.via_allegrini2022 | -1.155 MHz | 0.00800000 | -0.919657 | 0.235343 | 29.4178 | fail |  |  |
| li6.hyperfine_constant.2p3_2.b.orth1974.via_allegrini2022 | -0.1 MHz | 0.140000 | -0.00431906 | 0.0956809 | 0.683435 | pass |  |  |
| li6.hyperfine_constant.2s1_2.a.arimondo1977.via_allegrini2022 | 152.1368407 MHz | 2.00000e-6 | 150.557 | -1.58024 | 790118 | fail |  |  |
| li6.hyperfine_constant.2s1_2.a.arimondo1977.via_noertershaeuser2011 | 152.13684 MHz | 3.00000e-6 | 150.557 | -1.58024 | 526745 | fail |  |  |
| li6.hyperfine_constant.2s1_2.a.lorenzen1982.via_allegrini2022 | 151 MHz | 3.00000 | 150.557 | -0.443396 | 0.147799 | pass |  |  |
| li6.hyperfine_constant.2s1_2.a.noble2006.via_allegrini2022 | 152.121 MHz | 0.0570000 | 150.557 | -1.56440 | 27.4455 | fail |  |  |
| li6.hyperfine_constant.2s1_2.a.sansonetti2011.via_allegrini2022 | 152.143 MHz | 0.0110000 | 150.557 | -1.58640 | 144.218 | fail |  |  |
| li6.hyperfine_constant.2s1_2.a.walls2003.via_allegrini2022 | 152.109 MHz | 0.0430000 | 150.557 | -1.55240 | 36.1022 | fail |  |  |
| li6.hyperfine_constant.2s1_2.a.windholz1990.via_allegrini2022 | 153.3 MHz | 1.10000 | 150.557 | -2.74340 | 2.49400 | pass |  |  |
| li6.hyperfine_constant.2s1_2.a.wu2018li2020.via_allegrini2022 | 152.1343 MHz | 0.000900000 | 150.557 | -1.57770 | 1753.00 | fail |  |  |
| li6.hyperfine_constant.3p1_2.a.nagourney1978.via_allegrini2022 | 5.3 MHz | 0.400000 | 5.17833 | -0.121671 | 0.304178 | pass |  |  |
| li6.hyperfine_constant.3p3_2.a.isler1969.via_allegrini2022 | -0.4 MHz | 0.0200000 | -0.311088 | 0.0889120 | 4.44560 | fail |  |  |
| li6.hyperfine_constant.3s1_2.a.bushaw2003.via_allegrini2022 | 35.263 MHz | 0.0150000 | 34.9017 | -0.361315 | 24.0877 | fail |  |  |
| li6.hyperfine_constant.3s1_2.a.ewald2004.via_allegrini2022 | 35.283 MHz | 0.0100000 | 34.9017 | -0.381315 | 38.1315 | fail |  |  |
| li6.hyperfine_constant.3s1_2.a.lien2011.via_allegrini2022 | 35.2 MHz | 0.200000 | 34.9017 | -0.298315 | 1.49157 | pass |  |  |
| li6.hyperfine_constant.3s1_2.a.noertershaeuser2011 | 35.267 MHz | 0.0140000 | 34.9017 | -0.365315 | 26.0939 | fail |  |  |
| li6.hyperfine_constant.3s1_2.a.vadla1987.via_allegrini2022 | 34 MHz | 13.0000 | 34.9017 | 0.901685 | 0.0693604 | pass |  |  |
| li6.hyperfine_constant.3s1_2.a.wavg.allegrini2022 | 35.274 MHz | 0.00700000 | 34.9017 | -0.372315 | 53.1878 | fail |  |  |
| li6.hyperfine_constant.4s1_2.a.degraffenreid2003.via_allegrini2022 | 13.5 MHz | 0.800000 | 13.1671 | -0.332922 | 0.416152 | pass |  |  |
| li6.hyperfine_constant.4s1_2.a.kowalski1978.via_allegrini2022 | 13.1 MHz | 1.30000 | 13.1671 | 0.0670781 | 0.0515985 | pass |  |  |
| li6.hyperfine_constant.4s1_2.a.lorenzen1982.via_allegrini2022 | 15 MHz | 3.00000 | 13.1671 | -1.83292 | 0.610974 | pass |  |  |
| li6.hyperfine_constant.4s1_2.a.wavg.allegrini2022 | 13.5 MHz | 0.700000 | 13.1671 | -0.332922 | 0.475603 | pass |  |  |
| li7.hyperfine_constant.2p1_2.a.das2008.via_allegrini2022 | 46.024 MHz | 0.00300000 | 45.2465 | -0.777505 | 259.168 | info |  |  |
| li7.hyperfine_constant.2p1_2.a.huang2013.via_allegrini2022 | 45.946 MHz | 0.00400000 | 45.2465 | -0.699505 | 174.876 | fail |  |  |
| li7.hyperfine_constant.2p1_2.a.noble2006.via_allegrini2022 | 45.893 MHz | 0.0260000 | 45.2465 | -0.646505 | 24.8656 | fail |  |  |
| li7.hyperfine_constant.2p1_2.a.orth1974.via_allegrini2022 | 45.914 MHz | 0.0250000 | 45.2465 | -0.667505 | 26.7002 | fail |  |  |
| li7.hyperfine_constant.2p1_2.a.sansonetti2011.via_allegrini2022 | 45.938 MHz | 0.00500000 | 45.2465 | -0.691505 | 138.301 | fail |  |  |
| li7.hyperfine_constant.2p1_2.a.umfer1992.via_allegrini2022 | 46.175 MHz | 2.98000 | 45.2465 | -0.928505 | 0.311579 | pass |  |  |
| li7.hyperfine_constant.2p1_2.a.walls2003.via_allegrini2022 | 46.01 MHz | 0.0250000 | 45.2465 | -0.763505 | 30.5402 | fail |  |  |
| li7.hyperfine_constant.2p1_2.a.wavg.allegrini2022 | 46.005 MHz | 0.0160000 | 45.2465 | -0.758505 | 47.4065 | fail |  |  |
| li7.hyperfine_constant.2p1_2.a.windholz1990.via_allegrini2022 | 46.05 MHz | 0.300000 | 45.2465 | -0.803505 | 2.67835 | pass |  |  |
| li7.hyperfine_constant.2p3_2.a.carlsson1989.via_allegrini2022 | -3.08 MHz | 0.0800000 | -2.42869 | 0.651307 | 8.14134 | fail |  |  |
| li7.hyperfine_constant.2p3_2.a.nagourney1978.via_allegrini2022 | -2.95 MHz | 0.0400000 | -2.42869 | 0.521307 | 13.0327 | fail |  |  |
| li7.hyperfine_constant.2p3_2.a.orth1975.via_allegrini2022 | -3.055 MHz | 0.0140000 | -2.42869 | 0.626307 | 44.7362 | fail |  |  |
| li7.hyperfine_constant.2p3_2.a.shimizu1987.via_allegrini2022 | -3.08 MHz | 0.0400000 | -2.42869 | 0.651307 | 16.2827 | fail |  |  |
| li7.hyperfine_constant.2p3_2.a.umfer1992.via_allegrini2022 | -2.96 MHz | 0.880000 | -2.42869 | 0.531307 | 0.603758 | pass |  |  |
| li7.hyperfine_constant.2p3_2.a.wavg.allegrini2022 | -3.05 MHz | 0.0160000 | -2.42869 | 0.621307 | 38.8317 | fail |  |  |
| li7.hyperfine_constant.2p3_2.a.windholz1990.via_allegrini2022 | -3.18 MHz | 0.100000 | -2.42869 | 0.751307 | 7.51307 | fail |  |  |
| li7.hyperfine_constant.2p3_2.b.carlsson1989.via_allegrini2022 | -0.2 MHz | 0.270000 | -0.214825 | -0.0148251 | 0.0549078 | pass |  |  |
| li7.hyperfine_constant.2p3_2.b.orth1975.via_allegrini2022 | -0.221 MHz | 0.0290000 | -0.214825 | 0.00617489 | 0.212927 | pass |  |  |
| li7.hyperfine_constant.2p3_2.b.shimizu1987.via_allegrini2022 | -0.16 MHz | 0.100000 | -0.214825 | -0.0548251 | 0.548251 | pass |  |  |
| li7.hyperfine_constant.2p3_2.b.umfer1992.via_allegrini2022 | -0.1 MHz | 0.500000 | -0.214825 | -0.114825 | 0.229650 | pass |  |  |
| li7.hyperfine_constant.2p3_2.b.wavg.allegrini2022 | -0.22 MHz | 0.0300000 | -0.214825 | 0.00517489 | 0.172496 | pass |  |  |
| li7.hyperfine_constant.2p3_2.b.windholz1990.via_allegrini2022 | -0.8 MHz | 0.700000 | -0.214825 | 0.585175 | 0.835964 | pass |  |  |
| li7.hyperfine_constant.2s1_2.a.arimondo1977.via_noertershaeuser2011 | 401.752044 MHz | 3.00000e-6 | 397.614 | -4.13799 | 1.37933e6 | fail |  |  |
| li7.hyperfine_constant.2s1_2.a.beckmann1974.via_allegrini2022 | 401.7520433 MHz | 5.00000e-7 | 397.614 | -4.13799 | 8.27598e6 | fail |  |  |
| li7.hyperfine_constant.2s1_2.a.huang2013.via_allegrini2022 | 401.755 MHz | 0.00800000 | 397.614 | -4.14095 | 517.619 | fail |  |  |
| li7.hyperfine_constant.2s1_2.a.lorenzen1982.via_allegrini2022 | 401 MHz | 5.00000 | 397.614 | -3.38595 | 0.677190 | pass |  |  |
| li7.hyperfine_constant.2s1_2.a.noble2006.via_allegrini2022 | 401.772 MHz | 0.0330000 | 397.614 | -4.15795 | 125.998 | fail |  |  |
| li7.hyperfine_constant.2s1_2.a.sansonetti2011.via_allegrini2022 | 401.747 MHz | 0.00700000 | 397.614 | -4.13295 | 590.421 | fail |  |  |
| li7.hyperfine_constant.2s1_2.a.walls2003.via_allegrini2022 | 401.767 MHz | 0.0390000 | 397.614 | -4.15295 | 106.486 | fail |  |  |
| li7.hyperfine_constant.2s1_2.a.windholz1990.via_allegrini2022 | 401.81 MHz | 0.250000 | 397.614 | -4.19595 | 16.7838 | fail |  |  |
| li7.hyperfine_constant.3d3_2.a.burghardt1988.via_allegrini2022 | 0.843 MHz | 0.0410000 | 0.836864 | -0.00613625 | 0.149665 | pass |  |  |
| li7.hyperfine_constant.3d3_2.a.otto2002.via_allegrini2022 | 1.14 MHz | 0.490000 | 0.836864 | -0.303136 | 0.618645 | pass |  |  |
| li7.hyperfine_constant.3d5_2.a.burghardt1988.via_allegrini2022 | 0.3436 MHz | 0.00100000 | 0.344590 | 0.000989627 | 0.989627 | pass |  |  |
| li7.hyperfine_constant.3d5_2.a.otto2002.via_allegrini2022 | 0.31 MHz | 0.130000 | 0.344590 | 0.0345896 | 0.266074 | pass |  |  |
| li7.hyperfine_constant.3d5_2.a.wavg.allegrini2022 | 0.3426 MHz | 0.00100000 | 0.344590 | 0.00198963 | 1.98963 | pass |  |  |
| li7.hyperfine_constant.3p1_2.a.budick1966.via_allegrini2022 | 13.5 MHz | 0.200000 | 13.6768 | 0.176772 | 0.883859 | pass |  |  |
| li7.hyperfine_constant.3p1_2.a.nagourney1978.via_allegrini2022 | 13.7 MHz | 1.20000 | 13.6768 | -0.0232282 | 0.0193569 | pass |  |  |
| li7.hyperfine_constant.3p3_2.a.budick1966.via_allegrini2022 | -0.96 MHz | 0.130000 | -0.821544 | 0.138456 | 1.06504 | pass |  |  |
| li7.hyperfine_constant.3p3_2.a.isler1969.via_allegrini2022 | -0.965 MHz | 0.0200000 | -0.821544 | 0.143456 | 7.17278 | fail |  |  |
| li7.hyperfine_constant.3p3_2.a.nagourney1978.via_allegrini2022 | -1.036 MHz | 0.0160000 | -0.821544 | 0.214456 | 13.4035 | fail |  |  |
| li7.hyperfine_constant.3p3_2.a.wavg.allegrini2022 | -1.01 MHz | 0.0200000 | -0.821544 | 0.188456 | 9.42278 | fail |  |  |
| li7.hyperfine_constant.3p3_2.b.isler1969.via_allegrini2022 | -0.019 MHz | 0.0220000 | -0.0656621 | -0.0466621 | 2.12101 | pass |  |  |
| li7.hyperfine_constant.3p3_2.b.nagourney1978.via_allegrini2022 | -0.094 MHz | 0.0100000 | -0.0656621 | 0.0283379 | 2.83379 | pass |  |  |
| li7.hyperfine_constant.3p3_2.b.wavg.allegrini2022 | -0.081 MHz | 0.0280000 | -0.0656621 | 0.0153379 | 0.547781 | pass |  |  |
| li7.hyperfine_constant.3s1_2.a.bushaw2003.via_allegrini2022 | 93.106 MHz | 0.0110000 | 92.1742 | -0.931759 | 84.7054 | fail |  |  |
| li7.hyperfine_constant.3s1_2.a.ewald2004.via_allegrini2022 | 93.117 MHz | 0.0250000 | 92.1742 | -0.942759 | 37.7104 | fail |  |  |
| li7.hyperfine_constant.3s1_2.a.kumar2017 | 93.095 MHz | 0.0520000 | 92.1742 | -0.920759 | 17.7069 | fail |  |  |
| li7.hyperfine_constant.3s1_2.a.lien2011.via_allegrini2022 | 93.13 MHz | 0.200000 | 92.1742 | -0.955759 | 4.77880 | fail |  |  |
| li7.hyperfine_constant.3s1_2.a.noertershaeuser2011 | 93.103 MHz | 0.0110000 | 92.1742 | -0.928759 | 84.4327 | fail |  |  |
| li7.hyperfine_constant.3s1_2.a.stevens1995.via_allegrini2022 | 94.68 MHz | 0.220000 | 92.1742 | -2.50576 | 11.3898 | info |  |  |
| li7.hyperfine_constant.3s1_2.a.vadla1987.via_allegrini2022 | 95 MHz | 10.0000 | 92.1742 | -2.82576 | 0.282576 | pass |  |  |
| li7.hyperfine_constant.3s1_2.a.wavg.allegrini2022 | 93.105 MHz | 0.00700000 | 92.1742 | -0.930759 | 132.966 | fail |  |  |
| li7.hyperfine_constant.4p3_2.a.isler1969.via_allegrini2022 | -0.41 MHz | 0.0400000 | -0.354848 | 0.0551518 | 1.37880 | pass |  |  |
| li7.hyperfine_constant.4s1_2.a.degraffenreid2003.via_allegrini2022 | 34.9 MHz | 0.400000 | 34.7752 | -0.124814 | 0.312036 | pass |  |  |
| li7.hyperfine_constant.4s1_2.a.kowalski1978.via_allegrini2022 | 36.4 MHz | 4.00000 | 34.7752 | -1.62481 | 0.406204 | pass |  |  |
| li7.hyperfine_constant.4s1_2.a.lorenzen1982.via_allegrini2022 | 38 MHz | 3.00000 | 34.7752 | -3.22481 | 1.07494 | pass |  |  |
| li7.hyperfine_constant.4s1_2.a.otto2002.via_allegrini2022 | 35.32 MHz | 0.720000 | 34.7752 | -0.544814 | 0.756687 | pass |  |  |
| li7.hyperfine_constant.4s1_2.a.wavg.allegrini2022 | 35.05 MHz | 0.350000 | 34.7752 | -0.274814 | 0.785184 | pass |  |  |
| li7.hyperfine_constant.6s1_2.a.otto2002.via_allegrini2022 | 38 MHz | 1.50000 | 9.23970 | -28.7603 | 19.1735 | fail |  |  |
| li7.hyperfine_constant.7s1_2.a.otto2002.via_allegrini2022 | 9.2 MHz | 2.50000 | 5.64245 | -3.55755 | 1.42302 | pass |  |  |

## hyperfine_splitting

N = 7, median r = 257.835, within 1: 0, within 3: 0, within 10: 0.

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| hyperfine_splitting | rel 0.0150537 | 0 | 0 | 1 | 6 | 0 | — |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| li6.hyperfine_splitting.2p1_2.das2008.via_singh2010 | 26.091 MHz | 0.00600000 | 25.6982 | -0.392767 | 65.4612 | fail |  |  |
| li6.hyperfine_splitting.2p1_2.li2020 | 26.1031 MHz | 0.00140000 | 25.6982 | -0.404867 | 289.191 | fail |  |  |
| li6.hyperfine_splitting.2s1_2.li2020 | 228.2015 MHz | 0.00140000 | 225.835 | -2.36659 | 1690.42 | fail |  |  |
| li7.hyperfine_splitting.2p1_2.das2008.via_singh2010 | 92.047 MHz | 0.00600000 | 90.4930 | -1.55401 | 259.002 | fail |  |  |
| li7.hyperfine_splitting.2p1_2.singh2010 | 92.04 MHz | 0.00600000 | 90.4930 | -1.54701 | 257.835 | fail |  |  |
| li7.hyperfine_splitting.3s1_2.bushaw2003.via_kumar2017 | 186.212 MHz | 0.0220000 | 184.348 | -1.86352 | 84.7054 | fail |  |  |
| li7.hyperfine_splitting.3s1_2.kumar2017 | 186.19 MHz | 0.105000 | 184.348 | -1.84152 | 17.5383 | fail |  |  |
| li7.hyperfine_splitting.3s1_2.stevens1995.via_kumar2017 | 189.36 MHz | 0.430000 | 184.348 | -5.01152 | 11.6547 | info |  |  |

## isotope_shift

N = 12, median r = 538.484, within 1: 0 (0.0%), within 3: 0 (0.0%), within 10: 0 (0.0%).

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| isotope_shift | abs 74.3278 MHz | — | — | — | — | — | 0 |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| li7.isotope_shift.2s1_2-2p1_2.das2007.via_noertershaeuser2011 | 10534.215 MHz | 0.0320000 | 10459.9 | -74.3443 | 2323.26 | fail |  |  |
| li7.isotope_shift.2s1_2-2p1_2.noble2006.via_noertershaeuser2011 | 10534.039 MHz | 0.0700000 | 10459.9 | -74.1683 | 1059.55 | fail |  |  |
| li7.isotope_shift.2s1_2-2p1_2.sansonetti1995.via_noertershaeuser2011 | 10532.9 MHz | 0.600000 | 10459.9 | -73.0293 | 121.716 | fail |  |  |
| li7.isotope_shift.2s1_2-2p1_2.scherf1996.via_noertershaeuser2011 | 10533.13 MHz | 0.150000 | 10459.9 | -73.2593 | 488.395 | fail |  |  |
| li7.isotope_shift.2s1_2-2p1_2.walls2003.via_noertershaeuser2011 | 10534.26 MHz | 0.130000 | 10459.9 | -74.3893 | 572.225 | fail |  |  |
| li7.isotope_shift.2s1_2-2p3_2.brown2013 | 10534.293 MHz | 0.0220000 | 10459.2 | -75.1043 | 3413.83 | fail |  |  |
| li7.isotope_shift.2s1_2-2p3_2.das2007.via_brown2013 | 10533.352 MHz | 0.0680000 | 10459.2 | -74.1633 | 1090.64 | info |  |  |
| li7.isotope_shift.2s1_2-2p3_2.noble2006.via_brown2013 | 10534.194 MHz | 0.104000 | 10459.2 | -75.0053 | 721.205 | fail |  |  |
| li7.isotope_shift.2s1_2-2p3_2.sansonetti1995.via_noertershaeuser2011 | 10533.5 MHz | 0.500000 | 10459.2 | -74.3113 | 148.623 | fail |  |  |
| li7.isotope_shift.2s1_2-2p3_2.sansonetti2011.via_brown2013 | 10534.357 MHz | 0.0290000 | 10459.2 | -75.1683 | 2592.01 | fail |  |  |
| li7.isotope_shift.2s1_2-2p3_2.scherf1996.via_noertershaeuser2011 | 10534.9 MHz | 0.150000 | 10459.2 | -75.7113 | 504.742 | fail |  |  |
| li7.isotope_shift.2s1_2-2p3_2.walls2003.via_brown2013 | 10533.59 MHz | 0.140000 | 10459.2 | -74.4013 | 531.438 | info |  |  |
| li7.isotope_shift.2s1_2-3s1_2.bushaw2003.via_noertershaeuser2011 | 11453734 kHz | 30.0000 | 1.14014e7 | -52288.3 | 1742.94 | info |  |  |
| li7.isotope_shift.2s1_2-3s1_2.gsi2003.via_noertershaeuser2011 | 11453950 kHz | 130.000 | 1.14014e7 | -52504.3 | 403.879 | fail |  |  |
| li7.isotope_shift.2s1_2-3s1_2.noertershaeuser2011 | 11453970 kHz | 34.0000 | 1.14014e7 | -52524.3 | 1544.83 | info |  |  |
| li7.isotope_shift.2s1_2-3s1_2.sanchez2009 | 11453.85 MHz | 0.190000 | 11401.4 | -52.4043 | 275.812 | fail |  |  |

## scalar_polarizability

N = 4, median r = 0.0673336, within 1: 4, within 3: 4, within 10: 4.

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| polarizability | rel 0.000914114 | 0 | 0 | 4 | 0 | 0 | — |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| li.polarizability.2s1_2.molof1974.via_miffre2006 | 24.3 x10^-30 m^3 | 0.500000 | 24.3329 | 0.0329042 | 0.0658084 | pass |  |  |
| li.polarizability.2s1_2.molof1974.via_mitroy2010 | 164 a.u. | 3.00000 | 164.207 | 0.206577 | 0.0688589 | pass |  |  |
| li7.polarizability.2s1_2.jacquey2008 | 164.3 a.u. | 1.10000 | 164.207 | -0.0934234 | 0.0849304 | pass | 2.44 | n/a |
| li7.polarizability.2s1_2.miffre2006 | 164.19 a.u. | 1.08000 | 164.207 | 0.0165766 | 0.0153487 | pass | n/a | n/a |

## transition_frequency

N = 13, median r = 1.14333, within 1: 4 (30.8%), within 3: 8 (61.5%), within 10: 8 (61.5%).

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| transition_frequency | rel 6.08081e-10 | 13 | 0 | 0 | 0 | 0 | — |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| li6.transition_frequency.2s1_2-2p1_2.sansonetti2011.via_nasiri2023 | 14903.296732 cm^-1 | 2.00000e-7 | 14903.3 | 5.01798e-6 | 25.0899 | info | 1802672.90 | n/a |
| li6.transition_frequency.2s1_2-2p3_2.cog.brown2013 | 446799648.87 MHz | 0.0150000 | 4.46800e8 | 0.0198002 | 1.32002 | pass | 727413.24 | n/a |
| li6.transition_frequency.2s1_2-3s1_2.7li_plus_is.sanchez2009 | 815606727.59 MHz | 0.180000 | 8.15607e8 | 0.120000 | 0.666667 | pass | 67976.62 | n/a |
| li6.transition_frequency.2s1_2-3s1_2.bushaw2003.via_sanchez2009 | 815606731 MHz | 3.00000 | 8.15607e8 | -3.29000 | 1.09667 | pass | 4077.46 | n/a |
| li6.transition_frequency.2s1_2-3s1_2.i2line2004.via_sanchez2009 | 815606726.6 MHz | 2.70000 | 8.15607e8 | 1.11000 | 0.411111 | pass | 4532.14 | n/a |
| li6.transition_frequency.2s1_2-3s1_2.radziemski1995.via_sanchez2009 | 27205.7129 cm^-1 | 0.00100000 | 27205.7 | -0.000882745 | 0.882745 | pass | 407.25 | n/a |
| li6.transition_frequency.2s1_2_f1_2-2p1_2_f1_2.li2020 | 446789730.8424 MHz | 0.00230000 | 4.46790e8 | 0.271684 | 118.124 | fail |  |  |
| li6.transition_frequency.2s1_2_f1_2-2p1_2_f3_2.li2020 | 446789756.9439 MHz | 0.000800000 | 4.46790e8 | -0.131583 | 164.479 | fail |  |  |
| li6.transition_frequency.2s1_2_f3_2-2p1_2_f1_2.li2020 | 446789502.6393 MHz | 0.000900000 | 4.46790e8 | 0.269525 | 299.472 | fail |  |  |
| li6.transition_frequency.2s1_2_f3_2-2p1_2_f3_2.li2020 | 446789528.7442 MHz | 0.000900000 | 4.46790e8 | -0.137142 | 152.380 | fail |  |  |
| li6.transition_frequency.2s1_2_f3_2-2p1_2_f3_2.sansonetti2011.via_li2020 | 446789528.716 MHz | 0.0100000 | 4.46790e8 | -0.108942 | 10.8942 | fail |  |  |
| li7.transition_frequency.2s1_2-3s1_2.bushaw2003.via_sanchez2009 | 815618185 MHz | 3.00000 | 8.15618e8 | -3.43000 | 1.14333 | pass | 259.46 | 249.91 |
| li7.transition_frequency.2s1_2-3s1_2.i2line2004.via_sanchez2009 | 815618180.5 MHz | 2.70000 | 8.15618e8 | 1.07000 | 0.396296 | pass | 289.96 | 279.34 |
| li7.transition_frequency.2s1_2-3s1_2.radziemski1995.via_sanchez2009 | 27206.0952 cm^-1 | 0.00100000 | 27206.1 | -0.00112374 | 1.12374 | pass | 24.95 | 24.00 |

## Coverage

| Quantity | Measured or derived | Mapped | Skipped | Not available | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| hyperfine_constant | 94 | 92 | 0 |  | rel 0.0157893 | 0 | 0 | 13 | 51 | 26 | — |
| hyperfine_splitting | 8 | 8 | 0 |  | rel 0.0150537 | 0 | 0 | 1 | 6 | 0 | — |
| isotope_shift | 16 | 16 | 0 |  | abs 74.3278 MHz | — | — | — | — | — | 0 |
| other:fine_structure_interval | 14 | 14 | 0 |  | abs 0.0830149 MHz | — | — | — | — | — | 0 |
| polarizability | 7 | 7 | 0 |  | rel 0.00125961 | 0 | 1 | 6 | 0 | 0 | — |
| transition_frequency | 60 | 20 | 0 |  | rel 6.08081e-10 | 13 | 0 | 0 | 0 | 0 | — |

Unmapped quantities: 10. Unmapped measured rows: 62.

## Skip reasons


## Why references are unavailable

- `li7.tuneout_wavelength.2s1_2_f2.scalar.copenhaver2019`. The reported scalar detuning uses a resolved D1 F'=2 reference line. tuneout treats the D1 excited hyperfine levels together
- `li7.tuneout_wavelength.2s1_2_f2_mf0.sigma_pol.copenhaver2019`. The measured zero includes a polarization-dependent tensor shift and is a detuning from the resolved D1 F'=2 line
