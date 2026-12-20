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
| li6.transition_frequency.2s1_2-2p1_2.cog.li2020 | 446789596.1094 MHz | 0.000800000 | 4.46790e8 | -0.405240 | 506.551 | info | 13510505.43 | n/a |
| li6.transition_frequency.2s1_2-2p3_2.cog.li2020 | 446799648.8898 MHz | 0.00160000 | 4.46800e8 | 0.0207687 | 12.9804 | info | 6819486.72 | n/a |
| li6.transition_frequency.2s1_2-3s1_2.sanchez2009 | 815606727.71 MHz | 0.240000 | 8.15607e8 | 0.0192900 | 0.0803749 | info | 50981.96 | n/a |
| li7.fine_structure_interval.2p.brown2013 | 10053.31 MHz | 0.0170000 | 10053.3 | -1.49245e-5 | 0.000877911 | info |  |  |
| li7.transition_frequency.2s1_2-2p1_2.sansonetti2011.via_nasiri2023 | 14903.6481005 cm^-1 | 2.00000e-7 | 14903.6 | 4.38378e-6 | 21.9189 | info | 45830.40 | 90821.54 |
| li7.transition_frequency.2s1_2-2p3_2.cog.brown2013 | 446810183.163 MHz | 0.0160000 | 4.46810e8 | -5.96046e-8 | 3.72529e-6 | info | 23556.60 | 22539.80 |
| li7.transition_frequency.2s1_2-3s1_2.sanchez2009 | 815618181.57 MHz | 0.180000 | 8.15618e8 | 0.00000 | 0.00000 | info | 4343.40 | 4184.18 |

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

N = 90, median r = 7.49952, within 1: 30 (33.3%), within 3: 41 (45.6%), within 10: 49 (54.4%).

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| hyperfine_constant | rel 0.0159311 | 0 | 0 | 10 | 54 | 26 | — |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| li6.hyperfine_constant.2p1_2.a.das2008.via_allegrini2022 | 17.394 MHz | 0.00400000 | 17.1297 | -0.264312 | 66.0781 | fail |  |  |
| li6.hyperfine_constant.2p1_2.a.li2020rui2021.via_allegrini2022 | 17.4021 MHz | 0.000900000 | 17.1297 | -0.272412 | 302.680 | fail |  |  |
| li6.hyperfine_constant.2p1_2.a.li2021.via_allegrini2022 | 17.408 MHz | 0.0130000 | 17.1297 | -0.278312 | 21.4086 | fail |  |  |
| li6.hyperfine_constant.2p1_2.a.nagourney1978.via_allegrini2022 | 17.8 MHz | 0.300000 | 17.1297 | -0.670312 | 2.23437 | pass |  |  |
| li6.hyperfine_constant.2p1_2.a.noble2006.via_allegrini2022 | 17.407 MHz | 0.0370000 | 17.1297 | -0.277312 | 7.49493 | fail |  |  |
| li6.hyperfine_constant.2p1_2.a.orth1974.via_allegrini2022 | 17.375 MHz | 0.0180000 | 17.1297 | -0.245312 | 13.6285 | fail |  |  |
| li6.hyperfine_constant.2p1_2.a.sansonetti2011.via_allegrini2022 | 17.407 MHz | 0.0100000 | 17.1297 | -0.277312 | 27.7312 | fail |  |  |
| li6.hyperfine_constant.2p1_2.a.walls2003.via_allegrini2022 | 17.386 MHz | 0.0310000 | 17.1297 | -0.256312 | 8.26814 | fail |  |  |
| li6.hyperfine_constant.2p1_2.a.wavg.allegrini2022 | 17.4017 MHz | 0.000900000 | 17.1297 | -0.272012 | 302.236 | fail |  |  |
| li6.hyperfine_constant.2p1_2.a.windholz1990.via_allegrini2022 | 16.81 MHz | 0.700000 | 17.1297 | 0.319688 | 0.456697 | pass |  |  |
| li6.hyperfine_constant.2p3_2.a.orth1974.via_allegrini2022 | -1.155 MHz | 0.00800000 | -0.919998 | 0.235002 | 29.3752 | fail |  |  |
| li6.hyperfine_constant.2p3_2.b.orth1974.via_allegrini2022 | -0.1 MHz | 0.140000 | -0.00431969 | 0.0956803 | 0.683431 | pass |  |  |
| li6.hyperfine_constant.2s1_2.a.arimondo1977.via_allegrini2022 | 152.1368407 MHz | 2.00000e-6 | 150.537 | -1.59999 | 799996 | fail |  |  |
| li6.hyperfine_constant.2s1_2.a.arimondo1977.via_noertershaeuser2011 | 152.13684 MHz | 3.00000e-6 | 150.537 | -1.59999 | 533331 | fail |  |  |
| li6.hyperfine_constant.2s1_2.a.lorenzen1982.via_allegrini2022 | 151 MHz | 3.00000 | 150.537 | -0.463152 | 0.154384 | pass |  |  |
| li6.hyperfine_constant.2s1_2.a.noble2006.via_allegrini2022 | 152.121 MHz | 0.0570000 | 150.537 | -1.58415 | 27.7921 | fail |  |  |
| li6.hyperfine_constant.2s1_2.a.sansonetti2011.via_allegrini2022 | 152.143 MHz | 0.0110000 | 150.537 | -1.60615 | 146.014 | fail |  |  |
| li6.hyperfine_constant.2s1_2.a.walls2003.via_allegrini2022 | 152.109 MHz | 0.0430000 | 150.537 | -1.57215 | 36.5617 | fail |  |  |
| li6.hyperfine_constant.2s1_2.a.windholz1990.via_allegrini2022 | 153.3 MHz | 1.10000 | 150.537 | -2.76315 | 2.51196 | pass |  |  |
| li6.hyperfine_constant.2s1_2.a.wu2018li2020.via_allegrini2022 | 152.1343 MHz | 0.000900000 | 150.537 | -1.59745 | 1774.95 | fail |  |  |
| li6.hyperfine_constant.3p1_2.a.nagourney1978.via_allegrini2022 | 5.3 MHz | 0.400000 | 5.17746 | -0.122542 | 0.306356 | pass |  |  |
| li6.hyperfine_constant.3p3_2.a.isler1969.via_allegrini2022 | -0.4 MHz | 0.0200000 | -0.311175 | 0.0888245 | 4.44123 | fail |  |  |
| li6.hyperfine_constant.3s1_2.a.bushaw2003.via_allegrini2022 | 35.263 MHz | 0.0150000 | 34.8972 | -0.365774 | 24.3849 | fail |  |  |
| li6.hyperfine_constant.3s1_2.a.ewald2004.via_allegrini2022 | 35.283 MHz | 0.0100000 | 34.8972 | -0.385774 | 38.5774 | fail |  |  |
| li6.hyperfine_constant.3s1_2.a.lien2011.via_allegrini2022 | 35.2 MHz | 0.200000 | 34.8972 | -0.302774 | 1.51387 | pass |  |  |
| li6.hyperfine_constant.3s1_2.a.noertershaeuser2011 | 35.267 MHz | 0.0140000 | 34.8972 | -0.369774 | 26.4124 | fail |  |  |
| li6.hyperfine_constant.3s1_2.a.vadla1987.via_allegrini2022 | 34 MHz | 13.0000 | 34.8972 | 0.897226 | 0.0690174 | pass |  |  |
| li6.hyperfine_constant.3s1_2.a.wavg.allegrini2022 | 35.274 MHz | 0.00700000 | 34.8972 | -0.376774 | 53.8248 | fail |  |  |
| li6.hyperfine_constant.4s1_2.a.degraffenreid2003.via_allegrini2022 | 13.5 MHz | 0.800000 | 13.1654 | -0.334583 | 0.418229 | pass |  |  |
| li6.hyperfine_constant.4s1_2.a.kowalski1978.via_allegrini2022 | 13.1 MHz | 1.30000 | 13.1654 | 0.0654169 | 0.0503207 | pass |  |  |
| li6.hyperfine_constant.4s1_2.a.lorenzen1982.via_allegrini2022 | 15 MHz | 3.00000 | 13.1654 | -1.83458 | 0.611528 | pass |  |  |
| li6.hyperfine_constant.4s1_2.a.wavg.allegrini2022 | 13.5 MHz | 0.700000 | 13.1654 | -0.334583 | 0.477976 | pass |  |  |
| li7.hyperfine_constant.2p1_2.a.das2008.via_allegrini2022 | 46.024 MHz | 0.00300000 | 45.2400 | -0.784019 | 261.340 | info |  |  |
| li7.hyperfine_constant.2p1_2.a.huang2013.via_allegrini2022 | 45.946 MHz | 0.00400000 | 45.2400 | -0.706019 | 176.505 | fail |  |  |
| li7.hyperfine_constant.2p1_2.a.noble2006.via_allegrini2022 | 45.893 MHz | 0.0260000 | 45.2400 | -0.653019 | 25.1161 | fail |  |  |
| li7.hyperfine_constant.2p1_2.a.orth1974.via_allegrini2022 | 45.914 MHz | 0.0250000 | 45.2400 | -0.674019 | 26.9607 | fail |  |  |
| li7.hyperfine_constant.2p1_2.a.sansonetti2011.via_allegrini2022 | 45.938 MHz | 0.00500000 | 45.2400 | -0.698019 | 139.604 | fail |  |  |
| li7.hyperfine_constant.2p1_2.a.umfer1992.via_allegrini2022 | 46.175 MHz | 2.98000 | 45.2400 | -0.935019 | 0.313765 | pass |  |  |
| li7.hyperfine_constant.2p1_2.a.walls2003.via_allegrini2022 | 46.01 MHz | 0.0250000 | 45.2400 | -0.770019 | 30.8007 | fail |  |  |
| li7.hyperfine_constant.2p1_2.a.wavg.allegrini2022 | 46.005 MHz | 0.0160000 | 45.2400 | -0.765019 | 47.8137 | fail |  |  |
| li7.hyperfine_constant.2p1_2.a.windholz1990.via_allegrini2022 | 46.05 MHz | 0.300000 | 45.2400 | -0.810019 | 2.70006 | pass |  |  |
| li7.hyperfine_constant.2p3_2.a.carlsson1989.via_allegrini2022 | -3.08 MHz | 0.0800000 | -2.42959 | 0.650412 | 8.13015 | fail |  |  |
| li7.hyperfine_constant.2p3_2.a.nagourney1978.via_allegrini2022 | -2.95 MHz | 0.0400000 | -2.42959 | 0.520412 | 13.0103 | fail |  |  |
| li7.hyperfine_constant.2p3_2.a.orth1975.via_allegrini2022 | -3.055 MHz | 0.0140000 | -2.42959 | 0.625412 | 44.6723 | fail |  |  |
| li7.hyperfine_constant.2p3_2.a.shimizu1987.via_allegrini2022 | -3.08 MHz | 0.0400000 | -2.42959 | 0.650412 | 16.2603 | fail |  |  |
| li7.hyperfine_constant.2p3_2.a.umfer1992.via_allegrini2022 | -2.96 MHz | 0.880000 | -2.42959 | 0.530412 | 0.602741 | pass |  |  |
| li7.hyperfine_constant.2p3_2.a.wavg.allegrini2022 | -3.05 MHz | 0.0160000 | -2.42959 | 0.620412 | 38.7757 | fail |  |  |
| li7.hyperfine_constant.2p3_2.a.windholz1990.via_allegrini2022 | -3.18 MHz | 0.100000 | -2.42959 | 0.750412 | 7.50412 | fail |  |  |
| li7.hyperfine_constant.2p3_2.b.carlsson1989.via_allegrini2022 | -0.2 MHz | 0.270000 | -0.214856 | -0.0148559 | 0.0550218 | pass |  |  |
| li7.hyperfine_constant.2p3_2.b.orth1975.via_allegrini2022 | -0.221 MHz | 0.0290000 | -0.214856 | 0.00614411 | 0.211866 | pass |  |  |
| li7.hyperfine_constant.2p3_2.b.shimizu1987.via_allegrini2022 | -0.16 MHz | 0.100000 | -0.214856 | -0.0548559 | 0.548559 | pass |  |  |
| li7.hyperfine_constant.2p3_2.b.umfer1992.via_allegrini2022 | -0.1 MHz | 0.500000 | -0.214856 | -0.114856 | 0.229712 | pass |  |  |
| li7.hyperfine_constant.2p3_2.b.wavg.allegrini2022 | -0.22 MHz | 0.0300000 | -0.214856 | 0.00514411 | 0.171470 | pass |  |  |
| li7.hyperfine_constant.2p3_2.b.windholz1990.via_allegrini2022 | -0.8 MHz | 0.700000 | -0.214856 | 0.585144 | 0.835920 | pass |  |  |
| li7.hyperfine_constant.2s1_2.a.arimondo1977.via_noertershaeuser2011 | 401.752044 MHz | 3.00000e-6 | 397.562 | -4.19017 | 1.39672e6 | fail |  |  |
| li7.hyperfine_constant.2s1_2.a.beckmann1974.via_allegrini2022 | 401.7520433 MHz | 5.00000e-7 | 397.562 | -4.19017 | 8.38034e6 | fail |  |  |
| li7.hyperfine_constant.2s1_2.a.huang2013.via_allegrini2022 | 401.755 MHz | 0.00800000 | 397.562 | -4.19313 | 524.141 | fail |  |  |
| li7.hyperfine_constant.2s1_2.a.lorenzen1982.via_allegrini2022 | 401 MHz | 5.00000 | 397.562 | -3.43813 | 0.687625 | pass |  |  |
| li7.hyperfine_constant.2s1_2.a.noble2006.via_allegrini2022 | 401.772 MHz | 0.0330000 | 397.562 | -4.21013 | 127.580 | fail |  |  |
| li7.hyperfine_constant.2s1_2.a.sansonetti2011.via_allegrini2022 | 401.747 MHz | 0.00700000 | 397.562 | -4.18513 | 597.875 | fail |  |  |
| li7.hyperfine_constant.2s1_2.a.walls2003.via_allegrini2022 | 401.767 MHz | 0.0390000 | 397.562 | -4.20513 | 107.824 | fail |  |  |
| li7.hyperfine_constant.2s1_2.a.windholz1990.via_allegrini2022 | 401.81 MHz | 0.250000 | 397.562 | -4.24813 | 16.9925 | fail |  |  |
| li7.hyperfine_constant.3d3_2.a.burghardt1988.via_allegrini2022 | 0.843 MHz | 0.0410000 | 0.836861 | -0.00613914 | 0.149735 | pass |  |  |
| li7.hyperfine_constant.3d3_2.a.otto2002.via_allegrini2022 | 1.14 MHz | 0.490000 | 0.836861 | -0.303139 | 0.618651 | pass |  |  |
| li7.hyperfine_constant.3d5_2.a.burghardt1988.via_allegrini2022 | 0.3436 MHz | 0.00100000 | 0.344590 | 0.000989742 | 0.989742 | pass |  |  |
| li7.hyperfine_constant.3d5_2.a.otto2002.via_allegrini2022 | 0.31 MHz | 0.130000 | 0.344590 | 0.0345897 | 0.266075 | pass |  |  |
| li7.hyperfine_constant.3d5_2.a.wavg.allegrini2022 | 0.3426 MHz | 0.00100000 | 0.344590 | 0.00198974 | 1.98974 | pass |  |  |
| li7.hyperfine_constant.3p1_2.a.budick1966.via_allegrini2022 | 13.5 MHz | 0.200000 | 13.6745 | 0.174468 | 0.872338 | pass |  |  |
| li7.hyperfine_constant.3p1_2.a.nagourney1978.via_allegrini2022 | 13.7 MHz | 1.20000 | 13.6745 | -0.0255323 | 0.0212769 | pass |  |  |
| li7.hyperfine_constant.3p3_2.a.budick1966.via_allegrini2022 | -0.96 MHz | 0.130000 | -0.821775 | 0.138225 | 1.06327 | pass |  |  |
| li7.hyperfine_constant.3p3_2.a.isler1969.via_allegrini2022 | -0.965 MHz | 0.0200000 | -0.821775 | 0.143225 | 7.16125 | fail |  |  |
| li7.hyperfine_constant.3p3_2.a.nagourney1978.via_allegrini2022 | -1.036 MHz | 0.0160000 | -0.821775 | 0.214225 | 13.3891 | fail |  |  |
| li7.hyperfine_constant.3p3_2.a.wavg.allegrini2022 | -1.01 MHz | 0.0200000 | -0.821775 | 0.188225 | 9.41125 | fail |  |  |
| li7.hyperfine_constant.3p3_2.b.isler1969.via_allegrini2022 | -0.019 MHz | 0.0220000 | -0.0656586 | -0.0466586 | 2.12084 | pass |  |  |
| li7.hyperfine_constant.3p3_2.b.nagourney1978.via_allegrini2022 | -0.094 MHz | 0.0100000 | -0.0656586 | 0.0283414 | 2.83414 | pass |  |  |
| li7.hyperfine_constant.3p3_2.b.wavg.allegrini2022 | -0.081 MHz | 0.0280000 | -0.0656586 | 0.0153414 | 0.547908 | pass |  |  |
| li7.hyperfine_constant.3s1_2.a.bushaw2003.via_allegrini2022 | 93.106 MHz | 0.0110000 | 92.1625 | -0.943537 | 85.7761 | fail |  |  |
| li7.hyperfine_constant.3s1_2.a.ewald2004.via_allegrini2022 | 93.117 MHz | 0.0250000 | 92.1625 | -0.954537 | 38.1815 | fail |  |  |
| li7.hyperfine_constant.3s1_2.a.kumar2017 | 93.095 MHz | 0.0520000 | 92.1625 | -0.932537 | 17.9334 | fail |  |  |
| li7.hyperfine_constant.3s1_2.a.lien2011.via_allegrini2022 | 93.13 MHz | 0.200000 | 92.1625 | -0.967537 | 4.83769 | fail |  |  |
| li7.hyperfine_constant.3s1_2.a.noertershaeuser2011 | 93.103 MHz | 0.0110000 | 92.1625 | -0.940537 | 85.5034 | fail |  |  |
| li7.hyperfine_constant.3s1_2.a.stevens1995.via_allegrini2022 | 94.68 MHz | 0.220000 | 92.1625 | -2.51754 | 11.4434 | info |  |  |
| li7.hyperfine_constant.3s1_2.a.vadla1987.via_allegrini2022 | 95 MHz | 10.0000 | 92.1625 | -2.83754 | 0.283754 | pass |  |  |
| li7.hyperfine_constant.3s1_2.a.wavg.allegrini2022 | 93.105 MHz | 0.00700000 | 92.1625 | -0.942537 | 134.648 | fail |  |  |
| li7.hyperfine_constant.4p3_2.a.isler1969.via_allegrini2022 | -0.41 MHz | 0.0400000 | -0.354943 | 0.0550572 | 1.37643 | pass |  |  |
| li7.hyperfine_constant.4s1_2.a.degraffenreid2003.via_allegrini2022 | 34.9 MHz | 0.400000 | 34.7708 | -0.129202 | 0.323004 | pass |  |  |
| li7.hyperfine_constant.4s1_2.a.kowalski1978.via_allegrini2022 | 36.4 MHz | 4.00000 | 34.7708 | -1.62920 | 0.407300 | pass |  |  |
| li7.hyperfine_constant.4s1_2.a.lorenzen1982.via_allegrini2022 | 38 MHz | 3.00000 | 34.7708 | -3.22920 | 1.07640 | pass |  |  |
| li7.hyperfine_constant.4s1_2.a.otto2002.via_allegrini2022 | 35.32 MHz | 0.720000 | 34.7708 | -0.549202 | 0.762780 | pass |  |  |
| li7.hyperfine_constant.4s1_2.a.wavg.allegrini2022 | 35.05 MHz | 0.350000 | 34.7708 | -0.279202 | 0.797719 | pass |  |  |
| li7.hyperfine_constant.6s1_2.a.otto2002.via_allegrini2022 | 38 MHz | 1.50000 | 9.23853 | -28.7615 | 19.1743 | fail |  |  |
| li7.hyperfine_constant.7s1_2.a.otto2002.via_allegrini2022 | 9.2 MHz | 2.50000 | 5.64174 | -3.55826 | 1.42330 | pass |  |  |

## hyperfine_splitting

N = 7, median r = 260.006, within 1: 0, within 3: 0, within 10: 0.

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| hyperfine_splitting | rel 0.0151956 | 0 | 0 | 0 | 7 | 0 | — |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| li6.hyperfine_splitting.2p1_2.das2008.via_singh2010 | 26.091 MHz | 0.00600000 | 25.6945 | -0.396468 | 66.0781 | fail |  |  |
| li6.hyperfine_splitting.2p1_2.li2020 | 26.1031 MHz | 0.00140000 | 25.6945 | -0.408568 | 291.835 | fail |  |  |
| li6.hyperfine_splitting.2s1_2.li2020 | 228.2015 MHz | 0.00140000 | 225.805 | -2.39623 | 1711.59 | fail |  |  |
| li7.hyperfine_splitting.2p1_2.das2008.via_singh2010 | 92.047 MHz | 0.00600000 | 90.4800 | -1.56704 | 261.173 | fail |  |  |
| li7.hyperfine_splitting.2p1_2.singh2010 | 92.04 MHz | 0.00600000 | 90.4800 | -1.56004 | 260.006 | fail |  |  |
| li7.hyperfine_splitting.3s1_2.bushaw2003.via_kumar2017 | 186.212 MHz | 0.0220000 | 184.325 | -1.88707 | 85.7761 | fail |  |  |
| li7.hyperfine_splitting.3s1_2.kumar2017 | 186.19 MHz | 0.105000 | 184.325 | -1.86507 | 17.7626 | fail |  |  |
| li7.hyperfine_splitting.3s1_2.stevens1995.via_kumar2017 | 189.36 MHz | 0.430000 | 184.325 | -5.03507 | 11.7095 | info |  |  |

## isotope_shift

N = 12, median r = 538.458, within 1: 0 (0.0%), within 3: 0 (0.0%), within 10: 0 (0.0%).

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| isotope_shift | abs 74.3243 MHz | — | — | — | — | — | 0 |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| li7.isotope_shift.2s1_2-2p1_2.das2007.via_noertershaeuser2011 | 10534.215 MHz | 0.0320000 | 10459.9 | -74.3395 | 2323.11 | fail |  |  |
| li7.isotope_shift.2s1_2-2p1_2.noble2006.via_noertershaeuser2011 | 10534.039 MHz | 0.0700000 | 10459.9 | -74.1635 | 1059.48 | fail |  |  |
| li7.isotope_shift.2s1_2-2p1_2.sansonetti1995.via_noertershaeuser2011 | 10532.9 MHz | 0.600000 | 10459.9 | -73.0245 | 121.708 | fail |  |  |
| li7.isotope_shift.2s1_2-2p1_2.scherf1996.via_noertershaeuser2011 | 10533.13 MHz | 0.150000 | 10459.9 | -73.2545 | 488.364 | fail |  |  |
| li7.isotope_shift.2s1_2-2p1_2.walls2003.via_noertershaeuser2011 | 10534.26 MHz | 0.130000 | 10459.9 | -74.3845 | 572.189 | fail |  |  |
| li7.isotope_shift.2s1_2-2p3_2.brown2013 | 10534.293 MHz | 0.0220000 | 10459.2 | -75.1020 | 3413.73 | fail |  |  |
| li7.isotope_shift.2s1_2-2p3_2.das2007.via_brown2013 | 10533.352 MHz | 0.0680000 | 10459.2 | -74.1610 | 1090.60 | info |  |  |
| li7.isotope_shift.2s1_2-2p3_2.noble2006.via_brown2013 | 10534.194 MHz | 0.104000 | 10459.2 | -75.0030 | 721.183 | fail |  |  |
| li7.isotope_shift.2s1_2-2p3_2.sansonetti1995.via_noertershaeuser2011 | 10533.5 MHz | 0.500000 | 10459.2 | -74.3090 | 148.618 | fail |  |  |
| li7.isotope_shift.2s1_2-2p3_2.sansonetti2011.via_brown2013 | 10534.357 MHz | 0.0290000 | 10459.2 | -75.1660 | 2591.93 | fail |  |  |
| li7.isotope_shift.2s1_2-2p3_2.scherf1996.via_noertershaeuser2011 | 10534.9 MHz | 0.150000 | 10459.2 | -75.7090 | 504.727 | fail |  |  |
| li7.isotope_shift.2s1_2-2p3_2.walls2003.via_brown2013 | 10533.59 MHz | 0.140000 | 10459.2 | -74.3990 | 531.421 | info |  |  |
| li7.isotope_shift.2s1_2-3s1_2.bushaw2003.via_noertershaeuser2011 | 11453734 kHz | 30.0000 | 1.14014e7 | -52286.1 | 1742.87 | info |  |  |
| li7.isotope_shift.2s1_2-3s1_2.gsi2003.via_noertershaeuser2011 | 11453950 kHz | 130.000 | 1.14014e7 | -52502.1 | 403.862 | fail |  |  |
| li7.isotope_shift.2s1_2-3s1_2.noertershaeuser2011 | 11453970 kHz | 34.0000 | 1.14014e7 | -52522.1 | 1544.77 | info |  |  |
| li7.isotope_shift.2s1_2-3s1_2.sanchez2009 | 11453.85 MHz | 0.190000 | 11401.4 | -52.4021 | 275.800 | fail |  |  |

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
| transition_frequency | rel 6.13603e-10 | 13 | 0 | 0 | 0 | 0 | — |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| li6.transition_frequency.2s1_2-2p1_2.sansonetti2011.via_nasiri2023 | 14903.296732 cm^-1 | 2.00000e-7 | 14903.3 | -8.49939e-6 | 42.4969 | info | 1802672.90 | n/a |
| li6.transition_frequency.2s1_2-2p3_2.cog.brown2013 | 446799648.87 MHz | 0.0150000 | 4.46800e8 | 0.0405687 | 2.70458 | pass | 727413.24 | n/a |
| li6.transition_frequency.2s1_2-3s1_2.7li_plus_is.sanchez2009 | 815606727.59 MHz | 0.180000 | 8.15607e8 | 0.139290 | 0.773833 | pass | 67976.62 | n/a |
| li6.transition_frequency.2s1_2-3s1_2.bushaw2003.via_sanchez2009 | 815606731 MHz | 3.00000 | 8.15607e8 | -3.27071 | 1.09024 | pass | 4077.46 | n/a |
| li6.transition_frequency.2s1_2-3s1_2.i2line2004.via_sanchez2009 | 815606726.6 MHz | 2.70000 | 8.15607e8 | 1.12929 | 0.418256 | pass | 4532.14 | n/a |
| li6.transition_frequency.2s1_2-3s1_2.radziemski1995.via_sanchez2009 | 27205.7129 cm^-1 | 0.00100000 | 27205.7 | -0.000882745 | 0.882745 | pass | 407.25 | n/a |
| li6.transition_frequency.2s1_2_f1_2-2p1_2_f1_2.li2020 | 446789730.8424 MHz | 0.00230000 | 4.46790e8 | 0.274152 | 119.196 | fail |  |  |
| li6.transition_frequency.2s1_2_f1_2-2p1_2_f3_2.li2020 | 446789756.9439 MHz | 0.000800000 | 4.46790e8 | -0.132817 | 166.021 | fail |  |  |
| li6.transition_frequency.2s1_2_f3_2-2p1_2_f1_2.li2020 | 446789502.6393 MHz | 0.000900000 | 4.46790e8 | 0.271993 | 302.214 | fail |  |  |
| li6.transition_frequency.2s1_2_f3_2-2p1_2_f3_2.li2020 | 446789528.7442 MHz | 0.000900000 | 4.46790e8 | -0.138376 | 153.751 | fail |  |  |
| li6.transition_frequency.2s1_2_f3_2-2p1_2_f3_2.sansonetti2011.via_li2020 | 446789528.716 MHz | 0.0100000 | 4.46790e8 | -0.110176 | 11.0176 | fail |  |  |
| li7.transition_frequency.2s1_2-3s1_2.bushaw2003.via_sanchez2009 | 815618185 MHz | 3.00000 | 8.15618e8 | -3.43000 | 1.14333 | pass | 259.46 | 249.91 |
| li7.transition_frequency.2s1_2-3s1_2.i2line2004.via_sanchez2009 | 815618180.5 MHz | 2.70000 | 8.15618e8 | 1.07000 | 0.396296 | pass | 289.96 | 279.34 |
| li7.transition_frequency.2s1_2-3s1_2.radziemski1995.via_sanchez2009 | 27206.0952 cm^-1 | 0.00100000 | 27206.1 | -0.00112374 | 1.12374 | pass | 24.95 | 24.00 |

## Coverage

| Quantity | Measured or derived | Mapped | Skipped | Not available | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| hyperfine_constant | 94 | 92 | 0 |  | rel 0.0159311 | 0 | 0 | 10 | 54 | 26 | — |
| hyperfine_splitting | 8 | 8 | 0 |  | rel 0.0151956 | 0 | 0 | 0 | 7 | 0 | — |
| isotope_shift | 16 | 16 | 0 |  | abs 74.3243 MHz | — | — | — | — | — | 0 |
| other:fine_structure_interval | 14 | 14 | 0 |  | abs 0.0830149 MHz | — | — | — | — | — | 0 |
| polarizability | 7 | 7 | 0 |  | rel 0.00125961 | 0 | 1 | 6 | 0 | 0 | — |
| transition_frequency | 60 | 20 | 0 |  | rel 6.13603e-10 | 13 | 0 | 0 | 0 | 0 | — |

Unmapped quantities: 10. Unmapped measured rows: 62.

## Skip reasons


## Why references are unavailable

- `li7.tuneout_wavelength.2s1_2_f2.scalar.copenhaver2019`. The reported scalar detuning uses a resolved D1 F'=2 reference line. tuneout treats the D1 excited hyperfine levels together
- `li7.tuneout_wavelength.2s1_2_f2_mf0.sigma_pol.copenhaver2019`. The measured zero includes a polarization-dependent tensor shift and is a detuning from the resolved D1 F'=2 line
