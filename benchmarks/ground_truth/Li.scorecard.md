138 judged: 96 pass, 42 fail, 0 no answer. 19 shown for information. 85 not yet mapped.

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

N = 90, median r = 0.838520, within 1: 49 (54.4%), within 3: 71 (78.9%), within 10: 82 (91.1%).

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| hyperfine_constant | rel 0.00294393 | 0 | 1 | 55 | 22 | 12 | — |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| li6.hyperfine_constant.2p1_2.a.das2008.via_allegrini2022 | 17.394 MHz | 0.00400000 | 17.3975 | 0.00350236 | 0.875590 | pass |  |  |
| li6.hyperfine_constant.2p1_2.a.li2020rui2021.via_allegrini2022 | 17.4021 MHz | 0.000900000 | 17.3975 | -0.00459764 | 5.10849 | fail |  |  |
| li6.hyperfine_constant.2p1_2.a.li2021.via_allegrini2022 | 17.408 MHz | 0.0130000 | 17.3975 | -0.0104976 | 0.807511 | pass |  |  |
| li6.hyperfine_constant.2p1_2.a.nagourney1978.via_allegrini2022 | 17.8 MHz | 0.300000 | 17.3975 | -0.402498 | 1.34166 | pass |  |  |
| li6.hyperfine_constant.2p1_2.a.noble2006.via_allegrini2022 | 17.407 MHz | 0.0370000 | 17.3975 | -0.00949764 | 0.256693 | pass |  |  |
| li6.hyperfine_constant.2p1_2.a.orth1974.via_allegrini2022 | 17.375 MHz | 0.0180000 | 17.3975 | 0.0225024 | 1.25013 | pass |  |  |
| li6.hyperfine_constant.2p1_2.a.sansonetti2011.via_allegrini2022 | 17.407 MHz | 0.0100000 | 17.3975 | -0.00949764 | 0.949764 | pass |  |  |
| li6.hyperfine_constant.2p1_2.a.walls2003.via_allegrini2022 | 17.386 MHz | 0.0310000 | 17.3975 | 0.0115024 | 0.371044 | pass |  |  |
| li6.hyperfine_constant.2p1_2.a.wavg.allegrini2022 | 17.4017 MHz | 0.000900000 | 17.3975 | -0.00419764 | 4.66404 | fail |  |  |
| li6.hyperfine_constant.2p1_2.a.windholz1990.via_allegrini2022 | 16.81 MHz | 0.700000 | 17.3975 | 0.587502 | 0.839289 | pass |  |  |
| li6.hyperfine_constant.2p3_2.a.orth1974.via_allegrini2022 | -1.155 MHz | 0.00800000 | -1.15756 | -0.00256455 | 0.320569 | pass |  |  |
| li6.hyperfine_constant.2p3_2.b.orth1974.via_allegrini2022 | -0.1 MHz | 0.140000 | -0.00429383 | 0.0957062 | 0.683615 | pass |  |  |
| li6.hyperfine_constant.2s1_2.a.arimondo1977.via_allegrini2022 | 152.1368407 MHz | 2.00000e-6 | 152.040 | -0.0969921 | 48496.1 | fail |  |  |
| li6.hyperfine_constant.2s1_2.a.arimondo1977.via_noertershaeuser2011 | 152.13684 MHz | 3.00000e-6 | 152.040 | -0.0969914 | 32330.5 | fail |  |  |
| li6.hyperfine_constant.2s1_2.a.lorenzen1982.via_allegrini2022 | 151 MHz | 3.00000 | 152.040 | 1.03985 | 0.346616 | pass |  |  |
| li6.hyperfine_constant.2s1_2.a.noble2006.via_allegrini2022 | 152.121 MHz | 0.0570000 | 152.040 | -0.0811514 | 1.42371 | pass |  |  |
| li6.hyperfine_constant.2s1_2.a.sansonetti2011.via_allegrini2022 | 152.143 MHz | 0.0110000 | 152.040 | -0.103151 | 9.37740 | fail |  |  |
| li6.hyperfine_constant.2s1_2.a.walls2003.via_allegrini2022 | 152.109 MHz | 0.0430000 | 152.040 | -0.0691514 | 1.60817 | pass |  |  |
| li6.hyperfine_constant.2s1_2.a.windholz1990.via_allegrini2022 | 153.3 MHz | 1.10000 | 152.040 | -1.26015 | 1.14559 | pass |  |  |
| li6.hyperfine_constant.2s1_2.a.wu2018li2020.via_allegrini2022 | 152.1343 MHz | 0.000900000 | 152.040 | -0.0944514 | 104.946 | fail |  |  |
| li6.hyperfine_constant.3p1_2.a.nagourney1978.via_allegrini2022 | 5.3 MHz | 0.400000 | 5.26004 | -0.0399587 | 0.0998968 | pass |  |  |
| li6.hyperfine_constant.3p3_2.a.isler1969.via_allegrini2022 | -0.4 MHz | 0.0200000 | -0.384261 | 0.0157394 | 0.786968 | pass |  |  |
| li6.hyperfine_constant.3s1_2.a.bushaw2003.via_allegrini2022 | 35.263 MHz | 0.0150000 | 35.2348 | -0.0282207 | 1.88138 | pass |  |  |
| li6.hyperfine_constant.3s1_2.a.ewald2004.via_allegrini2022 | 35.283 MHz | 0.0100000 | 35.2348 | -0.0482207 | 4.82207 | fail |  |  |
| li6.hyperfine_constant.3s1_2.a.lien2011.via_allegrini2022 | 35.2 MHz | 0.200000 | 35.2348 | 0.0347793 | 0.173897 | pass |  |  |
| li6.hyperfine_constant.3s1_2.a.noertershaeuser2011 | 35.267 MHz | 0.0140000 | 35.2348 | -0.0322207 | 2.30148 | pass |  |  |
| li6.hyperfine_constant.3s1_2.a.vadla1987.via_allegrini2022 | 34 MHz | 13.0000 | 35.2348 | 1.23478 | 0.0949830 | pass |  |  |
| li6.hyperfine_constant.3s1_2.a.wavg.allegrini2022 | 35.274 MHz | 0.00700000 | 35.2348 | -0.0392207 | 5.60295 | fail |  |  |
| li6.hyperfine_constant.4s1_2.a.degraffenreid2003.via_allegrini2022 | 13.5 MHz | 0.800000 | 13.2922 | -0.207824 | 0.259781 | pass |  |  |
| li6.hyperfine_constant.4s1_2.a.kowalski1978.via_allegrini2022 | 13.1 MHz | 1.30000 | 13.2922 | 0.192176 | 0.147827 | pass |  |  |
| li6.hyperfine_constant.4s1_2.a.lorenzen1982.via_allegrini2022 | 15 MHz | 3.00000 | 13.2922 | -1.70782 | 0.569275 | pass |  |  |
| li6.hyperfine_constant.4s1_2.a.wavg.allegrini2022 | 13.5 MHz | 0.700000 | 13.2922 | -0.207824 | 0.296892 | pass |  |  |
| li7.hyperfine_constant.2p1_2.a.das2008.via_allegrini2022 | 46.024 MHz | 0.00300000 | 45.9473 | -0.0766544 | 25.5515 | info |  |  |
| li7.hyperfine_constant.2p1_2.a.huang2013.via_allegrini2022 | 45.946 MHz | 0.00400000 | 45.9473 | 0.00134556 | 0.336391 | pass |  |  |
| li7.hyperfine_constant.2p1_2.a.noble2006.via_allegrini2022 | 45.893 MHz | 0.0260000 | 45.9473 | 0.0543456 | 2.09021 | pass |  |  |
| li7.hyperfine_constant.2p1_2.a.orth1974.via_allegrini2022 | 45.914 MHz | 0.0250000 | 45.9473 | 0.0333456 | 1.33382 | pass |  |  |
| li7.hyperfine_constant.2p1_2.a.sansonetti2011.via_allegrini2022 | 45.938 MHz | 0.00500000 | 45.9473 | 0.00934556 | 1.86911 | pass |  |  |
| li7.hyperfine_constant.2p1_2.a.umfer1992.via_allegrini2022 | 46.175 MHz | 2.98000 | 45.9473 | -0.227654 | 0.0763941 | pass |  |  |
| li7.hyperfine_constant.2p1_2.a.walls2003.via_allegrini2022 | 46.01 MHz | 0.0250000 | 45.9473 | -0.0626544 | 2.50618 | pass |  |  |
| li7.hyperfine_constant.2p1_2.a.wavg.allegrini2022 | 46.005 MHz | 0.0160000 | 45.9473 | -0.0576544 | 3.60340 | fail |  |  |
| li7.hyperfine_constant.2p1_2.a.windholz1990.via_allegrini2022 | 46.05 MHz | 0.300000 | 45.9473 | -0.102654 | 0.342181 | pass |  |  |
| li7.hyperfine_constant.2p3_2.a.carlsson1989.via_allegrini2022 | -3.08 MHz | 0.0800000 | -3.05707 | 0.0229334 | 0.286667 | pass |  |  |
| li7.hyperfine_constant.2p3_2.a.nagourney1978.via_allegrini2022 | -2.95 MHz | 0.0400000 | -3.05707 | -0.107067 | 2.67667 | pass |  |  |
| li7.hyperfine_constant.2p3_2.a.orth1975.via_allegrini2022 | -3.055 MHz | 0.0140000 | -3.05707 | -0.00206661 | 0.147615 | pass |  |  |
| li7.hyperfine_constant.2p3_2.a.shimizu1987.via_allegrini2022 | -3.08 MHz | 0.0400000 | -3.05707 | 0.0229334 | 0.573335 | pass |  |  |
| li7.hyperfine_constant.2p3_2.a.umfer1992.via_allegrini2022 | -2.96 MHz | 0.880000 | -3.05707 | -0.0970666 | 0.110303 | pass |  |  |
| li7.hyperfine_constant.2p3_2.a.wavg.allegrini2022 | -3.05 MHz | 0.0160000 | -3.05707 | -0.00706661 | 0.441663 | pass |  |  |
| li7.hyperfine_constant.2p3_2.a.windholz1990.via_allegrini2022 | -3.18 MHz | 0.100000 | -3.05707 | 0.122933 | 1.22933 | pass |  |  |
| li7.hyperfine_constant.2p3_2.b.carlsson1989.via_allegrini2022 | -0.2 MHz | 0.270000 | -0.213574 | -0.0135743 | 0.0502751 | pass |  |  |
| li7.hyperfine_constant.2p3_2.b.orth1975.via_allegrini2022 | -0.221 MHz | 0.0290000 | -0.213574 | 0.00742573 | 0.256060 | pass |  |  |
| li7.hyperfine_constant.2p3_2.b.shimizu1987.via_allegrini2022 | -0.16 MHz | 0.100000 | -0.213574 | -0.0535743 | 0.535743 | pass |  |  |
| li7.hyperfine_constant.2p3_2.b.umfer1992.via_allegrini2022 | -0.1 MHz | 0.500000 | -0.213574 | -0.113574 | 0.227149 | pass |  |  |
| li7.hyperfine_constant.2p3_2.b.wavg.allegrini2022 | -0.22 MHz | 0.0300000 | -0.213574 | 0.00642573 | 0.214191 | pass |  |  |
| li7.hyperfine_constant.2p3_2.b.windholz1990.via_allegrini2022 | -0.8 MHz | 0.700000 | -0.213574 | 0.586426 | 0.837751 | pass |  |  |
| li7.hyperfine_constant.2s1_2.a.arimondo1977.via_noertershaeuser2011 | 401.752044 MHz | 3.00000e-6 | 401.535 | -0.216701 | 72233.6 | fail |  |  |
| li7.hyperfine_constant.2s1_2.a.beckmann1974.via_allegrini2022 | 401.7520433 MHz | 5.00000e-7 | 401.535 | -0.216700 | 433400 | fail |  |  |
| li7.hyperfine_constant.2s1_2.a.huang2013.via_allegrini2022 | 401.755 MHz | 0.00800000 | 401.535 | -0.219657 | 27.4571 | fail |  |  |
| li7.hyperfine_constant.2s1_2.a.lorenzen1982.via_allegrini2022 | 401 MHz | 5.00000 | 401.535 | 0.535343 | 0.107069 | pass |  |  |
| li7.hyperfine_constant.2s1_2.a.noble2006.via_allegrini2022 | 401.772 MHz | 0.0330000 | 401.535 | -0.236657 | 7.17142 | fail |  |  |
| li7.hyperfine_constant.2s1_2.a.sansonetti2011.via_allegrini2022 | 401.747 MHz | 0.00700000 | 401.535 | -0.211657 | 30.2367 | fail |  |  |
| li7.hyperfine_constant.2s1_2.a.walls2003.via_allegrini2022 | 401.767 MHz | 0.0390000 | 401.535 | -0.231657 | 5.93992 | fail |  |  |
| li7.hyperfine_constant.2s1_2.a.windholz1990.via_allegrini2022 | 401.81 MHz | 0.250000 | 401.535 | -0.274657 | 1.09863 | pass |  |  |
| li7.hyperfine_constant.3d3_2.a.burghardt1988.via_allegrini2022 | 0.843 MHz | 0.0410000 | 0.837805 | -0.00519530 | 0.126715 | pass |  |  |
| li7.hyperfine_constant.3d3_2.a.otto2002.via_allegrini2022 | 1.14 MHz | 0.490000 | 0.837805 | -0.302195 | 0.616725 | pass |  |  |
| li7.hyperfine_constant.3d5_2.a.burghardt1988.via_allegrini2022 | 0.3436 MHz | 0.00100000 | 0.343823 | 0.000223400 | 0.223400 | pass |  |  |
| li7.hyperfine_constant.3d5_2.a.otto2002.via_allegrini2022 | 0.31 MHz | 0.130000 | 0.343823 | 0.0338234 | 0.260180 | pass |  |  |
| li7.hyperfine_constant.3d5_2.a.wavg.allegrini2022 | 0.3426 MHz | 0.00100000 | 0.343823 | 0.00122340 | 1.22340 | pass |  |  |
| li7.hyperfine_constant.3p1_2.a.budick1966.via_allegrini2022 | 13.5 MHz | 0.200000 | 13.8926 | 0.392578 | 1.96289 | pass |  |  |
| li7.hyperfine_constant.3p1_2.a.nagourney1978.via_allegrini2022 | 13.7 MHz | 1.20000 | 13.8926 | 0.192578 | 0.160482 | pass |  |  |
| li7.hyperfine_constant.3p3_2.a.budick1966.via_allegrini2022 | -0.96 MHz | 0.130000 | -1.01482 | -0.0548219 | 0.421707 | pass |  |  |
| li7.hyperfine_constant.3p3_2.a.isler1969.via_allegrini2022 | -0.965 MHz | 0.0200000 | -1.01482 | -0.0498219 | 2.49109 | pass |  |  |
| li7.hyperfine_constant.3p3_2.a.nagourney1978.via_allegrini2022 | -1.036 MHz | 0.0160000 | -1.01482 | 0.0211781 | 1.32363 | pass |  |  |
| li7.hyperfine_constant.3p3_2.a.wavg.allegrini2022 | -1.01 MHz | 0.0200000 | -1.01482 | -0.00482189 | 0.241094 | pass |  |  |
| li7.hyperfine_constant.3p3_2.b.isler1969.via_allegrini2022 | -0.019 MHz | 0.0220000 | -0.0652688 | -0.0462688 | 2.10313 | pass |  |  |
| li7.hyperfine_constant.3p3_2.b.nagourney1978.via_allegrini2022 | -0.094 MHz | 0.0100000 | -0.0652688 | 0.0287312 | 2.87312 | pass |  |  |
| li7.hyperfine_constant.3p3_2.b.wavg.allegrini2022 | -0.081 MHz | 0.0280000 | -0.0652688 | 0.0157312 | 0.561830 | pass |  |  |
| li7.hyperfine_constant.3s1_2.a.bushaw2003.via_allegrini2022 | 93.106 MHz | 0.0110000 | 93.0551 | -0.0509295 | 4.62995 | fail |  |  |
| li7.hyperfine_constant.3s1_2.a.ewald2004.via_allegrini2022 | 93.117 MHz | 0.0250000 | 93.0551 | -0.0619295 | 2.47718 | pass |  |  |
| li7.hyperfine_constant.3s1_2.a.kumar2017 | 93.095 MHz | 0.0520000 | 93.0551 | -0.0399295 | 0.767875 | pass |  |  |
| li7.hyperfine_constant.3s1_2.a.lien2011.via_allegrini2022 | 93.13 MHz | 0.200000 | 93.0551 | -0.0749295 | 0.374647 | pass |  |  |
| li7.hyperfine_constant.3s1_2.a.noertershaeuser2011 | 93.103 MHz | 0.0110000 | 93.0551 | -0.0479295 | 4.35723 | fail |  |  |
| li7.hyperfine_constant.3s1_2.a.stevens1995.via_allegrini2022 | 94.68 MHz | 0.220000 | 93.0551 | -1.62493 | 7.38604 | info |  |  |
| li7.hyperfine_constant.3s1_2.a.vadla1987.via_allegrini2022 | 95 MHz | 10.0000 | 93.0551 | -1.94493 | 0.194493 | pass |  |  |
| li7.hyperfine_constant.3s1_2.a.wavg.allegrini2022 | 93.105 MHz | 0.00700000 | 93.0551 | -0.0499295 | 7.13278 | fail |  |  |
| li7.hyperfine_constant.4p3_2.a.isler1969.via_allegrini2022 | -0.41 MHz | 0.0400000 | -0.436570 | -0.0265704 | 0.664259 | pass |  |  |
| li7.hyperfine_constant.4s1_2.a.degraffenreid2003.via_allegrini2022 | 34.9 MHz | 0.400000 | 35.1060 | 0.205963 | 0.514907 | pass |  |  |
| li7.hyperfine_constant.4s1_2.a.kowalski1978.via_allegrini2022 | 36.4 MHz | 4.00000 | 35.1060 | -1.29404 | 0.323509 | pass |  |  |
| li7.hyperfine_constant.4s1_2.a.lorenzen1982.via_allegrini2022 | 38 MHz | 3.00000 | 35.1060 | -2.89404 | 0.964679 | pass |  |  |
| li7.hyperfine_constant.4s1_2.a.otto2002.via_allegrini2022 | 35.32 MHz | 0.720000 | 35.1060 | -0.214037 | 0.297274 | pass |  |  |
| li7.hyperfine_constant.4s1_2.a.wavg.allegrini2022 | 35.05 MHz | 0.350000 | 35.1060 | 0.0559627 | 0.159893 | pass |  |  |
| li7.hyperfine_constant.6s1_2.a.otto2002.via_allegrini2022 | 38 MHz | 1.50000 | 9.32673 | -28.6733 | 19.1155 | fail |  |  |
| li7.hyperfine_constant.7s1_2.a.otto2002.via_allegrini2022 | 9.2 MHz | 2.50000 | 5.69560 | -3.50440 | 1.40176 | pass |  |  |

## hyperfine_splitting

N = 7, median r = 4.89033, within 1: 2, within 3: 2, within 10: 4.

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| hyperfine_splitting | rel 0.000547005 | 0 | 0 | 7 | 0 | 0 | — |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| li6.hyperfine_splitting.2p1_2.das2008.via_singh2010 | 26.091 MHz | 0.00600000 | 26.0963 | 0.00525354 | 0.875590 | pass |  |  |
| li6.hyperfine_splitting.2p1_2.li2020 | 26.1031 MHz | 0.00140000 | 26.0963 | -0.00684646 | 4.89033 | fail |  |  |
| li6.hyperfine_splitting.2s1_2.li2020 | 228.2015 MHz | 0.00140000 | 228.060 | -0.141727 | 101.234 | fail |  |  |
| li7.hyperfine_splitting.2p1_2.das2008.via_singh2010 | 92.047 MHz | 0.00600000 | 91.8947 | -0.152309 | 25.3848 | fail |  |  |
| li7.hyperfine_splitting.2p1_2.singh2010 | 92.04 MHz | 0.00600000 | 91.8947 | -0.145309 | 24.2181 | fail |  |  |
| li7.hyperfine_splitting.3s1_2.bushaw2003.via_kumar2017 | 186.212 MHz | 0.0220000 | 186.110 | -0.101859 | 4.62995 | fail |  |  |
| li7.hyperfine_splitting.3s1_2.kumar2017 | 186.19 MHz | 0.105000 | 186.110 | -0.0798590 | 0.760561 | pass |  |  |
| li7.hyperfine_splitting.3s1_2.stevens1995.via_kumar2017 | 189.36 MHz | 0.430000 | 186.110 | -3.24986 | 7.55781 | info |  |  |

## isotope_shift

N = 12, median r = 565.060, within 1: 0 (0.0%), within 3: 0 (0.0%), within 10: 0 (0.0%).

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| isotope_shift | abs 78.2616 MHz | — | — | — | — | — | 0 |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| li7.isotope_shift.2s1_2-2p1_2.das2007.via_noertershaeuser2011 | 10534.215 MHz | 0.0320000 | 10455.8 | -78.3964 | 2449.89 | fail |  |  |
| li7.isotope_shift.2s1_2-2p1_2.noble2006.via_noertershaeuser2011 | 10534.039 MHz | 0.0700000 | 10455.8 | -78.2204 | 1117.43 | fail |  |  |
| li7.isotope_shift.2s1_2-2p1_2.sansonetti1995.via_noertershaeuser2011 | 10532.9 MHz | 0.600000 | 10455.8 | -77.0814 | 128.469 | fail |  |  |
| li7.isotope_shift.2s1_2-2p1_2.scherf1996.via_noertershaeuser2011 | 10533.13 MHz | 0.150000 | 10455.8 | -77.3114 | 515.410 | fail |  |  |
| li7.isotope_shift.2s1_2-2p1_2.walls2003.via_noertershaeuser2011 | 10534.26 MHz | 0.130000 | 10455.8 | -78.4414 | 603.396 | fail |  |  |
| li7.isotope_shift.2s1_2-2p3_2.brown2013 | 10534.293 MHz | 0.0220000 | 10455.9 | -78.4018 | 3563.72 | fail |  |  |
| li7.isotope_shift.2s1_2-2p3_2.das2007.via_brown2013 | 10533.352 MHz | 0.0680000 | 10455.9 | -77.4608 | 1139.13 | info |  |  |
| li7.isotope_shift.2s1_2-2p3_2.noble2006.via_brown2013 | 10534.194 MHz | 0.104000 | 10455.9 | -78.3028 | 752.911 | fail |  |  |
| li7.isotope_shift.2s1_2-2p3_2.sansonetti1995.via_noertershaeuser2011 | 10533.5 MHz | 0.500000 | 10455.9 | -77.6088 | 155.218 | fail |  |  |
| li7.isotope_shift.2s1_2-2p3_2.sansonetti2011.via_brown2013 | 10534.357 MHz | 0.0290000 | 10455.9 | -78.4658 | 2705.72 | fail |  |  |
| li7.isotope_shift.2s1_2-2p3_2.scherf1996.via_noertershaeuser2011 | 10534.9 MHz | 0.150000 | 10455.9 | -79.0088 | 526.725 | fail |  |  |
| li7.isotope_shift.2s1_2-2p3_2.walls2003.via_brown2013 | 10533.59 MHz | 0.140000 | 10455.9 | -77.6988 | 554.991 | info |  |  |
| li7.isotope_shift.2s1_2-3s1_2.bushaw2003.via_noertershaeuser2011 | 11453734 kHz | 30.0000 | 1.13992e7 | -54548.1 | 1818.27 | info |  |  |
| li7.isotope_shift.2s1_2-3s1_2.gsi2003.via_noertershaeuser2011 | 11453950 kHz | 130.000 | 1.13992e7 | -54764.1 | 421.262 | fail |  |  |
| li7.isotope_shift.2s1_2-3s1_2.noertershaeuser2011 | 11453970 kHz | 34.0000 | 1.13992e7 | -54784.1 | 1611.30 | info |  |  |
| li7.isotope_shift.2s1_2-3s1_2.sanchez2009 | 11453.85 MHz | 0.190000 | 11399.2 | -54.6641 | 287.706 | fail |  |  |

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

N = 13, median r = 1.14333, within 1: 4 (30.8%), within 3: 11 (84.6%), within 10: 13 (100.0%).

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| transition_frequency | rel 1.47130e-10 | 13 | 0 | 0 | 0 | 0 | — |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| li6.transition_frequency.2s1_2-2p1_2.sansonetti2011.via_nasiri2023 | 14903.296732 cm^-1 | 2.00000e-7 | 14903.3 | 5.01798e-6 | 25.0899 | info | 1802672.90 | n/a |
| li6.transition_frequency.2s1_2-2p3_2.cog.brown2013 | 446799648.87 MHz | 0.0150000 | 4.46800e8 | 0.0198002 | 1.32002 | pass | 727413.24 | n/a |
| li6.transition_frequency.2s1_2-3s1_2.7li_plus_is.sanchez2009 | 815606727.59 MHz | 0.180000 | 8.15607e8 | 0.120000 | 0.666667 | pass | 67976.62 | n/a |
| li6.transition_frequency.2s1_2-3s1_2.bushaw2003.via_sanchez2009 | 815606731 MHz | 3.00000 | 8.15607e8 | -3.29000 | 1.09667 | pass | 4077.46 | n/a |
| li6.transition_frequency.2s1_2-3s1_2.i2line2004.via_sanchez2009 | 815606726.6 MHz | 2.70000 | 8.15607e8 | 1.11000 | 0.411111 | pass | 4532.14 | n/a |
| li6.transition_frequency.2s1_2-3s1_2.radziemski1995.via_sanchez2009 | 27205.7129 cm^-1 | 0.00100000 | 27205.7 | -0.000882745 | 0.882745 | pass | 407.25 | n/a |
| li6.transition_frequency.2s1_2_f1_2-2p1_2_f1_2.li2020 | 446789730.8424 MHz | 0.00230000 | 4.46790e8 | 0.00633699 | 2.75521 | pass |  |  |
| li6.transition_frequency.2s1_2_f1_2-2p1_2_f3_2.li2020 | 446789756.9439 MHz | 0.000800000 | 4.46790e8 | 0.00109053 | 1.36316 | pass |  |  |
| li6.transition_frequency.2s1_2_f3_2-2p1_2_f1_2.li2020 | 446789502.6393 MHz | 0.000900000 | 4.46790e8 | 0.00417799 | 4.64221 | fail |  |  |
| li6.transition_frequency.2s1_2_f3_2-2p1_2_f3_2.li2020 | 446789528.7442 MHz | 0.000900000 | 4.46790e8 | -0.00446844 | 4.96493 | fail |  |  |
| li6.transition_frequency.2s1_2_f3_2-2p1_2_f3_2.sansonetti2011.via_li2020 | 446789528.716 MHz | 0.0100000 | 4.46790e8 | 0.0237315 | 2.37315 | pass |  |  |
| li7.transition_frequency.2s1_2-3s1_2.bushaw2003.via_sanchez2009 | 815618185 MHz | 3.00000 | 8.15618e8 | -3.43000 | 1.14333 | pass | 259.46 | 249.91 |
| li7.transition_frequency.2s1_2-3s1_2.i2line2004.via_sanchez2009 | 815618180.5 MHz | 2.70000 | 8.15618e8 | 1.07000 | 0.396296 | pass | 289.96 | 279.34 |
| li7.transition_frequency.2s1_2-3s1_2.radziemski1995.via_sanchez2009 | 27206.0952 cm^-1 | 0.00100000 | 27206.1 | -0.00112374 | 1.12374 | pass | 24.95 | 24.00 |

## Coverage

| Quantity | Measured or derived | Mapped | Skipped | Not available | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| hyperfine_constant | 94 | 92 | 0 |  | rel 0.00294393 | 0 | 1 | 55 | 22 | 12 | — |
| hyperfine_splitting | 8 | 8 | 0 |  | rel 0.000547005 | 0 | 0 | 7 | 0 | 0 | — |
| isotope_shift | 16 | 16 | 0 |  | abs 78.2616 MHz | — | — | — | — | — | 0 |
| other:fine_structure_interval | 14 | 14 | 0 |  | abs 0.0830149 MHz | — | — | — | — | — | 0 |
| polarizability | 7 | 7 | 0 |  | rel 0.00125961 | 0 | 1 | 6 | 0 | 0 | — |
| transition_frequency | 60 | 20 | 0 |  | rel 1.47130e-10 | 13 | 0 | 0 | 0 | 0 | — |

Unmapped quantities: 10. Unmapped measured rows: 62.

## Skip reasons


## Why references are unavailable

- `li7.tuneout_wavelength.2s1_2_f2.scalar.copenhaver2019`. The reported scalar detuning uses a resolved D1 F'=2 reference line. tuneout treats the D1 excited hyperfine levels together
- `li7.tuneout_wavelength.2s1_2_f2_mf0.sigma_pol.copenhaver2019`. The measured zero includes a polarization-dependent tensor shift and is a detuning from the resolved D1 F'=2 line
