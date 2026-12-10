299 judged: 78 pass, 145 fail, 76 no answer. 46 shown for information. 178 not yet mapped.

Median miss is the absolute error divided by the reference magnitude (rel) for judged answers with a nonzero reference. The five bands count relative misses. Quantities listed in [the miss policy](../../tools/ground_truth_miss.json) use the absolute error in one common unit (abs). Other units counts judged answers excluded from the absolute median because their units could not be converted.

## catalog_input

Shown for information because this row is the source of a catalog number.

N = 0, median r = n/a, within 1: 0, within 3: 0, within 10: 0.

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ionization_energy | rel n/a | 0 | 0 | 0 | 0 | 0 | — |
| quantum_defect | rel n/a | 0 | 0 | 0 | 0 | 0 | — |
| transition_frequency | rel n/a | 0 | 0 | 0 | 0 | 0 | — |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| cs133.ionization_energy.6s_2s1_2.deiglmayr2016 | 31406.4677325 cm^-1 | 1.40000e-6 | 31406.5 | 0.00000 | 0.00000 | info | -0.97 | n/a |
| cs133.quantum_defect.nf5_2.d0.bai2023 | 0.03341537 dimensionless | 7.00000e-7 | 0.0334154 | 0.00000 | 0.00000 | info |  |  |
| cs133.quantum_defect.nf5_2.d2.bai2023 | -0.2014 dimensionless | 0.00160000 | -0.201400 | 0.00000 | 0.00000 | info |  |  |
| cs133.quantum_defect.nf7_2.d0.bai2023 | 0.0335646 dimensionless | 1.30000e-6 | 0.0335646 | 0.00000 | 0.00000 | info |  |  |
| cs133.quantum_defect.nf7_2.d2.bai2023 | -0.2052 dimensionless | 0.00290000 | -0.205200 | 0.00000 | 0.00000 | info |  |  |
| cs133.transition_frequency.6s_2s1_2-6p_2p1_2.gerginov2006 | 335116048748.1 kHz | 2.40000 | 3.35116e11 | 0.00000 | 0.00000 | info | -6.07 | -0.05 |
| cs133.transition_frequency.6s_2s1_2-6p_2p3_2.udem2000 | 351.7257185 THz | 1.10000e-7 | 351.726 | 1.13687e-13 | 1.03352e-6 | info | -0.37 | -0.23 |

## effective_lifetime

N = 0, median r = n/a, within 1: 0, within 3: 0, within 10: 0.

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| lifetime | rel n/a | 0 | 0 | 0 | 0 | 0 | — |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| cs133.lifetime.60d5_2.song2022 | 75.7 us | 0.700000 | 76.3686 | 0.668602 | 0.955145 | info | 1.49[^1] | 1.61[^2] |
| cs133.lifetime.60s1_2.song2022 | 95.4 us | 2.70000 | 93.7846 | -1.61539 | 0.598292 | info | -0.54[^1] | -0.20[^2] |
| cs133.lifetime.63d5_2.song2022 | 85.3 us | 0.300000 | 86.9084 | 1.60842 | 5.36140 | info | 6.93[^1] | 7.28[^2] |
| cs133.lifetime.63s1_2.song2022 | 107.4 us | 2.40000 | 106.289 | -1.11090 | 0.462877 | info | -0.37[^1] | 0.05[^2] |
| cs133.lifetime.65d5_2.song2022 | 94.6 us | 2.40000 | 94.3694 | -0.230556 | 0.0960650 | info | 0.13[^1] | 0.18[^2] |
| cs133.lifetime.65s1_2.song2022 | 115.7 us | 1.80000 | 115.098 | -0.601789 | 0.334327 | info | -0.19[^1] | 0.41[^2] |
| cs133.lifetime.67d5_2.song2022 | 102 us | 6.30000 | 102.182 | 0.181576 | 0.0288216 | info | 0.13[^1] | 0.15[^2] |
| cs133.lifetime.67s1_2.song2022 | 124.4 us | 1.80000 | 124.287 | -0.112588 | 0.0625487 | info | 0.10[^1] | 0.74[^2] |
| cs133.lifetime.70d5_2.song2022 | 115.4 us | 2.20000 | 114.564 | -0.835610 | 0.379823 | info | -0.05[^1] | 0.03[^2] |
| cs133.lifetime.70s1_2.song2022 | 138.6 us | 2.40000 | 138.787 | 0.186829 | 0.0778456 | info | 0.23[^1] | 0.76[^2] |
| cs133.lifetime.73d5_2.song2022 | 127 us | 2.50000 | 127.753 | 0.752805 | 0.301122 | info | 0.65[^1] | 0.73[^2] |
| cs133.lifetime.73s1_2.song2022 | 153.5 us | 4.20000 | 154.149 | 0.648943 | 0.154510 | info | 0.26[^1] | 0.59[^2] |
| cs133.lifetime.76d5_2.song2022 | 141.5 us | 2.70000 | 141.755 | 0.255160 | 0.0945036 | info | 0.47[^1] | 0.56[^2] |
| cs133.lifetime.76s1_2.song2022 | 169.5 us | 2.40000 | 170.378 | 0.877734 | 0.365723 | info | 0.59[^1] | 1.21[^2] |
| cs133.lifetime.80d5_2.song2022 | 161 us | 3.50000 | 161.704 | 0.704451 | 0.201272 | info | 0.55[^1] | 0.64[^2] |
| cs133.lifetime.80s1_2.song2022 | 191.5 us | 4.40000 | 193.370 | 1.87037 | 0.425084 | info | 0.57[^1] | 0.95[^2] |
| cs133.lifetime.83d5_2.song2022 | 176.6 us | 1.80000 | 177.635 | 1.03506 | 0.575033 | info | 1.35[^1] | 1.67[^2] |
| cs133.lifetime.83s1_2.song2022 | 209.8 us | 1.00000 | 211.634 | 1.83445 | 1.83445 | info | 2.60[^1] | 4.54[^2] |

## hyperfine_constant

N = 43, median r = 130.891, within 1: 1 (2.3%), within 3: 2 (4.7%), within 10: 5 (11.6%).

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| hyperfine_constant | rel 0.162967 | 0 | 0 | 14 | 5 | 24 | — |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| cs133.hyperfine_constant.10d_2d3_2.a.aao2022_wa | 1.524 MHz | 0.0130000 | n/a | n/a | n/a | no_answer |  |  |
| cs133.hyperfine_constant.10d_2d3_2.a.deech1977 | 1.51 MHz | 0.0200000 | n/a | n/a | n/a | no_answer |  |  |
| cs133.hyperfine_constant.10d_2d3_2.a.otto2002 | 1.503 MHz | 0.0910000 | n/a | n/a | n/a | no_answer |  |  |
| cs133.hyperfine_constant.10d_2d3_2.a.sagle1991 | 1.54 MHz | 0.0200000 | n/a | n/a | n/a | no_answer |  |  |
| cs133.hyperfine_constant.10d_2d3_2.a.svanberg1975 | 1.52 MHz | 0.0300000 | n/a | n/a | n/a | no_answer |  |  |
| cs133.hyperfine_constant.10d_2d5_2.a.auzinsh2007 | -0.34 MHz | 0.0300000 | n/a | n/a | n/a | no_answer |  |  |
| cs133.hyperfine_constant.10p_2p1_2.a.farley1977 | 13.9 MHz | 0.200000 | n/a | n/a | n/a | no_answer |  |  |
| cs133.hyperfine_constant.10p_2p3_2.a.rydberg1972 | 2.481 MHz | 0.00900000 | n/a | n/a | n/a | no_answer |  |  |
| cs133.hyperfine_constant.10s_2s1_2.a.tsekeris1974 | 63.2 MHz | 0.300000 | n/a | n/a | n/a | no_answer |  |  |
| cs133.hyperfine_constant.11d_2d3_2.a.deech1977 | 1.05 MHz | 0.0400000 | n/a | n/a | n/a | no_answer |  |  |
| cs133.hyperfine_constant.11d_2d3_2.a.otto2002 | 1.11 MHz | 0.110000 | n/a | n/a | n/a | no_answer |  |  |
| cs133.hyperfine_constant.11d_2d3_2.a.quirk2022 | 1.053 MHz | 0.00690000 | n/a | n/a | n/a | no_answer |  |  |
| cs133.hyperfine_constant.11d_2d3_2.a.svanberg1974 | 1.055 MHz | 0.0150000 | n/a | n/a | n/a | no_answer |  |  |
| cs133.hyperfine_constant.11d_2d5_2.a.aao2022_wa | -0.225 MHz | 0.0410000 | n/a | n/a | n/a | no_answer |  |  |
| cs133.hyperfine_constant.11d_2d5_2.a.quirk2022 | -0.21 MHz | 0.0600000 | n/a | n/a | n/a | no_answer |  |  |
| cs133.hyperfine_constant.11d_2d5_2.a.svanberg1974 | -0.24 MHz | 0.0600000 | n/a | n/a | n/a | no_answer |  |  |
| cs133.hyperfine_constant.11p_2p3_2.a.belin1974 | 1.6 MHz | 0.0150000 | n/a | n/a | n/a | no_answer |  |  |
| cs133.hyperfine_constant.11s_2s1_2.a.aao2022_wawee | 39.15 MHz | 0.150000 | n/a | n/a | n/a | no_answer |  |  |
| cs133.hyperfine_constant.11s_2s1_2.a.he2012 | 38.81 MHz | 0.230000 | n/a | n/a | n/a | no_answer |  |  |
| cs133.hyperfine_constant.11s_2s1_2.a.otto2002 | 39.4 MHz | 1.70000 | n/a | n/a | n/a | no_answer |  |  |
| cs133.hyperfine_constant.11s_2s1_2.a.tsekeris1974 | 39.4 MHz | 0.200000 | n/a | n/a | n/a | no_answer |  |  |
| cs133.hyperfine_constant.12d_2d3_2.a.deech1977 | 0.75 MHz | 0.0200000 | n/a | n/a | n/a | no_answer |  |  |
| cs133.hyperfine_constant.12d_2d3_2.a.svanberg1974 | 0.758 MHz | 0.0120000 | n/a | n/a | n/a | no_answer |  |  |
| cs133.hyperfine_constant.12d_2d5_2.a.svanberg1974 | -0.19 MHz | 0.0500000 | n/a | n/a | n/a | no_answer |  |  |
| cs133.hyperfine_constant.12p_2p3_2.a.belin1976a | 1.1 MHz | 0.0300000 | n/a | n/a | n/a | no_answer |  |  |
| cs133.hyperfine_constant.12s_2s1_2.a.otto2002 | 26.4 MHz | 1.60000 | n/a | n/a | n/a | no_answer |  |  |
| cs133.hyperfine_constant.12s_2s1_2.a.quirk2022 | 26.318 MHz | 0.0150000 | n/a | n/a | n/a | no_answer |  |  |
| cs133.hyperfine_constant.12s_2s1_2.a.tsekeris1975b | 26.31 MHz | 0.100000 | n/a | n/a | n/a | no_answer |  |  |
| cs133.hyperfine_constant.5d_2d3_2.a.fredriksson1980 | 48.6 MHz | 0.200000 | 37.4695 | -11.1305 | 55.6524 | fail |  |  |
| cs133.hyperfine_constant.5d_2d3_2.a.ryschka1981 | 48.8 MHz | 0.300000 | 37.4695 | -11.3305 | 37.7682 | fail |  |  |
| cs133.hyperfine_constant.5d_2d3_2.a.yei1998 | 48.78 MHz | 0.0700000 | 37.4695 | -11.3105 | 161.578 | fail |  |  |
| cs133.hyperfine_constant.5d_2d5_2.a.fredriksson1980 | -21.2 MHz | 0.200000 | -39.3138 | -18.1138 | 90.5691 | fail |  |  |
| cs133.hyperfine_constant.5d_2d5_2.a.lam1980 | -22.1 MHz | 0.500000 | -39.3138 | -17.2138 | 34.4276 | fail |  |  |
| cs133.hyperfine_constant.5d_2d5_2.a.yei1998 | -21.24 MHz | 0.0500000 | -39.3138 | -18.0738 | 361.476 | fail |  |  |
| cs133.hyperfine_constant.6d_2d3_2.a.chen2018 | 16.338 MHz | 0.00300000 | 13.6714 | -2.66665 | 888.883 | fail |  |  |
| cs133.hyperfine_constant.6d_2d3_2.a.cheng2017 | 16.3331 MHz | 0.00800000 | 13.6714 | -2.66175 | 332.719 | fail |  |  |
| cs133.hyperfine_constant.6d_2d3_2.a.kortyna2006 | 16.34 MHz | 0.0300000 | 13.6714 | -2.66865 | 88.9550 | fail |  |  |
| cs133.hyperfine_constant.6d_2d3_2.a.ohtsuka2005 | 16.17 MHz | 0.170000 | 13.6714 | -2.49865 | 14.6979 | fail |  |  |
| cs133.hyperfine_constant.6d_2d3_2.a.tai1975 | 16.3 MHz | 0.150000 | 13.6714 | -2.62865 | 17.5243 | fail |  |  |
| cs133.hyperfine_constant.6d_2d5_2.a.aao2022_rec | -4.629 MHz | 0.0110000 | -9.89565 | -5.26665 | 478.786 | fail |  |  |
| cs133.hyperfine_constant.6d_2d5_2.a.georgiades1994 | -4.69 MHz | 0.0400000 | -9.89565 | -5.20565 | 130.141 | fail |  |  |
| cs133.hyperfine_constant.6d_2d5_2.a.herd2021 | -4.629 MHz | 0.0140000 | -9.89565 | -5.26665 | 376.189 | fail |  |  |
| cs133.hyperfine_constant.6d_2d5_2.a.kortyna2006 | -4.66 MHz | 0.0400000 | -9.89565 | -5.23565 | 130.891 | fail |  |  |
| cs133.hyperfine_constant.6d_2d5_2.a.ohtsuka2005 | -4.56 MHz | 0.0900000 | -9.89565 | -5.33565 | 59.2849 | fail |  |  |
| cs133.hyperfine_constant.6d_2d5_2.a.wang2020a | -4.59 MHz | 0.0600000 | -9.89565 | -5.30565 | 88.4274 | fail |  |  |
| cs133.hyperfine_constant.6p_2p1_2.a.aao2022_wawee | 291.9263 MHz | 0.00250000 | 293.131 | 1.20430 | 481.720 | fail |  |  |
| cs133.hyperfine_constant.6p_2p1_2.a.abele1975a | 291.9 MHz | 0.120000 | 293.131 | 1.23060 | 10.2550 | fail |  |  |
| cs133.hyperfine_constant.6p_2p1_2.a.coc1987 | 291.3 MHz | 0.700000 | 293.131 | 1.83060 | 2.61514 | pass |  |  |
| cs133.hyperfine_constant.6p_2p1_2.a.das2006a | 291.918 MHz | 0.00800000 | 293.131 | 1.21260 | 151.575 | fail |  |  |
| cs133.hyperfine_constant.6p_2p1_2.a.das2006b | 291.9135 MHz | 0.00150000 | 293.131 | 1.21710 | 811.399 | info |  |  |
| cs133.hyperfine_constant.6p_2p1_2.a.gerginov2006 | 291.9309 MHz | 0.00120000 | 293.131 | 1.19970 | 999.749 | fail |  |  |
| cs133.hyperfine_constant.6p_2p1_2.a.rafac1997 | 291.885 MHz | 0.0800000 | 293.131 | 1.24560 | 15.5700 | fail |  |  |
| cs133.hyperfine_constant.6p_2p1_2.a.truong2015 | 291.929 MHz | 0.00100000 | 293.131 | 1.20160 | 1201.60 | fail |  |  |
| cs133.hyperfine_constant.6p_2p1_2.a.udem1999 | 291.922 MHz | 0.0200000 | 293.131 | 1.20860 | 60.4300 | fail |  |  |
| cs133.hyperfine_constant.6p_2p1_2.rafac1997_steck | 291.89 MHz | 0.0800000 | 293.131 | 1.24060 | 15.5075 | fail |  |  |
| cs133.hyperfine_constant.6p_2p1_2.steck_wa | 291.9201 MHz | 0.00750000 | 293.131 | 1.21050 | 161.400 | fail |  |  |
| cs133.hyperfine_constant.6p_2p3_2.a.aao2022_wawee | 50.2878 MHz | 0.00110000 | 60.7021 | 10.4143 | 9467.56 | fail |  |  |
| cs133.hyperfine_constant.6p_2p3_2.a.das2005 | 50.28163 MHz | 0.000860000 | 60.7021 | 10.4205 | 12116.8 | info |  |  |
| cs133.hyperfine_constant.6p_2p3_2.a.gerginov2003 | 50.28827 MHz | 0.000230000 | 60.7021 | 10.4138 | 45277.6 | info |  |  |
| cs133.hyperfine_constant.6p_2p3_2.a.tanner1988 | 50.275 MHz | 0.00300000 | 60.7021 | 10.4271 | 3475.71 | fail |  |  |
| cs133.hyperfine_constant.6p_2p3_2.a.thibault1981 | 50.15 MHz | 0.0800000 | 60.7021 | 10.5521 | 131.901 | fail |  |  |
| cs133.hyperfine_constant.7d_2d3_2.a.aao2022_wa | 7.38 MHz | 0.00800000 | n/a | n/a | n/a | no_answer |  |  |
| cs133.hyperfine_constant.7d_2d3_2.a.jin2013 | 7.38 MHz | 0.190000 | n/a | n/a | n/a | no_answer |  |  |
| cs133.hyperfine_constant.7d_2d3_2.a.kirankumar2013 | 7.38 MHz | 0.0100000 | n/a | n/a | n/a | no_answer |  |  |
| cs133.hyperfine_constant.7d_2d3_2.a.kortyna2008 | 7.36 MHz | 0.0300000 | n/a | n/a | n/a | no_answer |  |  |
| cs133.hyperfine_constant.7d_2d3_2.a.lee2011 | 7.36 MHz | 0.0700000 | n/a | n/a | n/a | no_answer |  |  |
| cs133.hyperfine_constant.7d_2d3_2.a.stalnaker2010 | 7.386 MHz | 0.0150000 | n/a | n/a | n/a | no_answer |  |  |
| cs133.hyperfine_constant.7d_2d3_2.a.wang2021 | 7.39 MHz | 0.0600000 | n/a | n/a | n/a | no_answer |  |  |
| cs133.hyperfine_constant.7d_2d5_2.a.auzinsh2007 | -1.56 MHz | 0.0900000 | n/a | n/a | n/a | no_answer |  |  |
| cs133.hyperfine_constant.7d_2d5_2.a.lee2011 | -1.81 MHz | 0.0500000 | n/a | n/a | n/a | no_answer |  |  |
| cs133.hyperfine_constant.7d_2d5_2.a.stalnaker2010 | -1.717 MHz | 0.0150000 | n/a | n/a | n/a | no_answer |  |  |
| cs133.hyperfine_constant.7d_2d5_2.a.wang2020b | -1.7 MHz | 0.0300000 | n/a | n/a | n/a | no_answer |  |  |
| cs133.hyperfine_constant.7d_2d5_2.a.wang2021 | -1.79 MHz | 0.0500000 | n/a | n/a | n/a | no_answer |  |  |
| cs133.hyperfine_constant.7p_2p1_2.a.aao2022_wa | 94.37 MHz | 0.0300000 | 94.5973 | 0.227342 | 7.57808 | fail |  |  |
| cs133.hyperfine_constant.7p_2p1_2.a.feiertag1972 | 94.35 MHz | 0.0400000 | 94.5973 | 0.247342 | 6.18356 | fail |  |  |
| cs133.hyperfine_constant.7p_2p1_2.a.gerhardt1978 | 94.2 MHz | 0.500000 | 94.5973 | 0.397342 | 0.794685 | pass |  |  |
| cs133.hyperfine_constant.7p_2p1_2.a.williams2018 | 94.4 MHz | 0.0500000 | 94.5973 | 0.197342 | 3.94685 | fail |  |  |
| cs133.hyperfine_constant.7p_2p3_2.a.aao2022_wa | 16.605 MHz | 0.00400000 | 19.9667 | 3.36166 | 840.416 | fail |  |  |
| cs133.hyperfine_constant.7p_2p3_2.a.aiv1977 | 16.605 MHz | 0.00600000 | 19.9667 | 3.36166 | 560.277 | fail |  |  |
| cs133.hyperfine_constant.7p_2p3_2.a.deech1977 | 16.6 MHz | 0.300000 | 19.9667 | 3.36666 | 11.2222 | fail |  |  |
| cs133.hyperfine_constant.7p_2p3_2.a.williams2018 | 16.605 MHz | 0.00600000 | 19.9667 | 3.36166 | 560.277 | fail |  |  |
| cs133.hyperfine_constant.7s_2s1_2.a.aao2022_wawee | 545.856 MHz | 0.0140000 | 560.510 | 14.6537 | 1046.69 | fail |  |  |
| cs133.hyperfine_constant.7s_2s1_2.a.gilbert1983 | 545.9 MHz | 0.0900000 | 560.510 | 14.6097 | 162.330 | fail |  |  |
| cs133.hyperfine_constant.7s_2s1_2.a.he2020 | 545.87 MHz | 0.0100000 | 560.510 | 14.6397 | 1463.97 | fail |  |  |
| cs133.hyperfine_constant.7s_2s1_2.a.tian2019 | 545.9 MHz | 0.320000 | 560.510 | 14.6097 | 45.6552 | fail |  |  |
| cs133.hyperfine_constant.7s_2s1_2.a.yang2016 | 545.818 MHz | 0.0160000 | 560.510 | 14.6917 | 918.229 | fail |  |  |
| cs133.hyperfine_constant.8d_2d3_2.a.aiv1977 | 3.94 MHz | 0.0800000 | n/a | n/a | n/a | no_answer |  |  |
| cs133.hyperfine_constant.8d_2d3_2.a.deech1977 | 3.92 MHz | 0.0700000 | n/a | n/a | n/a | no_answer |  |  |
| cs133.hyperfine_constant.8d_2d3_2.a.sagle1991 | 3.95 MHz | 0.0100000 | n/a | n/a | n/a | no_answer |  |  |
| cs133.hyperfine_constant.8d_2d3_2.a.vanwijngaarden1991b | 3.92 MHz | 0.100000 | n/a | n/a | n/a | no_answer |  |  |
| cs133.hyperfine_constant.8d_2d5_2.a.aiv1977 | -0.85 MHz | 0.200000 | n/a | n/a | n/a | no_answer |  |  |
| cs133.hyperfine_constant.8p_2p1_2.a.aao2022_wa | 42.96 MHz | 0.0900000 | n/a | n/a | n/a | no_answer |  |  |
| cs133.hyperfine_constant.8p_2p1_2.a.cataliotti1996 | 42.9 MHz | 0.300000 | n/a | n/a | n/a | no_answer |  |  |
| cs133.hyperfine_constant.8p_2p1_2.a.tai1973 | 42.97 MHz | 0.100000 | n/a | n/a | n/a | no_answer |  |  |
| cs133.hyperfine_constant.8p_2p3_2.a.aao2022_rec_wa | 7.58 MHz | 0.0300000 | n/a | n/a | n/a | no_answer |  |  |
| cs133.hyperfine_constant.8p_2p3_2.a.abele1975b | 7.644 MHz | 0.0250000 | n/a | n/a | n/a | no_answer |  |  |
| cs133.hyperfine_constant.8p_2p3_2.a.barbey1962 | 7.55 MHz | 0.0500000 | n/a | n/a | n/a | no_answer |  |  |
| cs133.hyperfine_constant.8p_2p3_2.a.bayram2014 | 7.42 MHz | 0.0600000 | n/a | n/a | n/a | no_answer |  |  |
| cs133.hyperfine_constant.8p_2p3_2.a.bucka1962 | 7.626 MHz | 0.00500000 | n/a | n/a | n/a | no_answer |  |  |
| cs133.hyperfine_constant.8p_2p3_2.a.faist1964 | 7.58 MHz | 0.0100000 | n/a | n/a | n/a | no_answer |  |  |
| cs133.hyperfine_constant.8s_2s1_2.a.aao2022_wa | 219.125 MHz | 0.00300000 | n/a | n/a | n/a | no_answer |  |  |
| cs133.hyperfine_constant.8s_2s1_2.a.bellini1997 | 205 MHz | 15.0000 | n/a | n/a | n/a | no_answer |  |  |
| cs133.hyperfine_constant.8s_2s1_2.a.campani1978 | 225 MHz | 15.0000 | n/a | n/a | n/a | no_answer |  |  |
| cs133.hyperfine_constant.8s_2s1_2.a.fendel2007 | 219.125 MHz | 0.00400000 | n/a | n/a | n/a | no_answer |  |  |
| cs133.hyperfine_constant.8s_2s1_2.a.fort1995a | 219 MHz | 1.00000 | n/a | n/a | n/a | no_answer |  |  |
| cs133.hyperfine_constant.8s_2s1_2.a.fort1995b | 220 MHz | 1.00000 | n/a | n/a | n/a | no_answer |  |  |
| cs133.hyperfine_constant.8s_2s1_2.a.hagel1999 | 219.12 MHz | 0.0100000 | n/a | n/a | n/a | no_answer |  |  |
| cs133.hyperfine_constant.8s_2s1_2.a.herrmann1985 | 219.3 MHz | 0.200000 | n/a | n/a | n/a | no_answer |  |  |
| cs133.hyperfine_constant.8s_2s1_2.a.jin2013 | 219.137 MHz | 0.0110000 | n/a | n/a | n/a | no_answer |  |  |
| cs133.hyperfine_constant.8s_2s1_2.a.stalnaker2010 | 219.14 MHz | 0.110000 | n/a | n/a | n/a | no_answer |  |  |
| cs133.hyperfine_constant.8s_2s1_2.a.wang2013 | 219.08 MHz | 0.120000 | n/a | n/a | n/a | no_answer |  |  |
| cs133.hyperfine_constant.8s_2s1_2.a.wu2013 | 219.124 MHz | 0.00700000 | n/a | n/a | n/a | no_answer |  |  |
| cs133.hyperfine_constant.9d_2d3_2.a.aao2022_wa | 2.375 MHz | 0.0100000 | n/a | n/a | n/a | no_answer |  |  |
| cs133.hyperfine_constant.9d_2d3_2.a.aiv1977 | 2.35 MHz | 0.0400000 | n/a | n/a | n/a | no_answer |  |  |
| cs133.hyperfine_constant.9d_2d3_2.a.deech1977 | 2.32 MHz | 0.0400000 | n/a | n/a | n/a | no_answer |  |  |
| cs133.hyperfine_constant.9d_2d3_2.a.sagle1991 | 2.38 MHz | 0.0100000 | n/a | n/a | n/a | no_answer |  |  |
| cs133.hyperfine_constant.9d_2d5_2.a.auzinsh2007 | -0.43 MHz | 0.0400000 | n/a | n/a | n/a | no_answer |  |  |
| cs133.hyperfine_constant.9p_2p1_2.a.tsekeris1975a | 23.19 MHz | 0.150000 | n/a | n/a | n/a | no_answer |  |  |
| cs133.hyperfine_constant.9p_2p3_2.a.rydberg1972 | 4.123 MHz | 0.00300000 | n/a | n/a | n/a | no_answer |  |  |
| cs133.hyperfine_constant.9s_2s1_2.a.aao2022_rec9s | 110.999 MHz | 0.00300000 | n/a | n/a | n/a | info |  |  |
| cs133.hyperfine_constant.9s_2s1_2.a.farley1977 | 110.1 MHz | 0.500000 | n/a | n/a | n/a | no_answer |  |  |
| cs133.hyperfine_constant.9s_2s1_2.a.jin2013 | 110.15 MHz | 0.0130000 | n/a | n/a | n/a | info |  |  |
| cs133.hyperfine_constant.9s_2s1_2.a.kirankumar2012 | 109.7 MHz | 0.300000 | n/a | n/a | n/a | no_answer |  |  |
| cs133.hyperfine_constant.9s_2s1_2.a.morgenweg2014 | 109.999 MHz | 0.00300000 | n/a | n/a | n/a | info |  |  |
| cs133.hyperfine_constant.9s_2s1_2.a.stalnaker2010 | 109.93 MHz | 0.0900000 | n/a | n/a | n/a | no_answer |  |  |

## hyperfine_splitting

N = 3, median r = 59.6839, within 1: 0, within 3: 0, within 10: 0.

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| hyperfine_splitting | rel 0.00414014 | 0 | 0 | 3 | 0 | 0 | — |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| cs133.hyperfine_splitting.6p_2p1_2.gerginov2006 | 1167723.6 kHz | 4.80000 | 1.17252e6 | 4798.80 | 999.749 | fail |  |  |
| cs133.hyperfine_splitting.6p_2p1_2.rafac1997_gerginov | 1167540 kHz | 320.000 | 1.17252e6 | 4982.40 | 15.5700 | fail |  |  |
| cs133.hyperfine_splitting.6p_2p1_2.udem1999_gerginov | 1167688 kHz | 81.0000 | 1.17252e6 | 4834.40 | 59.6839 | fail |  |  |

## lande_g_factor

N = 5, median r = 36.4323, within 1: 2, within 3: 2, within 10: 2.

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| g_factor | rel 7.97862e-5 | 0 | 3 | 2 | 0 | 0 | — |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| cs133.g_factor.6p_2p1_2.steck | 0.6659 | 9.00000e-5 | 0.665894 | -6.43479e-6 | 0.0714976 | pass | -0.13 | n/a |
| cs133.g_factor.6p_2p3_2.abele1975 | 1.334 | 0.000300000 | 1.33411 | 0.000106435 | 0.354783 | pass | 0.35 | n/a |
| cs133.g_factor.6p_2p3_2.staerkind2023 | 1.33408749 | 5.20000e-7 | 1.33411 | 1.89448e-5 | 36.4323 | fail | 31.14 | n/a |
| cs133.g_factor.6s_2s1_2.staerkind2023 | 2.002540261 | 2.70000e-8 | 2.00232 | -0.000220957 | 8183.58 | fail | -8183.58 | n/a |
| cs133.g_factor.6s_2s1_2.steck | 2.002540261 | 2.70000e-8 | 2.00232 | -0.000220957 | 8183.58 | fail | -8183.58 | n/a |

## radiative_lifetime

N = 33, median r = 1.28029, within 1: 10 (30.3%), within 3: 26 (78.8%), within 10: 32 (97.0%).

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| lifetime | rel 0.00948361 | 0 | 0 | 18 | 14 | 1 | — |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| cs133.lifetime.5d_2d5_2.bouchiat1992_pucher | 1260 ns | 80.0000 | 1347.89 | 87.8881 | 1.09860 | pass | 0.99 | 1.62 |
| cs133.lifetime.5d_2d5_2.diberardino1998_pucher | 1281 ns | 9.00000 | 1347.89 | 66.8881 | 7.43201 | fail | 6.44 | 12.07 |
| cs133.lifetime.5d_2d5_2.hoeling1996_pucher | 1226 ns | 12.0000 | 1347.89 | 121.888 | 10.1573 | fail | 9.42 | 13.64 |
| cs133.lifetime.5d_2d5_2.marek1977_pucher | 890 ns | 90.0000 | 1347.89 | 457.888 | 5.08765 | fail | 4.99 | 5.55 |
| cs133.lifetime.5d_2d5_2.pucher2020 | 1353 ns | 5.00000 | 1347.89 | -5.11189 | 1.02238 | pass | -2.80 | 7.33 |
| cs133.lifetime.5d_2d5_2.sasso1992_pucher | 1250 ns | 115.000 | 1347.89 | 97.8881 | 0.851201 | pass | 0.77 | 1.21 |
| cs133.lifetime.6p_2p1_2.rafac1999 | 35.07 ns | 0.100000 | 34.8244 | -0.245620 | 2.45620 | pass | -1.76 | -1.92 |
| cs133.lifetime.6p_2p1_2.young1994 | 34.75 ns | 0.0700000 | 34.8244 | 0.0743803 | 1.06258 | pass | 2.06 | 1.83 |
| cs133.lifetime.6p_2p3_2.patterson2015 | 30.462 ns | 0.0460000 | 30.4272 | -0.0348056 | 0.756643 | pass | 0.26 | -0.28 |
| cs133.lifetime.6p_2p3_2.rafac1999 | 30.57 ns | 0.0700000 | 30.4272 | -0.142806 | 2.04008 | pass | -1.37 | -1.73 |
| cs133.lifetime.6p_2p3_2.rafac3648_patterson | 30.57 ns | 0.0700000 | 30.4272 | -0.142806 | 2.04008 | pass | -1.37 | -1.73 |
| cs133.lifetime.6p_2p3_2.rydberg1972 | 29.9 ns | 0.200000 | 30.4272 | 0.527194 | 2.63597 | pass | 2.87 | 2.74 |
| cs133.lifetime.6p_2p3_2.young1994 | 30.41 ns | 0.100000 | 30.4272 | 0.0171944 | 0.171944 | pass | 0.64 | 0.39 |
| cs133.lifetime.6p_2p3_2.young2174_patterson | 30.41 ns | 0.100000 | 30.4272 | 0.0171944 | 0.171944 | pass | 0.64 | 0.39 |
| cs133.lifetime.7p_2p1_2.campani1978_toh | 150 ns | 4.00000 | 164.336 | 14.3359 | 3.58396 | fail | 1.09 | 3.72 |
| cs133.lifetime.7p_2p1_2.deech1977_toh | 158 ns | 3.00000 | 164.336 | 6.33586 | 2.11195 | pass | -1.21 | 2.30 |
| cs133.lifetime.7p_2p1_2.gustavsson1977_toh | 165 ns | 6.00000 | 164.336 | -0.664142 | 0.110690 | pass | -1.77 | -0.02 |
| cs133.lifetime.7p_2p1_2.marek1976_toh | 158 ns | 5.00000 | 164.336 | 6.33586 | 1.26717 | pass | -0.73 | 1.38 |
| cs133.lifetime.7p_2p1_2.ortiz1981_toh | 155 ns | 4.00000 | 164.336 | 9.33586 | 2.33396 | pass | -0.16 | 2.47 |
| cs133.lifetime.7p_2p1_2.pace1975_toh | 158 ns | 5.00000 | 164.336 | 6.33586 | 1.26717 | pass | -0.73 | 1.38 |
| cs133.lifetime.7p_2p1_2.toh2019 | 165.21 ns | 0.190000 | 164.336 | -0.874142 | 4.60075 | fail | -57.06 | -1.70 |
| cs133.lifetime.7p_2p3_2.campani1978_toh | 130 ns | 4.00000 | 136.280 | 6.28029 | 1.57007 | pass | -0.06 | 1.77 |
| cs133.lifetime.7p_2p3_2.deech1977_toh | 135 ns | 3.00000 | 136.280 | 1.28029 | 0.426762 | pass | -1.74 | 0.69 |
| cs133.lifetime.7p_2p3_2.gustavsson1977_toh | 136 ns | 4.00000 | 136.280 | 0.280287 | 0.0700718 | pass | -1.56 | 0.27 |
| cs133.lifetime.7p_2p3_2.marek1976_toh | 134 ns | 3.00000 | 136.280 | 2.28029 | 0.760096 | pass | -1.41 | 1.03 |
| cs133.lifetime.7p_2p3_2.ortiz1981_toh | 133 ns | 2.00000 | 136.280 | 3.28029 | 1.64014 | pass | -1.61 | 2.04 |
| cs133.lifetime.7p_2p3_2.pace1975_toh | 136 ns | 4.00000 | 136.280 | 0.280287 | 0.0700718 | pass | -1.56 | 0.27 |
| cs133.lifetime.7p_2p3_2.rydberg1972_toh | 135 ns | 1.00000 | 136.280 | 1.28029 | 1.28029 | pass | -5.22 | 2.08 |
| cs133.lifetime.7p_2p3_2.schmieder1970_toh | 134.5 ns | 1.40000 | 136.280 | 1.78029 | 1.27163 | pass | -3.37 | 1.84 |
| cs133.lifetime.7p_2p3_2.svanberg1969_toh | 135 ns | 1.00000 | 136.280 | 1.28029 | 1.28029 | pass | -5.22 | 2.08 |
| cs133.lifetime.7p_2p3_2.toh2019 | 137.54 ns | 0.160000 | 136.280 | -1.25971 | 7.87321 | fail | -48.53 | -2.87 |
| cs133.lifetime.7s_2s1_2.bouchiat1984_toh | 48.5 ns | 0.500000 | 48.5215 | 0.0215114 | 0.0430228 | pass | -0.17 | -0.18 |
| cs133.lifetime.7s_2s1_2.toh2018 | 48.28 ns | 0.0700000 | 48.5215 | 0.241511 | 3.45016 | fail | 1.96 | 1.85 |

## reduced_e1

N = 2, median r = 0.928049, within 1: 1, within 3: 2, within 10: 2.

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| reduced_e1 | rel 0.000714070 | 0 | 0 | 2 | 0 | 0 | — |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| cs133.reduced_e1.6s_2s1_2-6p_2p1_2.patterson2015 | 4.501 a.u. | 0.00350000 | 4.50483 | 0.00382779 | 1.09366 | pass | -0.20 | 0.10 |
| cs133.reduced_e1.6s_2s1_2-6p_2p3_2.patterson2015 | 6.3349 a.u. | 0.00480000 | 6.33856 | 0.00365973 | 0.762443 | pass | -0.25 | 0.29 |

## ritz_coefficient

N = 6, median r = 0.00000, within 1: 5, within 3: 5, within 10: 5.

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| quantum_defect | rel 0.00000 | 5 | 0 | 0 | 0 | 1 | — |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| cs133.quantum_defect.nd5_2.d0.deiglmayr2016 | 2.4663144 dimensionless | 6.00000e-7 | 2.46631 | 0.00000 | 0.00000 | pass | n/a | n/a |
| cs133.quantum_defect.nd5_2.d2.deiglmayr2016 | 0.01381 dimensionless | 0.000150000 | 0.0138100 | 0.00000 | 0.00000 | pass | n/a | n/a |
| cs133.quantum_defect.nd5_2.d4.deiglmayr2016 | -0.392 dimensionless | 0.0120000 | 0.00000 | 0.392000 | 32.6667 | fail | n/a | n/a |
| cs133.quantum_defect.nf5_2.d0.allinson2025 | 0.033429 dimensionless | 3.00000e-6 | 0.0334154 | -1.36300e-5 | 4.54333 | info |  |  |
| cs133.quantum_defect.nf5_2.d0.shen2025 | 0.03341493 dimensionless | 1.80000e-7 | 0.0334154 | 4.40000e-7 | 2.44444 | info |  |  |
| cs133.quantum_defect.nf5_2.d2.allinson2025 | -0.2025 dimensionless | 0.00120000 | -0.201400 | 0.00110000 | 0.916667 | info |  |  |
| cs133.quantum_defect.nf5_2.d2.shen2025 | -0.20036 dimensionless | 0.000140000 | -0.201400 | -0.00104000 | 7.42857 | info |  |  |
| cs133.quantum_defect.nf7_2.d0.allinson2025 | 0.03357 dimensionless | 3.00000e-6 | 0.0335646 | -5.40000e-6 | 1.80000 | info |  |  |
| cs133.quantum_defect.nf7_2.d0.shen2025 | 0.03356289 dimensionless | 1.90000e-7 | 0.0335646 | 1.71000e-6 | 9.00000 | info |  |  |
| cs133.quantum_defect.nf7_2.d2.allinson2025 | -0.2016 dimensionless | 0.00110000 | -0.205200 | -0.00360000 | 3.27273 | info |  |  |
| cs133.quantum_defect.nf7_2.d2.shen2025 | -0.20289 dimensionless | 0.000140000 | -0.205200 | -0.00231000 | 16.5000 | info |  |  |
| cs133.quantum_defect.ns1_2.d0.deiglmayr2016 | 4.0493532 dimensionless | 4.00000e-7 | 4.04935 | 0.00000 | 0.00000 | pass | n/a | n/a |
| cs133.quantum_defect.ns1_2.d2.deiglmayr2016 | 0.2391 dimensionless | 0.000500000 | 0.239100 | 0.00000 | 0.00000 | pass | n/a | n/a |
| cs133.quantum_defect.ns1_2.d4.deiglmayr2016 | 0.06 dimensionless | 0.100000 | 0.0600000 | 0.00000 | 0.00000 | pass | n/a | n/a |

## scalar_polarizability

N = 7, median r = 1.62003, within 1: 1, within 3: 5, within 10: 5.

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| polarizability | rel 0.00282657 | 0 | 0 | 5 | 2 | 0 | — |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| cs133.polarizability.6p_2p1_2.gregoire2015 | 196.81 4 pi eps0 Angstrom^3 | 0.0900000 | 195.325 | -1.48509 | 16.5010 | fail | n/a | n/a |
| cs133.polarizability.6s_2s1_2.aminigould2003_gregoire | 59.42 4 pi eps0 Angstrom^3 | 0.0800000 | 59.2837 | -0.136338 | 1.70423 | pass | -1.56 | n/a |
| cs133.polarizability.6s_2s1_2.aminigould2003_steck | 0.09977 h Hz/(V/cm)^2 | 0.000140000 | 0.0995492 | -0.000220844 | 1.57745 | pass | -1.44 | n/a |
| cs133.polarizability.6s_2s1_2.au.gregoire2015 | 401.2 a0^3 | 0.700000 | 400.066 | -1.13402 | 1.62003 | pass | -1.51 | n/a |
| cs133.polarizability.6s_2s1_2.gregoire2015 | 59.39 4 pi eps0 Angstrom^3 | 0.0900000 | 59.2837 | -0.106338 | 1.18154 | pass | -1.05 | n/a |
| cs133.polarizability.7s_2s1_2.bennett1999_quirk | 6238 a0^3 | 6.00000 | 6291.47 | 53.4689 | 8.91149 | info | -0.35 | n/a |
| cs133.polarizability.7s_2s1_2.hoffnagle1981_quirk | 6673 a0^3 | 386.000 | 6291.47 | -381.531 | 0.988422 | pass | -1.13 | n/a |
| cs133.polarizability.7s_2s1_2.quirk2024 | 6207.9 a0^3 | 2.40000 | 6291.47 | 83.5689 | 34.8204 | fail | n/a | n/a |
| cs133.polarizability.7s_2s1_2.watts2769_quirk | 6111 a0^3 | 21.0000 | 6291.47 | 180.469 | 8.59376 | info | 5.95 | n/a |

## stark_polarizability

N = 0, median r = n/a, within 1: 0, within 3: 0, within 10: 0.

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| stark_polarizability | rel n/a | 0 | 0 | 0 | 0 | 0 | — |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| cs133.stark_polarizability.65s1_2.bai2020 | 301.25 MHz cm^2 V^-2 | 6.01000 | 350.244 | 48.9936 | 8.15201 | info | 8.87 | 8.06 |
| cs133.stark_polarizability.67s1_2.bai2020 | 373.72 MHz cm^2 V^-2 | 7.68000 | 434.595 | 60.8754 | 7.92648 | info | 8.33 | 8.29 |
| cs133.stark_polarizability.70s1_2.bai2020 | 457.57 MHz cm^2 V^-2 | 6.13000 | 593.458 | 135.888 | 22.1677 | info | 24.00 | 22.48 |
| cs133.stark_polarizability.73s1_2.bai2020 | 667.76 MHz cm^2 V^-2 | 5.74000 | 799.580 | 131.820 | 22.9651 | info | n/a | 22.74 |
| cs133.stark_polarizability.75s1_2.bai2020 | 727.32 MHz cm^2 V^-2 | 3.97000 | 968.676 | 241.356 | 60.7950 | info | n/a | n/a |

## tensor_polarizability

N = 1, median r = 2.75987, within 1: 0, within 3: 1, within 10: 1.

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| polarizability | rel 0.0156402 | 0 | 0 | 0 | 1 | 0 | — |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| cs133.polarizability.6p_2p3_2.tensor.tannerwieman1988 | -0.06529 h Hz/(V/cm)^2 | 0.000370000 | -0.0642688 | 0.00102115 | 2.75987 | pass | n/a | n/a |

## transition_frequency

N = 122, median r = 27.7836, within 1: 29 (23.8%), within 3: 35 (28.7%), within 10: 40 (32.8%).

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| transition_frequency | rel 6.28787e-10 | 90 | 32 | 0 | 0 | 0 | — |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| cs133.transition_frequency.45p3_2-49s1_2.sassmannshausen2013.via_deiglmayr2016 | 287476.992 MHz | 0.0100000 | 287477 | -0.0426101 | 4.26101 | fail | -4.29 | -4.29 |
| cs133.transition_frequency.59p3_2-66d5_2.sassmannshausen2013.via_deiglmayr2016 | 255306.92 MHz | 0.0100000 | 255307 | -0.0124454 | 1.24454 | pass | -1.19 | -1.18 |
| cs133.transition_frequency.59p3_2-68s1_2.sassmannshausen2013.via_deiglmayr2016 | 265898.688 MHz | 0.0100000 | 265899 | 0.0497689 | 4.97689 | fail | 4.97 | 4.98 |
| cs133.transition_frequency.67p3_2-81s1_2.sassmannshausen2013.via_deiglmayr2016 | 261818.142 MHz | 0.0100000 | 261818 | 0.0494769 | 4.94769 | fail | 4.95 | 4.95 |
| cs133.transition_frequency.6s1_2-27p1_2.deiglmayr2016 | 31206.1897698 cm^-1 | 2.17000e-6 | 31206.2 | -5.05413e-7 | 0.232909 | pass | -0.56 | -21287.89 |
| cs133.transition_frequency.6s1_2-27p3_2.deiglmayr2016 | 31206.7447505 cm^-1 | 2.17000e-6 | 31206.7 | -1.22975e-6 | 0.566707 | pass | -0.88 | -21288.21 |
| cs133.transition_frequency.6s1_2-30p1_2.deiglmayr2016 | 31249.111102 cm^-1 | 2.17000e-6 | 31249.1 | 1.07946e-6 | 0.497446 | pass | -0.01 | -21287.34 |
| cs133.transition_frequency.6s1_2-30p3_2.deiglmayr2016 | 31249.49775 cm^-1 | 2.17000e-6 | 31249.5 | -1.87005e-6 | 0.861775 | pass | -1.37 | -21288.70 |
| cs133.transition_frequency.6s1_2-33p1_2.deiglmayr2016 | 31279.5793802 cm^-1 | 2.17000e-6 | 31279.6 | 1.36521e-6 | 0.629127 | pass | 0.05 | -21287.28 |
| cs133.transition_frequency.6s1_2-33p3_2.deiglmayr2016 | 31279.8594324 cm^-1 | 2.17000e-6 | 31279.9 | 1.14298e-6 | 0.526717 | pass | -0.05 | -21287.38 |
| cs133.transition_frequency.6s1_2-36p1_2.deiglmayr2016 | 31301.9845798 cm^-1 | 2.17000e-6 | 31302.0 | -2.21880e-7 | 0.102249 | pass | -0.70 | -21288.03 |
| cs133.transition_frequency.6s1_2-36p3_2.deiglmayr2016 | 31302.1938823 cm^-1 | 2.17000e-6 | 31302.2 | -1.70058e-6 | 0.783679 | pass | -1.39 | -21288.71 |
| cs133.transition_frequency.6s1_2-39p1_2.deiglmayr2016 | 31318.9397918 cm^-1 | 2.17000e-6 | 31318.9 | -9.05322e-7 | 0.417199 | pass | -1.03 | -21288.36 |
| cs133.transition_frequency.6s1_2-39p3_2.deiglmayr2016 | 31319.1003008 cm^-1 | 2.17000e-6 | 31319.1 | -7.71641e-7 | 0.355595 | pass | -0.97 | -21288.30 |
| cs133.transition_frequency.6s1_2-42p1_2.deiglmayr2016 | 31332.0793048 cm^-1 | 2.17000e-6 | 31332.1 | 3.92316e-7 | 0.180791 | pass | -0.44 | -21287.77 |
| cs133.transition_frequency.6s1_2-42p3_2.deiglmayr2016 | 31332.2050829 cm^-1 | 2.17000e-6 | 31332.2 | -5.03020e-7 | 0.231806 | pass | -0.85 | -21288.18 |
| cs133.transition_frequency.6s1_2-45p1_2.deiglmayr2016 | 31342.4677584 cm^-1 | 2.17000e-6 | 31342.5 | -1.30341e-6 | 0.600650 | pass | -1.22 | -21288.55 |
| cs133.transition_frequency.6s1_2-45p3_2.deiglmayr2016 | 31342.5681411 cm^-1 | 2.17000e-6 | 31342.6 | 6.78298e-7 | 0.312579 | pass | -0.31 | -21287.64 |
| cs133.transition_frequency.6s1_2-47p1_2.deiglmayr2016 | 31348.2294489 cm^-1 | 2.17000e-6 | 31348.2 | -1.35465e-6 | 0.624260 | pass | -1.25 | -21288.58 |
| cs133.transition_frequency.6s1_2-47p3_2.deiglmayr2016 | 31348.3165898 cm^-1 | 2.17000e-6 | 31348.3 | 2.63469e-6 | 1.21414 | pass | 0.59 | -21286.74 |
| cs133.transition_frequency.6s1_2-50p3_2.deiglmayr2016 | 31355.5869323 cm^-1 | 2.17000e-6 | 31355.6 | 5.42015e-7 | 0.249777 | pass | -0.37 | -21287.70 |
| cs133.transition_frequency.6s1_2-54p3_2.deiglmayr2016 | 31363.3367992 cm^-1 | 2.17000e-6 | 31363.3 | -8.22420e-7 | 0.378995 | pass | -1.00 | -21288.33 |
| cs133.transition_frequency.6s1_2-56p1_2.deiglmayr2016 | 31366.5144268 cm^-1 | 2.17000e-6 | 31366.5 | 5.13697e-7 | 0.236727 | pass | -0.39 | -21287.72 |
| cs133.transition_frequency.6s1_2-56p3_2.deiglmayr2016 | 31366.5639566 cm^-1 | 2.17000e-6 | 31366.6 | 5.31774e-7 | 0.245057 | pass | -0.38 | -21287.71 |
| cs133.transition_frequency.6s1_2-59p1_2.deiglmayr2016 | 31370.7237488 cm^-1 | 2.17000e-6 | 31370.7 | -1.45066e-6 | 0.668508 | pass | -1.29 | -21288.62 |
| cs133.transition_frequency.6s1_2-59p3_2.deiglmayr2016 | 31370.7656641 cm^-1 | 2.17000e-6 | 31370.8 | -1.72240e-6 | 0.793732 | pass | -1.42 | -21288.75 |
| cs133.transition_frequency.6s1_2-62p1_2.deiglmayr2016 | 31374.3012688 cm^-1 | 2.17000e-6 | 31374.3 | 6.11453e-7 | 0.281776 | pass | -0.34 | -21287.67 |
| cs133.transition_frequency.6s1_2-62p3_2.deiglmayr2016 | 31374.3370559 cm^-1 | 2.17000e-6 | 31374.3 | -1.99968e-6 | 0.921510 | pass | -1.55 | -21288.87 |
| cs133.transition_frequency.6s1_2-64p1_2.deiglmayr2016 | 31376.3959535 cm^-1 | 2.17000e-6 | 31376.4 | 2.27777e-7 | 0.104967 | pass | -0.52 | -21287.85 |
| cs133.transition_frequency.6s1_2-64p3_2.deiglmayr2016 | 31376.4283018 cm^-1 | 2.17000e-6 | 31376.4 | -3.71274e-7 | 0.171094 | pass | -0.80 | -21288.12 |
| cs133.transition_frequency.6s1_2-66p1_2.deiglmayr2016 | 31378.2924948 cm^-1 | 2.17000e-6 | 31378.3 | 1.87811e-6 | 0.865489 | pass | 0.24 | -21287.09 |
| cs133.transition_frequency.6s1_2-66p3_2.deiglmayr2016 | 31378.3218357 cm^-1 | 2.17000e-6 | 31378.3 | -1.73593e-6 | 0.799968 | pass | -1.43 | -21288.75 |
| cs133.transition_frequency.6s1_2-70p1_2.deiglmayr2016 | 31381.584461 cm^-1 | 2.17000e-6 | 31381.6 | 3.70238e-6 | 1.70617 | pass | 1.08 | -21286.25 |
| cs133.transition_frequency.6s1_2-70p3_2.deiglmayr2016 | 31381.6088174 cm^-1 | 2.17000e-6 | 31381.6 | -2.37561e-6 | 1.09475 | pass | -1.72 | -21289.05 |
| cs133.transition_frequency.6s1_2-74p1_2.deiglmayr2016 | 31384.3314669 cm^-1 | 2.17000e-6 | 31384.3 | 1.22638e-6 | 0.565152 | pass | -0.06 | -21287.39 |
| cs133.transition_frequency.6s1_2-74p3_2.deiglmayr2016 | 31384.3519001 cm^-1 | 2.17000e-6 | 31384.4 | 5.50335e-7 | 0.253611 | pass | -0.37 | -21287.70 |
| cs133.transition_frequency.6s1_2f3-21d3_2.shen2024 | 931960462840.3 kHz | 23.2000 | 9.31960e11 | -4291.15 | 184.964 | fail |  |  |
| cs133.transition_frequency.6s1_2f3-21d5_2.shen2024 | 931969904159.4 kHz | 17.1000 | 9.31970e11 | -3844.64 | 224.833 | fail |  |  |
| cs133.transition_frequency.6s1_2f3-23d3_2.shen2024 | 933737818429.9 kHz | 16.8000 | 9.33738e11 | -2279.89 | 135.708 | fail |  |  |
| cs133.transition_frequency.6s1_2f3-23d5_2.shen2024 | 933744762535.1 kHz | 17.0000 | 9.33745e11 | -2207.58 | 129.858 | fail |  |  |
| cs133.transition_frequency.6s1_2f3-23s1_2.shen2024 | 932386112252.8 kHz | 19.3000 | 9.32386e11 | 3938.00 | 204.041 | fail |  |  |
| cs133.transition_frequency.6s1_2f3-25d3_2.shen2024 | 935063105302.8 kHz | 17.6000 | 9.35063e11 | -1328.29 | 75.4711 | fail |  |  |
| cs133.transition_frequency.6s1_2f3-25d5_2.shen2024 | 935068360508 kHz | 16.8000 | 9.35068e11 | -1392.76 | 82.9026 | fail |  |  |
| cs133.transition_frequency.6s1_2f3-25s1_2.shen2024 | 934051877594.8 kHz | 17.0000 | 9.34052e11 | 2870.83 | 168.873 | fail |  |  |
| cs133.transition_frequency.6s1_2f3-28d3_2.shen2024 | 936497778401 kHz | 18.5000 | 9.36498e11 | -696.053 | 37.6245 | fail |  |  |
| cs133.transition_frequency.6s1_2f3-28d5_2.shen2024 | 936501390829.7 kHz | 19.7000 | 9.36501e11 | -674.977 | 34.2628 | fail |  |  |
| cs133.transition_frequency.6s1_2f3-28f5_2.shen2025 | 937336050416.9 kHz | 35.2000 | 9.37341e11 | 5.17057e6 | 146891 | fail |  |  |
| cs133.transition_frequency.6s1_2f3-28f7_2.shen2025 | 937336006858.3 kHz | 23.3000 | 9.37341e11 | 5.17070e6 | 221918 | fail |  |  |
| cs133.transition_frequency.6s1_2f3-28s1_2.shen2024 | 935812114821.2 kHz | 17.2000 | 9.35812e11 | 1820.15 | 105.822 | fail |  |  |
| cs133.transition_frequency.6s1_2f3-30d3_2.shen2024 | 937204951761.9 kHz | 18.3000 | 9.37205e11 | -499.739 | 27.3082 | fail |  |  |
| cs133.transition_frequency.6s1_2f3-30d5_2.shen2024 | 937207833091.9 kHz | 16.3000 | 9.37208e11 | -599.952 | 36.8069 | fail |  |  |
| cs133.transition_frequency.6s1_2f3-30f5_2.shen2025 | 937878749474.3 kHz | 33.1000 | 9.37884e11 | 5.17056e6 | 156210 | fail |  |  |
| cs133.transition_frequency.6s1_2f3-30f7_2.shen2025 | 937878713869 kHz | 23.4000 | 9.37884e11 | 5.17072e6 | 220971 | fail |  |  |
| cs133.transition_frequency.6s1_2f3-30s1_2.shen2024 | 936662113134.8 kHz | 28.1000 | 9.36662e11 | 1485.71 | 52.8723 | fail |  |  |
| cs133.transition_frequency.6s1_2f3-32f5_2.shen2025 | 938322812859.1 kHz | 32.0000 | 9.38328e11 | 5.17036e6 | 161574 | fail |  |  |
| cs133.transition_frequency.6s1_2f3-32f7_2.shen2025 | 938322783490.2 kHz | 21.6000 | 9.38328e11 | 5.17042e6 | 239371 | fail |  |  |
| cs133.transition_frequency.6s1_2f3-35d3_2.shen2024 | 938437453971.2 kHz | 19.0000 | 9.38437e11 | -382.465 | 20.1297 | fail |  |  |
| cs133.transition_frequency.6s1_2f3-35d5_2.shen2024 | 938439200875.3 kHz | 17.4000 | 9.38439e11 | -590.510 | 33.9374 | fail |  |  |
| cs133.transition_frequency.6s1_2f3-35f5_2.shen2025 | 938851532073.1 kHz | 35.1000 | 9.38857e11 | 5.17048e6 | 147307 | fail |  |  |
| cs133.transition_frequency.6s1_2f3-35f7_2.shen2025 | 938851509582.6 kHz | 23.0000 | 9.38857e11 | 5.17049e6 | 224804 | fail |  |  |
| cs133.transition_frequency.6s1_2f3-35s1_2.shen2024 | 938113065775.6 kHz | 17.0000 | 9.38113e11 | 689.052 | 40.5324 | fail |  |  |
| cs133.transition_frequency.6s1_2f3-38f5_2.shen2025 | 939259946508.2 kHz | 32.0000 | 9.39265e11 | 5.17040e6 | 161575 | fail |  |  |
| cs133.transition_frequency.6s1_2f3-38f7_2.shen2025 | 939259928990.1 kHz | 23.2000 | 9.39265e11 | 5.17030e6 | 222858 | fail |  |  |
| cs133.transition_frequency.6s1_2f3-40d3_2.shen2024 | 939211012223.6 kHz | 19.8000 | 9.39211e11 | -524.632 | 26.4966 | fail |  |  |
| cs133.transition_frequency.6s1_2f3-40d5_2.shen2024 | 939212149979.8 kHz | 16.8000 | 9.39212e11 | -708.530 | 42.1744 | fail |  |  |
| cs133.transition_frequency.6s1_2f3-40f5_2.shen2025 | 939482647095.1 kHz | 32.2000 | 9.39488e11 | 5.17023e6 | 160566 | fail |  |  |
| cs133.transition_frequency.6s1_2f3-40f7_2.shen2025 | 939482631848.9 kHz | 22.4000 | 9.39488e11 | 5.17034e6 | 230819 | fail |  |  |
| cs133.transition_frequency.6s1_2f3-40s1_2.shen2024 | 939001938005.6 kHz | 16.7000 | 9.39002e11 | 317.042 | 18.9846 | fail |  |  |
| cs133.transition_frequency.6s1_2f3-43f5_2.shen2025 | 939760209691.2 kHz | 32.9000 | 9.39765e11 | 5.17017e6 | 157148 | fail |  |  |
| cs133.transition_frequency.6s1_2f3-43f7_2.shen2025 | 939760197476.4 kHz | 28.8000 | 9.39765e11 | 5.17018e6 | 179520 | fail |  |  |
| cs133.transition_frequency.6s1_2f3-45d3_2.shen2024 | 939728130311.4 kHz | 16.4000 | 9.39728e11 | -455.724 | 27.7880 | fail |  |  |
| cs133.transition_frequency.6s1_2f3-45d5_2.shen2024 | 939728912110 kHz | 16.1000 | 9.39729e11 | -521.555 | 32.3947 | fail |  |  |
| cs133.transition_frequency.6s1_2f3-45f5_2.shen2025 | 939915201670.7 kHz | 33.8000 | 9.39920e11 | 5.17021e6 | 152965 | fail |  |  |
| cs133.transition_frequency.6s1_2f3-45f7_2.shen2025 | 939915190973.8 kHz | 27.3000 | 9.39920e11 | 5.17024e6 | 189386 | fail |  |  |
| cs133.transition_frequency.6s1_2f3-45s1_2.shen2024 | 939585586643.1 kHz | 16.9000 | 9.39586e11 | 47.2681 | 2.79693 | pass |  |  |
| cs133.transition_frequency.6s1_2f3-48f5_2.shen2025 | 940112354580.7 kHz | 32.9000 | 9.40118e11 | 5.17033e6 | 157153 | fail |  |  |
| cs133.transition_frequency.6s1_2f3-48f7_2.shen2025 | 940112345863.2 kHz | 23.8000 | 9.40118e11 | 5.17025e6 | 217237 | fail |  |  |
| cs133.transition_frequency.6s1_2f3-50d3_2.shen2024 | 940090796847.7 kHz | 17.1000 | 9.40091e11 | -401.517 | 23.4805 | fail |  |  |
| cs133.transition_frequency.6s1_2f3-50d5_2.shen2024 | 940091356980.5 kHz | 16.1000 | 9.40091e11 | -439.456 | 27.2954 | fail |  |  |
| cs133.transition_frequency.6s1_2f3-50f5_2.shen2025 | 940224528606.5 kHz | 32.1000 | 9.40230e11 | 5.17036e6 | 161070 | fail |  |  |
| cs133.transition_frequency.6s1_2f3-50f7_2.shen2025 | 940224521028.7 kHz | 24.7000 | 9.40230e11 | 5.17014e6 | 209318 | fail |  |  |
| cs133.transition_frequency.6s1_2f3-50s1_2.shen2024 | 939989298297.8 kHz | 16.2000 | 9.39989e11 | -93.7101 | 5.78457 | fail |  |  |
| cs133.transition_frequency.6s1_2f3-53f5_2.shen2025 | 940369567207.8 kHz | 34.0000 | 9.40375e11 | 5.17027e6 | 152067 | fail |  |  |
| cs133.transition_frequency.6s1_2f3-53f7_2.shen2025 | 940369560752.2 kHz | 29.1000 | 9.40375e11 | 5.17018e6 | 177669 | fail |  |  |
| cs133.transition_frequency.6s1_2f3-55d3_2.shen2024 | 940354913714.3 kHz | 16.3000 | 9.40355e11 | -452.799 | 27.7791 | fail |  |  |
| cs133.transition_frequency.6s1_2f3-55d5_2.shen2024 | 940355328595.1 kHz | 16.2000 | 9.40355e11 | -420.086 | 25.9312 | fail |  |  |
| cs133.transition_frequency.6s1_2f3-55f5_2.shen2025 | 940453349894.7 kHz | 35.1000 | 9.40459e11 | 5.17020e6 | 147299 | fail |  |  |
| cs133.transition_frequency.6s1_2f3-55f7_2.shen2025 | 940453344017.7 kHz | 21.6000 | 9.40459e11 | 5.17022e6 | 239362 | fail |  |  |
| cs133.transition_frequency.6s1_2f3-55s1_2.shen2024 | 940280098714.1 kHz | 16.2000 | 9.40280e11 | -251.725 | 15.5386 | fail |  |  |
| cs133.transition_frequency.6s1_2f3-58f5_2.shen2025 | 940563139277.9 kHz | 32.8000 | 9.40568e11 | 5.17028e6 | 157630 | fail |  |  |
| cs133.transition_frequency.6s1_2f3-58f7_2.shen2025 | 940563134272.9 kHz | 22.1000 | 9.40568e11 | 5.17028e6 | 233949 | fail |  |  |
| cs133.transition_frequency.6s1_2f3-60d3_2.shen2024 | 940553202814.9 kHz | 16.5000 | 9.40553e11 | -439.609 | 26.6430 | fail |  |  |
| cs133.transition_frequency.6s1_2f3-60d5_2.shen2024 | 940553518755.5 kHz | 16.4000 | 9.40554e11 | -510.803 | 31.1465 | fail |  |  |
| cs133.transition_frequency.6s1_2f3-60f5_2.shen2025 | 940627358173.1 kHz | 34.8000 | 9.40633e11 | 5.17031e6 | 148572 | fail |  |  |
| cs133.transition_frequency.6s1_2f3-60f7_2.shen2025 | 940627353554.7 kHz | 23.0000 | 9.40633e11 | 5.17040e6 | 224800 | fail |  |  |
| cs133.transition_frequency.6s1_2f3-60s1_2.shen2024 | 940496480189.1 kHz | 16.2000 | 9.40496e11 | -280.267 | 17.3005 | fail |  |  |
| cs133.transition_frequency.6s1_2f3-64f5_2.shen2025 | 940738197442.9 kHz | 33.0000 | 9.40743e11 | 5.17039e6 | 156679 | fail |  |  |
| cs133.transition_frequency.6s1_2f3-64f7_2.shen2025 | 940738193903.3 kHz | 27.2000 | 9.40743e11 | 5.17020e6 | 190081 | fail |  |  |
| cs133.transition_frequency.6s1_2f3-65d3_2.shen2024 | 940705852154.6 kHz | 17.0000 | 9.40706e11 | -493.877 | 29.0516 | fail |  |  |
| cs133.transition_frequency.6s1_2f3-65d5_2.shen2024 | 940706098240.3 kHz | 16.9000 | 9.40706e11 | -580.395 | 34.3429 | fail |  |  |
| cs133.transition_frequency.6s1_2f3-65s1_2.shen2024 | 940661828075.4 kHz | 16.2000 | 9.40662e11 | -401.848 | 24.8054 | fail |  |  |
| cs133.transition_frequency.6s1_2f3-68f5_2.shen2025 | 940830049498.7 kHz | 34.9000 | 9.40835e11 | 5.17031e6 | 148146 | fail |  |  |
| cs133.transition_frequency.6s1_2f3-68f7_2.shen2025 | 940830046480.2 kHz | 34.7000 | 9.40835e11 | 5.17022e6 | 148998 | fail |  |  |
| cs133.transition_frequency.6s1_2f3-70d3_2.shen2024 | 940825864543.3 kHz | 18.2000 | 9.40826e11 | -446.824 | 24.5508 | fail |  |  |
| cs133.transition_frequency.6s1_2f3-70d5_2.shen2024 | 940826059993.4 kHz | 18.0000 | 9.40826e11 | -591.145 | 32.8414 | fail |  |  |
| cs133.transition_frequency.6s1_2f3-70s1_2.shen2024 | 940791014390.2 kHz | 16.1000 | 9.40791e11 | -378.147 | 23.4874 | fail |  |  |
| cs133.transition_frequency.6s1_2f3-75d3_2.shen2024 | 940921921920.8 kHz | 21.1000 | 9.40922e11 | -549.462 | 26.0409 | fail |  |  |
| cs133.transition_frequency.6s1_2f3-75d5_2.shen2024 | 940922079455.2 kHz | 21.0000 | 9.40922e11 | -447.159 | 21.2933 | fail |  |  |
| cs133.transition_frequency.6s1_2f3-75s1_2.shen2024 | 940893863785.4 kHz | 16.1000 | 9.40894e11 | -413.550 | 25.6863 | fail |  |  |
| cs133.transition_frequency.6s1_2f3-80d3_2.shen2024 | 940999999914.6 kHz | 26.8000 | 9.41000e11 | -628.768 | 23.4615 | fail |  |  |
| cs133.transition_frequency.6s1_2f3-80d5_2.shen2024 | 941000129023.3 kHz | 26.5000 | 9.41000e11 | -673.489 | 25.4147 | fail |  |  |
| cs133.transition_frequency.6s1_2f3-80s1_2.shen2024 | 940977077468.5 kHz | 16.2000 | 9.40977e11 | -457.720 | 28.2543 | fail |  |  |
| cs133.transition_frequency.6s1_2f3-85s1_2.shen2024 | 941045353362.2 kHz | 16.2000 | 9.41045e11 | -479.869 | 29.6216 | fail |  |  |
| cs133.transition_frequency.6s1_2f3-90d3_2.shen2024 | 941117936446 kHz | 52.0000 | 9.41118e11 | -654.126 | 12.5793 | fail |  |  |
| cs133.transition_frequency.6s1_2f3-90d5_2.shen2024 | 941118026228.4 kHz | 51.7000 | 9.41118e11 | -745.386 | 14.4175 | fail |  |  |
| cs133.transition_frequency.6s1_2f3-90s1_2.shen2024 | 941102064029.3 kHz | 16.3000 | 9.41102e11 | -460.704 | 28.2640 | fail |  |  |
| cs133.transition_frequency.6s_2s1_2-6p_2p1_2.udem1999 | 335.116048807 THz | 4.10000e-8 | 335.116 | -5.89000e-8 | 1.43659 | pass | -1.79 | -1.44 |
| cs133.transition_frequency.6s_f3-6p1_2_f3.gerginov2006 | 335120562759.7 kHz | 4.90000 | 3.35121e11 | -2700.08 | 551.036 | fail |  |  |
| cs133.transition_frequency.6s_f3-6p1_2_f4.gerginov2006 | 335121730483.2 kHz | 5.30000 | 3.35122e11 | 2098.82 | 396.004 | fail |  |  |
| cs133.transition_frequency.6s_f4-6p1_2_f3.gerginov2006 | 335111370130.2 kHz | 4.60000 | 3.35111e11 | -2702.35 | 587.467 | fail |  |  |
| cs133.transition_frequency.6s_f4-6p1_2_f4.gerginov2006 | 335112537853.9 kHz | 4.00000 | 3.35113e11 | 2096.35 | 524.087 | fail |  |  |
| cs133.transition_frequency.72p3_2-90s1_2.sassmannshausen2013.via_deiglmayr2016 | 257008.756 MHz | 0.0100000 | 257009 | 0.0409846 | 4.09846 | fail | 4.10 | 4.10 |

## tuneout_wavelength

N = 1, median r = 10.6638, within 1: 0, within 3: 0, within 10: 0.

| Quantity | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| tuneout_wavelength | rel 4.94171e-6 | 0 | 1 | 0 | 0 | 0 | — |

| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| cs133.tuneout_wavelength.6s_2s1_2.ratkata2021 | 880.2179 nm | 0.000407900 | 880.214 | -0.00434978 | 10.6638 | fail |  |  |

## Coverage

| Quantity | Measured or derived | Mapped | Skipped | Not available | Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| g_factor | 6 | 5 | 0 |  | rel 7.97862e-5 | 0 | 3 | 2 | 0 | 0 | — |
| hyperfine_constant | 169 | 125 | 0 | 44 rows | rel 0.162967 | 0 | 0 | 14 | 5 | 24 | — |
| hyperfine_splitting | 3 | 3 | 0 |  | rel 0.00414014 | 0 | 0 | 3 | 0 | 0 | — |
| ionization_energy | 24 | 1 | 0 |  | rel n/a | 0 | 0 | 0 | 0 | 0 | — |
| lifetime | 64 | 51 | 0 |  | rel 0.00948361 | 0 | 0 | 18 | 14 | 1 | — |
| polarizability | 34 | 10 | 0 |  | rel 0.00518619 | 0 | 0 | 5 | 3 | 0 | — |
| quantum_defect | 84 | 18 | 0 |  | rel 0.00000 | 5 | 0 | 0 | 0 | 1 | — |
| reduced_e1 | 27 | 2 | 0 |  | rel 0.000714070 | 0 | 0 | 2 | 0 | 0 | — |
| stark_polarizability | 13 | 5 | 0 |  | rel n/a | 0 | 0 | 0 | 0 | 0 | — |
| transition_frequency | 191 | 124 | 0 |  | rel 6.28787e-10 | 90 | 32 | 0 | 0 | 0 | — |
| tuneout_wavelength | 3 | 1 | 0 | 2 rows | rel 4.94171e-6 | 0 | 1 | 0 | 0 | 0 | — |

Unmapped quantities: 17. Unmapped measured rows: 252.

## Skip reasons


## Why references are unavailable

- `cs133.hyperfine_constant.10p_2p3_2.b.rydberg1972`. The electric-quadrupole operator for B is unavailable
- `cs133.hyperfine_constant.5d_2d3_2.b.fredriksson1980`. The electric-quadrupole operator for B is unavailable
- `cs133.hyperfine_constant.5d_2d3_2.b.yei1998`. The electric-quadrupole operator for B is unavailable
- `cs133.hyperfine_constant.5d_2d5_2.b.fredriksson1980`. The electric-quadrupole operator for B is unavailable
- `cs133.hyperfine_constant.5d_2d5_2.b.yei1998`. The electric-quadrupole operator for B is unavailable
- `cs133.hyperfine_constant.6d_2d3_2.b.chen2018`. The electric-quadrupole operator for B is unavailable
- `cs133.hyperfine_constant.6d_2d3_2.b.cheng2017`. The electric-quadrupole operator for B is unavailable
- `cs133.hyperfine_constant.6d_2d3_2.b.kortyna2006`. The electric-quadrupole operator for B is unavailable
- `cs133.hyperfine_constant.6d_2d3_2.b.ohtsuka2005`. The electric-quadrupole operator for B is unavailable
- `cs133.hyperfine_constant.6d_2d3_2.c.chen2018`. The magnetic-octupole operator for C is unavailable
- `cs133.hyperfine_constant.6d_2d5_2.b.aao2022_rec`. The electric-quadrupole operator for B is unavailable
- `cs133.hyperfine_constant.6d_2d5_2.b.georgiades1994`. The electric-quadrupole operator for B is unavailable
- `cs133.hyperfine_constant.6d_2d5_2.b.herd2021`. The electric-quadrupole operator for B is unavailable
- `cs133.hyperfine_constant.6d_2d5_2.b.kortyna2006`. The electric-quadrupole operator for B is unavailable
- `cs133.hyperfine_constant.6d_2d5_2.b.ohtsuka2005`. The electric-quadrupole operator for B is unavailable
- `cs133.hyperfine_constant.6d_2d5_2.b.wang2020a`. The electric-quadrupole operator for B is unavailable
- `cs133.hyperfine_constant.6p_2p3_2.b.aao2022_wawee`. The electric-quadrupole operator for B is unavailable
- `cs133.hyperfine_constant.6p_2p3_2.b.das2005`. The electric-quadrupole operator for B is unavailable
- `cs133.hyperfine_constant.6p_2p3_2.b.gerginov2003`. The electric-quadrupole operator for B is unavailable
- `cs133.hyperfine_constant.6p_2p3_2.b.tanner1988`. The electric-quadrupole operator for B is unavailable
- `cs133.hyperfine_constant.6p_2p3_2.b.thibault1981`. The electric-quadrupole operator for B is unavailable
- `cs133.hyperfine_constant.6p_2p3_2.c.das2005`. The magnetic-octupole operator for C is unavailable
- `cs133.hyperfine_constant.6p_2p3_2.c.gerginov2003`. The magnetic-octupole operator for C is unavailable
- `cs133.hyperfine_constant.7d_2d3_2.b.aao2022_wa`. The electric-quadrupole operator for B is unavailable
- `cs133.hyperfine_constant.7d_2d3_2.b.jin2013`. The electric-quadrupole operator for B is unavailable
- `cs133.hyperfine_constant.7d_2d3_2.b.kirankumar2013`. The electric-quadrupole operator for B is unavailable
- `cs133.hyperfine_constant.7d_2d3_2.b.kortyna2008`. The electric-quadrupole operator for B is unavailable
- `cs133.hyperfine_constant.7d_2d3_2.b.lee2011`. The electric-quadrupole operator for B is unavailable
- `cs133.hyperfine_constant.7d_2d3_2.b.stalnaker2010`. The electric-quadrupole operator for B is unavailable
- `cs133.hyperfine_constant.7d_2d3_2.b.wang2021`. The electric-quadrupole operator for B is unavailable
- `cs133.hyperfine_constant.7d_2d5_2.b.lee2011`. The electric-quadrupole operator for B is unavailable
- `cs133.hyperfine_constant.7d_2d5_2.b.stalnaker2010`. The electric-quadrupole operator for B is unavailable
- `cs133.hyperfine_constant.7d_2d5_2.b.wang2020b`. The electric-quadrupole operator for B is unavailable
- `cs133.hyperfine_constant.7d_2d5_2.b.wang2021`. The electric-quadrupole operator for B is unavailable
- `cs133.hyperfine_constant.7p_2p3_2.b.aao2022_wa`. The electric-quadrupole operator for B is unavailable
- `cs133.hyperfine_constant.7p_2p3_2.b.aiv1977`. The electric-quadrupole operator for B is unavailable
- `cs133.hyperfine_constant.7p_2p3_2.b.williams2018`. The electric-quadrupole operator for B is unavailable
- `cs133.hyperfine_constant.8p_2p3_2.b.aao2022_rec_wa`. The electric-quadrupole operator for B is unavailable
- `cs133.hyperfine_constant.8p_2p3_2.b.barbey1962`. The electric-quadrupole operator for B is unavailable
- `cs133.hyperfine_constant.8p_2p3_2.b.bayram2014`. The electric-quadrupole operator for B is unavailable
- `cs133.hyperfine_constant.8p_2p3_2.b.bucka1962`. The electric-quadrupole operator for B is unavailable
- `cs133.hyperfine_constant.8p_2p3_2.b.faist1964`. The electric-quadrupole operator for B is unavailable
- `cs133.hyperfine_constant.9p_2p3_2.b.rydberg1972`. The electric-quadrupole operator for B is unavailable
- `cs133.hyperfine_constant.ns1_2.reduced_a.sassmannshausen2013.via_shen2024`. scaled or effective hyperfine constant
- `cs133.tuneout_wavelength.6s_2s1_2.par.ratkata2021`. This polarization-specific value precedes the tensor and applied-field corrections. tuneout gives a scalar zero
- `cs133.tuneout_wavelength.6s_2s1_2.perp.ratkata2021`. This polarization-specific value precedes the tensor and applied-field corrections. tuneout gives a scalar zero
- `other:fine_structure_expansion`. No fit of the pair of fine-structure Rydberg ladders to the source's interval expansion
- `other:pair_resonance_detuning`. No photoassociation detuning for an optical macrodimer transition
- `other:photoionization_rate`. lifetime prints BBR photoionization, no trap-laser photoionization rate
- `other:rydberg_collision_cross_section`. No Rydberg collisional cross section output

## No answer reasons

- `cs133.hyperfine_constant.10d_2d3_2.a.aao2022_wa`. Error: 10D3/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 0.04322 Ha, probability 1.052e-1)
- `cs133.hyperfine_constant.10d_2d3_2.a.deech1977`. Error: 10D3/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 0.04322 Ha, probability 1.052e-1)
- `cs133.hyperfine_constant.10d_2d3_2.a.otto2002`. Error: 10D3/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 0.04322 Ha, probability 1.052e-1)
- `cs133.hyperfine_constant.10d_2d3_2.a.sagle1991`. Error: 10D3/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 0.04322 Ha, probability 1.052e-1)
- `cs133.hyperfine_constant.10d_2d3_2.a.svanberg1975`. Error: 10D3/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 0.04322 Ha, probability 1.052e-1)
- `cs133.hyperfine_constant.10d_2d5_2.a.auzinsh2007`. Error: 10D5/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 0.04335 Ha, probability 1.054e-1)
- `cs133.hyperfine_constant.10p_2p1_2.a.farley1977`. Error: 10P1/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 0.01581 Ha, probability 4.971e-2)
- `cs133.hyperfine_constant.10p_2p3_2.a.rydberg1972`. Error: 10P3/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 0.01656 Ha, probability 5.134e-2)
- `cs133.hyperfine_constant.10s_2s1_2.a.tsekeris1974`. Error: 10S1/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 0.00666 Ha, probability 3.575e-2)
- `cs133.hyperfine_constant.11d_2d3_2.a.deech1977`. Error: 11D3/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 0.09002 Ha, probability 3.025e-2)
- `cs133.hyperfine_constant.11d_2d3_2.a.otto2002`. Error: 11D3/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 0.09002 Ha, probability 3.025e-2)
- `cs133.hyperfine_constant.11d_2d3_2.a.quirk2022`. Error: 11D3/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 0.09002 Ha, probability 3.025e-2)
- `cs133.hyperfine_constant.11d_2d3_2.a.svanberg1974`. Error: 11D3/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 0.09002 Ha, probability 3.025e-2)
- `cs133.hyperfine_constant.11d_2d5_2.a.aao2022_wa`. Error: 11D5/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 0.09063 Ha, probability 2.987e-2)
- `cs133.hyperfine_constant.11d_2d5_2.a.quirk2022`. Error: 11D5/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 0.09063 Ha, probability 2.987e-2)
- `cs133.hyperfine_constant.11d_2d5_2.a.svanberg1974`. Error: 11D5/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 0.09063 Ha, probability 2.987e-2)
- `cs133.hyperfine_constant.11p_2p3_2.a.belin1974`. Error: 11P3/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 0.04605 Ha, probability 1.125e-1)
- `cs133.hyperfine_constant.11s_2s1_2.a.aao2022_wawee`. Error: 11S1/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 0.03540 Ha, probability 1.100e-1)
- `cs133.hyperfine_constant.11s_2s1_2.a.he2012`. Error: 11S1/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 0.03540 Ha, probability 1.100e-1)
- `cs133.hyperfine_constant.11s_2s1_2.a.otto2002`. Error: 11S1/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 0.03540 Ha, probability 1.100e-1)
- `cs133.hyperfine_constant.11s_2s1_2.a.tsekeris1974`. Error: 11S1/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 0.03540 Ha, probability 1.100e-1)
- `cs133.hyperfine_constant.12d_2d3_2.a.deech1977`. Error: 12D3/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 0.28284 Ha, probability 4.309e-3)
- `cs133.hyperfine_constant.12d_2d3_2.a.svanberg1974`. Error: 12D3/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 0.28284 Ha, probability 4.309e-3)
- `cs133.hyperfine_constant.12d_2d5_2.a.svanberg1974`. Error: 12D5/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 0.28588 Ha, probability 4.259e-3)
- `cs133.hyperfine_constant.12p_2p3_2.a.belin1976a`. Error: 12P3/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 0.12099 Ha, probability 1.778e-2)
- `cs133.hyperfine_constant.12s_2s1_2.a.otto2002`. Error: 12S1/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 0.07815 Ha, probability 4.406e-2)
- `cs133.hyperfine_constant.12s_2s1_2.a.quirk2022`. Error: 12S1/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 0.07815 Ha, probability 4.406e-2)
- `cs133.hyperfine_constant.12s_2s1_2.a.tsekeris1975b`. Error: 12S1/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 0.07815 Ha, probability 4.406e-2)
- `cs133.hyperfine_constant.7d_2d3_2.a.aao2022_wa`. Error: 7D3/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy -0.02121 Ha, probability 5.273e-3)
- `cs133.hyperfine_constant.7d_2d3_2.a.jin2013`. Error: 7D3/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy -0.02121 Ha, probability 5.273e-3)
- `cs133.hyperfine_constant.7d_2d3_2.a.kirankumar2013`. Error: 7D3/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy -0.02121 Ha, probability 5.273e-3)
- `cs133.hyperfine_constant.7d_2d3_2.a.kortyna2008`. Error: 7D3/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy -0.02121 Ha, probability 5.273e-3)
- `cs133.hyperfine_constant.7d_2d3_2.a.lee2011`. Error: 7D3/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy -0.02121 Ha, probability 5.273e-3)
- `cs133.hyperfine_constant.7d_2d3_2.a.stalnaker2010`. Error: 7D3/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy -0.02121 Ha, probability 5.273e-3)
- `cs133.hyperfine_constant.7d_2d3_2.a.wang2021`. Error: 7D3/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy -0.02121 Ha, probability 5.273e-3)
- `cs133.hyperfine_constant.7d_2d5_2.a.auzinsh2007`. Error: 7D5/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy -0.02120 Ha, probability 5.290e-3)
- `cs133.hyperfine_constant.7d_2d5_2.a.lee2011`. Error: 7D5/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy -0.02120 Ha, probability 5.290e-3)
- `cs133.hyperfine_constant.7d_2d5_2.a.stalnaker2010`. Error: 7D5/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy -0.02120 Ha, probability 5.290e-3)
- `cs133.hyperfine_constant.7d_2d5_2.a.wang2020b`. Error: 7D5/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy -0.02120 Ha, probability 5.290e-3)
- `cs133.hyperfine_constant.7d_2d5_2.a.wang2021`. Error: 7D5/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy -0.02120 Ha, probability 5.290e-3)
- `cs133.hyperfine_constant.8d_2d3_2.a.aiv1977`. Error: 8D3/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy -0.00537 Ha, probability 1.943e-2)
- `cs133.hyperfine_constant.8d_2d3_2.a.deech1977`. Error: 8D3/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy -0.00537 Ha, probability 1.943e-2)
- `cs133.hyperfine_constant.8d_2d3_2.a.sagle1991`. Error: 8D3/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy -0.00537 Ha, probability 1.943e-2)
- `cs133.hyperfine_constant.8d_2d3_2.a.vanwijngaarden1991b`. Error: 8D3/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy -0.00537 Ha, probability 1.943e-2)
- `cs133.hyperfine_constant.8d_2d5_2.a.aiv1977`. Error: 8D5/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy -0.00532 Ha, probability 1.949e-2)
- `cs133.hyperfine_constant.8p_2p1_2.a.aao2022_wa`. Error: 8P1/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy -0.02404 Ha, probability 4.594e-3)
- `cs133.hyperfine_constant.8p_2p1_2.a.cataliotti1996`. Error: 8P1/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy -0.02404 Ha, probability 4.594e-3)
- `cs133.hyperfine_constant.8p_2p1_2.a.tai1973`. Error: 8P1/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy -0.02404 Ha, probability 4.594e-3)
- `cs133.hyperfine_constant.8p_2p3_2.a.aao2022_rec_wa`. Error: 8P3/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy -0.02364 Ha, probability 4.923e-3)
- `cs133.hyperfine_constant.8p_2p3_2.a.abele1975b`. Error: 8P3/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy -0.02364 Ha, probability 4.923e-3)
- `cs133.hyperfine_constant.8p_2p3_2.a.barbey1962`. Error: 8P3/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy -0.02364 Ha, probability 4.923e-3)
- `cs133.hyperfine_constant.8p_2p3_2.a.bayram2014`. Error: 8P3/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy -0.02364 Ha, probability 4.923e-3)
- `cs133.hyperfine_constant.8p_2p3_2.a.bucka1962`. Error: 8P3/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy -0.02364 Ha, probability 4.923e-3)
- `cs133.hyperfine_constant.8p_2p3_2.a.faist1964`. Error: 8P3/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy -0.02364 Ha, probability 4.923e-3)
- `cs133.hyperfine_constant.8s_2s1_2.a.aao2022_wa`. Error: 8S1/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy -0.03068 Ha, probability 1.367e-3)
- `cs133.hyperfine_constant.8s_2s1_2.a.bellini1997`. Error: 8S1/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy -0.03068 Ha, probability 1.367e-3)
- `cs133.hyperfine_constant.8s_2s1_2.a.campani1978`. Error: 8S1/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy -0.03068 Ha, probability 1.367e-3)
- `cs133.hyperfine_constant.8s_2s1_2.a.fendel2007`. Error: 8S1/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy -0.03068 Ha, probability 1.367e-3)
- `cs133.hyperfine_constant.8s_2s1_2.a.fort1995a`. Error: 8S1/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy -0.03068 Ha, probability 1.367e-3)
- `cs133.hyperfine_constant.8s_2s1_2.a.fort1995b`. Error: 8S1/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy -0.03068 Ha, probability 1.367e-3)
- `cs133.hyperfine_constant.8s_2s1_2.a.hagel1999`. Error: 8S1/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy -0.03068 Ha, probability 1.367e-3)
- `cs133.hyperfine_constant.8s_2s1_2.a.herrmann1985`. Error: 8S1/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy -0.03068 Ha, probability 1.367e-3)
- `cs133.hyperfine_constant.8s_2s1_2.a.jin2013`. Error: 8S1/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy -0.03068 Ha, probability 1.367e-3)
- `cs133.hyperfine_constant.8s_2s1_2.a.stalnaker2010`. Error: 8S1/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy -0.03068 Ha, probability 1.367e-3)
- `cs133.hyperfine_constant.8s_2s1_2.a.wang2013`. Error: 8S1/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy -0.03068 Ha, probability 1.367e-3)
- `cs133.hyperfine_constant.8s_2s1_2.a.wu2013`. Error: 8S1/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy -0.03068 Ha, probability 1.367e-3)
- `cs133.hyperfine_constant.9d_2d3_2.a.aao2022_wa`. Error: 9D3/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 0.01583 Ha, probability 4.428e-2)
- `cs133.hyperfine_constant.9d_2d3_2.a.aiv1977`. Error: 9D3/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 0.01583 Ha, probability 4.428e-2)
- `cs133.hyperfine_constant.9d_2d3_2.a.deech1977`. Error: 9D3/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 0.01583 Ha, probability 4.428e-2)
- `cs133.hyperfine_constant.9d_2d3_2.a.sagle1991`. Error: 9D3/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 0.01583 Ha, probability 4.428e-2)
- `cs133.hyperfine_constant.9d_2d5_2.a.auzinsh2007`. Error: 9D5/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy 0.01591 Ha, probability 4.449e-2)
- `cs133.hyperfine_constant.9p_2p1_2.a.tsekeris1975a`. Error: 9P1/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy -0.00706 Ha, probability 2.031e-2)
- `cs133.hyperfine_constant.9p_2p3_2.a.rydberg1972`. Error: 9P3/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy -0.00650 Ha, probability 2.081e-2)
- `cs133.hyperfine_constant.9s_2s1_2.a.aao2022_rec9s`. Error: 9S1/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy -0.01462 Ha, probability 1.450e-2)
- `cs133.hyperfine_constant.9s_2s1_2.a.farley1977`. Error: 9S1/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy -0.01462 Ha, probability 1.450e-2)
- `cs133.hyperfine_constant.9s_2s1_2.a.jin2013`. Error: 9S1/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy -0.01462 Ha, probability 1.450e-2)
- `cs133.hyperfine_constant.9s_2s1_2.a.kirankumar2012`. Error: 9S1/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy -0.01462 Ha, probability 1.450e-2)
- `cs133.hyperfine_constant.9s_2s1_2.a.morgenweg2014`. Error: 9S1/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy -0.01462 Ha, probability 1.450e-2)
- `cs133.hyperfine_constant.9s_2s1_2.a.stalnaker2010`. Error: 9S1/2 outside the radial box range: the Dirac-Fock orbital must be bound and have at most 0.001 probability in the outer 10% of the 45 a0 cavity (energy -0.01462 Ha, probability 1.450e-2)

[^1]: the temperature matches, but direct blackbody photoionization is not covered. The basis did not converge to 1/10 of the printed precision.
[^2]: the temperature matches, but direct blackbody photoionization is not covered
