# Ground-truth consistency

Rows compared took part in a pair check. Rows with a complete key and no partner do not enter either comparison column. Copies of the same primary measurement can flag but do not count as independent agreement.

A cycle counts as closed when its signed intervals sum to within five combined standard uncertainties. The cycle counts use a basis built from the lowest-uncertainty spanning tree of each component. An edge flags when its fitted residual exceeds five times its own standard uncertainty. Explicit alternate unit conversions of the same interval share one weight when they agree. The fit uses the listed uncertainties as weights because the rows contain no covariance matrix.

| Element | Eligible | Rows compared | Not comparable | Pairs in agreement | Pairs flagged | Graph edges | Cycles tested | Cycles closed | Edges flagged |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ba+ | 120 | 24 | 76 | 11 | 1 | 0 | 0 | 0 | 0 |
| Ba | 90 | 14 | 60 | 7 | 0 | 1 | 0 | 0 | 0 |
| Be+ | 38 | 0 | 14 | 0 | 0 | 15 | 5 | 5 | 0 |
| Ca+ | 159 | 18 | 60 | 16 | 5 | 58 | 19 | 15 | 4 |
| Ca | 83 | 0 | 63 | 0 | 0 | 5 | 2 | 2 | 0 |
| Cs | 581 | 208 | 265 | 415 | 11 | 45 | 6 | 6 | 0 |
| Fr | 242 | 76 | 96 | 71 | 0 | 12 | 0 | 0 | 0 |
| H | 41 | 16 | 10 | 12 | 0 | 11 | 8 | 8 | 0 |
| K | 322 | 73 | 162 | 105 | 14 | 39 | 2 | 2 | 0 |
| Li | 243 | 120 | 102 | 255 | 30 | 15 | 9 | 8 | 1 |
| Mg+ | 35 | 0 | 18 | 0 | 0 | 15 | 7 | 7 | 0 |
| Mg | 83 | 8 | 69 | 7 | 1 | 7 | 4 | 4 | 0 |
| Na | 273 | 62 | 111 | 126 | 7 | 76 | 8 | 8 | 0 |
| Rb | 702 | 179 | 334 | 244 | 34 | 5 | 0 | 0 | 0 |
| Sr+ | 120 | 26 | 38 | 35 | 2 | 35 | 20 | 19 | 1 |
| Sr | 649 | 6 | 359 | 2 | 1 | 24 | 4 | 3 | 1 |
| Yb+ | 99 | 0 | 98 | 0 | 0 | 0 | 0 | 0 | 0 |
| Yb | 954 | 71 | 405 | 115 | 11 | 170 | 6 | 4 | 3 |

## Same quantity

### secondary copy differs · `mg24.transition_frequency.3s3p_3p0-3s3p_3p1.godone.friebe2008`

The first value minus the second is -1.2025543e+12 Hz with a combined uncertainty of 0.60827625 Hz (d = -1.9769871e+12).

- `mg24.transition_frequency.3s3p_3p0-3s3p_3p1.godone.friebe2008` printed **-601 277 157 869.1 (0.6) Hz**. Friebe et al., Phys. Rev. A 78, 033830 (2008) (arXiv:0711.4926v1), Table II, row 24Mg 3P0, column 'shift (relative to 24Mg 3P1)'. Primary source as cited by this row is Godone and Novero, Metrologia 30, 163 (1993).
- `mg24.transition_frequency.3s3p_3p0-3s3p_3p1.godone.kulosa2015` printed **601 277 157 870.0(0.1) Hz**. Kulosa et al., Phys. Rev. Lett. 115, 240801 (2015) (arXiv:1508.01118v1), p.4 text 'previous spectroscopic measurements of the 1S0-3P1 and 3P0-3P1 transitions of 655 659 923 839 730(48)Hz and 601 277 157 870.0(0.1) Hz [7, 8]'. Primary source as cited by this row is Godone and Novero, Metrologia 30, 163 (1993).

### sources disagree · `ca40+.g_factor.3d_2d5_2.guevarabertsch2026`

The first value minus the second is +2.4006595 with a combined uncertainty of 1.0012492e-06 (d = +2397664.3).

- `ca40+.g_factor.3d_2d5_2.guevarabertsch2026` printed **1.200329(1)**. Guevara-Bertsch, Joshi, Hussain, Blatt, Roos, arXiv:2609.15844 (2026) (arXiv:2609.15844v3), Abstract; Sec. II text 'gD =1.200329(1)'.
- `ca40+.g_factor.3d_2d5_2.mcmahon2026` printed **-1.200 330 46(5)**. McMahon et al., arXiv:2607.07929 (2026), 'Dual-Platform Precision Measurement of the 3^2D5/2 to 4^2S1/2 g-Factor Ratio in 40Ca+' (arXiv:2607.07929v2), p.4 text 'gD52 = -1.200 330 46(5)'.

### sign convention · `ca40+.g_factor.3d_2d5_2.benhelm2007`

The first value minus the second is +2.4006305 with a combined uncertainty of 0.00010000001 (d = +24006.302).

- `ca40+.g_factor.3d_2d5_2.benhelm2007` printed **1.2003(1)**. Benhelm et al., Phys. Rev. A 75, 032506 (2007) (arXiv:physics/0611134v3), Sec. III.A 'gD5/2 = 1.2003(1) was measured by us in an experiment with a single 40Ca+ ion'.
- `ca40+.g_factor.3d_2d5_2.mcmahon2026` printed **-1.200 330 46(5)**. McMahon et al., arXiv:2607.07929 (2026), 'Dual-Platform Precision Measurement of the 3^2D5/2 to 4^2S1/2 g-Factor Ratio in 40Ca+' (arXiv:2607.07929v2), p.4 text 'gD52 = -1.200 330 46(5)'.

### sources disagree · `yb174.transition_frequency.6s2_1s0-6s6p_1p1.das2005.kleinert2016`

The first value minus the second is -5.4572900e+8 Hz with a combined uncertainty of 335410.2 Hz (d = -1627.0495).

- `yb174.transition_frequency.6s2_1s0-6s6p_1p1.das2005.kleinert2016` printed **751 525 987.761(60) MHz**. Kleinert et al., Phys. Rev. A 94, 052511 (2016) (arXiv:1609.02218v2), Table VII row Yb-174 Ref. [12]. Primary source as cited by this row is Das, Barthwal, Banerjee, Natarajan, Phys. Rev. A 72, 032506 (2005).
- `yb174.transition_frequency.6s2_1s0-6s6p_1p1.kleinert2016` printed **751 526 533.49(33) MHz**. Kleinert et al., Phys. Rev. A 94, 052511 (2016) (arXiv:1609.02218v2), Abstract; Eq. (5); Table VII row Yb-174 'This work'.

### secondary copy differs · `cs133.hyperfine_constant.9s_2s1_2.a.aao2022_rec9s`

The first value minus the second is +1000000.0 Hz with a combined uncertainty of 4242.6407 Hz (d = +235.70226).

- `cs133.hyperfine_constant.9s_2s1_2.a.aao2022_rec9s` printed **110.999(3) MHz**. Allegrini, Arimondo, and Orozco, J. Phys. Chem. Ref. Data 51, 043102 (2022) (arXiv:2209.11423v1), Table VII (Measured A and B values for 133Cs), row 92S1/2 (Recommended). Primary source as cited by this row is Morgenweg, Barmes, and Eikema (2014).
- `cs133.hyperfine_constant.9s_2s1_2.a.morgenweg2014` printed **109.999(3) MHz**. Allegrini, Arimondo, and Orozco, J. Phys. Chem. Ref. Data 51, 043102 (2022) (arXiv:2209.11423v1), Table VII (Measured A and B values for 133Cs), row 92S1/2, ref. Morgenweg, Barmes, and Eikema, Nat. Phys. 10, 30 (2014). Primary source as cited by this row is Morgenweg, Barmes, and Eikema, Nat. Phys. 10, 30 (2014).

### sources disagree · `rb87.hyperfine_constant.5p1_2.allegrini-barwood91-a`

The first value minus the second is +2209000.0 Hz with a combined uncertainty of 16552.945 Hz (d = +133.45057).

- `rb87.hyperfine_constant.5p1_2.allegrini-barwood91-a` printed **408.328(15) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, J. Phys. Chem. Ref. Data 51, 043102 (2022) (arXiv:2209.11423v1), Table V (87Rb), row 5^2P1/2, column A(MHz), Ref. column 'Barwood, Gill, and Rowley (1991)'. Primary source as cited by this row is G. P. Barwood, P. Gill, W. R. C. Rowley, Appl. Phys. B 53, 142 (1991).
- `rb87.hyperfine_constant.5p1_2.allegrini-das06a-a` printed **406.119(7) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, J. Phys. Chem. Ref. Data 51, 043102 (2022) (arXiv:2209.11423v1), Table V (87Rb), row 5^2P1/2, column A(MHz), Ref. column 'Das and Natarajan (2006a)'. Primary source as cited by this row is D. Das and V. Natarajan, Eur. Phys. J. D 37, 313 (2006).

### sources disagree · `rb87.hyperfine_constant.5p1_2.allegrini-banerjee04-a`

The first value minus the second is -2181000.0 Hz with a combined uncertainty of 21213.203 Hz (d = -102.81333).

- `rb87.hyperfine_constant.5p1_2.allegrini-banerjee04-a` printed **406.147(15) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, J. Phys. Chem. Ref. Data 51, 043102 (2022) (arXiv:2209.11423v1), Table V (87Rb), row 5^2P1/2, column A(MHz), Ref. column 'Banerjee, Das, and Natarajan (2004)'. Primary source as cited by this row is A. Banerjee, D. Das, V. Natarajan, Europhys. Lett. 65, 172 (2004).
- `rb87.hyperfine_constant.5p1_2.allegrini-barwood91-a` printed **408.328(15) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, J. Phys. Chem. Ref. Data 51, 043102 (2022) (arXiv:2209.11423v1), Table V (87Rb), row 5^2P1/2, column A(MHz), Ref. column 'Barwood, Gill, and Rowley (1991)'. Primary source as cited by this row is G. P. Barwood, P. Gill, W. R. C. Rowley, Appl. Phys. B 53, 142 (1991).

### sources disagree · `rb85.hyperfine_constant.6p3_2.allegrini-aiv77-b`

The first value minus the second is +3042000.0 Hz with a combined uncertainty of 49091.751 Hz (d = +61.965604).

- `rb85.hyperfine_constant.6p3_2.allegrini-aiv77-b` printed **8.190(49) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, J. Phys. Chem. Ref. Data 51, 043102 (2022) (arXiv:2209.11423v1), Table IV (85Rb), row 6^2P3/2, column B(MHz), Ref. column 'From Arimondo, Inguscio, and Violino (1977)'. Primary source as cited by this row is E. Arimondo, M. Inguscio, P. Violino, Rev. Mod. Phys. 49, 31 (1977).
- `rb85.hyperfine_constant.6p3_2.allegrini-zhang17-b` printed **5.148(3) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, J. Phys. Chem. Ref. Data 51, 043102 (2022) (arXiv:2209.11423v1), Table IV (85Rb), row 6^2P3/2, column B(MHz), Ref. column 'Zhang et al. (2017)'. Primary source as cited by this row is S.-N. Zhang et al., 2017 Joint Conf. EFTF/IFCS (2017).

### sources disagree · `k39.hyperfine_constant.4s1_2_a.duong1993`

The first value minus the second is +17859900 Hz with a combined uncertainty of 300000.02 Hz (d = +59.532997).

- `k39.hyperfine_constant.4s1_2_a.duong1993` printed **230.8599(1) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, 'Survey of hyperfine structure measurements in alkali atoms', J. Phys. Chem. Ref. Data (2022) (arXiv:2209.11423v1), Table III, 39K block, row 4 2S1/2 / Duong et al. (1993), column A(MHz). Primary source as cited by this row is Duong et al. (1993).
- `k39.hyperfine_constant.4s1_2_a.papuga2014` printed **213.0(3) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, 'Survey of hyperfine structure measurements in alkali atoms', J. Phys. Chem. Ref. Data (2022) (arXiv:2209.11423v1), Table III, 39K block, row 4 2S1/2 / Papuga et al. (2014), column A(MHz). Primary source as cited by this row is Papuga et al. (2014).

### sources disagree · `k39.hyperfine_constant.4s1_2_a.papuga2014`

The first value minus the second is -17859860 Hz with a combined uncertainty of 300000 Hz (d = -59.532867).

- `k39.hyperfine_constant.4s1_2_a.papuga2014` printed **213.0(3) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, 'Survey of hyperfine structure measurements in alkali atoms', J. Phys. Chem. Ref. Data (2022) (arXiv:2209.11423v1), Table III, 39K block, row 4 2S1/2 / Papuga et al. (2014), column A(MHz). Primary source as cited by this row is Papuga et al. (2014).
- `k39.hyperfine_constant.4s1_2_a.tiecke` printed **230.8598601(3) h x MHz**. T. G. Tiecke, 'Properties of Potassium', v1.03 (June 2019) (https://www.tobiastiecke.nl/archive/PotassiumProperties.pdf (v1.03; read via Wayback snapshot 20250827092347)), Table 9, row '4^2S1/2 magnetic dipole a_hf', column 39K. Primary source as cited by this row is E. Arimondo, M. Inguscio, P. Violino, Rev. Mod. Phys. 49, 31 (1977).

### sources disagree · `k39.hyperfine_constant.4s1_2_a.arias2019`

The first value minus the second is +17859858 Hz with a combined uncertainty of 300000 Hz (d = +59.53286).

- `k39.hyperfine_constant.4s1_2_a.arias2019` printed **230.859858(6) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, 'Survey of hyperfine structure measurements in alkali atoms', J. Phys. Chem. Ref. Data (2022) (arXiv:2209.11423v1), Table III, 39K block, row 4 2S1/2 / Arias et al. (2019), column A(MHz). Primary source as cited by this row is Arias et al. (2019).
- `k39.hyperfine_constant.4s1_2_a.papuga2014` printed **213.0(3) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, 'Survey of hyperfine structure measurements in alkali atoms', J. Phys. Chem. Ref. Data (2022) (arXiv:2209.11423v1), Table III, 39K block, row 4 2S1/2 / Papuga et al. (2014), column A(MHz). Primary source as cited by this row is Papuga et al. (2014).

### sources disagree · `k39.hyperfine_constant.4s1_2_a.papuga2014`

The first value minus the second is -17859850 Hz with a combined uncertainty of 300000 Hz (d = -59.532833).

- `k39.hyperfine_constant.4s1_2_a.papuga2014` printed **213.0(3) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, 'Survey of hyperfine structure measurements in alkali atoms', J. Phys. Chem. Ref. Data (2022) (arXiv:2209.11423v1), Table III, 39K block, row 4 2S1/2 / Papuga et al. (2014), column A(MHz). Primary source as cited by this row is Papuga et al. (2014).
- `k39.hyperfine_constant.4s1_2_a.peper2019` printed **230.859850(3) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, 'Survey of hyperfine structure measurements in alkali atoms', J. Phys. Chem. Ref. Data (2022) (arXiv:2209.11423v1), Table III, 39K block, row 4 2S1/2 / Peper et al. (2019), column A(MHz). Primary source as cited by this row is Peper et al. (2019).

### sources disagree · `k39.hyperfine_constant.4s1_2_a.koszorus2019`

The first value minus the second is +18100000 Hz with a combined uncertainty of 424264.07 Hz (d = +42.662109).

- `k39.hyperfine_constant.4s1_2_a.koszorus2019` printed **231.1(3) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, 'Survey of hyperfine structure measurements in alkali atoms', J. Phys. Chem. Ref. Data (2022) (arXiv:2209.11423v1), Table III, 39K block, row 4 2S1/2 / Koszorus et al. (2019), column A(MHz). Primary source as cited by this row is Koszorus et al. (2019).
- `k39.hyperfine_constant.4s1_2_a.papuga2014` printed **213.0(3) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, 'Survey of hyperfine structure measurements in alkali atoms', J. Phys. Chem. Ref. Data (2022) (arXiv:2209.11423v1), Table III, 39K block, row 4 2S1/2 / Papuga et al. (2014), column A(MHz). Primary source as cited by this row is Papuga et al. (2014).

### sign convention · `sr86+.isotope_shift.5s_2s1_2-5p_2p1_2.palmes2026`

The first value minus the second is -3.3953000e+8 Hz with a combined uncertainty of 8002755.8 Hz (d = -42.426635).

- `sr86+.isotope_shift.5s_2s1_2-5p_2p1_2.palmes2026` printed **−171.53(21) MHz**. Palmes, Koenig, Sahoo, Bodnar, Candiello, Dorne, de Groote, Imgram, Lopp, Mueller, Noertershaeuser, Ohayon, Van Duyse, Phys. Rev. Research 8, 033362 (2026), DOI 10.1103/th38-y1t9 (arXiv:2605.04281v3), Table III, row 86 (this work), column d1.
- `sr86+.isotope_shift.5s_2s1_2-5p_2p1_2.prev_lorenzen1982` printed **+168(8) MHz**. Dubost, Dubessy, Szymanski, Guibal, Likforman, Guidoni, Phys. Rev. A 89, 032504 (2014) (arXiv:1402.3390v1), Table I, 'previous result' column, row 86Sr+, ref. [6]. Primary source as cited by this row is Lorenzen and Niemax, Opt. Commun. 43, 26 (1982).

### sources disagree · `k39.hyperfine_constant.4s1_2_a.papuga2014`

The first value minus the second is -18000000 Hz with a combined uncertainty of 424264.07 Hz (d = -42.426407).

- `k39.hyperfine_constant.4s1_2_a.papuga2014` printed **213.0(3) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, 'Survey of hyperfine structure measurements in alkali atoms', J. Phys. Chem. Ref. Data (2022) (arXiv:2209.11423v1), Table III, 39K block, row 4 2S1/2 / Papuga et al. (2014), column A(MHz). Primary source as cited by this row is Papuga et al. (2014).
- `k39.hyperfine_constant.4s1_2_a.touchard1982` printed **231.0(3) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, 'Survey of hyperfine structure measurements in alkali atoms', J. Phys. Chem. Ref. Data (2022) (arXiv:2209.11423v1), Table III, 39K block, row 4 2S1/2 / Touchard et al. (1982), column A(MHz). Primary source as cited by this row is Touchard et al. (1982).

### sources disagree · `rb87.hyperfine_constant.5p1_2.allegrini-das06a-a`

The first value minus the second is -2211000.0 Hz with a combined uncertainty of 56435.804 Hz (d = -39.177257).

- `rb87.hyperfine_constant.5p1_2.allegrini-das06a-a` printed **406.119(7) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, J. Phys. Chem. Ref. Data 51, 043102 (2022) (arXiv:2209.11423v1), Table V (87Rb), row 5^2P1/2, column A(MHz), Ref. column 'Das and Natarajan (2006a)'. Primary source as cited by this row is D. Das and V. Natarajan, Eur. Phys. J. D 37, 313 (2006).
- `rb87.hyperfine_constant.5p1_2.allegrini-maric08-a` printed **408.330(56) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, J. Phys. Chem. Ref. Data 51, 043102 (2022) (arXiv:2209.11423v1), Table V (87Rb), row 5^2P1/2, column A(MHz), Ref. column 'Maric, McFerran, and Luiten (2008)'. Primary source as cited by this row is M. Maric, J. J. McFerran, A. N. Luiten, Phys. Rev. A 77, 032502 (2008).

### sources disagree · `rb87.hyperfine_constant.5p1_2.allegrini-banerjee04-a`

The first value minus the second is -2183000.0 Hz with a combined uncertainty of 57974.132 Hz (d = -37.654725).

- `rb87.hyperfine_constant.5p1_2.allegrini-banerjee04-a` printed **406.147(15) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, J. Phys. Chem. Ref. Data 51, 043102 (2022) (arXiv:2209.11423v1), Table V (87Rb), row 5^2P1/2, column A(MHz), Ref. column 'Banerjee, Das, and Natarajan (2004)'. Primary source as cited by this row is A. Banerjee, D. Das, V. Natarajan, Europhys. Lett. 65, 172 (2004).
- `rb87.hyperfine_constant.5p1_2.allegrini-maric08-a` printed **408.330(56) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, J. Phys. Chem. Ref. Data 51, 043102 (2022) (arXiv:2209.11423v1), Table V (87Rb), row 5^2P1/2, column A(MHz), Ref. column 'Maric, McFerran, and Luiten (2008)'. Primary source as cited by this row is M. Maric, J. J. McFerran, A. N. Luiten, Phys. Rev. A 77, 032502 (2008).

### sources disagree · `rb85.hyperfine_constant.7s1_2.allegrini-krishna05-a`

The first value minus the second is -599000.00 Hz with a combined uncertainty of 18110.77 Hz (d = -33.074242).

- `rb85.hyperfine_constant.7s1_2.allegrini-krishna05-a` printed **94.085(18) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, J. Phys. Chem. Ref. Data 51, 043102 (2022) (arXiv:2209.11423v1), Table IV (85Rb), row 7^2S1/2, column A(MHz), Ref. column 'Krishna et al. (2005)'. Primary source as cited by this row is Krishna et al. (2005) [full citation not extracted].
- `rb85.hyperfine_constant.7s1_2.allegrini-morgenweg14-a` printed **94.684(2) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, J. Phys. Chem. Ref. Data 51, 043102 (2022) (arXiv:2209.11423v1), Table IV (85Rb), row 7^2S1/2, column A(MHz), Ref. column 'Morgenweg, Barmes, and Eikema (2014)'. Primary source as cited by this row is J. Morgenweg, I. Barmes, K. S. E. Eikema, Nat. Phys. 10, 30 (2014).

### sources disagree · `k39.hyperfine_splitting.4s1_2.arias2019`

The first value minus the second is +27.900000 Hz with a combined uncertainty of 0.84852814 Hz (d = +32.880465).

- `k39.hyperfine_splitting.4s1_2.arias2019` printed **461.719 748 0(6) MHz**. M. Peper, F. Helmrich, J. Butscher, J. A. Agner, H. Schmutz, F. Merkt, J. Deiglmayr, Phys. Rev. A 100, 012501 (2019) (arXiv:1907.02776v1), Table IX, row 'Ramsey interferometry [44]'. Primary source as cited by this row is A. Arias, G. Lochead, T. M. Wintermantel, S. Helmrich, S. Whitlock, Phys. Rev. Lett. 122, 053601 (2019).
- `k39.hyperfine_splitting.4s1_2.chan1970` printed **461.719 720 1(6) MHz**. M. Peper, F. Helmrich, J. Butscher, J. A. Agner, H. Schmutz, F. Merkt, J. Deiglmayr, Phys. Rev. A 100, 012501 (2019) (arXiv:1907.02776v1), Table IX, row 'ABMR [43]'. Primary source as cited by this row is Y. W. Chan, V. W. Cohen, H. B. Silsbee, Bull. Am. Phys. Soc. 15, 1521 (1970).

### sources disagree · `rb85.hyperfine_constant.7s1_2.allegrini-krishna05-a`

The first value minus the second is -593400.00 Hz with a combined uncertainty of 18146.349 Hz (d = -32.700792).

- `rb85.hyperfine_constant.7s1_2.allegrini-krishna05-a` printed **94.085(18) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, J. Phys. Chem. Ref. Data 51, 043102 (2022) (arXiv:2209.11423v1), Table IV (85Rb), row 7^2S1/2, column A(MHz), Ref. column 'Krishna et al. (2005)'. Primary source as cited by this row is Krishna et al. (2005) [full citation not extracted].
- `rb85.hyperfine_constant.7s1_2.morzynski2013` printed **94678.4(2.3) kHz**. P. Morzynski et al., Opt. Lett. 38, 4581 (2013) (arXiv:1311.3577v1), Table 3, 85Rb 7S our measurement.

### sources disagree · `rb85.hyperfine_constant.7s1_2.allegrini-barmes13-a`

The first value minus the second is +595700.00 Hz with a combined uncertainty of 18376.343 Hz (d = +32.416677).

- `rb85.hyperfine_constant.7s1_2.allegrini-barmes13-a` printed **94.6807(37) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, J. Phys. Chem. Ref. Data 51, 043102 (2022) (arXiv:2209.11423v1), Table IV (85Rb), row 7^2S1/2, column A(MHz), Ref. column 'Barmes, Witte, and Eikema (2013)'. Primary source as cited by this row is I. Barmes, S. Witte, K. S. E. Eikema, Phys. Rev. Lett. 111, 023007 (2013).
- `rb85.hyperfine_constant.7s1_2.allegrini-krishna05-a` printed **94.085(18) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, J. Phys. Chem. Ref. Data 51, 043102 (2022) (arXiv:2209.11423v1), Table IV (85Rb), row 7^2S1/2, column A(MHz), Ref. column 'Krishna et al. (2005)'. Primary source as cited by this row is Krishna et al. (2005) [full citation not extracted].

### sources disagree · `li7.fine_structure_interval.2p.das2007.via_brown2013`

The first value minus the second is -1394000.0 Hz with a combined uncertainty of 46065.171 Hz (d = -30.261474).

- `li7.fine_structure_interval.2p.das2007.via_brown2013` printed **10051.999(41) MHz**. R. C. Brown, S. Wu, J. V. Porto, C. J. Sansonetti, C. E. Simien, S. M. Brewer, J. N. Tan, J. D. Gillaspy, Phys. Rev. A 87, 032504 (2013) (arXiv:1212.2220v3), Table III, 7Li 2p 2P fs, row 'Das [ref]'. Primary source as cited by this row is D. Das and V. Natarajan, Phys. Rev. A 75, 052508 (2007).
- `li7.fine_structure_interval.2p.sansonetti2011.via_brown2013` printed **10053.393(21) MHz**. R. C. Brown, S. Wu, J. V. Porto, C. J. Sansonetti, C. E. Simien, S. M. Brewer, J. N. Tan, J. D. Gillaspy, Phys. Rev. A 87, 032504 (2013) (arXiv:1212.2220v3), Table III, 7Li 2p 2P fs, row 'Sansonetti [ref]'. Primary source as cited by this row is C. J. Sansonetti et al., Phys. Rev. Lett. 107, 023001 (2011).

### sources disagree · `li7.fine_structure_interval.2p.brown2013`

The first value minus the second is +1311000.0 Hz with a combined uncertainty of 44384.682 Hz (d = +29.537217).

- `li7.fine_structure_interval.2p.brown2013` printed **10053.310(17) MHz**. R. C. Brown, S. Wu, J. V. Porto, C. J. Sansonetti, C. E. Simien, S. M. Brewer, J. N. Tan, J. D. Gillaspy, Phys. Rev. A 87, 032504 (2013) (arXiv:1212.2220v3), Table III, 7Li 2p 2P fs, 'this work'.
- `li7.fine_structure_interval.2p.das2007.via_brown2013` printed **10051.999(41) MHz**. R. C. Brown, S. Wu, J. V. Porto, C. J. Sansonetti, C. E. Simien, S. M. Brewer, J. N. Tan, J. D. Gillaspy, Phys. Rev. A 87, 032504 (2013) (arXiv:1212.2220v3), Table III, 7Li 2p 2P fs, row 'Das [ref]'. Primary source as cited by this row is D. Das and V. Natarajan, Phys. Rev. A 75, 052508 (2007).

### sources disagree · `k39.hyperfine_constant.4p1_2_a.das2008`

The first value minus the second is +1073000.0 Hz with a combined uncertainty of 42296.572 Hz (d = +25.368486).

- `k39.hyperfine_constant.4p1_2_a.das2008` printed **28.848(5) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, 'Survey of hyperfine structure measurements in alkali atoms', J. Phys. Chem. Ref. Data (2022) (arXiv:2209.11423v1), Table III, 39K block, row 4 2P1/2 / Das and Natarajan (2008), column A(MHz). Primary source as cited by this row is Das and Natarajan (2008).
- `k39.hyperfine_constant.4p1_2_a.tiecke` printed **27.775(42) h x MHz**. T. G. Tiecke, 'Properties of Potassium', v1.03 (June 2019) (https://www.tobiastiecke.nl/archive/PotassiumProperties.pdf (v1.03; read via Wayback snapshot 20250827092347)), Table 9, row '4^2P1/2 magnetic dipole a_hf', column 39K. Primary source as cited by this row is S. Falke, E. Tiemann, C. Lisdat, H. Schnatz, G. Grosche, Phys. Rev. A 74, 032503 (2006).

### sources disagree · `rb85.hyperfine_constant.6p3_2.allegrini-zhang17-b`

The first value minus the second is -2965000.0 Hz with a combined uncertainty of 119037.81 Hz (d = -24.908053).

- `rb85.hyperfine_constant.6p3_2.allegrini-zhang17-b` printed **5.148(3) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, J. Phys. Chem. Ref. Data 51, 043102 (2022) (arXiv:2209.11423v1), Table IV (85Rb), row 6^2P3/2, column B(MHz), Ref. column 'Zhang et al. (2017)'. Primary source as cited by this row is S.-N. Zhang et al., 2017 Joint Conf. EFTF/IFCS (2017).
- `rb85.hyperfine_constant.6p3_2.glaser2019-b` printed **8.113(119) MHz**. C. Glaser, F. Karlewski, J. Grimmel, M. Kaiser, A. Guenther, H. Hattermann, J. Fortagh, arXiv:1905.08824v1 (2019); published version Phys. Rev. A 102, 012804 (2020) (arXiv:1905.08824v1), Table IV, 85Rb 5S -> 6P3/2, B, this work.

### sources disagree · `li6.transition_frequency.2s1_2-2p1_2.cog.li2020`

The first value minus the second is +150435.27 Hz with a combined uncertainty of 6048.984 Hz (d = +24.869511).

- `li6.transition_frequency.2s1_2-2p1_2.cog.li2020` printed **446 789 596.109 4(8) MHz**. R. Li, Y. Wu, Y. Rui, B. Li, Y. Jiang, L. Ma, H. Wu, Phys. Rev. Lett. 124, 063002 (2020) (doi:10.1103/PhysRevLett.124.063002 (published PDF, faculty.ecnu.edu.cn copy)), Table I, row 'D1 COG'.
- `li6.transition_frequency.2s1_2-2p1_2.sansonetti2011.via_nasiri2023` printed **14903.2967320(2) cm^-1**. S. Nasiri, J. Liu, S. Bubin, M. Stanke, A. Kedziorski, L. Adamowicz, At. Data Nucl. Data Tables 149, 101559 (2023) (https://par.nsf.gov/servlets/purl/10444832), Table 8, block 2 2S1/2 -> 2 2P1/2, 6Li row 'exp. [122]'. Primary source as cited by this row is C. J. Sansonetti et al., Phys. Rev. Lett. 107, 023001 (2011).

### sources disagree · `k39.hyperfine_constant.4p1_2_a.banerjee2004`

The first value minus the second is +1084000.0 Hz with a combined uncertainty of 44598.206 Hz (d = +24.30591).

- `k39.hyperfine_constant.4p1_2_a.banerjee2004` printed **28.859(15) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, 'Survey of hyperfine structure measurements in alkali atoms', J. Phys. Chem. Ref. Data (2022) (arXiv:2209.11423v1), Table III, 39K block, row 4 2P1/2 / Banerjee, Das, and Natarajan (2004), column A(MHz). Primary source as cited by this row is Banerjee, Das, and Natarajan (2004).
- `k39.hyperfine_constant.4p1_2_a.tiecke` printed **27.775(42) h x MHz**. T. G. Tiecke, 'Properties of Potassium', v1.03 (June 2019) (https://www.tobiastiecke.nl/archive/PotassiumProperties.pdf (v1.03; read via Wayback snapshot 20250827092347)), Table 9, row '4^2P1/2 magnetic dipole a_hf', column 39K. Primary source as cited by this row is S. Falke, E. Tiemann, C. Lisdat, H. Schnatz, G. Grosche, Phys. Rev. A 74, 032503 (2006).

### sources disagree · `rb85.hyperfine_constant.7s1_2.allegrini-chui05-a`

The first value minus the second is +573000.00 Hz with a combined uncertainty of 26172.505 Hz (d = +21.893205).

- `rb85.hyperfine_constant.7s1_2.allegrini-chui05-a` printed **94.658(19) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, J. Phys. Chem. Ref. Data 51, 043102 (2022) (arXiv:2209.11423v1), Table IV (85Rb), row 7^2S1/2, column A(MHz), Ref. column 'Chui et al. (2005)'. Primary source as cited by this row is H.-C. Chui, M.-S. Ko, Y.-W. Liu, J.-T. Shy, J.-L. Peng, H. Ahn, Opt. Lett. 30, 842 (2005).
- `rb85.hyperfine_constant.7s1_2.allegrini-krishna05-a` printed **94.085(18) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, J. Phys. Chem. Ref. Data 51, 043102 (2022) (arXiv:2209.11423v1), Table IV (85Rb), row 7^2S1/2, column A(MHz), Ref. column 'Krishna et al. (2005)'. Primary source as cited by this row is Krishna et al. (2005) [full citation not extracted].

### sources disagree · `rb87.hyperfine_constant.5p1_2.allegrini-das06a-a`

The first value minus the second is -2181000.0 Hz with a combined uncertainty of 100244.7 Hz (d = -21.756761).

- `rb87.hyperfine_constant.5p1_2.allegrini-das06a-a` printed **406.119(7) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, J. Phys. Chem. Ref. Data 51, 043102 (2022) (arXiv:2209.11423v1), Table V (87Rb), row 5^2P1/2, column A(MHz), Ref. column 'Das and Natarajan (2006a)'. Primary source as cited by this row is D. Das and V. Natarajan, Eur. Phys. J. D 37, 313 (2006).
- `rb87.hyperfine_constant.5p1_2.allegrini-neuzner15-a` printed **408.3(1) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, J. Phys. Chem. Ref. Data 51, 043102 (2022) (arXiv:2209.11423v1), Table V (87Rb), row 5^2P1/2, column A(MHz), Ref. column 'Neuzner et al. (2015)'. Primary source as cited by this row is A. Neuzner, M. Koerber, S. Duerr, G. Rempe, S. Ritter, Phys. Rev. A 92, 053842 (2015).

### sources disagree · `rb87.hyperfine_constant.5p1_2.allegrini-banerjee04-a`

The first value minus the second is -2153000.0 Hz with a combined uncertainty of 101118.74 Hz (d = -21.2918).

- `rb87.hyperfine_constant.5p1_2.allegrini-banerjee04-a` printed **406.147(15) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, J. Phys. Chem. Ref. Data 51, 043102 (2022) (arXiv:2209.11423v1), Table V (87Rb), row 5^2P1/2, column A(MHz), Ref. column 'Banerjee, Das, and Natarajan (2004)'. Primary source as cited by this row is A. Banerjee, D. Das, V. Natarajan, Europhys. Lett. 65, 172 (2004).
- `rb87.hyperfine_constant.5p1_2.allegrini-neuzner15-a` printed **408.3(1) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, J. Phys. Chem. Ref. Data 51, 043102 (2022) (arXiv:2209.11423v1), Table V (87Rb), row 5^2P1/2, column A(MHz), Ref. column 'Neuzner et al. (2015)'. Primary source as cited by this row is A. Neuzner, M. Koerber, S. Duerr, G. Rempe, S. Ritter, Phys. Rev. A 92, 053842 (2015).

### sources disagree · `yb172.isotope_shift.6s2_1s0-6s6p_1p1.das2005.kleinert2016`

The first value minus the second is +2199000.0 Hz with a combined uncertainty of 104446.16 Hz (d = +21.05391).

- `yb172.isotope_shift.6s2_1s0-6s6p_1p1.das2005.kleinert2016` printed **533.309 +- 0.053 MHz**. Kleinert et al., Phys. Rev. A 94, 052511 (2016) (arXiv:1609.02218v2), Table III, isotope 172, row Ref. [12]. Primary source as cited by this row is Das, Barthwal, Banerjee, Natarajan, Phys. Rev. A 72, 032506 (2005).
- `yb172.isotope_shift.6s2_1s0-6s6p_1p1.kleinert2016` printed **531.11 +- 0.09 MHz**. Kleinert et al., Phys. Rev. A 94, 052511 (2016) (arXiv:1609.02218v2), Table III, isotope 172, row 'This work'.

### sources disagree · `k39.hyperfine_splitting.4s1_2.arias2019`

The first value minus the second is +27.800000 Hz with a combined uncertainty of 1.5231546 Hz (d = +18.251594).

- `k39.hyperfine_splitting.4s1_2.arias2019` printed **461.719 748 0(6) MHz**. M. Peper, F. Helmrich, J. Butscher, J. A. Agner, H. Schmutz, F. Merkt, J. Deiglmayr, Phys. Rev. A 100, 012501 (2019) (arXiv:1907.02776v1), Table IX, row 'Ramsey interferometry [44]'. Primary source as cited by this row is A. Arias, G. Lochead, T. M. Wintermantel, S. Helmrich, S. Whitlock, Phys. Rev. Lett. 122, 053601 (2019).
- `k39.hyperfine_splitting.4s1_2.beckmann1974` printed **461.719 720 2(14) MHz**. M. Peper, F. Helmrich, J. Butscher, J. A. Agner, H. Schmutz, F. Merkt, J. Deiglmayr, Phys. Rev. A 100, 012501 (2019) (arXiv:1907.02776v1), Table IX, row 'ABMR [42]'. Primary source as cited by this row is A. Beckmann, K. D. Boklen, D. Elke, Z. Phys. 270, 173 (1974).

### sources disagree · `li7.fine_structure_interval.2p.das2007.via_brown2013`

The first value minus the second is -1185000.0 Hz with a combined uncertainty of 71028.163 Hz (d = -16.683523).

- `li7.fine_structure_interval.2p.das2007.via_brown2013` printed **10051.999(41) MHz**. R. C. Brown, S. Wu, J. V. Porto, C. J. Sansonetti, C. E. Simien, S. M. Brewer, J. N. Tan, J. D. Gillaspy, Phys. Rev. A 87, 032504 (2013) (arXiv:1212.2220v3), Table III, 7Li 2p 2P fs, row 'Das [ref]'. Primary source as cited by this row is D. Das and V. Natarajan, Phys. Rev. A 75, 052508 (2007).
- `li7.fine_structure_interval.2p.orth1975.via_brown2013` printed **10053.184(58) MHz**. R. C. Brown, S. Wu, J. V. Porto, C. J. Sansonetti, C. E. Simien, S. M. Brewer, J. N. Tan, J. D. Gillaspy, Phys. Rev. A 87, 032504 (2013) (arXiv:1212.2220v3), Table III, 7Li 2p 2P fs, row 'Orth [ref]'. Primary source as cited by this row is H. Orth, H. Ackermann, E. W. Otten, Z. Phys. A 273, 221 (1975).

### sources disagree · `li7.fine_structure_interval.2p.das2007.via_brown2013`

The first value minus the second is -1120000.0 Hz with a combined uncertainty of 71028.163 Hz (d = -15.768393).

- `li7.fine_structure_interval.2p.das2007.via_brown2013` printed **10051.999(41) MHz**. R. C. Brown, S. Wu, J. V. Porto, C. J. Sansonetti, C. E. Simien, S. M. Brewer, J. N. Tan, J. D. Gillaspy, Phys. Rev. A 87, 032504 (2013) (arXiv:1212.2220v3), Table III, 7Li 2p 2P fs, row 'Das [ref]'. Primary source as cited by this row is D. Das and V. Natarajan, Phys. Rev. A 75, 052508 (2007).
- `li7.fine_structure_interval.2p.noble2006.via_brown2013` printed **10053.119(58) MHz**. R. C. Brown, S. Wu, J. V. Porto, C. J. Sansonetti, C. E. Simien, S. M. Brewer, J. N. Tan, J. D. Gillaspy, Phys. Rev. A 87, 032504 (2013) (arXiv:1212.2220v3), Table III, 7Li 2p 2P fs, row 'Noble [ref]'. Primary source as cited by this row is G. A. Noble, B. E. Schultz, H. Ming, W. A. van Wijngaarden, Phys. Rev. A 74, 012502 (2006).

### sources disagree · `li7.hyperfine_constant.2p1_2.a.das2008.via_allegrini2022`

The first value minus the second is +78000.000 Hz with a combined uncertainty of 5000 Hz (d = +15.6).

- `li7.hyperfine_constant.2p1_2.a.das2008.via_allegrini2022` printed **46.024(3) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, 'Survey of hyperfine structure measurements in alkali atoms', J. Phys. Chem. Ref. Data (in press per arXiv v1, 2022) (arXiv:2209.11423v1), Table I, 7Li block, state 2 2P1/2, row 'Das and Natarajan (2008)', column A. Primary source as cited by this row is D. Das and V. Natarajan, J. Phys. B 41, 035001 (2008).
- `li7.hyperfine_constant.2p1_2.a.huang2013.via_allegrini2022` printed **45.946(4) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, 'Survey of hyperfine structure measurements in alkali atoms', J. Phys. Chem. Ref. Data (in press per arXiv v1, 2022) (arXiv:2209.11423v1), Table I, 7Li block, state 2 2P1/2, row 'Huang et al. (2013)', column A. Primary source as cited by this row is Y.-C. Huang, W.-J. Luo, Y.-T. Kuo, L.-B. Wang, J. Phys. B 46, 075004 (2013).

### sources disagree · `k39.hyperfine_constant.4p1_2_a.allegrini2022_wa`

The first value minus the second is -1055000.0 Hz with a combined uncertainty of 71175.839 Hz (d = -14.822446).

- `k39.hyperfine_constant.4p1_2_a.allegrini2022_wa` printed **27.793(71) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, 'Survey of hyperfine structure measurements in alkali atoms', J. Phys. Chem. Ref. Data (2022) (arXiv:2209.11423v1), Table III, 39K block, row 4 2P1/2, 'w.a.(w.e.e.)' line, column A(MHz).
- `k39.hyperfine_constant.4p1_2_a.das2008` printed **28.848(5) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, 'Survey of hyperfine structure measurements in alkali atoms', J. Phys. Chem. Ref. Data (2022) (arXiv:2209.11423v1), Table III, 39K block, row 4 2P1/2 / Das and Natarajan (2008), column A(MHz). Primary source as cited by this row is Das and Natarajan (2008).

### sources disagree · `li7.hyperfine_constant.2p1_2.a.das2008.via_allegrini2022`

The first value minus the second is +86000.000 Hz with a combined uncertainty of 5830.9519 Hz (d = +14.748878).

- `li7.hyperfine_constant.2p1_2.a.das2008.via_allegrini2022` printed **46.024(3) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, 'Survey of hyperfine structure measurements in alkali atoms', J. Phys. Chem. Ref. Data (in press per arXiv v1, 2022) (arXiv:2209.11423v1), Table I, 7Li block, state 2 2P1/2, row 'Das and Natarajan (2008)', column A. Primary source as cited by this row is D. Das and V. Natarajan, J. Phys. B 41, 035001 (2008).
- `li7.hyperfine_constant.2p1_2.a.sansonetti2011.via_allegrini2022` printed **45.938(5) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, 'Survey of hyperfine structure measurements in alkali atoms', J. Phys. Chem. Ref. Data (in press per arXiv v1, 2022) (arXiv:2209.11423v1), Table I, 7Li block, state 2 2P1/2, row 'Sansonetti et al. (2011)', column A. Primary source as cited by this row is C. J. Sansonetti et al., Phys. Rev. Lett. 107, 023001 (2011).

### sources disagree · `k39.hyperfine_constant.4p1_2_a.allegrini2022_wa`

The first value minus the second is -1066000.0 Hz with a combined uncertainty of 72567.21 Hz (d = -14.68983).

- `k39.hyperfine_constant.4p1_2_a.allegrini2022_wa` printed **27.793(71) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, 'Survey of hyperfine structure measurements in alkali atoms', J. Phys. Chem. Ref. Data (2022) (arXiv:2209.11423v1), Table III, 39K block, row 4 2P1/2, 'w.a.(w.e.e.)' line, column A(MHz).
- `k39.hyperfine_constant.4p1_2_a.banerjee2004` printed **28.859(15) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, 'Survey of hyperfine structure measurements in alkali atoms', J. Phys. Chem. Ref. Data (2022) (arXiv:2209.11423v1), Table III, 39K block, row 4 2P1/2 / Banerjee, Das, and Natarajan (2004), column A(MHz). Primary source as cited by this row is Banerjee, Das, and Natarajan (2004).

### sources disagree · `li7.isotope_shift.2s1_2-2p3_2.das2007.via_brown2013`

The first value minus the second is -1005000.0 Hz with a combined uncertainty of 73925.638 Hz (d = -13.594742).

- `li7.isotope_shift.2s1_2-2p3_2.das2007.via_brown2013` printed **10533.352(68) MHz**. R. C. Brown, S. Wu, J. V. Porto, C. J. Sansonetti, C. E. Simien, S. M. Brewer, J. N. Tan, J. D. Gillaspy, Phys. Rev. A 87, 032504 (2013) (arXiv:1212.2220v3), Table IV, D2 IS, row 'Das'. Primary source as cited by this row is D. Das and V. Natarajan, Phys. Rev. A 75, 052508 (2007).
- `li7.isotope_shift.2s1_2-2p3_2.sansonetti2011.via_brown2013` printed **10534.357(29) MHz**. R. C. Brown, S. Wu, J. V. Porto, C. J. Sansonetti, C. E. Simien, S. M. Brewer, J. N. Tan, J. D. Gillaspy, Phys. Rev. A 87, 032504 (2013) (arXiv:1212.2220v3), Table IV, D2 IS, row 'Sansonetti'. Primary source as cited by this row is C. J. Sansonetti et al., Phys. Rev. Lett. 107, 023001 (2011).

### sources disagree · `yb171f32.isotope_shift.6s2_1s0-6s6p_1p1.das2005.kleinert2016`

The first value minus the second is -2754000.0 Hz with a combined uncertainty of 206155.28 Hz (d = -13.358862).

- `yb171f32.isotope_shift.6s2_1s0-6s6p_1p1.das2005.kleinert2016` printed **832.436 +- 0.050 MHz**. Kleinert et al., Phys. Rev. A 94, 052511 (2016) (arXiv:1609.02218v2), Table III, isotope 171.32, row Ref. [12]. Primary source as cited by this row is Das, Barthwal, Banerjee, Natarajan, Phys. Rev. A 72, 032506 (2005).
- `yb171f32.isotope_shift.6s2_1s0-6s6p_1p1.kleinert2016` printed **835.19 +- 0.20 MHz**. Kleinert et al., Phys. Rev. A 94, 052511 (2016) (arXiv:1609.02218v2), Table III, isotope 171.32, row 'This work'.

### sources disagree · `li7.isotope_shift.2s1_2-2p3_2.brown2013`

The first value minus the second is +941000.00 Hz with a combined uncertainty of 71470.274 Hz (d = +13.166313).

- `li7.isotope_shift.2s1_2-2p3_2.brown2013` printed **10534.293(22) MHz**. R. C. Brown, S. Wu, J. V. Porto, C. J. Sansonetti, C. E. Simien, S. M. Brewer, J. N. Tan, J. D. Gillaspy, Phys. Rev. A 87, 032504 (2013) (arXiv:1212.2220v3), Table IV, D2 IS, 'this work'.
- `li7.isotope_shift.2s1_2-2p3_2.das2007.via_brown2013` printed **10533.352(68) MHz**. R. C. Brown, S. Wu, J. V. Porto, C. J. Sansonetti, C. E. Simien, S. M. Brewer, J. N. Tan, J. D. Gillaspy, Phys. Rev. A 87, 032504 (2013) (arXiv:1212.2220v3), Table IV, D2 IS, row 'Das'. Primary source as cited by this row is D. Das and V. Natarajan, Phys. Rev. A 75, 052508 (2007).

### sources disagree · `rb85.hyperfine_constant.5p1_2.allegrini-barwood91-a`

The first value minus the second is -146000.00 Hz with a combined uncertainty of 11180.34 Hz (d = -13.058637).

- `rb85.hyperfine_constant.5p1_2.allegrini-barwood91-a` printed **120.499(10) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, J. Phys. Chem. Ref. Data 51, 043102 (2022) (arXiv:2209.11423v1), Table IV (85Rb), row 5^2P1/2, column A(MHz), Ref. column 'Barwood, Gill, and Rowley (1991)'. Primary source as cited by this row is G. P. Barwood, P. Gill, W. R. C. Rowley, Appl. Phys. B 53, 142 (1991).
- `rb85.hyperfine_constant.5p1_2.allegrini-das06a-a` printed **120.645(5) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, J. Phys. Chem. Ref. Data 51, 043102 (2022) (arXiv:2209.11423v1), Table IV (85Rb), row 5^2P1/2, column A(MHz), Ref. column 'Das and Natarajan (2006a)'. Primary source as cited by this row is D. Das and V. Natarajan, Eur. Phys. J. D 37, 313 (2006).

### sources disagree · `rb87.hyperfine_constant.7s1_2.allegrini-krishna05-a`

The first value minus the second is -588000.00 Hz with a combined uncertainty of 45398.238 Hz (d = -12.952045).

- `rb87.hyperfine_constant.7s1_2.allegrini-krishna05-a` printed **319.174(45) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, J. Phys. Chem. Ref. Data 51, 043102 (2022) (arXiv:2209.11423v1), Table V (87Rb), row 7^2S1/2, column A(MHz), Ref. column 'Krishna et al. (2005)'. Primary source as cited by this row is Krishna et al. (2005) [full citation not extracted].
- `rb87.hyperfine_constant.7s1_2.allegrini-morgenweg14-a` printed **319.762(6) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, J. Phys. Chem. Ref. Data 51, 043102 (2022) (arXiv:2209.11423v1), Table V (87Rb), row 7^2S1/2, column A(MHz), Ref. column 'Morgenweg, Barmes, and Eikema (2014)'. Primary source as cited by this row is J. Morgenweg, I. Barmes, K. S. E. Eikema, Nat. Phys. 10, 30 (2014).

### sources disagree · `rb87.hyperfine_constant.7s1_2.allegrini-barmes13-a`

The first value minus the second is +577800.00 Hz with a combined uncertainty of 45288.078 Hz (d = +12.758325).

- `rb87.hyperfine_constant.7s1_2.allegrini-barmes13-a` printed **319.7518(51) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, J. Phys. Chem. Ref. Data 51, 043102 (2022) (arXiv:2209.11423v1), Table V (87Rb), row 7^2S1/2, column A(MHz), Ref. column 'Barmes, Witte, and Eikema (2013)'. Primary source as cited by this row is I. Barmes, S. Witte, K. S. E. Eikema, Phys. Rev. Lett. 111, 023007 (2013).
- `rb87.hyperfine_constant.7s1_2.allegrini-krishna05-a` printed **319.174(45) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, J. Phys. Chem. Ref. Data 51, 043102 (2022) (arXiv:2209.11423v1), Table V (87Rb), row 7^2S1/2, column A(MHz), Ref. column 'Krishna et al. (2005)'. Primary source as cited by this row is Krishna et al. (2005) [full citation not extracted].

### sources disagree · `rb87.hyperfine_constant.7s1_2.allegrini-krishna05-a`

The first value minus the second is -573900.00 Hz with a combined uncertainty of 45058.739 Hz (d = -12.736708).

- `rb87.hyperfine_constant.7s1_2.allegrini-krishna05-a` printed **319.174(45) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, J. Phys. Chem. Ref. Data 51, 043102 (2022) (arXiv:2209.11423v1), Table V (87Rb), row 7^2S1/2, column A(MHz), Ref. column 'Krishna et al. (2005)'. Primary source as cited by this row is Krishna et al. (2005) [full citation not extracted].
- `rb87.hyperfine_constant.7s1_2.morzynski2013` printed **319747.9(2.3) kHz**. P. Morzynski et al., Opt. Lett. 38, 4581 (2013) (arXiv:1311.3577v1), Table 3, 87Rb 7S our measurement.

### sources disagree · `yb168.isotope_shift.6s2_1s0-6s6p_1p1.das2005.kleinert2016`

The first value minus the second is -1400000.0 Hz with a combined uncertainty of 120830.46 Hz (d = -11.586482).

- `yb168.isotope_shift.6s2_1s0-6s6p_1p1.das2005.kleinert2016` printed **1887.400 +- 0.050 MHz**. Kleinert et al., Phys. Rev. A 94, 052511 (2016) (arXiv:1609.02218v2), Table III, isotope 168, row Ref. [12]. Primary source as cited by this row is Das, Barthwal, Banerjee, Natarajan, Phys. Rev. A 72, 032506 (2005).
- `yb168.isotope_shift.6s2_1s0-6s6p_1p1.kleinert2016` printed **1888.80 +- 0.11 MHz**. Kleinert et al., Phys. Rev. A 94, 052511 (2016) (arXiv:1609.02218v2), Table III, isotope 168, row 'This work'.

### sources disagree · `cs133.hyperfine_constant.9s_2s1_2.a.jin2013`

The first value minus the second is +151000.00 Hz with a combined uncertainty of 13341.664 Hz (d = +11.317929).

- `cs133.hyperfine_constant.9s_2s1_2.a.jin2013` printed **110.150(13) MHz**. Allegrini, Arimondo, and Orozco, J. Phys. Chem. Ref. Data 51, 043102 (2022) (arXiv:2209.11423v1), Table VII (Measured A and B values for 133Cs), row 92S1/2, ref. Jin et al., Chin. Phys. Lett. 30, 103201 (2013). Primary source as cited by this row is Jin et al., Chin. Phys. Lett. 30, 103201 (2013).
- `cs133.hyperfine_constant.9s_2s1_2.a.morgenweg2014` printed **109.999(3) MHz**. Allegrini, Arimondo, and Orozco, J. Phys. Chem. Ref. Data 51, 043102 (2022) (arXiv:2209.11423v1), Table VII (Measured A and B values for 133Cs), row 92S1/2, ref. Morgenweg, Barmes, and Eikema, Nat. Phys. 10, 30 (2014). Primary source as cited by this row is Morgenweg, Barmes, and Eikema, Nat. Phys. 10, 30 (2014).

### sources disagree · `rb87.hyperfine_constant.7s1_2.allegrini-chui05-a`

The first value minus the second is +585000.00 Hz with a combined uncertainty of 53000 Hz (d = +11.037736).

- `rb87.hyperfine_constant.7s1_2.allegrini-chui05-a` printed **319.759(28) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, J. Phys. Chem. Ref. Data 51, 043102 (2022) (arXiv:2209.11423v1), Table V (87Rb), row 7^2S1/2, column A(MHz), Ref. column 'Chui et al. (2005)'. Primary source as cited by this row is H.-C. Chui, M.-S. Ko, Y.-W. Liu, J.-T. Shy, J.-L. Peng, H. Ahn, Opt. Lett. 30, 842 (2005).
- `rb87.hyperfine_constant.7s1_2.allegrini-krishna05-a` printed **319.174(45) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, J. Phys. Chem. Ref. Data 51, 043102 (2022) (arXiv:2209.11423v1), Table V (87Rb), row 7^2S1/2, column A(MHz), Ref. column 'Krishna et al. (2005)'. Primary source as cited by this row is Krishna et al. (2005) [full citation not extracted].

### sources disagree · `yb174.transition_frequency.6s2_1s0-6s6p_1p1.das2005.kleinert2016`

The first value minus the second is -6.6223900e+8 Hz with a combined uncertainty of 60000030 Hz (d = -11.037311).

- `yb174.transition_frequency.6s2_1s0-6s6p_1p1.das2005.kleinert2016` printed **751 525 987.761(60) MHz**. Kleinert et al., Phys. Rev. A 94, 052511 (2016) (arXiv:1609.02218v2), Table VII row Yb-174 Ref. [12]. Primary source as cited by this row is Das, Barthwal, Banerjee, Natarajan, Phys. Rev. A 72, 032506 (2005).
- `yb174.transition_frequency.6s2_1s0-6s6p_1p1.nizamani2010.kleinert2016` printed **751 526 650(60) MHz**. Kleinert et al., Phys. Rev. A 94, 052511 (2016) (arXiv:1609.02218v2), Table VII row Yb-174 Ref. [10]. Primary source as cited by this row is Nizamani, McLoughlin, Hensinger, Phys. Rev. A 82, 043408 (2010).

### sources disagree · `na23.hyperfine_constant.3p1_2.allegrini-griffith1977`

The first value minus the second is +121500.00 Hz with a combined uncertainty of 11180.34 Hz (d = +10.86729).

- `na23.hyperfine_constant.3p1_2.allegrini-griffith1977` printed **94.47(1) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, J. Phys. Chem. Ref. Data 51, 043102 (2022) (arXiv:2209.11423v1), Table II (Measured A and B values for 23Na), row 3^2P1/2, J. A. R. Griffith, G. R. Isaak, R. New, M. P. Ralls, C. P. van Zyl, J. Phys. B 10, L91 (1977). Primary source as cited by this row is J. A. R. Griffith, G. R. Isaak, R. New, M. P. Ralls, C. P. van Zyl, J. Phys. B 10, L91 (1977).
- `na23.hyperfine_constant.3p1_2.das2008` printed **94.3485(50) MHz**. D. Das and V. Natarajan, J. Phys. B 41, 035001 (2008) (arXiv:0711.0067v1), Table 5, 23Na 3P1/2 row, A.

### sources disagree · `ba138+.reduced_e1.5d_5_2-6p_3_2.dutta2016`

The first value minus the second is +0.0447 e a₀ with a combined uncertainty of 0.0042201896 e a₀ (d = +10.591941).

- `ba138+.reduced_e1.5d_5_2-6p_3_2.dutta2016` printed **4.1475 +- 0.0034 a.u.**. Dutta et al., Sci. Rep. 6, 29772 (2016) (arXiv:1604.01488v2), Table II, 'This work' rows.
- `ba138+.reduced_e1.5d_5_2-6p_3_2.zhang2020` printed **4.1028(25) a.u.**. Zhang et al., Phys. Rev. A 101, 062515 (2020) (arXiv:2003.02263v1), Sec. V, Eq. (6a).

### sources disagree · `rb85.hyperfine_constant.5p1_2.allegrini-das06a-a`

The first value minus the second is +145000.00 Hz with a combined uncertainty of 13928.388 Hz (d = +10.410393).

- `rb85.hyperfine_constant.5p1_2.allegrini-das06a-a` printed **120.645(5) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, J. Phys. Chem. Ref. Data 51, 043102 (2022) (arXiv:2209.11423v1), Table IV (85Rb), row 5^2P1/2, column A(MHz), Ref. column 'Das and Natarajan (2006a)'. Primary source as cited by this row is D. Das and V. Natarajan, Eur. Phys. J. D 37, 313 (2006).
- `rb85.hyperfine_constant.5p1_2.allegrini-maric08-a` printed **120.500(13) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, J. Phys. Chem. Ref. Data 51, 043102 (2022) (arXiv:2209.11423v1), Table IV (85Rb), row 5^2P1/2, column A(MHz), Ref. column 'Maric, McFerran, and Luiten (2008)'. Primary source as cited by this row is M. Maric, J. J. McFerran, A. N. Luiten, Phys. Rev. A 77, 032502 (2008).

### sources disagree · `rb85.hyperfine_constant.5p3_2.allegrini-barwood91-b`

The first value minus the second is -315400.00 Hz with a combined uncertainty of 31384.869 Hz (d = -10.049429).

- `rb85.hyperfine_constant.5p3_2.allegrini-barwood91-b` printed **25.693(31) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, J. Phys. Chem. Ref. Data 51, 043102 (2022) (arXiv:2209.11423v1), Table IV (85Rb), row 5^2P3/2, column B(MHz), Ref. column 'Barwood, Gill, and Rowley (1991)'. Primary source as cited by this row is G. P. Barwood, P. Gill, W. R. C. Rowley, Appl. Phys. B 53, 142 (1991).
- `rb85.hyperfine_constant.5p3_2.allegrini-das08-b` printed **26.0084(49) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, J. Phys. Chem. Ref. Data 51, 043102 (2022) (arXiv:2209.11423v1), Table IV (85Rb), row 5^2P3/2, column B(MHz), Ref. column 'Das and Natarajan (2008)'. Primary source as cited by this row is D. Das and V. Natarajan, J. Phys. B 41, 035001 (2008).

### sources disagree · `li7.fine_structure_interval.2p.sansonetti2011.via_brown2013`

The first value minus the second is +1023000.0 Hz with a combined uncertainty of 111986.61 Hz (d = +9.135021).

- `li7.fine_structure_interval.2p.sansonetti2011.via_brown2013` printed **10053.393(21) MHz**. R. C. Brown, S. Wu, J. V. Porto, C. J. Sansonetti, C. E. Simien, S. M. Brewer, J. N. Tan, J. D. Gillaspy, Phys. Rev. A 87, 032504 (2013) (arXiv:1212.2220v3), Table III, 7Li 2p 2P fs, row 'Sansonetti [ref]'. Primary source as cited by this row is C. J. Sansonetti et al., Phys. Rev. Lett. 107, 023001 (2011).
- `li7.fine_structure_interval.2p.walls2003.via_brown2013` printed **10052.37(11) MHz**. R. C. Brown, S. Wu, J. V. Porto, C. J. Sansonetti, C. E. Simien, S. M. Brewer, J. N. Tan, J. D. Gillaspy, Phys. Rev. A 87, 032504 (2013) (arXiv:1212.2220v3), Table III, 7Li 2p 2P fs, row 'Walls [ref]'. Primary source as cited by this row is J. Walls, R. Ashby, J. J. Clarke, B. Lu, W. A. van Wijngaarden, Eur. Phys. J. D 22, 159 (2003).

### sources disagree · `cs133.hyperfine_constant.6p_2p1_2.a.das2006b`

The first value minus the second is -17400.000 Hz with a combined uncertainty of 1920.9373 Hz (d = -9.0580782).

- `cs133.hyperfine_constant.6p_2p1_2.a.das2006b` printed **291.9135(15) MHz**. Allegrini, Arimondo, and Orozco, J. Phys. Chem. Ref. Data 51, 043102 (2022) (arXiv:2209.11423v1), Table VII (Measured A and B values for 133Cs), row 62P1/2, ref. Das and Natarajan, J. Phys. B 39, 2013 (2006). Primary source as cited by this row is Das and Natarajan, J. Phys. B 39, 2013 (2006).
- `cs133.hyperfine_constant.6p_2p1_2.a.gerginov2006` printed **291.9309(12) MHz**. Allegrini, Arimondo, and Orozco, J. Phys. Chem. Ref. Data 51, 043102 (2022) (arXiv:2209.11423v1), Table VII (Measured A and B values for 133Cs), row 62P1/2, ref. Gerginov et al., Phys. Rev. A 73, 032504 (2006). Primary source as cited by this row is Gerginov et al., Phys. Rev. A 73, 032504 (2006).

### sources disagree · `li6.fine_structure_interval.2p.noble2006.via_brown2013`

The first value minus the second is +920000.00 Hz with a combined uncertainty of 103831.59 Hz (d = +8.8605015).

- `li6.fine_structure_interval.2p.noble2006.via_brown2013` printed **10052.964(50) MHz**. R. C. Brown, S. Wu, J. V. Porto, C. J. Sansonetti, C. E. Simien, S. M. Brewer, J. N. Tan, J. D. Gillaspy, Phys. Rev. A 87, 032504 (2013) (arXiv:1212.2220v3), Table III, 6Li 2p 2P fs, row 'Noble [ref]'. Primary source as cited by this row is G. A. Noble, B. E. Schultz, H. Ming, W. A. van Wijngaarden, Phys. Rev. A 74, 012502 (2006).
- `li6.fine_structure_interval.2p.walls2003.via_brown2013` printed **10052.044(91) MHz**. R. C. Brown, S. Wu, J. V. Porto, C. J. Sansonetti, C. E. Simien, S. M. Brewer, J. N. Tan, J. D. Gillaspy, Phys. Rev. A 87, 032504 (2013) (arXiv:1212.2220v3), Table III, 6Li 2p 2P fs, row 'Walls [ref]'. Primary source as cited by this row is J. Walls, R. Ashby, J. J. Clarke, B. Lu, W. A. van Wijngaarden, Eur. Phys. J. D 22, 159 (2003).

### sources disagree · `cs133.hyperfine_constant.6d_2d3_2.b.chen2018`

The first value minus the second is +224000.00 Hz with a combined uncertainty of 26000 Hz (d = +8.6153846).

- `cs133.hyperfine_constant.6d_2d3_2.b.chen2018` printed **-0.136(24) MHz**. Allegrini, Arimondo, and Orozco, J. Phys. Chem. Ref. Data 51, 043102 (2022) (arXiv:2209.11423v1), Table VII (Measured A and B values for 133Cs), row 62D3/2, ref. Chen, Chang, and Cheng, Opt. Lett. 43, 1954 (2018). Primary source as cited by this row is Chen, Chang, and Cheng, Opt. Lett. 43, 1954 (2018).
- `cs133.hyperfine_constant.6d_2d3_2.b.cheng2017` printed **-0.36(1) MHz**. Allegrini, Arimondo, and Orozco, J. Phys. Chem. Ref. Data 51, 043102 (2022) (arXiv:2209.11423v1), Table VII (Measured A and B values for 133Cs), row 62D3/2, ref. Cheng et al., Opt. Express 25, 2752 (2017). Primary source as cited by this row is Cheng et al., Opt. Express 25, 2752 (2017).

### sources disagree · `cs133.hyperfine_constant.6p_2p1_2.a.das2006b`

The first value minus the second is -15500.000 Hz with a combined uncertainty of 1802.7756 Hz (d = -8.597853).

- `cs133.hyperfine_constant.6p_2p1_2.a.das2006b` printed **291.9135(15) MHz**. Allegrini, Arimondo, and Orozco, J. Phys. Chem. Ref. Data 51, 043102 (2022) (arXiv:2209.11423v1), Table VII (Measured A and B values for 133Cs), row 62P1/2, ref. Das and Natarajan, J. Phys. B 39, 2013 (2006). Primary source as cited by this row is Das and Natarajan, J. Phys. B 39, 2013 (2006).
- `cs133.hyperfine_constant.6p_2p1_2.a.truong2015` printed **291.929(1) MHz**. Allegrini, Arimondo, and Orozco, J. Phys. Chem. Ref. Data 51, 043102 (2022) (arXiv:2209.11423v1), Table VII (Measured A and B values for 133Cs), row 62P1/2, ref. Truong, Anstie, May, Stace, and Luiten, Nat. Commun. 6, 8345 (2015). Primary source as cited by this row is Truong, Anstie, May, Stace, and Luiten, Nat. Commun. 6, 8345 (2015).

### sources disagree · `li7.fine_structure_interval.2p.brown2013`

The first value minus the second is +940000.00 Hz with a combined uncertainty of 111305.88 Hz (d = +8.4451959).

- `li7.fine_structure_interval.2p.brown2013` printed **10053.310(17) MHz**. R. C. Brown, S. Wu, J. V. Porto, C. J. Sansonetti, C. E. Simien, S. M. Brewer, J. N. Tan, J. D. Gillaspy, Phys. Rev. A 87, 032504 (2013) (arXiv:1212.2220v3), Table III, 7Li 2p 2P fs, 'this work'.
- `li7.fine_structure_interval.2p.walls2003.via_brown2013` printed **10052.37(11) MHz**. R. C. Brown, S. Wu, J. V. Porto, C. J. Sansonetti, C. E. Simien, S. M. Brewer, J. N. Tan, J. D. Gillaspy, Phys. Rev. A 87, 032504 (2013) (arXiv:1212.2220v3), Table III, 7Li 2p 2P fs, row 'Walls [ref]'. Primary source as cited by this row is J. Walls, R. Ashby, J. J. Clarke, B. Lu, W. A. van Wijngaarden, Eur. Phys. J. D 22, 159 (2003).

### sources disagree · `rb85.hyperfine_constant.5p3_2.allegrini-barwood91-b`

The first value minus the second is -318000.00 Hz with a combined uncertainty of 38013.156 Hz (d = -8.3655249).

- `rb85.hyperfine_constant.5p3_2.allegrini-barwood91-b` printed **25.693(31) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, J. Phys. Chem. Ref. Data 51, 043102 (2022) (arXiv:2209.11423v1), Table IV (85Rb), row 5^2P3/2, column B(MHz), Ref. column 'Barwood, Gill, and Rowley (1991)'. Primary source as cited by this row is G. P. Barwood, P. Gill, W. R. C. Rowley, Appl. Phys. B 53, 142 (1991).
- `rb85.hyperfine_constant.5p3_2.allegrini-rapol03-b` printed **26.011(22) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, J. Phys. Chem. Ref. Data 51, 043102 (2022) (arXiv:2209.11423v1), Table IV (85Rb), row 5^2P3/2, column B(MHz), Ref. column 'Rapol, Krishna, and Natarajan (2003)'. Primary source as cited by this row is U. D. Rapol, A. Krishna, V. Natarajan, Eur. Phys. J. D 23, 185 (2003).

### sources disagree · `li6.fine_structure_interval.2p.das2007.via_brown2013`

The first value minus the second is +818000.00 Hz with a combined uncertainty of 99809.819 Hz (d = +8.1955864).

- `li6.fine_structure_interval.2p.das2007.via_brown2013` printed **10052.862(41) MHz**. R. C. Brown, S. Wu, J. V. Porto, C. J. Sansonetti, C. E. Simien, S. M. Brewer, J. N. Tan, J. D. Gillaspy, Phys. Rev. A 87, 032504 (2013) (arXiv:1212.2220v3), Table III, 6Li 2p 2P fs, row 'Das [ref]'. Primary source as cited by this row is D. Das and V. Natarajan, Phys. Rev. A 75, 052508 (2007).
- `li6.fine_structure_interval.2p.walls2003.via_brown2013` printed **10052.044(91) MHz**. R. C. Brown, S. Wu, J. V. Porto, C. J. Sansonetti, C. E. Simien, S. M. Brewer, J. N. Tan, J. D. Gillaspy, Phys. Rev. A 87, 032504 (2013) (arXiv:1212.2220v3), Table III, 6Li 2p 2P fs, row 'Walls [ref]'. Primary source as cited by this row is J. Walls, R. Ashby, J. J. Clarke, B. Lu, W. A. van Wijngaarden, Eur. Phys. J. D 22, 159 (2003).

### sources disagree · `li6.fine_structure_interval.2p.li2020`

The first value minus the second is +736400.00 Hz with a combined uncertainty of 91017.8 Hz (d = +8.0907251).

- `li6.fine_structure_interval.2p.li2020` printed **10 052.780 4 (18) MHz**. R. Li, Y. Wu, Y. Rui, B. Li, Y. Jiang, L. Ma, H. Wu, Phys. Rev. Lett. 124, 063002 (2020) (doi:10.1103/PhysRevLett.124.063002 (published PDF, faculty.ecnu.edu.cn copy)), abstract; text p. 063002-5 'Our measurement is 10 052.780 4 (18) MHz'.
- `li6.fine_structure_interval.2p.walls2003.via_brown2013` printed **10052.044(91) MHz**. R. C. Brown, S. Wu, J. V. Porto, C. J. Sansonetti, C. E. Simien, S. M. Brewer, J. N. Tan, J. D. Gillaspy, Phys. Rev. A 87, 032504 (2013) (arXiv:1212.2220v3), Table III, 6Li 2p 2P fs, row 'Walls [ref]'. Primary source as cited by this row is J. Walls, R. Ashby, J. J. Clarke, B. Lu, W. A. van Wijngaarden, Eur. Phys. J. D 22, 159 (2003).

### sources disagree · `li6.fine_structure_interval.2p.sansonetti2011.via_brown2013`

The first value minus the second is +755000.00 Hz with a combined uncertainty of 93621.579 Hz (d = +8.0643801).

- `li6.fine_structure_interval.2p.sansonetti2011.via_brown2013` printed **10052.799(22) MHz**. R. C. Brown, S. Wu, J. V. Porto, C. J. Sansonetti, C. E. Simien, S. M. Brewer, J. N. Tan, J. D. Gillaspy, Phys. Rev. A 87, 032504 (2013) (arXiv:1212.2220v3), Table III, 6Li 2p 2P fs, row 'Sansonetti [ref]'. Primary source as cited by this row is C. J. Sansonetti et al., Phys. Rev. Lett. 107, 023001 (2011).
- `li6.fine_structure_interval.2p.walls2003.via_brown2013` printed **10052.044(91) MHz**. R. C. Brown, S. Wu, J. V. Porto, C. J. Sansonetti, C. E. Simien, S. M. Brewer, J. N. Tan, J. D. Gillaspy, Phys. Rev. A 87, 032504 (2013) (arXiv:1212.2220v3), Table III, 6Li 2p 2P fs, row 'Walls [ref]'. Primary source as cited by this row is J. Walls, R. Ashby, J. J. Clarke, B. Lu, W. A. van Wijngaarden, Eur. Phys. J. D 22, 159 (2003).

### sources disagree · `rb85.hyperfine_constant.5p3_2.allegrini-banerjee03-b`

The first value minus the second is +320000.00 Hz with a combined uncertainty of 39824.616 Hz (d = +8.0352314).

- `rb85.hyperfine_constant.5p3_2.allegrini-banerjee03-b` printed **26.013(25) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, J. Phys. Chem. Ref. Data 51, 043102 (2022) (arXiv:2209.11423v1), Table IV (85Rb), row 5^2P3/2, column B(MHz), Ref. column 'Banerjee, Das, and Natarajan (2003)'. Primary source as cited by this row is A. Banerjee, D. Das, V. Natarajan, Opt. Lett. 28, 1579 (2003).
- `rb85.hyperfine_constant.5p3_2.allegrini-barwood91-b` printed **25.693(31) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, J. Phys. Chem. Ref. Data 51, 043102 (2022) (arXiv:2209.11423v1), Table IV (85Rb), row 5^2P3/2, column B(MHz), Ref. column 'Barwood, Gill, and Rowley (1991)'. Primary source as cited by this row is G. P. Barwood, P. Gill, W. R. C. Rowley, Appl. Phys. B 53, 142 (1991).

### sources disagree · `li6.fine_structure_interval.2p.brown2013`

The first value minus the second is +735000.00 Hz with a combined uncertainty of 92574.294 Hz (d = +7.939569).

- `li6.fine_structure_interval.2p.brown2013` printed **10052.779(17) MHz**. R. C. Brown, S. Wu, J. V. Porto, C. J. Sansonetti, C. E. Simien, S. M. Brewer, J. N. Tan, J. D. Gillaspy, Phys. Rev. A 87, 032504 (2013) (arXiv:1212.2220v3), Table III, 6Li 2p 2P fs, 'this work'.
- `li6.fine_structure_interval.2p.walls2003.via_brown2013` printed **10052.044(91) MHz**. R. C. Brown, S. Wu, J. V. Porto, C. J. Sansonetti, C. E. Simien, S. M. Brewer, J. N. Tan, J. D. Gillaspy, Phys. Rev. A 87, 032504 (2013) (arXiv:1212.2220v3), Table III, 6Li 2p 2P fs, row 'Walls [ref]'. Primary source as cited by this row is J. Walls, R. Ashby, J. J. Clarke, B. Lu, W. A. van Wijngaarden, Eur. Phys. J. D 22, 159 (2003).

### sources disagree · `yb173f52.isotope_shift.6s2_1s0-6s6p_1p1.das2005.kleinert2016`

The first value minus the second is -2638000.0 Hz with a combined uncertainty of 333766.39 Hz (d = -7.9037318).

- `yb173f52.isotope_shift.6s2_1s0-6s6p_1p1.das2005.kleinert2016` printed **-253.418 +- 0.050 MHz**. Kleinert et al., Phys. Rev. A 94, 052511 (2016) (arXiv:1609.02218v2), Table III, isotope 173.52, row Ref. [12]. Primary source as cited by this row is Das, Barthwal, Banerjee, Natarajan, Phys. Rev. A 72, 032506 (2005).
- `yb173f52.isotope_shift.6s2_1s0-6s6p_1p1.kleinert2016` printed **-250.78 +- 0.33 MHz**. Kleinert et al., Phys. Rev. A 94, 052511 (2016) (arXiv:1609.02218v2), Table III, isotope 173.52, row 'This work'.

### sources disagree · `rb87.hyperfine_constant.4d5_2.allegrini-leemoon15-b`

The first value minus the second is +467000.00 Hz with a combined uncertainty of 60033.324 Hz (d = +7.7790129).

- `rb87.hyperfine_constant.4d5_2.allegrini-leemoon15-b` printed **4.112(52) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, J. Phys. Chem. Ref. Data 51, 043102 (2022) (arXiv:2209.11423v1), Table V (87Rb), row 4^2D5/2, column B(MHz), Ref. column 'Lee and Moon (2015)'. Primary source as cited by this row is W.-K. Lee and H. S. Moon, Phys. Rev. A 92, 012501 (2015).
- `rb87.hyperfine_constant.4d5_2.allegrini-wang14b-b` printed **3.645(30) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, J. Phys. Chem. Ref. Data 51, 043102 (2022) (arXiv:2209.11423v1), Table V (87Rb), row 4^2D5/2, column B(MHz), Ref. column 'Wang et al. (2014b)'. Primary source as cited by this row is J. Wang, H.-F. Liu, G. Yang, B.-D. Yang, J.-M. Wang, Phys. Rev. A 90, 052505 (2014).

### sources disagree · `cs133.hyperfine_constant.6p_2p3_2.a.das2005`

The first value minus the second is -6640.0000 Hz with a combined uncertainty of 890.22469 Hz (d = -7.4587911).

- `cs133.hyperfine_constant.6p_2p3_2.a.das2005` printed **50.28163(86) MHz**. Allegrini, Arimondo, and Orozco, J. Phys. Chem. Ref. Data 51, 043102 (2022) (arXiv:2209.11423v1), Table VII (Measured A and B values for 133Cs), row 62P3/2, ref. Das and Natarajan, Europhys. Lett. 72, 740 (2005). Primary source as cited by this row is Das and Natarajan, Europhys. Lett. 72, 740 (2005).
- `cs133.hyperfine_constant.6p_2p3_2.a.gerginov2003` printed **50.28827(23) MHz**. Allegrini, Arimondo, and Orozco, J. Phys. Chem. Ref. Data 51, 043102 (2022) (arXiv:2209.11423v1), Table VII (Measured A and B values for 133Cs), row 62P3/2, ref. Gerginov, Derevianko, and Tanner, Phys. Rev. Lett. 91, 072501 (2003). Primary source as cited by this row is Gerginov, Derevianko, and Tanner, Phys. Rev. Lett. 91, 072501 (2003).

### sources disagree · `li7.hyperfine_splitting.3s1_2.bushaw2003.via_kumar2017`

The first value minus the second is -3148000.0 Hz with a combined uncertainty of 430562.42 Hz (d = -7.3113673).

- `li7.hyperfine_splitting.3s1_2.bushaw2003.via_kumar2017` printed **186.212(22) MHz**. P. Kumar and V. Natarajan, Sci. Rep. 7, 13204 (2017) (doi:10.1038/s41598-017-13531-9 (PMC5643324 HTML)), Introduction: 'the value from the latter is 186.212(22) MHz'. Primary source as cited by this row is B. A. Bushaw, W. Noertershaeuser, G. Ewald, A. Dax, G. W. F. Drake, Phys. Rev. Lett. 91, 043004 (2003).
- `li7.hyperfine_splitting.3s1_2.stevens1995.via_kumar2017` printed **189.36(43) MHz**. P. Kumar and V. Natarajan, Sci. Rep. 7, 13204 (2017) (doi:10.1038/s41598-017-13531-9 (PMC5643324 HTML)), Introduction: 'The value from the former is 189.36(43) MHz'. Primary source as cited by this row is G. D. Stevens, C.-H. Iu, S. Williams, T. Bergeman, H. Metcalf, Phys. Rev. A 51, 2866 (1995).

### sources disagree · `li7.hyperfine_splitting.3s1_2.kumar2017`

The first value minus the second is -3170000.0 Hz with a combined uncertainty of 441474.8 Hz (d = -7.1804778).

- `li7.hyperfine_splitting.3s1_2.kumar2017` printed **186.19(10) MHz**. P. Kumar and V. Natarajan, Sci. Rep. 7, 13204 (2017) (doi:10.1038/s41598-017-13531-9 (PMC5643324 HTML)), Introduction and 'Measurement' section: 'yields the HFS as 186.19(10) MHz'.
- `li7.hyperfine_splitting.3s1_2.stevens1995.via_kumar2017` printed **189.36(43) MHz**. P. Kumar and V. Natarajan, Sci. Rep. 7, 13204 (2017) (doi:10.1038/s41598-017-13531-9 (PMC5643324 HTML)), Introduction: 'The value from the former is 189.36(43) MHz'. Primary source as cited by this row is G. D. Stevens, C.-H. Iu, S. Williams, T. Bergeman, H. Metcalf, Phys. Rev. A 51, 2866 (1995).

### sources disagree · `li7.hyperfine_constant.3s1_2.a.noertershaeuser2011`

The first value minus the second is -1577000.0 Hz with a combined uncertainty of 220274.83 Hz (d = -7.1592384).

- `li7.hyperfine_constant.3s1_2.a.noertershaeuser2011` printed **93.103(11) MHz**. W. Noertershaeuser et al., Phys. Rev. A 83, 012516 (2011) (arXiv:1009.0393v2), Table X, row A3s, column 7Li.
- `li7.hyperfine_constant.3s1_2.a.stevens1995.via_allegrini2022` printed **94.68(22) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, 'Survey of hyperfine structure measurements in alkali atoms', J. Phys. Chem. Ref. Data (in press per arXiv v1, 2022) (arXiv:2209.11423v1), Table I, 7Li block, state 3 2S1/2, row 'Stevens et al. (1995)', column A. Primary source as cited by this row is G. D. Stevens, C.-H. Iu, S. Williams, T. Bergeman, H. Metcalf, Phys. Rev. A 51, 2866 (1995).

### sources disagree · `yb173f72.isotope_shift.6s2_1s0-6s6p_1p1.das2005.kleinert2016`

The first value minus the second is -1764000.0 Hz with a combined uncertainty of 246446.75 Hz (d = -7.1577329).

- `yb173f72.isotope_shift.6s2_1s0-6s6p_1p1.das2005.kleinert2016` printed **587.986 +- 0.056 MHz**. Kleinert et al., Phys. Rev. A 94, 052511 (2016) (arXiv:1609.02218v2), Table III, isotope 173.72, row Ref. [12]. Primary source as cited by this row is Das, Barthwal, Banerjee, Natarajan, Phys. Rev. A 72, 032506 (2005).
- `yb173f72.isotope_shift.6s2_1s0-6s6p_1p1.kleinert2016` printed **589.75 +- 0.24 MHz**. Kleinert et al., Phys. Rev. A 94, 052511 (2016) (arXiv:1609.02218v2), Table III, isotope 173.72, row 'This work'.

### sources disagree · `li7.hyperfine_constant.3s1_2.a.stevens1995.via_allegrini2022`

The first value minus the second is +1575000.0 Hz with a combined uncertainty of 220111.34 Hz (d = +7.1554697).

- `li7.hyperfine_constant.3s1_2.a.stevens1995.via_allegrini2022` printed **94.68(22) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, 'Survey of hyperfine structure measurements in alkali atoms', J. Phys. Chem. Ref. Data (in press per arXiv v1, 2022) (arXiv:2209.11423v1), Table I, 7Li block, state 3 2S1/2, row 'Stevens et al. (1995)', column A. Primary source as cited by this row is G. D. Stevens, C.-H. Iu, S. Williams, T. Bergeman, H. Metcalf, Phys. Rev. A 51, 2866 (1995).
- `li7.hyperfine_constant.3s1_2.a.wavg.allegrini2022` printed **93.105(7) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, 'Survey of hyperfine structure measurements in alkali atoms', J. Phys. Chem. Ref. Data (in press per arXiv v1, 2022) (arXiv:2209.11423v1), Table I, 7Li block, state 3 2S1/2, row 'See text. w.a.', column A.

### sources disagree · `li7.hyperfine_constant.3s1_2.a.bushaw2003.via_allegrini2022`

The first value minus the second is -1574000.0 Hz with a combined uncertainty of 220274.83 Hz (d = -7.145619).

- `li7.hyperfine_constant.3s1_2.a.bushaw2003.via_allegrini2022` printed **93.106(11) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, 'Survey of hyperfine structure measurements in alkali atoms', J. Phys. Chem. Ref. Data (in press per arXiv v1, 2022) (arXiv:2209.11423v1), Table I, 7Li block, state 3 2S1/2, row 'Bushaw et al. (2003)', column A. Primary source as cited by this row is B. A. Bushaw, W. Noertershaeuser, G. Ewald, A. Dax, G. W. F. Drake, Phys. Rev. Lett. 91, 043004 (2003).
- `li7.hyperfine_constant.3s1_2.a.stevens1995.via_allegrini2022` printed **94.68(22) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, 'Survey of hyperfine structure measurements in alkali atoms', J. Phys. Chem. Ref. Data (in press per arXiv v1, 2022) (arXiv:2209.11423v1), Table I, 7Li block, state 3 2S1/2, row 'Stevens et al. (1995)', column A. Primary source as cited by this row is G. D. Stevens, C.-H. Iu, S. Williams, T. Bergeman, H. Metcalf, Phys. Rev. A 51, 2866 (1995).

### sources disagree · `li7.hyperfine_constant.3s1_2.a.ewald2004.via_allegrini2022`

The first value minus the second is -1563000.0 Hz with a combined uncertainty of 221415.9 Hz (d = -7.0591137).

- `li7.hyperfine_constant.3s1_2.a.ewald2004.via_allegrini2022` printed **93.117(25) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, 'Survey of hyperfine structure measurements in alkali atoms', J. Phys. Chem. Ref. Data (in press per arXiv v1, 2022) (arXiv:2209.11423v1), Table I, 7Li block, state 3 2S1/2, row 'Ewald et al. (2004)', column A. Primary source as cited by this row is G. Ewald et al., Phys. Rev. Lett. 93, 113002 (2004).
- `li7.hyperfine_constant.3s1_2.a.stevens1995.via_allegrini2022` printed **94.68(22) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, 'Survey of hyperfine structure measurements in alkali atoms', J. Phys. Chem. Ref. Data (in press per arXiv v1, 2022) (arXiv:2209.11423v1), Table I, 7Li block, state 3 2S1/2, row 'Stevens et al. (1995)', column A. Primary source as cited by this row is G. D. Stevens, C.-H. Iu, S. Williams, T. Bergeman, H. Metcalf, Phys. Rev. A 51, 2866 (1995).

### sources disagree · `ca40+.transition_frequency.4s_2s1_2-3d_2d5_2.chwalla2009`

The first value minus the second is -7.21 Hz with a combined uncertainty of 1.0261092 Hz (d = -7.0265429).

- `ca40+.transition_frequency.4s_2s1_2-3d_2d5_2.chwalla2009` printed **411 042 129 776 393.2(1.0) Hz**. Chwalla et al., Phys. Rev. Lett. 102, 023002 (2009) (arXiv:0806.1414v1), Abstract; p.3 text and Table I (total error 1.0 Hz).
- `ca40+.transition_frequency.4s_2s1_2-3d_2d5_2.huang2020_a` printed **411 042 129 776 400.41(0.23) Hz**. Margolis, Panfilo, Petit, Oates, Ido, Bize, Metrologia 61, 035005 (2024) (CIPM recommended values of standard frequencies: 2021 update) (arXiv:2401.14537v1), Table 2 or Table 4, nu13 40Ca+, label q88, reference [87]. Primary source as cited by this row is Huang et al., Phys. Rev. A 102, 050802 (2020) (Geopotential measurement with a robust, transportable Ca+ optical clock).

### sources disagree · `ca40+.transition_frequency.4s_2s1_2-3d_2d5_2.chwalla2009`

The first value minus the second is -7.01 Hz with a combined uncertainty of 1.0007997 Hz (d = -7.0043987).

- `ca40+.transition_frequency.4s_2s1_2-3d_2d5_2.chwalla2009` printed **411 042 129 776 393.2(1.0) Hz**. Chwalla et al., Phys. Rev. Lett. 102, 023002 (2009) (arXiv:0806.1414v1), Abstract; p.3 text and Table I (total error 1.0 Hz).
- `ca40+.transition_frequency.4s_2s1_2-3d_2d5_2.sokolik2026` printed **411042129776400.21(4) Hz**. Sokolik, Ozeri, Akerman, arXiv:2602.05626 (2026), 'Direct comparison of multi-ion optical clocks based on 40Ca+ and 88Sr+' (arXiv:2602.05626v1), p.4 text 'nu_Ca+ = 411042129776400.21(4) Hz'.

### sources disagree · `li7.isotope_shift.2s1_2-2p3_2.das2007.via_brown2013`

The first value minus the second is -842000.00 Hz with a combined uncertainty of 124257.8 Hz (d = -6.7762348).

- `li7.isotope_shift.2s1_2-2p3_2.das2007.via_brown2013` printed **10533.352(68) MHz**. R. C. Brown, S. Wu, J. V. Porto, C. J. Sansonetti, C. E. Simien, S. M. Brewer, J. N. Tan, J. D. Gillaspy, Phys. Rev. A 87, 032504 (2013) (arXiv:1212.2220v3), Table IV, D2 IS, row 'Das'. Primary source as cited by this row is D. Das and V. Natarajan, Phys. Rev. A 75, 052508 (2007).
- `li7.isotope_shift.2s1_2-2p3_2.noble2006.via_brown2013` printed **10534.194(104) MHz**. R. C. Brown, S. Wu, J. V. Porto, C. J. Sansonetti, C. E. Simien, S. M. Brewer, J. N. Tan, J. D. Gillaspy, Phys. Rev. A 87, 032504 (2013) (arXiv:1212.2220v3), Table IV, D2 IS, row 'Noble'. Primary source as cited by this row is G. A. Noble, B. E. Schultz, H. Ming, W. A. van Wijngaarden, Phys. Rev. A 74, 012502 (2006).

### sources disagree · `rb87.hyperfine_constant.7s1_2.allegrini-krishna05-a`

The first value minus the second is -528000.00 Hz with a combined uncertainty of 79056.942 Hz (d = -6.6787304).

- `rb87.hyperfine_constant.7s1_2.allegrini-krishna05-a` printed **319.174(45) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, J. Phys. Chem. Ref. Data 51, 043102 (2022) (arXiv:2209.11423v1), Table V (87Rb), row 7^2S1/2, column A(MHz), Ref. column 'Krishna et al. (2005)'. Primary source as cited by this row is Krishna et al. (2005) [full citation not extracted].
- `rb87.hyperfine_constant.7s1_2.allegrini-marian05-a` printed **319.702(65) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, J. Phys. Chem. Ref. Data 51, 043102 (2022) (arXiv:2209.11423v1), Table V (87Rb), row 7^2S1/2, column A(MHz), Ref. column 'Marian et al. (2005)'. Primary source as cited by this row is A. Marian, M. C. Stowe, D. Felinto, J. Ye, Phys. Rev. Lett. 95, 023001 (2005).

### sources disagree · `li7.fine_structure_interval.2p.orth1975.via_brown2013`

The first value minus the second is +814000.00 Hz with a combined uncertainty of 124354.33 Hz (d = +6.5458113).

- `li7.fine_structure_interval.2p.orth1975.via_brown2013` printed **10053.184(58) MHz**. R. C. Brown, S. Wu, J. V. Porto, C. J. Sansonetti, C. E. Simien, S. M. Brewer, J. N. Tan, J. D. Gillaspy, Phys. Rev. A 87, 032504 (2013) (arXiv:1212.2220v3), Table III, 7Li 2p 2P fs, row 'Orth [ref]'. Primary source as cited by this row is H. Orth, H. Ackermann, E. W. Otten, Z. Phys. A 273, 221 (1975).
- `li7.fine_structure_interval.2p.walls2003.via_brown2013` printed **10052.37(11) MHz**. R. C. Brown, S. Wu, J. V. Porto, C. J. Sansonetti, C. E. Simien, S. M. Brewer, J. N. Tan, J. D. Gillaspy, Phys. Rev. A 87, 032504 (2013) (arXiv:1212.2220v3), Table III, 7Li 2p 2P fs, row 'Walls [ref]'. Primary source as cited by this row is J. Walls, R. Ashby, J. J. Clarke, B. Lu, W. A. van Wijngaarden, Eur. Phys. J. D 22, 159 (2003).

### sources disagree · `rb87.hyperfine_constant.7p1_2.allegrini-feiertag73-a`

The first value minus the second is +600000.00 Hz with a combined uncertainty of 94868.33 Hz (d = +6.3245553).

- `rb87.hyperfine_constant.7p1_2.allegrini-feiertag73-a` printed **59.92(9) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, J. Phys. Chem. Ref. Data 51, 043102 (2022) (arXiv:2209.11423v1), Table V (87Rb), row 7^2P1/2, column A(MHz), Ref. column 'Feiertag and zu Putlitz (1973)'. Primary source as cited by this row is D. Feiertag and G. zu Putlitz, Z. Phys. A 261, 1 (1973).
- `rb87.hyperfine_constant.7p2p1_2.safronova2011` printed **59.32(3) MHz**. M. S. Safronova and U. I. Safronova, Phys. Rev. A 83, 052508 (2011) (doi:10.1103/PhysRevA.83.052508 (author PDF, mariannasafronova.com/wp-content/uploads/2022/12/Rb2011.pdf)), Table VIII, row 7p 2P1/2, column A(expt) [45]. Primary source as cited by this row is E. Arimondo, M. Inguscio, P. Violino, Rev. Mod. Phys. 49, 31 (1977).

### sources disagree · `rb85.hyperfine_constant.5p1_2.allegrini-banerjee04-a`

The first value minus the second is +141000.00 Hz with a combined uncertainty of 22360.68 Hz (d = +6.3057117).

- `rb85.hyperfine_constant.5p1_2.allegrini-banerjee04-a` printed **120.64(2) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, J. Phys. Chem. Ref. Data 51, 043102 (2022) (arXiv:2209.11423v1), Table IV (85Rb), row 5^2P1/2, column A(MHz), Ref. column 'Banerjee, Das, and Natarajan (2004)'. Primary source as cited by this row is A. Banerjee, D. Das, V. Natarajan, Europhys. Lett. 65, 172 (2004).
- `rb85.hyperfine_constant.5p1_2.allegrini-barwood91-a` printed **120.499(10) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, J. Phys. Chem. Ref. Data 51, 043102 (2022) (arXiv:2209.11423v1), Table IV (85Rb), row 5^2P1/2, column A(MHz), Ref. column 'Barwood, Gill, and Rowley (1991)'. Primary source as cited by this row is G. P. Barwood, P. Gill, W. R. C. Rowley, Appl. Phys. B 53, 142 (1991).

### sources disagree · `cs133.stark_polarizability.6s_2s1_2-7s_2s1_2.bennett1999_quirk`

The first value minus the second is +0.0159 Hz/(V/cm)² with a combined uncertainty of 0.0025298221 Hz/(V/cm)² (d = +6.2850268).

- `cs133.stark_polarizability.6s_2s1_2-7s_2s1_2.bennett1999_quirk` printed **0.7262(8) Hz(V/cm)^-2**. Quirk, Jacobsen, Damitz, Tanner, and Elliott, arXiv:2311.09169 (2024) (arXiv:2311.09169v2), Table II row Bennett et al.. Primary source as cited by this row is Bennett, Roberts, and Wieman, Phys. Rev. A 59, R16 (1999).
- `cs133.stark_polarizability.6s_2s1_2-7s_2s1_2.watts2769_quirk` printed **0.7103(24) Hz(V/cm)^-2**. Quirk, Jacobsen, Damitz, Tanner, and Elliott, arXiv:2311.09169 (2024) (arXiv:2311.09169v2), Table II row Watts et al.. Primary source as cited by this row is Watts, Gilbert, and Wieman, Phys. Rev. A 27, 2769 (1983).

### sources disagree · `rb85.hyperfine_constant.7s1_2.allegrini-krishna05-a`

The first value minus the second is -615000.00 Hz with a combined uncertainty of 101607.09 Hz (d = -6.0527274).

- `rb85.hyperfine_constant.7s1_2.allegrini-krishna05-a` printed **94.085(18) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, J. Phys. Chem. Ref. Data 51, 043102 (2022) (arXiv:2209.11423v1), Table IV (85Rb), row 7^2S1/2, column A(MHz), Ref. column 'Krishna et al. (2005)'. Primary source as cited by this row is Krishna et al. (2005) [full citation not extracted].
- `rb85.hyperfine_constant.7s1_2.allegrini-snadden96-a` printed **94.7(1) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, J. Phys. Chem. Ref. Data 51, 043102 (2022) (arXiv:2209.11423v1), Table IV (85Rb), row 7^2S1/2, column A(MHz), Ref. column 'Snadden et al. (1996)'. Primary source as cited by this row is M. Snadden, A. Bell, E. Riis, A. Ferguson, Opt. Commun. 125, 70 (1996).

### sources disagree · `yb171.hyperfine_constant.6s6p_1p1.a.das2005.kleinert2016`

The first value minus the second is -1843000.0 Hz with a combined uncertainty of 304645.7 Hz (d = -6.0496505).

- `yb171.hyperfine_constant.6s6p_1p1.a.das2005.kleinert2016` printed **-214.173 +- 0.053 MHz**. Kleinert et al., Phys. Rev. A 94, 052511 (2016) (arXiv:1609.02218v2), Table V row Ref. [12]. Primary source as cited by this row is Das, Barthwal, Banerjee, Natarajan, Phys. Rev. A 72, 032506 (2005).
- `yb171.hyperfine_constant.6s6p_1p1.a.kleinert2016` printed **-212.33 +- 0.30 MHz**. Kleinert et al., Phys. Rev. A 94, 052511 (2016) (arXiv:1609.02218v2), Table V row 'This work'; Sec. V B text 'A = -212.33+-0.30 MHz'.

### sources disagree · `li7.fine_structure_interval.2p.noble2006.via_brown2013`

The first value minus the second is +749000.00 Hz with a combined uncertainty of 124354.33 Hz (d = +6.0231114).

- `li7.fine_structure_interval.2p.noble2006.via_brown2013` printed **10053.119(58) MHz**. R. C. Brown, S. Wu, J. V. Porto, C. J. Sansonetti, C. E. Simien, S. M. Brewer, J. N. Tan, J. D. Gillaspy, Phys. Rev. A 87, 032504 (2013) (arXiv:1212.2220v3), Table III, 7Li 2p 2P fs, row 'Noble [ref]'. Primary source as cited by this row is G. A. Noble, B. E. Schultz, H. Ming, W. A. van Wijngaarden, Phys. Rev. A 74, 012502 (2006).
- `li7.fine_structure_interval.2p.walls2003.via_brown2013` printed **10052.37(11) MHz**. R. C. Brown, S. Wu, J. V. Porto, C. J. Sansonetti, C. E. Simien, S. M. Brewer, J. N. Tan, J. D. Gillaspy, Phys. Rev. A 87, 032504 (2013) (arXiv:1212.2220v3), Table III, 7Li 2p 2P fs, row 'Walls [ref]'. Primary source as cited by this row is J. Walls, R. Ashby, J. J. Clarke, B. Lu, W. A. van Wijngaarden, Eur. Phys. J. D 22, 159 (2003).

### sources disagree · `rb85.hyperfine_constant.5p1_2.allegrini-banerjee04-a`

The first value minus the second is +140000.00 Hz with a combined uncertainty of 23853.721 Hz (d = +5.8691053).

- `rb85.hyperfine_constant.5p1_2.allegrini-banerjee04-a` printed **120.64(2) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, J. Phys. Chem. Ref. Data 51, 043102 (2022) (arXiv:2209.11423v1), Table IV (85Rb), row 5^2P1/2, column A(MHz), Ref. column 'Banerjee, Das, and Natarajan (2004)'. Primary source as cited by this row is A. Banerjee, D. Das, V. Natarajan, Europhys. Lett. 65, 172 (2004).
- `rb85.hyperfine_constant.5p1_2.allegrini-maric08-a` printed **120.500(13) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, J. Phys. Chem. Ref. Data 51, 043102 (2022) (arXiv:2209.11423v1), Table IV (85Rb), row 5^2P1/2, column A(MHz), Ref. column 'Maric, McFerran, and Luiten (2008)'. Primary source as cited by this row is M. Maric, J. J. McFerran, A. N. Luiten, Phys. Rev. A 77, 032502 (2008).

### sources disagree · `sr88+.transition_frequency.5s_2s1_2-4d_2d5_2.barwood2014`

The first value minus the second is +1.439 Hz with a combined uncertainty of 0.24714571 Hz (d = +5.8224762).

- `sr88+.transition_frequency.5s_2s1_2-4d_2d5_2.barwood2014` printed **444 779 044 095 486.71(0.24) Hz**. Margolis, Panfilo, Petit, Oates, Ido, Bize, Metrologia 61, 035005 (2024) (CIPM recommended values of standard frequencies: 2021 update) (arXiv:2401.14537v1), Table 2, nu10 88Sr+, label q31, reference [43]. Primary source as cited by this row is Barwood et al., Phys. Rev. A 89, 050501 (2014).
- `sr88+.transition_frequency.5s_2s1_2-4d_2d5_2.steinel2023` printed **444 779 044 095 485.271(59) Hz**. Steinel et al., Phys. Rev. Lett. 131, 083002 (2023) (arXiv:2212.08687v1), Abstract; p.4 text.

### sources disagree · `cs133.polarizability.7s_2s1_2.bennett1999_quirk`

The first value minus the second is +127 a.u. with a combined uncertainty of 21.84033 a.u. (d = +5.8149305).

- `cs133.polarizability.7s_2s1_2.bennett1999_quirk` printed **6238(6) a0^3**. Quirk, Jacobsen, Damitz, Tanner, and Elliott, arXiv:2311.09169 (2024) (arXiv:2311.09169v2), Table II row Bennett et al.. Primary source as cited by this row is Bennett, Roberts, and Wieman, Phys. Rev. A 59, R16 (1999).
- `cs133.polarizability.7s_2s1_2.watts2769_quirk` printed **6111(21) a0^3**. Quirk, Jacobsen, Damitz, Tanner, and Elliott, arXiv:2311.09169 (2024) (arXiv:2311.09169v2), Table II row Watts et al.. Primary source as cited by this row is Watts, Gilbert, and Wieman, Phys. Rev. A 27, 2769 (1983).

### sources disagree · `ca40+.transition_frequency.4s_2s1_2-3d_2d5_2.chwalla2009`

The first value minus the second is -8.5 Hz with a combined uncertainty of 1.4866069 Hz (d = -5.7177187).

- `ca40+.transition_frequency.4s_2s1_2-3d_2d5_2.chwalla2009` printed **411 042 129 776 393.2(1.0) Hz**. Chwalla et al., Phys. Rev. Lett. 102, 023002 (2009) (arXiv:0806.1414v1), Abstract; p.3 text and Table I (total error 1.0 Hz).
- `ca40+.transition_frequency.4s_2s1_2-3d_2d5_2.huang2016_b` printed **411 042 129 776 401.7(1.1) Hz**. Margolis, Panfilo, Petit, Oates, Ido, Bize, Metrologia 61, 035005 (2024) (CIPM recommended values of standard frequencies: 2021 update) (arXiv:2401.14537v1), Table 2 or Table 4, nu13 40Ca+, label q55, reference [63]. Primary source as cited by this row is Huang et al., Phys. Rev. Lett. 116, 013001 (2016).

### sources disagree · `cs133.hyperfine_constant.6p_2p3_2.b.das2005`

The first value minus the second is -33200.000 Hz with a combined uncertainty of 5948.1089 Hz (d = -5.5816059).

- `cs133.hyperfine_constant.6p_2p3_2.b.das2005` printed **-0.5266(57) MHz**. Allegrini, Arimondo, and Orozco, J. Phys. Chem. Ref. Data 51, 043102 (2022) (arXiv:2209.11423v1), Table VII (Measured A and B values for 133Cs), row 62P3/2, ref. Das and Natarajan, Europhys. Lett. 72, 740 (2005). Primary source as cited by this row is Das and Natarajan, Europhys. Lett. 72, 740 (2005).
- `cs133.hyperfine_constant.6p_2p3_2.b.gerginov2003` printed **-0.4934(17) MHz**. Allegrini, Arimondo, and Orozco, J. Phys. Chem. Ref. Data 51, 043102 (2022) (arXiv:2209.11423v1), Table VII (Measured A and B values for 133Cs), row 62P3/2, ref. Gerginov, Derevianko, and Tanner, Phys. Rev. Lett. 91, 072501 (2003). Primary source as cited by this row is Gerginov, Derevianko, and Tanner, Phys. Rev. Lett. 91, 072501 (2003).

### sources disagree · `yb173f52.isotope_shift.6s2_1s0-6s6p_1p1.banerjee2003`

The first value minus the second is -3890000.0 Hz with a combined uncertainty of 711196.18 Hz (d = -5.4696582).

- `yb173f52.isotope_shift.6s2_1s0-6s6p_1p1.banerjee2003` printed **-254.67 +- 0.63 MHz**. Banerjee et al., Europhys. Lett. 63, 340 (2003) (arXiv:physics/0307091v1), Table I, row 173Yb F'=5/2, column 'This work'.
- `yb173f52.isotope_shift.6s2_1s0-6s6p_1p1.kleinert2016` printed **-250.78 +- 0.33 MHz**. Kleinert et al., Phys. Rev. A 94, 052511 (2016) (arXiv:1609.02218v2), Table III, isotope 173.52, row 'This work'.

### sources disagree · `rb85.hyperfine_constant.4d5_2.allegrini-sinclair94-b`

The first value minus the second is +860000.00 Hz with a combined uncertainty of 158757.68 Hz (d = +5.4170609).

- `rb85.hyperfine_constant.4d5_2.allegrini-sinclair94-b` printed **7.42(15) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, J. Phys. Chem. Ref. Data 51, 043102 (2022) (arXiv:2209.11423v1), Table IV (85Rb), row 4^2D5/2, column B(MHz), Ref. column 'Sinclair et al. (1994)'. Primary source as cited by this row is A. Sinclair, B. McDonald, E. Riis, G. Duxbury, Opt. Commun. 106, 207 (1994).
- `rb85.hyperfine_constant.4d5_2.allegrini-wang14b-b` printed **6.560(52) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, J. Phys. Chem. Ref. Data 51, 043102 (2022) (arXiv:2209.11423v1), Table IV (85Rb), row 4^2D5/2, column B(MHz), Ref. column 'Wang et al. (2014b)'. Primary source as cited by this row is J. Wang, H.-F. Liu, G. Yang, B.-D. Yang, J.-M. Wang, Phys. Rev. A 90, 052505 (2014).

### sources disagree · `li7.isotope_shift.2s1_2-2p3_2.sansonetti2011.via_brown2013`

The first value minus the second is +767000.00 Hz with a combined uncertainty of 142972.03 Hz (d = +5.3646858).

- `li7.isotope_shift.2s1_2-2p3_2.sansonetti2011.via_brown2013` printed **10534.357(29) MHz**. R. C. Brown, S. Wu, J. V. Porto, C. J. Sansonetti, C. E. Simien, S. M. Brewer, J. N. Tan, J. D. Gillaspy, Phys. Rev. A 87, 032504 (2013) (arXiv:1212.2220v3), Table IV, D2 IS, row 'Sansonetti'. Primary source as cited by this row is C. J. Sansonetti et al., Phys. Rev. Lett. 107, 023001 (2011).
- `li7.isotope_shift.2s1_2-2p3_2.walls2003.via_brown2013` printed **10533.59(14) MHz**. R. C. Brown, S. Wu, J. V. Porto, C. J. Sansonetti, C. E. Simien, S. M. Brewer, J. N. Tan, J. D. Gillaspy, Phys. Rev. A 87, 032504 (2013) (arXiv:1212.2220v3), Table IV, D2 IS, row 'Walls'. Primary source as cited by this row is J. Walls, R. Ashby, J. J. Clarke, B. Lu, W. A. van Wijngaarden, Eur. Phys. J. D 22, 159 (2003).

### sources disagree · `k39.hyperfine_constant.4p1_2_a.banerjee2004`

The first value minus the second is +1059000.0 Hz with a combined uncertainty of 200561.71 Hz (d = +5.2801703).

- `k39.hyperfine_constant.4p1_2_a.banerjee2004` printed **28.859(15) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, 'Survey of hyperfine structure measurements in alkali atoms', J. Phys. Chem. Ref. Data (2022) (arXiv:2209.11423v1), Table III, 39K block, row 4 2P1/2 / Banerjee, Das, and Natarajan (2004), column A(MHz). Primary source as cited by this row is Banerjee, Das, and Natarajan (2004).
- `k39.hyperfine_constant.4p1_2_a.papuga2014` printed **27.8(2) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, 'Survey of hyperfine structure measurements in alkali atoms', J. Phys. Chem. Ref. Data (2022) (arXiv:2209.11423v1), Table III, 39K block, row 4 2P1/2 / Papuga et al. (2014), column A(MHz). Primary source as cited by this row is Papuga et al. (2014).

### sources disagree · `k39.hyperfine_constant.4p1_2_a.das2008`

The first value minus the second is +1048000.0 Hz with a combined uncertainty of 200062.49 Hz (d = +5.2383633).

- `k39.hyperfine_constant.4p1_2_a.das2008` printed **28.848(5) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, 'Survey of hyperfine structure measurements in alkali atoms', J. Phys. Chem. Ref. Data (2022) (arXiv:2209.11423v1), Table III, 39K block, row 4 2P1/2 / Das and Natarajan (2008), column A(MHz). Primary source as cited by this row is Das and Natarajan (2008).
- `k39.hyperfine_constant.4p1_2_a.papuga2014` printed **27.8(2) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, 'Survey of hyperfine structure measurements in alkali atoms', J. Phys. Chem. Ref. Data (2022) (arXiv:2209.11423v1), Table III, 39K block, row 4 2P1/2 / Papuga et al. (2014), column A(MHz). Primary source as cited by this row is Papuga et al. (2014).

### sources disagree · `li7.hyperfine_constant.3s1_2.a.lien2011.via_allegrini2022`

The first value minus the second is -1550000.0 Hz with a combined uncertainty of 297321.37 Hz (d = -5.2132142).

- `li7.hyperfine_constant.3s1_2.a.lien2011.via_allegrini2022` printed **93.13(20) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, 'Survey of hyperfine structure measurements in alkali atoms', J. Phys. Chem. Ref. Data (in press per arXiv v1, 2022) (arXiv:2209.11423v1), Table I, 7Li block, state 3 2S1/2, row 'Lien et al. (2011)', column A. Primary source as cited by this row is Y.-H. Lien et al., Phys. Rev. A 84, 042511 (2011).
- `li7.hyperfine_constant.3s1_2.a.stevens1995.via_allegrini2022` printed **94.68(22) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, 'Survey of hyperfine structure measurements in alkali atoms', J. Phys. Chem. Ref. Data (in press per arXiv v1, 2022) (arXiv:2209.11423v1), Table I, 7Li block, state 3 2S1/2, row 'Stevens et al. (1995)', column A. Primary source as cited by this row is G. D. Stevens, C.-H. Iu, S. Williams, T. Bergeman, H. Metcalf, Phys. Rev. A 51, 2866 (1995).

### sources disagree · `li7.isotope_shift.2s1_2-3s1_2.bushaw2003.via_noertershaeuser2011`

The first value minus the second is -236000 Hz with a combined uncertainty of 45343.136 Hz (d = -5.2047569).

- `li7.isotope_shift.2s1_2-3s1_2.bushaw2003.via_noertershaeuser2011` printed **11 453 734(30) kHz**. W. Noertershaeuser et al., Phys. Rev. A 83, 012516 (2011) (arXiv:1009.0393v2), Table XI, row 'PNNL [25]'. Primary source as cited by this row is B. A. Bushaw, W. Noertershaeuser, G. Ewald, A. Dax, G. W. F. Drake, Phys. Rev. Lett. 91, 043004 (2003).
- `li7.isotope_shift.2s1_2-3s1_2.noertershaeuser2011` printed **11 453 970(34) kHz**. W. Noertershaeuser et al., Phys. Rev. A 83, 012516 (2011) (arXiv:1009.0393v2), Table XI, row 'Corrected (ToPLiS)', column delta nu 6,7.

### sources disagree · `yb171.hyperfine_constant.6s6p_1p1.a.budick1969.kleinert2016`

The first value minus the second is +8173000.0 Hz with a combined uncertainty of 1600877.6 Hz (d = +5.1053248).

- `yb171.hyperfine_constant.6s6p_1p1.a.budick1969.kleinert2016` printed **-206.0 +- 1.6 MHz**. Kleinert et al., Phys. Rev. A 94, 052511 (2016) (arXiv:1609.02218v2), Table V row Ref. [58]. Primary source as cited by this row is Budick and Snir, Phys. Rev. 178, 18 (1969).
- `yb171.hyperfine_constant.6s6p_1p1.a.das2005.kleinert2016` printed **-214.173 +- 0.053 MHz**. Kleinert et al., Phys. Rev. A 94, 052511 (2016) (arXiv:1609.02218v2), Table V row Ref. [12]. Primary source as cited by this row is Das, Barthwal, Banerjee, Natarajan, Phys. Rev. A 72, 032506 (2005).

### sources disagree · `li7.hyperfine_constant.2p1_2.a.das2008.via_allegrini2022`

The first value minus the second is +131000.00 Hz with a combined uncertainty of 26172.505 Hz (d = +5.0052527).

- `li7.hyperfine_constant.2p1_2.a.das2008.via_allegrini2022` printed **46.024(3) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, 'Survey of hyperfine structure measurements in alkali atoms', J. Phys. Chem. Ref. Data (in press per arXiv v1, 2022) (arXiv:2209.11423v1), Table I, 7Li block, state 2 2P1/2, row 'Das and Natarajan (2008)', column A. Primary source as cited by this row is D. Das and V. Natarajan, J. Phys. B 41, 035001 (2008).
- `li7.hyperfine_constant.2p1_2.a.noble2006.via_allegrini2022` printed **45.893(26) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, 'Survey of hyperfine structure measurements in alkali atoms', J. Phys. Chem. Ref. Data (in press per arXiv v1, 2022) (arXiv:2209.11423v1), Table I, 7Li block, state 2 2P1/2, row 'Noble et al. (2006)', column A. Primary source as cited by this row is G. A. Noble, B. E. Schultz, H. Ming, W. A. van Wijngaarden, Phys. Rev. A 74, 012502 (2006).

### secondary copy differs · `na23.transition_frequency.3s1_2-3p3_2.steck.2`

The first value minus the second is -1379045.3 Hz with a combined uncertainty of 1823073.4 Hz (d = -0.75643981).

- `na23.transition_frequency.3s1_2-3p3_2.steck.2` printed **16 973.366 160(43) cm^-1**. D. A. Steck, 'Sodium D Line Data', revision 2.3.4 (8 August 2025) (https://steck.us/alkalidata/sodiumnumbers.pdf (rev. 2.3.4)), Table 3, Wave Number (Vacuum) k_L/2pi. Primary source as cited by this row is P. Juncar, J. Pinard, J. Hamon, A. Chartier, Metrologia 17, 77 (1981).
- `na23.transition_frequency.3s2s1_2-3p2p3_2.murphy2014` printed **16973.366206(43) cm^-1**. M. T. Murphy and J. C. Berengut, 'Laboratory atomic transition data for precise optical quasar absorption spectroscopy', Mon. Not. R. Astron. Soc. (2014) (arXiv:1311.2949), Table 1, Na I 5891 row, omega_0. Primary source as cited by this row is P. Juncar, J. Pinard, J. Hamon, A. Chartier, Metrologia 17, 77 (1981).

### secondary copy differs · `na23.transition_frequency.3s1_2-3p3_2.steck`

The first value minus the second is -1343087.4 Hz with a combined uncertainty of 1830791.7 Hz (d = -0.73361018).

- `na23.transition_frequency.3s1_2-3p3_2.steck` printed **508.848 716 2(13) THz**. D. A. Steck, 'Sodium D Line Data', revision 2.3.4 (8 August 2025) (https://steck.us/alkalidata/sodiumnumbers.pdf (rev. 2.3.4)), Table 3, Frequency (omega_0 = 2pi x value). Primary source as cited by this row is P. Juncar, J. Pinard, J. Hamon, A. Chartier, Metrologia 17, 77 (1981).
- `na23.transition_frequency.3s2s1_2-3p2p3_2.murphy2014` printed **16973.366206(43) cm^-1**. M. T. Murphy and J. C. Berengut, 'Laboratory atomic transition data for precise optical quasar absorption spectroscopy', Mon. Not. R. Astron. Soc. (2014) (arXiv:1311.2949), Table 1, Na I 5891 row, omega_0. Primary source as cited by this row is P. Juncar, J. Pinard, J. Hamon, A. Chartier, Metrologia 17, 77 (1981).

### secondary copy differs · `rb87.hyperfine_constant.6p1_2.allegrini-glaser20-a`

The first value minus the second is +410000.00 Hz with a combined uncertainty of 573061.95 Hz (d = +0.71545493).

- `rb87.hyperfine_constant.6p1_2.allegrini-glaser20-a` printed **133.24(28) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, J. Phys. Chem. Ref. Data 51, 043102 (2022) (arXiv:2209.11423v1), Table V (87Rb), row 6^2P1/2, column A(MHz), Ref. column 'Glaser et al. (2020)'. Primary source as cited by this row is C. Glaser et al., Phys. Rev. A 102, 012804 (2020).
- `rb87.hyperfine_constant.6p1_2.glaser2019-a` printed **132.83(50) MHz**. C. Glaser, F. Karlewski, J. Grimmel, M. Kaiser, A. Guenther, H. Hattermann, J. Fortagh, arXiv:1905.08824v1 (2019); published version Phys. Rev. A 102, 012804 (2020) (arXiv:1905.08824v1), Table IV, 87Rb 5S -> 6P1/2, A, this work.

### secondary copy differs · `sr.polarizability.clock_differential_static.middelmann_au`

The first value minus the second is -0.0050768121 a.u. with a combined uncertainty of 0.009670077 a.u. (d = -0.52500225).

- `sr.polarizability.clock_differential_static.middelmann_au` printed **247.374(7) a.u.**. Safronova, Porsev, Safronova, Kozlov, Clark, Blackbody radiation shift in the Sr optical atomic clock (PRA 87, 012509 (2013); journal reference not verified) (arXiv:1210.7272v1), Table III, row 'Expt. [13]'; abstract. Primary source as cited by this row is Middelmann et al., arXiv:1208.2848 (PRL 109, 263004 (2012)).
- `sr88.polarizability.clock_differential_static.middelmann2012` printed **4.07873(11) x10^-39 Cm^2/V**. Middelmann, Falke, Lisdat, Sterr, High accuracy correction of blackbody radiation shift in an optical lattice clock, PRL 109, 263004 (2012) (arXiv:1208.2848v2), Main text, measurement section: 'We obtain the differential dc-polarizability Delta alpha = 4.07873(11) x 10^-39 Cm^2/V'; budget in Table II.

### secondary copy differs · `rb87.hyperfine_constant.6p3_2.allegrini-glaser20-b`

The first value minus the second is +47000.000 Hz with a combined uncertainty of 115879.25 Hz (d = +0.40559463).

- `rb87.hyperfine_constant.6p3_2.allegrini-glaser20-b` printed **4.030(42) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, J. Phys. Chem. Ref. Data 51, 043102 (2022) (arXiv:2209.11423v1), Table V (87Rb), row 6^2P3/2, column B(MHz), Ref. column 'Glaser et al. (2020)'. Primary source as cited by this row is C. Glaser et al., Phys. Rev. A 102, 012804 (2020).
- `rb87.hyperfine_constant.6p3_2.glaser2019-b` printed **3.983(108) MHz**. C. Glaser, F. Karlewski, J. Grimmel, M. Kaiser, A. Guenther, H. Hattermann, J. Fortagh, arXiv:1905.08824v1 (2019); published version Phys. Rev. A 102, 012804 (2020) (arXiv:1905.08824v1), Table IV, 87Rb 5S -> 6P3/2, B, this work.

### secondary copy differs · `na23.hyperfine_constant.3p1_2.allegrini-griffith1977`

The first value minus the second is +5000.000 Hz with a combined uncertainty of 14142.136 Hz (d = +0.35355339).

- `na23.hyperfine_constant.3p1_2.allegrini-griffith1977` printed **94.47(1) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, J. Phys. Chem. Ref. Data 51, 043102 (2022) (arXiv:2209.11423v1), Table II (Measured A and B values for 23Na), row 3^2P1/2, J. A. R. Griffith, G. R. Isaak, R. New, M. P. Ralls, C. P. van Zyl, J. Phys. B 10, L91 (1977). Primary source as cited by this row is J. A. R. Griffith, G. R. Isaak, R. New, M. P. Ralls, C. P. van Zyl, J. Phys. B 10, L91 (1977).
- `na23.hyperfine_constant.3p2p1_2.sansonetti2008` printed **94.465(10) MHz**. J. E. Sansonetti, J. Phys. Chem. Ref. Data 37, 1659 (2008) (doi:10.1063/1.2943652 (NIST reprint https://srd.nist.gov/jpcrdreprint/1.2943652.pdf)), Table 2, row 2p63p 2P1/2, A column, hyperfine reference 77GRI/ISA. Primary source as cited by this row is J. A. R. Griffith, G. R. Isaak, R. New, M. P. Ralls, C. P. van Zyl, J. Phys. B 10, L91 (1977).

### secondary copy differs · `li6.hyperfine_constant.2s1_2.a.arimondo1977.via_allegrini2022`

The first value minus the second is +0.7000000 Hz with a combined uncertainty of 3.6055513 Hz (d = +0.19414507).

- `li6.hyperfine_constant.2s1_2.a.arimondo1977.via_allegrini2022` printed **152.1368407(20) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, 'Survey of hyperfine structure measurements in alkali atoms', J. Phys. Chem. Ref. Data (in press per arXiv v1, 2022) (arXiv:2209.11423v1), Table I, 6Li block, state 2 2S1/2, row 'From Arimondo, Inguscio, and Violino (1977)', column A. Primary source as cited by this row is E. Arimondo, M. Inguscio, P. Violino, Rev. Mod. Phys. 49, 31 (1977).
- `li6.hyperfine_constant.2s1_2.a.arimondo1977.via_noertershaeuser2011` printed **152.136840(3) MHz**. W. Noertershaeuser et al., Phys. Rev. A 83, 012516 (2011) (arXiv:1009.0393v2), Table IX, row A2s, column 6Li. Primary source as cited by this row is E. Arimondo, M. Inguscio, P. Violino, Rev. Mod. Phys. 49, 31 (1977).

### secondary copy differs · `yb171f12.isotope_shift.6s2_1s0-6s6p_1p1.deilamian1993.banerjee2003`

The first value minus the second is +1000000.0 Hz with a combined uncertainty of 8202438.7 Hz (d = +0.12191496).

- `yb171f12.isotope_shift.6s2_1s0-6s6p_1p1.deilamian1993.banerjee2003` printed **1136.2 +- 5.8 MHz**. Banerjee et al., Europhys. Lett. 63, 340 (2003) (arXiv:physics/0307091v1), Table I, row 171Yb (F = 1/2), column Ref. [13]; also text p.6 '1136.2 MHz reported by Deilamian et al.'. Primary source as cited by this row is Deilamian, Gillaspy, Kelleher, J. Opt. Soc. Am. B 10, 789 (1993).
- `yb171f12.isotope_shift.6s2_1s0-6s6p_1p1.deilamian1993.kleinert2016` printed **1135.2 +- 5.8 MHz**. Kleinert et al., Phys. Rev. A 94, 052511 (2016) (arXiv:1609.02218v2), Table III, isotope 171.12, row Ref. [54]. Primary source as cited by this row is Deilamian, Gillaspy, Kelleher, J. Opt. Soc. Am. B 10, 789 (1993).

### secondary copy differs · `rb85.hyperfine_constant.6p3_2.allegrini-glaser20-b`

The first value minus the second is +13000.000 Hz with a combined uncertainty of 130679 Hz (d = +0.099480409).

- `rb85.hyperfine_constant.6p3_2.allegrini-glaser20-b` printed **8.126(54) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, J. Phys. Chem. Ref. Data 51, 043102 (2022) (arXiv:2209.11423v1), Table IV (85Rb), row 6^2P3/2, column B(MHz), Ref. column 'Glaser et al. (2020)'. Primary source as cited by this row is C. Glaser et al., Phys. Rev. A 102, 012804 (2020).
- `rb85.hyperfine_constant.6p3_2.glaser2019-b` printed **8.113(119) MHz**. C. Glaser, F. Karlewski, J. Grimmel, M. Kaiser, A. Guenther, H. Hattermann, J. Fortagh, arXiv:1905.08824v1 (2019); published version Phys. Rev. A 102, 012804 (2020) (arXiv:1905.08824v1), Table IV, 85Rb 5S -> 6P3/2, B, this work.

### secondary copy differs · `na23.transition_frequency.3s1_2-3p1_2.steck`

The first value minus the second is +138540.29 Hz with a combined uncertainty of 1830791.7 Hz (d = +0.075672337).

- `na23.transition_frequency.3s1_2-3p1_2.steck` printed **508.333 195 8(13) THz**. D. A. Steck, 'Sodium D Line Data', revision 2.3.4 (8 August 2025) (https://steck.us/alkalidata/sodiumnumbers.pdf (rev. 2.3.4)), Table 4, Frequency (omega_0 = 2pi x value). Primary source as cited by this row is P. Juncar, J. Pinard, J. Hamon, A. Chartier, Metrologia 17, 77 (1981).
- `na23.transition_frequency.3s2s1_2-3p2p1_2.murphy2014` printed **16956.170247(43) cm^-1**. M. T. Murphy and J. C. Berengut, 'Laboratory atomic transition data for precise optical quasar absorption spectroscopy', Mon. Not. R. Astron. Soc. (2014) (arXiv:1311.2949), Table 1, Na I 5897 row, omega_0. Primary source as cited by this row is P. Juncar, J. Pinard, J. Hamon, A. Chartier, Metrologia 17, 77 (1981).

### secondary copy differs · `rb85.hyperfine_constant.6p3_2.allegrini-glaser20-a`

The first value minus the second is -7300.0000 Hz with a combined uncertainty of 119370.68 Hz (d = -0.061154044).

- `rb85.hyperfine_constant.6p3_2.allegrini-glaser20-a` printed **8.1667(94) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, J. Phys. Chem. Ref. Data 51, 043102 (2022) (arXiv:2209.11423v1), Table IV (85Rb), row 6^2P3/2, column A(MHz), Ref. column 'Glaser et al. (2020)'. Primary source as cited by this row is C. Glaser et al., Phys. Rev. A 102, 012804 (2020).
- `rb85.hyperfine_constant.6p3_2.glaser2019-a` printed **8.174(119) MHz**. C. Glaser, F. Karlewski, J. Grimmel, M. Kaiser, A. Guenther, H. Hattermann, J. Fortagh, arXiv:1905.08824v1 (2019); published version Phys. Rev. A 102, 012804 (2020) (arXiv:1905.08824v1), Table IV, 85Rb 5S -> 6P3/2, A, this work.

### secondary copy differs · `na23.hyperfine_constant.3p1_2.allegrini-das2008`

The first value minus the second is +500.0000 Hz with a combined uncertainty of 8602.3253 Hz (d = +0.058123819).

- `na23.hyperfine_constant.3p1_2.allegrini-das2008` printed **94.349(7) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, J. Phys. Chem. Ref. Data 51, 043102 (2022) (arXiv:2209.11423v1), Table II (Measured A and B values for 23Na), row 3^2P1/2, D. Das and V. Natarajan, J. Phys. B 41, 035001 (2008). Primary source as cited by this row is D. Das and V. Natarajan, J. Phys. B 41, 035001 (2008).
- `na23.hyperfine_constant.3p1_2.das2008` printed **94.3485(50) MHz**. D. Das and V. Natarajan, J. Phys. B 41, 035001 (2008) (arXiv:0711.0067v1), Table 5, 23Na 3P1/2 row, A.

### secondary copy differs · `rb87.hyperfine_constant.6p3_2.allegrini-glaser20-a`

The first value minus the second is -6000.000 Hz with a combined uncertainty of 109036.69 Hz (d = -0.055027349).

- `rb87.hyperfine_constant.6p3_2.allegrini-glaser20-a` printed **27.710(15) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, J. Phys. Chem. Ref. Data 51, 043102 (2022) (arXiv:2209.11423v1), Table V (87Rb), row 6^2P3/2, column A(MHz), Ref. column 'Glaser et al. (2020)'. Primary source as cited by this row is C. Glaser et al., Phys. Rev. A 102, 012804 (2020).
- `rb87.hyperfine_constant.6p3_2.glaser2019-a` printed **27.716(108) MHz**. C. Glaser, F. Karlewski, J. Grimmel, M. Kaiser, A. Guenther, H. Hattermann, J. Fortagh, arXiv:1905.08824v1 (2019); published version Phys. Rev. A 102, 012804 (2020) (arXiv:1905.08824v1), Table IV, 87Rb 5S -> 6P3/2, A, this work.

### secondary copy differs · `na23.transition_frequency.3s1_2-3p1_2.steck.2`

The first value minus the second is +89937.737 Hz with a combined uncertainty of 1823073.4 Hz (d = +0.049333031).

- `na23.transition_frequency.3s1_2-3p1_2.steck.2` printed **16 956.170 250(43) cm^-1**. D. A. Steck, 'Sodium D Line Data', revision 2.3.4 (8 August 2025) (https://steck.us/alkalidata/sodiumnumbers.pdf (rev. 2.3.4)), Table 4, Wave Number (Vacuum) k_L/2pi. Primary source as cited by this row is P. Juncar, J. Pinard, J. Hamon, A. Chartier, Metrologia 17, 77 (1981).
- `na23.transition_frequency.3s2s1_2-3p2p1_2.murphy2014` printed **16956.170247(43) cm^-1**. M. T. Murphy and J. C. Berengut, 'Laboratory atomic transition data for precise optical quasar absorption spectroscopy', Mon. Not. R. Astron. Soc. (2014) (arXiv:1311.2949), Table 1, Na I 5897 row, omega_0. Primary source as cited by this row is P. Juncar, J. Pinard, J. Hamon, A. Chartier, Metrologia 17, 77 (1981).

### secondary copy differs · `cs133.hyperfine_constant.6p_2p1_2.a.rafac1997`

The first value minus the second is -5000.000 Hz with a combined uncertainty of 113137.08 Hz (d = -0.044194174).

- `cs133.hyperfine_constant.6p_2p1_2.a.rafac1997` printed **291.885(80) MHz**. Allegrini, Arimondo, and Orozco, J. Phys. Chem. Ref. Data 51, 043102 (2022) (arXiv:2209.11423v1), Table VII (Measured A and B values for 133Cs), row 62P1/2, ref. Rafac and Tanner, Phys. Rev. A 56, 1027 (1997). Primary source as cited by this row is Rafac and Tanner, Phys. Rev. A 56, 1027 (1997).
- `cs133.hyperfine_constant.6p_2p1_2.rafac1997_steck` printed **291.89(8) MHz**. Steck, 'Cesium D Line Data', revision 2.3.4 (8 August 2025), http://steck.us/alkalidata (http://steck.us/alkalidata/cesiumnumbers.pdf (rev. 2.3.4)), Sec. 3.1 text. Primary source as cited by this row is Rafac and Tanner, Phys. Rev. A 56, 1027 (1997).

### secondary copy differs · `cs133.polarizability.6s_2s1_2.aminigould2003_gregoire`

The first value minus the second is +0.032535675 a.u. with a combined uncertainty of 0.77974832 a.u. (d = +0.041725867).

- `cs133.polarizability.6s_2s1_2.aminigould2003_gregoire` printed **59.42(8) A^3**. Gregoire, Hromada, Holmgren, Trubko, and Cronin, Phys. Rev. A 92, 052513 (2015) (arXiv:1509.07091v2), Table VIII, row Ami03. Primary source as cited by this row is Amini and Gould, Phys. Rev. Lett. 91, 153001 (2003).
- `cs133.polarizability.6s_2s1_2.aminigould2003_steck` printed **0.099 77(14) Hz/(V/cm)^2**. Steck, 'Cesium D Line Data', revision 2.3.4 (8 August 2025), http://steck.us/alkalidata (http://steck.us/alkalidata/cesiumnumbers.pdf (rev. 2.3.4)), Table 6, Ground-state polarizability alpha0. Primary source as cited by this row is Amini and Gould, Phys. Rev. Lett. 91, 153001 (2003).

### secondary copy differs · `rb85.hyperfine_constant.6p1_2.allegrini-glaser20-a`

The first value minus the second is +0.000 Hz with a combined uncertainty of 501022.95 Hz (d = +0).
The quoted uncertainty differs.

- `rb85.hyperfine_constant.6p1_2.allegrini-glaser20-a` printed **39.470(32) MHz**. M. Allegrini, E. Arimondo, L. A. Orozco, J. Phys. Chem. Ref. Data 51, 043102 (2022) (arXiv:2209.11423v1), Table IV (85Rb), row 6^2P1/2, column A(MHz), Ref. column 'Glaser et al. (2020)'. Primary source as cited by this row is C. Glaser et al., Phys. Rev. A 102, 012804 (2020).
- `rb85.hyperfine_constant.6p1_2.glaser2019-a` printed **39.47(50) MHz**. C. Glaser, F. Karlewski, J. Grimmel, M. Kaiser, A. Guenther, H. Hattermann, J. Fortagh, arXiv:1905.08824v1 (2019); published version Phys. Rev. A 102, 012804 (2020) (arXiv:1905.08824v1), Table IV, 85Rb 5S -> 6P1/2, A, this work.


## Ritz closure

### ritz closure · `yb174.transition_frequency.6s2_1s0-6s6p_1p1.kleinert2016`

The first row differs from the fitted interval by +5.2826505e+8 Hz (d = +1600.8032). Following these rows around the loop gives +5.4572900e+8 Hz with a combined uncertainty of 335410.2 Hz (+1627.0495 σ).

- `yb174.transition_frequency.6s2_1s0-6s6p_1p1.kleinert2016` printed **751 526 533.49(33) MHz**. Kleinert et al., Phys. Rev. A 94, 052511 (2016) (arXiv:1609.02218v2), Abstract; Eq. (5); Table VII row Yb-174 'This work'. The loop goes from `6s2 1S0` to `6s6p 1P1`.
- `yb174.transition_frequency.6s2_1s0-6s6p_1p1.das2005.kleinert2016` printed **751 525 987.761(60) MHz**. Kleinert et al., Phys. Rev. A 94, 052511 (2016) (arXiv:1609.02218v2), Table VII row Yb-174 Ref. [12]. Primary source as cited by this row is Das, Barthwal, Banerjee, Natarajan, Phys. Rev. A 72, 032506 (2005). The loop goes from `6s6p 1P1` to `6s2 1S0`.

### ritz closure · `yb174.transition_frequency.6s2_1s0-6s6p_1p1.das2005.kleinert2016`

The first row differs from the fitted interval by -17463952 Hz (d = -291.06587). Following these rows around the loop gives -5.4572900e+8 Hz with a combined uncertainty of 335410.2 Hz (-1627.0495 σ).

- `yb174.transition_frequency.6s2_1s0-6s6p_1p1.das2005.kleinert2016` printed **751 525 987.761(60) MHz**. Kleinert et al., Phys. Rev. A 94, 052511 (2016) (arXiv:1609.02218v2), Table VII row Yb-174 Ref. [12]. Primary source as cited by this row is Das, Barthwal, Banerjee, Natarajan, Phys. Rev. A 72, 032506 (2005). The loop goes from `6s2 1S0` to `6s6p 1P1`.
- `yb174.transition_frequency.6s2_1s0-6s6p_1p1.kleinert2016` printed **751 526 533.49(33) MHz**. Kleinert et al., Phys. Rev. A 94, 052511 (2016) (arXiv:1609.02218v2), Abstract; Eq. (5); Table VII row Yb-174 'This work'. The loop goes from `6s6p 1P1` to `6s2 1S0`.

### ritz closure · `sr88.transition_frequency.5s5p_3p2-5s6s_3s1`

The first row differs from the fitted interval by +2.7639538e+9 Hz (d = +92.131793). Following these rows around the loop gives +2.7649860e+9 Hz with a combined uncertainty of 30008166 Hz (+92.14112 σ).

- `sr88.transition_frequency.5s5p_3p2-5s6s_3s1` printed **2pi x 423.91634(3) THz**. Pucher, Kristensen, Kroeze, 88Sr Reference Data (arXiv:2507.10487v2), Table 10, row 'Frequency'. Primary source as cited by this row is [40] Onishchenko et al., Phys. Rev. A 99, 052503 (2019). The loop goes from `5s5p 3P2` to `5s6s 3S1`.
- `sr88.transition_frequency.5s5p_3p0-5s6s_3s1` printed **2pi x 441.3327513(7) THz**. Pucher, Kristensen, Kroeze, 88Sr Reference Data (arXiv:2507.10487v2), Table 8, row 'Frequency'. Primary source as cited by this row is [34] Courtillot et al., Eur. Phys. J. D 33, 161 (2005). The loop goes from `5s6s 3S1` to `5s5p 3P0`.
- `sr88.transition_frequency.5s2_1s0-5s5p_3p0` printed **2pi x 429.22806641800701(9) THz**. Pucher, Kristensen, Kroeze, 88Sr Reference Data (arXiv:2507.10487v2), Table 11, row 'Frequency'. Primary source as cited by this row is [37] BIPM, Recommended value of the frequency of the 1S0-3P0 transition of 88Sr (CIPM 2021). The loop goes from `5s5p 3P0` to `5s2 1S0`.
- `sr88.transition_frequency.5s2_1s0-5s5p_3p2` printed **2pi x 446.647242704(2) THz**. Pucher, Kristensen, Kroeze, 88Sr Reference Data (arXiv:2507.10487v2), Table 12, row 'Frequency'. Primary source as cited by this row is [39] Trautmann et al., Phys. Rev. Research 5, 013219 (2023). The loop goes from `5s2 1S0` to `5s5p 3P2`.

### ritz closure · `li6.transition_frequency.2s1_2-2p1_2.sansonetti2011.via_nasiri2023`

The first row differs from the fitted interval by -147804.01 Hz (d = -24.651055). Following these rows around the loop gives -150435.27 Hz with a combined uncertainty of 6048.984 Hz (-24.869511 σ).

- `li6.transition_frequency.2s1_2-2p1_2.sansonetti2011.via_nasiri2023` printed **14903.2967320(2) cm^-1**. S. Nasiri, J. Liu, S. Bubin, M. Stanke, A. Kedziorski, L. Adamowicz, At. Data Nucl. Data Tables 149, 101559 (2023) (https://par.nsf.gov/servlets/purl/10444832), Table 8, block 2 2S1/2 -> 2 2P1/2, 6Li row 'exp. [122]'. Primary source as cited by this row is C. J. Sansonetti et al., Phys. Rev. Lett. 107, 023001 (2011). The loop goes from `2S1/2` to `2P1/2`.
- `li6.transition_frequency.2s1_2-2p1_2.cog.li2020` printed **446 789 596.109 4(8) MHz**. R. Li, Y. Wu, Y. Rui, B. Li, Y. Jiang, L. Ma, H. Wu, Phys. Rev. Lett. 124, 063002 (2020) (doi:10.1103/PhysRevLett.124.063002 (published PDF, faculty.ecnu.edu.cn copy)), Table I, row 'D1 COG'. The loop goes from `2P1/2` to `2S1/2`.

### ritz closure · `yb174.transition_frequency.6s2_1s0-6s6p_1p1.nizamani2010.kleinert2016`

The first row differs from the fitted interval by +6.4477505e+8 Hz (d = +10.746251). Following these rows around the loop gives +6.6223900e+8 Hz with a combined uncertainty of 60000030 Hz (+11.037311 σ).

- `yb174.transition_frequency.6s2_1s0-6s6p_1p1.nizamani2010.kleinert2016` printed **751 526 650(60) MHz**. Kleinert et al., Phys. Rev. A 94, 052511 (2016) (arXiv:1609.02218v2), Table VII row Yb-174 Ref. [10]. Primary source as cited by this row is Nizamani, McLoughlin, Hensinger, Phys. Rev. A 82, 043408 (2010). The loop goes from `6s2 1S0` to `6s6p 1P1`.
- `yb174.transition_frequency.6s2_1s0-6s6p_1p1.das2005.kleinert2016` printed **751 525 987.761(60) MHz**. Kleinert et al., Phys. Rev. A 94, 052511 (2016) (arXiv:1609.02218v2), Table VII row Yb-174 Ref. [12]. Primary source as cited by this row is Das, Barthwal, Banerjee, Natarajan, Phys. Rev. A 72, 032506 (2005). The loop goes from `6s6p 1P1` to `6s2 1S0`.

### ritz closure · `ca40+.ionization_energy.nist.andrijauskas2021`

The first row differs from the fitted interval by -6.7793405e+9 Hz (d = -7.5326006). Following these rows around the loop gives -6.7820000e+9 Hz with a combined uncertainty of 9.0012499e+08 Hz (-7.5345092 σ).

- `ca40+.ionization_energy.nist.andrijauskas2021` printed **2 870 568.8(9) GHz**. Andrijauskas, Vogel, Mokhberi, Schmidt-Kaler, Phys. Rev. Lett. 127, 203001 (2021) (arXiv:2009.01070v1), Table II first row 'accepted value from Ref. [33]'. Primary source as cited by this row is Kramida, Ralchenko, Reader and NIST ASD Team, NIST Atomic Spectra Database v5.5.6. The loop goes from `4S1/2` to `@ionization limit`.
- `ca40+.ionization_energy.all.andrijauskas2021` printed **2 870 575.582(15) GHz**. Andrijauskas, Vogel, Mokhberi, Schmidt-Kaler, Phys. Rev. Lett. 127, 203001 (2021) (arXiv:2009.01070v1), Abstract; Table II row 'Complete set nS1/2, nD5/2'. The loop goes from `@ionization limit` to `4S1/2`.

### ritz closure · `ca40+.transition_frequency.4s_2s1_2-3d_2d5_2.chwalla2009`

The first row differs from the fitted interval by -6.9974173 Hz (d = -6.9974173). Following these rows around the loop gives -7.2 Hz with a combined uncertainty of 1.1661904 Hz (-6.1739491 σ).

- `ca40+.transition_frequency.4s_2s1_2-3d_2d5_2.chwalla2009` printed **411 042 129 776 393.2(1.0) Hz**. Chwalla et al., Phys. Rev. Lett. 102, 023002 (2009) (arXiv:0806.1414v1), Abstract; p.3 text and Table I (total error 1.0 Hz). The loop goes from `4S1/2` to `3D5/2`.
- `ca40+.transition_frequency.4s_2s1_2-3d_2d5_2.guevarabertsch2026` printed **411 042 129 776 400.4+-0.6 Hz**. Guevara-Bertsch, Joshi, Hussain, Blatt, Roos, arXiv:2609.15844 (2026) (arXiv:2609.15844v3), Abstract; Table III row 'Absolute frequency'. The loop goes from `3D5/2` to `4S1/2`.

### ritz closure · `ca40+.transition_frequency.4s_2s1_2-3d_2d5_2.huang2012_june2011`

The first row differs from the fitted interval by -7.4974173 Hz (d = -6.8158339). Following these rows around the loop gives -7.7 Hz with a combined uncertainty of 1.2529964 Hz (-6.145269 σ).

- `ca40+.transition_frequency.4s_2s1_2-3d_2d5_2.huang2012_june2011` printed **411 042 129 776 392.7(1.1) Hz**. Huang et al., Phys. Rev. A 85, 030503 (2012) (arXiv:1111.5174v1), p.6 text after Table II, June 2011 value. The loop goes from `4S1/2` to `3D5/2`.
- `ca40+.transition_frequency.4s_2s1_2-3d_2d5_2.guevarabertsch2026` printed **411 042 129 776 400.4+-0.6 Hz**. Guevara-Bertsch, Joshi, Hussain, Blatt, Roos, arXiv:2609.15844 (2026) (arXiv:2609.15844v3), Abstract; Table III row 'Absolute frequency'. The loop goes from `3D5/2` to `4S1/2`.

### ritz closure · `ca40+.ionization_energy.mokhberi2019`

The first row differs from the fitted interval by -5.3537556e+9 Hz (d = -5.5806895). Following these rows around the loop gives -5.3564150e+9 Hz with a combined uncertainty of 9.5945313e+08 Hz (-5.5827793 σ).

- `ca40+.ionization_energy.mokhberi2019` printed **95 751.916(32) cm^-1**. Mokhberi et al., J. Phys. B 52, 214001 (2019) (arXiv:1902.04391v3), Abstract; Table V row 2018. The loop goes from `4S1/2` to `@ionization limit`.
- `ca40+.ionization_energy.all.andrijauskas2021` printed **2 870 575.582(15) GHz**. Andrijauskas, Vogel, Mokhberi, Schmidt-Kaler, Phys. Rev. Lett. 127, 203001 (2021) (arXiv:2009.01070v1), Abstract; Table II row 'Complete set nS1/2, nD5/2'. The loop goes from `@ionization limit` to `4S1/2`.

### ritz closure · `sr88+.transition_frequency.5s_2s1_2-4d_2d5_2.barwood2014`

The first row differs from the fitted interval by +1.3384580 Hz (d = +5.5769084). Following these rows around the loop gives +1.337 Hz with a combined uncertainty of 0.244 Hz (+5.4795082 σ).

- `sr88+.transition_frequency.5s_2s1_2-4d_2d5_2.barwood2014` printed **444 779 044 095 486.71(0.24) Hz**. Margolis, Panfilo, Petit, Oates, Ido, Bize, Metrologia 61, 035005 (2024) (CIPM recommended values of standard frequencies: 2021 update) (arXiv:2401.14537v1), Table 2, nu10 88Sr+, label q31, reference [43]. Primary source as cited by this row is Barwood et al., Phys. Rev. A 89, 050501 (2014). The loop goes from `5S1/2` to `4D5/2`.
- `sr88+.transition_frequency.5s_2s1_2-4d_2d5_2.lindvall2025_tai` printed **444 779 044 095 485.373(44) Hz**. Lindvall, Fordell, Hanhijarvi, Dolezal, Rahm, Weyers, Wallin, Phys. Rev. Applied (2025), DOI 10.1103/czlf-bfvp (arXiv:2509.05964v2), Abstract; Sec. V.B text and Table IV. The loop goes from `4D5/2` to `5S1/2`.

## Rows left out

Comparison and Ritz exclusions are listed where the row cannot supply a key or graph edge.

### Ba+

- `ba+.branching_ratio.6p_1_2-5d_3_2.davidson1992.via_demunshi2015` (comparison omitted because isotope unspecified or composite).
- `ba+.branching_ratio.6p_1_2-5d_3_2.gallagher1967.via_demunshi2015` (comparison omitted because isotope unspecified or composite).
- `ba+.branching_ratio.6p_1_2-6s_1_2.davidson1992.via_demunshi2015` (comparison omitted because isotope unspecified or composite).
- `ba+.branching_ratio.6p_1_2-6s_1_2.gallagher1967.via_demunshi2015` (comparison omitted because isotope unspecified or composite).
- `ba+.decay_rate.6p_3_2-5d_3_2.gallagher1967.via_kurz2008` (comparison omitted because isotope unspecified or composite).
- `ba+.decay_rate.6p_3_2-5d_3_2.kastberg1993.via_kurz2008` (comparison omitted because isotope unspecified or composite).
- `ba+.decay_rate.6p_3_2-5d_5_2.gallagher1967.via_kurz2008` (comparison omitted because isotope unspecified or composite).
- `ba+.decay_rate.6p_3_2-5d_5_2.kastberg1993.via_kurz2008` (comparison omitted because isotope unspecified or composite).
- `ba+.decay_rate.6p_3_2-6s_1_2.gallagher1967.via_kurz2008` (comparison omitted because isotope unspecified or composite).
- `ba+.decay_rate.6p_3_2-6s_1_2.kastberg1993.via_kurz2008` (comparison omitted because isotope unspecified or composite).
- `ba+.g_factor.6s_2s1_2.marx1998.via_arnold2020` (comparison omitted because isotope unspecified or composite).
- `ba+.lifetime.5d3_2.gurell2007.via_kaur2020` (comparison omitted because isotope unspecified or composite).
- `ba+.lifetime.5d3_2.yu1997.via_kaur2020` (comparison omitted because isotope unspecified or composite).
- `ba+.lifetime.5d5_2.gurell2007.via_kaur2020` (comparison omitted because isotope unspecified or composite).
- `ba+.lifetime.5d_5_2.madej1990.via_mohanty2015` (comparison omitted because isotope unspecified or composite).
- `ba+.lifetime.5d_5_2.mohanty2015` (comparison omitted because isotope unspecified or composite).
- `ba+.lifetime.5d_5_2.nagourney1986.via_mohanty2015` (comparison omitted because isotope unspecified or composite).
- `ba+.lifetime.5d_5_2.plumelle1980.via_mohanty2015` (comparison omitted because isotope unspecified or composite).
- `ba+.lifetime.5d_5_2.royen2007.via_mohanty2015` (comparison omitted because isotope unspecified or composite).
- `ba+.lifetime.5d_5_2.yu1997.via_auchter2014` (comparison omitted because isotope unspecified or composite).
- `ba+.lifetime.6p1_2.gallagher1967.via_kaur2020` (comparison omitted because isotope unspecified or composite).
- `ba+.lifetime.6p1_2.pinnington1995.via_kaur2020` (comparison omitted because isotope unspecified or composite).
- `ba+.lifetime.6p3_2.gallagher1967.via_kaur2020` (comparison omitted because isotope unspecified or composite).
- `ba+.lifetime.6p3_2.kuske1978.via_kaur2020` (comparison omitted because isotope unspecified or composite).
- `ba+.lifetime.6p_1_2.kuske1978.via_demunshi2015` (comparison omitted because isotope unspecified or composite).
- `ba+.lifetime.6p_3_2.andra1973.via_dutta2016` (comparison omitted because isotope unspecified or composite).
- `ba+.lifetime.6p_3_2.pinnington1995.via_kurz2008` (comparison omitted because isotope unspecified or composite).
- `ba+.lifetime.7p1_2.pinnington1995.via_kaur2020` (comparison omitted because isotope unspecified or composite).
- `ba+.lifetime.7p3_2.pinnington1995.via_kaur2020` (comparison omitted because isotope unspecified or composite).
- `ba+.transition_frequency.5d_3_2-5d_5_2.whitford1994.via_arnold2020` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `ba+.transition_frequency.6s_1_2-5d_3_2.dijck2015.via_arnold2020` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `ba130+.isotope_shift.6s_1_2-6p_1_2.via_hucul2017` (comparison omitted because primary measurement unspecified).
- `ba132+.isotope_shift.6s_1_2-6p_1_2.via_hucul2017` (comparison omitted because primary measurement unspecified).
- `ba134+.isotope_shift.5d_3_2-6p_1_2.via_hucul2017` (comparison omitted because primary measurement unspecified).
- `ba134+.isotope_shift.6s_1_2-6p_1_2.via_hucul2017` (comparison omitted because primary measurement unspecified).
- `ba135+.hyperfine_constant.5d_3_2.a.via_hucul2017` (comparison omitted because primary measurement unspecified).
- `ba135+.hyperfine_constant.5d_3_2.b.via_hucul2017` (comparison omitted because primary measurement unspecified).
- `ba135+.hyperfine_constant.6p_1_2.a.via_hucul2017` (comparison omitted because primary measurement unspecified).
- `ba135+.hyperfine_constant.6s_1_2.a.via_hucul2017` (comparison omitted because primary measurement unspecified).
- `ba135+.isotope_shift.5d_3_2-6p_1_2.via_hucul2017` (comparison omitted because hyperfine centroid or component unspecified).
- `ba135+.isotope_shift.6s_1_2-6p_1_2.via_hucul2017` (comparison omitted because hyperfine centroid or component unspecified).
- `ba136+.isotope_shift.5d_3_2-6p_1_2.via_hucul2017` (comparison omitted because primary measurement unspecified).
- `ba136+.isotope_shift.6s_1_2-6p_1_2.via_hucul2017` (comparison omitted because primary measurement unspecified).
- `ba137+.hyperfine_constant.5d_3_2.a.via_hucul2017` (comparison omitted because primary measurement unspecified).
- `ba137+.hyperfine_constant.5d_3_2.b.via_hucul2017` (comparison omitted because primary measurement unspecified).
- `ba137+.hyperfine_constant.6p_1_2.a.via_hucul2017` (comparison omitted because primary measurement unspecified).
- `ba137+.hyperfine_constant.6s_1_2.a.via_hucul2017` (comparison omitted because primary measurement unspecified).
- `ba137+.isotope_shift.5d_3_2-6p_1_2.via_hucul2017` (comparison omitted because hyperfine centroid or component unspecified).
- `ba137+.isotope_shift.5d_3_2-6p_1_2.villemoes1993.via_sherman2007` (comparison omitted because hyperfine centroid or component unspecified).
- `ba137+.isotope_shift.5d_3_2-6p_3_2.villemoes1993.via_sherman2007` (comparison omitted because hyperfine centroid or component unspecified).
- `ba137+.isotope_shift.5d_5_2-6p_3_2.villemoes1993.via_sherman2007` (comparison omitted because hyperfine centroid or component unspecified).
- `ba137+.isotope_shift.6s_1_2-6p_1_2.via_hucul2017` (comparison omitted because hyperfine centroid or component unspecified).
- `ba137+.isotope_shift.6s_1_2-6p_1_2.wendt1984.via_sherman2007` (comparison omitted because hyperfine centroid or component unspecified).
- `ba137+.isotope_shift.6s_1_2-6p_3_2.wendt1984.via_sherman2007` (comparison omitted because hyperfine centroid or component unspecified).
- `ba138+.branching_ratio.5d_5_2-5d_3_2.auchter2014` (comparison omitted because branching fraction or ratio of branches unspecified).
- `ba138+.branching_ratio.5d_5_2-6s_1_2.auchter2014` (comparison omitted because branching fraction or ratio of branches unspecified).
- `ba138+.branching_ratio.6p_1_2-5d_3_2.demunshi2015` (comparison omitted because branching fraction or ratio of branches unspecified).
- `ba138+.branching_ratio.6p_1_2-6s_1_2.demunshi2015` (comparison omitted because branching fraction or ratio of branches unspecified).
- `ba138+.branching_ratio.6p_3_2-5d_3_2.dutta2016` (comparison omitted because branching fraction or ratio of branches unspecified).
- `ba138+.branching_ratio.6p_3_2-5d_5_2.dutta2016` (comparison omitted because branching fraction or ratio of branches unspecified).
- `ba138+.branching_ratio.6p_3_2-6s_1_2.dutta2016` (comparison omitted because branching fraction or ratio of branches unspecified).
- `ba138+.magic_wavelength.6s_2s1_2-5d_2d5_2.chanu2020` (comparison omitted because unverified unit 'THz').
- `ba138+.other_branching_combination.p.zhang2020` (comparison omitted because no verified labels for other:branching_combination).
- `ba138+.other_branching_combination.q.zhang2020` (comparison omitted because no verified labels for other:branching_combination).
- `ba138+.other_g_factor_ratio.5d_5_2-6s_1_2.arnold2020` (comparison omitted because no verified labels for other:g_factor_ratio).
- `ba138+.other_light_shift_ratio.6s_1_2-5d_3_2.1111nm.sherman2008` (comparison omitted because no verified labels for other:light_shift_ratio).
- `ba138+.other_light_shift_ratio.6s_1_2-5d_3_2.514nm.sherman2005` (comparison omitted because no verified labels for other:light_shift_ratio).
- `ba138+.other_matrix_element_ratio.r0.zhang2020` (comparison omitted because no verified labels for other:matrix_element_ratio).
- `ba138+.other_matrix_element_ratio.r1_over_r0.zhang2020` (comparison omitted because no verified labels for other:matrix_element_ratio).
- `ba138+.other_matrix_element_ratio.r2_over_r0.zhang2020` (comparison omitted because no verified labels for other:matrix_element_ratio).
- `ba138+.other_matrix_element_ratio.r2_over_r1.zhang2020` (comparison omitted because no verified labels for other:matrix_element_ratio).
- `ba138+.reduced_e1.5d_3_2-6p_1_2.demunshi2015` (comparison omitted because reduced matrix element normalization unspecified).
- `ba138+.reduced_e1.5d_3_2-6p_3_2.kurz2008` (comparison omitted because reduced matrix element normalization unspecified).
- `ba138+.reduced_e1.5d_5_2-6p_3_2.kurz2008` (comparison omitted because reduced matrix element normalization unspecified).
- `ba138+.reduced_e1.6s_1_2-6p_1_2.demunshi2015` (comparison omitted because reduced matrix element normalization unspecified).
- `ba138+.reduced_e1.6s_1_2-6p_3_2.kurz2008` (comparison omitted because reduced matrix element normalization unspecified).

### Ba

- `ba.branching_ratio.6s6p_1p1-6s5d_3d1.de2009` (comparison omitted because isotope unspecified or composite).
- `ba.decay_rate.5d6p_3d1-5d2_3f2.niggli1987.de2015` (comparison omitted because isotope unspecified or composite).
- `ba.decay_rate.5d6p_3d1-6s2_1s0.de2008thesis` (comparison omitted because isotope unspecified or composite).
- `ba.decay_rate.5d6p_3d1-6s2_1s0.niggli1987.de2015` (comparison omitted because isotope unspecified or composite).
- `ba.decay_rate.5d6p_3d1-6s5d_3d1.de2009` (comparison omitted because isotope unspecified or composite).
- `ba.decay_rate.5d6p_3d1-6s5d_3d1.niggli1987.de2015` (comparison omitted because isotope unspecified or composite).
- `ba.decay_rate.5d6p_3d1-6s5d_3d2.de2009` (comparison omitted because isotope unspecified or composite).
- `ba.decay_rate.5d6p_3d1-6s5d_3d2.niggli1987.de2015` (comparison omitted because isotope unspecified or composite).
- `ba.decay_rate.6s6p_1p1-6s2_1s0.bizzarri1990.de2015` (comparison omitted because isotope unspecified or composite).
- `ba.decay_rate.6s6p_1p1-6s2_1s0.niggli_bizzarri.de2009` (comparison omitted because isotope unspecified or composite).
- `ba.decay_rate.6s6p_1p1-6s5d_1d2.bizzarri1990.de2015` (comparison omitted because isotope unspecified or composite).
- `ba.decay_rate.6s6p_1p1-6s5d_1d2.niggli_bizzarri.de2009` (comparison omitted because isotope unspecified or composite).
- `ba.decay_rate.6s6p_1p1-6s5d_3d1.bizzarri1990.de2015` (comparison omitted because isotope unspecified or composite).
- `ba.decay_rate.6s6p_1p1-6s5d_3d1.niggli_bizzarri.de2009` (comparison omitted because isotope unspecified or composite).
- `ba.decay_rate.6s6p_1p1-6s5d_3d2.bizzarri1990.de2015` (comparison omitted because isotope unspecified or composite).
- `ba.decay_rate.6s6p_1p1-6s5d_3d2.niggli_bizzarri.de2009` (comparison omitted because isotope unspecified or composite).
- `ba.decay_rate.6s6p_3p1-6s2_1s0.brust1995.dammalapati2009` (comparison omitted because isotope unspecified or composite).
- `ba.decay_rate.6s6p_3p1-6s2_1s0.brust1995.de2015` (comparison omitted because isotope unspecified or composite).
- `ba.decay_rate.6s6p_3p1-6s5d_3d1.brust1995.dammalapati2009` (comparison omitted because isotope unspecified or composite).
- `ba.decay_rate.6s6p_3p1-6s5d_3d1.brust1995.de2015` (comparison omitted because isotope unspecified or composite).
- `ba.decay_rate.6s6p_3p1-6s5d_3d2.brust1995.dammalapati2009` (comparison omitted because isotope unspecified or composite).
- `ba.decay_rate.6s6p_3p1-6s5d_3d2.brust1995.de2015` (comparison omitted because isotope unspecified or composite).
- `ba.ionization_energy.6s2_1s0.curry2004` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `ba.ionization_energy.6s2_1s0.curry2004.ev` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `ba.isotope_shift.6s2_1s0-6s6p_1p1.138-134.vanwijngaarden1995` (comparison omitted because isotope unspecified or composite).
- `ba.isotope_shift.6s2_1s0-6s6p_1p1.138-135.vanwijngaarden1995` (comparison omitted because isotope unspecified or composite).
- `ba.isotope_shift.6s2_1s0-6s6p_1p1.138-136.vanwijngaarden1995` (comparison omitted because isotope unspecified or composite).
- `ba.isotope_shift.6s2_1s0-6s6p_1p1.138-137.vanwijngaarden1995` (comparison omitted because isotope unspecified or composite).
- `ba.isotope_shift.6s2_1s0-6s6p_3p1.138-134.grundevik1983` (comparison omitted because isotope unspecified or composite).
- `ba.isotope_shift.6s2_1s0-6s6p_3p1.138-135.grundevik1983` (comparison omitted because isotope unspecified or composite).
- `ba.isotope_shift.6s2_1s0-6s6p_3p1.138-136.grundevik1983` (comparison omitted because isotope unspecified or composite).
- `ba.isotope_shift.6s2_1s0-6s6p_3p1.138-137.grundevik1983` (comparison omitted because isotope unspecified or composite).
- `ba.isotope_shift.6s5d_3d1-6s6p_1p1.136-134.dammalapati2009` (comparison omitted because isotope unspecified or composite).
- `ba.isotope_shift.6s5d_3d1-6s6p_1p1.137-135.dammalapati2009` (comparison omitted because isotope unspecified or composite).
- `ba.isotope_shift.6s5d_3d1-6s6p_1p1.138-134.dammalapati2009` (comparison omitted because isotope unspecified or composite).
- `ba.isotope_shift.6s5d_3d1-6s6p_1p1.138-135.dammalapati2009` (comparison omitted because isotope unspecified or composite).
- `ba.isotope_shift.6s5d_3d1-6s6p_1p1.138-136.dammalapati2009` (comparison omitted because isotope unspecified or composite).
- `ba.isotope_shift.6s5d_3d1-6s6p_1p1.138-137.dammalapati2009` (comparison omitted because isotope unspecified or composite).
- `ba.isotope_shift.6s5d_3d2-6s6p_1p1.136-134.dammalapati2009` (comparison omitted because isotope unspecified or composite).
- `ba.isotope_shift.6s5d_3d2-6s6p_1p1.138-134.dammalapati2009` (comparison omitted because isotope unspecified or composite).
- `ba.isotope_shift.6s5d_3d2-6s6p_1p1.138-136.dammalapati2009` (comparison omitted because isotope unspecified or composite).
- `ba.isotope_shift.6s5d_3d2-6s6p_1p1.138-137.dammalapati2009` (comparison omitted because isotope unspecified or composite).
- `ba.lifetime.5d2_3f2.de2015` (comparison omitted because isotope unspecified or composite).
- `ba.lifetime.5d6p_3d1.brecht1973.de2015` (comparison omitted because isotope unspecified or composite).
- `ba.lifetime.6s6p_1p1.dammalapati2006thesis.de2015` (comparison omitted because isotope unspecified or composite).
- `ba.lifetime.6s6p_1p1.lurio.dammalapati2009` (comparison omitted because isotope unspecified or composite).
- `ba.lifetime.6s6p_3p1.scielzo2006.dammalapati2009` (comparison omitted because isotope unspecified or composite).
- `ba.lifetime.6s6p_3p1.scielzo2006.de2015` (comparison omitted because isotope unspecified or composite).
- `ba.other_cascade_loss.5d2_3f2-6s5d_3d3.de2015` (comparison omitted because isotope unspecified or composite).
- `ba.other_photons_per_leak.6s6p_1p1.de2009` (comparison omitted because isotope unspecified or composite).
- `ba.polarizability.6s2_1s0.schwartz1974` (comparison omitted because isotope unspecified or composite).
- `ba134.isotope_shift.6s2_1s0-6s6p_1p1.bekk1979.choi2024` (comparison omitted because isotope-shift reference or convention unspecified).
- `ba134.isotope_shift.6s5d_3d1-5d6p_3d1.grundevik1983.choi2024` (comparison omitted because isotope-shift reference or convention unspecified).
- `ba135.isotope_shift.6s2_1s0-6s6p_1p1.bekk1979.choi2024` (comparison omitted because hyperfine centroid or component unspecified).
- `ba135.isotope_shift.6s5d_3d1-5d6p_3d1.grundevik1983.choi2024` (comparison omitted because hyperfine centroid or component unspecified).
- `ba136.isotope_shift.6s2_1s0-6s6p_1p1.bekk1979.choi2024` (comparison omitted because isotope-shift reference or convention unspecified).
- `ba136.isotope_shift.6s5d_3d1-5d6p_3d1.grundevik1983.choi2024` (comparison omitted because isotope-shift reference or convention unspecified).
- `ba137.isotope_shift.6s2_1s0-6s6p_1p1.bekk1979.choi2024` (comparison omitted because hyperfine centroid or component unspecified).
- `ba137.isotope_shift.6s5d_3d1-5d6p_3d1.grundevik1983.choi2024` (comparison omitted because hyperfine centroid or component unspecified).
- `ba138.transition_frequency.6s2_1s0-6s6p_3p1.dammalapati2009` (comparison omitted because external reference offset or partial photon frequency and Ritz omitted because external reference offset).

### Be+

- `be11+.isotope_shift.d1.be9.krieger2016` (comparison omitted because hyperfine centroid or component unspecified).
- `be11+.isotope_shift.d2.be9.krieger2016` (comparison omitted because hyperfine centroid or component unspecified).
- `be7+.isotope_shift.d1.be9.krieger2016` (comparison omitted because hyperfine centroid or component unspecified).
- `be7+.isotope_shift.d2.be9.krieger2016` (comparison omitted because hyperfine centroid or component unspecified).
- `be9+.hyperfine_constant.2p1_2.a.bollinger1985.via_nortershauser2009` (comparison omitted because primary measurement unspecified).
- `be9+.hyperfine_constant.2s1_2.a.ao2026` (comparison omitted because principal quantum number missing in '2S1/2').
- `be9+.hyperfine_constant.2s1_2.a.nakamura2002.via_ao2026` (comparison omitted because principal quantum number missing in '2S1/2').
- `be9+.hyperfine_constant.2s1_2.a.okada1998.via_ao2026` (comparison omitted because principal quantum number missing in '2S1/2').
- `be9+.hyperfine_constant.2s1_2.a.wineland1983.via_ao2026` (comparison omitted because principal quantum number missing in '2S1/2').
- `be9+.other_diamagnetic_coefficient.2s_2s1_2.shiga2011` (comparison omitted because no verified labels for other:hyperfine_diamagnetic_coefficient).
- `be9+.other_g_factor_ratio.2s_2s1_2.shiga2011` (comparison omitted because no verified labels for other:g_factor_ratio).
- `be9+.transition_frequency.2s_2s1_2-2p_1_2.bollinger1985.via_krieger2016` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `be9+.transition_frequency.2s_2s1_2-2p_1_2.run2.krieger2016` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `be9+.transition_frequency.2s_2s1_2-2p_3_2.bollinger1985.via_krieger2016` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).

### Ca+

- `ca+.branching_ratio.4p_2p3_2-s_over_d.gallagher1967` (comparison omitted because isotope unspecified or composite).
- `ca+.ionization_energy.edlen1956` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `ca+.ionization_energy.nist1999` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `ca+.ionization_energy.xu1998` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `ca+.level_energy.5p_2p3_2.sugar1979` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `ca+.lifetime.3d_2d5_2.knoop2004_cloud` (comparison omitted because isotope unspecified or composite).
- `ca+.lifetime.3d_2d5_2.knoop2004_single_lsf` (comparison omitted because isotope unspecified or composite).
- `ca+.lifetime.3d_2d5_2.knoop2004_single_mle` (comparison omitted because isotope unspecified or composite).
- `ca40+.branching_ratio.4p_2p3_2-s_over_d.gerritsma2008` (comparison omitted because branching fraction or ratio of branches unspecified).
- `ca40+.decay_rate.3d_2d5_2-4s_2s1_2.shao2017` (comparison omitted because total spontaneous rate or partial Einstein A unspecified).
- `ca40+.decay_rate.4p_2p1_2-3d_2d3_2.hettrich2015` (comparison omitted because total spontaneous rate or partial Einstein A unspecified).
- `ca40+.decay_rate.4p_2p1_2-4s_2s1_2.hettrich2015` (comparison omitted because total spontaneous rate or partial Einstein A unspecified).
- `ca40+.decay_rate.4p_2p3_2-s_plus_d3_2.meir2020` (comparison omitted because unresolved state label '4s 2S1/2 + 3d 2D3/2').
- `ca40+.magic_wavelength.4s_2s1_2-3d_2d5_2_ir.huang2022` (comparison omitted because wavelength crossing, optical convention or medium conditions unspecified).
- `ca40+.magic_wavelength.4s_2s1_2-3d_2d5_2_mj1_2.liu2015` (comparison omitted because wavelength crossing, optical convention or medium conditions unspecified).
- `ca40+.magic_wavelength.4s_2s1_2-3d_2d5_2_mj3_2.liu2015` (comparison omitted because wavelength crossing, optical convention or medium conditions unspecified).
- `ca40+.other.frequency_ratio_sr87_ca40.matsubara2012` (comparison omitted because unresolved state label '87Sr 1S0-3P0').
- `ca40+.other.frequency_ratio_sr88_ca40_clock.sokolik2026` (comparison omitted because unresolved state label '88Sr+ 5S1/2-4D5/2').
- `ca40+.other.g_factor_ratio_d5_2_s1_2.ma2024` (comparison omitted because no verified labels for other:g_factor_ratio).
- `ca40+.other.g_factor_ratio_d5_2_s1_2.mcmahon2026_penning` (comparison omitted because no verified labels for other:g_factor_ratio).
- `ca40+.other.g_factor_ratio_d5_2_s1_2.mcmahon2026_rf` (comparison omitted because no verified labels for other:g_factor_ratio).
- `ca40+.other.g_factor_ratio_d5_2_s1_2.zhang2026` (comparison omitted because no verified labels for other:g_factor_ratio).
- `ca40+.quantum_defect.d5_2_dmude.andrijauskas2021` (comparison omitted because unresolved state label 'nD5/2').
- `ca40+.quantum_defect.d5_2_mu0.andrijauskas2021` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `ca40+.quantum_defect.d5_2_mu1.andrijauskas2021` (comparison omitted because unresolved state label 'nD5/2').
- `ca40+.quantum_defect.f5_2_dmude.mokhberi2019` (comparison omitted because unresolved state label 'n F5/2').
- `ca40+.quantum_defect.f5_2_mu0.mokhberi2019` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `ca40+.quantum_defect.f5_2_mu1.mokhberi2019` (comparison omitted because unresolved state label 'n F5/2').
- `ca40+.quantum_defect.p1_2_dmude.mokhberi2019` (comparison omitted because unresolved state label 'n P1/2').
- `ca40+.quantum_defect.p1_2_mu0.mokhberi2019` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `ca40+.quantum_defect.p1_2_mu1.mokhberi2019` (comparison omitted because unresolved state label 'n P1/2').
- `ca40+.quantum_defect.s1_2_dmude.andrijauskas2021` (comparison omitted because unresolved state label 'nS1/2').
- `ca40+.quantum_defect.s1_2_mu0.andrijauskas2021` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `ca40+.quantum_defect.s1_2_mu1.andrijauskas2021` (comparison omitted because unresolved state label 'nS1/2').
- `ca40+.transition_frequency.3d_2d3_2-23p_2p1_2.mokhberi2019` (Ritz omitted because signed order of the two levels unspecified).
- `ca40+.transition_frequency.3d_2d3_2-4p_2p1_2.gebert2015` (Ritz omitted because signed order of the two levels unspecified).
- `ca40+.transition_frequency.4s_2s1_2-3d_2d5_2.matsubara2008` (comparison omitted because multiple primary measurements are named).
- `ca42+.isotope_shift.3d_2d3_2-4p_2p1_2.gebert2015` (comparison omitted because principal quantum number missing in '2D3/2').
- `ca42+.isotope_shift.4s_2s1_2-3d_2d5_2.knollmann2019` (comparison omitted because isotope-shift reference or convention unspecified).
- `ca42+.isotope_shift.4s_2s1_2-4p_2p1_2.gebert2015` (comparison omitted because principal quantum number missing in '2S1/2').
- `ca42+.isotope_shift.4s_2s1_2-4p_2p3_2.shi2017` (comparison omitted because principal quantum number missing in '2S1/2').
- `ca42+.other.splitting_isotope_shift_4p.shi2017` (comparison omitted because principal quantum number missing in '2P1/2').
- `ca43+.hyperfine_constant.3d_2d3_2_a.nortershauser1998` (comparison omitted because multiple primary measurements are named).
- `ca43+.hyperfine_constant.3d_2d3_2_b.nortershauser1998` (comparison omitted because multiple primary measurements are named).
- `ca43+.hyperfine_constant.3d_2d5_2_a.nortershauser1998` (comparison omitted because multiple primary measurements are named).
- `ca43+.hyperfine_constant.3d_2d5_2_b.nortershauser1998` (comparison omitted because multiple primary measurements are named).
- `ca43+.hyperfine_constant.4p_2p1_2_a.nortershauser1998` (comparison omitted because multiple primary measurements are named).
- `ca43+.hyperfine_constant.4p_2p3_2_a.nortershauser1998` (comparison omitted because multiple primary measurements are named).
- `ca43+.hyperfine_constant.4p_2p3_2_b.nortershauser1998` (comparison omitted because multiple primary measurements are named).
- `ca43+.isotope_shift.4s_2s1_2-3d_2d5_2.arbes1994` (comparison omitted because hyperfine centroid or component unspecified).
- `ca43+.other.nuclear_magnetic_moment.hanley2021` (comparison omitted because no verified labels for other:nuclear_magnetic_moment).
- `ca43+.transition_frequency.4s_2s1_2_f4m0-f3m1.hanley2021` (comparison omitted because unresolved state label '4s 2S1/2 F=4 M=0' and Ritz omitted because interval at an applied field).
- `ca44+.isotope_shift.3d_2d3_2-4p_2p1_2.gebert2015` (comparison omitted because principal quantum number missing in '2D3/2').
- `ca44+.isotope_shift.4s_2s1_2-3d_2d5_2.knollmann2019` (comparison omitted because isotope-shift reference or convention unspecified).
- `ca44+.isotope_shift.4s_2s1_2-4p_2p1_2.gebert2015` (comparison omitted because principal quantum number missing in '2S1/2').
- `ca44+.isotope_shift.4s_2s1_2-4p_2p3_2.shi2017` (comparison omitted because principal quantum number missing in '2S1/2').
- `ca44+.other.splitting_isotope_shift_4p.shi2017` (comparison omitted because principal quantum number missing in '2P1/2').
- `ca48+.isotope_shift.3d_2d3_2-4p_2p1_2.gebert2015` (comparison omitted because principal quantum number missing in '2D3/2').
- `ca48+.isotope_shift.4s_2s1_2-3d_2d5_2.knollmann2019` (comparison omitted because isotope-shift reference or convention unspecified).
- `ca48+.isotope_shift.4s_2s1_2-4p_2p1_2.gebert2015` (comparison omitted because principal quantum number missing in '2S1/2').
- `ca48+.isotope_shift.4s_2s1_2-4p_2p3_2.shi2017` (comparison omitted because principal quantum number missing in '2S1/2').
- `ca48+.other.splitting_isotope_shift_4p.shi2017` (comparison omitted because principal quantum number missing in '2P1/2').

### Ca

- `ca.ionization_energy.miyabe2006` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `ca.ionization_energy.nistasd` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `ca.ionization_energy.pak2022` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `ca.level_energy.4s4p_1p1_cg.risberg1968` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `ca.level_energy.4s4p_1p1_cg.salumbides2011` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `ca.lifetime.3d4s_1d2.husain1986` (comparison omitted because isotope unspecified or composite).
- `ca.lifetime.3d4s_1d2.pasternack1980` (comparison omitted because isotope unspecified or composite).
- `ca.lifetime.4p2_1s0.jonsson1984` (comparison omitted because isotope unspecified or composite).
- `ca.lifetime.4p2_3p0.jonsson1984` (comparison omitted because isotope unspecified or composite).
- `ca.lifetime.4p2_3p1.jonsson1984` (comparison omitted because isotope unspecified or composite).
- `ca.lifetime.4p2_3p2.jonsson1984` (comparison omitted because isotope unspecified or composite).
- `ca.lifetime.4s4d_3d1.jonsson1984` (comparison omitted because isotope unspecified or composite).
- `ca.lifetime.4s4d_3d2.jonsson1984` (comparison omitted because isotope unspecified or composite).
- `ca.lifetime.4s4d_3d3.jonsson1984` (comparison omitted because isotope unspecified or composite).
- `ca.lifetime.4s4p_1p1.salumbides2011_mean` (comparison omitted because isotope unspecified or composite).
- `ca.lifetime.4s4p_3p1.drozdowski1997` (comparison omitted because isotope unspecified or composite).
- `ca.lifetime.4s8s_3s1.hansen1983` (comparison omitted because isotope unspecified or composite).
- `ca.other_einstein_a.4s4p_3p-4s5s_3s.smith1975` (comparison omitted because isotope unspecified or composite).
- `ca.other_quadratic_zeeman.1s0-3p1.measured_degenhardt2005` (comparison omitted because isotope unspecified or composite).
- `ca.polarizability.1s0-3p1_dalpha_avg.sterr2004` (comparison omitted because isotope unspecified or composite).
- `ca.polarizability.1s0-3p1_dalpha_par.zeiske1995` (comparison omitted because isotope unspecified or composite).
- `ca.polarizability.1s0-3p1_dalpha_perp.zeiske1995` (comparison omitted because isotope unspecified or composite).
- `ca.polarizability.4s2_1s0.miller1976` (comparison omitted because isotope unspecified or composite).
- `ca.polarizability.4s4p_3p1_tensor.yanagimachi2002` (comparison omitted because isotope unspecified or composite).
- `ca.quantum_defect.4snp_3p2_d0.vaillant2012` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `ca.quantum_defect.4snp_3p2_d2.vaillant2012` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `ca.quantum_defect.4snp_3p2_d4.vaillant2012` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `ca.quantum_defect.4sns_1s0_d0.gentile1990_zel` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `ca.quantum_defect.4sns_1s0_d1.gentile1990_zel` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `ca.transition_frequency.1s0-3p1.stenger2000` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `ca.transition_frequency.4s4p_3p1-4s5s_3s1.sugarcorliss` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `ca.transition_frequency.4s4p_3p2-4s5s_3s1.sugarcorliss` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `ca40.level_energy.4s4p_1p1.salumbides2011` (comparison omitted because energy zero unspecified and Ritz omitted because energy zero unspecified).
- `ca40.other_ac_stark_coefficient.1s0-1p1.salumbides2011` (comparison omitted because no verified labels for other:ac_stark_coefficient).
- `ca40.other_binding_energy.x1sigmag_v38_j2.pachomow2017` (comparison omitted because unresolved state label '40Ca2 X1Sigma_g+ v=38 J=2').
- `ca40.other_binding_energy.x1sigmag_v39_j0.pachomow2017` (comparison omitted because unresolved state label '40Ca2 X1Sigma_g+ v=39 J=0').
- `ca40.other_binding_energy.x1sigmag_v39_j2.pachomow2017` (comparison omitted because unresolved state label '40Ca2 X1Sigma_g+ v=39 J=2').
- `ca40.other_binding_energy.x1sigmag_v40_j0.pachomow2017` (comparison omitted because unresolved state label '40Ca2 X1Sigma_g+ v=40 J=0').
- `ca40.other_dc_stark_shift_rate.1s0-3p1.li1996` (comparison omitted because no verified labels for other:dc_stark_shift_rate).
- `ca40.polarizability.1s0-3p1_dalpha_scal.li1996_yanagimachi` (comparison omitted because multiple primary measurements are named).
- `ca40.polarizability.4s4p_3p1_a0m2a2.li1996` (comparison omitted because polarizability frequency or static limit unspecified).
- `ca40.quantum_defect.4sns_1s0_d0.zelener2019` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `ca40.quantum_defect.4sns_1s0_d1.zelener2019` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `ca40.transition_frequency.1s0-3p1.degenhardt2005` (Ritz omitted because resolved hyperfine or magnetic component).
- `ca40.transition_frequency.1s0-3p1.sterr2004_mean` (comparison omitted because unresolved state label '1S0' and Ritz omitted because unresolved state label '1S0').
- `ca40.transition_frequency.4s4p_3p1-4s5s_3s1.stalnaker2007` (Ritz omitted because signed order of the two levels unspecified).
- `ca40.transition_frequency.4s4p_3p2-4s5s_3s1.stalnaker2007` (Ritz omitted because signed order of the two levels unspecified).
- `ca42.isotope_shift.1s0-1p1.andl1982` (comparison omitted because isotope-shift reference or convention unspecified).
- `ca42.isotope_shift.1s0-1p1.nortershauser1998` (comparison omitted because isotope-shift reference or convention unspecified).
- `ca42.isotope_shift.1s0-1p1.roeser2024` (comparison omitted because isotope-shift reference or convention unspecified).
- `ca42.isotope_shift.1s0-1p1.salumbides2011` (comparison omitted because isotope-shift reference or convention unspecified).
- `ca43.hyperfine_constant.4s4p_3p1_a.tang2025` (comparison omitted because multiple primary measurements are named).
- `ca43.hyperfine_constant.4s4p_3p1_b.tang2025` (comparison omitted because multiple primary measurements are named).
- `ca43.hyperfine_constant.4s4p_3p2_a.tang2025` (comparison omitted because multiple primary measurements are named).
- `ca43.hyperfine_constant.4s4p_3p2_b.tang2025` (comparison omitted because multiple primary measurements are named).
- `ca43.isotope_shift.1s0-1p1.andl1982` (comparison omitted because isotope-shift reference or convention unspecified).
- `ca43.isotope_shift.1s0-1p1.nortershauser1998` (comparison omitted because isotope-shift reference or convention unspecified).
- `ca43.isotope_shift.1s0-1p1.salumbides2011` (comparison omitted because isotope-shift reference or convention unspecified).
- `ca44.isotope_shift.1s0-1p1.andl1982` (comparison omitted because isotope-shift reference or convention unspecified).
- `ca44.isotope_shift.1s0-1p1.nortershauser1998` (comparison omitted because isotope-shift reference or convention unspecified).
- `ca44.isotope_shift.1s0-1p1.roeser2024` (comparison omitted because isotope-shift reference or convention unspecified).
- `ca44.isotope_shift.1s0-1p1.salumbides2011` (comparison omitted because isotope-shift reference or convention unspecified).
- `ca48.isotope_shift.1s0-1p1.andl1982` (comparison omitted because isotope-shift reference or convention unspecified).
- `ca48.isotope_shift.1s0-1p1.nortershauser1998` (comparison omitted because isotope-shift reference or convention unspecified).
- `ca48.isotope_shift.1s0-1p1.roeser2024` (comparison omitted because isotope-shift reference or convention unspecified).
- `ca48.isotope_shift.1s0-1p1.salumbides2011` (comparison omitted because isotope-shift reference or convention unspecified).

### Cs

- `cs133.hyperfine_constant.7s_2s1_2.a.yang2016` (comparison omitted because multiple primary measurements are named).
- `cs133.hyperfine_constant.8s_2s1_2.a.wang2013` (comparison omitted because multiple primary measurements are named).
- `cs133.hyperfine_constant.ns1_2.reduced_a.sassmannshausen2013.via_shen2024` (comparison omitted because unresolved state label 'nS1/2 series (A_hfs)').
- `cs133.ionization_energy.6s1_2.bockasten1964.via_shen2024` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `cs133.ionization_energy.6s1_2.deiglmayr2016` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `cs133.ionization_energy.6s1_2.eriksson1970.via_shen2024` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `cs133.ionization_energy.6s1_2.from_nd3_2.lorenzen1984.via_shen2024` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `cs133.ionization_energy.6s1_2.from_nd3_2.shen2024` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `cs133.ionization_energy.6s1_2.from_nd5_2.shen2024` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `cs133.ionization_energy.6s1_2.from_nd5_2.weber1987.via_shen2024` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `cs133.ionization_energy.6s1_2.from_nf5_2.shen2025` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `cs133.ionization_energy.6s1_2.from_nf5_2.weber1987.via_shen2025` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `cs133.ionization_energy.6s1_2.from_nf7_2.shen2025` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `cs133.ionization_energy.6s1_2.from_ns1_2.shen2024` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `cs133.ionization_energy.6s1_2.from_ns1_2.weber1987.via_shen2024` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `cs133.ionization_energy.6s1_2.goy1982.via_shen2024` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `cs133.ionization_energy.6s1_2.kleiman1962.via_shen2024` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `cs133.ionization_energy.6s1_2.lorenzen1979.via_shen2024` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `cs133.ionization_energy.6s1_2.lorenzen1980.via_shen2024` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `cs133.ionization_energy.6s1_2.lorenzen1983.via_shen2024` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `cs133.ionization_energy.6s1_2.osullivan1983.via_shen2024` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `cs133.ionization_energy.6s1_2.sansonetti1981.via_shen2024` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `cs133.ionization_energy.6s1_2.shen2024` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `cs133.ionization_energy.6s1_2.weber1987.via_deiglmayr2016` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `cs133.ionization_energy.6s1_2.weber1987.via_shen2024` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `cs133.ionization_energy.6s_2s1_2.weber1987_deiglmayr` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `cs133.other.collision_cross_section.60d5_2.song2022` (comparison omitted because no verified labels for other:rydberg_collision_cross_section).
- `cs133.other.fine_structure_xi.nd.xi1.goy1982.via_shen2024` (comparison omitted because unresolved state label 'nD3/2').
- `cs133.other.fine_structure_xi.nd.xi1.shen2024` (comparison omitted because unresolved state label 'nD3/2').
- `cs133.other.fine_structure_xi.nd.xi2.goy1982.via_shen2024` (comparison omitted because unresolved state label 'nD3/2').
- `cs133.other.fine_structure_xi.nd.xi2.shen2024` (comparison omitted because unresolved state label 'nD3/2').
- `cs133.other.fine_structure_xi.nd.xi3.shen2024` (comparison omitted because unresolved state label 'nD3/2').
- `cs133.other.fine_structure_xi.nf.xi1.shen2025` (comparison omitted because unresolved state label 'nF5/2').
- `cs133.other.fine_structure_xi.nf.xi2.shen2025` (comparison omitted because unresolved state label 'nF5/2').
- `cs133.other.fine_structure_xi.nf.xi3.shen2025` (comparison omitted because unresolved state label 'nF5/2').
- `cs133.other.macrodimer_resonance.43p3_2-44s1_2.omega0.sassmannshausen2016` (comparison omitted because unresolved state label '43p3/2 + 44s1/2 macrodimer').
- `cs133.other.macrodimer_resonance.43p3_2-44s1_2.omega1.sassmannshausen2016` (comparison omitted because unresolved state label '43p3/2 + 44s1/2 macrodimer').
- `cs133.other.photoionization_rate.55d5_2.fort1064.tallant2010` (comparison omitted because no verified labels for other:photoionization_rate).
- `cs133.other_diamagnetic_shift.6s_2s1_2-6p_2p3_2.staerkind2023` (comparison omitted because no verified labels for other:diamagnetic_shift).
- `cs133.other_line_strength_ratio.d2_d1.rafactanner1998` (comparison omitted because unresolved state label '6p 2P3/2 / 6p 2P1/2').
- `cs133.other_linear_zeeman_coefficient.6s_2s1_2-6p_2p3_2.staerkind2023` (comparison omitted because no verified labels for other:linear_zeeman_coefficient).
- `cs133.other_matrix_element_ratio.r1.antypas2013_damitz` (comparison omitted because unresolved state label '6s1/2-6p1/2 / 6s1/2-7p3/2').
- `cs133.other_matrix_element_ratio.r1.damitz2019` (comparison omitted because unresolved state label '6s1/2-6p1/2 / 6s1/2-7p3/2').
- `cs133.other_matrix_element_ratio.r1.shabanova1979_damitz` (comparison omitted because unresolved state label '6s1/2-6p1/2 / 6s1/2-7p3/2').
- `cs133.other_matrix_element_ratio.r2.antypas2013_damitz` (comparison omitted because unresolved state label '6s1/2-7p3/2 / 6s1/2-7p1/2').
- `cs133.other_matrix_element_ratio.r2.borvak2014_damitz` (comparison omitted because unresolved state label '6s1/2-7p3/2 / 6s1/2-7p1/2').
- `cs133.other_matrix_element_ratio.r2.damitz2019` (comparison omitted because unresolved state label '6s1/2-7p3/2 / 6s1/2-7p1/2').
- `cs133.other_matrix_element_ratio.r2.shabanova1979_damitz` (comparison omitted because unresolved state label '6s1/2-7p3/2 / 6s1/2-7p1/2').
- `cs133.other_matrix_element_ratio.r2.vasilyev2002_damitz` (comparison omitted because unresolved state label '6s1/2-7p3/2 / 6s1/2-7p1/2').
- `cs133.other_matrix_element_ratio.r_7s6p.toh2019` (comparison omitted because unresolved state label '7s1/2-6p3/2 / 7s1/2-6p1/2').
- `cs133.other_polarizability_ratio.cs_k.gregoire2015` (comparison omitted because unresolved state label 'Cs 6s / K 4s').
- `cs133.other_polarizability_ratio.cs_rb.gregoire2015` (comparison omitted because unresolved state label 'Cs 6s / Rb 5s').
- `cs133.polarizability.cs+_core.dipole_effective.allinson2025.global` (comparison omitted because unresolved state label 'Cs+ ion core ground state, effective dipole (adiabatic)').
- `cs133.polarizability.cs+_core.dipole_effective.allinson2025.l_ge_4` (comparison omitted because unresolved state label 'Cs+ ion core ground state, effective dipole (adiabatic)').
- `cs133.polarizability.cs+_core.dipole_effective.safinya1980.via_allinson2025` (comparison omitted because unresolved state label 'Cs+ ion core ground state, effective dipole (adiabatic)').
- `cs133.polarizability.cs+_core.dipole_effective.sansonetti1981.via_allinson2025` (comparison omitted because unresolved state label 'Cs+ ion core ground state, effective dipole (adiabatic)').
- `cs133.polarizability.cs+_core.dipole_effective.weber1987.via_allinson2025` (comparison omitted because unresolved state label 'Cs+ ion core ground state, effective dipole (adiabatic)').
- `cs133.polarizability.cs+_core.quadrupole_effective.allinson2025.global` (comparison omitted because unresolved state label 'Cs+ ion core ground state, effective quadrupole (adiabatic)').
- `cs133.polarizability.cs+_core.quadrupole_effective.allinson2025.l_ge_4` (comparison omitted because unresolved state label 'Cs+ ion core ground state, effective quadrupole (adiabatic)').
- `cs133.polarizability.cs+_core.quadrupole_effective.safinya1980.via_allinson2025` (comparison omitted because unresolved state label 'Cs+ ion core ground state, effective quadrupole (adiabatic)').
- `cs133.polarizability.cs+_core.quadrupole_effective.sansonetti1981.via_allinson2025` (comparison omitted because unresolved state label 'Cs+ ion core ground state, effective quadrupole (adiabatic)').
- `cs133.polarizability.cs+_core.quadrupole_effective.weber1987.via_allinson2025` (comparison omitted because unresolved state label 'Cs+ ion core ground state, effective quadrupole (adiabatic)').
- `cs133.quantum_defect.nd3_2.d0.allinson2025` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `cs133.quantum_defect.nd3_2.d0.shen2024` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `cs133.quantum_defect.nd3_2.d2.allinson2025` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `cs133.quantum_defect.nd3_2.d2.shen2024` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `cs133.quantum_defect.nd3_2.d4.allinson2025` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `cs133.quantum_defect.nd3_2.d4.shen2024` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `cs133.quantum_defect.nd5_2.d0.allinson2025` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `cs133.quantum_defect.nd5_2.d0.deiglmayr2016` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `cs133.quantum_defect.nd5_2.d0.shen2024` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `cs133.quantum_defect.nd5_2.d0.weber1987.via_shen2024` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `cs133.quantum_defect.nd5_2.d2.allinson2025` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `cs133.quantum_defect.nd5_2.d2.deiglmayr2016` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `cs133.quantum_defect.nd5_2.d2.shen2024` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `cs133.quantum_defect.nd5_2.d4.allinson2025` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `cs133.quantum_defect.nd5_2.d4.deiglmayr2016` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `cs133.quantum_defect.nd5_2.d4.shen2024` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `cs133.quantum_defect.nd5_2.d6.deiglmayr2016` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `cs133.quantum_defect.nf5_2.d0.allinson2025` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `cs133.quantum_defect.nf5_2.d0.bai2023` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `cs133.quantum_defect.nf5_2.d0.goy1982.via_bai2023` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `cs133.quantum_defect.nf5_2.d0.shen2025` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `cs133.quantum_defect.nf5_2.d0.weber1987.via_shen2025` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `cs133.quantum_defect.nf5_2.d2.allinson2025` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `cs133.quantum_defect.nf5_2.d2.bai2023` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `cs133.quantum_defect.nf5_2.d2.goy1982.via_bai2023` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `cs133.quantum_defect.nf5_2.d2.shen2025` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `cs133.quantum_defect.nf5_2.d4.allinson2025` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `cs133.quantum_defect.nf5_2.d4.shen2025` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `cs133.quantum_defect.nf7_2.d0.allinson2025` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `cs133.quantum_defect.nf7_2.d0.bai2023` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `cs133.quantum_defect.nf7_2.d0.goy1982.via_bai2023` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `cs133.quantum_defect.nf7_2.d0.shen2025` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `cs133.quantum_defect.nf7_2.d2.allinson2025` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `cs133.quantum_defect.nf7_2.d2.bai2023` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `cs133.quantum_defect.nf7_2.d2.goy1982.via_bai2023` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `cs133.quantum_defect.nf7_2.d2.shen2025` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `cs133.quantum_defect.nf7_2.d4.allinson2025` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `cs133.quantum_defect.nf7_2.d4.shen2025` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `cs133.quantum_defect.ng7_2.d0.allinson2025` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `cs133.quantum_defect.ng7_2.d2.allinson2025` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `cs133.quantum_defect.ng7_2.d4.allinson2025` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `cs133.quantum_defect.ng9_2.d0.allinson2025` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `cs133.quantum_defect.ng9_2.d2.allinson2025` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `cs133.quantum_defect.ng9_2.d4.allinson2025` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `cs133.quantum_defect.np1_2.d0.allinson2025` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `cs133.quantum_defect.np1_2.d0.deiglmayr2016` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `cs133.quantum_defect.np1_2.d2.allinson2025` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `cs133.quantum_defect.np1_2.d2.deiglmayr2016` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `cs133.quantum_defect.np1_2.d4.allinson2025` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `cs133.quantum_defect.np3_2.constant.wang2017` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `cs133.quantum_defect.np3_2.d0.allinson2025` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `cs133.quantum_defect.np3_2.d0.deiglmayr2016` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `cs133.quantum_defect.np3_2.d2.allinson2025` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `cs133.quantum_defect.np3_2.d2.deiglmayr2016` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `cs133.quantum_defect.np3_2.d4.allinson2025` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `cs133.quantum_defect.ns1_2.d0.allinson2025` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `cs133.quantum_defect.ns1_2.d0.deiglmayr2016` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `cs133.quantum_defect.ns1_2.d0.shen2024` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `cs133.quantum_defect.ns1_2.d0.weber1987.via_shen2024` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `cs133.quantum_defect.ns1_2.d2.allinson2025` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `cs133.quantum_defect.ns1_2.d2.deiglmayr2016` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `cs133.quantum_defect.ns1_2.d2.shen2024` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `cs133.quantum_defect.ns1_2.d4.allinson2025` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `cs133.quantum_defect.ns1_2.d4.deiglmayr2016` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `cs133.quantum_defect.ns1_2.d4.shen2024` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `cs133.quantum_defect.ns1_2.d6.deiglmayr2016` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `cs133.quantum_defect.ns1_2.d8.deiglmayr2016` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `cs133.reduced_e1.6p_2p1_2-7s_2s1_2.toh2019` (comparison omitted because matrix-element phase convention unspecified).
- `cs133.reduced_e1.6p_2p3_2-7s_2s1_2.toh2019` (comparison omitted because matrix-element phase convention unspecified).
- `cs133.reduced_e1.6s_2s1_2-7p_2p1_2.antypas2013_damitz` (comparison omitted because reduced matrix element normalization unspecified).
- `cs133.reduced_e1.6s_2s1_2-7p_2p1_2.borvak2014_damitz` (comparison omitted because reduced matrix element normalization unspecified).
- `cs133.reduced_e1.6s_2s1_2-7p_2p1_2.shabanova1979_damitz` (comparison omitted because reduced matrix element normalization unspecified).
- `cs133.reduced_e1.6s_2s1_2-7p_2p1_2.vasilyev2002_damitz` (comparison omitted because reduced matrix element normalization unspecified).
- `cs133.reduced_e1.6s_2s1_2-7p_2p3_2.antypas2013_damitz` (comparison omitted because reduced matrix element normalization unspecified).
- `cs133.reduced_e1.6s_2s1_2-7p_2p3_2.borvak2014_damitz` (comparison omitted because reduced matrix element normalization unspecified).
- `cs133.reduced_e1.6s_2s1_2-7p_2p3_2.shabanova1979_damitz` (comparison omitted because reduced matrix element normalization unspecified).
- `cs133.reduced_e1.6s_2s1_2-7p_2p3_2.vasilyev2002_damitz` (comparison omitted because reduced matrix element normalization unspecified).
- `cs133.transition_frequency.15f5_2-15g7_2.allinson2025` (comparison omitted because source leaves a transition endpoint unresolved and Ritz omitted because source leaves a transition endpoint unresolved).
- `cs133.transition_frequency.15f7_2-15g9_2.allinson2025` (comparison omitted because source leaves a transition endpoint unresolved and Ritz omitted because source leaves a transition endpoint unresolved).
- `cs133.transition_frequency.15g9_2-15h.allinson2025` (comparison omitted because source leaves a transition endpoint unresolved and Ritz omitted because source leaves a transition endpoint unresolved).
- `cs133.transition_frequency.15h-15i.allinson2025` (comparison omitted because source leaves a transition endpoint unresolved and Ritz omitted because source leaves a transition endpoint unresolved).
- `cs133.transition_frequency.15i-15k.allinson2025` (comparison omitted because source leaves a transition endpoint unresolved and Ritz omitted because source leaves a transition endpoint unresolved).
- `cs133.transition_frequency.15k-15l.allinson2025` (comparison omitted because source leaves a transition endpoint unresolved and Ritz omitted because source leaves a transition endpoint unresolved).
- `cs133.transition_frequency.17f5_2-17g7_2.allinson2025` (comparison omitted because source leaves a transition endpoint unresolved and Ritz omitted because source leaves a transition endpoint unresolved).
- `cs133.transition_frequency.17f7_2-17g9_2.allinson2025` (comparison omitted because source leaves a transition endpoint unresolved and Ritz omitted because source leaves a transition endpoint unresolved).
- `cs133.transition_frequency.17g9_2-17h.allinson2025` (comparison omitted because source leaves a transition endpoint unresolved and Ritz omitted because source leaves a transition endpoint unresolved).
- `cs133.transition_frequency.17h-17i.allinson2025` (comparison omitted because source leaves a transition endpoint unresolved and Ritz omitted because source leaves a transition endpoint unresolved).
- `cs133.transition_frequency.17k-17l.allinson2025` (comparison omitted because source leaves a transition endpoint unresolved and Ritz omitted because source leaves a transition endpoint unresolved).
- `cs133.transition_frequency.18d3_2-15f5_2.allinson2025` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `cs133.transition_frequency.18d5_2-15f7_2.allinson2025` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `cs133.transition_frequency.18d5_2-16f5_2.allinson2025` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `cs133.transition_frequency.18f7_2-19g9_2.allinson2025` (comparison omitted because source leaves a transition endpoint unresolved and Ritz omitted because source leaves a transition endpoint unresolved).
- `cs133.transition_frequency.18g9_2-19h.allinson2025` (comparison omitted because source leaves a transition endpoint unresolved and Ritz omitted because source leaves a transition endpoint unresolved).
- `cs133.transition_frequency.18h-19i.allinson2025` (comparison omitted because source leaves a transition endpoint unresolved and Ritz omitted because source leaves a transition endpoint unresolved).
- `cs133.transition_frequency.18i-18k.allinson2025` (comparison omitted because source leaves a transition endpoint unresolved and Ritz omitted because source leaves a transition endpoint unresolved).
- `cs133.transition_frequency.19d3_2-17f5_2.allinson2025` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `cs133.transition_frequency.19d5_2-17f7_2.allinson2025` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `cs133.transition_frequency.19f5_2-19g7_2.allinson2025` (comparison omitted because source leaves a transition endpoint unresolved and Ritz omitted because source leaves a transition endpoint unresolved).
- `cs133.transition_frequency.19f7_2-18g9_2.allinson2025` (comparison omitted because source leaves a transition endpoint unresolved and Ritz omitted because source leaves a transition endpoint unresolved).
- `cs133.transition_frequency.19f7_2-19g9_2.allinson2025` (comparison omitted because source leaves a transition endpoint unresolved and Ritz omitted because source leaves a transition endpoint unresolved).
- `cs133.transition_frequency.19g9_2-19h.allinson2025` (comparison omitted because source leaves a transition endpoint unresolved and Ritz omitted because source leaves a transition endpoint unresolved).
- `cs133.transition_frequency.20d3_2-18f5_2.allinson2025` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `cs133.transition_frequency.20d5_2-18f7_2.allinson2025` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `cs133.transition_frequency.21d3_2-18f5_2.allinson2025` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `cs133.transition_frequency.22d3_2-19f5_2.allinson2025` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `cs133.transition_frequency.22d5_2-19f7_2.allinson2025` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `cs133.transition_frequency.22p3_2-20d5_2.allinson2025` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `cs133.transition_frequency.45p3_2-49s1_2.sassmannshausen2013.via_deiglmayr2016` (Ritz omitted because signed order of the two levels unspecified).
- `cs133.transition_frequency.47d5_2-45f5_2.bai2023` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `cs133.transition_frequency.47d5_2-45f7_2.bai2023` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `cs133.transition_frequency.48d5_2-46f5_2.bai2023` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `cs133.transition_frequency.48d5_2-46f7_2.bai2023` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `cs133.transition_frequency.49d5_2-47f5_2.bai2023` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `cs133.transition_frequency.49d5_2-47f7_2.bai2023` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `cs133.transition_frequency.50d5_2-48f5_2.bai2023` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `cs133.transition_frequency.50d5_2-48f5_2.bai2023.fig2` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `cs133.transition_frequency.50d5_2-48f7_2.bai2023` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `cs133.transition_frequency.50d5_2-48f7_2.bai2023.fig2` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `cs133.transition_frequency.51d5_2-49f5_2.bai2023` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `cs133.transition_frequency.51d5_2-49f7_2.bai2023` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `cs133.transition_frequency.52d5_2-50f5_2.bai2023` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `cs133.transition_frequency.52d5_2-50f7_2.bai2023` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `cs133.transition_frequency.59p3_2-66d5_2.sassmannshausen2013.via_deiglmayr2016` (Ritz omitted because signed order of the two levels unspecified).
- `cs133.transition_frequency.59p3_2-68s1_2.sassmannshausen2013.via_deiglmayr2016` (Ritz omitted because signed order of the two levels unspecified).
- `cs133.transition_frequency.67p3_2-81s1_2.sassmannshausen2013.via_deiglmayr2016` (Ritz omitted because signed order of the two levels unspecified).
- `cs133.transition_frequency.6s1_2f3-21d3_2.shen2024` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s1_2f3-21d5_2.shen2024` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s1_2f3-23d3_2.shen2024` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s1_2f3-23d5_2.shen2024` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s1_2f3-23s1_2.shen2024` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s1_2f3-25d3_2.shen2024` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s1_2f3-25d5_2.shen2024` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s1_2f3-25s1_2.shen2024` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s1_2f3-28d3_2.shen2024` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s1_2f3-28d5_2.shen2024` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s1_2f3-28f5_2.shen2025` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s1_2f3-28f7_2.shen2025` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s1_2f3-28s1_2.shen2024` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s1_2f3-30d3_2.shen2024` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s1_2f3-30d5_2.shen2024` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s1_2f3-30f5_2.shen2025` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s1_2f3-30f7_2.shen2025` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s1_2f3-30s1_2.shen2024` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s1_2f3-32f5_2.shen2025` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s1_2f3-32f7_2.shen2025` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s1_2f3-35d3_2.shen2024` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s1_2f3-35d5_2.shen2024` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s1_2f3-35f5_2.shen2025` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s1_2f3-35f7_2.shen2025` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s1_2f3-35s1_2.shen2024` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s1_2f3-38f5_2.shen2025` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s1_2f3-38f7_2.shen2025` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s1_2f3-40d3_2.shen2024` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s1_2f3-40d5_2.shen2024` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s1_2f3-40f5_2.shen2025` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s1_2f3-40f7_2.shen2025` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s1_2f3-40s1_2.shen2024` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s1_2f3-43f5_2.shen2025` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s1_2f3-43f7_2.shen2025` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s1_2f3-45d3_2.shen2024` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s1_2f3-45d5_2.shen2024` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s1_2f3-45f5_2.shen2025` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s1_2f3-45f7_2.shen2025` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s1_2f3-45s1_2.shen2024` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s1_2f3-48f5_2.shen2025` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s1_2f3-48f7_2.shen2025` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s1_2f3-50d3_2.shen2024` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s1_2f3-50d5_2.shen2024` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s1_2f3-50f5_2.shen2025` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s1_2f3-50f7_2.shen2025` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s1_2f3-50s1_2.shen2024` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s1_2f3-53f5_2.shen2025` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s1_2f3-53f7_2.shen2025` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s1_2f3-55d3_2.shen2024` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s1_2f3-55d5_2.shen2024` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s1_2f3-55f5_2.shen2025` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s1_2f3-55f7_2.shen2025` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s1_2f3-55s1_2.shen2024` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s1_2f3-58f5_2.shen2025` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s1_2f3-58f7_2.shen2025` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s1_2f3-60d3_2.shen2024` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s1_2f3-60d5_2.shen2024` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s1_2f3-60f5_2.shen2025` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s1_2f3-60f7_2.shen2025` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s1_2f3-60s1_2.shen2024` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s1_2f3-64f5_2.shen2025` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s1_2f3-64f7_2.shen2025` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s1_2f3-65d3_2.shen2024` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s1_2f3-65d5_2.shen2024` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s1_2f3-65s1_2.shen2024` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s1_2f3-68f5_2.shen2025` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s1_2f3-68f7_2.shen2025` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s1_2f3-70d3_2.shen2024` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s1_2f3-70d5_2.shen2024` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s1_2f3-70s1_2.shen2024` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s1_2f3-75d3_2.shen2024` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s1_2f3-75d5_2.shen2024` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s1_2f3-75s1_2.shen2024` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s1_2f3-80d3_2.shen2024` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s1_2f3-80d5_2.shen2024` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s1_2f3-80s1_2.shen2024` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s1_2f3-85s1_2.shen2024` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s1_2f3-90d3_2.shen2024` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s1_2f3-90d5_2.shen2024` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s1_2f3-90s1_2.shen2024` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s_f3-6p1_2_f3.gerginov2006` (Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s_f3-6p1_2_f4.gerginov2006` (Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s_f4-6p1_2_f3.gerginov2006` (Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.6s_f4-6p1_2_f4.gerginov2006` (Ritz omitted because resolved hyperfine or magnetic component).
- `cs133.transition_frequency.72p3_2-90s1_2.sassmannshausen2013.via_deiglmayr2016` (Ritz omitted because signed order of the two levels unspecified).
- `cs133.tuneout_wavelength.6s_2s1_2.par.ratkata2021` (comparison omitted because wavelength crossing, optical convention or medium conditions unspecified).
- `cs133.tuneout_wavelength.6s_2s1_2.perp.ratkata2021` (comparison omitted because wavelength crossing, optical convention or medium conditions unspecified).

### Fr

- `fr208.isotope_shift.7s_2s1_2-7p_2p3_2.sansonetti2007` (comparison omitted because hyperfine centroid or component unspecified).
- `fr209.isotope_shift.7s_2s1_2-7p_2p3_2.sansonetti2007` (comparison omitted because hyperfine centroid or component unspecified).
- `fr210.hyperfine_splitting.7d_2d3_2.f15_2-f13_2.grossman2000` (comparison omitted because hyperfine splitting needs two resolved F endpoints).
- `fr210.hyperfine_splitting.7d_2d5_2.f15_2-f13_2.grossman2000` (comparison omitted because hyperfine splitting needs two resolved F endpoints).
- `fr210.hyperfine_splitting.7d_2d5_2.f17_2-f15_2.grossman2000` (comparison omitted because hyperfine splitting needs two resolved F endpoints).
- `fr210.isotope_shift.7s_2s1_2-7p_2p3_2.sansonetti2007` (comparison omitted because hyperfine centroid or component unspecified).
- `fr210.level_energy.7d_2d3_2.f13_2.grossman2000` (Ritz omitted because resolved hyperfine or magnetic component).
- `fr210.level_energy.7d_2d3_2.f15_2.grossman2000` (Ritz omitted because resolved hyperfine or magnetic component).
- `fr210.level_energy.7d_2d5_2.f13_2.grossman2000` (Ritz omitted because resolved hyperfine or magnetic component).
- `fr210.level_energy.7d_2d5_2.f15_2.grossman2000` (Ritz omitted because resolved hyperfine or magnetic component).
- `fr210.level_energy.7d_2d5_2.f17_2.grossman2000` (Ritz omitted because resolved hyperfine or magnetic component).
- `fr210.level_energy.8s_2s1_2.simsarian1999` (comparison omitted because energy zero unspecified and Ritz omitted because energy zero unspecified).
- `fr210.level_energy.9s_2s1_2.simsarian1996` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `fr210.other.branching_ratio_product.9s-8p.aubin2004` (comparison omitted because no verified labels for other:branching_ratio_product_ratio).
- `fr210.other.line_strength_ratio.7p.simsarian1998` (comparison omitted because no verified labels for other:line_strength_ratio).
- `fr210.reduced_e1.7s_2s1_2-7p_2p1_2.simsarian1998` (comparison omitted because reduced matrix element normalization unspecified).
- `fr210.reduced_e1.7s_2s1_2-7p_2p3_2.simsarian1998` (comparison omitted because reduced matrix element normalization unspecified).
- `fr211.isotope_shift.7s_2s1_2-7p_2p3_2.sansonetti2007` (comparison omitted because hyperfine centroid or component unspecified).
- `fr212.ionization_energy.7s_2s1_2.sansonetti2007` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `fr212.level_energy.10d_2d3_2.sansonetti2007` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `fr212.level_energy.10d_2d5_2.sansonetti2007` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `fr212.level_energy.10s_2s1_2.sansonetti2007` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `fr212.level_energy.11d_2d3_2.sansonetti2007` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `fr212.level_energy.11d_2d5_2.sansonetti2007` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `fr212.level_energy.11s_2s1_2.sansonetti2007` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `fr212.level_energy.12d_2d3_2.sansonetti2007` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `fr212.level_energy.12d_2d5_2.sansonetti2007` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `fr212.level_energy.12s_2s1_2.sansonetti2007` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `fr212.level_energy.13d_2d3_2.sansonetti2007` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `fr212.level_energy.13d_2d5_2.sansonetti2007` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `fr212.level_energy.13s_2s1_2.sansonetti2007` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `fr212.level_energy.14d_2d3_2.sansonetti2007` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `fr212.level_energy.14d_2d5_2.sansonetti2007` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `fr212.level_energy.14s_2s1_2.sansonetti2007` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `fr212.level_energy.15d_2d3_2.sansonetti2007` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `fr212.level_energy.15d_2d5_2.sansonetti2007` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `fr212.level_energy.15s_2s1_2.sansonetti2007` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `fr212.level_energy.16d_2d3_2.sansonetti2007` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `fr212.level_energy.16d_2d5_2.sansonetti2007` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `fr212.level_energy.16s_2s1_2.sansonetti2007` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `fr212.level_energy.17d_2d3_2.sansonetti2007` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `fr212.level_energy.17d_2d5_2.sansonetti2007` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `fr212.level_energy.17s_2s1_2.sansonetti2007` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `fr212.level_energy.18d_2d3_2.sansonetti2007` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `fr212.level_energy.18d_2d5_2.sansonetti2007` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `fr212.level_energy.18s_2s1_2.sansonetti2007` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `fr212.level_energy.19d_2d3_2.sansonetti2007` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `fr212.level_energy.19d_2d5_2.sansonetti2007` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `fr212.level_energy.19s_2s1_2.sansonetti2007` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `fr212.level_energy.20d_2d3_2.sansonetti2007` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `fr212.level_energy.20d_2d5_2.sansonetti2007` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `fr212.level_energy.20s_2s1_2.sansonetti2007` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `fr212.level_energy.21s_2s1_2.sansonetti2007` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `fr212.level_energy.22s_2s1_2.sansonetti2007` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `fr212.level_energy.7p_2p1_2.sansonetti2007` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `fr212.level_energy.7p_2p3_2.sansonetti2007` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `fr212.level_energy.8d_2d3_2.sansonetti2007` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `fr212.level_energy.8d_2d5_2.sansonetti2007` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `fr212.level_energy.8p_2p1_2.sansonetti2007` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `fr212.level_energy.8p_2p3_2.sansonetti2007` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `fr212.level_energy.9d_2d3_2.sansonetti2007` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `fr212.level_energy.9d_2d5_2.sansonetti2007` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `fr212.quantum_defect.ns_2s1_2.d0.arnold1990.fit1` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `fr212.quantum_defect.ns_2s1_2.d0.arnold1990.fit2` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `fr212.quantum_defect.ns_2s1_2.d0.simsarian1999` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `fr212.quantum_defect.ns_2s1_2.d2.arnold1990.fit1` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `fr212.quantum_defect.ns_2s1_2.d2.arnold1990.fit2` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `fr212.quantum_defect.ns_2s1_2.d2.simsarian1999` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `fr212.quantum_defect.ns_2s1_2.d4.arnold1990.fit1` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `fr212.quantum_defect.ns_2s1_2.d4.arnold1990.fit2` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `fr212.quantum_defect.ns_2s1_2.d4.simsarian1999` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `fr212.quantum_defect.ns_2s1_2.d6.simsarian1999` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `fr213.isotope_shift.7s_2s1_2-7p_2p3_2.sansonetti2007` (comparison omitted because hyperfine centroid or component unspecified).
- `fr213.isotope_shift.7s_2s1_2-8p_2p3_2.sansonetti2007` (comparison omitted because hyperfine centroid or component unspecified).
- `fr221.ionization_energy.7s_2s1_2.sansonetti2007` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `fr221.isotope_shift.7s_2s1_2-7p_2p1_2.sansonetti2007` (comparison omitted because hyperfine centroid or component unspecified).
- `fr221.isotope_shift.7s_2s1_2-7p_2p3_2.sansonetti2007` (comparison omitted because hyperfine centroid or component unspecified).
- `fr221.isotope_shift.7s_2s1_2-8p_2p3_2.sansonetti2007` (comparison omitted because hyperfine centroid or component unspecified).
- `fr221.level_energy.22d.sansonetti2007` (comparison omitted because unresolved state label '22d 2D3/2,5/2' and Ritz omitted because unresolved state label '22d 2D3/2,5/2').
- `fr221.level_energy.23d.sansonetti2007` (comparison omitted because unresolved state label '23d 2D3/2,5/2' and Ritz omitted because unresolved state label '23d 2D3/2,5/2').
- `fr221.level_energy.23s.sansonetti2007` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `fr221.level_energy.24d.sansonetti2007` (comparison omitted because unresolved state label '24d 2D3/2,5/2' and Ritz omitted because unresolved state label '24d 2D3/2,5/2').
- `fr221.level_energy.25d.sansonetti2007` (comparison omitted because unresolved state label '25d 2D3/2,5/2' and Ritz omitted because unresolved state label '25d 2D3/2,5/2').
- `fr221.level_energy.25s.sansonetti2007` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `fr221.level_energy.26d.sansonetti2007` (comparison omitted because unresolved state label '26d 2D3/2,5/2' and Ritz omitted because unresolved state label '26d 2D3/2,5/2').
- `fr221.level_energy.26s.sansonetti2007` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `fr221.level_energy.27d.sansonetti2007` (comparison omitted because unresolved state label '27d 2D3/2,5/2' and Ritz omitted because unresolved state label '27d 2D3/2,5/2').
- `fr221.level_energy.27s.sansonetti2007` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `fr221.level_energy.28d.sansonetti2007` (comparison omitted because unresolved state label '28d 2D3/2,5/2' and Ritz omitted because unresolved state label '28d 2D3/2,5/2').
- `fr221.level_energy.29d.sansonetti2007` (comparison omitted because unresolved state label '29d 2D3/2,5/2' and Ritz omitted because unresolved state label '29d 2D3/2,5/2').
- `fr221.level_energy.29s.sansonetti2007` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `fr221.level_energy.30d.sansonetti2007` (comparison omitted because unresolved state label '30d 2D3/2,5/2' and Ritz omitted because unresolved state label '30d 2D3/2,5/2').
- `fr221.level_energy.30s.sansonetti2007` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `fr221.level_energy.31d.sansonetti2007` (comparison omitted because unresolved state label '31d 2D3/2,5/2' and Ritz omitted because unresolved state label '31d 2D3/2,5/2').
- `fr221.level_energy.31s.sansonetti2007` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `fr221.level_energy.32d.sansonetti2007` (comparison omitted because unresolved state label '32d 2D3/2,5/2' and Ritz omitted because unresolved state label '32d 2D3/2,5/2').
- `fr221.level_energy.33d.sansonetti2007` (comparison omitted because unresolved state label '33d 2D3/2,5/2' and Ritz omitted because unresolved state label '33d 2D3/2,5/2').
- `fr221.level_energy.7p_2p1_2.sansonetti2007` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `fr221.level_energy.7p_2p3_2.sansonetti2007` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `fr221.level_energy.8p_2p3_2.sansonetti2007` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `fr223.isotope_shift.7s_2s1_2-7p_2p3_2.sansonetti2007` (comparison omitted because hyperfine centroid or component unspecified).

### H

- `h1.transition_frequency.1s_1_2_f1-3s_1_2_f1.grinin2020` (Ritz omitted because resolved hyperfine or magnetic component).
- `h1.transition_frequency.2s_1_2-12d_3_2.schwob1999` (comparison omitted because multiple primary measurements are named and Ritz omitted because signed order of the two levels unspecified).
- `h1.transition_frequency.2s_1_2-12d_5_2.schwob1999` (comparison omitted because multiple primary measurements are named and Ritz omitted because signed order of the two levels unspecified).
- `h1.transition_frequency.2s_1_2-2p_3_2.hagley1994` (Ritz omitted because signed order of the two levels unspecified).
- `h1.transition_frequency.2s_1_2-4p.beyer2017` (comparison omitted because unresolved state label '4P' and Ritz omitted because unresolved state label '4P').
- `h1.transition_frequency.2s_1_2-8d_3_2.debeauvoir1997` (Ritz omitted because signed order of the two levels unspecified).
- `h1.transition_frequency.2s_1_2-8d_5_2.brandt2022` (Ritz omitted because signed order of the two levels unspecified).
- `h1.transition_frequency.2s_1_2-8d_5_2.brandt2022.primary` (Ritz omitted because signed order of the two levels unspecified).
- `h1.transition_frequency.2s_1_2-8d_5_2.debeauvoir1997` (Ritz omitted because signed order of the two levels unspecified).
- `h1.transition_frequency.2s_1_2-8s_1_2.debeauvoir1997` (Ritz omitted because signed order of the two levels unspecified).
- `h1.transition_frequency.2s_1_2_f0-2p_1_2_f1.bezginov2019` (Ritz omitted because resolved hyperfine or magnetic component).
- `h1.transition_frequency.2s_1_2_f0-4p_1_2_f1.beyer2017` (Ritz omitted because resolved hyperfine or magnetic component).
- `h1.transition_frequency.2s_1_2_f0-4p_3_2_f1.beyer2017` (Ritz omitted because resolved hyperfine or magnetic component).
- `h1.transition_frequency.2s_1_2_f0-6p_1_2_f1.maisenbacher2026` (Ritz omitted because resolved hyperfine or magnetic component).
- `h1.transition_frequency.2s_1_2_f0-6p_3_2_f1.maisenbacher2026` (Ritz omitted because resolved hyperfine or magnetic component).
- `h1.transition_frequency_combination.2s_1_2-4d_5_2_minus_quarter_1s-2s.weitz1995` (comparison omitted because no verified labels for other:transition_frequency_combination).
- `h1.transition_frequency_combination.2s_1_2-4p_1_2_minus_quarter_1s-2s.berkeland1995` (comparison omitted because no verified labels for other:transition_frequency_combination).
- `h1.transition_frequency_combination.2s_1_2-4p_3_2_minus_quarter_1s-2s.berkeland1995` (comparison omitted because no verified labels for other:transition_frequency_combination).
- `h1.transition_frequency_combination.2s_1_2-4s_1_2_minus_quarter_1s-2s.weitz1995` (comparison omitted because no verified labels for other:transition_frequency_combination).
- `h1.transition_frequency_combination.2s_1_2-6d_5_2_minus_quarter_1s-3s.bourzeix1996` (comparison omitted because no verified labels for other:transition_frequency_combination).
- `h1.transition_frequency_combination.2s_1_2-6s_1_2_minus_quarter_1s-3s.bourzeix1996` (comparison omitted because no verified labels for other:transition_frequency_combination).
- `h2.isotope_shift.1s_1_2-2s_1_2.d_minus_h.parthey2010` (comparison omitted because hyperfine centroid or component unspecified).

### K

- `k.g_factor.4s1_2.gj.tiecke` (comparison omitted because isotope unspecified or composite).
- `k.lifetime.4p1_2.volz1996` (comparison omitted because isotope unspecified or composite).
- `k.lifetime.4p3_2.volz1996` (comparison omitted because isotope unspecified or composite).
- `k.lifetime.5f.glodz2008` (comparison omitted because isotope unspecified or composite).
- `k.lifetime.5p1_2.behrends1988` (comparison omitted because isotope unspecified or composite).
- `k.lifetime.5p3_2.behrends1988` (comparison omitted because isotope unspecified or composite).
- `k.lifetime.5p3_2.happer1968` (comparison omitted because isotope unspecified or composite).
- `k.lifetime.6f.glodz2008` (comparison omitted because isotope unspecified or composite).
- `k.lifetime.7f.glodz2008` (comparison omitted because isotope unspecified or composite).
- `k.lifetime.8f.glodz2008` (comparison omitted because isotope unspecified or composite).
- `k.other.4s-5p1_2.ksms.behrle2011` (comparison omitted because isotope unspecified or composite).
- `k.other.line_strength_ratio.volz1996` (comparison omitted because isotope unspecified or composite).
- `k.other.polarizability_ratio_cs_k.gregoire2015` (comparison omitted because isotope unspecified or composite).
- `k.other.polarizability_ratio_k_na.holmgren2010` (comparison omitted because isotope unspecified or composite).
- `k.other.polarizability_ratio_rb_k.gregoire2015` (comparison omitted because isotope unspecified or composite).
- `k.other.polarizability_ratio_rb_k.holmgren2010` (comparison omitted because isotope unspecified or composite).
- `k.polarizability.4p1_2.gregoire2015` (comparison omitted because isotope unspecified or composite).
- `k.polarizability.4s.gregoire2015` (comparison omitted because isotope unspecified or composite).
- `k.polarizability.4s.gregoire2015.au` (comparison omitted because isotope unspecified or composite).
- `k.polarizability.4s.holmgren2010.abs` (comparison omitted because isotope unspecified or composite).
- `k.polarizability.4s.holmgren2010.rec` (comparison omitted because isotope unspecified or composite).
- `k.tuneout_wavelength.4s.holmgren2012` (comparison omitted because isotope unspecified or composite).
- `k.tuneout_wavelength.4s.trubko2017` (comparison omitted because isotope unspecified or composite).
- `k39.hyperfine_constant.4p1_2_a.bendali1981` (comparison omitted because multiple primary measurements are named).
- `k39.ionization_energy.4s.zhu2022` (comparison omitted because unresolved state label '4S' and Ritz omitted because unresolved state label '4S').
- `k39.ionization_energy.4s1_2.lorenzen1981` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `k39.level_energy.14p1_2.lorenzen1983` (comparison omitted because energy zero unspecified and Ritz omitted because energy zero unspecified).
- `k39.level_energy.14p3_2.lorenzen1983` (comparison omitted because energy zero unspecified and Ritz omitted because energy zero unspecified).
- `k39.level_energy.18p1_2.lorenzen1983` (comparison omitted because energy zero unspecified and Ritz omitted because energy zero unspecified).
- `k39.level_energy.20s1_2.chen2020` (comparison omitted because unresolved state label '20S' and Ritz omitted because unresolved state label '20S').
- `k39.level_energy.21p3_2.lorenzen1983` (comparison omitted because energy zero unspecified and Ritz omitted because energy zero unspecified).
- `k39.level_energy.21s1_2.chen2020` (comparison omitted because unresolved state label '21S' and Ritz omitted because unresolved state label '21S').
- `k39.level_energy.24s1_2.chen2020` (comparison omitted because unresolved state label '24S' and Ritz omitted because unresolved state label '24S').
- `k39.level_energy.26s1_2.chen2020` (comparison omitted because unresolved state label '26S' and Ritz omitted because unresolved state label '26S').
- `k39.level_energy.27s1_2.chen2020` (comparison omitted because unresolved state label '27S' and Ritz omitted because unresolved state label '27S').
- `k39.level_energy.28s1_2.chen2020` (comparison omitted because unresolved state label '28S' and Ritz omitted because unresolved state label '28S').
- `k39.level_energy.28s1_2.nist_via_zhu2022` (comparison omitted because unresolved state label '28S' and Ritz omitted because unresolved state label '28S').
- `k39.level_energy.28s1_2.thompson1983_via_chen2020` (comparison omitted because unresolved state label '28S' and Ritz omitted because unresolved state label '28S').
- `k39.level_energy.28s1_2.thompson1983_via_zhu2022` (comparison omitted because unresolved state label '28S' and Ritz omitted because unresolved state label '28S').
- `k39.level_energy.28s1_2.zhu2022` (comparison omitted because energy zero is a resolved hyperfine component and Ritz omitted because energy zero is a resolved hyperfine component).
- `k39.level_energy.36s1_2.chen2020` (comparison omitted because unresolved state label '36S' and Ritz omitted because unresolved state label '36S').
- `k39.level_energy.46s1_2.chen2020` (comparison omitted because unresolved state label '46S' and Ritz omitted because unresolved state label '46S').
- `k39.level_energy.48d3_2.zhu2022` (comparison omitted because energy zero is a resolved hyperfine component and Ritz omitted because energy zero is a resolved hyperfine component).
- `k39.level_energy.4p1_2.banerjee2002` (comparison omitted because energy zero unspecified and Ritz omitted because energy zero unspecified).
- `k39.level_energy.4p1_2.falke2006` (comparison omitted because energy zero unspecified and Ritz omitted because energy zero unspecified).
- `k39.level_energy.4p3_2.banerjee2002` (comparison omitted because energy zero unspecified and Ritz omitted because energy zero unspecified).
- `k39.level_energy.4p3_2.falke2006` (comparison omitted because energy zero unspecified and Ritz omitted because energy zero unspecified).
- `k39.level_energy.4p_fs.banerjee2002` (comparison omitted because hyperfine centroid or component unspecified).
- `k39.level_energy.50d3_2.zhu2022` (comparison omitted because energy zero is a resolved hyperfine component and Ritz omitted because energy zero is a resolved hyperfine component).
- `k39.level_energy.50s1_2.chen2020` (comparison omitted because unresolved state label '50S' and Ritz omitted because unresolved state label '50S').
- `k39.level_energy.50s1_2.thompson1983_via_chen2020` (comparison omitted because unresolved state label '50S' and Ritz omitted because unresolved state label '50S').
- `k39.level_energy.50s1_2.thompson1983_via_zhu2022` (comparison omitted because unresolved state label '50S' and Ritz omitted because unresolved state label '50S').
- `k39.level_energy.50s1_2.zhu2022` (comparison omitted because energy zero is a resolved hyperfine component and Ritz omitted because energy zero is a resolved hyperfine component).
- `k39.level_energy.52d3_2.zhu2022` (comparison omitted because energy zero is a resolved hyperfine component and Ritz omitted because energy zero is a resolved hyperfine component).
- `k39.level_energy.52s1_2.zhu2022` (comparison omitted because energy zero is a resolved hyperfine component and Ritz omitted because energy zero is a resolved hyperfine component).
- `k39.level_energy.54d3_2.zhu2022` (comparison omitted because energy zero is a resolved hyperfine component and Ritz omitted because energy zero is a resolved hyperfine component).
- `k39.level_energy.54s1_2.chen2020` (comparison omitted because unresolved state label '54S' and Ritz omitted because unresolved state label '54S').
- `k39.level_energy.54s1_2.zhu2022` (comparison omitted because energy zero is a resolved hyperfine component and Ritz omitted because energy zero is a resolved hyperfine component).
- `k39.level_energy.55s1_2.thompson1983_via_zhu2022` (comparison omitted because unresolved state label '55S' and Ritz omitted because unresolved state label '55S').
- `k39.level_energy.56d3_2.zhu2022` (comparison omitted because energy zero is a resolved hyperfine component and Ritz omitted because energy zero is a resolved hyperfine component).
- `k39.level_energy.56s1_2.chen2020` (comparison omitted because unresolved state label '56S' and Ritz omitted because unresolved state label '56S').
- `k39.level_energy.56s1_2.zhu2022` (comparison omitted because energy zero is a resolved hyperfine component and Ritz omitted because energy zero is a resolved hyperfine component).
- `k39.level_energy.58d3_2.zhu2022` (comparison omitted because energy zero is a resolved hyperfine component and Ritz omitted because energy zero is a resolved hyperfine component).
- `k39.level_energy.58s1_2.zhu2022` (comparison omitted because energy zero is a resolved hyperfine component and Ritz omitted because energy zero is a resolved hyperfine component).
- `k39.level_energy.5p1_2.johansson1972` (comparison omitted because energy zero unspecified and Ritz omitted because energy zero unspecified).
- `k39.level_energy.5p1_2.nist_via_zhu2022` (comparison omitted because energy zero unspecified and Ritz omitted because energy zero unspecified).
- `k39.level_energy.5p3_2.johansson1972` (comparison omitted because energy zero unspecified and Ritz omitted because energy zero unspecified).
- `k39.level_energy.60d3_2.zhu2022` (comparison omitted because energy zero is a resolved hyperfine component and Ritz omitted because energy zero is a resolved hyperfine component).
- `k39.level_energy.61s1_2.zhu2022` (comparison omitted because energy zero is a resolved hyperfine component and Ritz omitted because energy zero is a resolved hyperfine component).
- `k39.level_energy.62d3_2.zhu2022` (comparison omitted because energy zero is a resolved hyperfine component and Ritz omitted because energy zero is a resolved hyperfine component).
- `k39.level_energy.62s1_2.chen2020` (comparison omitted because unresolved state label '62S' and Ritz omitted because unresolved state label '62S').
- `k39.level_energy.63s1_2.zhu2022` (comparison omitted because energy zero is a resolved hyperfine component and Ritz omitted because energy zero is a resolved hyperfine component).
- `k39.level_energy.64d3_2.zhu2022` (comparison omitted because energy zero is a resolved hyperfine component and Ritz omitted because energy zero is a resolved hyperfine component).
- `k39.level_energy.66d3_2.zhu2022` (comparison omitted because energy zero is a resolved hyperfine component and Ritz omitted because energy zero is a resolved hyperfine component).
- `k39.level_energy.66s1_2.chen2020` (comparison omitted because unresolved state label '66S' and Ritz omitted because unresolved state label '66S').
- `k39.level_energy.66s1_2.zhu2022` (comparison omitted because energy zero is a resolved hyperfine component and Ritz omitted because energy zero is a resolved hyperfine component).
- `k39.level_energy.68s1_2.chen2020` (comparison omitted because unresolved state label '68S' and Ritz omitted because unresolved state label '68S').
- `k39.level_energy.70d3_2.zhu2022` (comparison omitted because energy zero is a resolved hyperfine component and Ritz omitted because energy zero is a resolved hyperfine component).
- `k39.level_energy.70s1_2.chen2020` (comparison omitted because unresolved state label '70S' and Ritz omitted because unresolved state label '70S').
- `k39.level_energy.70s1_2.zhu2022` (comparison omitted because energy zero is a resolved hyperfine component and Ritz omitted because energy zero is a resolved hyperfine component).
- `k39.level_energy.74d3_2.zhu2022` (comparison omitted because energy zero is a resolved hyperfine component and Ritz omitted because energy zero is a resolved hyperfine component).
- `k39.level_energy.74s1_2.zhu2022` (comparison omitted because energy zero is a resolved hyperfine component and Ritz omitted because energy zero is a resolved hyperfine component).
- `k39.level_energy.78d3_2.zhu2022` (comparison omitted because energy zero is a resolved hyperfine component and Ritz omitted because energy zero is a resolved hyperfine component).
- `k39.level_energy.78s1_2.zhu2022` (comparison omitted because energy zero is a resolved hyperfine component and Ritz omitted because energy zero is a resolved hyperfine component).
- `k39.level_energy.82d3_2.zhu2022` (comparison omitted because energy zero is a resolved hyperfine component and Ritz omitted because energy zero is a resolved hyperfine component).
- `k39.level_energy.82s1_2.zhu2022` (comparison omitted because energy zero is a resolved hyperfine component and Ritz omitted because energy zero is a resolved hyperfine component).
- `k39.level_energy.86s1_2.zhu2022` (comparison omitted because energy zero is a resolved hyperfine component and Ritz omitted because energy zero is a resolved hyperfine component).
- `k39.level_energy.87d3_2.zhu2022` (comparison omitted because energy zero is a resolved hyperfine component and Ritz omitted because energy zero is a resolved hyperfine component).
- `k39.level_energy.89s1_2.zhu2022` (comparison omitted because energy zero is a resolved hyperfine component and Ritz omitted because energy zero is a resolved hyperfine component).
- `k39.level_energy.9p1_2.lorenzen1983` (comparison omitted because energy zero unspecified and Ritz omitted because energy zero unspecified).
- `k39.level_energy.9p3_2.lorenzen1983` (comparison omitted because energy zero unspecified and Ritz omitted because energy zero unspecified).
- `k39.quantum_defect.d3_2.delta0.peper2019` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `k39.quantum_defect.d3_2.delta0.zhu2022` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `k39.quantum_defect.d3_2.delta2.peper2019` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `k39.quantum_defect.d3_2.delta4.peper2019` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `k39.quantum_defect.d3_2.delta6.peper2019` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `k39.quantum_defect.d5_2.delta0.peper2019` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `k39.quantum_defect.d5_2.delta2.peper2019` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `k39.quantum_defect.d5_2.delta4.peper2019` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `k39.quantum_defect.d5_2.delta6.peper2019` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `k39.quantum_defect.f.delta0.peper2019` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `k39.quantum_defect.f.delta2.peper2019` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `k39.quantum_defect.g.delta0.peper2019` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `k39.quantum_defect.g.delta2.peper2019` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `k39.quantum_defect.p1_2.delta0.peper2019` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `k39.quantum_defect.p1_2.delta2.peper2019` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `k39.quantum_defect.p1_2.delta4.peper2019` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `k39.quantum_defect.p1_2.delta6.peper2019` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `k39.quantum_defect.p3_2.delta0.peper2019` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `k39.quantum_defect.p3_2.delta2.peper2019` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `k39.quantum_defect.p3_2.delta4.peper2019` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `k39.quantum_defect.p3_2.delta6.peper2019` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `k39.quantum_defect.s1_2.delta0.peper2019` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `k39.quantum_defect.s1_2.delta0.zhu2022` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `k39.quantum_defect.s1_2.delta2.peper2019` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `k39.quantum_defect.s1_2.delta4.peper2019` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `k39.quantum_defect.s1_2.delta6.peper2019` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `k39.transition_frequency.31fj-30gj.peper2019` (comparison omitted because unresolved state label '31fj' and Ritz omitted because unresolved state label '31fj').
- `k39.transition_frequency.32d3_2-31fj.peper2019` (comparison omitted because unresolved state label '31fj' and Ritz omitted because unresolved state label '31fj').
- `k39.transition_frequency.32d5_2-31fj.peper2019` (comparison omitted because unresolved state label '31fj' and Ritz omitted because unresolved state label '31fj').
- `k39.transition_frequency.32p3_2-30fj.peper2019` (comparison omitted because unresolved state label '30fj' and Ritz omitted because unresolved state label '30fj').
- `k39.transition_frequency.34p3_2-32d3_2.peper2019` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `k39.transition_frequency.34p3_2-32d5_2.peper2019` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `k39.transition_frequency.34p3_2-32fj.peper2019` (comparison omitted because unresolved state label '32fj' and Ritz omitted because unresolved state label '32fj').
- `k39.transition_frequency.35fj-34gj.peper2019` (comparison omitted because unresolved state label '35fj' and Ritz omitted because unresolved state label '35fj').
- `k39.transition_frequency.35p3_2-33d3_2.peper2019` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `k39.transition_frequency.35p3_2-33d5_2.peper2019` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `k39.transition_frequency.35p3_2-35s1_2.peper2019` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `k39.transition_frequency.35p3_2-36s1_2.peper2019` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `k39.transition_frequency.36fj-35gj.peper2019` (comparison omitted because unresolved state label '36fj' and Ritz omitted because unresolved state label '36fj').
- `k39.transition_frequency.37p1_2-35fj.peper2019` (comparison omitted because unresolved state label '35fj' and Ritz omitted because unresolved state label '35fj').
- `k39.transition_frequency.37p3_2-35d3_2.peper2019` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `k39.transition_frequency.37p3_2-35d5_2.peper2019` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `k39.transition_frequency.37p3_2-35fj.peper2019` (comparison omitted because unresolved state label '35fj' and Ritz omitted because unresolved state label '35fj').
- `k39.transition_frequency.37p3_2-38s1_2.peper2019` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `k39.transition_frequency.38fj-37gj.peper2019` (comparison omitted because unresolved state label '38fj' and Ritz omitted because unresolved state label '38fj').
- `k39.transition_frequency.40p3_2-38fj.peper2019.a` (comparison omitted because unresolved state label '38fj' and Ritz omitted because unresolved state label '38fj').
- `k39.transition_frequency.40p3_2-38fj.peper2019.b` (comparison omitted because unresolved state label '38fj' and Ritz omitted because unresolved state label '38fj').
- `k39.transition_frequency.41p1_2-39fj.peper2019` (comparison omitted because unresolved state label '39fj' and Ritz omitted because unresolved state label '39fj').
- `k39.transition_frequency.41p3_2-39fj.peper2019` (comparison omitted because unresolved state label '39fj' and Ritz omitted because unresolved state label '39fj').
- `k39.transition_frequency.42p3_2-40fj.peper2019` (comparison omitted because unresolved state label '40fj' and Ritz omitted because unresolved state label '40fj').
- `k39.transition_frequency.43p3_2-41fj.peper2019` (comparison omitted because unresolved state label '41fj' and Ritz omitted because unresolved state label '41fj').
- `k39.transition_frequency.44p3_2-42fj.peper2019` (comparison omitted because unresolved state label '42fj' and Ritz omitted because unresolved state label '42fj').
- `k39.transition_frequency.47p3_2-45fj.peper2019` (comparison omitted because unresolved state label '45fj' and Ritz omitted because unresolved state label '45fj').
- `k39.transition_frequency.49p3_2-47fj.peper2019` (comparison omitted because unresolved state label '47fj' and Ritz omitted because unresolved state label '47fj').
- `k39.transition_frequency.4s-5p1_2.zhu2022` (comparison omitted because unresolved state label '4S' and Ritz omitted because unresolved state label '4S').
- `k39.transition_frequency.4s1_2-5p1_2.xu2016` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `k39.transition_frequency.4s1_2-6s1_2.thompson1983` (comparison omitted because multiple primary measurements are named).
- `k39.transition_frequency.51p3_2-48d3_2.peper2019` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `k39.transition_frequency.51p3_2-48d5_2.peper2019` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `k39.transition_frequency.51p3_2-50s1_2.peper2019` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `k39.transition_frequency.51p3_2-51d3_2.peper2019` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `k39.transition_frequency.51p3_2-51d5_2.peper2019` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `k39.transition_frequency.51p3_2-53s1_2.peper2019` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `k39.transition_frequency.70p3_2-67s1_2.peper2019` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `k39.transition_frequency.70p3_2-75s1_2.peper2019` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `k40.isotope_shift.4s-5p1_2.39_40.behrle2011` (comparison omitted because hyperfine centroid or component unspecified).
- `k40.isotope_shift.4s-5p1_2.39_40.iwata2010` (comparison omitted because hyperfine centroid or component unspecified).
- `k41.isotope_shift.4s-4p1_2.39_41.bendali1981` (comparison omitted because hyperfine centroid or component unspecified).
- `k41.isotope_shift.4s-5p1_2.39_41.behrle2011` (comparison omitted because hyperfine centroid or component unspecified).
- `k41.isotope_shift.4s-5p1_2.39_41.halloran2009` (comparison omitted because hyperfine centroid or component unspecified).
- `k41.isotope_shift.4s-5p1_2.39_41.halloran2009.mot` (comparison omitted because hyperfine centroid or component unspecified).

### Li

- `li.lifetime.2p.carlsson1989.via_schmitt` (comparison omitted because isotope unspecified or composite).
- `li.lifetime.2p.gaupp1982.via_schmitt` (comparison omitted because isotope unspecified or composite).
- `li.lifetime.2p.martin1997.via_schmitt` (comparison omitted because isotope unspecified or composite).
- `li.lifetime.2p.mcalexander1996.via_schmitt` (comparison omitted because isotope unspecified or composite).
- `li.lifetime.2p.schmitt` (comparison omitted because isotope unspecified or composite).
- `li.lifetime.2p.volz1996.via_schmitt` (comparison omitted because isotope unspecified or composite).
- `li.lifetime.2p1_2.linton1996.via_bouloufa2009` (comparison omitted because isotope unspecified or composite).
- `li.lifetime.2p1_2.mcalexander1996.via_bouloufa2009` (comparison omitted because isotope unspecified or composite).
- `li.lifetime.3d.schmitt` (comparison omitted because isotope unspecified or composite).
- `li.lifetime.3d.schulzehagenest1977.via_schmitt` (comparison omitted because isotope unspecified or composite).
- `li.lifetime.3s.schmitt` (comparison omitted because isotope unspecified or composite).
- `li.lifetime.3s.volz1996.via_schmitt` (comparison omitted because isotope unspecified or composite).
- `li.line_strength.2p_3d.schmitt` (comparison omitted because isotope unspecified or composite).
- `li.line_strength.2p_3s.schmitt` (comparison omitted because isotope unspecified or composite).
- `li.line_strength.2s_2p.schmitt` (comparison omitted because isotope unspecified or composite).
- `li.polarizability.2s1_2.molof1974.via_miffre2006` (comparison omitted because isotope unspecified or composite).
- `li.polarizability.2s1_2.molof1974.via_mitroy2010` (comparison omitted because isotope unspecified or composite).
- `li.tensor_polarizability.2p3_2.windholz1992` (comparison omitted because isotope unspecified or composite).
- `li6.hyperfine_constant.2p1_2.a.li2020rui2021.via_allegrini2022` (comparison omitted because multiple primary measurements are named).
- `li6.hyperfine_constant.2s1_2.a.wu2018li2020.via_allegrini2022` (comparison omitted because multiple primary measurements are named).
- `li6.transition_frequency.2p1_2-3s1_2.radziemski1995.via_nasiri2023` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `li6.transition_frequency.2p1_2-4s1_2.radziemski1995.via_nasiri2023` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `li6.transition_frequency.2p1_2-5s1_2.radziemski1995.via_nasiri2023` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `li6.transition_frequency.2p1_2-6s1_2.radziemski1995.via_nasiri2023` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `li6.transition_frequency.2p3_2-3s1_2.radziemski1995.via_nasiri2023` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `li6.transition_frequency.2p3_2-4s1_2.radziemski1995.via_nasiri2023` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `li6.transition_frequency.2p3_2-5s1_2.radziemski1995.via_nasiri2023` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `li6.transition_frequency.2p3_2-6s1_2.radziemski1995.via_nasiri2023` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `li6.transition_frequency.2s1_2-2p1_2.radziemski1995.via_nasiri2023` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `li6.transition_frequency.2s1_2-2p3_2.radziemski1995.via_nasiri2023` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `li6.transition_frequency.2s1_2-3p1_2.radziemski1995.via_nasiri2023` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `li6.transition_frequency.2s1_2-3p3_2.radziemski1995.via_nasiri2023` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `li6.transition_frequency.2s1_2_f1_2-2p1_2_f1_2.li2020` (Ritz omitted because resolved hyperfine or magnetic component).
- `li6.transition_frequency.2s1_2_f1_2-2p1_2_f3_2.li2020` (Ritz omitted because resolved hyperfine or magnetic component).
- `li6.transition_frequency.2s1_2_f3_2-2p1_2_f1_2.li2020` (Ritz omitted because resolved hyperfine or magnetic component).
- `li6.transition_frequency.2s1_2_f3_2-2p1_2_f3_2.li2020` (Ritz omitted because resolved hyperfine or magnetic component).
- `li6.transition_frequency.2s1_2_f3_2-2p1_2_f3_2.sansonetti2011.via_li2020` (Ritz omitted because resolved hyperfine or magnetic component).
- `li6.transition_frequency.3p1_2-4s1_2.radziemski1995.via_nasiri2023` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `li6.transition_frequency.3p1_2-5s1_2.radziemski1995.via_nasiri2023` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `li6.transition_frequency.3p1_2-6s1_2.radziemski1995.via_nasiri2023` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `li6.transition_frequency.3p3_2-4s1_2.radziemski1995.via_nasiri2023` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `li6.transition_frequency.3p3_2-5s1_2.radziemski1995.via_nasiri2023` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `li6.transition_frequency.3p3_2-6s1_2.radziemski1995.via_nasiri2023` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `li6.transition_frequency.3s1_2-3p1_2.radziemski1995.via_nasiri2023` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `li6.transition_frequency.3s1_2-3p3_2.radziemski1995.via_nasiri2023` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `li6.two_photon_hfs_interval.2s-3s.bushaw2003.via_noertershaeuser2011` (comparison omitted because no verified labels for other:two_photon_hyperfine_interval).
- `li6.two_photon_hfs_interval.2s-3s.noertershaeuser2011` (comparison omitted because no verified labels for other:two_photon_hyperfine_interval).
- `li7.fine_structure_interval.10p.oxley2010` (comparison omitted because hyperfine centroid or component unspecified).
- `li7.ionization_energy.bushaw2007.via_oxley2010` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `li7.isotope_shift.2s1_2-2p1_2.das2007.via_noertershaeuser2011` (comparison omitted because hyperfine centroid or component unspecified).
- `li7.isotope_shift.2s1_2-2p1_2.noble2006.via_noertershaeuser2011` (comparison omitted because hyperfine centroid or component unspecified).
- `li7.isotope_shift.2s1_2-2p1_2.sansonetti1995.via_noertershaeuser2011` (comparison omitted because hyperfine centroid or component unspecified).
- `li7.isotope_shift.2s1_2-2p1_2.scherf1996.via_noertershaeuser2011` (comparison omitted because hyperfine centroid or component unspecified).
- `li7.isotope_shift.2s1_2-2p1_2.walls2003.via_noertershaeuser2011` (comparison omitted because hyperfine centroid or component unspecified).
- `li7.isotope_shift.2s1_2-2p3_2.sansonetti1995.via_noertershaeuser2011` (comparison omitted because hyperfine centroid or component unspecified).
- `li7.isotope_shift.2s1_2-2p3_2.scherf1996.via_noertershaeuser2011` (comparison omitted because hyperfine centroid or component unspecified).
- `li7.isotope_shift.2s1_2-3s1_2.sanchez2009` (comparison omitted because hyperfine centroid or component unspecified).
- `li7.level_energy.10p.ballard2001.via_oxley2010` (comparison omitted because unresolved state label '10p' and Ritz omitted because unresolved state label '10p').
- `li7.level_energy.10p.france1930.via_oxley2010` (comparison omitted because unresolved state label '10p' and Ritz omitted because unresolved state label '10p').
- `li7.level_energy.10p.oxley2010` (comparison omitted because unresolved state label '10p' and Ritz omitted because unresolved state label '10p').
- `li7.level_energy.11p.oxley2010apb` (comparison omitted because unresolved state label '11p' and Ritz omitted because unresolved state label '11p').
- `li7.level_energy.12p.oxley2010apb` (comparison omitted because unresolved state label '12p' and Ritz omitted because unresolved state label '12p').
- `li7.level_energy.13p.oxley2010apb` (comparison omitted because unresolved state label '13p' and Ritz omitted because unresolved state label '13p').
- `li7.level_energy.14p.oxley2010apb` (comparison omitted because unresolved state label '14p' and Ritz omitted because unresolved state label '14p').
- `li7.level_energy.15p.oxley2010apb` (comparison omitted because unresolved state label '15p' and Ritz omitted because unresolved state label '15p').
- `li7.level_energy.8p.oxley2010apb` (comparison omitted because unresolved state label '8p' and Ritz omitted because unresolved state label '8p').
- `li7.level_energy.9p.oxley2010apb` (comparison omitted because unresolved state label '9p' and Ritz omitted because unresolved state label '9p').
- `li7.polarizability_difference.2s-2p1_2.hunter1991` (comparison omitted because polarizability frequency or static limit unspecified).
- `li7.polarizability_difference.2s-2p1_2.windholz1992` (comparison omitted because polarizability frequency or static limit unspecified).
- `li7.polarizability_difference.2s-2p3_2.windholz1992` (comparison omitted because polarizability frequency or static limit unspecified).
- `li7.quantum_defect.10p.oxley2010` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `li7.quantum_defect.11p.oxley2010apb` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `li7.quantum_defect.12p.oxley2010apb` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `li7.quantum_defect.13p.oxley2010apb` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `li7.quantum_defect.14p.oxley2010apb` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `li7.quantum_defect.15p.oxley2010apb` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `li7.quantum_defect.8p.oxley2010apb` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `li7.quantum_defect.9p.oxley2010apb` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `li7.splitting_isotope_shift.2p.brown2013` (comparison omitted because no verified labels for other:splitting_isotope_shift).
- `li7.splitting_isotope_shift.2p.das2007.via_brown2013` (comparison omitted because no verified labels for other:splitting_isotope_shift).
- `li7.splitting_isotope_shift.2p.noble2006.via_brown2013` (comparison omitted because no verified labels for other:splitting_isotope_shift).
- `li7.splitting_isotope_shift.2p.sansonetti2011.via_brown2013` (comparison omitted because no verified labels for other:splitting_isotope_shift).
- `li7.splitting_isotope_shift.2p.walls2003.via_brown2013` (comparison omitted because no verified labels for other:splitting_isotope_shift).
- `li7.transition_frequency.2p1_2-3s1_2.radziemski1995.via_nasiri2023` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `li7.transition_frequency.2p1_2-4s1_2.radziemski1995.via_nasiri2023` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `li7.transition_frequency.2p1_2-5s1_2.radziemski1995.via_nasiri2023` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `li7.transition_frequency.2p1_2-6s1_2.radziemski1995.via_nasiri2023` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `li7.transition_frequency.2p3_2-3s1_2.radziemski1995.via_nasiri2023` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `li7.transition_frequency.2p3_2-4s1_2.radziemski1995.via_nasiri2023` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `li7.transition_frequency.2p3_2-5s1_2.radziemski1995.via_nasiri2023` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `li7.transition_frequency.2p3_2-6s1_2.radziemski1995.via_nasiri2023` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `li7.transition_frequency.2s1_2-2p1_2.radziemski1995.via_nasiri2023` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `li7.transition_frequency.2s1_2-2p3_2.radziemski1995.via_nasiri2023` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `li7.transition_frequency.2s1_2-3p1_2.radziemski1995.via_nasiri2023` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `li7.transition_frequency.2s1_2-3p3_2.radziemski1995.via_nasiri2023` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `li7.transition_frequency.3p1_2-4s1_2.radziemski1995.via_nasiri2023` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `li7.transition_frequency.3p1_2-5s1_2.radziemski1995.via_nasiri2023` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `li7.transition_frequency.3p1_2-6s1_2.radziemski1995.via_nasiri2023` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `li7.transition_frequency.3p3_2-4s1_2.radziemski1995.via_nasiri2023` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `li7.transition_frequency.3p3_2-5s1_2.radziemski1995.via_nasiri2023` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `li7.transition_frequency.3p3_2-6s1_2.radziemski1995.via_nasiri2023` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `li7.transition_frequency.3s1_2-3p1_2.radziemski1995.via_nasiri2023` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `li7.transition_frequency.3s1_2-3p3_2.radziemski1995.via_nasiri2023` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `li7.tuneout_tensor_modulation.2s1_2_f2_mf0.copenhaver2019` (comparison omitted because no verified labels for other:tuneout_polarization_modulation).
- `li7.tuneout_wavelength.2s1_2_f2_mf0.sigma_pol.copenhaver2019` (comparison omitted because unverified unit 'MHz').
- `li7.two_photon_hfs_interval.2s-3s.bushaw2003.via_noertershaeuser2011` (comparison omitted because no verified labels for other:two_photon_hyperfine_interval).
- `li7.two_photon_hfs_interval.2s-3s.noertershaeuser2011` (comparison omitted because no verified labels for other:two_photon_hyperfine_interval).

### Mg+

- `mg+.lifetime.3p1_2.ansbacher1989.via_kaur2020` (comparison omitted because isotope unspecified or composite).
- `mg+.lifetime.3p3_2.ansbacher1989.via_kaur2020` (comparison omitted because isotope unspecified or composite).
- `mg+.lifetime.3p3_2.smith1966.via_kaur2020` (comparison omitted because isotope unspecified or composite).
- `mg+.linewidth.3p1_2.ansbacher1989.via_clos2014.b` (comparison omitted because isotope unspecified or composite).
- `mg+.linewidth.3p3_2.ansbacher1989.via_clos2014.a` (comparison omitted because isotope unspecified or composite).
- `mg25+.hyperfine_constant.2s1_2.a.brewer2019` (comparison omitted because principal quantum number missing in '2S1/2').
- `mg25+.hyperfine_constant.2s1_2.a.itano1981.via_brewer2019` (comparison omitted because principal quantum number missing in '2S1/2').
- `mg25+.hyperfine_constant.2s1_2.a.xu2017.via_brewer2019` (comparison omitted because principal quantum number missing in '2S1/2').
- `mg25+.hyperfine_splitting.2s1_2.brewer2019` (comparison omitted because principal quantum number missing in '2S1/2').
- `mg25+.other_g_factor_ratio.2s1_2.brewer2019` (comparison omitted because principal quantum number missing in '2S1/2').
- `mg25+.other_g_factor_ratio.2s1_2.itano1981.via_brewer2019` (comparison omitted because principal quantum number missing in '2S1/2').
- `mg25+.transition_frequency.3s1_2-3d5_2.centroid.goorvitch.via_clos2014` (comparison omitted because source does not specify the isotope and Ritz omitted because source does not specify the isotope).
- `mg25+.transition_frequency.3s1_2-3d5_2.centroid.martin.via_clos2014` (comparison omitted because source does not specify the isotope and Ritz omitted because source does not specify the isotope).
- `mg25+.transition_frequency.3s1_2-4p3_2.centroid.goorvitch.via_clos2014` (comparison omitted because source does not specify the isotope and Ritz omitted because source does not specify the isotope).
- `mg25+.transition_frequency.3s1_2-4p3_2.centroid.martin.via_clos2014` (comparison omitted because source does not specify the isotope and Ritz omitted because source does not specify the isotope).
- `mg26+.isotope_shift.3p1_2-3p3_2.mg24.batteiger2009` (comparison omitted because isotope-shift reference or convention unspecified).
- `mg26+.isotope_shift.3s1_2-3p1_2.mg24.batteiger2009` (comparison omitted because isotope-shift reference or convention unspecified).
- `mg26+.isotope_shift.3s1_2-3p3_2.mg24.batteiger2009` (comparison omitted because isotope-shift reference or convention unspecified).

### Mg

- `mg.ionization_energy.3s2_1s0.brown1973` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `mg.ionization_energy.3s2_1s0.camus1974` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `mg.ionization_energy.3s2_1s0.martin1980` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `mg.lifetime.3p2_3p0.aldenius2007` (comparison omitted because isotope unspecified or composite).
- `mg.lifetime.3p2_3p1.aldenius2007` (comparison omitted because isotope unspecified or composite).
- `mg.lifetime.3p2_3p2.aldenius2007` (comparison omitted because isotope unspecified or composite).
- `mg.lifetime.3s3d_3d.aldenius2007` (comparison omitted because isotope unspecified or composite).
- `mg.lifetime.3s3d_3d.andersen1972` (comparison omitted because isotope unspecified or composite).
- `mg.lifetime.3s3d_3d.kwiatkowski1980` (comparison omitted because isotope unspecified or composite).
- `mg.lifetime.3s3d_3d.schaefer1971` (comparison omitted because isotope unspecified or composite).
- `mg.lifetime.3s3p_3p1.furcinitti1975` (comparison omitted because isotope unspecified or composite).
- `mg.lifetime.3s3p_3p1.godone1992` (comparison omitted because isotope unspecified or composite).
- `mg.lifetime.3s3p_3p1.kwong1982` (comparison omitted because isotope unspecified or composite).
- `mg.lifetime.3s3p_3p1.mitchell1975` (comparison omitted because isotope unspecified or composite).
- `mg.lifetime.3s4d_3d.aldenius2007` (comparison omitted because isotope unspecified or composite).
- `mg.lifetime.3s4d_3d.andersen1972` (comparison omitted because isotope unspecified or composite).
- `mg.lifetime.3s4d_3d.kwiatkowski1980` (comparison omitted because isotope unspecified or composite).
- `mg.lifetime.3s4d_3d.schaefer1971` (comparison omitted because isotope unspecified or composite).
- `mg.lifetime.3s4s_3s1.aldenius2007` (comparison omitted because isotope unspecified or composite).
- `mg.lifetime.3s4s_3s1.andersen1972` (comparison omitted because isotope unspecified or composite).
- `mg.lifetime.3s4s_3s1.kwiatkowski1980` (comparison omitted because isotope unspecified or composite).
- `mg.lifetime.3s4s_3s1.schaefer1971` (comparison omitted because isotope unspecified or composite).
- `mg.lifetime.3s5d_3d.aldenius2007` (comparison omitted because isotope unspecified or composite).
- `mg.lifetime.3s5d_3d.kwiatkowski1980` (comparison omitted because isotope unspecified or composite).
- `mg.lifetime.3s5s_3s1.aldenius2007` (comparison omitted because isotope unspecified or composite).
- `mg.lifetime.3s5s_3s1.schaefer1971` (comparison omitted because isotope unspecified or composite).
- `mg.oscillator_strength.3s2_1s0-3s3p_1p1.morton2003` (comparison omitted because isotope unspecified or composite).
- `mg.polarizability.3s2_1s0-3s3p_3p1_m0.rieger1996` (comparison omitted because isotope unspecified or composite).
- `mg.polarizability.3s2_1s0.ma2015` (comparison omitted because isotope unspecified or composite).
- `mg.quantum_defect.3snd_1d2.macadam2012` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `mg.quantum_defect.3sns_1s0.macadam2012` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `mg.transition_frequency.3s3d_3d1-3s3d_3d3.isaksen1979` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `mg.transition_frequency.3s3d_3d2-3s3d_3d3.isaksen1979` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `mg.transition_frequency.3s3p_3p0-3s4s_3s1.aldenius2007` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `mg.transition_frequency.3s3p_3p1-3s4s_3s1.aldenius2007` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `mg.transition_frequency.3s3p_3p2-3s4s_3s1.aldenius2007` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `mg.transition_frequency.3s4d_3d1-3s4d_3d3.isaksen1979` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `mg.transition_frequency.3s4d_3d2-3s4d_3d3.isaksen1979` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `mg24.decay_rate.3s3d_1d2-3s3p_3p12.therkildsen2009` (comparison omitted because unresolved state label '3s3p 3P2,1').
- `mg24.level_energy.3s3p_3p1.risberg1965.friebe2008` (comparison omitted because source does not specify the isotope and Ritz omitted because source does not specify the isotope).
- `mg24.magic_wavelength.3s2_1s0-3s3p_3p0.kulosa2015` (comparison omitted because unresolved state label '1S0').
- `mg24.other_ac_stark_slope.3s2_1s0-3s3p_3p0.kulosa2015` (comparison omitted because unresolved state label '1S0').
- `mg24.other_effective_decay.3s3d_1d2.therkildsen2009.oppositepol` (comparison omitted because unresolved state label '3s3p 3P2,1').
- `mg24.other_quadratic_zeeman.3s2_1s0-3s3p_3p0.kulosa2015` (comparison omitted because unresolved state label '1S0').
- `mg24.transition_frequency.3s2_1s0-3s3p_3p0.kulosa2015` (comparison omitted because unresolved state label '1S0' and Ritz omitted because unresolved state label '1S0').
- `mg25.isotope_shift.3s2_1s0-3s3p_3p1_f3_2.sterr1993` (comparison omitted because isotope-shift reference or convention unspecified).
- `mg25.isotope_shift.3s2_1s0-3s3p_3p1_f5_2.sterr1993` (comparison omitted because isotope-shift reference or convention unspecified).
- `mg25.isotope_shift.3s2_1s0-3s3p_3p1_f7_2.sterr1993` (comparison omitted because isotope-shift reference or convention unspecified).
- `mg25.isotope_shift.3s3p_3p0-3s4s_3s1.hallstadius1978` (comparison omitted because hyperfine centroid or component unspecified).
- `mg25.isotope_shift.3s3p_3p0-3s4s_3s1.he2009` (comparison omitted because isotope-shift reference or convention unspecified).
- `mg25.isotope_shift.3s3p_3p0-3s4s_3s1.novero1990` (comparison omitted because hyperfine centroid or component unspecified).
- `mg25.isotope_shift.3s3p_3p1-3s4s_3s1.hallstadius1978` (comparison omitted because hyperfine centroid or component unspecified).
- `mg25.isotope_shift.3s3p_3p1-3s4s_3s1.he2009` (comparison omitted because isotope-shift reference or convention unspecified).
- `mg25.isotope_shift.3s3p_3p1-3s4s_3s1.novero1990` (comparison omitted because hyperfine centroid or component unspecified).
- `mg25.isotope_shift.3s3p_3p2-3s4s_3s1.hallstadius1978` (comparison omitted because hyperfine centroid or component unspecified).
- `mg25.isotope_shift.3s3p_3p2-3s4s_3s1.he2009` (comparison omitted because isotope-shift reference or convention unspecified).
- `mg25.isotope_shift.3s3p_3p2-3s4s_3s1.novero1990` (comparison omitted because hyperfine centroid or component unspecified).
- `mg26.isotope_shift.3s3p_3p0-3s4s_3s1.crawford1949` (comparison omitted because isotope-shift reference or convention unspecified).
- `mg26.isotope_shift.3s3p_3p0-3s4s_3s1.hallstadius1978` (comparison omitted because isotope-shift reference or convention unspecified).
- `mg26.isotope_shift.3s3p_3p0-3s4s_3s1.he2009` (comparison omitted because isotope-shift reference or convention unspecified).
- `mg26.isotope_shift.3s3p_3p0-3s4s_3s1.novero1990` (comparison omitted because isotope-shift reference or convention unspecified).
- `mg26.isotope_shift.3s3p_3p1-3s4s_3s1.crawford1949` (comparison omitted because isotope-shift reference or convention unspecified).
- `mg26.isotope_shift.3s3p_3p1-3s4s_3s1.hallstadius1978` (comparison omitted because isotope-shift reference or convention unspecified).
- `mg26.isotope_shift.3s3p_3p1-3s4s_3s1.he2009` (comparison omitted because isotope-shift reference or convention unspecified).
- `mg26.isotope_shift.3s3p_3p1-3s4s_3s1.novero1990` (comparison omitted because isotope-shift reference or convention unspecified).
- `mg26.isotope_shift.3s3p_3p2-3s4s_3s1.crawford1949` (comparison omitted because isotope-shift reference or convention unspecified).
- `mg26.isotope_shift.3s3p_3p2-3s4s_3s1.hallstadius1978` (comparison omitted because isotope-shift reference or convention unspecified).
- `mg26.isotope_shift.3s3p_3p2-3s4s_3s1.he2009` (comparison omitted because isotope-shift reference or convention unspecified).
- `mg26.isotope_shift.3s3p_3p2-3s4s_3s1.novero1990` (comparison omitted because isotope-shift reference or convention unspecified).

### Na

- `na23.decay_rate.3p3_2.steck` (comparison omitted because multiple primary measurements are named).
- `na23.hyperfine_constant.3p1_2.allegrini-wa` (comparison omitted because compiled result has no independent primary measurement).
- `na23.ionization_energy.3s1_2.steck` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `na23.ionization_energy.3s1_2.steck.2` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `na23.ionization_energy.3s2s1_2.sansonetti2008` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `na23.ionization_energy.3s2s1_2.sansonetti2008.2` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `na23.level_energy.10f2f5_27_2.sansonetti2008` (comparison omitted because unresolved state label '10f 2F5/2,7/2' and Ritz omitted because unresolved state label '10f 2F5/2,7/2').
- `na23.level_energy.10g2g7_29_2.sansonetti2008` (comparison omitted because unresolved state label '10g 2G7/2,9/2' and Ritz omitted because unresolved state label '10g 2G7/2,9/2').
- `na23.level_energy.10h2h9_211_2.sansonetti2008` (comparison omitted because unresolved state label '10h 2H9/2,11/2' and Ritz omitted because unresolved state label '10h 2H9/2,11/2').
- `na23.level_energy.11f2f5_27_2.sansonetti2008` (comparison omitted because unresolved state label '11f 2F5/2,7/2' and Ritz omitted because unresolved state label '11f 2F5/2,7/2').
- `na23.level_energy.12f2f5_27_2.sansonetti2008` (comparison omitted because unresolved state label '12f 2F5/2,7/2' and Ritz omitted because unresolved state label '12f 2F5/2,7/2').
- `na23.level_energy.12g2g7_29_2.sansonetti2008` (comparison omitted because unresolved state label '12g 2G7/2,9/2' and Ritz omitted because unresolved state label '12g 2G7/2,9/2').
- `na23.level_energy.14f2f5_27_2.sansonetti2008` (comparison omitted because unresolved state label '14f 2F5/2,7/2' and Ritz omitted because unresolved state label '14f 2F5/2,7/2').
- `na23.level_energy.14g2g7_29_2.sansonetti2008` (comparison omitted because unresolved state label '14g 2G7/2,9/2' and Ritz omitted because unresolved state label '14g 2G7/2,9/2').
- `na23.level_energy.16f2f5_27_2.sansonetti2008` (comparison omitted because unresolved state label '16f 2F5/2,7/2' and Ritz omitted because unresolved state label '16f 2F5/2,7/2').
- `na23.level_energy.16g2g7_29_2.sansonetti2008` (comparison omitted because unresolved state label '16g 2G7/2,9/2' and Ritz omitted because unresolved state label '16g 2G7/2,9/2').
- `na23.level_energy.18d2d3_25_2.sansonetti2008` (comparison omitted because unresolved state label '18d 2D3/2,5/2' and Ritz omitted because unresolved state label '18d 2D3/2,5/2').
- `na23.level_energy.18f2f5_27_2.sansonetti2008` (comparison omitted because unresolved state label '18f 2F5/2,7/2' and Ritz omitted because unresolved state label '18f 2F5/2,7/2').
- `na23.level_energy.20d2d3_25_2.sansonetti2008` (comparison omitted because unresolved state label '20d 2D3/2,5/2' and Ritz omitted because unresolved state label '20d 2D3/2,5/2').
- `na23.level_energy.20f2f5_27_2.sansonetti2008` (comparison omitted because unresolved state label '20f 2F5/2,7/2' and Ritz omitted because unresolved state label '20f 2F5/2,7/2').
- `na23.level_energy.20g2g7_29_2.sansonetti2008` (comparison omitted because unresolved state label '20g 2G7/2,9/2' and Ritz omitted because unresolved state label '20g 2G7/2,9/2').
- `na23.level_energy.3d2d3_2.sansonetti2008` (comparison omitted because multiple primary measurements are named).
- `na23.level_energy.3d2d5_2.sansonetti2008` (comparison omitted because multiple primary measurements are named).
- `na23.level_energy.4d2d3_2.sansonetti2008` (comparison omitted because multiple primary measurements are named).
- `na23.level_energy.4d2d5_2.sansonetti2008` (comparison omitted because multiple primary measurements are named).
- `na23.level_energy.4f2f5_27_2.sansonetti2008` (comparison omitted because unresolved state label '4f 2F5/2,7/2' and Ritz omitted because unresolved state label '4f 2F5/2,7/2').
- `na23.level_energy.5d2d3_2.sansonetti2008` (comparison omitted because multiple primary measurements are named).
- `na23.level_energy.5d2d5_2.sansonetti2008` (comparison omitted because multiple primary measurements are named).
- `na23.level_energy.5f2f5_27_2.sansonetti2008` (comparison omitted because unresolved state label '5f 2F5/2,7/2' and Ritz omitted because unresolved state label '5f 2F5/2,7/2').
- `na23.level_energy.5g2g7_29_2.sansonetti2008` (comparison omitted because unresolved state label '5g 2G7/2,9/2' and Ritz omitted because unresolved state label '5g 2G7/2,9/2').
- `na23.level_energy.5s2s1_2.sansonetti2008` (comparison omitted because multiple primary measurements are named).
- `na23.level_energy.6d2d3_2.sansonetti2008` (comparison omitted because multiple primary measurements are named).
- `na23.level_energy.6d2d5_2.sansonetti2008` (comparison omitted because multiple primary measurements are named).
- `na23.level_energy.6f2f5_27_2.sansonetti2008` (comparison omitted because unresolved state label '6f 2F5/2,7/2' and Ritz omitted because unresolved state label '6f 2F5/2,7/2').
- `na23.level_energy.6s2s1_2.sansonetti2008` (comparison omitted because multiple primary measurements are named).
- `na23.level_energy.7d2d3_25_2.sansonetti2008` (comparison omitted because unresolved state label '7d 2D3/2,5/2' and Ritz omitted because unresolved state label '7d 2D3/2,5/2').
- `na23.level_energy.7f2f5_27_2.sansonetti2008` (comparison omitted because unresolved state label '7f 2F5/2,7/2' and Ritz omitted because unresolved state label '7f 2F5/2,7/2').
- `na23.level_energy.7g2g7_29_2.sansonetti2008` (comparison omitted because unresolved state label '7g 2G7/2,9/2' and Ritz omitted because unresolved state label '7g 2G7/2,9/2').
- `na23.level_energy.7h2h9_211_2.sansonetti2008` (comparison omitted because unresolved state label '7h 2H9/2,11/2' and Ritz omitted because unresolved state label '7h 2H9/2,11/2').
- `na23.level_energy.7s2s1_2.sansonetti2008` (comparison omitted because multiple primary measurements are named).
- `na23.level_energy.8d2d3_25_2.sansonetti2008` (comparison omitted because unresolved state label '8d 2D3/2,5/2' and Ritz omitted because unresolved state label '8d 2D3/2,5/2').
- `na23.level_energy.8f2f5_27_2.sansonetti2008` (comparison omitted because unresolved state label '8f 2F5/2,7/2' and Ritz omitted because unresolved state label '8f 2F5/2,7/2').
- `na23.level_energy.8g2g7_29_2.sansonetti2008` (comparison omitted because unresolved state label '8g 2G7/2,9/2' and Ritz omitted because unresolved state label '8g 2G7/2,9/2').
- `na23.level_energy.8h2h9_211_2.sansonetti2008` (comparison omitted because unresolved state label '8h 2H9/2,11/2' and Ritz omitted because unresolved state label '8h 2H9/2,11/2').
- `na23.level_energy.9d2d3_25_2.sansonetti2008` (comparison omitted because unresolved state label '9d 2D3/2,5/2' and Ritz omitted because unresolved state label '9d 2D3/2,5/2').
- `na23.level_energy.9f2f5_27_2.sansonetti2008` (comparison omitted because unresolved state label '9f 2F5/2,7/2' and Ritz omitted because unresolved state label '9f 2F5/2,7/2').
- `na23.level_energy.9g2g7_29_2.sansonetti2008` (comparison omitted because unresolved state label '9g 2G7/2,9/2' and Ritz omitted because unresolved state label '9g 2G7/2,9/2').
- `na23.level_energy.9h2h9_211_2.sansonetti2008` (comparison omitted because unresolved state label '9h 2H9/2,11/2' and Ritz omitted because unresolved state label '9h 2H9/2,11/2').
- `na23.lifetime.3p3_2.steck` (comparison omitted because multiple primary measurements are named).
- `na23.linewidth.3s1_2-3p3_2.steck` (comparison omitted because multiple primary measurements are named).
- `na23.oscillator_strength.3s1_2-3p3_2.steck` (comparison omitted because multiple primary measurements are named).
- `na23.other-fine_structure_coefficient.np.fabre1980` (comparison omitted because unresolved state label 'nP').
- `na23.other-fine_structure_interval.16p1_2-16p3_2.fabre-gallagher1977` (comparison omitted because hyperfine centroid or component unspecified).
- `na23.other-fine_structure_interval.17p1_2-17p3_2.fabre-gallagher1977` (comparison omitted because hyperfine centroid or component unspecified).
- `na23.other-fine_structure_interval.18p1_2-18p3_2.fabre-gallagher1977` (comparison omitted because hyperfine centroid or component unspecified).
- `na23.other-fine_structure_interval.19p1_2-19p3_2.fabre-gallagher1977` (comparison omitted because hyperfine centroid or component unspecified).
- `na23.other-fine_structure_interval.23p1_2-23p3_2.fabre1980-22d-23p` (comparison omitted because hyperfine centroid or component unspecified).
- `na23.other-fine_structure_interval.23p1_2-23p3_2.fabre1980-23s-23p` (comparison omitted because hyperfine centroid or component unspecified).
- `na23.other-fine_structure_interval.24p1_2-24p3_2.fabre1980-24s-24p` (comparison omitted because hyperfine centroid or component unspecified).
- `na23.other-fine_structure_interval.25p1_2-25p3_2.fabre1980-24d-25p` (comparison omitted because hyperfine centroid or component unspecified).
- `na23.other-fine_structure_interval.25p1_2-25p3_2.fabre1980-25s-25p` (comparison omitted because hyperfine centroid or component unspecified).
- `na23.other-fine_structure_interval.27p1_2-27p3_2.fabre1980-26d-27p` (comparison omitted because hyperfine centroid or component unspecified).
- `na23.other-fine_structure_interval.28p1_2-28p3_2.fabre1980-27d-28p` (comparison omitted because hyperfine centroid or component unspecified).
- `na23.other-fine_structure_interval.32p1_2-32p3_2.fabre1980-32s-32p` (comparison omitted because hyperfine centroid or component unspecified).
- `na23.other-fine_structure_interval.33p1_2-33p3_2.fabre1980-33s-33p` (comparison omitted because hyperfine centroid or component unspecified).
- `na23.other-fine_structure_interval.34p1_2-34p3_2.fabre1980-34s-34p` (comparison omitted because hyperfine centroid or component unspecified).
- `na23.other-fine_structure_interval.35p1_2-35p3_2.fabre1980-34s-35p` (comparison omitted because hyperfine centroid or component unspecified).
- `na23.other-fine_structure_interval.36p1_2-36p3_2.fabre1980-35s-36p` (comparison omitted because hyperfine centroid or component unspecified).
- `na23.other-fine_structure_interval.36p1_2-36p3_2.fabre1980-36s-36p` (comparison omitted because hyperfine centroid or component unspecified).
- `na23.other-polarizability_ratio.3s1_2.holmgren2010-k` (comparison omitted because no verified labels for other:polarizability_ratio).
- `na23.other-polarizability_ratio.3s1_2.holmgren2010-rb` (comparison omitted because no verified labels for other:polarizability_ratio).
- `na23.polarizability.3s1_2.holmgren2010` (comparison omitted because scalar or tensor polarizability unspecified).
- `na23.quantum_defect.nd-delta0.fabre1980` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `na23.quantum_defect.nf-delta0.fabre1980` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `na23.quantum_defect.np-deltaconstant.fabre-cooke1977` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `na23.quantum_defect.np1_2-delta0.fabre1980` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `na23.quantum_defect.np1_2-delta2.fabre1980` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `na23.quantum_defect.np3_2-delta0.fabre1980` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `na23.quantum_defect.np3_2-delta2.fabre1980` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `na23.quantum_defect.npspin-orbitremoved-delta0.fabre1980` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `na23.quantum_defect.npspin-orbitremoved-delta2.fabre1980` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `na23.quantum_defect.ns1_2-delta0.fabre1980` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `na23.quantum_defect.ns1_2-delta2.fabre1980` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `na23.reduced_e1.3s1_2-3p3_2.steck` (comparison omitted because multiple primary measurements are named).
- `na23.transition_frequency.21d-22p1_2.fabre1980` (comparison omitted because unresolved state label '21D' and Ritz omitted because unresolved state label '21D').
- `na23.transition_frequency.22d-23p1_2.fabre1980` (comparison omitted because unresolved state label '22D' and Ritz omitted because unresolved state label '22D').
- `na23.transition_frequency.22d-23p3_2.fabre1980` (comparison omitted because unresolved state label '22D' and Ritz omitted because unresolved state label '22D').
- `na23.transition_frequency.24d-25p1_2.fabre1980` (comparison omitted because unresolved state label '24D' and Ritz omitted because unresolved state label '24D').
- `na23.transition_frequency.24d-25p3_2.fabre1980` (comparison omitted because unresolved state label '24D' and Ritz omitted because unresolved state label '24D').
- `na23.transition_frequency.24s1_2-24p1_2.fabre1980` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `na23.transition_frequency.24s1_2-24p3_2.fabre1980` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `na23.transition_frequency.25s1_2-25p1_2.fabre1980` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `na23.transition_frequency.25s1_2-25p3_2.fabre1980` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `na23.transition_frequency.26d-27p1_2.fabre1980` (comparison omitted because unresolved state label '26D' and Ritz omitted because unresolved state label '26D').
- `na23.transition_frequency.26d-27p3_2.fabre1980` (comparison omitted because unresolved state label '26D' and Ritz omitted because unresolved state label '26D').
- `na23.transition_frequency.27d-28p1_2.fabre1980` (comparison omitted because unresolved state label '27D' and Ritz omitted because unresolved state label '27D').
- `na23.transition_frequency.27d-28p3_2.fabre1980` (comparison omitted because unresolved state label '27D' and Ritz omitted because unresolved state label '27D').
- `na23.transition_frequency.28d-28f.fabre1980` (comparison omitted because unresolved state label '28D' and Ritz omitted because unresolved state label '28D').
- `na23.transition_frequency.29d-29f.fabre1980` (comparison omitted because unresolved state label '29D' and Ritz omitted because unresolved state label '29D').
- `na23.transition_frequency.32s1_2-32p1_2.fabre1980` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `na23.transition_frequency.32s1_2-32p3_2.fabre1980` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `na23.transition_frequency.32s1_2-33s1_2.fabre1980` (Ritz omitted because interval at an applied field).
- `na23.transition_frequency.33s1_2-33p1_2.fabre1980` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `na23.transition_frequency.33s1_2-33p3_2.fabre1980` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `na23.transition_frequency.33s1_2-34s1_2.fabre1980` (Ritz omitted because interval at an applied field).
- `na23.transition_frequency.34s1_2-34p1_2.fabre1980` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `na23.transition_frequency.34s1_2-34p3_2.fabre1980` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `na23.transition_frequency.34s1_2-35p1_2.fabre1980` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `na23.transition_frequency.34s1_2-35p3_2.fabre1980` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `na23.transition_frequency.34s1_2-35s1_2.fabre1980` (Ritz omitted because interval at an applied field).
- `na23.transition_frequency.35s1_2-36p1_2.fabre1980` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `na23.transition_frequency.35s1_2-36p3_2.fabre1980` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `na23.transition_frequency.36s1_2-36p1_2.fabre1980` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `na23.transition_frequency.36s1_2-36p3_2.fabre1980` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `na23.transition_frequency.36s1_2-37s1_2.fabre1980` (Ritz omitted because interval at an applied field).
- `na23.transition_frequency.39s1_2-40s1_2.fabre1980` (Ritz omitted because interval at an applied field).
- `na23.transition_frequency.40s1_2-41s1_2.fabre1980` (Ritz omitted because interval at an applied field).

### Rb

- `rb.g_factor.5p3_2.steck-gj` (comparison omitted because isotope unspecified or composite).
- `rb.g_factor.5s1_2.steck-gj` (comparison omitted because isotope unspecified or composite).
- `rb.ionization_energy.5s1_2f1.stoicheff1979` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `rb.isotope_shift.5s1_2-5p1_2.banerjee2002` (comparison omitted because isotope unspecified or composite).
- `rb.isotope_shift.5s1_2-5p1_2.rupasinghe2022` (comparison omitted because isotope unspecified or composite).
- `rb.isotope_shift.5s1_2-5p3_2.banerjee2002` (comparison omitted because isotope unspecified or composite).
- `rb.isotope_shift.5s1_2-7s1_2.morzynski2013` (comparison omitted because isotope unspecified or composite).
- `rb.isotope_shift.7s1_2.barmes2013` (comparison omitted because isotope unspecified or composite).
- `rb.lifetime.10s1_2.safronova2011` (comparison omitted because isotope unspecified or composite).
- `rb.lifetime.30s1_2.nascimento2006` (comparison omitted because isotope unspecified or composite).
- `rb.lifetime.37p.tretyakov2009` (comparison omitted because isotope unspecified or composite).
- `rb.lifetime.38d5_2.nascimento2006` (comparison omitted because isotope unspecified or composite).
- `rb.lifetime.4d3_2.safronova2011` (comparison omitted because isotope unspecified or composite).
- `rb.lifetime.4d5_2.safronova2011` (comparison omitted because isotope unspecified or composite).
- `rb.lifetime.5d3_2.safronova2011-tai` (comparison omitted because isotope unspecified or composite).
- `rb.lifetime.5d5d3_2+5d5_2manifold.safronova2011-marek` (comparison omitted because isotope unspecified or composite).
- `rb.lifetime.5p1_2.gutterres2002` (comparison omitted because isotope unspecified or composite).
- `rb.lifetime.5p1_2.simsarian1998` (comparison omitted because isotope unspecified or composite).
- `rb.lifetime.5p1_2.steck` (comparison omitted because isotope unspecified or composite).
- `rb.lifetime.5p1_2.volz1996` (comparison omitted because isotope unspecified or composite).
- `rb.lifetime.5p3_2.boesten1997` (comparison omitted because isotope unspecified or composite).
- `rb.lifetime.5p3_2.gomez2005-avg` (comparison omitted because isotope unspecified or composite).
- `rb.lifetime.5p3_2.gutterres2002` (comparison omitted because isotope unspecified or composite).
- `rb.lifetime.5p3_2.simsarian1998` (comparison omitted because isotope unspecified or composite).
- `rb.lifetime.5p3_2.steck` (comparison omitted because isotope unspecified or composite).
- `rb.lifetime.5p3_2.volz1996` (comparison omitted because isotope unspecified or composite).
- `rb.lifetime.6d3_2.safronova2011` (comparison omitted because isotope unspecified or composite).
- `rb.lifetime.6d3_2.vws1992` (comparison omitted because isotope unspecified or composite).
- `rb.lifetime.6d5_2.safronova2011` (comparison omitted because isotope unspecified or composite).
- `rb.lifetime.6p1_2.safronova2011` (comparison omitted because isotope unspecified or composite).
- `rb.lifetime.6p3_2.safronova2011` (comparison omitted because isotope unspecified or composite).
- `rb.lifetime.6s.gomez2005` (comparison omitted because isotope unspecified or composite).
- `rb.lifetime.6s.gomez2005-cell` (comparison omitted because isotope unspecified or composite).
- `rb.lifetime.6s.gomez2005-mot` (comparison omitted because isotope unspecified or composite).
- `rb.lifetime.7d3_2.safronova2011` (comparison omitted because isotope unspecified or composite).
- `rb.lifetime.7d5_2.safronova2011` (comparison omitted because isotope unspecified or composite).
- `rb.lifetime.7p1_2.safronova2011` (comparison omitted because isotope unspecified or composite).
- `rb.lifetime.7p3_2.safronova2011` (comparison omitted because isotope unspecified or composite).
- `rb.lifetime.8d3_2.safronova2011` (comparison omitted because isotope unspecified or composite).
- `rb.lifetime.8d3_2.safronova2011-vws` (comparison omitted because isotope unspecified or composite).
- `rb.lifetime.8d5_2.safronova2011` (comparison omitted because isotope unspecified or composite).
- `rb.lifetime.8p3_2.safronova2011` (comparison omitted because isotope unspecified or composite).
- `rb.lifetime.8s1_2.safronova2011` (comparison omitted because isotope unspecified or composite).
- `rb.lifetime.9p3_2.safronova2011` (comparison omitted because isotope unspecified or composite).
- `rb.lifetime.9s1_2.safronova2011` (comparison omitted because isotope unspecified or composite).
- `rb.other-hyperfine_anomaly.6s1_2.perezgalvan2008` (comparison omitted because isotope unspecified or composite).
- `rb.other-matrix_element_ratio.5p3_2-5d3_2-5p1_2-5d3_2.bayram2000` (comparison omitted because isotope unspecified or composite).
- `rb.other-matrix_element_ratio.5s1_2-5p3_2-5s1_2-5p1_2.leonard2015-expavg` (comparison omitted because isotope unspecified or composite).
- `rb.other-polarizability_ratio.cs6s-rb5s.gregoire2015-csrb` (comparison omitted because isotope unspecified or composite).
- `rb.other-polarizability_ratio.rb-k.holmgren2010-rbk` (comparison omitted because isotope unspecified or composite).
- `rb.other-polarizability_ratio.rb-na.holmgren2010-rbna` (comparison omitted because isotope unspecified or composite).
- `rb.other-polarizability_ratio.rb5s-k4s.gregoire2015-rbk` (comparison omitted because isotope unspecified or composite).
- `rb.other.fs_splitting.17g.berl2020` (comparison omitted because isotope unspecified or composite).
- `rb.polarizability.10s1_2.walls2001` (comparison omitted because isotope unspecified or composite).
- `rb.polarizability.5p1_2.gregoire2015` (comparison omitted because isotope unspecified or composite).
- `rb.polarizability.5p3_2.steck-tensor` (comparison omitted because isotope unspecified or composite).
- `rb.polarizability.5s.bonin1993` (comparison omitted because isotope unspecified or composite).
- `rb.polarizability.5s1_2.hallzorn1974` (comparison omitted because isotope unspecified or composite).
- `rb.polarizability.5s1_2.molof1974` (comparison omitted because isotope unspecified or composite).
- `rb.polarizability.5s1_2.steck` (comparison omitted because isotope unspecified or composite).
- `rb.polarizability.5s2s1_2.gregoire2015` (comparison omitted because isotope unspecified or composite).
- `rb.polarizability.5s2s1_2.gregoire2015-au` (comparison omitted because isotope unspecified or composite).
- `rb.polarizability.5s2s1_2.holmgren2010-quoted` (comparison omitted because isotope unspecified or composite).
- `rb.polarizability.9s1_2.walls2001` (comparison omitted because isotope unspecified or composite).
- `rb.polarizability.groundstate.holmgren2010` (comparison omitted because isotope unspecified or composite).
- `rb.polarizability.groundstate.holmgren2010-rec` (comparison omitted because isotope unspecified or composite).
- `rb.reduced_e1.5s1_2-5p1_2.leonard2015-expavg` (comparison omitted because isotope unspecified or composite).
- `rb.reduced_e1.5s1_2-5p3_2.leonard2015-expavg` (comparison omitted because isotope unspecified or composite).
- `rb.stark_polarizability.10s1_2.alpha0.fredriksson1977` (comparison omitted because isotope unspecified or composite).
- `rb.stark_polarizability.10s1_2.alpha0.walls2001` (comparison omitted because isotope unspecified or composite).
- `rb.stark_polarizability.5s1_2-5p1_2.steck` (comparison omitted because isotope unspecified or composite).
- `rb.stark_polarizability.5s1_2-5p3_2.steck-scalar` (comparison omitted because isotope unspecified or composite).
- `rb.stark_polarizability.8d3_2.alpha0.fredriksson1977` (comparison omitted because isotope unspecified or composite).
- `rb.stark_polarizability.8d3_2.alpha0.walls2001` (comparison omitted because isotope unspecified or composite).
- `rb.stark_polarizability.8d3_2.alpha2.fredriksson1977` (comparison omitted because isotope unspecified or composite).
- `rb.stark_polarizability.8d3_2.alpha2.walls2001` (comparison omitted because isotope unspecified or composite).
- `rb.stark_polarizability.8d5_2.alpha0.walls2001` (comparison omitted because isotope unspecified or composite).
- `rb.stark_polarizability.8d5_2.alpha2.fredriksson1977` (comparison omitted because isotope unspecified or composite).
- `rb.stark_polarizability.8d5_2.alpha2.walls2001` (comparison omitted because isotope unspecified or composite).
- `rb.stark_polarizability.9s1_2.alpha0.fredriksson1977` (comparison omitted because isotope unspecified or composite).
- `rb.stark_polarizability.9s1_2.alpha0.walls2001` (comparison omitted because isotope unspecified or composite).
- `rb.transition_frequency.17f5_2-17g7_2.berl2020` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `rb.transition_frequency.17f5_2-17h9_2.berl2020` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `rb.transition_frequency.17f5_2-17i11_2.berl2020` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `rb.transition_frequency.18f5_2-18g7_2.berl2020` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `rb.transition_frequency.18f5_2-18h9_2.berl2020` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `rb.transition_frequency.18f5_2-18i11_2.berl2020` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `rb.transition_frequency.19f5_2-19g7_2.berl2020` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `rb.transition_frequency.19f5_2-19h9_2.berl2020` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `rb.transition_frequency.19f5_2-19i11_2.berl2020` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `rb85.c6.70s1_2.thaicharoen2015` (comparison omitted because unresolved state label '70S1/2 + 70S1/2').
- `rb85.forster_defect.41d5_2x2-43p3_2+39f7_2.gomes2024` (comparison omitted because unresolved state label '41D5/2 + 41D5/2').
- `rb85.forster_defect.42d5_2x2-44p3_2+40f7_2.gomes2024` (comparison omitted because unresolved state label '42D5/2 + 42D5/2').
- `rb85.forster_defect.43d5_2x2-45p3_2+41f7_2.gomes2024` (comparison omitted because unresolved state label '43D5/2 + 43D5/2').
- `rb85.forster_defect.44d5_2x2-46p3_2+42f7_2.gomes2024` (comparison omitted because unresolved state label '44D5/2 + 44D5/2').
- `rb85.forster_defect.45d5_2x2-47p3_2+43f7_2.gomes2024` (comparison omitted because unresolved state label '45D5/2 + 45D5/2').
- `rb85.forster_defect.46d5_2x2-48p3_2+44f7_2.gomes2024` (comparison omitted because unresolved state label '46D5/2 + 46D5/2').
- `rb85.g_factor.nucleus.steck-gi` (comparison omitted because unresolved state label 'nucleus').
- `rb85.hyperfine_constant.10s1_2.allegrini-wa-a` (comparison omitted because compiled result has no independent primary measurement).
- `rb85.hyperfine_constant.11s1_2.allegrini-wa-a` (comparison omitted because compiled result has no independent primary measurement).
- `rb85.hyperfine_constant.4d5_2.allegrini-wa-a` (comparison omitted because compiled result has no independent primary measurement).
- `rb85.hyperfine_constant.4d5_2.allegrini-wa-b` (comparison omitted because compiled result has no independent primary measurement).
- `rb85.hyperfine_constant.5p1_2.allegrini-wa-a` (comparison omitted because compiled result has no independent primary measurement).
- `rb85.hyperfine_constant.5p1_2.steck` (comparison omitted because multiple primary measurements are named).
- `rb85.hyperfine_constant.5p3_2.allegrini-wa-a` (comparison omitted because compiled result has no independent primary measurement).
- `rb85.hyperfine_constant.5p3_2.allegrini-wa-b` (comparison omitted because compiled result has no independent primary measurement).
- `rb85.hyperfine_constant.5p3_2.steck-a` (comparison omitted because multiple primary measurements are named).
- `rb85.hyperfine_constant.5p3_2.steck-b` (comparison omitted because multiple primary measurements are named).
- `rb85.hyperfine_constant.6d3_2.allegrini-wa-a` (comparison omitted because compiled result has no independent primary measurement).
- `rb85.hyperfine_constant.6p1_2.allegrini-wa-a` (comparison omitted because compiled result has no independent primary measurement).
- `rb85.hyperfine_constant.6p3_2.allegrini-wa-a` (comparison omitted because compiled result has no independent primary measurement).
- `rb85.hyperfine_constant.6p3_2.allegrini-wa-b` (comparison omitted because compiled result has no independent primary measurement).
- `rb85.hyperfine_constant.6s1_2.allegrini-wa-a` (comparison omitted because compiled result has no independent primary measurement).
- `rb85.hyperfine_constant.7d3_2.allegrini-wa-a` (comparison omitted because compiled result has no independent primary measurement).
- `rb85.hyperfine_constant.7s1_2.allegrini-wa-a` (comparison omitted because compiled result has no independent primary measurement).
- `rb85.hyperfine_constant.8d3_2.allegrini-wa-a` (comparison omitted because compiled result has no independent primary measurement).
- `rb85.hyperfine_constant.8s1_2.allegrini-wa-a` (comparison omitted because compiled result has no independent primary measurement).
- `rb85.hyperfine_constant.9s1_2.allegrini-wa-a` (comparison omitted because compiled result has no independent primary measurement).
- `rb85.hyperfine_splitting.5p1_2f2-f3.datar2017` (comparison omitted because unresolved state label '5P1/2 F=2 -').
- `rb85.hyperfine_splitting.6p1_2f2-f3.glaser2019` (comparison omitted because unresolved state label '6P1/2 F=2 -').
- `rb85.hyperfine_splitting.6p3_2f1-f2.glaser2019` (comparison omitted because unresolved state label '6P3/2 F=1 -').
- `rb85.hyperfine_splitting.6p3_2f2-f3.glaser2019` (comparison omitted because unresolved state label '6P3/2 F=2 -').
- `rb85.hyperfine_splitting.6p3_2f3-f4.glaser2019` (comparison omitted because unresolved state label '6P3/2 F=3 -').
- `rb85.ionization_energy.5s1_2.johnson2010.m1` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `rb85.ionization_energy.5s1_2.johnson2010.m3` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `rb85.ionization_energy.5s1_2.steck` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `rb85.lifetime.6pmanifold.gomez2004` (comparison omitted because unresolved state label '6p manifold').
- `rb85.other-fine_structure_interval.5p1_2-5p3_2.banerjee2002` (comparison omitted because hyperfine centroid or component unspecified).
- `rb85.other.hfs_scaling.np1_2.cardman2022` (comparison omitted because unresolved state label 'nP1/2').
- `rb85.other.hfs_scaling.ns1_2.li2003` (comparison omitted because unresolved state label 'nS1/2').
- `rb85.other.hfs_scaling.ns1_2.ramos2019` (comparison omitted because unresolved state label 'nS1/2').
- `rb85.quantum_defect.27g.lee2016` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `rb85.quantum_defect.28g.lee2016` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `rb85.quantum_defect.28h.lee2016` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `rb85.quantum_defect.29g.lee2016` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `rb85.quantum_defect.29h.lee2016` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `rb85.quantum_defect.30g.lee2016` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `rb85.quantum_defect.30h.lee2016` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `rb85.quantum_defect.nd3_2.delta0.li2003` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `rb85.quantum_defect.nd3_2.delta2.li2003` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `rb85.quantum_defect.nd5_2.delta0.li2003` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `rb85.quantum_defect.nd5_2.delta2.li2003` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `rb85.quantum_defect.nf.delta0.han2006` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `rb85.quantum_defect.nf.delta2.han2006` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `rb85.quantum_defect.nf7_2.a.m2.johnson2010` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `rb85.quantum_defect.nf7_2.a.m3.johnson2010` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `rb85.quantum_defect.nf7_2.b.m2.johnson2010` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `rb85.quantum_defect.nf7_2.delta0.m1.johnson2010` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `rb85.quantum_defect.nf7_2.delta0.m3.johnson2010` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `rb85.quantum_defect.nf7_2.delta2.m1.johnson2010` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `rb85.quantum_defect.nf7_2.delta4.m1.johnson2010` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `rb85.quantum_defect.ng.delta0.lee2016` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `rb85.quantum_defect.ng.delta0.moore2020.final` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `rb85.quantum_defect.ng.delta0.moore2020.ma` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `rb85.quantum_defect.ng.delta0.moore2020.mb` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `rb85.quantum_defect.ng.delta1.lee2016` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `rb85.quantum_defect.ng.delta2.moore2020.final` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `rb85.quantum_defect.ng.delta2.moore2020.ma` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `rb85.quantum_defect.ng.delta2.moore2020.mb` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `rb85.quantum_defect.ng.han2006` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `rb85.quantum_defect.np1_2.delta0.li2003` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `rb85.quantum_defect.np1_2.delta2.li2003` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `rb85.quantum_defect.ns1_2.delta0.li2003` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `rb85.quantum_defect.ns1_2.delta2.li2003` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `rb85.transition_frequency.28d5_2-27g.lee2016` (comparison omitted because unresolved state label '27g' and Ritz omitted because unresolved state label '27g').
- `rb85.transition_frequency.29d5_2-28g.lee2016` (comparison omitted because unresolved state label '28g' and Ritz omitted because unresolved state label '28g').
- `rb85.transition_frequency.29d5_2-28h.lee2016` (comparison omitted because unresolved state label '28h' and Ritz omitted because unresolved state label '28h').
- `rb85.transition_frequency.30d5_2-29g.lee2016` (comparison omitted because unresolved state label '29g' and Ritz omitted because unresolved state label '29g').
- `rb85.transition_frequency.30d5_2-29h.lee2016` (comparison omitted because unresolved state label '29h' and Ritz omitted because unresolved state label '29h').
- `rb85.transition_frequency.31d5_2-30g.lee2016` (comparison omitted because unresolved state label '30g' and Ritz omitted because unresolved state label '30g').
- `rb85.transition_frequency.31d5_2-30h.lee2016` (comparison omitted because unresolved state label '30h' and Ritz omitted because unresolved state label '30h').
- `rb85.transition_frequency.38g-40g.moore2020` (comparison omitted because unresolved state label '38g' and Ritz omitted because unresolved state label '38g').
- `rb85.transition_frequency.39f7_2-41d5_2.gomes2024` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `rb85.transition_frequency.39g-41g.moore2020` (comparison omitted because unresolved state label '39g' and Ritz omitted because unresolved state label '39g').
- `rb85.transition_frequency.40f7_2-42d5_2.gomes2024` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `rb85.transition_frequency.40g-42g.moore2020` (comparison omitted because unresolved state label '40g' and Ritz omitted because unresolved state label '40g').
- `rb85.transition_frequency.41d5_2-43p3_2.gomes2024` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `rb85.transition_frequency.41f7_2-43d5_2.gomes2024` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `rb85.transition_frequency.41g-43g.moore2020` (comparison omitted because unresolved state label '41g' and Ritz omitted because unresolved state label '41g').
- `rb85.transition_frequency.42d5_2-44p3_2.gomes2024` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `rb85.transition_frequency.42f7_2-44d5_2.gomes2024` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `rb85.transition_frequency.43d5_2-45p3_2.gomes2024` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `rb85.transition_frequency.43f7_2-45d5_2.gomes2024` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `rb85.transition_frequency.44d5_2-46p3_2.gomes2024` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `rb85.transition_frequency.44f7_2-46d5_2.gomes2024` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `rb85.transition_frequency.45d5_2-47p3_2.gomes2024` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `rb85.transition_frequency.46d5_2-48p3_2.gomes2024` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `rb85.transition_frequency.5s1_2-100f7_2.johnson2010` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `rb85.transition_frequency.5s1_2-33f7_2.johnson2010` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `rb85.transition_frequency.5s1_2-35f7_2.johnson2010` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `rb85.transition_frequency.5s1_2-37f7_2.johnson2010` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `rb85.transition_frequency.5s1_2-40f7_2.johnson2010` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `rb85.transition_frequency.5s1_2-43f7_2.johnson2010` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `rb85.transition_frequency.5s1_2-46f7_2.johnson2010` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `rb85.transition_frequency.5s1_2-50f7_2.johnson2010` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `rb85.transition_frequency.5s1_2-55f7_2.johnson2010` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `rb85.transition_frequency.5s1_2-5p1_2.steck` (comparison omitted because multiple primary measurements are named).
- `rb85.transition_frequency.5s1_2-5p3_2.steck` (comparison omitted because multiple primary measurements are named).
- `rb85.transition_frequency.5s1_2-60f7_2.johnson2010` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `rb85.transition_frequency.5s1_2-65f7_2.johnson2010` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `rb85.transition_frequency.5s1_2-70f7_2.johnson2010` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `rb85.transition_frequency.5s1_2-7s1_2f2-2.barmes2013` (comparison omitted because unresolved state label '7S1/2 F=2-2' and Ritz omitted because unresolved state label '7S1/2 F=2-2').
- `rb85.transition_frequency.5s1_2-7s1_2f2-f2.morzynski2013` (comparison omitted because unresolved state label '7S1/2 F=2-' and Ritz omitted because partial photon frequency).
- `rb85.transition_frequency.5s1_2-7s1_2f3-3.barmes2013` (comparison omitted because unresolved state label '7S1/2 F=3-3' and Ritz omitted because unresolved state label '7S1/2 F=3-3').
- `rb85.transition_frequency.5s1_2-7s1_2f3-f3.morzynski2013` (comparison omitted because unresolved state label '7S1/2 F=3-' and Ritz omitted because partial photon frequency).
- `rb85.transition_frequency.5s1_2-80f7_2.johnson2010` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `rb85.transition_frequency.5s1_2-90f7_2.johnson2010` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `rb85.transition_frequency.5s1_2f2-6p1_2f2.glaser2019` (Ritz omitted because resolved hyperfine or magnetic component).
- `rb85.transition_frequency.5s1_2f2-6p1_2f3.glaser2019` (Ritz omitted because resolved hyperfine or magnetic component).
- `rb85.transition_frequency.5s1_2f2-6p3_2f1.glaser2019` (Ritz omitted because resolved hyperfine or magnetic component).
- `rb85.transition_frequency.5s1_2f2-6p3_2f2.glaser2019` (Ritz omitted because resolved hyperfine or magnetic component).
- `rb85.transition_frequency.5s1_2f2-6p3_2f3.glaser2019` (Ritz omitted because resolved hyperfine or magnetic component).
- `rb85.transition_frequency.5s1_2f3-5p1_2f3.banerjee2002` (Ritz omitted because resolved hyperfine or magnetic component).
- `rb85.transition_frequency.5s1_2f3-6p1_2f2.glaser2019` (Ritz omitted because resolved hyperfine or magnetic component).
- `rb85.transition_frequency.5s1_2f3-6p1_2f3.glaser2019` (Ritz omitted because resolved hyperfine or magnetic component).
- `rb85.transition_frequency.5s1_2f3-6p3_2f2.glaser2019` (Ritz omitted because resolved hyperfine or magnetic component).
- `rb85.transition_frequency.5s1_2f3-6p3_2f3.glaser2019` (Ritz omitted because resolved hyperfine or magnetic component).
- `rb85.transition_frequency.5s1_2f3-6p3_2f4.glaser2019` (Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.c3.59d3_2x2-61p1_2+57f5_2.ravets2014.oscillation` (comparison omitted because unresolved state label '59D3/2 mJ=3/2 + 59D3/2').
- `rb87.c3.59d3_2x2-61p1_2+57f5_2.ravets2014.spectroscopy` (comparison omitted because unresolved state label '59D3/2 mJ=3/2 + 59D3/2').
- `rb87.c3.62d3_2-63p1_2.barredo2015` (comparison omitted because unresolved state label '62D3/2 mJ=3/2 + 63P1/2').
- `rb87.c6.53d3_2mj3_2.beguin2013` (comparison omitted because unresolved state label '53D3/2 mj=3/2 + 53D3/2 mj=3/2').
- `rb87.c6.62d3_2mj3_2.beguin2013` (comparison omitted because unresolved state label '62D3/2 mj=3/2 + 62D3/2 mj=3/2').
- `rb87.c6.82d3_2mj3_2.beguin2013` (comparison omitted because unresolved state label '82D3/2 mj=3/2 + 82D3/2 mj=3/2').
- `rb87.g_factor.nucleus.steck-gi` (comparison omitted because unresolved state label 'nucleus').
- `rb87.hyperfine_constant.4d5_2.allegrini-leemoonsuh07-a` (comparison omitted because multiple primary measurements are named).
- `rb87.hyperfine_constant.4d5_2.allegrini-leemoonsuh07-b` (comparison omitted because multiple primary measurements are named).
- `rb87.hyperfine_constant.4d5_2.allegrini-wa-a` (comparison omitted because compiled result has no independent primary measurement).
- `rb87.hyperfine_constant.4d5_2.allegrini-wa-b` (comparison omitted because compiled result has no independent primary measurement).
- `rb87.hyperfine_constant.5p1_2.allegrini-wa-a` (comparison omitted because compiled result has no independent primary measurement).
- `rb87.hyperfine_constant.5p1_2.steck` (comparison omitted because multiple primary measurements are named).
- `rb87.hyperfine_constant.5p3_2.allegrini-wa-a` (comparison omitted because compiled result has no independent primary measurement).
- `rb87.hyperfine_constant.5p3_2.allegrini-wa-b` (comparison omitted because compiled result has no independent primary measurement).
- `rb87.hyperfine_constant.5s1_2.allegrini-wa-a` (comparison omitted because compiled result has no independent primary measurement).
- `rb87.hyperfine_constant.6p1_2.allegrini-wa-a` (comparison omitted because compiled result has no independent primary measurement).
- `rb87.hyperfine_constant.6p3_2.allegrini-wa-a` (comparison omitted because compiled result has no independent primary measurement).
- `rb87.hyperfine_constant.6p3_2.allegrini-wa-b` (comparison omitted because compiled result has no independent primary measurement).
- `rb87.hyperfine_constant.6s1_2.allegrini-wa-a` (comparison omitted because compiled result has no independent primary measurement).
- `rb87.hyperfine_constant.7d5_2.allegrini-wa-a` (comparison omitted because compiled result has no independent primary measurement).
- `rb87.hyperfine_constant.7s1_2.allegrini-wa-a` (comparison omitted because compiled result has no independent primary measurement).
- `rb87.hyperfine_constant.8d5_2.allegrini-wa-a` (comparison omitted because compiled result has no independent primary measurement).
- `rb87.hyperfine_constant.8s1_2.allegrini-wa-a` (comparison omitted because compiled result has no independent primary measurement).
- `rb87.hyperfine_splitting.5p1_2f2-f1.banerjee2004` (comparison omitted because unresolved state label '5P1/2 F=2 -').
- `rb87.hyperfine_splitting.5p1_2f2-f1.barwood1991` (comparison omitted because unresolved state label '5P1/2 F=2 -').
- `rb87.hyperfine_splitting.5p1_2f2-f1.neuzner2015` (comparison omitted because unresolved state label '5P1/2 F=2 -').
- `rb87.hyperfine_splitting.6p1_2f1-f2.glaser2019` (comparison omitted because unresolved state label '6P1/2 F=1 -').
- `rb87.hyperfine_splitting.6p3_2f0-f1.glaser2019` (comparison omitted because unresolved state label '6P3/2 F=0 -').
- `rb87.hyperfine_splitting.6p3_2f1-f2.glaser2019` (comparison omitted because unresolved state label '6P3/2 F=1 -').
- `rb87.hyperfine_splitting.6p3_2f2-f3.glaser2019` (comparison omitted because unresolved state label '6P3/2 F=2 -').
- `rb87.ionization_energy.5p3_2f3.mack2011` (Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.ionization_energy.5p3_2f3.silpa2022` (Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.ionization_energy.5s1_2f1.mack2011-cm` (Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.ionization_energy.5s1_2f1.mack2011-thz` (Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.isotope_shift.5s1_2-5p1_2.steck` (comparison omitted because hyperfine centroid or component unspecified).
- `rb87.isotope_shift.5s1_2-5p3_2.steck` (comparison omitted because hyperfine centroid or component unspecified).
- `rb87.magic_wavelength.5s-18s.goldschmidt2015` (comparison omitted because unresolved state label '5s').
- `rb87.other-fine_structure_interval.5p1_2-5p3_2.banerjee2002` (comparison omitted because hyperfine centroid or component unspecified).
- `rb87.other-matrix_element_ratio.5s-6p3_2-5s-6p1_2.herold2012` (comparison omitted because unresolved state label '5s-6p3/2').
- `rb87.other-polarizability_ratio.5p3_2tensor-5s1_2-5p3_2.neuzner2015` (comparison omitted because unresolved state label '5P3/2 tensor').
- `rb87.other-polarizability_ratio.5s1_2-5p1_2-5s1_2-5p3_2.neuzner2015` (comparison omitted because unresolved state label '5S1/2-5P1/2').
- `rb87.other.dipolar_oscillation_frequency.59d3_2x2-61p1_2+57f5_2.theta0.ravets2015` (comparison omitted because unresolved state label '59D3/2 mJ=3/2 + 59D3/2').
- `rb87.other.exchange_coupling.60s1_2-60p3_2mj3_2.r14p9.emperauger2025` (comparison omitted because unresolved state label '60S1/2 mJ=1/2 + 60P3/2').
- `rb87.other.exchange_coupling_ramsey.60s1_2-60p3_2mj3_2.r14p9.emperauger2025` (comparison omitted because unresolved state label '60S1/2 mJ=1/2 + 60P3/2').
- `rb87.other.forster_field.59d3_2x2-61p1_2+57f5_2.ravets2014` (comparison omitted because unresolved state label '59D3/2 mJ=3/2 + 59D3/2').
- `rb87.other.hfs_scaling.ns1_2.tauschinsky2013` (comparison omitted because unresolved state label 'nS1/2').
- `rb87.other.population_decay_time.52c.cantatmoltrecht2020` (comparison omitted because unresolved state label '52C').
- `rb87.quantum_defect.nd3_2.delta0.mack2011` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `rb87.quantum_defect.nd3_2.delta0.silpa2022` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `rb87.quantum_defect.nd3_2.delta2.mack2011` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `rb87.quantum_defect.nd3_2.delta2.silpa2022` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `rb87.quantum_defect.nd5_2.delta0.mack2011` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `rb87.quantum_defect.nd5_2.delta0.silpa2022` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `rb87.quantum_defect.nd5_2.delta2.mack2011` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `rb87.quantum_defect.nd5_2.delta2.silpa2022` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `rb87.quantum_defect.ns1_2.delta0.mack2011` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `rb87.quantum_defect.ns1_2.delta0.silpa2022` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `rb87.quantum_defect.ns1_2.delta2.mack2011` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `rb87.quantum_defect.ns1_2.delta2.silpa2022` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `rb87.quantum_defect.ns1_2f2.delta0_nohfs.mack2011` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `rb87.stark_polarizability.20s1_2.tauschinsky2013` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `rb87.transition_frequency.5p3_2f3-100d3_2.silpa2022` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5p3_2f3-100d5_2.silpa2022` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5p3_2f3-100s.silpa2022` (comparison omitted because unresolved state label '100S' and Ritz omitted because unresolved state label '100S').
- `rb87.transition_frequency.5p3_2f3-110d3_2.silpa2022` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5p3_2f3-110d5_2.silpa2022` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5p3_2f3-110s.silpa2022` (comparison omitted because unresolved state label '110S' and Ritz omitted because unresolved state label '110S').
- `rb87.transition_frequency.5p3_2f3-120d3_2.silpa2022` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5p3_2f3-120d5_2.silpa2022` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5p3_2f3-120s.silpa2022` (comparison omitted because unresolved state label '120S' and Ritz omitted because unresolved state label '120S').
- `rb87.transition_frequency.5p3_2f3-124s.silpa2022` (comparison omitted because unresolved state label '124S' and Ritz omitted because unresolved state label '124S').
- `rb87.transition_frequency.5p3_2f3-19d3_2.mack2011` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5p3_2f3-19d5_2.mack2011` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5p3_2f3-19s1_2f2.mack2011` (Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5p3_2f3-20d3_2.mack2011` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5p3_2f3-20d5_2.mack2011` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5p3_2f3-20s1_2f2.mack2011` (Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5p3_2f3-22d3_2.mack2011` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5p3_2f3-22d5_2.mack2011` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5p3_2f3-22s1_2f2.mack2011` (Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5p3_2f3-25d3_2.mack2011` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5p3_2f3-25d5_2.mack2011` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5p3_2f3-25s1_2f2.mack2011` (Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5p3_2f3-28d3_2.mack2011` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5p3_2f3-28d5_2.mack2011` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5p3_2f3-28s1_2f2.mack2011` (Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5p3_2f3-30d3_2.mack2011` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5p3_2f3-30d5_2.mack2011` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5p3_2f3-30s1_2f2.mack2011` (Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5p3_2f3-33d3_2.mack2011` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5p3_2f3-33d5_2.mack2011` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5p3_2f3-33s1_2f2.mack2011` (Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5p3_2f3-35d3_2.mack2011` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5p3_2f3-35d5_2.mack2011` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5p3_2f3-36s1_2f2.mack2011` (Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5p3_2f3-38d3_2.mack2011` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5p3_2f3-38d5_2.mack2011` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5p3_2f3-40s1_2f2.mack2011` (Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5p3_2f3-41d3_2.mack2011` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5p3_2f3-41d5_2.mack2011` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5p3_2f3-44d3_2.mack2011` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5p3_2f3-44d5_2.mack2011` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5p3_2f3-44s1_2f2.mack2011` (Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5p3_2f3-45d3_2.silpa2022` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5p3_2f3-45d5_2.silpa2022` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5p3_2f3-45s.silpa2022` (comparison omitted because unresolved state label '45S' and Ritz omitted because unresolved state label '45S').
- `rb87.transition_frequency.5p3_2f3-46d5_2.mack2011` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5p3_2f3-47d3_2.mack2011` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5p3_2f3-48s1_2f2.mack2011` (Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5p3_2f3-50d3_2.silpa2022` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5p3_2f3-50d5_2.silpa2022` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5p3_2f3-50s.silpa2022` (comparison omitted because unresolved state label '50S' and Ritz omitted because unresolved state label '50S').
- `rb87.transition_frequency.5p3_2f3-51d3_2.mack2011` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5p3_2f3-51d5_2.mack2011` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5p3_2f3-52s1_2f2.mack2011` (Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5p3_2f3-54d3_2.mack2011` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5p3_2f3-54d5_2.mack2011` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5p3_2f3-55d3_2.silpa2022` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5p3_2f3-55d5_2.silpa2022` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5p3_2f3-55s.silpa2022` (comparison omitted because unresolved state label '55S' and Ritz omitted because unresolved state label '55S').
- `rb87.transition_frequency.5p3_2f3-56s1_2f2.mack2011` (Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5p3_2f3-57d3_2.mack2011` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5p3_2f3-57d5_2.mack2011` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5p3_2f3-60d3_2.silpa2022` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5p3_2f3-60d5_2.silpa2022` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5p3_2f3-60s.silpa2022` (comparison omitted because unresolved state label '60S' and Ritz omitted because unresolved state label '60S').
- `rb87.transition_frequency.5p3_2f3-60s1_2f2.mack2011` (Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5p3_2f3-65s.silpa2022` (comparison omitted because unresolved state label '65S' and Ritz omitted because unresolved state label '65S').
- `rb87.transition_frequency.5p3_2f3-65s1_2f2.mack2011` (Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5p3_2f3-70d3_2.silpa2022` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5p3_2f3-70d5_2.silpa2022` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5p3_2f3-70s.silpa2022` (comparison omitted because unresolved state label '70S' and Ritz omitted because unresolved state label '70S').
- `rb87.transition_frequency.5p3_2f3-80d3_2.silpa2022` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5p3_2f3-80d5_2.silpa2022` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5p3_2f3-80s.silpa2022` (comparison omitted because unresolved state label '80S' and Ritz omitted because unresolved state label '80S').
- `rb87.transition_frequency.5p3_2f3-90d3_2.silpa2022` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5p3_2f3-90d5_2.silpa2022` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5p3_2f3-90s.silpa2022` (comparison omitted because unresolved state label '90S' and Ritz omitted because unresolved state label '90S').
- `rb87.transition_frequency.5s1_2-5p1_2.steck` (comparison omitted because multiple primary measurements are named).
- `rb87.transition_frequency.5s1_2-7s1_2f1-1.barmes2013` (comparison omitted because unresolved state label '7S1/2 F=1-1' and Ritz omitted because unresolved state label '7S1/2 F=1-1').
- `rb87.transition_frequency.5s1_2-7s1_2f1-f1.morzynski2013` (comparison omitted because unresolved state label '7S1/2 F=1-' and Ritz omitted because partial photon frequency).
- `rb87.transition_frequency.5s1_2-7s1_2f2-2.barmes2013` (comparison omitted because unresolved state label '7S1/2 F=2-2' and Ritz omitted because unresolved state label '7S1/2 F=2-2').
- `rb87.transition_frequency.5s1_2-7s1_2f2-f2.morzynski2013` (comparison omitted because unresolved state label '7S1/2 F=2-' and Ritz omitted because partial photon frequency).
- `rb87.transition_frequency.5s1_2f1-6p1_2f1.glaser2019` (Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5s1_2f1-6p1_2f2.glaser2019` (Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5s1_2f1-6p3_2f0.glaser2019` (Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5s1_2f1-6p3_2f1.glaser2019` (Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5s1_2f1-6p3_2f2.glaser2019` (Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5s1_2f1-7s1_2f1.marian2005` (Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5s1_2f2-5p1_2f2.banerjee2002` (Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5s1_2f2-5p1_2f2.marian2005-1ph` (Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5s1_2f2-5p1_2f2.marian2005-2ph` (Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5s1_2f2-5p3_2f3.marian2005-1ph` (Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5s1_2f2-5p3_2f3.marian2005-2ph` (Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5s1_2f2-6p1_2f1.glaser2019` (Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5s1_2f2-6p1_2f2.glaser2019` (Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5s1_2f2-6p3_2f1.glaser2019` (Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5s1_2f2-6p3_2f2.glaser2019` (Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5s1_2f2-6p3_2f3.glaser2019` (Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.5s1_2f2-7s1_2f2.marian2005` (Ritz omitted because resolved hyperfine or magnetic component).
- `rb87.transition_frequency.6p3_2-18s.goldschmidt2015` (comparison omitted because unresolved state label '18s' and Ritz omitted because unresolved state label '18s').
- `rb87.tuneout_wavelength.5s1_2f1.lamporesi2010` (comparison omitted because wavelength crossing, optical convention or medium conditions unspecified).

### Sr+

- `sr+.branching_ratio.5p_2p1_2-ratio.gallagher1967` (comparison omitted because isotope unspecified or composite).
- `sr+.decay_rate.5p_2p3_2-4d_2d5_2.gallagher1967` (comparison omitted because isotope unspecified or composite).
- `sr+.decay_rate.5p_2p3_2-5s_2s1_2.gallagher1967` (comparison omitted because isotope unspecified or composite).
- `sr+.lifetime.4d_2d3_2.biemont2000_a` (comparison omitted because isotope unspecified or composite).
- `sr+.lifetime.4d_2d3_2.biemont2000_b` (comparison omitted because isotope unspecified or composite).
- `sr+.lifetime.4d_2d3_2.mannervik1999` (comparison omitted because isotope unspecified or composite).
- `sr+.lifetime.4d_2d3_2.mannervik1999_jiang` (comparison omitted because isotope unspecified or composite).
- `sr+.lifetime.4d_2d5_2.biemont2000` (comparison omitted because isotope unspecified or composite).
- `sr+.lifetime.4d_2d5_2.letchumanan2005` (comparison omitted because isotope unspecified or composite).
- `sr+.lifetime.4d_2d5_2.madej1990` (comparison omitted because isotope unspecified or composite).
- `sr+.lifetime.5p_2p1_2.kuske1978` (comparison omitted because isotope unspecified or composite).
- `sr+.lifetime.5p_2p1_2.pinnington1995` (comparison omitted because isotope unspecified or composite).
- `sr+.lifetime.5p_2p3_2.kuske1978` (comparison omitted because isotope unspecified or composite).
- `sr+.other.field_shift_ratio_d2_d1.palmes2026` (comparison omitted because isotope unspecified or composite).
- `sr84+.isotope_shift.5s_2s1_2-5p_2p1_2.prev_hughes_heilig` (comparison omitted because multiple primary measurements are named).
- `sr86+.isotope_shift.5s_2s1_2-4d_2d5_2.lybarger2011` (comparison omitted because isotope-shift reference or convention unspecified).
- `sr86+.other.d5_2_susceptibility_isotope_shift.manovitz2019` (comparison omitted because no verified labels for other:zeeman_susceptibility_isotope_shift).
- `sr86+.other.g_d5_2_relative_isotope_shift.manovitz2019` (comparison omitted because no verified labels for other:g_factor_relative_isotope_shift).
- `sr87+.isotope_shift.4d_2d3_2-5p_2p1_2.palmes2026` (comparison omitted because hyperfine centroid or component unspecified).
- `sr87+.isotope_shift.4d_2d3_2-5p_2p3_2.palmes2026` (comparison omitted because hyperfine centroid or component unspecified).
- `sr87+.isotope_shift.4d_2d5_2-5p_2p3_2.palmes2026` (comparison omitted because hyperfine centroid or component unspecified).
- `sr87+.isotope_shift.5s_2s1_2-4d_2d3_2.palmes2026` (comparison omitted because hyperfine centroid or component unspecified).
- `sr87+.isotope_shift.5s_2s1_2-4d_2d5_2.barwood2003` (comparison omitted because hyperfine centroid or component unspecified).
- `sr87+.isotope_shift.5s_2s1_2-4d_2d5_2.palmes2026` (comparison omitted because hyperfine centroid or component unspecified).
- `sr87+.isotope_shift.5s_2s1_2-5p_2p1_2.borghs1983` (comparison omitted because hyperfine centroid or component unspecified).
- `sr87+.isotope_shift.5s_2s1_2-5p_2p1_2.palmes2026` (comparison omitted because hyperfine centroid or component unspecified).
- `sr87+.isotope_shift.5s_2s1_2-5p_2p3_2.buchinger1990` (comparison omitted because hyperfine centroid or component unspecified).
- `sr87+.isotope_shift.5s_2s1_2-5p_2p3_2.palmes2026` (comparison omitted because hyperfine centroid or component unspecified).
- `sr87+.transition_frequency.4d_2d3_2-5p_2p1_2.palmes2026` (Ritz omitted because signed order of the two levels unspecified).
- `sr87+.transition_frequency.4d_2d3_2-5p_2p3_2.palmes2026` (Ritz omitted because signed order of the two levels unspecified).
- `sr87+.transition_frequency.5s_2s1_2-4d_2d3_2.palmes2026` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `sr87+.transition_frequency.5s_2s1_2-4d_2d5_2.palmes2026` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `sr88+.branching_ratio.5p_2p1_2-5s_2s1_2_ratio.zhang2016` (comparison omitted because ratio of branches, with denominator unspecified in the states).
- `sr88+.branching_ratio.5p_2p3_2-4d_2d5_2_ratio.zhang2016` (comparison omitted because branching fraction or ratio of branches unspecified).
- `sr88+.branching_ratio.5p_2p3_2-5s_2s1_2_ratio.zhang2016` (comparison omitted because ratio of branches, with denominator unspecified in the states).
- `sr88+.lifetime.5p_2p3_2.pinnington1995` (comparison omitted because isotope unspecified or composite).
- `sr88+.other.frequency_ratio_sr88_yb171e3.filzinger2026` (comparison omitted because unresolved state label '88Sr+ 2S1/2-2D5/2').
- `sr88+.other.frequency_ratio_sr88_yb171e3.steinel2023` (comparison omitted because unresolved state label '88Sr+ 2S1/2-2D5/2').
- `sr88+.other.quadrupole_moment_4d_2d5_2.barwood2004` (comparison omitted because no verified labels for other:quadrupole_moment).
- `sr88+.polarizability.5s_2s1_2-4d_2d5_2_diff_static.dube2014` (comparison omitted because scalar or tensor polarizability unspecified).

### Sr

- `sr+.hyperfine_splitting.sr+_5s1_2.odahara2026_quoted` (comparison omitted because isotope unspecified or composite).
- `sr+.isotope_shift.sr+_5s1_2-5p1_2_84-88.odahara2026_quoted` (comparison omitted because isotope unspecified or composite).
- `sr+.isotope_shift.sr+_5s1_2-5p1_2_86-88.odahara2026_quoted` (comparison omitted because isotope unspecified or composite).
- `sr.c6.x1sigmag_ground.stein2010_free` (comparison omitted because isotope unspecified or composite).
- `sr.decay_rate.5s2_1s0-4d5p_1p1.nist2010` (comparison omitted because isotope unspecified or composite).
- `sr.decay_rate.5s2_1s0-5s10p_1p1.nist2010` (comparison omitted because isotope unspecified or composite).
- `sr.decay_rate.5s2_1s0-5s11p_1p1.nist2010` (comparison omitted because isotope unspecified or composite).
- `sr.decay_rate.5s2_1s0-5s12p_1p1.nist2010` (comparison omitted because isotope unspecified or composite).
- `sr.decay_rate.5s2_1s0-5s13p_1p1.nist2010` (comparison omitted because isotope unspecified or composite).
- `sr.decay_rate.5s2_1s0-5s14p_1p1.nist2010` (comparison omitted because isotope unspecified or composite).
- `sr.decay_rate.5s2_1s0-5s15p_1p1.nist2010` (comparison omitted because isotope unspecified or composite).
- `sr.decay_rate.5s2_1s0-5s16p_1p1.nist2010` (comparison omitted because isotope unspecified or composite).
- `sr.decay_rate.5s2_1s0-5s17p_1p1.nist2010` (comparison omitted because isotope unspecified or composite).
- `sr.decay_rate.5s2_1s0-5s18p_1p1.nist2010` (comparison omitted because isotope unspecified or composite).
- `sr.decay_rate.5s2_1s0-5s19p_1p1.nist2010` (comparison omitted because isotope unspecified or composite).
- `sr.decay_rate.5s2_1s0-5s20p_1p1.nist2010` (comparison omitted because isotope unspecified or composite).
- `sr.decay_rate.5s2_1s0-5s6p_1p1.nist2010` (comparison omitted because isotope unspecified or composite).
- `sr.decay_rate.5s2_1s0-5s7p_1p1.nist2010` (comparison omitted because isotope unspecified or composite).
- `sr.decay_rate.5s2_1s0-5s8p_1p1.nist2010` (comparison omitted because isotope unspecified or composite).
- `sr.decay_rate.5s2_1s0-5s9p_1p1.nist2010` (comparison omitted because isotope unspecified or composite).
- `sr.decay_rate.5s4d_1d2-4d5p_1p1.nist2010` (comparison omitted because isotope unspecified or composite).
- `sr.decay_rate.5s4d_1d2-5s6p_1p1.nist2010` (comparison omitted because isotope unspecified or composite).
- `sr.decay_rate.5s4d_1d2-5s6p_3p1.nist2010` (comparison omitted because isotope unspecified or composite).
- `sr.decay_rate.5s4d_1d2-5s6p_3p2.nist2010` (comparison omitted because isotope unspecified or composite).
- `sr.decay_rate.5s4d_1d2-5s7p_1p1.nist2010` (comparison omitted because isotope unspecified or composite).
- `sr.decay_rate.5s4d_1d2-5s8p_1p1.nist2010` (comparison omitted because isotope unspecified or composite).
- `sr.decay_rate.5s4d_1d2-5s9p_1p1.nist2010` (comparison omitted because isotope unspecified or composite).
- `sr.decay_rate.5s4d_1d2_total.husain1988` (comparison omitted because isotope unspecified or composite).
- `sr.decay_rate.5s4d_3d1-5s4f_3f2.nist2010` (comparison omitted because isotope unspecified or composite).
- `sr.decay_rate.5s4d_3d1-5s6p_1p1.nist2010` (comparison omitted because isotope unspecified or composite).
- `sr.decay_rate.5s4d_3d1-5s6p_3p0.nist2010` (comparison omitted because isotope unspecified or composite).
- `sr.decay_rate.5s4d_3d1-5s6p_3p1.nist2010` (comparison omitted because isotope unspecified or composite).
- `sr.decay_rate.5s4d_3d2-5s4f_3f2.nist2010` (comparison omitted because isotope unspecified or composite).
- `sr.decay_rate.5s4d_3d2-5s4f_3f3.nist2010` (comparison omitted because isotope unspecified or composite).
- `sr.decay_rate.5s4d_3d2-5s6p_3p1.nist2010` (comparison omitted because isotope unspecified or composite).
- `sr.decay_rate.5s4d_3d2-5s6p_3p2.nist2010` (comparison omitted because isotope unspecified or composite).
- `sr.decay_rate.5s4d_3d3-5s4f_3f3.nist2010` (comparison omitted because isotope unspecified or composite).
- `sr.decay_rate.5s4d_3d3-5s4f_3f4.nist2010` (comparison omitted because isotope unspecified or composite).
- `sr.decay_rate.5s4d_3d3-5s6p_3p2.nist2010` (comparison omitted because isotope unspecified or composite).
- `sr.decay_rate.5s5p_3p0-4d2_3p1.nist2010` (comparison omitted because isotope unspecified or composite).
- `sr.decay_rate.5s5p_3p0-5p2_3p1.nist2010` (comparison omitted because isotope unspecified or composite).
- `sr.decay_rate.5s5p_3p0-5s5d_3d1.nist2010` (comparison omitted because isotope unspecified or composite).
- `sr.decay_rate.5s5p_3p0-5s6s_3s1.nist2010` (comparison omitted because isotope unspecified or composite).
- `sr.decay_rate.5s5p_3p0-5s7s_3s1.nist2010` (comparison omitted because isotope unspecified or composite).
- `sr.decay_rate.5s5p_3p1-5p2_3p1.nist2010` (comparison omitted because isotope unspecified or composite).
- `sr.decay_rate.5s5p_3p1-5p2_3p2.nist2010` (comparison omitted because isotope unspecified or composite).
- `sr.decay_rate.5s5p_3p1-5s5d_3d1.nist2010` (comparison omitted because isotope unspecified or composite).
- `sr.decay_rate.5s5p_3p1-5s5d_3d2.nist2010` (comparison omitted because isotope unspecified or composite).
- `sr.decay_rate.5s5p_3p1-5s6s_3s1.nist2010` (comparison omitted because isotope unspecified or composite).
- `sr.decay_rate.5s5p_3p1-5s7s_3s1.nist2010` (comparison omitted because isotope unspecified or composite).
- `sr.decay_rate.5s5p_3p2-5p2_3p2.nist2010` (comparison omitted because isotope unspecified or composite).
- `sr.decay_rate.5s5p_3p2-5s5d_3d1.nist2010` (comparison omitted because isotope unspecified or composite).
- `sr.decay_rate.5s5p_3p2-5s5d_3d2.nist2010` (comparison omitted because isotope unspecified or composite).
- `sr.decay_rate.5s5p_3p2-5s5d_3d3.nist2010` (comparison omitted because isotope unspecified or composite).
- `sr.decay_rate.5s5p_3p2-5s6s_3s1.nist2010` (comparison omitted because isotope unspecified or composite).
- `sr.decay_rate.5s5p_3p2-5s7s_3s1.nist2010` (comparison omitted because isotope unspecified or composite).
- `sr.isotope_shift.core_5s1_2-5p1_2_84-88.odahara2026` (comparison omitted because isotope unspecified or composite).
- `sr.isotope_shift.core_5s1_2-5p1_2_86-88.odahara2026` (comparison omitted because isotope unspecified or composite).
- `sr.level_energy.5s10f_1f3.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s10f_3f2.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s10f_3f3.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s10f_3f4.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s10p_1p1.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s10p_3p0.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s10p_3p1.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s10p_3p2.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s11f_1f3.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s11f_3f2.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s11f_3f3.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s11f_3f4.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s11p_1p1.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s11p_3p0.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s11p_3p1.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s11p_3p2.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s12f_1f3.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s12f_3f2.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s12f_3f3.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s12f_3f4.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s12p_1p1.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s12p_3p0.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s12p_3p1.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s12p_3p2.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s13f_1f3.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s13f_3f2.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s13f_3f3.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s13f_3f4.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s13p_1p1.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s13p_3p0.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s13p_3p1.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s13p_3p2.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s14f_1f3.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s14f_3f2.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s14f_3f3.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s14f_3f4.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s14p_1p1.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s14p_3p0.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s14p_3p1.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s14p_3p2.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s15f_1f3.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s15f_3f2.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s15f_3f3.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s15f_3f4.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s15p_1p1.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s15p_3p0.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s15p_3p1.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s15p_3p2.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s16f_1f3.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s16f_3f2.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s16f_3f3.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s16f_3f4.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s16p_1p1.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s16p_3p1.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s16p_3p2.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s17f_1f3.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s17f_3f2.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s17f_3f3.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s17f_3f4.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s17p_1p1.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s17p_3p1.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s17p_3p2.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s18f_1f3.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s18f_3f2.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s18f_3f3.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s18f_3f4.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s18p_1p1.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s18p_3p1.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s18p_3p2.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s19f_1f3.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s19f_3f2.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s19f_3f3.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s19f_3f4.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s19p_1p1.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s19p_3p1.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s19p_3p2.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s20f_1f3.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s20f_3f3.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s20f_3f4.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s20p_1p1.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s20p_3p1.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s20p_3p2.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s5f_1f3.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s5f_3f2.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s5f_3f3.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s5f_3f4.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s6f_1f3.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s6f_3f2.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s6f_3f3.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s6f_3f4.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s7f_1f3.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s7f_3f2.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s7f_3f3.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s7f_3f4.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s8f_1f3.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s8f_3f2.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s8f_3f3.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s8f_3f4.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s8p_1p1.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s8p_3p0.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s8p_3p1.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s8p_3p2.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s9f_1f3.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s9f_3f2.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s9f_3f3.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s9f_3f4.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s9p_1p1.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s9p_3p0.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s9p_3p1.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.level_energy.5s9p_3p2.nist2010` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `sr.lifetime.5s19s_3s1.kunze1993` (comparison omitted because isotope unspecified or composite).
- `sr.lifetime.5s23s_3s1.kunze1993` (comparison omitted because isotope unspecified or composite).
- `sr.lifetime.5s35s_3s1.kunze1993` (comparison omitted because isotope unspecified or composite).
- `sr.lifetime.5s4d_3d.miller1992` (comparison omitted because isotope unspecified or composite).
- `sr.lifetime.5s5p_1p1.puljic2025` (comparison omitted because isotope unspecified or composite).
- `sr.lifetime.5s5p_1p1_zero_density.puljic2025` (comparison omitted because isotope unspecified or composite).
- `sr.magic_wavelength.5s2_1s0-5s5p_3p0-3p1_3p2.813nm` (comparison omitted because isotope unspecified or composite).
- `sr.other.c10.x1sigmag_ground.stein2010_free` (comparison omitted because isotope unspecified or composite).
- `sr.other.c8.x1sigmag_ground.stein2010_free` (comparison omitted because isotope unspecified or composite).
- `sr.other_density.20c` (comparison omitted because isotope unspecified or composite).
- `sr.other_electron_spin_g_factor` (comparison omitted because isotope unspecified or composite).
- `sr.other_magic_wavelength_frequency.5s2_1s0-5s5p_3p0-3p1_3p2.813nm` (comparison omitted because isotope unspecified or composite).
- `sr.other_molar_volume.20c` (comparison omitted because isotope unspecified or composite).
- `sr.quantum_defect.5snd_1d2_delta0.vaillant2012` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `sr.quantum_defect.5snd_1d2_delta2.vaillant2012` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `sr.quantum_defect.5snd_1d2_delta4.vaillant2012` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `sr.quantum_defect.5snd_3d1_delta0.vaillant2012` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `sr.quantum_defect.5snd_3d1_delta2.vaillant2012` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `sr.quantum_defect.5snd_3d1_delta4.vaillant2012` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `sr.quantum_defect.5snd_3d2_delta0.vaillant2012` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `sr.quantum_defect.5snd_3d2_delta2.vaillant2012` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `sr.quantum_defect.5snd_3d2_delta4.vaillant2012` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `sr.quantum_defect.5snd_3d3_delta0.vaillant2012` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `sr.quantum_defect.5snd_3d3_delta2.vaillant2012` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `sr.quantum_defect.5snd_3d3_delta4.vaillant2012` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `sr.quantum_defect.5sns_1s0_delta0.vaillant2012` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `sr.quantum_defect.5sns_1s0_delta2.vaillant2012` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `sr.quantum_defect.5sns_1s0_delta4.vaillant2012` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `sr.quantum_defect.5sns_3s1_delta0.vaillant2012` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `sr.quantum_defect.5sns_3s1_delta2.vaillant2012` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `sr.quantum_defect.5sns_3s1_delta4.vaillant2012` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `sr.scattering_length.84-84` (comparison omitted because no verified labels for scattering_length).
- `sr.scattering_length.84-86` (comparison omitted because isotope unspecified or composite).
- `sr.scattering_length.84-87` (comparison omitted because isotope unspecified or composite).
- `sr.scattering_length.84-88` (comparison omitted because isotope unspecified or composite).
- `sr.scattering_length.86-86` (comparison omitted because no verified labels for scattering_length).
- `sr.scattering_length.86-87` (comparison omitted because isotope unspecified or composite).
- `sr.scattering_length.86-88` (comparison omitted because isotope unspecified or composite).
- `sr.scattering_length.87-87` (comparison omitted because no verified labels for scattering_length).
- `sr.scattering_length.87-88` (comparison omitted because isotope unspecified or composite).
- `sr.scattering_length.88-88` (comparison omitted because no verified labels for scattering_length).
- `sr84.isotope_shift.5s2_1s0-5s5p_1p1` (comparison omitted because multiple primary measurements are named).
- `sr84.lifetime.5s38s_3s1.camargo2016` (comparison omitted because measurement conditions unspecified).
- `sr84.other_magic_ellipticity.1s0-3p1_1064.journet2024` (comparison omitted because unresolved state label '5s5p 3P1 m=+-1').
- `sr84.polarizability.3p1_tensor_1064.journet2024` (comparison omitted because polarizability frequency or static limit unspecified).
- `sr84.polarizability.3p1_vector_1064.journet2024` (comparison omitted because polarizability frequency or static limit unspecified).
- `sr84.polarizability.diff_scalar_minus_half_tensor_1064.config1.journet2024` (comparison omitted because polarizability frequency or static limit unspecified).
- `sr84.polarizability.diff_scalar_minus_half_tensor_1064.config2.journet2024` (comparison omitted because polarizability frequency or static limit unspecified).
- `sr84.quantum_defect.1d2_delta0.brienza2023` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `sr84.quantum_defect.1d2_delta2.brienza2023` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `sr84.quantum_defect.1d2_delta4.brienza2023` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `sr84.quantum_defect.1f3_delta0.brienza2023` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `sr84.quantum_defect.1f3_delta2.brienza2023` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `sr84.quantum_defect.1f3_delta4.brienza2023` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `sr84.quantum_defect.1p1_delta0.brienza2023` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `sr84.quantum_defect.1p1_delta2.brienza2023` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `sr84.quantum_defect.1p1_delta4.brienza2023` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `sr84.quantum_defect.1s0_delta0.brienza2023` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `sr84.quantum_defect.1s0_delta2.brienza2023` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `sr84.quantum_defect.1s0_delta4.brienza2023` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `sr86.isotope_shift.5s2_1s0-5s5p_1p1` (comparison omitted because multiple primary measurements are named).
- `sr86.isotope_shift.5s2_1s0-5s5p_3p1` (comparison omitted because multiple primary measurements are named).
- `sr87.g_factor.clock_differential.boyd2007` (comparison omitted because g factor does not identify a single gJ, gF or gI).
- `sr87.hyperfine_splitting.core_5p1_2.odahara2026` (comparison omitted because unresolved state label 'Sr+ core 5p1/2 (F=4,5)').
- `sr87.hyperfine_splitting.core_5s1_2.odahara2026` (comparison omitted because unresolved state label 'Sr+ core 5s1/2 (F=4,5)').
- `sr87.isotope_shift.5s2_1s0-5s5p_1p1` (comparison omitted because multiple primary measurements are named).
- `sr87.isotope_shift.5s2_1s0-5s5p_3p0` (comparison omitted because multiple primary measurements are named).
- `sr87.isotope_shift.5s2_1s0-5s5p_3p1` (comparison omitted because multiple primary measurements are named).
- `sr87.isotope_shift.5s2_1s0-5s6s_3s1` (comparison omitted because hyperfine centroid or component unspecified).
- `sr87.isotope_shift.5s5p_3p0-5s6s_3s1` (comparison omitted because multiple primary measurements are named).
- `sr87.isotope_shift.5s5p_3p1-5s6s_3s1` (comparison omitted because multiple primary measurements are named).
- `sr87.isotope_shift.5s5p_3p2-5s4d_3d2` (comparison omitted because hyperfine centroid or component unspecified).
- `sr87.isotope_shift.5s5p_3p2-5s6s_3s1` (comparison omitted because multiple primary measurements are named).
- `sr87.level_energy.5s30s_3s1_f11_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s31s_3s1_f11_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s32s_3s1_f11_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s33s_3s1_f11_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s34s_3s1_f11_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s35s_3s1_f11_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s36s_3s1_f11_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s37s_3s1_f11_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s38s_3s1_f11_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s39s_3s1_f11_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s40s_1s0_f9_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s40s_3s1_f11_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s40s_3s1_f7_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s40s_3s1_f9_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s42s_3s1_f11_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s43s_3s1_f11_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s44s_3s1_f11_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s45s_3s1_f11_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s49s_3s1_f11_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s50d_3d1_f11_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s50d_3d1_f7_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s50d_3d1_f9_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s50d_3d2_f11_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s50d_3d2_f7_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s50d_3d2_f9_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s50d_3d3_f11_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s50d_3d3_f7_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s50d_3d3_f9_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s50s_3s1_f11_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s50s_3s1_f9_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s55s_3s1_f11_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s60d_3d1_f11_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s60d_3d1_f7_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s60d_3d1_f9_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s60d_3d2_f11_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s60d_3d2_f7_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s60d_3d2_f9_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s60d_3d3_f11_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s60d_3d3_f7_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s60d_3d3_f9_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s60s_1s0_f9_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s60s_3s1_f11_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s60s_3s1_f7_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s65s_3s1_f11_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s72s_1s0_f9_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s72s_3s1_f11_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s72s_3s1_f9_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s74s_1s0_f9_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s74s_3s1_f11_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s74s_3s1_f9_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s76s_1s0_f9_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s76s_3s1_f11_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s76s_3s1_f9_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s77s_1s0_f9_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s77s_3s1_f11_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s77s_3s1_f9_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s78s_1s0_f9_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s78s_3s1_f9_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s82s_1s0_f9_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s82s_3s1_f11_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s82s_3s1_f9_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s86s_1s0_f9_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s86s_3s1_f11_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s86s_3s1_f9_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s90s_1s0_f9_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s90s_3s1_f11_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s90s_3s1_f9_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s94s_1s0_f9_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s94s_3s1_f11_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s94s_3s1_f9_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s97d_1d2_f11_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s97d_1d2_f13_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s97d_1d2_f9_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s97d_3d1_f11_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s97d_3d2_f9_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s98d_3d1_f9_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s98d_3d2_f11_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s98d_3d2_f13_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s98d_3d3_f11_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s98d_3d3_f13_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s98d_3d3_f9_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s98s_1s0_f9_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s98s_3s1_f11_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s98s_3s1_f9_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.level_energy.5s99s_3s1_f11_2.ding2018` (Ritz omitted because resolved hyperfine or magnetic component).
- `sr87.magic_wavelength.5s2_1s0-5s5p_3p0.497nm` (comparison omitted because wavelength crossing, optical convention or medium conditions unspecified).
- `sr87.nuclear_property.magnetic_moment` (comparison omitted because no identified state).
- `sr87.other.differential_e2m1_polarizability.ushijima2018` (comparison omitted because no verified labels for other:e2m1_polarizability).
- `sr87.other.differential_hyperpolarizability.ushijima2018` (comparison omitted because no verified labels for other:hyperpolarizability).
- `sr87.other.hyperpolarizability.clock.nicholson2015` (comparison omitted because no verified labels for other:hyperpolarizability_shift_coefficient).
- `sr87.other.hyperpolarizability.clock.westergaard2011` (comparison omitted because no verified labels for other:hyperpolarizability_shift_coefficient).
- `sr87.other.m1e2_shift_coefficient.clock.westergaard2011` (comparison omitted because no verified labels for other:m1e2_shift_coefficient).
- `sr87.other.magic_frequency_e1.ushijima2018` (comparison omitted because no verified labels for other:magic_frequency).
- `sr87.other.tensor_lightshift.clock.westergaard2011` (comparison omitted because no verified labels for other:tensor_lightshift_coefficient).
- `sr87.other.tensor_lightshift.ushijima2018` (comparison omitted because no verified labels for other:tensor_lightshift_coefficient).
- `sr87.other.vector_lightshift.clock.westergaard2011` (comparison omitted because no verified labels for other:vector_lightshift_coefficient).
- `sr87.other_hyperfine_shift.5s5p_3p2_f7_2` (comparison omitted because no verified labels for other:hyperfine_shift).
- `sr87.other_hyperfine_shift.5s6s_3s1_f7_2` (comparison omitted because no verified labels for other:hyperfine_shift).
- `sr87.other_magic_wavelength_frequency.5s2_1s0-5s5p_3p0.497nm` (comparison omitted because no verified labels for other:magic_wavelength_frequency).
- `sr87.tuneout_wavelength.5s2_1s0_detuning.heinz2020` (comparison omitted because unverified unit 'GHz').
- `sr87.zeeman_coefficient.clock_second_order.nicholson2015` (comparison omitted because no verified labels for zeeman_coefficient).
- `sr88.abundance` (comparison omitted because no identified state).
- `sr88.doppler_temperature.5s2_1s0-5s5p_1p1` (comparison omitted because no verified labels for doppler_temperature).
- `sr88.doppler_temperature.5s2_1s0-5s5p_3p1` (comparison omitted because no verified labels for doppler_temperature).
- `sr88.ionization_energy.ev` (Ritz omitted because unit conversion of sr88.ionization_energy.cm in Table 2).
- `sr88.lifetime.5s19d_1d2.millen2011` (comparison omitted because effective lifetime needs a stated temperature).
- `sr88.lifetime.5s20s_1s0.millen2011` (comparison omitted because Rydberg lifetime needs a stated blackbody environment).
- `sr88.lifetime.5s5p_1p1.table6` (comparison omitted because multiple primary measurements are named).
- `sr88.lifetime.5s5p_3p1.table7` (comparison omitted because multiple primary measurements are named).
- `sr88.lifetime.5s6s_3s1.table10` (comparison omitted because multiple primary measurements are named).
- `sr88.lifetime.5s6s_3s1.table8` (comparison omitted because multiple primary measurements are named).
- `sr88.lifetime.5s6s_3s1.table9` (comparison omitted because multiple primary measurements are named).
- `sr88.magic_wavelength.5s2_1s0-5s5p_3p0.389nm` (comparison omitted because wavelength crossing, optical convention or medium conditions unspecified).
- `sr88.magic_wavelength.5s2_1s0-5s5p_3p0.477nm` (comparison omitted because wavelength crossing, optical convention or medium conditions unspecified).
- `sr88.magic_wavelength.5s2_1s0-5s5p_3p1_mj0.473nm` (comparison omitted because unresolved state label '5s5p 3P1 (mJ=0)').
- `sr88.magic_wavelength.5s2_1s0-5s5p_3p1_mj0.914nm` (comparison omitted because unresolved state label '5s5p 3P1 (mJ=0)').
- `sr88.magic_wavelength.5s2_1s0-5s5p_3p1_mj1.436nm` (comparison omitted because unresolved state label '5s5p 3P1 (mJ=1)').
- `sr88.magic_wavelength.5s2_1s0-5s5p_3p1_mj1.473nm` (comparison omitted because unresolved state label '5s5p 3P1 (mJ=1)').
- `sr88.mass.kg` (comparison omitted because no identified state).
- `sr88.mass.u` (comparison omitted because no identified state).
- `sr88.nuclear_property.rms_charge_radius` (comparison omitted because no identified state).
- `sr88.other.bbr_static_coefficient.clock.middelmann2012` (comparison omitted because no verified labels for other:bbr_static_coefficient).
- `sr88.other.branching_ratio_lower_bound.5s5p_1p1-5s4d_1d2.cooper2018_high` (comparison omitted because no verified labels for other:branching_ratio_lower_bound).
- `sr88.other.branching_ratio_lower_bound.5s5p_1p1-5s4d_1d2.cooper2018_low` (comparison omitted because no verified labels for other:branching_ratio_lower_bound).
- `sr88.other_core_shift.70l.odahara2026` (comparison omitted because unresolved state label '5s1/2 70l').
- `sr88.other_differential_light_shift.1s0-3p1_515_magic.norcia2018` (comparison omitted because unresolved state label '5s5p 3P1 |0_B>').
- `sr88.other_differential_light_shift.1s0-3p1_515_theta0.norcia2018` (comparison omitted because unresolved state label '5s5p 3P1 |0_B>').
- `sr88.other_magic_angle.5s2_1s0-5s5p_3p0-5s5p_3p2.813nm` (comparison omitted because unresolved state label '5s5p 3P2 (mJ=0)').
- `sr88.other_magic_angle.5s2_1s0-5s5p_3p1_mj0.515nm` (comparison omitted because unresolved state label '5s5p 3P1 (mJ=0)').
- `sr88.other_magic_polarization_angle.1s0-3p1_515.norcia2018` (comparison omitted because unresolved state label '5s5p 3P1 |0_B>').
- `sr88.other_magic_wavelength_frequency.5s2_1s0-5s5p_3p0.389nm` (comparison omitted because no verified labels for other:magic_wavelength_frequency).
- `sr88.other_magic_wavelength_frequency.5s2_1s0-5s5p_3p0.477nm` (comparison omitted because no verified labels for other:magic_wavelength_frequency).
- `sr88.other_magic_wavelength_frequency.5s2_1s0-5s5p_3p1_mj0.473nm` (comparison omitted because unresolved state label '5s5p 3P1 (mJ=0)').
- `sr88.other_magic_wavelength_frequency.5s2_1s0-5s5p_3p1_mj0.914nm` (comparison omitted because unresolved state label '5s5p 3P1 (mJ=0)').
- `sr88.other_magic_wavelength_frequency.5s2_1s0-5s5p_3p1_mj1.436nm` (comparison omitted because unresolved state label '5s5p 3P1 (mJ=1)').
- `sr88.other_magic_wavelength_frequency.5s2_1s0-5s5p_3p1_mj1.473nm` (comparison omitted because unresolved state label '5s5p 3P1 (mJ=1)').
- `sr88.other_rabi_frequency.5s2_1s0-5s5p_3p2` (comparison omitted because no verified labels for other:rabi_frequency).
- `sr88.other_tuneout_wavelength_frequency.5s2_1s0.689nm` (comparison omitted because no verified labels for other:tuneout_wavelength_frequency).
- `sr88.quantum_defect.5s121h.fields2021` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `sr88.quantum_defect.5s122g_j7_2.fields2021` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `sr88.quantum_defect.5s122g_j9_2.fields2021` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `sr88.quantum_defect.5s123f_1f3.from_1d2.fields2021` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `sr88.quantum_defect.5s124g_j7_2.fields2021` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `sr88.quantum_defect.5s124g_j9_2.fields2021` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `sr88.quantum_defect.5s125f_1f3.from_1p1.fields2021` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `sr88.quantum_defect.5s125h.fields2021` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `sr88.quantum_defect.5s135h.fields2021` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `sr88.quantum_defect.5s136g_j7_2.fields2021` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `sr88.quantum_defect.5s136g_j9_2.fields2021` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `sr88.quantum_defect.5s137f_1f3.from_1d2.fields2021` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `sr88.quantum_defect.5s137f_1f3.from_1p1.fields2021` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `sr88.quantum_defect.5s138g_j7_2.fields2021` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `sr88.quantum_defect.5s138g_j9_2.fields2021` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `sr88.quantum_defect.5s139h.fields2021` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `sr88.quantum_defect.5s146h.fields2021` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `sr88.quantum_defect.5s147g_j7_2.fields2021` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `sr88.quantum_defect.5s147g_j9_2.fields2021` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `sr88.quantum_defect.5s148f_1f3.from_1d2.fields2021` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `sr88.quantum_defect.5s149g_j7_2.fields2021` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `sr88.quantum_defect.5s149g_j9_2.fields2021` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `sr88.quantum_defect.5s150f_1f3.from_1p1.fields2021` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `sr88.quantum_defect.5s150h.fields2021` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `sr88.quantum_defect.5s160f_1f3.from_1d2.fields2021` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `sr88.quantum_defect.5s160f_1f3.from_1p1.fields2021` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `sr88.quantum_defect.5snd_3d1_delta0.couturier2019` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `sr88.quantum_defect.5snd_3d1_delta2.couturier2019` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `sr88.quantum_defect.5snd_3d1_delta4.couturier2019` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `sr88.quantum_defect.5snd_3d2_delta0.couturier2019` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `sr88.quantum_defect.5snd_3d2_delta2.couturier2019` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `sr88.quantum_defect.5snd_3d2_delta4.couturier2019` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `sr88.quantum_defect.5snf_1f3_rr.fields2021` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `sr88.quantum_defect.5snf_1f3_rr_alpha.fields2021` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `sr88.quantum_defect.5snf_1f3_rr_beta.fields2021` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `sr88.quantum_defect.5sni_asymptotic.fields2021` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `sr88.quantum_defect.5sns_3s1_delta0.couturier2019` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `sr88.quantum_defect.5sns_3s1_delta2.couturier2019` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `sr88.quantum_defect.5sns_3s1_delta4.couturier2019` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `sr88.reduced_m2.5s2_1s0-5s5p_3p2` (comparison omitted because no verified labels for other:reduced_m2).
- `sr88.saturation_intensity.5s2_1s0-5s5p_1p1` (comparison omitted because no verified labels for saturation_intensity).
- `sr88.saturation_intensity.5s2_1s0-5s5p_3p1` (comparison omitted because no verified labels for saturation_intensity).
- `sr88.transition_frequency.5s123f_1f3-5s121h.fields2021` (comparison omitted because unresolved state label '5s121h' and Ritz omitted because unresolved state label '5s121h').
- `sr88.transition_frequency.5s123f_1f3-5s122g_j7_2.fields2021` (comparison omitted because unresolved state label '5s1/2 122g7/2' and Ritz omitted because unresolved state label '5s1/2 122g7/2').
- `sr88.transition_frequency.5s123f_1f3-5s122g_j9_2.fields2021` (comparison omitted because unresolved state label '5s1/2 122g9/2' and Ritz omitted because unresolved state label '5s1/2 122g9/2').
- `sr88.transition_frequency.5s123f_1f3-5s124g_j7_2.fields2021` (comparison omitted because unresolved state label '5s1/2 124g7/2' and Ritz omitted because unresolved state label '5s1/2 124g7/2').
- `sr88.transition_frequency.5s123f_1f3-5s124g_j9_2.fields2021` (comparison omitted because unresolved state label '5s1/2 124g9/2' and Ritz omitted because unresolved state label '5s1/2 124g9/2').
- `sr88.transition_frequency.5s123f_1f3-5s125h.fields2021` (comparison omitted because unresolved state label '5s125h' and Ritz omitted because unresolved state label '5s125h').
- `sr88.transition_frequency.5s123f_1f3-5s126d_1d2.fields2021` (Ritz omitted because signed order of the two levels unspecified).
- `sr88.transition_frequency.5s125p_1p1-5s125f_1f3.fields2021` (Ritz omitted because signed order of the two levels unspecified).
- `sr88.transition_frequency.5s137f_1f3-5s135h.fields2021` (comparison omitted because unresolved state label '5s135h' and Ritz omitted because unresolved state label '5s135h').
- `sr88.transition_frequency.5s137f_1f3-5s136g_j7_2.fields2021` (comparison omitted because unresolved state label '5s1/2 136g7/2' and Ritz omitted because unresolved state label '5s1/2 136g7/2').
- `sr88.transition_frequency.5s137f_1f3-5s136g_j9_2.fields2021` (comparison omitted because unresolved state label '5s1/2 136g9/2' and Ritz omitted because unresolved state label '5s1/2 136g9/2').
- `sr88.transition_frequency.5s137f_1f3-5s138g_j7_2.fields2021` (comparison omitted because unresolved state label '5s1/2 138g7/2' and Ritz omitted because unresolved state label '5s1/2 138g7/2').
- `sr88.transition_frequency.5s137f_1f3-5s138g_j9_2.fields2021` (comparison omitted because unresolved state label '5s1/2 138g9/2' and Ritz omitted because unresolved state label '5s1/2 138g9/2').
- `sr88.transition_frequency.5s137f_1f3-5s139h.fields2021` (comparison omitted because unresolved state label '5s139h' and Ritz omitted because unresolved state label '5s139h').
- `sr88.transition_frequency.5s137f_1f3-5s141d_1d2.fields2021` (Ritz omitted because signed order of the two levels unspecified).
- `sr88.transition_frequency.5s137p_1p1-5s137f_1f3.fields2021` (Ritz omitted because signed order of the two levels unspecified).
- `sr88.transition_frequency.5s148f_1f3-5s146h.fields2021` (comparison omitted because unresolved state label '5s146h' and Ritz omitted because unresolved state label '5s146h').
- `sr88.transition_frequency.5s148f_1f3-5s147g_j7_2.fields2021` (comparison omitted because unresolved state label '5s1/2 147g7/2' and Ritz omitted because unresolved state label '5s1/2 147g7/2').
- `sr88.transition_frequency.5s148f_1f3-5s147g_j9_2.fields2021` (comparison omitted because unresolved state label '5s1/2 147g9/2' and Ritz omitted because unresolved state label '5s1/2 147g9/2').
- `sr88.transition_frequency.5s148f_1f3-5s149g_j7_2.fields2021` (comparison omitted because unresolved state label '5s1/2 149g7/2' and Ritz omitted because unresolved state label '5s1/2 149g7/2').
- `sr88.transition_frequency.5s148f_1f3-5s149g_j9_2.fields2021` (comparison omitted because unresolved state label '5s1/2 149g9/2' and Ritz omitted because unresolved state label '5s1/2 149g9/2').
- `sr88.transition_frequency.5s148f_1f3-5s150h.fields2021` (comparison omitted because unresolved state label '5s150h' and Ritz omitted because unresolved state label '5s150h').
- `sr88.transition_frequency.5s148f_1f3-5s152d_1d2.fields2021` (Ritz omitted because signed order of the two levels unspecified).
- `sr88.transition_frequency.5s150p_1p1-5s150f_1f3.fields2021` (Ritz omitted because signed order of the two levels unspecified).
- `sr88.transition_frequency.5s160f_1f3-5s164d_1d2.fields2021` (Ritz omitted because signed order of the two levels unspecified).
- `sr88.transition_frequency.5s160p_1p1-5s160f_1f3.fields2021` (Ritz omitted because signed order of the two levels unspecified).
- `sr88.transition_frequency.5s2_1s0-5s5p_1p1` (Ritz omitted because unit conversion of sr88.wavelength_vacuum.5s2_1s0-5s5p_1p1 in Table 6).
- `sr88.transition_frequency.5s2_1s0-5s5p_3p0.weighted_mean` (comparison omitted because multiple primary measurements are named).
- `sr88.transition_frequency.5s2_1s0-5s5p_3p1` (comparison omitted because multiple primary measurements are named).
- `sr88.transition_frequency.5s4d_1d2-5s8p_1p1` (Ritz omitted because signed order of the two levels unspecified).
- `sr88.transition_frequency.5s5p_3p0-5s6d_3d1` (Ritz omitted because signed order of the two levels unspecified).
- `sr88.transition_frequency.5s5p_3p2-5s4d_3d2` (Ritz omitted because signed order of the two levels unspecified).
- `sr88.transition_frequency.5s5p_3p2-5s5d_3d1` (Ritz omitted because signed order of the two levels unspecified).
- `sr88.transition_frequency.5s5p_3p2-5s5d_3d2` (Ritz omitted because signed order of the two levels unspecified).
- `sr88.transition_frequency.5s5p_3p2-5s5d_3d3` (Ritz omitted because signed order of the two levels unspecified).
- `sr88.transition_frequency.5s5p_3p2-5s6d_3d1` (Ritz omitted because signed order of the two levels unspecified).
- `sr88.transition_frequency.5s5p_3p2-5s6d_3d2` (Ritz omitted because signed order of the two levels unspecified).
- `sr88.transition_frequency.5s5p_3p2-5s6d_3d3` (Ritz omitted because signed order of the two levels unspecified).
- `sr88.tuneout_wavelength.5s2_1s0.689nm` (comparison omitted because wavelength crossing, optical convention or medium conditions unspecified).
- `sr88.tuneout_wavelength.5s2_1s0.heinz2020` (comparison omitted because unverified unit 'MHz').
- `sr88.tuneout_wavelength.5s2_1s0_detuning.heinz2020` (comparison omitted because unverified unit 'GHz').
- `sr88.wavelength_air.5s2_1s0-5s5p_1p1` (Ritz omitted because air wavelength needs an exact conversion to vacuum).
- `sr88.wavelength_air.5s2_1s0-5s5p_3p0` (Ritz omitted because air wavelength needs an exact conversion to vacuum).
- `sr88.wavelength_air.5s2_1s0-5s5p_3p1` (Ritz omitted because air wavelength needs an exact conversion to vacuum).
- `sr88.wavelength_air.5s2_1s0-5s5p_3p2` (Ritz omitted because air wavelength needs an exact conversion to vacuum).
- `sr88.wavelength_air.5s5p_3p0-5s6s_3s1` (Ritz omitted because air wavelength needs an exact conversion to vacuum).
- `sr88.wavelength_air.5s5p_3p1-5s6s_3s1` (Ritz omitted because air wavelength needs an exact conversion to vacuum).
- `sr88.wavelength_air.5s5p_3p2-5s6s_3s1` (Ritz omitted because air wavelength needs an exact conversion to vacuum).
- `sr88.wavelength_vacuum.5s2_1s0-5s5p_1p1` (comparison omitted because multiple primary measurements are named).
- `sr88.wavelength_vacuum.5s2_1s0-5s5p_3p0` (Ritz omitted because unit conversion of sr88.transition_frequency.5s2_1s0-5s5p_3p0 in Table 11).
- `sr88.wavelength_vacuum.5s2_1s0-5s5p_3p1` (Ritz omitted because unit conversion of sr88.transition_frequency.5s2_1s0-5s5p_3p1 in Table 7).
- `sr88.wavelength_vacuum.5s2_1s0-5s5p_3p2` (Ritz omitted because unit conversion of sr88.transition_frequency.5s2_1s0-5s5p_3p2 in Table 12).
- `sr88.wavelength_vacuum.5s5p_3p0-5s6s_3s1` (Ritz omitted because unit conversion of sr88.transition_frequency.5s5p_3p0-5s6s_3s1 in Table 8).
- `sr88.wavelength_vacuum.5s5p_3p1-5s6s_3s1` (Ritz omitted because unit conversion of sr88.transition_frequency.5s5p_3p1-5s6s_3s1 in Table 9).
- `sr88.wavelength_vacuum.5s5p_3p2-5s6s_3s1` (Ritz omitted because unit conversion of sr88.transition_frequency.5s5p_3p2-5s6s_3s1 in Table 10).

### Yb+

- `yb+.lifetime.2p1_2.pinnington1997.via_olmschenk2007` (comparison omitted because isotope unspecified or composite).
- `yb+.linewidth.1_1_2_1_2.diepeveen2024` (comparison omitted because isotope unspecified or composite).
- `yb+.other_branching_ratio_ratio.3_1_2_3_2.diepeveen2024` (comparison omitted because isotope unspecified or composite).
- `yb168+.isotope_shift.2s1_2-2d3_2.yb170.counts2020` (comparison omitted because principal quantum number missing in '2S1/2').
- `yb168+.isotope_shift.2s1_2-2d5_2.yb170.counts2020` (comparison omitted because principal quantum number missing in '2S1/2').
- `yb168+.transition_frequency.2s1_2-2d5_2.counts2020` (comparison omitted because principal quantum number missing in '2S1/2' and Ritz omitted because principal quantum number missing in '2S1/2').
- `yb168+.transition_frequency.399nm.diepeveen2024` (comparison omitted because principal quantum number missing in '2D3/2' and Ritz omitted because principal quantum number missing in '2D3/2').
- `yb168+.transition_frequency.410nm.diepeveen2024` (comparison omitted because principal quantum number missing in '2D3/2' and Ritz omitted because principal quantum number missing in '2D3/2').
- `yb168+.transition_frequency.411nm.diepeveen2024` (comparison omitted because principal quantum number missing in '2F7/2' and Ritz omitted because principal quantum number missing in '2F7/2').
- `yb168+.transition_frequency.412nm.diepeveen2024` (comparison omitted because principal quantum number missing in '2D3/2' and Ritz omitted because principal quantum number missing in '2D3/2').
- `yb168+.transition_frequency.760nm.diepeveen2024` (comparison omitted because principal quantum number missing in '2F7/2' and Ritz omitted because principal quantum number missing in '2F7/2').
- `yb168+.transition_frequency.935nm.diepeveen2024` (comparison omitted because principal quantum number missing in '2D3/2' and Ritz omitted because principal quantum number missing in '2D3/2').
- `yb170+.isotope_shift.2s1_2-2d3_2.yb172.counts2020` (comparison omitted because principal quantum number missing in '2S1/2').
- `yb170+.isotope_shift.2s1_2-2d3_2.yb172.counts2020.improved` (comparison omitted because principal quantum number missing in '2S1/2').
- `yb170+.isotope_shift.2s1_2-2d3_2.yb174.counts2020.improved` (comparison omitted because principal quantum number missing in '2S1/2').
- `yb170+.isotope_shift.2s1_2-2d5_2.yb172.counts2020` (comparison omitted because principal quantum number missing in '2S1/2').
- `yb170+.isotope_shift.2s1_2-2d5_2.yb172.counts2020.improved` (comparison omitted because principal quantum number missing in '2S1/2').
- `yb170+.isotope_shift.2s1_2-2d5_2.yb174.counts2020.improved` (comparison omitted because principal quantum number missing in '2S1/2').
- `yb170+.transition_frequency.2s1_2-2d5_2.counts2020` (comparison omitted because principal quantum number missing in '2S1/2' and Ritz omitted because principal quantum number missing in '2S1/2').
- `yb170+.transition_frequency.399nm.diepeveen2024` (comparison omitted because principal quantum number missing in '2D3/2' and Ritz omitted because principal quantum number missing in '2D3/2').
- `yb170+.transition_frequency.410nm.diepeveen2024` (comparison omitted because principal quantum number missing in '2D3/2' and Ritz omitted because principal quantum number missing in '2D3/2').
- `yb170+.transition_frequency.411nm.diepeveen2024` (comparison omitted because principal quantum number missing in '2F7/2' and Ritz omitted because principal quantum number missing in '2F7/2').
- `yb170+.transition_frequency.412nm.diepeveen2024` (comparison omitted because principal quantum number missing in '2D3/2' and Ritz omitted because principal quantum number missing in '2D3/2').
- `yb170+.transition_frequency.760nm.diepeveen2024` (comparison omitted because principal quantum number missing in '2F7/2' and Ritz omitted because principal quantum number missing in '2F7/2').
- `yb170+.transition_frequency.935nm.diepeveen2024` (comparison omitted because principal quantum number missing in '2D3/2' and Ritz omitted because principal quantum number missing in '2D3/2').
- `yb171+.branching_ratio.2d5_2_f2-2f7_2.tan2021` (comparison omitted because principal quantum number missing in '2D5/2').
- `yb171+.branching_ratio.2d5_2_f2-2s1_2.tan2021` (comparison omitted because principal quantum number missing in '2D5/2').
- `yb171+.branching_ratio.2d5_2_f3-2f7_2.tan2021` (comparison omitted because principal quantum number missing in '2D5/2').
- `yb171+.branching_ratio.2d5_2_f3-2s1_2.tan2021` (comparison omitted because principal quantum number missing in '2D5/2').
- `yb171+.hyperfine_constant.2d5_2.a.roberts1999.via_tan2021` (comparison omitted because principal quantum number missing in '2D5/2').
- `yb171+.hyperfine_constant.2d5_2.a.tan2021` (comparison omitted because principal quantum number missing in '2D5/2').
- `yb171+.hyperfine_splitting.1_5_2_5_2.diepeveen2024` (comparison omitted because unresolved state label '1[5/2]5/2').
- `yb171+.hyperfine_splitting.2d3_2.f1_f2.tamm2014` (comparison omitted because principal quantum number missing in '2D3/2').
- `yb171+.hyperfine_splitting.2d5_2.tan2021` (comparison omitted because principal quantum number missing in '2D5/2').
- `yb171+.hyperfine_splitting.2s1_2.fisk1995.via_han2023` (comparison omitted because principal quantum number missing in '2S1/2').
- `yb171+.hyperfine_splitting.2s1_2.han2023` (comparison omitted because principal quantum number missing in '2S1/2').
- `yb171+.hyperfine_splitting.2s1_2.phoonthong2014.via_han2023` (comparison omitted because principal quantum number missing in '2S1/2').
- `yb171+.hyperfine_splitting.2s1_2.sellars1995.via_han2023` (comparison omitted because principal quantum number missing in '2S1/2').
- `yb171+.hyperfine_splitting.2s1_2.tamm1995.via_han2023` (comparison omitted because principal quantum number missing in '2S1/2').
- `yb171+.hyperfine_splitting.2s1_2.warrington2002.via_han2023` (comparison omitted because principal quantum number missing in '2S1/2').
- `yb171+.hyperfine_splitting.3_1_2_3_2.diepeveen2024` (comparison omitted because unresolved state label '3[1/2]3/2').
- `yb171+.hyperfine_splitting.3_3_2_3_2.diepeveen2024` (comparison omitted because unresolved state label '3[3/2]3/2').
- `yb171+.hyperfine_splitting.3d_3_2_1_2.olmschenk2007` (comparison omitted because unresolved state label '3D[3/2]1/2').
- `yb171+.hyperfine_splitting.760nm_upper.diepeveen2024` (comparison omitted because unresolved state label '1[3/2]3/2').
- `yb171+.lifetime.2d5_2_f2.tan2021` (comparison omitted because principal quantum number missing in '2D5/2').
- `yb171+.lifetime.2d5_2_f3.tan2021` (comparison omitted because principal quantum number missing in '2D5/2').
- `yb171+.lifetime.2f7_2.lange2021` (comparison omitted because principal quantum number missing in '2F7/2').
- `yb171+.other_e3_matrix_element.2s1_2_f0-2f7_2_f3.lange2021` (comparison omitted because principal quantum number missing in '2S1/2').
- `yb171+.other_frequency_ratio.e3_e2.godun2014` (comparison omitted because unresolved state label '2S1/2 (F=0) - 2F7/2').
- `yb171+.other_frequency_ratio.e3_e2.lange2021b` (comparison omitted because unresolved state label '2S1/2 (F=0) - 2F7/2').
- `yb171+.other_quadratic_zeeman.2s1_2_f0-2d3_2_f2.godun2014` (comparison omitted because principal quantum number missing in '2S1/2').
- `yb171+.other_quadratic_zeeman.2s1_2_f0-2f7_2_f3.godun2014` (comparison omitted because principal quantum number missing in '2S1/2').
- `yb171+.other_quadratic_zeeman_ratio.2d5_2_f3.tan2021` (comparison omitted because principal quantum number missing in '2S1/2').
- `yb171+.polarizability.2s1_2-2f7_2.scalar_diff_467nm.lange2021` (comparison omitted because principal quantum number missing in '2S1/2').
- `yb171+.polarizability.2s1_2-2f7_2.tensor_diff_467nm.lange2021` (comparison omitted because principal quantum number missing in '2S1/2').
- `yb171+.polarizability.2s1_2_f0-2f7_2_f3.static_scalar_diff.huntemann2012.via_huntemann2016` (comparison omitted because principal quantum number missing in '2S1/2').
- `yb171+.polarizability.2s1_2_f0-2f7_2_f3.static_scalar_diff.huntemann2016` (comparison omitted because principal quantum number missing in '2S1/2').
- `yb171+.reduced_e2.2s1_2-2d5_2.tan2021` (comparison omitted because principal quantum number missing in '2S1/2').
- `yb171+.transition_frequency.2f7_2_f3-1d_3_2_3_2_f1.tan2021` (comparison omitted because principal quantum number missing in '2F7/2' and Ritz omitted because principal quantum number missing in '2F7/2').
- `yb171+.transition_frequency.2f7_2_f4-1d_3_2_3_2_f2.tan2021` (comparison omitted because principal quantum number missing in '2F7/2' and Ritz omitted because principal quantum number missing in '2F7/2').
- `yb171+.transition_frequency.2s1_2_f0-2d3_2_f2.godun2014` (comparison omitted because principal quantum number missing in '2S1/2' and Ritz omitted because principal quantum number missing in '2S1/2').
- `yb171+.transition_frequency.2s1_2_f0-2d3_2_f2.lange2021b` (comparison omitted because principal quantum number missing in '2S1/2' and Ritz omitted because principal quantum number missing in '2S1/2').
- `yb171+.transition_frequency.2s1_2_f0-2d3_2_f2.tamm2014` (comparison omitted because principal quantum number missing in '2S1/2' and Ritz omitted because principal quantum number missing in '2S1/2').
- `yb171+.transition_frequency.2s1_2_f0-2d5_2_f2.tan2021` (comparison omitted because principal quantum number missing in '2S1/2' and Ritz omitted because principal quantum number missing in '2S1/2').
- `yb171+.transition_frequency.2s1_2_f0-2f7_2_f3.godun2014` (comparison omitted because principal quantum number missing in '2S1/2' and Ritz omitted because principal quantum number missing in '2S1/2').
- `yb171+.transition_frequency.2s1_2_f0-2f7_2_f3.lange2021b` (comparison omitted because principal quantum number missing in '2S1/2' and Ritz omitted because principal quantum number missing in '2S1/2').
- `yb172+.branching_ratio.2d5_2-2f7_2.taylor1997.via_tan2021` (comparison omitted because principal quantum number missing in '2D5/2').
- `yb172+.branching_ratio.2d5_2-2s1_2.taylor1997.via_tan2021` (comparison omitted because principal quantum number missing in '2D5/2').
- `yb172+.isotope_shift.2s1_2-2d3_2.yb174.counts2020` (comparison omitted because principal quantum number missing in '2S1/2').
- `yb172+.isotope_shift.2s1_2-2d3_2.yb174.counts2020.improved` (comparison omitted because principal quantum number missing in '2S1/2').
- `yb172+.isotope_shift.2s1_2-2d5_2.yb174.counts2020` (comparison omitted because principal quantum number missing in '2S1/2').
- `yb172+.isotope_shift.2s1_2-2d5_2.yb174.counts2020.improved` (comparison omitted because principal quantum number missing in '2S1/2').
- `yb172+.lifetime.2d5_2.taylor1997.via_tan2021` (comparison omitted because principal quantum number missing in '2D5/2').
- `yb172+.transition_frequency.2s1_2-2d5_2.furst2020.via_counts2020` (comparison omitted because principal quantum number missing in '2S1/2' and Ritz omitted because principal quantum number missing in '2S1/2').
- `yb172+.transition_frequency.399nm.diepeveen2024` (comparison omitted because principal quantum number missing in '2D3/2' and Ritz omitted because principal quantum number missing in '2D3/2').
- `yb172+.transition_frequency.410nm.diepeveen2024` (comparison omitted because principal quantum number missing in '2D3/2' and Ritz omitted because principal quantum number missing in '2D3/2').
- `yb172+.transition_frequency.411nm.diepeveen2024` (comparison omitted because principal quantum number missing in '2F7/2' and Ritz omitted because principal quantum number missing in '2F7/2').
- `yb172+.transition_frequency.412nm.diepeveen2024` (comparison omitted because principal quantum number missing in '2D3/2' and Ritz omitted because principal quantum number missing in '2D3/2').
- `yb172+.transition_frequency.760nm.diepeveen2024` (comparison omitted because principal quantum number missing in '2F7/2' and Ritz omitted because principal quantum number missing in '2F7/2').
- `yb172+.transition_frequency.935nm.diepeveen2024` (comparison omitted because principal quantum number missing in '2D3/2' and Ritz omitted because principal quantum number missing in '2D3/2').
- `yb174+.branching_ratio.2p1_2-2d3_2.olmschenk2007` (comparison omitted because principal quantum number missing in '2P1/2').
- `yb174+.isotope_shift.2s1_2-2d3_2.yb176.counts2020` (comparison omitted because principal quantum number missing in '2S1/2').
- `yb174+.isotope_shift.2s1_2-2d5_2.yb176.counts2020` (comparison omitted because principal quantum number missing in '2S1/2').
- `yb174+.lifetime.2d5_2.yu2000.via_tan2021` (comparison omitted because principal quantum number missing in '2D5/2').
- `yb174+.transition_frequency.2s1_2-2d5_2.counts2020` (comparison omitted because principal quantum number missing in '2S1/2' and Ritz omitted because principal quantum number missing in '2S1/2').
- `yb174+.transition_frequency.399nm.diepeveen2024` (comparison omitted because principal quantum number missing in '2D3/2' and Ritz omitted because principal quantum number missing in '2D3/2').
- `yb174+.transition_frequency.410nm.diepeveen2024` (comparison omitted because principal quantum number missing in '2D3/2' and Ritz omitted because principal quantum number missing in '2D3/2').
- `yb174+.transition_frequency.411nm.diepeveen2024` (comparison omitted because principal quantum number missing in '2F7/2' and Ritz omitted because principal quantum number missing in '2F7/2').
- `yb174+.transition_frequency.412nm.diepeveen2024` (comparison omitted because principal quantum number missing in '2D3/2' and Ritz omitted because principal quantum number missing in '2D3/2').
- `yb174+.transition_frequency.760nm.diepeveen2024` (comparison omitted because principal quantum number missing in '2F7/2' and Ritz omitted because principal quantum number missing in '2F7/2').
- `yb174+.transition_frequency.935nm.diepeveen2024` (comparison omitted because principal quantum number missing in '2D3/2' and Ritz omitted because principal quantum number missing in '2D3/2').
- `yb176+.transition_frequency.2s1_2-2d5_2.counts2020` (comparison omitted because principal quantum number missing in '2S1/2' and Ritz omitted because principal quantum number missing in '2S1/2').
- `yb176+.transition_frequency.399nm.diepeveen2024` (comparison omitted because principal quantum number missing in '2D3/2' and Ritz omitted because principal quantum number missing in '2D3/2').
- `yb176+.transition_frequency.410nm.diepeveen2024` (comparison omitted because principal quantum number missing in '2D3/2' and Ritz omitted because principal quantum number missing in '2D3/2').
- `yb176+.transition_frequency.411nm.diepeveen2024` (comparison omitted because principal quantum number missing in '2F7/2' and Ritz omitted because principal quantum number missing in '2F7/2').
- `yb176+.transition_frequency.412nm.diepeveen2024` (comparison omitted because principal quantum number missing in '2D3/2' and Ritz omitted because principal quantum number missing in '2D3/2').
- `yb176+.transition_frequency.760nm.diepeveen2024` (comparison omitted because principal quantum number missing in '2F7/2' and Ritz omitted because principal quantum number missing in '2F7/2').
- `yb176+.transition_frequency.935nm.diepeveen2024` (comparison omitted because principal quantum number missing in '2D3/2' and Ritz omitted because principal quantum number missing in '2D3/2').

### Yb

- `yb.c6.6s2_1s0-6s2_1s0.kitagawa2008.safronova2012` (comparison omitted because isotope unspecified or composite).
- `yb.decay_rate.6s6p_3p1.xu2014.neon` (comparison omitted because isotope unspecified or composite).
- `yb.g_factor.6s6p_1p1.baumann1968.kroeze2025` (comparison omitted because isotope unspecified or composite).
- `yb.g_factor.6s6p_1p1.grundevik1979.banerjee2003` (comparison omitted because isotope unspecified or composite).
- `yb.g_factor.6s6p_3p1.kroeze2025` (comparison omitted because isotope unspecified or composite).
- `yb.g_factor.6s7s_3s1.kroeze2025` (comparison omitted because isotope unspecified or composite).
- `yb.ionization_energy.6s.aymar1984` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `yb.lifetime.5d6s_1d2.bowers1996.porsev1999` (comparison omitted because isotope unspecified or composite).
- `yb.lifetime.5d6s_3d1.bowers1996.porsev1999` (comparison omitted because isotope unspecified or composite).
- `yb.lifetime.5d6s_3d1.kroeze2025` (comparison omitted because isotope unspecified or composite).
- `yb.lifetime.5d6s_3d2.bowers1996.porsev1999` (comparison omitted because isotope unspecified or composite).
- `yb.lifetime.6s12s_1s0.ref71` (comparison omitted because isotope unspecified or composite).
- `yb.lifetime.6s12s_1s0.ref72` (comparison omitted because isotope unspecified or composite).
- `yb.lifetime.6s13s_1s0.ref71` (comparison omitted because isotope unspecified or composite).
- `yb.lifetime.6s13s_1s0.ref72` (comparison omitted because isotope unspecified or composite).
- `yb.lifetime.6s14s_1s0.ref71` (comparison omitted because isotope unspecified or composite).
- `yb.lifetime.6s14s_1s0.ref72` (comparison omitted because isotope unspecified or composite).
- `yb.lifetime.6s15s_1s0.ref71` (comparison omitted because isotope unspecified or composite).
- `yb.lifetime.6s16s_1s0.ref71` (comparison omitted because isotope unspecified or composite).
- `yb.lifetime.6s17s_1s0.ref71` (comparison omitted because isotope unspecified or composite).
- `yb.lifetime.6s18s_1s0.ref71` (comparison omitted because isotope unspecified or composite).
- `yb.lifetime.6s19s_1s0.ref71` (comparison omitted because isotope unspecified or composite).
- `yb.lifetime.6s20s_1s0.ref71` (comparison omitted because isotope unspecified or composite).
- `yb.lifetime.6s21s_1s0.ref71` (comparison omitted because isotope unspecified or composite).
- `yb.lifetime.6s22s_1s0.ref71` (comparison omitted because isotope unspecified or composite).
- `yb.lifetime.6s6p_1p1.kroeze2025` (comparison omitted because isotope unspecified or composite).
- `yb.lifetime.6s6p_3p1.kroeze2025` (comparison omitted because isotope unspecified or composite).
- `yb.lifetime.6s7s_1s0.bai1987.porsev1999` (comparison omitted because isotope unspecified or composite).
- `yb.lifetime.6s7s_3s1.baumann1985.porsev1999` (comparison omitted because isotope unspecified or composite).
- `yb.lifetime.6s7s_3s1.kroeze2025` (comparison omitted because isotope unspecified or composite).
- `yb.lifetime.6s7s_3s1.lange1970.porsev1999` (comparison omitted because isotope unspecified or composite).
- `yb.other_hyperfine_anomaly.4f13_5d6s2_j2.kawasaki2024` (comparison omitted because isotope unspecified or composite).
- `yb.other_hyperfine_anomaly.6s5d_1d2.kawasaki2024` (comparison omitted because isotope unspecified or composite).
- `yb.other_hyperfine_anomaly.6s6p_1p1.kawasaki2024` (comparison omitted because isotope unspecified or composite).
- `yb.other_hyperfine_anomaly.6s6p_3p1.atkinson2019` (comparison omitted because isotope unspecified or composite).
- `yb.other_hyperfine_anomaly.6s6p_3p1.kawasaki2024` (comparison omitted because isotope unspecified or composite).
- `yb.other_hyperfine_anomaly.6s6p_3p2.kawasaki2024` (comparison omitted because isotope unspecified or composite).
- `yb.other_hyperfine_anomaly.6s7s_3s1.kawasaki2024` (comparison omitted because isotope unspecified or composite).
- `yb.other_line_separation.6s2_1s0-6s6p_3p1.171f3_2-173f3_2.atkinson2019` (comparison omitted because isotope unspecified or composite).
- `yb.other_magic_frequency_difference.6s2_1s0-6s6p_3p0.lemke2009` (comparison omitted because isotope unspecified or composite).
- `yb.other_polarizability_ratio.6s6p_3p0-6s2_1s0.670nm.hohn2023` (comparison omitted because isotope unspecified or composite).
- `yb.other_polarizability_ratio.6s6p_3p0-6s2_1s0.671p5nm.hohn2023` (comparison omitted because isotope unspecified or composite).
- `yb.other_polarizability_ratio.6s6p_3p0-6s2_1s0.690p1nm.hohn2023` (comparison omitted because isotope unspecified or composite).
- `yb.other_second_order_zeeman.6s2_1s0-6s6p_3p0.ono2022` (comparison omitted because isotope unspecified or composite).
- `yb.other_tensor_polarizability.5d6s_3d1.bowers1998.porsev1999` (comparison omitted because isotope unspecified or composite).
- `yb.other_tensor_polarizability.5d6s_3d2.bowers1998.porsev1999` (comparison omitted because isotope unspecified or composite).
- `yb.other_tensor_polarizability.6s6p_1p1.rinkleff1980.porsev1999` (comparison omitted because isotope unspecified or composite).
- `yb.other_tensor_polarizability.6s6p_3p1.kulina1982.porsev1999` (comparison omitted because isotope unspecified or composite).
- `yb.other_tensor_polarizability.6s6p_3p1.li1995.porsev1999` (comparison omitted because isotope unspecified or composite).
- `yb.other_tensor_polarizability.6s6p_3p1.rinkleff1980.porsev1999` (comparison omitted because isotope unspecified or composite).
- `yb.quantum_defect.6sng.delta0.niyaz2019` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `yb.quantum_defect.6sng.delta1.niyaz2019` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `yb.quantum_defect.6snh.delta0.niyaz2019` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `yb.quantum_defect.6snh.delta1.niyaz2019` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `yb.quantum_defect.6sni.delta0.niyaz2019` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `yb.quantum_defect.6sni.delta1.niyaz2019` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `yb.reduced_e1.6s2_1s0-4f13_5d6s2_j1.beloy2012` (comparison omitted because isotope unspecified or composite).
- `yb.reduced_e1.6s2_1s0-6s6p_1p1.baumann1966.porsev1999` (comparison omitted because isotope unspecified or composite).
- `yb.reduced_e1.6s2_1s0-6s6p_1p1.takasu2004.beloy2012` (comparison omitted because isotope unspecified or composite).
- `yb.reduced_e1.6s2_1s0-6s6p_3p1.baumann1966.porsev1999` (comparison omitted because isotope unspecified or composite).
- `yb.reduced_e1.6s2_1s0-6s6p_3p1.bowers1996` (comparison omitted because isotope unspecified or composite).
- `yb.reduced_e1.6s2_1s0-6s6p_3p1.bowers1998.porsev1999` (comparison omitted because isotope unspecified or composite).
- `yb.reduced_e1.6s6p_3p0-6s6d_3d1.baumann1981` (comparison omitted because isotope unspecified or composite).
- `yb.reduced_e1.6s6p_3p0-6s7s_3s1.baumann1985` (comparison omitted because isotope unspecified or composite).
- `yb.reduced_e1.6s6p_3p0-6s8s_3s1.baumann1985` (comparison omitted because isotope unspecified or composite).
- `yb.reduced_e1.6s6p_3p1-5d6s_3d1.bowers1996.porsev1999` (comparison omitted because isotope unspecified or composite).
- `yb.reduced_e1.6s6p_3p1-6s7s_1s0.bai1987.porsev1999` (comparison omitted because isotope unspecified or composite).
- `yb.transition_frequency.6s31d-6s28g.niyaz2019` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `yb.transition_frequency.6s32d-6s29g.niyaz2019` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `yb.transition_frequency.6s32d-6s29h.niyaz2019` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `yb.transition_frequency.6s32d-6s29i.niyaz2019` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `yb.transition_frequency.6s33d-6s30g.niyaz2019` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `yb.transition_frequency.6s33d-6s30h.niyaz2019` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `yb.transition_frequency.6s33d-6s30i.niyaz2019` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `yb.transition_frequency.6s34d-6s31g.niyaz2019` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `yb.transition_frequency.6s34d-6s31h.niyaz2019` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `yb.transition_frequency.6s34d-6s31i.niyaz2019` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `yb.transition_frequency.6s35d-6s32g.niyaz2019` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `yb.transition_frequency.6s35d-6s32h.niyaz2019` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `yb.transition_frequency.6s35d-6s32i.niyaz2019` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `yb.transition_frequency.6s36d-6s33g.niyaz2019` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `yb.transition_frequency.6s36d-6s33h.niyaz2019` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `yb.transition_frequency.6s36d-6s33i.niyaz2019` (comparison omitted because isotope unspecified or composite and Ritz omitted because isotope unspecified or composite).
- `yb168-170.isotope_shift.6s2_1s0-5d6s_1d2.figueroa2022` (comparison omitted because isotope-shift reference or convention unspecified).
- `yb168-170.isotope_shift.6s2_1s0-6s6p_3p0.ono2022` (comparison omitted because isotope-shift reference or convention unspecified).
- `yb168-172.isotope_shift.6s2_1s0-5d6s_1d2.figueroa2022` (comparison omitted because isotope-shift reference or convention unspecified).
- `yb168-174.isotope_shift.6s2_1s0-6s6p_3p2.ishiyama2026` (comparison omitted because isotope-shift reference or convention unspecified).
- `yb168.isotope_shift.6s2_1s0-6s6p_3p1.pandey2009.atkinson2019` (comparison omitted because isotope-shift reference or convention unspecified).
- `yb168.isotope_shift.6s2_1s0-6s6p_3p1.vanwijngaarden1994.atkinson2019` (comparison omitted because isotope-shift reference or convention unspecified).
- `yb168.isotope_shift.6s2_1s0-6s7s_3s1.kroeze2025` (comparison omitted because primary measurement unspecified).
- `yb170-172.isotope_shift.6s2_1s0-5d6s_1d2.figueroa2022` (comparison omitted because isotope-shift reference or convention unspecified).
- `yb170-174.isotope_shift.6s2_1s0-6s6p_3p0.ono2022` (comparison omitted because isotope-shift reference or convention unspecified).
- `yb170-174.isotope_shift.6s2_1s0-6s6p_3p2.ishiyama2026` (comparison omitted because isotope-shift reference or convention unspecified).
- `yb170.isotope_shift.6s2_1s0-5d6s_3d1.kroeze2025` (comparison omitted because multiple primary measurements are named).
- `yb170.isotope_shift.6s2_1s0-6s6p_3p1.atkinson2019` (comparison omitted because isotope-shift reference or convention unspecified).
- `yb170.isotope_shift.6s2_1s0-6s6p_3p1.pandey2009.atkinson2019` (comparison omitted because isotope-shift reference or convention unspecified).
- `yb170.isotope_shift.6s2_1s0-6s6p_3p1.vanwijngaarden1994.atkinson2019` (comparison omitted because isotope-shift reference or convention unspecified).
- `yb170.isotope_shift.6s2_1s0-6s7s_3s1.kroeze2025` (comparison omitted because primary measurement unspecified).
- `yb171-174.isotope_shift.6s2_1s0-6s6p_3p0.ono2022` (comparison omitted because isotope-shift reference or convention unspecified).
- `yb171-174.isotope_shift.6s2_1s0-6s6p_3p0.poli2008cipm.ono2022` (comparison omitted because isotope-shift reference or convention unspecified).
- `yb171.c6.6s75s_3s1_f3-2.ma2022` (comparison omitted because no verified labels for c6).
- `yb171.decay_rate.6s6p_3p0.xu2014.neon` (comparison omitted because total spontaneous rate or partial Einstein A unspecified).
- `yb171.g_factor.lodd_f3-2.nu33.0043773.kuroda2025` (comparison omitted because unresolved state label '|nu_Fc=1=33.0043773, l=odd (1 or 3), F=3/2>').
- `yb171.g_factor.lodd_f3-2.nu38.0640952.kuroda2025` (comparison omitted because unresolved state label '|nu_Fc=1=38.0640952, l=odd (1 or 3), F=3/2>').
- `yb171.g_factor.lodd_f3-2.nu38.9614107.kuroda2025` (comparison omitted because unresolved state label '|nu_Fc=1=38.9614107, l=odd (1 or 3), F=3/2>').
- `yb171.g_factor.lodd_f3-2.nu39.9528596.kuroda2025` (comparison omitted because unresolved state label '|nu_Fc=1=39.9528596, l=odd (1 or 3), F=3/2>').
- `yb171.g_factor.lodd_f3-2.nu40.5956832.kuroda2025` (comparison omitted because unresolved state label '|nu_Fc=1=40.5956832, l=odd (1 or 3), F=3/2>').
- `yb171.g_factor.lodd_f3-2.nu40.9285490.kuroda2025` (comparison omitted because unresolved state label '|nu_Fc=1=40.9285490, l=odd (1 or 3), F=3/2>').
- `yb171.g_factor.lodd_f3-2.nu40.9439152.kuroda2025` (comparison omitted because unresolved state label '|nu_Fc=1=40.9439152, l=odd (1 or 3), F=3/2>').
- `yb171.g_factor.lodd_f3-2.nu41.9281311.kuroda2025` (comparison omitted because unresolved state label '|nu_Fc=1=41.9281311, l=odd (1 or 3), F=3/2>').
- `yb171.g_factor.lodd_f3-2.nu41.9348011.kuroda2025` (comparison omitted because unresolved state label '|nu_Fc=1=41.9348011, l=odd (1 or 3), F=3/2>').
- `yb171.g_factor.lodd_f3-2.nu42.9234523.kuroda2025` (comparison omitted because unresolved state label '|nu_Fc=1=42.9234523, l=odd (1 or 3), F=3/2>').
- `yb171.g_factor.lodd_f3-2.nu42.9294755.kuroda2025` (comparison omitted because unresolved state label '|nu_Fc=1=42.9294755, l=odd (1 or 3), F=3/2>').
- `yb171.g_factor.lodd_f3-2.nu43.9134669.kuroda2025` (comparison omitted because unresolved state label '|nu_Fc=1=43.9134669, l=odd (1 or 3), F=3/2>').
- `yb171.g_factor.lodd_f3-2.nu43.9289701.kuroda2025` (comparison omitted because unresolved state label '|nu_Fc=1=43.9289701, l=odd (1 or 3), F=3/2>').
- `yb171.g_factor.lodd_f3-2.nu44.9026075.kuroda2025` (comparison omitted because unresolved state label '|nu_Fc=1=44.9026075, l=odd (1 or 3), F=3/2>').
- `yb171.g_factor.lodd_f3-2.nu44.9288390.kuroda2025` (comparison omitted because unresolved state label '|nu_Fc=1=44.9288390, l=odd (1 or 3), F=3/2>').
- `yb171.g_factor.lodd_f3-2.nu45.8911736.kuroda2025` (comparison omitted because unresolved state label '|nu_Fc=1=45.8911736, l=odd (1 or 3), F=3/2>').
- `yb171.g_factor.lodd_f3-2.nu45.9287697.kuroda2025` (comparison omitted because unresolved state label '|nu_Fc=1=45.9287697, l=odd (1 or 3), F=3/2>').
- `yb171.g_factor.lodd_f3-2.nu46.8791932.kuroda2025` (comparison omitted because unresolved state label '|nu_Fc=1=46.8791932, l=odd (1 or 3), F=3/2>').
- `yb171.g_factor.lodd_f3-2.nu47.0609622.kuroda2025` (comparison omitted because unresolved state label '|nu_Fc=1=47.0609622, l=odd (1 or 3), F=3/2>').
- `yb171.g_factor.lodd_f3-2.nu47.4360563.kuroda2025` (comparison omitted because unresolved state label '|nu_Fc=1=47.4360563, l=odd (1 or 3), F=3/2>').
- `yb171.g_factor.lodd_f3-2.nu47.9286853.kuroda2025` (comparison omitted because unresolved state label '|nu_Fc=1=47.9286853, l=odd (1 or 3), F=3/2>').
- `yb171.g_factor.lodd_f3-2.nu55.7457441.kuroda2025` (comparison omitted because unresolved state label '|nu_Fc=1=55.7457441, l=odd (1 or 3), F=3/2>').
- `yb171.g_factor.lodd_f3-2.nu56.0590918.kuroda2025` (comparison omitted because unresolved state label '|nu_Fc=1=56.0590918, l=odd (1 or 3), F=3/2>').
- `yb171.g_factor.lodd_f3-2.nu56.9284992.kuroda2025` (comparison omitted because unresolved state label '|nu_Fc=1=56.9284992, l=odd (1 or 3), F=3/2>').
- `yb171.g_factor.lodd_f5-2.nu37.9365633.kuroda2025` (comparison omitted because unresolved state label '|nu_Fc=1=37.9365633, l=odd (1 or 3), F=5/2>').
- `yb171.g_factor.lodd_f5-2.nu40.0792597.kuroda2025` (comparison omitted because unresolved state label '|nu_Fc=1=40.0792597, l=odd (1 or 3), F=5/2>').
- `yb171.g_factor.lodd_f5-2.nu40.8508844.kuroda2025` (comparison omitted because unresolved state label '|nu_Fc=1=40.8508844, l=odd (1 or 3), F=5/2>').
- `yb171.g_factor.lodd_f5-2.nu41.6750499.kuroda2025` (comparison omitted because unresolved state label '|nu_Fc=1=41.6750499, l=odd (1 or 3), F=5/2>').
- `yb171.g_factor.lodd_f5-2.nu41.9356366.kuroda2025` (comparison omitted because unresolved state label '|nu_Fc=1=41.9356366, l=odd (1 or 3), F=5/2>').
- `yb171.g_factor.lodd_f5-2.nu43.6621221.kuroda2025` (comparison omitted because unresolved state label '|nu_Fc=1=43.6621221, l=odd (1 or 3), F=5/2>').
- `yb171.g_factor.lodd_f5-2.nu43.8370847.kuroda2025` (comparison omitted because unresolved state label '|nu_Fc=1=43.8370847, l=odd (1 or 3), F=5/2>').
- `yb171.g_factor.lodd_f5-2.nu43.9353117.kuroda2025` (comparison omitted because unresolved state label '|nu_Fc=1=43.9353117, l=odd (1 or 3), F=5/2>').
- `yb171.g_factor.lodd_f5-2.nu46.6384759.kuroda2025` (comparison omitted because unresolved state label '|nu_Fc=1=46.6384759, l=odd (1 or 3), F=5/2>').
- `yb171.g_factor.lodd_f5-2.nu47.8200539.kuroda2025` (comparison omitted because unresolved state label '|nu_Fc=1=47.8200539, l=odd (1 or 3), F=5/2>').
- `yb171.g_factor.lodd_f5-2.nu49.9346386.kuroda2025` (comparison omitted because unresolved state label '|nu_Fc=1=49.9346386, l=odd (1 or 3), F=5/2>').
- `yb171.g_factor.lodd_f5-2.nu51.5857859.kuroda2025` (comparison omitted because unresolved state label '|nu_Fc=1=51.5857859, l=odd (1 or 3), F=5/2>').
- `yb171.g_factor.lodd_f5-2.nu51.8054911.kuroda2025` (comparison omitted because unresolved state label '|nu_Fc=1=51.8054911, l=odd (1 or 3), F=5/2>').
- `yb171.g_factor.lodd_f5-2.nu55.5305637.kuroda2025` (comparison omitted because unresolved state label '|nu_Fc=1=55.5305637, l=odd (1 or 3), F=5/2>').
- `yb171.g_factor.lodd_f5-2.nu55.7935270.kuroda2025` (comparison omitted because unresolved state label '|nu_Fc=1=55.7935270, l=odd (1 or 3), F=5/2>').
- `yb171.g_factor.lodd_f5-2.nu62.4052777.kuroda2025` (comparison omitted because unresolved state label '|nu_Fc=1=62.4052777, l=odd (1 or 3), F=5/2>').
- `yb171.g_factor.lodd_f5-2.nu62.7770959.kuroda2025` (comparison omitted because unresolved state label '|nu_Fc=1=62.7770959, l=odd (1 or 3), F=5/2>').
- `yb171.g_factor.lodd_f5-2.nu62.9338935.kuroda2025` (comparison omitted because unresolved state label '|nu_Fc=1=62.9338935, l=odd (1 or 3), F=5/2>').
- `yb171.g_factor.lodd_f5-2.nu73.0758403.kuroda2025` (comparison omitted because unresolved state label '|nu_Fc=1=73.0758403, l=odd (1 or 3), F=5/2>').
- `yb171.g_factor.lodd_f5-2.nu73.1365777.kuroda2025` (comparison omitted because unresolved state label '|nu_Fc=1=73.1365777, l=odd (1 or 3), F=5/2>').
- `yb171.g_factor.lodd_f5-2.nu74.0757528.kuroda2025` (comparison omitted because unresolved state label '|nu_Fc=1=74.0757528, l=odd (1 or 3), F=5/2>').
- `yb171.g_factor.lodd_f5-2.nu74.1082585.kuroda2025` (comparison omitted because unresolved state label '|nu_Fc=1=74.1082585, l=odd (1 or 3), F=5/2>').
- `yb171.g_factor.lodd_f5-2.nu75.0750680.kuroda2025` (comparison omitted because unresolved state label '|nu_Fc=1=75.0750680, l=odd (1 or 3), F=5/2>').
- `yb171.g_factor.lodd_f5-2.nu75.0800529.kuroda2025` (comparison omitted because unresolved state label '|nu_Fc=1=75.0800529, l=odd (1 or 3), F=5/2>').
- `yb171.g_factor.lodd_f5-2.nu76.0758916.kuroda2025` (comparison omitted because unresolved state label '|nu_Fc=1=76.0758916, l=odd (1 or 3), F=5/2>').
- `yb171.g_factor.lodd_f5-2.nu77.0757889.kuroda2025` (comparison omitted because unresolved state label '|nu_Fc=1=77.0757889, l=odd (1 or 3), F=5/2>').
- `yb171.hyperfine_constant.5d6s_3d1.a.kroeze2025` (comparison omitted because primary measurement unspecified).
- `yb171.hyperfine_constant.6s6p_1p1.a.kroeze2025` (comparison omitted because primary measurement unspecified).
- `yb171.hyperfine_constant.6s6p_3p1.a.kroeze2025` (comparison omitted because primary measurement unspecified).
- `yb171.hyperfine_constant.6s6p_3p2.a.kroeze2025` (comparison omitted because primary measurement unspecified).
- `yb171.hyperfine_constant.6s7s_3s1.a.kroeze2025` (comparison omitted because primary measurement unspecified).
- `yb171.ionization_energy.6s2_1s0.kroeze2025` (comparison omitted because primary measurement unspecified).
- `yb171.isotope_shift.6s2_1s0-5d6s_3d1.kroeze2025` (comparison omitted because multiple primary measurements are named).
- `yb171.isotope_shift.6s2_1s0-6s6p_3p1.cg.atkinson2019` (comparison omitted because isotope-shift reference or convention unspecified).
- `yb171.isotope_shift.6s2_1s0-6s6p_3p1.cg.pandey2009.atkinson2019` (comparison omitted because isotope-shift reference or convention unspecified).
- `yb171.isotope_shift.6s2_1s0-6s7s_3s1.kroeze2025` (comparison omitted because primary measurement unspecified).
- `yb171.level_energy.d_f3-2.nu108.2851572.peper2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.level_energy.d_f3-2.nu120.2851607.peper2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.level_energy.d_f3-2.nu30.1979349.peper2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.level_energy.d_f3-2.nu33.2870262.peper2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.level_energy.d_f3-2.nu37.2865448.peper2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.level_energy.d_f3-2.nu42.2861525.peper2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.level_energy.d_f3-2.nu48.0369755.peper2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.level_energy.d_f3-2.nu53.9472525.peper2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.level_energy.d_f3-2.nu59.8356318.peper2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.level_energy.d_f3-2.nu65.2853303.peper2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.level_energy.d_f3-2.nu70.5667202.peper2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.level_energy.d_f3-2.nu75.4142054.peper2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.level_energy.d_f3-2.nu84.2855291.peper2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.level_energy.d_f3-2.nu95.2850329.peper2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.level_energy.d_f5-2.nu103.1033074.peper2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.level_energy.d_f5-2.nu109.6520011.peper2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.level_energy.d_f5-2.nu117.2809751.peper2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.level_energy.d_f5-2.nu30.2221074.peper2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.level_energy.d_f5-2.nu37.1768992.peper2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.level_energy.d_f5-2.nu44.1104621.peper2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.level_energy.d_f5-2.nu51.0193437.peper2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.level_energy.d_f5-2.nu57.2810347.peper2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.level_energy.d_f5-2.nu64.2808809.peper2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.level_energy.d_f5-2.nu71.2807022.peper2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.level_energy.d_f5-2.nu78.3374854.peper2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.level_energy.d_f5-2.nu85.2810452.peper2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.level_energy.d_f5-2.nu92.2807596.peper2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.level_energy.d_f5-2.nu97.2804680.peper2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.level_energy.s_f1-2.nu107.1548531.peper2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.level_energy.s_f1-2.nu112.7840452.peper2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.level_energy.s_f1-2.nu120.1256365.peper2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.level_energy.s_f1-2.nu26.7220724.peper2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.level_energy.s_f1-2.nu32.5092738.peper2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.level_energy.s_f1-2.nu38.4704128.peper2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.level_energy.s_f1-2.nu43.7012692.peper2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.level_energy.s_f1-2.nu49.3570751.peper2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.level_energy.s_f1-2.nu59.6855734.peper2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.level_energy.s_f1-2.nu65.0688651.peper2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.level_energy.s_f1-2.nu70.6688628.peper2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.level_energy.s_f1-2.nu76.6310624.peper2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.level_energy.s_f1-2.nu82.7043100.peper2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.level_energy.s_f1-2.nu88.2450112.peper2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.level_energy.s_f1-2.nu93.9743364.peper2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.level_energy.s_f1-2.nu99.7332930.peper2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.lifetime.6s6p_3p0.kroeze2025` (comparison omitted because multiple primary measurements are named).
- `yb171.lifetime.s_f1-2.nu54.28.peper2025` (comparison omitted because unresolved state label '|nu=54.28, L=0, F=1/2> (triplet-connected)').
- `yb171.magic_wavelength.6s2_1s0-6s6p_3p0.brown2017.nuzero` (comparison omitted because unverified unit 'MHz').
- `yb171.magic_wavelength.6s2_1s0-6s6p_3p0.lemke2009` (comparison omitted because wavelength crossing, optical convention or medium conditions unspecified).
- `yb171.magic_wavelength.6s2_1s0-6s6p_3p0.nemitz2016` (comparison omitted because unverified unit 'MHz, offset from 394 798 000 MHz').
- `yb171.magic_wavelength.6s2_1s0-6s6p_3p0.nemitz2019.e1` (comparison omitted because unverified unit 'MHz, offset from 394 798 000 MHz').
- `yb171.magic_wavelength.6s2_1s0-6s6p_3p0.nemitz2019.nuzero` (comparison omitted because unverified unit 'MHz').
- `yb171.other_alpha0.6s2_1s0-6s6p_3p0.nemitz2019` (comparison omitted because no verified labels for other:light_shift_slope).
- `yb171.other_alphaqm.6s2_1s0-6s6p_3p0.nemitz2019` (comparison omitted because no verified labels for other:m1e2_light_shift_coefficient).
- `yb171.other_blockade_radius.6s75s_3s1.ma2022` (comparison omitted because no verified labels for other:blockade_radius).
- `yb171.other_dalpha_dnu.6s2_1s0-6s6p_3p0.brown2017` (comparison omitted because no verified labels for other:light_shift_slope).
- `yb171.other_dalphaqm.6s2_1s0-6s6p_3p0.nemitz2016` (comparison omitted because no verified labels for other:m1e2_light_shift_coefficient).
- `yb171.other_dbeta.6s2_1s0-6s6p_3p0.nemitz2016` (comparison omitted because no verified labels for other:hyperpolarizability).
- `yb171.other_ddalpha_dnu.6s2_1s0-6s6p_3p0.nemitz2016` (comparison omitted because no verified labels for other:light_shift_slope).
- `yb171.other_hyperpolarizability.6s2_1s0-6s6p_3p0.brown2017` (comparison omitted because no verified labels for other:hyperpolarizability_fit_coefficient).
- `yb171.other_hyperpolarizability.6s2_1s0-6s6p_3p0.nemitz2019` (comparison omitted because no verified labels for other:hyperpolarizability).
- `yb171.other_lattice_quenching.6s6p_3p0.siegel2024` (comparison omitted because no verified labels for other:lattice_quenching_rate).
- `yb171.other_operational_magic.6s2_1s0-6s6p_3p0.brown2017` (comparison omitted because no verified labels for other:operational_magic_offset).
- `yb171.other_second_order_zeeman.6s2_1s0-6s6p_3p0.lemke2009` (comparison omitted because no verified labels for other:second_order_zeeman_coefficient).
- `yb171.other_stark_shift.s_f1-2.nu64.0916080.peper2025` (comparison omitted because no verified labels for other:stark_shift).
- `yb171.other_stark_shift.s_f1-2.nu65.6785389.peper2025` (comparison omitted because no verified labels for other:stark_shift).
- `yb171.other_stark_shift.s_f1-2.nu66.6770495.peper2025` (comparison omitted because no verified labels for other:stark_shift).
- `yb171.other_stark_shift.s_f1-2.nu67.6753964.peper2025` (comparison omitted because no verified labels for other:stark_shift).
- `yb171.other_zeeman.6s6p_3p0.kroeze2025` (comparison omitted because no verified labels for other:linear_zeeman_coefficient).
- `yb171.reduced_e1.6s2_1s0-6s6p_3p1.beloy2012` (comparison omitted because reduced matrix element normalization unspecified).
- `yb171.stark_polarizability.d_f3-2.nu29.2877938.mf1-2.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb171.stark_polarizability.d_f3-2.nu31.2873408.mf1-2.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb171.stark_polarizability.d_f3-2.nu31.2873408.mf3-2.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb171.stark_polarizability.d_f3-2.nu33.2870187.mf1-2.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb171.stark_polarizability.d_f3-2.nu33.2870187.mf3-2.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb171.stark_polarizability.d_f3-2.nu35.2867706.mf1-2.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb171.stark_polarizability.d_f3-2.nu35.2867706.mf3-2.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb171.stark_polarizability.d_f3-2.nu39.2864065.mf1-2.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb171.stark_polarizability.d_f3-2.nu39.2864065.mf3-2.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb171.stark_polarizability.d_f3-2.nu40.2863344.mf1-2.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb171.stark_polarizability.d_f3-2.nu40.2863344.mf3-2.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb171.stark_polarizability.d_f3-2.nu41.2862680.mf1-2.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb171.stark_polarizability.d_f3-2.nu41.2862680.mf3-2.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb171.stark_polarizability.d_f3-2.nu42.2862067.mf1-2.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb171.stark_polarizability.d_f3-2.nu42.2862067.mf3-2.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb171.stark_polarizability.d_f3-2.nu43.2861499.mf1-2.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb171.stark_polarizability.d_f3-2.nu43.2861499.mf3-2.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb171.stark_polarizability.d_f3-2.nu44.2860971.mf1-2.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb171.stark_polarizability.d_f3-2.nu44.2860971.mf3-2.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb171.stark_polarizability.d_f3-2.nu45.2860479.mf1-2.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb171.stark_polarizability.d_f3-2.nu45.2860479.mf3-2.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb171.stark_polarizability.d_f3-2.nu46.2860020.mf3-2.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb171.stark_polarizability.d_f3-2.nu47.2859589.mf1-2.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb171.stark_polarizability.d_f3-2.nu47.2859589.mf3-2.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb171.stark_polarizability.d_f3-2.nu48.2859185.mf1-2.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb171.stark_polarizability.d_f3-2.nu48.2859185.mf3-2.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb171.stark_polarizability.d_f5-2.nu27.2840767.mf1-2.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb171.stark_polarizability.d_f5-2.nu30.2830568.mf1-2.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb171.stark_polarizability.d_f5-2.nu30.2830568.mf3-2.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb171.stark_polarizability.d_f5-2.nu33.2824685.mf1-2.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb171.stark_polarizability.d_f5-2.nu33.2824685.mf3-2.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb171.stark_polarizability.d_f5-2.nu33.2824685.mf5-2.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb171.stark_polarizability.d_f5-2.nu36.2820774.mf1-2.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb171.stark_polarizability.d_f5-2.nu36.2820774.mf3-2.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb171.stark_polarizability.d_f5-2.nu36.2820774.mf5-2.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb171.stark_polarizability.d_f5-2.nu39.2818018.mf1-2.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb171.stark_polarizability.d_f5-2.nu39.2818018.mf3-2.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb171.stark_polarizability.d_f5-2.nu39.2818018.mf5-2.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb171.stark_polarizability.d_f5-2.nu42.2815999.mf1-2.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb171.stark_polarizability.d_f5-2.nu42.2815999.mf3-2.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb171.stark_polarizability.d_f5-2.nu42.2815999.mf5-2.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb171.stark_polarizability.d_f5-2.nu45.2814471.mf1-2.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb171.stark_polarizability.d_f5-2.nu45.2814471.mf3-2.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb171.stark_polarizability.d_f5-2.nu45.2814471.mf5-2.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb171.stark_polarizability.d_f5-2.nu48.2813279.mf1-2.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb171.stark_polarizability.d_f5-2.nu48.2813279.mf3-2.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb171.transition_frequency.6s2_1s0-4f13_5d6s2_j2_f3_2.kawasaki2023.kawasaki2024` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.transition_frequency.6s2_1s0-4f13_5d6s2_j2_f5_2.kawasaki2023.kawasaki2024` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.transition_frequency.6s2_1s0-6s6p_1p1.kroeze2025` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `yb171.transition_frequency.6s2_1s0-6s6p_1p1_f3_2.enomoto2016.kleinert2016` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.transition_frequency.6s2_1s0-6s6p_1p1_f3_2.kleinert2016` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.transition_frequency.6s2_1s0-6s6p_3p0.hoyt2005` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.transition_frequency.6s2_1s0-6s6p_3p1.kroeze2025` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `yb171.transition_frequency.6s2_1s0-6s6p_3p2.kroeze2025` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `yb171.transition_frequency.6s2_1s0-6s75s_3s1_f3-2.ma2022` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.transition_frequency.6s6p_3p0-5d6s_3d1.kroeze2025` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `yb171.transition_frequency.6s6p_3p0-6s7s_3s1.kroeze2025` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `yb171.transition_frequency.6s6p_3p2-6s7s_3s1.kroeze2025` (comparison omitted because hyperfine centroid or component unspecified and Ritz omitted because hyperfine centroid or component unspecified).
- `yb171.transition_frequency.d_f5-2.nu42.2815828-s_f3-2.nu43.5614817.peper2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.transition_frequency.d_f5-2.nu43.2815256-s_f3-2.nu44.5614339.peper2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.transition_frequency.l2_f5-2.nu30.2830951-lodd_f5-2.nu29.7236865.kuroda2025` (comparison omitted because unresolved state label '|nu_Fc=1=29.7236865, l=odd (1 or 3), F=5/2>' and Ritz omitted because unresolved state label '|nu_Fc=1=29.7236865, l=odd (1 or 3), F=5/2>').
- `yb171.transition_frequency.l2_f5-2.nu31.2828519-l3_f7-2.nu30.8850837.kuroda2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.transition_frequency.l2_f5-2.nu32.2826465-l3_f7-2.nu32.9406224.kuroda2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.transition_frequency.l2_f5-2.nu34.2823173-lodd_f5-2.nu33.7108892.kuroda2025` (comparison omitted because unresolved state label '|nu_Fc=1=33.7108892, l=odd (1 or 3), F=5/2>' and Ritz omitted because unresolved state label '|nu_Fc=1=33.7108892, l=odd (1 or 3), F=5/2>').
- `yb171.transition_frequency.l2_f5-2.nu35.2821834-lodd_f5-2.nu35.9372538.kuroda2025` (comparison omitted because unresolved state label '|nu_Fc=1=35.9372538, l=odd (1 or 3), F=5/2>' and Ritz omitted because unresolved state label '|nu_Fc=1=35.9372538, l=odd (1 or 3), F=5/2>').
- `yb171.transition_frequency.l2_f5-2.nu36.2820652-l3_f7-2.nu35.7003420.kuroda2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.transition_frequency.l2_f5-2.nu36.2820652-l4_f5-2.nu34.9739907.kuroda2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.transition_frequency.l2_f5-2.nu36.2820652-l4_f7-2.nu34.8924287.kuroda2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.transition_frequency.l2_f5-2.nu36.2820652-l4_f7-2.nu34.9742708.kuroda2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.transition_frequency.l2_f5-2.nu36.2820652-l4_f9-2.nu34.8924458.kuroda2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.transition_frequency.l2_f5-2.nu36.2820652-l4_f9-2.nu34.9746256.kuroda2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.transition_frequency.l2_f5-2.nu37.2819603-l3_f7-2.nu37.9374692.kuroda2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.transition_frequency.l2_f5-2.nu39.2817828-l4_f5-2.nu37.9739744.kuroda2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.transition_frequency.l2_f5-2.nu39.2817828-l4_f7-2.nu37.9738150.kuroda2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.transition_frequency.l2_f5-2.nu39.2817828-l4_f9-2.nu37.9742421.kuroda2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.transition_frequency.l2_f5-2.nu39.2817828-lodd_f3-2.nu37.9288214.kuroda2025` (comparison omitted because unresolved state label '|nu_Fc=1=37.9288214, l=odd (1 or 3), F=3/2>' and Ritz omitted because unresolved state label '|nu_Fc=1=37.9288214, l=odd (1 or 3), F=3/2>').
- `yb171.transition_frequency.l2_f5-2.nu39.2817828-lodd_f5-2.nu40.8508844.kuroda2025` (comparison omitted because unresolved state label '|nu_Fc=1=40.8508844, l=odd (1 or 3), F=5/2>' and Ritz omitted because unresolved state label '|nu_Fc=1=40.8508844, l=odd (1 or 3), F=5/2>').
- `yb171.transition_frequency.l2_f5-2.nu40.2817072-l3_f7-2.nu41.6696716.kuroda2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.transition_frequency.l2_f5-2.nu40.2817072-lodd_f3-2.nu38.9287576.kuroda2025` (comparison omitted because unresolved state label '|nu_Fc=1=38.9287576, l=odd (1 or 3), F=3/2>' and Ritz omitted because unresolved state label '|nu_Fc=1=38.9287576, l=odd (1 or 3), F=3/2>').
- `yb171.transition_frequency.l2_f5-2.nu40.2817072-lodd_f3-2.nu41.9348011.kuroda2025` (comparison omitted because unresolved state label '|nu_Fc=1=41.9348011, l=odd (1 or 3), F=3/2>' and Ritz omitted because unresolved state label '|nu_Fc=1=41.9348011, l=odd (1 or 3), F=3/2>').
- `yb171.transition_frequency.l2_f5-2.nu41.2523228-lodd_f3-2.nu42.9294755.kuroda2025` (comparison omitted because unresolved state label '|nu_Fc=1=42.9294755, l=odd (1 or 3), F=3/2>' and Ritz omitted because unresolved state label '|nu_Fc=1=42.9294755, l=odd (1 or 3), F=3/2>').
- `yb171.transition_frequency.l2_f5-2.nu42.2815767-l4_f5-2.nu40.9739616.kuroda2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.transition_frequency.l2_f5-2.nu42.2815767-l4_f7-2.nu40.9738020.kuroda2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.transition_frequency.l2_f5-2.nu42.2815767-l4_f9-2.nu40.9742257.kuroda2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.transition_frequency.l2_f5-2.nu42.2815767-lodd_f3-2.nu43.9289701.kuroda2025` (comparison omitted because unresolved state label '|nu_Fc=1=43.9289701, l=odd (1 or 3), F=3/2>' and Ritz omitted because unresolved state label '|nu_Fc=1=43.9289701, l=odd (1 or 3), F=3/2>').
- `yb171.transition_frequency.l2_f5-2.nu44.2522700-l3_f7-2.nu45.6399140.kuroda2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.transition_frequency.l2_f5-2.nu45.2814210-l3_f7-2.nu46.9350276.kuroda2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.transition_frequency.l2_f5-2.nu45.2814210-l4_f7-2.nu42.9737948.kuroda2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.transition_frequency.l2_f5-2.nu45.2814210-l4_f9-2.nu42.9742167.kuroda2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.transition_frequency.l2_f5-2.nu45.2814210-lodd_f5-2.nu44.0784706.kuroda2025` (comparison omitted because unresolved state label '|nu_Fc=1=44.0784706, l=odd (1 or 3), F=5/2>' and Ritz omitted because unresolved state label '|nu_Fc=1=44.0784706, l=odd (1 or 3), F=5/2>').
- `yb171.transition_frequency.l2_f5-2.nu46.2813773-lodd_f3-2.nu47.9286853.kuroda2025` (comparison omitted because unresolved state label '|nu_Fc=1=47.9286853, l=odd (1 or 3), F=3/2>' and Ritz omitted because unresolved state label '|nu_Fc=1=47.9286853, l=odd (1 or 3), F=3/2>').
- `yb171.transition_frequency.l2_f5-2.nu46.2813773-lodd_f5-2.nu47.8200539.kuroda2025` (comparison omitted because unresolved state label '|nu_Fc=1=47.8200539, l=odd (1 or 3), F=5/2>' and Ritz omitted because unresolved state label '|nu_Fc=1=47.8200539, l=odd (1 or 3), F=5/2>').
- `yb171.transition_frequency.l2_f5-2.nu48.2812995-l3_f7-2.nu50.8068865.kuroda2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.transition_frequency.l2_f5-2.nu48.2812995-l4_f7-2.nu45.9737858.kuroda2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.transition_frequency.l2_f5-2.nu48.2812995-l4_f9-2.nu45.9745851.kuroda2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.transition_frequency.l2_f5-2.nu48.2812995-lodd_f3-2.nu50.9286044.kuroda2025` (comparison omitted because unresolved state label '|nu_Fc=1=50.9286044, l=odd (1 or 3), F=3/2>' and Ritz omitted because unresolved state label '|nu_Fc=1=50.9286044, l=odd (1 or 3), F=3/2>').
- `yb171.transition_frequency.l2_f5-2.nu49.2812647-lodd_f3-2.nu46.9287222.kuroda2025` (comparison omitted because unresolved state label '|nu_Fc=1=46.9287222, l=odd (1 or 3), F=3/2>' and Ritz omitted because unresolved state label '|nu_Fc=1=46.9287222, l=odd (1 or 3), F=3/2>').
- `yb171.transition_frequency.l2_f5-2.nu54.2811206-lodd_f5-2.nu51.8054911.kuroda2025` (comparison omitted because unresolved state label '|nu_Fc=1=51.8054911, l=odd (1 or 3), F=5/2>' and Ritz omitted because unresolved state label '|nu_Fc=1=51.8054911, l=odd (1 or 3), F=5/2>').
- `yb171.transition_frequency.l2_f5-2.nu55.2810962-l3_f7-2.nu57.9337365.kuroda2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.transition_frequency.l2_f5-2.nu55.2810962-lodd_f3-2.nu57.9284857.kuroda2025` (comparison omitted because unresolved state label '|nu_Fc=1=57.9284857, l=odd (1 or 3), F=3/2>' and Ritz omitted because unresolved state label '|nu_Fc=1=57.9284857, l=odd (1 or 3), F=3/2>').
- `yb171.transition_frequency.l2_f5-2.nu55.2810962-lodd_f5-2.nu58.4813282.kuroda2025` (comparison omitted because unresolved state label '|nu_Fc=1=58.4813282, l=odd (1 or 3), F=5/2>' and Ritz omitted because unresolved state label '|nu_Fc=1=58.4813282, l=odd (1 or 3), F=5/2>').
- `yb171.transition_frequency.l2_f5-2.nu65.2808887-l3_f7-2.nu70.9328247.kuroda2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.transition_frequency.l2_f5-2.nu65.2808887-lodd_f3-2.nu69.9283674.kuroda2025` (comparison omitted because unresolved state label '|nu_Fc=1=69.9283674, l=odd (1 or 3), F=3/2>' and Ritz omitted because unresolved state label '|nu_Fc=1=69.9283674, l=odd (1 or 3), F=3/2>').
- `yb171.transition_frequency.l2_f5-2.nu65.2808887-lodd_f5-2.nu70.9336134.kuroda2025` (comparison omitted because unresolved state label '|nu_Fc=1=70.9336134, l=odd (1 or 3), F=5/2>' and Ritz omitted because unresolved state label '|nu_Fc=1=70.9336134, l=odd (1 or 3), F=5/2>').
- `yb171.transition_frequency.l2_f5-2.nu68.2808237-lodd_f5-2.nu77.0757889.kuroda2025` (comparison omitted because unresolved state label '|nu_Fc=1=77.0757889, l=odd (1 or 3), F=5/2>' and Ritz omitted because unresolved state label '|nu_Fc=1=77.0757889, l=odd (1 or 3), F=5/2>').
- `yb171.transition_frequency.s_f1-2.nu27.7206406-p_f1-2.nu28.0560523.peper2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.transition_frequency.s_f1-2.nu27.7206406-p_f3-2.nu28.0307908.peper2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.transition_frequency.s_f1-2.nu32.7140304-p_f1-2.nu33.0502594.peper2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.transition_frequency.s_f1-2.nu33.7127811-p_f3-2.nu32.8005012.peper2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.transition_frequency.s_f1-2.nu35.7103372-p_f1-2.nu35.4386363.peper2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.transition_frequency.s_f1-2.nu35.7103372-p_f3-2.nu34.7547035.peper2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.transition_frequency.s_f1-2.nu36.7091415-p_f3-2.nu36.9772711.peper2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.transition_frequency.s_f1-2.nu37.7079633-p_f1-2.nu38.0434931.peper2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.transition_frequency.s_f1-2.nu37.7079633-p_f3-2.nu38.6500458.peper2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.transition_frequency.s_f1-2.nu39.7056598-p_f1-2.nu40.5374385.peper2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.transition_frequency.s_f1-2.nu39.7056598-p_f3-2.nu40.5956930.peper2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.transition_frequency.s_f1-2.nu41.7034283-s_f3-2.nu42.5615357.peper2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.transition_frequency.s_f1-2.nu42.7023397-p_f1-2.nu43.3347572.peper2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.transition_frequency.s_f1-2.nu42.7023397-p_f3-2.nu43.0621619.peper2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.transition_frequency.s_f1-2.nu44.7002163-p_f1-2.nu45.2984995.peper2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.transition_frequency.s_f1-2.nu45.6991806-p_f3-2.nu46.0612539.peper2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.transition_frequency.s_f1-2.nu46.6981613-p_f1-2.nu47.2593707.peper2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.transition_frequency.s_f1-2.nu46.6981613-p_f3-2.nu48.0607306.peper2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.transition_frequency.s_f1-2.nu48.6961678-p_f1-2.nu49.2212676.peper2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.transition_frequency.s_f1-2.nu48.6961678-p_f3-2.nu50.3885434.peper2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.transition_frequency.s_f1-2.nu50.6942249-p_f1-2.nu51.3828638.peper2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.transition_frequency.s_f1-2.nu51.6932679-p_f3-2.nu53.3515758.peper2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.transition_frequency.s_f1-2.nu53.6913712-p_f1-2.nu55.1361553.peper2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.transition_frequency.s_f1-2.nu58.6865772-p_f3-2.nu60.0584707.peper2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.transition_frequency.s_f1-2.nu59.6855734-p_f1-2.nu60.8342455.peper2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.transition_frequency.s_f1-2.nu61.6834680-p_f1-2.nu63.3401043.peper2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.transition_frequency.s_f1-2.nu61.6834680-p_f3-2.nu63.0580502.peper2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.transition_frequency.s_f1-2.nu63.6811634-p_f1-2.nu65.3352055.peper2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.transition_frequency.s_f1-2.nu63.6811634-p_f3-2.nu65.0577851.peper2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.transition_frequency.s_f1-2.nu64.6799012-p_f1-2.nu67.0812637.peper2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171.transition_frequency.s_f1-2.nu64.6799012-p_f3-2.nu67.0575256.peper2025` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb171f12_12.isotope_shift.6s2_1s0-6s6p_3p1.atkinson2019` (comparison omitted because isotope-shift reference or convention unspecified).
- `yb171f12_12.isotope_shift.6s2_1s0-6s6p_3p1.pandey2009.atkinson2019` (comparison omitted because isotope-shift reference or convention unspecified).
- `yb171f12_12.isotope_shift.6s2_1s0-6s6p_3p1.vanwijngaarden1994.atkinson2019` (comparison omitted because isotope-shift reference or convention unspecified).
- `yb171f12_32.isotope_shift.6s2_1s0-6s6p_3p1.atkinson2019` (comparison omitted because isotope-shift reference or convention unspecified).
- `yb171f12_32.isotope_shift.6s2_1s0-6s6p_3p1.pandey2009.atkinson2019` (comparison omitted because isotope-shift reference or convention unspecified).
- `yb171f12_32.isotope_shift.6s2_1s0-6s6p_3p1.vanwijngaarden1994.atkinson2019` (comparison omitted because isotope-shift reference or convention unspecified).
- `yb172-174.isotope_shift.6s2_1s0-5d6s_1d2.figueroa2022` (comparison omitted because isotope-shift reference or convention unspecified).
- `yb172-174.isotope_shift.6s2_1s0-6s6p_3p0.ono2022` (comparison omitted because isotope-shift reference or convention unspecified).
- `yb172-174.isotope_shift.6s2_1s0-6s6p_3p2.ishiyama2026` (comparison omitted because isotope-shift reference or convention unspecified).
- `yb172-176.isotope_shift.6s2_1s0-5d6s_1d2.figueroa2022` (comparison omitted because isotope-shift reference or convention unspecified).
- `yb172.isotope_shift.6s2_1s0-5d6s_3d1.kroeze2025` (comparison omitted because multiple primary measurements are named).
- `yb172.isotope_shift.6s2_1s0-6s6p_3p1.atkinson2019` (comparison omitted because isotope-shift reference or convention unspecified).
- `yb172.isotope_shift.6s2_1s0-6s6p_3p1.pandey2009.atkinson2019` (comparison omitted because isotope-shift reference or convention unspecified).
- `yb172.isotope_shift.6s2_1s0-6s6p_3p1.vanwijngaarden1994.atkinson2019` (comparison omitted because isotope-shift reference or convention unspecified).
- `yb172.isotope_shift.6s2_1s0-6s7s_3s1.kroeze2025` (comparison omitted because primary measurement unspecified).
- `yb173.isotope_shift.6s2_1s0-5d6s_3d1.kroeze2025` (comparison omitted because multiple primary measurements are named).
- `yb173.isotope_shift.6s2_1s0-6s6p_3p1.cg.atkinson2019` (comparison omitted because isotope-shift reference or convention unspecified).
- `yb173.isotope_shift.6s2_1s0-6s6p_3p1.cg.pandey2009.atkinson2019` (comparison omitted because isotope-shift reference or convention unspecified).
- `yb173.isotope_shift.6s2_1s0-6s7s_3s1.kroeze2025` (comparison omitted because primary measurement unspecified).
- `yb173.transition_frequency.6s2_1s0-4f13_5d6s2_j2_f1_2.kawasaki2024` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb173.transition_frequency.6s2_1s0-4f13_5d6s2_j2_f3_2.kawasaki2024` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb173.transition_frequency.6s2_1s0-4f13_5d6s2_j2_f5_2.kawasaki2024` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb173.transition_frequency.6s2_1s0-4f13_5d6s2_j2_f7_2.kawasaki2024` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb173.transition_frequency.6s2_1s0-4f13_5d6s2_j2_f9_2.kawasaki2024` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb173.transition_frequency.6s2_1s0-6s6p_3p0.hoyt2005` (Ritz omitted because resolved hyperfine or magnetic component).
- `yb173f52_32.isotope_shift.6s2_1s0-6s6p_3p1.atkinson2019` (comparison omitted because isotope-shift reference or convention unspecified).
- `yb173f52_32.isotope_shift.6s2_1s0-6s6p_3p1.pandey2009.atkinson2019` (comparison omitted because isotope-shift reference or convention unspecified).
- `yb173f52_32.isotope_shift.6s2_1s0-6s6p_3p1.vanwijngaarden1994.atkinson2019` (comparison omitted because isotope-shift reference or convention unspecified).
- `yb173f52_52.isotope_shift.6s2_1s0-6s6p_3p1.atkinson2019` (comparison omitted because isotope-shift reference or convention unspecified).
- `yb173f52_52.isotope_shift.6s2_1s0-6s6p_3p1.pandey2009.atkinson2019` (comparison omitted because isotope-shift reference or convention unspecified).
- `yb173f52_52.isotope_shift.6s2_1s0-6s6p_3p1.vanwijngaarden1994.atkinson2019` (comparison omitted because isotope-shift reference or convention unspecified).
- `yb173f52_72.isotope_shift.6s2_1s0-6s6p_3p1.atkinson2019` (comparison omitted because isotope-shift reference or convention unspecified).
- `yb173f52_72.isotope_shift.6s2_1s0-6s6p_3p1.pandey2009.atkinson2019` (comparison omitted because isotope-shift reference or convention unspecified).
- `yb173f52_72.isotope_shift.6s2_1s0-6s6p_3p1.vanwijngaarden1994.atkinson2019` (comparison omitted because isotope-shift reference or convention unspecified).
- `yb174-176.isotope_shift.6s2_1s0-5d6s_1d2.figueroa2022` (comparison omitted because isotope-shift reference or convention unspecified).
- `yb174-176.isotope_shift.6s2_1s0-6s6p_3p0.ono2022` (comparison omitted because isotope-shift reference or convention unspecified).
- `yb174.c6.6s50s_3s1.burgers2022.via_ma2022` (comparison omitted because no verified labels for c6).
- `yb174.g_factor.6s34g_+_g4.kuroda2025` (comparison omitted because unresolved state label '6s34g + G4').
- `yb174.g_factor.6s34g_-_g4.kuroda2025` (comparison omitted because unresolved state label '6s34g - G4').
- `yb174.g_factor.6s37g_+_g4.kuroda2025` (comparison omitted because unresolved state label '6s37g + G4').
- `yb174.g_factor.6s37g_-_g4.kuroda2025` (comparison omitted because unresolved state label '6s37g - G4').
- `yb174.g_factor.6s41g_+_g4.kuroda2025` (comparison omitted because unresolved state label '6s41g + G4').
- `yb174.g_factor.6s41g_-_g4.kuroda2025` (comparison omitted because unresolved state label '6s41g - G4').
- `yb174.isotope_shift.6s2_1s0-6s6p_3p1.atkinson2019` (comparison omitted because isotope-shift reference or convention unspecified).
- `yb174.isotope_shift.6s2_1s0-6s6p_3p1.pandey2009.atkinson2019` (comparison omitted because isotope-shift reference or convention unspecified).
- `yb174.isotope_shift.6s2_1s0-6s6p_3p1.vanwijngaarden1994.atkinson2019` (comparison omitted because isotope-shift reference or convention unspecified).
- `yb174.linewidth.6p1-2_75s_autoionizing.burgers2022` (comparison omitted because unresolved state label '6p1/2 75s (autoionizing)').
- `yb174.magic_wavelength.6s2_1s0-6s6p_3p0.barber2008` (comparison omitted because wavelength crossing, optical convention or medium conditions unspecified).
- `yb174.magic_wavelength.6s2_1s0-6s6p_3p0.hohn2023.542thz` (comparison omitted because wavelength crossing, optical convention or medium conditions unspecified).
- `yb174.magic_wavelength.6s2_1s0-6s6p_3p0.hohn2023.652thz` (comparison omitted because wavelength crossing, optical convention or medium conditions unspecified).
- `yb174.magic_wavelength.6s2_1s0-6s6p_3p1.zheng2020.pi.par` (comparison omitted because unresolved state label '6s6p 3P1 m=0').
- `yb174.magic_wavelength.6s2_1s0-6s6p_3p1.zheng2020.pi.perp` (comparison omitted because unresolved state label '6s6p 3P1 m=0').
- `yb174.magic_wavelength.6s2_1s0-6s6p_3p1.zheng2020.sigma.par` (comparison omitted because unresolved state label '6s6p 3P1 |m|=1').
- `yb174.magic_wavelength.6s2_1s0-6s6p_3p1.zheng2020.sigma.perp` (comparison omitted because unresolved state label '6s6p 3P1 |m|=1').
- `yb174.magic_wavelength.6s2_1s0-6s6p_3p2.ishiyama2026` (comparison omitted because wavelength crossing, optical convention or medium conditions unspecified).
- `yb174.magic_wavelength.6s2_1s0-6s6p_3p2.ishiyama2026.thz` (comparison omitted because wavelength crossing, optical convention or medium conditions unspecified).
- `yb174.other_dipole.6s75s_3s1-6p1-2_75s.burgers2022` (comparison omitted because unresolved state label '6p1/2 75s (autoionizing)').
- `yb174.other_hyperpolarizability_shift.6s6p_3p0-6s8p_3p0.barber2008` (comparison omitted because no verified labels for other:hyperpolarizability_shift_coefficient).
- `yb174.other_ice_lightshift.6s50s_1s0.pham2022` (comparison omitted because no verified labels for other:ice_light_shift_per_intensity).
- `yb174.other_ice_lightshift.6s72s_1s0.blue.pham2022` (comparison omitted because no verified labels for other:ice_light_shift_per_intensity).
- `yb174.other_ice_lightshift.6s72s_1s0.red.pham2022` (comparison omitted because no verified labels for other:ice_light_shift_per_intensity).
- `yb174.other_second_order_zeeman.6s2_1s0-6s6p_3p0.poli2008.ono2022` (comparison omitted because no verified labels for other:second_order_zeeman_coefficient).
- `yb174.quantum_defect.6snp_1p1.halter2023` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `yb174.quantum_defect.6sns_1s0.halter2023` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `yb174.quantum_defect.6sns_3s1.delta0.wilson2022` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `yb174.quantum_defect.6sns_3s1.delta2.wilson2022` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `yb174.quantum_defect.6sns_3s1.delta4.wilson2022` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `yb174.quantum_defect.6sns_3s1.delta6.wilson2022` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `yb174.quantum_defect.6sns_3s1.delta8.wilson2022` (comparison omitted because quantum-defect fit coefficients are not comparable as measurements).
- `yb174.stark_polarizability.6s40d_1d2.mj0.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb174.stark_polarizability.6s40d_1d2.mj1.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb174.stark_polarizability.6s41d_1d2.mj0.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb174.stark_polarizability.6s41d_1d2.mj1.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb174.stark_polarizability.6s42d_1d2.mj0.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb174.stark_polarizability.6s42d_1d2.mj1.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb174.stark_polarizability.6s43d_1d2.mj0.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb174.stark_polarizability.6s43d_1d2.mj1.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb174.stark_polarizability.6s44d_1d2.mj1.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb174.stark_polarizability.6s45d_1d2.mj0.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb174.stark_polarizability.6s45d_1d2.mj1.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb174.stark_polarizability.6s47d_1d2.mj0.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb174.stark_polarizability.6s47d_1d2.mj1.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb174.stark_polarizability.6s49d_1d2.mj0.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb174.stark_polarizability.6s49d_1d2.mj1.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb174.stark_polarizability.6s50d_3d2.mj0.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb174.stark_polarizability.6s50d_3d2.mj2.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb174.stark_polarizability.6s51d_1d2.mj0.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb174.stark_polarizability.6s51d_1d2.mj1.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb174.stark_polarizability.6s52d_1d2.mj0.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb174.stark_polarizability.6s52d_1d2.mj1.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb174.stark_polarizability.6s53d_1d2.mj0.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb174.stark_polarizability.6s53d_1d2.mj1.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb174.stark_polarizability.6s53d_3d2.mj0.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb174.stark_polarizability.6s53d_3d2.mj2.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb174.stark_polarizability.6s56d_1d2.mj1.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb174.stark_polarizability.6s56d_3d2.mj0.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb174.stark_polarizability.6s56d_3d2.mj2.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb174.stark_polarizability.6s57d_1d2.mj0.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb174.stark_polarizability.6s57d_1d2.mj1.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb174.stark_polarizability.6s58d_1d2.mj0.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb174.stark_polarizability.6s58d_1d2.mj1.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb174.stark_polarizability.6s59d_3d2.mj0.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb174.stark_polarizability.6s59d_3d2.mj2.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb174.stark_polarizability.6s62d_3d2.mj0.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb174.stark_polarizability.6s62d_3d2.mj2.kuroda2025` (comparison omitted because Stark coefficient normalization differs or is unspecified).
- `yb174.transition_frequency.6s28d_1d2-6s29s_1s0.half.lehec2018` (comparison omitted because external reference offset or partial photon frequency and Ritz omitted because partial photon frequency).
- `yb174.transition_frequency.6s29d_1d2-6s30s_1s0.half.lehec2018` (comparison omitted because external reference offset or partial photon frequency and Ritz omitted because partial photon frequency).
- `yb174.transition_frequency.6s30d_1d2-6s31s_1s0.half.lehec2018` (comparison omitted because external reference offset or partial photon frequency and Ritz omitted because partial photon frequency).
- `yb174.transition_frequency.6s31d_1d2-6s32s_1s0.half.lehec2018` (comparison omitted because external reference offset or partial photon frequency and Ritz omitted because partial photon frequency).
- `yb174.transition_frequency.6s32d_1d2-6s33d_1d2.half.lehec2018` (comparison omitted because external reference offset or partial photon frequency and Ritz omitted because partial photon frequency).
- `yb174.transition_frequency.6s32d_1d2-6s33s_1s0.half.lehec2018` (comparison omitted because external reference offset or partial photon frequency and Ritz omitted because partial photon frequency).
- `yb174.transition_frequency.6s33d_1d2-6s34d_1d2.half.lehec2018` (comparison omitted because external reference offset or partial photon frequency and Ritz omitted because partial photon frequency).
- `yb174.transition_frequency.6s33d_1d2-6s34s_1s0.half.lehec2018` (comparison omitted because external reference offset or partial photon frequency and Ritz omitted because partial photon frequency).
- `yb174.transition_frequency.6s34d_1d2-6s35d_1d2.half.lehec2018` (comparison omitted because external reference offset or partial photon frequency and Ritz omitted because partial photon frequency).
- `yb174.transition_frequency.6s34d_1d2-6s35s_1s0.half.lehec2018` (comparison omitted because external reference offset or partial photon frequency and Ritz omitted because partial photon frequency).
- `yb174.transition_frequency.6s34s_1s0-6s35s_1s0.half.lehec2018` (comparison omitted because external reference offset or partial photon frequency and Ritz omitted because partial photon frequency).
- `yb174.transition_frequency.6s35d_1d2-6s36d_1d2.half.lehec2018` (comparison omitted because external reference offset or partial photon frequency and Ritz omitted because partial photon frequency).
- `yb174.transition_frequency.6s35d_1d2-6s36s_1s0.half.lehec2018` (comparison omitted because external reference offset or partial photon frequency and Ritz omitted because partial photon frequency).
- `yb174.transition_frequency.6s35d_3f3-6s35f_3f3.kuroda2025` (comparison omitted because source leaves a transition endpoint unresolved and Ritz omitted because source leaves a transition endpoint unresolved).
- `yb174.transition_frequency.6s35f_3f2-6s35f_3f2.kuroda2025` (comparison omitted because transition has a missing or repeated endpoint and Ritz omitted because transition has a missing or repeated endpoint).
- `yb174.transition_frequency.6s35s_1s0-6s36s_1s0.half.lehec2018` (comparison omitted because external reference offset or partial photon frequency and Ritz omitted because partial photon frequency).
- `yb174.transition_frequency.6s36d_1d2-6s37d_1d2.half.lehec2018` (comparison omitted because external reference offset or partial photon frequency and Ritz omitted because partial photon frequency).
- `yb174.transition_frequency.6s36d_1d2-6s37s_1s0.half.lehec2018` (comparison omitted because external reference offset or partial photon frequency and Ritz omitted because partial photon frequency).
- `yb174.transition_frequency.6s36s_1s0-6s37s_1s0.half.lehec2018` (comparison omitted because external reference offset or partial photon frequency and Ritz omitted because partial photon frequency).
- `yb174.transition_frequency.6s37d_1d2-6s38d_1d2.half.lehec2018` (comparison omitted because external reference offset or partial photon frequency and Ritz omitted because partial photon frequency).
- `yb174.transition_frequency.6s37d_1d2-6s38s_1s0.half.lehec2018` (comparison omitted because external reference offset or partial photon frequency and Ritz omitted because partial photon frequency).
- `yb174.transition_frequency.6s37d_3f3-6s37f_3f3.kuroda2025` (comparison omitted because source leaves a transition endpoint unresolved and Ritz omitted because source leaves a transition endpoint unresolved).
- `yb174.transition_frequency.6s37f_3f3-6s37f_3f2.kuroda2025` (comparison omitted because source leaves a transition endpoint unresolved and Ritz omitted because source leaves a transition endpoint unresolved).
- `yb174.transition_frequency.6s37s_1s0-6s38s_1s0.half.lehec2018` (comparison omitted because external reference offset or partial photon frequency and Ritz omitted because partial photon frequency).
- `yb174.transition_frequency.6s38d_1d2-6s34g_+_g4.kuroda2025` (comparison omitted because unresolved state label '6s34g + G4' and Ritz omitted because unresolved state label '6s34g + G4').
- `yb174.transition_frequency.6s38d_1d2-6s34g_-_g4.kuroda2025` (comparison omitted because unresolved state label '6s34g - G4' and Ritz omitted because unresolved state label '6s34g - G4').
- `yb174.transition_frequency.6s38d_1d2-6s39d_1d2.half.lehec2018` (comparison omitted because external reference offset or partial photon frequency and Ritz omitted because partial photon frequency).
- `yb174.transition_frequency.6s38d_1d2-6s39s_1s0.half.lehec2018` (comparison omitted because external reference offset or partial photon frequency and Ritz omitted because partial photon frequency).
- `yb174.transition_frequency.6s38f_3f2-6s38f_3f2.kuroda2025` (comparison omitted because transition has a missing or repeated endpoint and Ritz omitted because transition has a missing or repeated endpoint).
- `yb174.transition_frequency.6s38s_1s0-6s39s_1s0.half.lehec2018` (comparison omitted because external reference offset or partial photon frequency and Ritz omitted because partial photon frequency).
- `yb174.transition_frequency.6s39d_1d2-6s40s_1s0.half.lehec2018` (comparison omitted because external reference offset or partial photon frequency and Ritz omitted because partial photon frequency).
- `yb174.transition_frequency.6s39s_1s0-6s40s_1s0.half.lehec2018` (comparison omitted because external reference offset or partial photon frequency and Ritz omitted because partial photon frequency).
- `yb174.transition_frequency.6s41d_1d2-6s37g_+_g4.kuroda2025` (comparison omitted because unresolved state label '6s37g + G4' and Ritz omitted because unresolved state label '6s37g + G4').
- `yb174.transition_frequency.6s41d_1d2-6s37g_-_g4.kuroda2025` (comparison omitted because unresolved state label '6s37g - G4' and Ritz omitted because unresolved state label '6s37g - G4').
- `yb174.transition_frequency.6s42d_1d2-6s43s_1s0.half.lehec2018` (comparison omitted because external reference offset or partial photon frequency and Ritz omitted because partial photon frequency).
- `yb174.transition_frequency.6s42s_1s0-6s43s_1s0.half.lehec2018` (comparison omitted because external reference offset or partial photon frequency and Ritz omitted because partial photon frequency).
- `yb174.transition_frequency.6s43d_1d2-6s44s_1s0.half.lehec2018` (comparison omitted because external reference offset or partial photon frequency and Ritz omitted because partial photon frequency).
- `yb174.transition_frequency.6s45d_1d2-6s41g_+_g4.kuroda2025` (comparison omitted because unresolved state label '6s41g + G4' and Ritz omitted because unresolved state label '6s41g + G4').
- `yb174.transition_frequency.6s45d_1d2-6s41g_-_g4.kuroda2025` (comparison omitted because unresolved state label '6s41g - G4' and Ritz omitted because unresolved state label '6s41g - G4').
- `yb174.transition_frequency.6s51d_1d2-6s46g_+_g4.kuroda2025` (comparison omitted because unresolved state label '6s46g + G4' and Ritz omitted because unresolved state label '6s46g + G4').
- `yb174.transition_frequency.6s51d_1d2-6s46g_-_g4.kuroda2025` (comparison omitted because unresolved state label '6s46g - G4' and Ritz omitted because unresolved state label '6s46g - G4').
- `yb174.transition_frequency.6s75s_3s1-6p1-2_75s.offset.burgers2022` (comparison omitted because unresolved state label '6p1/2 75s (autoionizing)').
- `yb174.tuneout_wavelength.6s2_1s0.hohn2023` (comparison omitted because wavelength crossing, optical convention or medium conditions unspecified).
- `yb174.tuneout_wavelength.6s6p_3p0.hohn2026.kroeze2025` (comparison omitted because wavelength crossing, optical convention or medium conditions unspecified).
- `yb176-174.isotope_shift.6s2_1s0-6s6p_3p2.ishiyama2026` (comparison omitted because isotope-shift reference or convention unspecified).
- `yb176.isotope_shift.6s2_1s0-5d6s_3d1.kroeze2025` (comparison omitted because multiple primary measurements are named).
- `yb176.isotope_shift.6s2_1s0-6s7s_3s1.kroeze2025` (comparison omitted because primary measurement unspecified).
