The command captures compare the unchanged `eb96eb6` release with the CI dispatch.

| ⁸⁸Sr quantity | Reference | Before | After |
| --- | --- | --- | --- |
| 5s5p ³P₀ to 5s6s ³S₁ dipole (e a₀) | 1.970(17) | 1.3536974881 | 1.9537112889 |
| 5s6s ³S₁ lifetime (ns) | 13.89(21) | 28.162091537 | 14.171833588 |
| 5s5p ¹P₁ to 5s4d ¹D₂ rate (s⁻¹) | 5.3(5) × 10³ | 137751.51553 | 8000.2227439 |
| 5s4d ¹D₂ lifetime (µs) | 412(10) | no answer | 319.43234489 |
| 5s² ¹S₀ to 5s5p ³P₁ dipole (e a₀) | 0.15102(15) | 0.158 | 0.14932621926 |

Counts include every numeric or status change in the five score snapshots.

| Element | Changed | Pass → fail | Fail → pass | Pass → info | Fail → info | New mappings |
| --- | --- | --- | --- | --- | --- | --- |
| Sr | 36 | 0 | 6 | 0 | 0 | 0 |
| Ca | 7 | 1 | 0 | 0 | 0 | 5 |
| Mg | 10 | 0 | 0 | 0 | 0 | 4 |
| Ba | 18 | 2 | 10 | 0 | 0 | 0 |
| Yb | 11 | 0 | 0 | 5 | 1 | 5 |
| Total | 82 | 3 | 16 | 5 | 1 | 14 |

Sr changes use the reference’s printed units and `r = |fugu − reference| / σ`.

| Reference row | Reference | σ | Unit | Old fugu | New fugu | Old r | New r | Old status | New status | E1 source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `sr88.branching_ratio.5s4d_1d2-5s5p_3p2` | 0.177 | 0.004 | — | — | 0.18254143663 | — | 1.38536 | info | info | ci |
| `sr88.reduced_e1.5s2_1s0-5s5p_1p1` | 5.252 | 0.006 | e a0 | 5.248 | 5.2555702505 | 0.666667 | 0.595042 | info | info | ci |
| `sr88.reduced_e1.5s2_1s0-5s5p_3p1` | 0.15102 | 0.00015 | e a0 | 0.158 | 0.14932621926 | 46.5333 | 11.2919 | info | info | ci |
| `sr88.reduced_e1.5s5p_3p0-5s6s_3s1` | 1.97 | 0.017 | e a0 | 1.3536974881 | 1.9537112889 | 36.2531 | 0.958159 | info | info | ci |
| `sr88.reduced_e1.5s5p_3p1-5s6s_3s1` | 3.439 | 0.029 | e a0 | 2.3894955958 | 3.4077428167 | 36.1898 | 1.07783 | info | info | ci |
| `sr88.reduced_e1.5s5p_3p2-5s6s_3s1` | 4.526 | 0.036 | e a0 | 3.2136542351 | 4.4755756004 | 36.454 | 1.40068 | info | info | ci |
| `sr88.lifetime.5s4d_1d2` | 412 | 10 | us | — | 319.43234489 | — | 9.25677 | no_answer | fail | ci |
| `sr88.lifetime.5s5p_1p1.table6` | 5.255 | 0.012 | ns | 5.2585499238 | 5.2469829648 | 0.295827 | 0.668086 | pass | pass | ci |
| `sr88.lifetime.5s5p_3p1.table7` | 21.28 | 0.04 | us | 19.437798012 | 21.761513641 | 46.055 | 12.0378 | fail | fail | ci |
| `sr88.lifetime.5s6s_3s1.table8` | 13.89 | 0.21 | ns | 28.162091537 | 14.171833588 | 67.9623 | 1.34206 | fail | pass | ci |
| `sr87.lifetime.5s4d_3d1.nicholson2015` | 2.18 | 0.01 | us | 2.1332077961 | 2.2019441604 | 4.67922 | 2.19442 | fail | pass | ci |
| `sr.polarizability.clock_differential_static.middelmann_au` | 247.374 | 0.007 | a.u. | 238.75320890383526 | 238.7532089038353 | 1231.54 | 1231.54 | fail | fail | — |
| `sr88.decay_rate.5s4d_1d2-5s5p_3p1` | 1.95 | 0.1 | 10^3 s^-1 | 0 | 2.5590976507 | 19.5 | 6.09098 | info | info | ci |
| `sr88.decay_rate.5s4d_1d2-5s5p_3p2` | 418 | 9 | s^-1 | 0 | 571.45570746 | 46.4444 | 17.0506 | info | info | ci |
| `sr88.decay_rate.5s4d_1d2_total.okamoto2025` | 2.37 | 0.01 | 10^3 s^-1 | — | 3.1305533582 | — | 76.0553 | no_answer | fail | ci |
| `sr.decay_rate.5s5p_1p1-5s4d_1d2.hunter1986` | 3.9 | 1.5 | 10^3 s^-1 | 137.75151553 | 8.0002227439 | 89.2343 | 2.73348 | info | info | ci |
| `sr88.decay_rate.5s5p_1p1-5s4d_1d2.okamoto2025` | 5.3 | 0.5 | 10^3 s^-1 | 137.75151553 | 8.0002227439 | 264.903 | 5.40045 | info | info | ci |
| `sr88.decay_rate.5s5p_1p1-5s4d_3d1` | 66 | 6 | s^-1 | 0 | 100.66793719 | 11 | 5.77799 | info | info | ci |
| `sr88.decay_rate.5s5p_1p1-5s4d_3d2` | 2.4 | 0.2 | 10^2 s^-1 | 0 | 2.4302798991 | 12 | 0.151399 | info | info | ci |
| `sr.decay_rate.5s5p_3p0-5s6s_3s1.nist2010` | 8.9 | 0.8 | x10^6 s^-1 | 3.9484269879 | 8.2243510111 | 6.18947 | 0.844561 | fail | pass | ci |
| `sr.decay_rate.5s5p_3p1-5s6s_3s1.nist2010` | 2.7 | 0.2 | x10^7 s^-1 | 1.184002651 | 2.4080961758 | 7.57999 | 1.45952 | fail | pass | ci |
| `sr.decay_rate.5s5p_3p2-5s6s_3s1.nist2010` | 4.2 | 0.4 | x10^7 s^-1 | 1.9720272787 | 3.8248324647 | 5.56993 | 0.937919 | fail | pass | ci |
| `sr.lifetime.5s5p_1p1.puljic2025` | 5.216 | 0.01432 | ns | 5.2585499238 | 5.2469829648 | 2.97136 | 2.16361 | pass | pass | ci |
| `sr.lifetime.5s5p_1p1_zero_density.puljic2025` | 5.211 | 0.0132 | ns | 5.2585499238 | 5.2469829648 | 3.60227 | 2.72598 | fail | pass | ci |
| `sr88.branching_ratio.5s2_1s0-5s5p_1p1` | 0.99994948 | 9.6e-07 | dimensionless | 0.99927562678 | 0.9999562196 | 701.93 | 7.02042 | info | info | ci |
| `sr88.branching_ratio.5s4d_1d2-5s5p_3p1` | 0.82 | 0.04 | — | — | 0.81745856337 | — | 0.0635359 | info | info | ci |
| `sr88.branching_ratio.5s5p_1p1-5s4d_1d2.cooper2018` | 20500 | 900 | 1:N (branching ratio printed as 1 : 20 500(900)) | 1379.5038209 | 23821.508125 | 21.245 | 3.69056 | info | info | ci |
| `sr88.branching_ratio.5s5p_1p1-5s4d_1d2.cooper2018_theory` | 20500 | 900 | — | 1379.5038209 | 23821.508125 | 21.245 | 3.69056 | info | info | ci |
| `sr88.branching_ratio.5s5p_1p1-5s4d_1d2.okamoto2025` | 3.6 | 0.3 | 10^4 (printed as 1 : 3.6(3) x 10^4) | 0.13795038209 | 2.3821508125 | 11.5402 | 4.0595 | info | info | ci |
| `sr88.branching_ratio.5s5p_1p1-5s4d_1d2.theory` | 20538 | 342 | 1:N (branching ratio printed as 1 : 20 538(342)) | 1380.5038209 | 23822.551086 | 56.0161 | 9.60395 | info | info | ci |
| `sr88.branching_ratio.5s5p_1p1-5s6s_3s1` | 1.31 | 0.22 | x10^-4 | — | 1.2559153451 | — | 0.245839 | info | info | ci |
| `sr88.branching_ratio.5s5p_3p0-5s6s_3s1` | 0.1161 | 0.001 | dimensionless | 0.11119596226 | 0.1165541339 | 4.90404 | 0.454134 | info | info | ci |
| `sr88.branching_ratio.5s5p_3p1-5s4d_1d2` | 80.4 | 5.6 | % | — | 81.745856337 | — | 0.240331 | info | info | ci |
| `sr88.branching_ratio.5s5p_3p1-5s6s_3s1` | 0.3405 | 0.0024 | dimensionless | 0.33343991037 | 0.34127138266 | 2.9417 | 0.321409 | info | info | ci |
| `sr88.branching_ratio.5s5p_3p2-5s4d_1d2` | 19.6 | 5.6 | % | — | 18.254143663 | — | 0.240331 | info | info | ci |
| `sr88.branching_ratio.5s5p_3p2-5s6s_3s1` | 0.5432 | 0.0025 | dimensionless | 0.55536412737 | 0.54204889191 | 4.86565 | 0.460443 | info | info | ci |

Ca changes use the reference’s printed units and `r = |fugu − reference| / σ`.

| Reference row | Reference | σ | Unit | Old fugu | New fugu | Old r | New r | Old status | New status | E1 source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `ca.lifetime.3d4s_1d2.husain1986` | 1.71 | 0.03 | x10^6 ns | — | 2.8108118755 | — | 36.6937 | unmapped | fail | ci |
| `ca.lifetime.3d4s_1d2.pasternack1980` | 2.3 | 0.5 | x10^6 ns | — | 2.8108118755 | — | 1.02162 | unmapped | pass | ci |
| `ca.lifetime.4s4p_1p1.salumbides2011_mean` | 4.6 | 0.14 | ns | 4.5854330819 | 4.6543821979 | 0.104049 | 0.388444 | pass | pass | ci |
| `ca.lifetime.4s4p_3p1.drozdowski1997` | 3.4 | 0.2 | x10^5 ns | — | 4.390932494 | — | 4.95466 | unmapped | fail | ci |
| `ca40.lifetime.4s4p_1p1.zinner2000` | 4.535 | 0.028 | ns | 4.5854330819 | 4.6543821979 | 1.80118 | 4.26365 | pass | fail | ci |
| `ca40.lifetime.4s4p_3p1.degenhardt2005` | 425 | 10 | us | — | 439.0932494 | — | 1.40932 | unmapped | pass | ci |
| `ca40.lifetime.4s4p_3p1.degenhardt2005_fig15` | 430 | 10 | us | — | 439.0932494 | — | 0.909325 | unmapped | pass | ci |

Mg changes use the reference’s printed units and `r = |fugu − reference| / σ`.

| Reference row | Reference | σ | Unit | Old fugu | New fugu | Old r | New r | Old status | New status | E1 source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `mg.lifetime.3s3p_3p1.furcinitti1975` | 4.5 | 0.5 | ms | — | 4.520114561 | — | 0.0402291 | unmapped | pass | ci |
| `mg.lifetime.3s3p_3p1.godone1992` | 5.3 | 0.7 | ms | — | 4.520114561 | — | 1.11412 | unmapped | pass | ci |
| `mg.lifetime.3s3p_3p1.kwong1982` | 4.8 | 0.8 | ms | — | 4.520114561 | — | 0.349857 | unmapped | pass | ci |
| `mg.lifetime.3s3p_3p1.mitchell1975` | 4 | 0.2 | ms | — | 4.520114561 | — | 2.60057 | unmapped | pass | ci |
| `mg.lifetime.3s4s_3s1.aldenius2007` | 11.5 | 1 | ns | — | 9.7691095087 | — | 1.73089 | no_answer | pass | ci |
| `mg.lifetime.3s4s_3s1.andersen1972` | 10.1 | 0.8 | ns | — | 9.7691095087 | — | 0.413613 | no_answer | pass | ci |
| `mg.lifetime.3s4s_3s1.kwiatkowski1980` | 9.7 | 0.6 | ns | — | 9.7691095087 | — | 0.115183 | no_answer | pass | ci |
| `mg.lifetime.3s4s_3s1.schaefer1971` | 14.8 | 0.7 | ns | — | 9.7691095087 | — | 7.18699 | no_answer | fail | ci |
| `mg.lifetime.3s5s_3s1.aldenius2007` | 29 | 3 | ns | 145.68005265 | 47.499682684 | 38.8934 | 6.16656 | fail | fail | coulomb, coulomb_low_level |
| `mg.lifetime.3s5s_3s1.schaefer1971` | 25.6 | 2.1 | ns | 145.68005265 | 47.499682684 | 57.181 | 10.4284 | fail | fail | coulomb, coulomb_low_level |

Ba changes use the reference’s printed units and `r = |fugu − reference| / σ`.

| Reference row | Reference | σ | Unit | Old fugu | New fugu | Old r | New r | Old status | New status | E1 source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `ba.decay_rate.6s6p_1p1-6s2_1s0.bizzarri1990.de2015` | 11.9 | 0.1 | 10^7 s^-1 | 11.903977707 | 11.46530305 | 0.0397771 | 4.34697 | pass | fail | ci |
| `ba.decay_rate.6s6p_1p1-6s2_1s0.niggli_bizzarri.de2009` | 1.19 | 0.01 | 10^8 s^-1 | 1.1903977707 | 1.146530305 | 0.0397771 | 4.34697 | pass | fail | ci |
| `ba.decay_rate.6s6p_1p1-6s5d_1d2.bizzarri1990.de2015` | 0.025 | 0.002 | 10^7 s^-1 | 1.0110249356 | 0.017136025137 | 493.012 | 3.93199 | fail | fail | ci |
| `ba.decay_rate.6s6p_1p1-6s5d_1d2.niggli_bizzarri.de2009` | 0.0025 | 0.0002 | 10^8 s^-1 | 0.10110249356 | 0.0017136025137 | 493.012 | 3.93199 | fail | fail | ci |
| `ba.decay_rate.6s6p_1p1-6s5d_3d1.bizzarri1990.de2015` | 0.00031 | 5e-05 | 10^7 s^-1 | 0 | 0.00017394336426 | 6.2 | 2.72113 | fail | pass | ci |
| `ba.decay_rate.6s6p_1p1-6s5d_3d1.niggli_bizzarri.de2009` | 3.1e-05 | 5e-06 | 10^8 s^-1 | 0 | 1.7394336426e-05 | 6.2 | 2.72113 | fail | pass | ci |
| `ba.decay_rate.6s6p_1p1-6s5d_3d2.bizzarri1990.de2015` | 0.011 | 0.002 | 10^7 s^-1 | 0 | 0.01168666011 | 5.5 | 0.34333 | fail | pass | ci |
| `ba.decay_rate.6s6p_1p1-6s5d_3d2.niggli_bizzarri.de2009` | 0.0011 | 0.0002 | 10^8 s^-1 | 0 | 0.001168666011 | 5.5 | 0.34333 | fail | pass | ci |
| `ba.decay_rate.6s6p_3p1-6s2_1s0.brust1995.dammalapati2009` | 0.003 | 0.0003 | 10^8 s^-1 | 0.0036426677308 | 0.003248562683 | 2.14223 | 0.828542 | pass | pass | ci |
| `ba.decay_rate.6s6p_3p1-6s2_1s0.brust1995.de2015` | 0.0299 | 0.0038 | 10^7 s^-1 | 0.036426677308 | 0.03248562683 | 1.71755 | 0.680428 | pass | pass | ci |
| `ba.decay_rate.6s6p_3p1-6s5d_3d1.brust1995.dammalapati2009` | 0.0012 | 0.0001 | 10^8 s^-1 | 0.0020740954093 | 0.0011840861607 | 8.74095 | 0.159138 | fail | pass | ci |
| `ba.decay_rate.6s6p_3p1-6s5d_3d1.brust1995.de2015` | 0.0123 | 0.0012 | 10^7 s^-1 | 0.020740954093 | 0.011840861607 | 7.03413 | 0.382615 | fail | pass | ci |
| `ba.decay_rate.6s6p_3p1-6s5d_3d2.brust1995.dammalapati2009` | 0.0032 | 0.0003 | 10^8 s^-1 | 0.0053388371492 | 0.0029277383779 | 7.12946 | 0.907539 | fail | pass | ci |
| `ba.decay_rate.6s6p_3p1-6s5d_3d2.brust1995.de2015` | 0.0318 | 0.0032 | 10^7 s^-1 | 0.053388371492 | 0.029277383779 | 6.74637 | 0.788318 | fail | pass | ci |
| `ba.lifetime.6s6p_1p1.dammalapati2006thesis.de2015` | 8 | 0.5 | ns | 7.7429329879 | 8.6999645737 | 0.514134 | 1.39993 | pass | pass | ci |
| `ba.lifetime.6s6p_1p1.lurio.dammalapati2009` | 8.2 | 0.2 | ns | 7.7429329879 | 8.6999645737 | 2.28534 | 2.49982 | pass | pass | ci |
| `ba.lifetime.6s6p_3p1.scielzo2006.dammalapati2009` | 1345 | 14 | ns | 904.51895314 | 1358.1640232 | 31.4629 | 0.940287 | fail | pass | ci |
| `ba.lifetime.6s6p_3p1.scielzo2006.de2015` | 1345 | 14 | ns | 904.51895314 | 1358.1640232 | 31.4629 | 0.940287 | fail | pass | ci |

Yb changes use the reference’s printed units and `r = |fugu − reference| / σ`.

| Reference row | Reference | σ | Unit | Old fugu | New fugu | Old r | New r | Old status | New status | E1 source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `yb.lifetime.5d6s_1d2.bowers1996.porsev1999` | 6700 | 500 | ns | — | 2683.5787821 | — | 8.03284 | unmapped | fail | coulomb_low_level |
| `yb.lifetime.5d6s_3d1.bowers1996.porsev1999` | 380 | 30 | ns | — | 314.90069173 | — | 2.16998 | unmapped | pass | coulomb_low_level |
| `yb.lifetime.5d6s_3d1.kroeze2025` | 332 | 11 | ns | — | 314.90069173 | — | 1.55448 | unmapped | pass | coulomb_low_level |
| `yb.lifetime.5d6s_3d2.bowers1996.porsev1999` | 460 | 30 | ns | — | 279.35155224 | — | 6.02161 | unmapped | fail | coulomb_low_level |
| `yb.lifetime.6s6p_1p1.kroeze2025` | 5.464 | 0.011 | ns | 5.4626895891 | 5.4626895891 | 0.119128 | 0.119128 | pass | info | stored_literature |
| `yb.lifetime.6s6p_3p1.kroeze2025` | 872.6 | 1.9 | ns | 859.04908789 | 859.04908789 | 7.13206 | 7.13206 | fail | info | stored_literature |
| `yb.reduced_e1.6s2_1s0-6s6p_1p1.baumann1966.porsev1999` | 4.13 | 0.1 | a.u. | 4.148 | 4.148 | 0.18 | 0.18 | pass | info | stored_literature |
| `yb.reduced_e1.6s2_1s0-6s6p_3p1.baumann1966.porsev1999` | 0.553 | 0.013 | a.u. | 0.544 | 0.544 | 0.692308 | 0.692308 | pass | info | stored_literature |
| `yb.reduced_e1.6s2_1s0-6s6p_3p1.bowers1998.porsev1999` | 0.549 | 0.004 | a.u. | 0.544 | 0.544 | 1.25 | 1.25 | pass | info | stored_literature |
| `yb.reduced_e1.6s6p_3p1-5d6s_3d1.bowers1996.porsev1999` | 2.2 | 0.1 | a.u. | — | 2.2302293195 | — | 0.302293 | unmapped | pass | coulomb_low_level |
| `yb171.reduced_e1.6s2_1s0-6s6p_3p1.beloy2012` | 0.542 | 0.002 | a.u. | 0.544 | 0.544 | 1 | 1 | pass | info | stored_literature |

A larger r means the new value lies farther from the reference in units of its stated uncertainty.

| Reference row | Old → new r | Old → new status | Reason |
| --- | --- | --- | --- |
| `sr88.lifetime.5s5p_1p1.table6` | 0.295827 → 0.668086 | pass → pass | The larger CI ground-channel amplitude increases the total rate and moves the lifetime below the reference. |
| `ca.lifetime.4s4p_1p1.salumbides2011_mean` | 0.104049 → 0.388444 | pass → pass | The old lifetime used the stored 4.94 e a₀ resonance amplitude, and the calculated 4.903230 e a₀ amplitude lowers the ground-channel rate and lengthens the lifetime. |
| `ca40.lifetime.4s4p_1p1.zinner2000` | 1.80118 → 4.26365 | pass → fail | The old lifetime used the stored 4.94 e a₀ resonance amplitude, and the calculated 4.903230 e a₀ amplitude lowers the ground-channel rate and lengthens the lifetime. |
| `ba.decay_rate.6s6p_1p1-6s2_1s0.bizzarri1990.de2015` | 0.0397771 → 4.34697 | pass → fail | The old rate used the stored 5.47 e a₀ resonance amplitude, and the calculated 5.368266 e a₀ amplitude gives 1.14653 × 10⁸ s⁻¹. |
| `ba.decay_rate.6s6p_1p1-6s2_1s0.niggli_bizzarri.de2009` | 0.0397771 → 4.34697 | pass → fail | The old rate used the stored 5.47 e a₀ resonance amplitude, and the calculated 5.368266 e a₀ amplitude gives 1.14653 × 10⁸ s⁻¹. |
| `ba.lifetime.6s6p_1p1.dammalapati2006thesis.de2015` | 0.514134 → 1.39993 | pass → pass | The weaker CI resonance line and the reduced ¹P₁ → ¹D₂ partial rate lengthen the total lifetime to 8.69996 ns. |
| `ba.lifetime.6s6p_1p1.lurio.dammalapati2009` | 2.28534 → 2.49982 | pass → pass | The weaker CI resonance line and the reduced ¹P₁ → ¹D₂ partial rate lengthen the total lifetime to 8.69996 ns. |

The Yb comparisons below read fields that depend on a stored dipole amplitude.

| Reference row | Previous status | Stored dipole (e a₀) | Reason |
| --- | --- | --- | --- |
| `yb.lifetime.6s6p_1p1.kroeze2025` | pass | 4.148 | The mapped value depends on the embedded amplitude. |
| `yb.lifetime.6s6p_3p1.kroeze2025` | fail | 0.544 | The mapped value depends on the embedded amplitude. |
| `yb.reduced_e1.6s2_1s0-6s6p_1p1.baumann1966.porsev1999` | pass | 4.148 | The mapped value depends on the embedded amplitude. |
| `yb.reduced_e1.6s2_1s0-6s6p_3p1.baumann1966.porsev1999` | pass | 0.544 | The mapped value depends on the embedded amplitude. |
| `yb.reduced_e1.6s2_1s0-6s6p_3p1.bowers1998.porsev1999` | pass | 0.544 | The mapped value depends on the embedded amplitude. |
| `yb171.reduced_e1.6s2_1s0-6s6p_3p1.beloy2012` | pass | 0.544 | The mapped value depends on the embedded amplitude. |

Mixed lifetime sums appear under coulomb_low_level when any contributing channel uses it.

| Source group | Failed Sr rows | Median r |
| --- | --- | --- |
| `ci` | 3 | 12.0378 |
| `coulomb_low_level` | 59 | 8.64126 |
| `coulomb` | 0 | — |

Sr experimental E1, lifetime, decay-rate and branching rows in `ci` with r above three.

| Reference row | Reference | σ | Unit | New fugu | r | E1 source |
| --- | --- | --- | --- | --- | --- | --- |
| `sr88.lifetime.5s4d_1d2` | 412 | 10 | us | 319.43234489 | 9.25677 | ci |
| `sr88.lifetime.5s5p_3p1.table7` | 21.28 | 0.04 | us | 21.761513641 | 12.0378 | ci |
| `sr88.decay_rate.5s4d_1d2_total.okamoto2025` | 2.37 | 0.01 | 10^3 s^-1 | 3.1305533582 | 76.0553 | ci |

Sr experimental E1, lifetime, decay-rate and branching rows in `coulomb_low_level` with r above three.

| Reference row | Reference | σ | Unit | New fugu | r | E1 source |
| --- | --- | --- | --- | --- | --- | --- |
| `sr88.lifetime.5s19d_1d2.millen2011` | 880 | 30 | ns | 8195.0120637 | 243.834 | coulomb, coulomb_low_level |
| `sr88.lifetime.5s20s_1s0.millen2011` | 3.1 | 0.1 | us | 3.835472095 | 7.35472 | coulomb, coulomb_low_level |
| `sr84.lifetime.5s38s_3s1.camargo2016` | 21 | 1 | us | 27.521974883 | 6.52197 | coulomb, coulomb_low_level |
| `sr.decay_rate.5s2_1s0-5s10p_1p1.nist2010` | 6.6 | 0.8 | x10^6 s^-1 | 2.5650829478 | 5.04365 | coulomb_low_level |
| `sr.decay_rate.5s2_1s0-5s11p_1p1.nist2010` | 3.7 | 0.4 | x10^6 s^-1 | 1.6166673185 | 5.20833 | coulomb_low_level |
| `sr.decay_rate.5s2_1s0-5s12p_1p1.nist2010` | 2.4 | 0.3 | x10^6 s^-1 | 1.0662664482 | 4.44578 | coulomb_low_level |
| `sr.decay_rate.5s2_1s0-5s13p_1p1.nist2010` | 1.57 | 0.19 | x10^6 s^-1 | 0.73645238516 | 4.38709 | coulomb_low_level |
| `sr.decay_rate.5s2_1s0-5s14p_1p1.nist2010` | 1.17 | 0.14 | x10^6 s^-1 | 0.53029993748 | 4.56929 | coulomb_low_level |
| `sr.decay_rate.5s2_1s0-5s15p_1p1.nist2010` | 8.5 | 1 | x10^5 s^-1 | 3.9485428652 | 4.55146 | coulomb_low_level |
| `sr.decay_rate.5s2_1s0-5s16p_1p1.nist2010` | 6.4 | 0.8 | x10^5 s^-1 | 3.0207702105 | 4.22404 | coulomb_low_level |
| `sr.decay_rate.5s2_1s0-5s17p_1p1.nist2010` | 5 | 0.6 | x10^5 s^-1 | 2.3658144541 | 4.39031 | coulomb_low_level |
| `sr.decay_rate.5s2_1s0-5s18p_1p1.nist2010` | 4.2 | 0.5 | x10^5 s^-1 | 1.8902407004 | 4.61952 | coulomb_low_level |
| `sr.decay_rate.5s2_1s0-5s19p_1p1.nist2010` | 3.2 | 0.4 | x10^5 s^-1 | 1.5343507602 | 4.16412 | coulomb_low_level |
| `sr.decay_rate.5s2_1s0-5s20p_1p1.nist2010` | 2.56 | 0.15 | x10^5 s^-1 | 1.2638113676 | 8.64126 | coulomb_low_level |
| `sr.decay_rate.5s2_1s0-5s7p_1p1.nist2010` | 5.3 | 0.6 | x10^6 s^-1 | 0.309803154 | 8.31699 | coulomb_low_level |
| `sr.decay_rate.5s2_1s0-5s8p_1p1.nist2010` | 1.8 | 0.3 | x10^7 s^-1 | 0.51722431488 | 4.27592 | coulomb_low_level |
| `sr.decay_rate.5s2_1s0-5s9p_1p1.nist2010` | 1.15 | 0.17 | x10^7 s^-1 | 0.40504842646 | 4.38207 | coulomb_low_level |
| `sr.decay_rate.5s4d_1d2-5s6p_1p1.nist2010` | 9.4 | 1.9 | x10^6 s^-1 | 35.937704287 | 13.9672 | coulomb_low_level |
| `sr.decay_rate.5s4d_1d2-5s6p_3p1.nist2010` | 1.6 | 0.3 | x10^6 s^-1 | 0 | 5.33333 | coulomb_low_level |
| `sr.decay_rate.5s4d_1d2-5s6p_3p2.nist2010` | 6 | 1.2 | x10^6 s^-1 | 0 | 5 | coulomb_low_level |
| `sr.decay_rate.5s4d_1d2-5s7p_1p1.nist2010` | 1.7 | 0.3 | x10^7 s^-1 | 2.7328679608 | 3.44289 | coulomb_low_level |
| `sr.decay_rate.5s4d_1d2-5s8p_1p1.nist2010` | 1.9 | 0.4 | x10^7 s^-1 | 0.19365276956 | 4.26587 | coulomb_low_level |
| `sr.decay_rate.5s4d_1d2-5s9p_1p1.nist2010` | 1.3 | 0.4 | x10^7 s^-1 | 0.00015326320045 | 3.24962 | coulomb_low_level |
| `sr.decay_rate.5s4d_3d1-5s4f_3f2.nist2010` | 2.63 | 0.18 | x10^7 s^-1 | 0.83314316332 | 9.98254 | coulomb_low_level |
| `sr.decay_rate.5s4d_3d1-5s6p_1p1.nist2010` | 1.4 | 0.3 | x10^4 s^-1 | 0 | 4.66667 | coulomb_low_level |
| `sr.decay_rate.5s4d_3d1-5s6p_3p0.nist2010` | 1.8 | 0.4 | x10^7 s^-1 | 5.3544112161 | 8.88603 | coulomb_low_level |
| `sr.decay_rate.5s4d_3d1-5s6p_3p1.nist2010` | 3.7 | 0.8 | x10^6 s^-1 | 13.296275954 | 11.9953 | coulomb_low_level |
| `sr.decay_rate.5s4d_3d2-5s4f_3f2.nist2010` | 7.5 | 0.5 | x10^6 s^-1 | 1.5397594085 | 11.9205 | coulomb_low_level |
| `sr.decay_rate.5s4d_3d2-5s4f_3f3.nist2010` | 3.4 | 0.2 | x10^7 s^-1 | 0.60538036519 | 13.9731 | coulomb_low_level |
| `sr.decay_rate.5s4d_3d2-5s6p_3p1.nist2010` | 1.4 | 0.3 | x10^7 s^-1 | 3.9668287728 | 8.5561 | coulomb_low_level |
| `sr.decay_rate.5s4d_3d2-5s6p_3p2.nist2010` | 2.1 | 0.4 | x10^6 s^-1 | 7.4767031632 | 13.4418 | coulomb_low_level |
| `sr.decay_rate.5s4d_3d3-5s4f_3f3.nist2010` | 4.3 | 0.3 | x10^6 s^-1 | 0.75257829643 | 11.8247 | coulomb_low_level |
| `sr.decay_rate.5s4d_3d3-5s4f_3f4.nist2010` | 3.8 | 0.4 | x10^7 s^-1 | 21.70451905 | 44.7613 | coulomb_low_level |
| `sr.decay_rate.5s4d_3d3-5s6p_3p2.nist2010` | 1.1 | 0.2 | x10^7 s^-1 | 4.1497977086 | 15.249 | coulomb_low_level |
| `sr.decay_rate.5s5p_3p0-5s5d_3d1.nist2010` | 3.3 | 0.2 | x10^7 s^-1 | 1.8132145288 | 7.43393 | coulomb_low_level |
| `sr.decay_rate.5s5p_3p0-5s7s_3s1.nist2010` | 3.1 | 0.2 | x10^6 s^-1 | 1.1776693261 | 9.61165 | coulomb_low_level |
| `sr.decay_rate.5s5p_3p1-5s5d_3d1.nist2010` | 2.63 | 0.18 | x10^7 s^-1 | 1.3732453967 | 6.98197 | coulomb_low_level |
| `sr.decay_rate.5s5p_3p1-5s7s_3s1.nist2010` | 9.7 | 0.8 | x10^6 s^-1 | 3.5377245316 | 7.70284 | coulomb_low_level |
| `sr.decay_rate.5s5p_3p2-5s5d_3d1.nist2010` | 1.3 | 0.1 | x10^6 s^-1 | 0.93576133491 | 3.64239 | coulomb_low_level |
| `sr.decay_rate.5s5p_3p2-5s5d_3d3.nist2010` | 6.14 | 0.09 | x10^7 s^-1 | 3.6962310451 | 27.153 | coulomb_low_level |
| `sr.decay_rate.5s5p_3p2-5s7s_3s1.nist2010` | 1.55 | 0.12 | x10^7 s^-1 | 0.59120194327 | 7.98998 | coulomb_low_level |
| `sr88.lifetime.5s10p_1p1.grafstrom1983` | 92 | 5 | ns | 250.4614205 | 31.6923 | coulomb, coulomb_low_level |
| `sr88.lifetime.5s13d_1d2.grafstrom1983` | 410 | 20 | ns | 1195.8104057 | 39.2905 | coulomb, coulomb_low_level |
| `sr88.lifetime.5s14d_1d2.grafstrom1983` | 408 | 12 | ns | 1634.0808229 | 102.173 | coulomb, coulomb_low_level |
| `sr88.lifetime.5s14d_3d2.grafstrom1983` | 247 | 8 | ns | 457.81445436 | 26.3518 | coulomb, coulomb_low_level |
| `sr88.lifetime.5s15d_1d2.grafstrom1983` | 340 | 10 | ns | 2055.3291865 | 171.533 | coulomb, coulomb_low_level |
| `sr88.lifetime.5s15d_3d2.grafstrom1983` | 282 | 11 | ns | 829.71840746 | 49.7926 | coulomb, coulomb_low_level |
| `sr88.lifetime.5s15s_1s0.grafstrom1983` | 1145 | 57 | ns | 1443.9913679 | 5.24546 | coulomb, coulomb_low_level |
| `sr88.lifetime.5s16d_1d2.grafstrom1983` | 365 | 15 | ns | 2011.8202401 | 109.788 | coulomb, coulomb_low_level |
| `sr88.lifetime.5s16d_3d2.grafstrom1983` | 286 | 9 | ns | 2635.5366027 | 261.06 | coulomb, coulomb_low_level |
| `sr88.lifetime.5s16s_1s0.grafstrom1983` | 1424 | 72 | ns | 1811.7038083 | 5.38478 | coulomb, coulomb_low_level |
| `sr88.lifetime.5s17d_1d2.grafstrom1983` | 517 | 16 | ns | 4303.8570956 | 236.679 | coulomb, coulomb_low_level |
| `sr88.lifetime.5s17d_3d2.grafstrom1983` | 319 | 15 | ns | 6501.5000228 | 412.167 | coulomb, coulomb_low_level |
| `sr88.lifetime.5s18d_1d2.grafstrom1983` | 640 | 16 | ns | 6250.8183372 | 350.676 | coulomb, coulomb_low_level |
| `sr88.lifetime.5s19d_1d2.grafstrom1983` | 738 | 37 | ns | 8195.0120637 | 201.541 | coulomb, coulomb_low_level |
| `sr88.lifetime.5s20d_1d2.grafstrom1983` | 866 | 40 | ns | 9830.1531009 | 224.104 | coulomb, coulomb_low_level |
| `sr88.lifetime.5s21d_1d2.grafstrom1983` | 1023 | 51 | ns | 11249.251828 | 200.515 | coulomb, coulomb_low_level |
| `sr88.lifetime.5s22d_1d2.grafstrom1983` | 1190 | 60 | ns | 12560.953077 | 189.516 | coulomb, coulomb_low_level |
| `sr88.lifetime.5s7f_1f3.grafstrom1983` | 126 | 5 | ns | 48.78712214 | 15.4426 | coulomb, coulomb_low_level |

Two serial `fugu lifetime 88Sr 6_3S1 --temp 0` calls used an initially empty directory and produced identical stdout.

| Call | Wall time (s) | Peak RSS (bytes) |
| --- | --- | --- |
| First, cache miss | 27.31413275 | 2504163328 |
| Second, cache hit | 0.062072125031 | 4390912 |

The output and validation records explain the other review differences.

| Item | Result |
| --- | --- |
| Sr static clock differential polarizability | The stored value differs by one ULP. Replaying both binaries with the same cache gave 238.7532089038353 a.u. each. |
| Deleted resonance literals | No existing assertion required an exact deleted value. The open-core clock benchmark prints the 5.248 e a₀ Sr comparison value. |
| Lifetime CLI assertions | Sr 4_1D2 and Mg 4_3S1 now give lifetimes. Sr 61_3S1 at 300 K keeps 97.88493988326904 µs and reports no error bar for the mixed-source sum. |
| Yb mapper coverage | The generic configuration spelling and lifetime rules also expose four Yb lifetimes and one Yb dipole. They use the existing low-level Coulomb fallback. |
| Yb frequency status | All four Yb frequency rows remain judged failures. The mapped frequencies and r are identical across the snapshots. |
| Timing method | The sandbox denied a system query from the macOS time tool. Independent Python parents measured wall time and peak child RSS via getrusage. |
| Ground-truth gate | All five snapshots were written. The checks against the frozen failure list report the new fail and no-answer sets for review. |

Low-level references still without a mapping retain the reasons shown below.

| Element | Row | Reason |
| --- | --- | --- |
| Sr | `sr88.decay_rate.5s5p_1p1.table6` | inverse of the mapped lifetime row. |
| Sr | `sr88.decay_rate.5s5p_3p1.table7` | inverse of the mapped lifetime row. |
| Sr | `sr88.decay_rate.5s6s_3s1.table8` | inverse of the mapped lifetime row. |
| Sr | `sr88.decay_rate.5s5p_3p0-5s6s_3s1.partial` | same content as the mapped reduced E1 row. |
| Sr | `sr88.lifetime.5s6s_3s1.table9` | same number as sr88.lifetime.5s6s_3s1.table8. |
| Sr | `sr88.decay_rate.5s6s_3s1.table9` | inverse of the mapped lifetime row. |
| Sr | `sr88.decay_rate.5s5p_3p1-5s6s_3s1.partial` | same content as the mapped reduced E1 row. |
| Sr | `sr88.lifetime.5s6s_3s1.table10` | same number as sr88.lifetime.5s6s_3s1.table8. |
| Sr | `sr88.decay_rate.5s6s_3s1.table10` | inverse of the mapped lifetime row. |
| Sr | `sr88.decay_rate.5s5p_3p2-5s6s_3s1.partial` | same content as the mapped reduced E1 row. |
| Sr | `sr88.decay_rate.5s5p_3p2.table12` | inverse of the mapped lifetime row. |
| Sr | `sr88.decay_rate.5s2_1s0-5s5p_3p2.partial` | M2 decay, which fugu does not model. |
| Sr | `sr.decay_rate.5s4d_1d2_total.husain1988` | the same measurement as sr88.lifetime.5s4d_1d2. |
| Sr | `sr88.lifetime.5s5p_3p2.yasuda2004` | unequal error bounds; the compilation's 3P2 lifetime row is mapped. |
| Sr | `sr88.decay_rate.5s5p_3p2.yasuda2004` | same result as the 3P2 lifetime rows. |
| Sr | `sr.lifetime.5s4d_3d.miller1992` | the source does not say which J. |
| Sr | `sr.lifetime.5s5p_1p1.heinz2020` | Derived with a calculated input. |
| Sr | `sr.lifetime.5s6s_3s1.heinz2020` | Derived with a calculated input. |
| Sr | `sr.decay_rate.5s2_1s0-4d5p_1p1.nist2010` | State '4d5p 1P1' needs a unique supported LSJ or upper-threshold (nu, L, F) label. |
| Sr | `sr.decay_rate.5s5p_3p0-4d2_3p1.nist2010` | State '4d2 3P1' needs a unique supported LSJ or upper-threshold (nu, L, F) label. |
| Sr | `sr.decay_rate.5s5p_3p1-5p2_3p2.nist2010` | State '5p2 3P2' needs a unique supported LSJ or upper-threshold (nu, L, F) label. |
| Sr | `sr.decay_rate.5s5p_3p0-5p2_3p1.nist2010` | State '5p2 3P1' needs a unique supported LSJ or upper-threshold (nu, L, F) label. |
| Sr | `sr.decay_rate.5s4d_1d2-4d5p_1p1.nist2010` | State '4d5p 1P1' needs a unique supported LSJ or upper-threshold (nu, L, F) label. |
| Sr | `sr.decay_rate.5s5p_3p1-5p2_3p1.nist2010` | State '5p2 3P1' needs a unique supported LSJ or upper-threshold (nu, L, F) label. |
| Sr | `sr.decay_rate.5s5p_3p2-5p2_3p2.nist2010` | State '5p2 3P2' needs a unique supported LSJ or upper-threshold (nu, L, F) label. |
| Ca | `ca40.decay_rate.4s4p_1p1.degenhardt2002` | Derived with a calculated input. |
| Mg | `mg24.decay_rate.3s3d_1d2-3s3p_3p12.therkildsen2009` | Need a free-atom total spontaneous rate or an identified partial Einstein A multipole. |
| Mg | `mg24.decay_rate.3s3d_1d2-3s3p_3p1.therkildsen2009` | Derived with a calculated input. |
| Mg | `mg24.decay_rate.3s3d_1d2-3s3p_3p2.therkildsen2009` | Derived with a calculated input. |
| Mg | `mg.lifetime.3s3d_3d.aldenius2007` | State '3s3d 3D' needs a unique supported LSJ or upper-threshold (nu, L, F) label. |
| Mg | `mg.lifetime.3s3d_3d.kwiatkowski1980` | State '3s3d 3D' needs a unique supported LSJ or upper-threshold (nu, L, F) label. |
| Mg | `mg.lifetime.3s3d_3d.andersen1972` | State '3s3d 3D' needs a unique supported LSJ or upper-threshold (nu, L, F) label. |
| Mg | `mg.lifetime.3s3d_3d.schaefer1971` | State '3s3d 3D' needs a unique supported LSJ or upper-threshold (nu, L, F) label. |
| Mg | `mg.branching_ratio.3s4s_3s1-3s3p_3p2.aldenius2007` | The reference has no positive uncertainty. |
| Mg | `mg.branching_ratio.3s4s_3s1-3s3p_3p1.aldenius2007` | The reference has no positive uncertainty. |
| Mg | `mg.branching_ratio.3s4s_3s1-3s3p_3p0.aldenius2007` | The reference has no positive uncertainty. |
| Mg | `mg24.lifetime.3s3p_3p1.hansen2008` | The source describes a bound on the lifetime. |
| Mg | `mg24.lifetime.3s3p_3p2.jensen2009` | Is this a spontaneous lifetime or BBR-inclusive population loss at a specified temperature, with trap loss removed? |
| Ba | `ba.decay_rate.5d6p_3d1-6s2_1s0.de2008thesis` | State '5d6p 3D1o' needs a unique supported LSJ or upper-threshold (nu, L, F) label. |
| Ba | `ba.decay_rate.5d6p_3d1-6s5d_3d2.de2009` | State '5d6p 3D1o' needs a unique supported LSJ or upper-threshold (nu, L, F) label. |
| Ba | `ba.decay_rate.5d6p_3d1-6s5d_3d1.de2009` | State '5d6p 3D1o' needs a unique supported LSJ or upper-threshold (nu, L, F) label. |
| Ba | `ba.branching_ratio.5d6p_3d1-6s2_1s0.de2009` | Derived with a calculated input. |
| Ba | `ba.branching_ratio.6s6p_1p1-6s5d_3d1.de2009` | Need the upper and lower states and a fraction, odds or channel ratio convention. |
| Ba | `ba.decay_rate.5d6p_3d1-6s5d_3d1.niggli1987.de2015` | State '5d6p 3D1' needs a unique supported LSJ or upper-threshold (nu, L, F) label. |
| Ba | `ba.decay_rate.5d6p_3d1-6s5d_3d2.niggli1987.de2015` | State '5d6p 3D1' needs a unique supported LSJ or upper-threshold (nu, L, F) label. |
| Ba | `ba.decay_rate.5d6p_3d1-6s2_1s0.niggli1987.de2015` | State '5d6p 3D1' needs a unique supported LSJ or upper-threshold (nu, L, F) label. |
| Ba | `ba.decay_rate.6s2_1s0-6s6p_1p1.klose2002` | The reference has no positive uncertainty. |
| Ba | `ba.decay_rate.6s2_1s0-5d6p_3d1.klose2002` | The reference has no positive uncertainty. |
| Ba | `ba.decay_rate.6s2_1s0-5d6p_1p1.klose2002` | The reference has no positive uncertainty. |
| Ba | `ba.decay_rate.6s5d_3d2-6s6p_1p1.klose2002` | The reference has no positive uncertainty. |
| Ba | `ba.decay_rate.6s5d_3d1-6s6p_1p1.klose2002` | The reference has no positive uncertainty. |
| Ba | `ba.decay_rate.6s5d_1d2-6s6p_1p1.klose2002` | The reference has no positive uncertainty. |
| Ba | `ba.decay_rate.6s5d_3d1-5d6p_3d1.klose2002` | The reference has no positive uncertainty. |
| Ba | `ba.decay_rate.6s5d_3d2-5d6p_3d1.klose2002` | The reference has no positive uncertainty. |
| Ba | `ba.decay_rate.6s5d_1d2-5d6p_1p1.klose2002` | The reference has no positive uncertainty. |
| Yb | `yb171.lifetime.5d6s_3d1.beloy2012` | Is this a spontaneous lifetime or BBR-inclusive population loss at a specified temperature, with trap loss removed? |
| Yb | `yb171.lifetime.6s6p_3p1.beloy2012` | Is this a spontaneous lifetime or BBR-inclusive population loss at a specified temperature, with trap loss removed? |
| Yb | `yb174.lifetime.6s6p_1p1.takasu2004` | Derived with a calculated input. |
| Yb | `yb171.decay_rate.6s6p_3p0.xu2014` | Derived with a calculated input. |
| Yb | `yb171.decay_rate.6s6p_3p0.xu2014.neon` | Need a free-atom total spontaneous rate or an identified partial Einstein A multipole. |
| Yb | `yb.decay_rate.6s6p_3p1.xu2014.neon` | Need a free-atom total spontaneous rate or an identified partial Einstein A multipole. |
| Yb | `yb171.lifetime.6s6p_3p0.kroeze2025` | The lifetime requires the odd-isotope hyperfine-induced clock decay channel. |
| Yb | `yb171.lifetime.6s6p_3p0.siegel2024` | The lifetime requires the odd-isotope hyperfine-induced clock decay channel. |
