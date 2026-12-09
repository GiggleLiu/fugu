# Low-lying divalent line strengths and isotope shifts: design

**Date:** 2026-12-08
**Status:** draft for review. Nothing here is implemented.
**Plans:** `docs/superpowers/plans/2026-12-08-divalent-low-n-e1.md`, `docs/superpowers/plans/2026-12-08-isotope-shifts.md`
**Roadmap links:** decisions 2 (validity domains), 4 (honest errors) and 5 (single many-body engine) of `docs/superpowers/plans/2026-12-07-polished-core-roadmap.md`.

## 1. What is wrong today

Found on 2026-12-08 while validating a Raman-gate design for the 88Sr fine-structure qubit.

| Command | fugu | Reference | Cause |
|---|---|---|---|
| `transition 88Sr 5_3P0 6_3S1` | 1.354 e a0 | 1.970(17) | Coulomb-approximation radial integral used at nu = 1.9 and 2.5 |
| `transition 88Sr 5_3P1 6_3S1` | 2.390 | 3.439(29) | same |
| `transition 88Sr 5_3P2 6_3S1` | 3.214 | 4.526(36) | same |
| `lifetime 88Sr 6_3S1 --temp 0` | 28.16 ns | 13.89(21) ns measured | same |
| `lifetime 88Sr 5_1P1`, branch to `4_1D2` | 1.378e5 /s | 5.3(5)e3 /s or 9.3(4)e3 /s measured | same |
| `lifetime 88Sr 4_1D2 --temp 0` | infinite | 412(10) us measured | low-n anchors are pure LS, so intercombination E1 is exactly zero |
| `transition 86Sr 5_1S0 5_3P1` | same frequency as 88Sr | shifted by -163.8174(2) MHz | `atoms/86Sr.json` copies the 88Sr level table and `Ip_cm` |

The code path is `DivalentAtom::reduced_e1` (`crates/fugu/src/divalent.rs`), which calls
`radial_e1_rydberg(nu1, l1, nu2, l2, 0.0)` for every pair that is not in the six-atom lookup
`low_lying_resonance_e1`. The angular factors, two-electron normalisation and Einstein-A
convention are correct (checked by an independent read of the source). The output carries a
flat 5 % uncertainty, so nothing warned that the method was outside its domain. No test or
benchmark row covers a low-lying divalent line other than through the lookup.

fugu already contains the right physics. The ZORA `ci_rpa.rs` engine gives
`|<5s5p 3P0 || d || 5s6s 3S1>| = 1.986 e a0` (fitted from the pole of `fugu pol 88Sr 5_3P0`
at 19 wavelengths, residual 0.2 %). The four-component engine `dcb/ci_mbpt.rs` gives
`|<1S0 || d || 1P1>| = 5.2556` for Sr against 5.252(6) measured, in 35 s on a laptop
(`fugu dcb --z 38 --mass-number 88 --divalent-clock`).

## 2. Decisions

1. **Engine.** Low-lying divalent E1 amplitudes come from the four-component
   `CI + Sigma_1 + Sigma_2(RPA)` engine in `crates/fugu/src/dcb/ci_mbpt.rs`. It is the engine
   the roadmap keeps. `ci_rpa.rs` is not extended.
2. **One general matrix element.** A single function gives `<Psi_f(J_f) || D || Psi_i(J_i)>`
   for any two CI sector eigenstates with the RPA-dressed, Brueckner-normalised one-body
   dipole. The existing `J = 0 -> 1` vector routines become special cases of it and are
   tested against it.
3. **Validity domains.** `DivalentAtom::reduced_e1` dispatches by domain.
   Both levels are low-n anchors: four-component CI amplitude.
   Both levels are series members above the anchors: existing channel-weighted Coulomb integral.
   One of each: Coulomb integral, with provenance and uncertainty that say the domain is not validated.
4. **Energies.** In spectroscopy-assisted mode the transition frequency in the rate uses the
   measured anchor energies and only the amplitude is computed. In data-free mode both come
   from the CI.
5. **Published values.** The existing lookup `low_lying_resonance_e1` keeps its role as a
   labelled published-reference substitution in spectroscopy-assisted mode, so no shipped
   number changes for those lines. The same values become referee rows for the CI. No new
   literature amplitudes are embedded. The three-line table on branch
   `sr-triplet-e1-reference` is not merged.
6. **Referee before wiring.** The gates of section 3 are fixed now. The CI is scored against
   them before it is wired into any command. If a gate fails, the result is reported and that
   class of lines stays on its current path with an explicit out-of-domain label. Tolerances
   are not changed after the fact.
7. **Uncertainty.** The flat 5 % goes. Published substitutions carry the published sigma. CI
   amplitudes carry the spread between two basis sizes, and the basis string names the
   referee class RMS. Out-of-domain Coulomb values carry no sigma and say
   "model discrepancy unquantified".
8. **Latency.** The first low-n query for a species runs the engine (about 35 s for Sr) and
   stores the amplitude table through `dcb::cache::DcbCacheStore`. Later queries read it.
9. **Isotopes, measured part.** Atom records gain an optional `isotope_shifts` block of
   measured level shifts relative to a reference isotope, each with sigma and citation.
   Anchor energies of the isotope are reference energy plus shift. A level with no listed
   shift keeps the reference energy and the output says so.
10. **Isotopes, computed part.** Mass-shift and field-shift constants per level from the same
    four-component CI are a research track with its own referee (section 4). Nothing computed
    becomes a default until its gate passes.

## 3. Referee for line strengths (frozen)

Values read from Pucher, Kristensen and Kroeze, "88Sr Reference Data", arXiv:2507.10487v2,
Tables 6 to 10 and section 5.2, unless noted.

| id | Quantity | Reference | Kind | Gate |
|---|---|---|---|---|
| sr_1s0_1p1 | 88Sr `|<5s2 1S0 || d || 5s5p 1P1>|` | 5.252(6) e a0 | from measured lifetime 5.255(12) ns | 3 % |
| sr_1s0_3p1 | 88Sr `|<5s2 1S0 || d || 5s5p 3P1>|` | 0.15102(15) e a0 | from measured lifetime 21.28(4) us | 20 % |
| sr_3s1_tau | 88Sr lifetime of 5s6s 3S1 | 13.89(21) ns | measured, four experiments | 5 % |
| sr_3s1_beta | 88Sr 3S1 branching to 3P0, 3P1, 3P2 | 0.1161(10), 0.3405(24), 0.5432(25) | theory (UDel portal) | report only |
| sr_1d2_tau | 88Sr lifetime of 5s4d 1D2 | 412(10) us | measured, Husain and Roberts 1988 | report only |
| sr_1p1_1d2 | 88Sr rate 5s5p 1P1 to 5s4d 1D2 | 5.3(5)e3 /s, branching 1:3.6(3)e4 (Okamoto, Aoki, Torii, arXiv:2510.22184v3, Table I) and 9.25(40)e3 /s, branching 1:20 500(900) (Cooper 2018) | the two values disagree. The reference-data paper lists Cooper's under experiment, Okamoto's abstract calls it a theoretical prediction | report only |
| sr_1d2_beta | 88Sr 1D2 branching to 3P2 | 0.177(4) (Okamoto Table I) and 0.196(56) (theory) | measured and theory | report only |
| mg_1s0_1p1 | 24Mg resonance line | 4.12 e a0 | value already in `low_lying_resonance_e1` | 3 % |
| ca_1s0_1p1 | 40Ca resonance line | 4.94 e a0 | same | 3 % |
| ba_1s0_1p1 | 138Ba resonance line | 5.47 e a0 | same | 3 % |
| mg_1s0_3p1, ca_1s0_3p1, ba_1s0_3p1 | intercombination lines | 0.00561, 0.0315, 0.517 e a0 | same | report only |

174Yb needs the open-core sector and is scored but not gated.
The Okamoto numbers were read from the v3 PDF on 2026-12-08. The same paper gives the total 1D2 decay rate as 2.37(1)e3 /s, which is 422 us and agrees with 412(10) us.

## 4. Referee for isotope shifts (frozen)

All from arXiv:2507.10487v2, Tables 6, 7, 8, 9, 10, 11 and 12. Shifts are `nu(A) - nu(88)`.
87Sr values are centre-of-gravity shifts.

| Line | 84Sr | 86Sr | 87Sr | Original source |
|---|---|---|---|---|
| 1S0 to 1P1, 461 nm | -275(3) MHz | -126(2) MHz | -47(2) MHz | weighted means of inconsistent data, Birge ratios 12.5, 10.7, 7.2 |
| 1S0 to 3P1, 689 nm | -351.496(5) MHz | -163.8174(2) MHz | -62.186(12) MHz | Miyake 2019, Ferrari 2003, Courtillot 2005 |
| 1S0 to 3P0, 698 nm | -349.656(10) MHz | -162.939(11) MHz | -62.188 134 004(10) MHz | Miyake 2019, Takano 2017 and others |
| 1S0 to 3P2, 671 nm | | | -62.91(4) MHz | Trautmann 2023 |
| 3P0 to 3S1, 679 nm | | | +7.29(30) MHz | Courtillot 2005 and others |
| 3P1 to 3S1, 688 nm | | | +7.29(30) MHz | Courtillot 2005, Miyake 2019 |
| 3P2 to 3S1, 707 nm | | | +8.0(3) MHz | Courtillot 2005, Trautmann 2023 |

Derived level shifts relative to the ground state of the same isotope follow by addition.
For 87Sr the three routes to 5s6s 3S1 give -54.90(30), -54.90(30) and -54.9(3) MHz.

Scale of the terms for 689 nm, 86 relative to 88: the normal mass shift is -63.1 MHz of the
measured -163.8 MHz. The remaining -100.7 MHz is specific mass shift plus field shift, so a
mass-scaled Rydberg constant alone cannot give isotope shifts.

Gate for the computed track: predicted 689 nm and 698 nm shifts for 86Sr and 84Sr within
10 % of the table. The 461 nm row and the 0.88 MHz difference between 3P1 and 3P0 are
reported and not gated. The field-shift term needs the change of the nuclear charge radius,
which fugu takes from Angeli and Marinova 2013. Each prediction carries that radius
uncertainty. A miss that lies inside it counts as inconclusive, not as a pass.

## 5. Not in scope

Hyperfine-resolved transition strengths, E2 and M1 lifetimes, the 3P2 polarizability, and
amplitudes between a low-lying level and a Rydberg level. The last one is labelled, not fixed.

## 6. Reference inputs for the computed isotope track

Read from primary sources on 2026-12-08.

Nuclear rms charge radii, Angeli and Marinova 2013, IAEA table `charge_radii.csv`:
84Sr 4.2394(24) fm, 86Sr 4.2307(20) fm, 87Sr 4.2249(19) fm, 88Sr 4.2240(18) fm.

Helium `<p1 . p2>` in atomic units for infinite nuclear mass, with `<p1 . p2> = -<nabla1 . nabla2>`
and first-order shift `+(m/M) <p1 . p2>`. Values as printed (operator Q33):
1s2 1S 0.159069 (arXiv:1612.06142 Table II), 1s2s 3S 0.007442 (arXiv:1610.04060 Table II),
1s2p 3P -0.064572 (arXiv:1610.04060 Table II), 1s2p 1P 0.046045 (arXiv:1612.06142 Table II).
