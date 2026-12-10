# Why so many rows fail, and what to do next

Date 2026-12-10. Numbers are from the score snapshots of commit `e328705` on branch
`ground-truth`. The Sr dipole fix that is being merged moves 16 more rows from fail to pass and
is not counted here.

## Short answer

1,169 of 2,111 judged rows fail. There are four reasons, in this order of size.

1. The test is strict. A row passes when fugu is within three experimental error bars. 29 % of
   the judged rows are line and level frequencies with error bars of 1e-8 to 1e-11 of the value.
   ARC and PairInteraction fail about half of the rows they can answer under the same rule.
2. We added the hardest classes this week. Hyperfine structure alone accounts for 490 fails. An
   ab initio hyperfine constant is good to about 1 %, and the measurements are good to 1e-4 or
   better.
3. fugu's stored energies are old or rounded. About 320 fails are level energies and line
   frequencies where fugu is off by less than one part per million, and the cause is the number
   fugu stores, not its physics.
4. Real physics gaps. About 275 fails are lifetimes, decay rates, g-factors and Stark shifts
   where fugu is off by 10 % or more.

A fail therefore does not mean "useless". It means "not as good as the best measurement".

## The score

| Status | Rows |
| --- | ---: |
| Pass | 670 |
| Fail | 1,169 |
| No answer | 272 |
| Information only | 349 |

## Fails by cause

| Cause | Fails | Typical miss | Typical experimental error |
| --- | ---: | --- | --- |
| Hyperfine structure (constants, splittings, F-resolved lines) | 490 | 2 to 15 % of the constant, 1 to 20 MHz | 6e-4 of the constant |
| Stored energies (levels and lines without F) | 318 | below 1e-6 for 228 of them | 3e-11 for lines, 3e-8 for levels |
| Dynamics and response (lifetime, decay rate, g-factor, Stark shift, branching, polarizability, magic wavelength) | 275 | 10 % or more for 181 of them | 1 to 12 % |
| Isotope shifts | 74 | about 1 MHz (Yb), 9 MHz (Sr) | 3e-5 of the shift |
| Other | 12 | | |

The first two causes are 69 % of all fails.

## How large the misses are, by quantity

"r" is the miss divided by the experimental error bar. The relative miss is the miss divided by
the measured value.

| Quantity | Judged | Pass | Fail | No answer | Fails with r below 10 | Fails with relative miss below 1e-4 | Fails with relative miss above 10 % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Hyperfine constant | 647 | 84 | 356 | 207 | 54 | 0 | 152 |
| Transition frequency | 362 | 88 | 263 | 11 | 18 | 227 | 8 |
| Level energy | 244 | 100 | 132 | 12 | 41 | 126 | 0 |
| Isotope shift | 218 | 130 | 74 | 14 | 30 | 21 | 12 |
| Lifetime | 180 | 116 | 58 | 6 | 29 | 0 | 39 |
| g-factor | 109 | 35 | 74 | 0 | 31 | 5 | 35 |
| Stark polarizability | 74 | 15 | 59 | 0 | 3 | 0 | 56 |
| Decay rate | 66 | 9 | 54 | 3 | 41 | 0 | 51 |
| Hyperfine splitting | 46 | 4 | 37 | 5 | 2 | 1 | 0 |
| Branching ratio | 32 | 12 | 18 | 2 | 10 | 0 | 0 |
| Polarizability | 23 | 16 | 7 | 0 | 0 | 0 | 0 |

Two readings of this table.

- 353 of the 395 failing level and frequency rows miss by less than 1e-4, and 228 by less than
  1e-6. An experiment that needs to find a line would call these correct.
- 333 failing rows in five classes miss by more than 10 %. These are wrong by any standard: 152
  hyperfine constants (mostly P3/2 and D states), 56 Stark shifts, 51 decay rates, 39 lifetimes,
  35 g-factors.

## The same test applied to ARC and PairInteraction

Computed from the stored comparison cells, on the rows where the tool gives a value and fugu is
judged.

| Tool | Rows | Tool within 3 | fugu within 3 | fugu closer | Tool closer |
| --- | ---: | ---: | ---: | ---: | ---: |
| ARC | 431 | 187 (43 %) | 218 (51 %) | 266 | 165 |
| PairInteraction | 378 | 180 (48 %) | 175 (46 %) | 203 | 174 |

By quantity, fugu is ahead of ARC on level energies (35 against 22 of 115) and line frequencies
(84 against 66 of 166), level on lifetimes (72 against 73 of 107). PairInteraction is ahead of
fugu on level energies (62 against 41 of 121) and behind on line frequencies (31 against 50 of
127). The comparison columns hold no value for hyperfine, isotope-shift, Stark and two-electron
low-lying rows, so those classes have no comparison yet.

## What causes each block

### Hyperfine structure, 490 fails and 207 without answer

- fugu computes the magnetic-dipole constant A at one level of theory. Its median miss is 0.2 to
  3 % for S and P1/2 states and 15 to 80 % for P3/2 and D states (table in the hyperfine commit).
- Measurements reach kHz. An F-resolved Cs line fails by a median 2 MHz for this reason alone.
- 207 rows get no answer because the state is outside the radial box of the calculation
  (roughly n above 7 to 12).
- fugu has no quadrupole constant B, so F-resolved energies of J >= 1 states are refused, and
  161 measured B constants are not scored.
- My understanding, still to be backed by a citation, is that the best published calculations of
  alkali hyperfine constants quote 0.1 to 1 %. If so, "pass" is not a realistic target for any
  calculation in this class.

### Stored energies, 318 fails

Diagnosed earlier, with file and line in the phase 2 design (faults 1, 2 and 4).

- Citations have drifted from digits. The Ca+ ionization energy is the 1956 value, 6.6 GHz low
  (35 Ca+ fails with a median miss of 6.7 GHz). The 7Li 2P anchor is 519 MHz off (18 Li fails,
  median 508 MHz).
- Series are used outside the range they were fitted on. Sr 3D1 is fitted from n = 12 and used at
  n = 5 (13 Sr line fails with a median miss of 447 GHz).
- Hydrogen is a Bohr model with reduced mass (21 fails, median 12.6 GHz).
- Alkali levels with small misses: Na 0.018 cm^-1 (43 fails), K 4e-5 cm^-1 (30 fails), where the
  stored quantum defects are older than the measurements in the database.

### Dynamics and response, 275 fails

| Block | Fails | Median miss | Cause | Status of the cause |
| --- | ---: | --- | --- | --- |
| Yb g-factors | 65 | 11 % | not diagnosed | open |
| Yb Stark shifts | 59 | 69 % | P-series energies fitted on 7 points and extrapolated to n = 20 to 76 | diagnosed |
| Sr decay rates | 41 | 62 % | one-electron Coulomb integrals for lines to 5s6p, 5s5d, 5s7s, 4f | diagnosed; the CI table does not reach these levels yet |
| Sr lifetimes | 25 | factor 2.9 | Rydberg 1D2 and 3D2 states live 3 to 20 times shorter than fugu says | suspected: decay through the admixed doubly excited channel |
| Rb lifetimes | 10 | 8 % | not diagnosed | open |
| Ba decay rates | 10 | factor 2 | same as Sr | ten Ba rows pass after the Sr dipole merge |
| Branching ratios | 18 | 1 to 10 % | not diagnosed | open |

### Isotope shifts, 74 fails

The linear model (mass shift plus field shift) reaches the experimental error for Sr+, Ba+, Be+,
Ca+ and Ba. It cannot reach it for Yb, where measurements at Hz level show the known departure
from linearity, and for Sr, where older rows between excited states disagree with each other by
more than their error bars.

## Suggested next moves

Ordered by rows moved per unit of work, with the Sr machine first where two moves tie.

### 1. Build fugu's stored energies from the frozen database

Replace hand-copied anchors, ionization energies and series parameters by a build step that fits
them to the measured rows, with whole sources held out to judge the fit. This is work package 1
of the phase 2 design. It addresses the 318 stored-energy fails and the absolute frequencies of
every Sr isotope (the 689 nm line is 127 MHz off today). It is mechanical once the holdout rule
is fixed, so Codex can do most of it.

### 2. Use the measurement where one exists, and score the calculation beside it

For a hyperfine constant, a dipole element or a low-lying level that the database holds, fugu
returns the measured value with its row, and prints its own calculation next to it. The
scoreboard keeps judging the calculation only.

- For the user of the twin: fugu is never worse than the literature on anything measured.
- For the scoreboard: nothing is hidden, because a stored value never judges itself.
- For hyperfine structure this is the only route to experimental precision. Add a series
  scaling law (A times the cube of the effective quantum number is nearly constant along a
  series) so that Rydberg states get an answer and held-out measurements test it. That would
  answer most of the 207 rows without one.

This needs a decision, because it changes what fugu is: a calculator with a curated data layer,
not only a calculator.

### 3. Sr physics for the machine

- Extend the two-electron CI table upward (5s6p, 5s5d, 5s7s) with a larger box, and add E2 and M1
  decay. Covers the 41 Sr decay-rate fails, the 1D2 lifetime and the 3P2 lifetime.
- Ground and clock-state polarizability from the same table, so that tune-out wavelengths near
  689 nm and the ground-state C6 are computed and not looked up.
- Rydberg D-state lifetimes. Diagnosed on 2026-12-10
  (`/private/tmp/claude-501/s/121546893988/scratchpad/diag-srtau/report.md`): the doubly excited
  channels of a level never radiate in fugu's lifetime sum, and their weight times a plausible
  width reproduces the missing rate within a factor of two for all 14 D states. Vaillant, Jones
  and Potvliege (2014) already showed that these perturbers set the D-state lifetimes, so this is
  a known effect to implement, not a new result. The fix is a coherent sum over all channels of
  both levels.

### 4. Diagnose the two Yb blocks

124 fails (g-factors and Stark shifts) with one cause known and one unknown. A read-only
diagnosis costs little and tells whether one fix covers both.

### 5. Report two numbers per class

Keep "within three error bars" as the target, and print the median relative miss next to it. The
first says how far fugu is from the best experiment. The second says how far it is from being
usable. A cited "needed accuracy" exists so far only for the magic wavelength and the trap
polarizability, so a third column for practical need has to wait for a second literature pass
through gate-design papers.

## What a first paper could say

The comparison above is already a result: a frozen database of 5,918 rows, one rule, three tools.
I know of no public atomic-structure tool that is scored this way; that claim needs a literature
check before it goes into a paper. Moves 1 and 2 make fugu's column clearly
better than the others on energies; move 3 adds the two-electron low-lying rows that the other
tools cannot answer at all.
