# Closing the feature gap: hyperfine structure, isotope shifts, and unmapped quantities

Date: 9 December 2026. Status: direction approved ("close this features gap"), design by the
reviewer, details open to correction.

## The gap

The frozen database holds 1,585 measured rows in seven quantities that fugu is not scored on.

| Quantity | Rows | Why fugu has no score |
| --- | ---: | --- |
| Hyperfine constants and splittings | 1,081 | No command prints a hyperfine constant for any state |
| Isotope shifts | 385 | No isotope-shift model runs; isotope records are copies |
| Branching ratios | 59 | Command exists, rows not mapped |
| Scattering lengths | 28 | Outside fugu's scope, stays out |
| Tune-out wavelengths | 18 | Command exists, rows not mapped |
| C6 coefficients | 14 | Command exists, rows not mapped |

A read-only diagnosis (agent, with CLI probes) found the following in the code.

- A four-component hyperfine calculation exists as a library function,
  `compute_hfs_a_4c` in `crates/fugu/src/dcb/hyperfine.rs:122`. It returns the constant A at
  several levels of theory (Dirac-Fock, with core polarization, with Brueckner orbitals). Only
  tests call it. The nuclear moments it needs sit in a test table. Atom data holds no nuclear
  magnetic moment and no quadrupole moment.
- There is no operator for the constant B (electric quadrupole), no hyperfine structure for two
  valence electrons, and no scaling of A along a Rydberg series.
- For alkalis the F label of a state is ignored without a message. `level 87Rb 20S1/2_F1` and
  `_F2` return the same energy. `level 87Sr 50_F4` returns a level although 87Sr has no such F.
- Two isotopes of one element differ only by copied anchors, an ionization-energy offset, or the
  reduced-mass Rydberg constant. The 87Rb to 85Rb shift of the D1 line comes out as -0.45 MHz
  against a measured +77.583 MHz. The 88Sr to 86Sr shift of the 689 nm line comes out as zero
  against a measured -163.8 MHz. The 174Yb to 172Yb shift of the 399 nm line comes out as zero
  against 531 MHz.
- The `isotope-shifts` branch added a per-level shift table for three Sr isotopes and a
  field-shift calculation for the two-electron model. It serves divalent atoms only and stores
  shifts level by level.
- Of the 385 isotope-shift rows, 312 belong to 48 transitions measured for three or more isotope
  pairs.

## One idea: an isotope is nuclear data applied to an element

Today each isotope is a separate file with its own copied numbers. The faults above all follow
from that. The design replaces it with one rule.

An element has one electronic model. An isotope adds five nuclear numbers: mass, spin, magnetic
moment, quadrupole moment, and charge radius. Every isotope-dependent output is computed from the
electronic model and these five numbers.

- A level of isotope A' is the level of the reference isotope plus a shift
  `K * (1/M' - 1/M) + F * (r2' - r2)`. K and F are two constants per level of the element. The
  normal mass shift part of K is exact. For a Rydberg level both the remaining part of K and F
  fall off as the electron leaves the core, so the shift tends to the shift of the series limit,
  which is what the reduced-mass Rydberg constant already gives.
- The hyperfine constant A of a level is an electronic factor times the magnetic moment over the
  spin. B is another electronic factor times the quadrupole moment. The electronic factors belong
  to the element, the moments to the isotope.

Adding an isotope then means adding one line of nuclear data. The copied files for 85Rb, 6Li,
40K, 41K, 172Yb and the rest go away, and the isotopes the database has rows for but fugu lacks
(the francium chain, 43Ca, 25Mg, 135Ba, 137Ba, 87Sr+) become reachable with no new code.

## Where the constants come from, and how they are judged

Each per-level constant (K, F, and the electronic hyperfine factors) has one of two origins, and
the output says which.

- Calculated. The hyperfine factor of a one-valence state comes from the existing four-component
  code. The field-shift constant F comes from the finite-difference calculation of the
  `isotope-shifts` branch. These are predictions and every measured row judges them.
- Fitted. Where an element has measured isotope shifts for several pairs, a build step fits K and
  F for all its transitions in one weighted least-squares problem (a King fit), with the charge
  radii as inputs with their uncertainties. Where a Rydberg series has measured hyperfine
  constants, the build step fits the smooth function `A * nu^3` of the binding energy, the same
  way quantum defects are fitted.

A fitted constant must not be judged by the rows that produced it. The rule is general and has no
list of exceptions: a row is scored against the model fitted without that row and without any
other row of the same transition and isotope pair (or the same state, for hyperfine). The shipped
constants use all rows. The score uses the left-out prediction. A transition with only two
isotope pairs has no left-out prediction from the fit, so its rows judge only the calculated
constants, or are information.

## What gets built, in order

1. **Map what fugu already computes.** C6, tune-out wavelengths and branching ratios, about 90
   rows. One general rule for rows whose species has no mass number: quantities that do not
   depend on the isotope at the row's precision map to the reference isotope of the element.
2. **Nuclear data table.** One file with mass, spin, magnetic moment, quadrupole moment and charge
   radius per isotope, each with uncertainty and source, for every isotope that appears in the
   database. Collected from the evaluated compilations by search agents, checked by the reviewer.
3. **`fugu hyperfine`.** A command that prints A for a state of a one-valence atom or ion from the
   four-component calculation, at each level of theory, and the stored measurement beside it when
   one exists. The state parser checks F against the nuclear spin and the electronic angular
   momentum and refuses an F that cannot exist. An F-resolved level energy uses the constant or
   says that it has none. This reaches about 490 rows of constant A in alkalis and ions.
4. **Isotope shifts.** The King fit as a build step, the level shift applied in one place for
   alkalis, ions and divalent atoms, `fugu transition` reporting the shift against the reference
   isotope. The per-level table of the `isotope-shifts` branch becomes the output of the fit
   instead of hand-entered numbers. This reaches the 312 rows with three or more pairs by
   left-out prediction and replaces the copied anchors.
5. **Later, each its own design.** The quadrupole operator for B (about 220 rows). Hyperfine
   structure for two valence electrons (87Sr, 171Yb, 173Yb low-lying states, about 65 rows). The
   Rydberg scaling of A (122 rows). Calculated mass-shift constants, which the old isotope plan
   left unfinished.

## What to expect

Calculated hyperfine constants of alkali S and P1/2 states are typically good to about one
percent, and worse for P3/2 and D states. Measurements are good to 0.07 MHz. The distance to
experiment will be large on most rows. That is the purpose of scoring them: the table will show
which states are within practical use and which level of theory closes the distance.

The King fit can match experimental precision on the left-out pairs where the data are
consistent, because it uses the linear structure the measurements themselves obey.

## Not in this design

Scattering lengths. Changes to motcap-rs or natwin. Any per-atom or per-state constant in code.
