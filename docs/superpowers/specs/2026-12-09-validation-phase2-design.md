# Validation phase 2: fix mechanisms, not rows

Date: 9 December 2026. Status: proposal, not yet approved.

## Why this document exists

Phase 1 built a frozen database of 5,918 measured values and scored fugu against it. Of the rows
fugu is judged on, about 500 pass, 221 fail and 205 get no answer because fugu prints no
uncertainty. Four read-only diagnoses traced the failures into the code. They do not have 221
causes. They have five, and each is a way of building the package, not a wrong number.

A plan that repairs the worst rows one at a time would add more special cases to code that already
has too many. This plan replaces each faulty mechanism with one general mechanism and lets the
scorecard of all 18 elements say whether it works.

## The target

The target is to match experimental precision. For every measured row the score is the distance
`r = |fugu - measured| / (experimental uncertainty)`. A calculation that is as good as the
experiment has `r` below 3 on almost every row and a median near 0.7. This needs no error bar
from fugu, so the test no longer depends on one. fugu's own uncertainty stays in the output as
information and is treated as described under WP2.

The frozen database is also the record of how well experiments measure each quantity, so the
table of median `r` per quantity and element says how far fugu is from being useful, and which
mechanism to fix first.

## What the diagnoses found

Evidence is given as file and line in this worktree. Items marked (agent) were verified by a
diagnosis agent with CLI probes and not re-checked by the author of this document.

### Fault 1. Stored numbers have no uncertainty and no checked source

- A low-n anchor is stored as `(f64, String)` (`crates/fugu/src/atoms.rs:91`). It has no sigma.
  `alkali_level_unc` then borrows the ionization-energy sigma with fixed floors
  (`crates/fugu/src/uncertainty.rs:314-322`).
- Citations have drifted from digits (agent). `atoms/39K.json` cites Peper 2019 but holds older
  quantum defects that differ by 3e-5, six times the stated sigma. `atoms/40Ca+.json` cites
  Andrijauskas 2021 but uses the 1956 ionization energy, 6.6 GHz lower. The 7Li 2P anchor is
  519 MHz off.

### Fault 2. Models are used outside the range they were fitted on, with a flat error bar

- Sr 3D1 is fitted from n = 12 and used at n = 5, where it misses by 148.6 cm^-1 (agent).
- Yb 3P0, 3P1, 3P2 are fitted on 7 points at n = 6 to 12 with up to 6 parameters and used at
  n = 20 to 76. The 3P0 miss at n = 20 is 11.3 cm^-1 against a stated 0.003 (agent).
- The Na D series starts its two-term formula at n = 6, where it misses by 0.58 cm^-1 (agent).
- The uncertainty of a Sr or Yb level is `0.003 + 0.01 * closed_mix` cm^-1 whatever the distance
  from the fitted range (`uncertainty.rs:551-552`).

### Fault 3. Uncertainties are declared, not computed

- Each class of output has a constant: 0.3 % or 1 % for alkali dipole elements
  (`uncertainty.rs:617-653`), 0.4 % for polarizabilities (`:796`), 1.5 % for Stark shifts
  (`:1072`), 6 % for Sr and Yb lifetimes (`:1395`). The comments name the few cases each constant
  was checked on, some of them against ARC or PairInteraction and not against a measurement.
- `mqdt_fit_unc` computes the sigma of fitted parameters, and no level uses it (agent).
- The ionization energy is counted twice in a transition frequency although it cancels (agent).
- g-factors, decay rates, tensor polarizabilities and the lifetime that includes photoionization
  have no uncertainty at all. That is the 205 "no answer" rows.

### Fault 4. One physics, several code paths, chosen by atom

- 174Yb levels come from in-house fits in `divalent.rs`, while the published Kuroda and Peper
  series parameters sit in `hyperfine_mqdt.rs:1340-1356` and only 171Yb uses them (agent). The
  174Yb 3D3 series is 0.5 to 0.7 GHz off for this reason alone.
- Isotopes are separate catalog files made by copying. 85Rb is 87Rb shifted by the difference of
  the ionization energies, so every 85Rb line equals the 87Rb line. 172Yb copies 174Yb (agent).
- State labels come from a fixed offset, `round(nu + 3.952)` (`divalent.rs:249`). When the true
  quantum defect drifts, labels shift by one and a state is lost (agent).
- `uncertainty.rs` branches on `atomic_number() == 70` and `== 38`.

### Fault 5. Missing physics is silent

- The sum over states for a polarizability clamps its lower limit to the S shell
  (`alkali.rs:1781`), so the 5D term is dropped from Cs 6P. That term is 1,098 of the 1,328 a.u.
  The same clamp hits Rb 5P and K 4P. The tensor part has the opposite sign to the measurement
  (agent).
- Hydrogen is a Bohr model with reduced mass: no fine structure, no Lamb shift, 2S and 2P
  degenerate, and a stated relative uncertainty of 1e-10 (`uncertainty.rs:388-392`, agent).
- Sr and Yb lifetimes use Coulomb radial integrals without core polarization, so the 6s 3S1 rate
  is 2.1 times too small. Closed channels never radiate, blackbody photoionization is set to
  zero, and a level that fails to solve is skipped without a message (`divalent.rs:937-1044`,
  agent).
- A spurious 4 1P1 root at 22,555 cm^-1 adds 22 % to the decay rate of 20 1S0 (agent).

## Design principles

1. A number in the catalog is a value, a sigma and a pointer to a row of the frozen database.
   Nothing else may be stored.
2. The catalog is built, not edited. A build step fits series parameters to measured rows and
   writes parameters, covariance and the fitted range.
3. An uncertainty is the output of a computation on those inputs. No constant in code.
4. One code path per physical model. Species differ by data only.
5. A model says where it is valid. Outside that range it returns a wider, computed uncertainty or
   no answer. It never returns a confident number.
6. Rows that feed the build cannot judge the result.

## Work packages

### WP0. Guards, before any fix

- The regression report flags every row whose fugu sigma grew, and each needs a written reason.
  This closes the loophole of fixing a failure by inflating an error bar.
- Two numbers per class in every scorecard: coverage (share of rows with |pull| <= 3, target
  99 %) and sharpness (share with |pull| <= 1, expected near 68 %). An error model that passes by
  being too wide shows up as sharpness near 100 %.
- A build check rejects species or state names in uncertainty code, and a catalog number without
  a database row.
- The older hand-written Sr mappings move to the strict rule: no sigma, no answer.
- Data hygiene found by the diagnoses: render Table S19 of Peper 2025 and settle whether the ten
  skipped Yb rows are 3P1 states; check whether the Bai 2020 Cs Stark rows state a fit-only
  uncertainty, which the existing rule leaves out; map the 190 Sr rows whose species is given as
  "Sr".

### WP1. The catalog as a generated artifact

- Type: `Datum { value, sigma, row }` for every anchor, threshold and series parameter. A series
  carries its parameter covariance and its fitted range.
- Build: `tools/build_atoms_db.py` already generates the catalog files. It gains a fitting step
  that reads `benchmarks/ground_truth` and fits Rydberg-Ritz or multichannel parameters by
  weighted least squares. The number of terms is chosen by an information criterion, so a fit of
  6 parameters to 7 points cannot happen.
- Where a published model exists (Peper and Kuroda for Yb, Vaillant for Sr), the build ports its
  parameters from the database rows of that paper, digit for digit, by script.
- Holdout: for each series the build withholds whole sources where two or more exist, and every
  third level otherwise. Withheld rows judge. Rows used by the fit are scored for information
  only, as the existing `catalog_input` class already does.

### WP2. Uncertainty as a computation

Recommended approach: ensemble propagation. Draw N parameter sets from the stored covariance, run
the same solver on each, and report the spread.

- It is one mechanism for every output: energies, intervals, matrix elements, lifetimes, Stark
  shifts, g-factors, C6.
- Correlations come for free. The ionization energy cancels in an interval because every member
  of the ensemble uses the same draw.
- It handles the nonlinear cases that a fixed percentage cannot. A Stark shift with a perturbing
  level 0.008 away in effective quantum number gets a large spread, because the perturber moves
  across the pole within the ensemble.
- Cost: N = 32 to 64 solver runs per query, cached per atom.

Alternatives considered:

- Analytic Jacobians by automatic differentiation. Faster at run time, but every solver must be
  made differentiable, including root finding near poles. Worth doing later for speed.
- Keep the constants and recalibrate them on the database. Cheapest, and exactly the practice
  this plan is meant to end.

Parameter spread covers one kind of error only. There are three kinds, and a systematic method
exists for two of them.

| Kind of error | Systematic method | Applies to |
| --- | --- | --- |
| Input: the measured numbers the model is built from | Ensemble propagation, as above | Every method |
| Numerical: grid, basis size, truncated sums | Repeat the calculation at two resolutions and take the change; for a sum over states, the deficit against the oscillator-strength sum rule | Every method |
| Model: physics the method leaves out | None from first principles | See below |

Model error can only be estimated from outside the model. The rule of this plan is that fugu
does not guess it.

- Available. Held-out measurements of the same class and regime exist. The model error is one
  scale factor per method, fitted so that held-out pulls have unit width. It may depend on
  physical variables such as effective quantum number and closed-channel fraction, never on the
  atom. Coverage is tested. Only these outputs carry an error bar and can be judged.
- Not available. Everything else. fugu prints the value, the input and numerical parts as
  separate numbers, and the words "uncertainty not available" with the reason, for example "no
  measurement of this quantity above n = 20". A scorecard treats it as no answer.

A third route may be added later, and only from the literature. Internal signs of error exist:
the change between two adjacent levels of theory, the difference between the length and velocity
forms of a dipole matrix element, the spread between two independent methods. None is a bound.
Whether and how the atomic-theory community turns them into error bars is being surveyed. A
diagnostic enters fugu only with a citation for the method and a test on the measured rows that
it covers the true error. Until then those outputs are "not available".

For a correlated many-body method such as coupled cluster, the largest error is the part of the
correlation the method leaves out. Neither ensemble propagation nor automatic differentiation can
see it, because both only move the inputs of a fixed model. This plan does not claim a systematic
error estimate for every method. It claims that fugu states an error bar only where the method is
named, cited and tested, and says so plainly everywhere else.

The prediction band of a fit widens by itself outside the fitted range once the covariance is
used, so extrapolation needs no separate rule. An output whose nearest held-out measurement is outside the
regime is "not available".

### WP3. One code path per physics

- Series and labels. One multichannel engine for all two-electron atoms, reading its model from
  data. Labels follow each series by continuity of the quantum defect and channel fractions. All
  roots are kept, and a root below the fitted range is reported as outside the model.
- Isotopes. One rule for every species: level(isotope) = level(reference isotope) + shift. The
  shift is a measured row where one exists and a mass plus field shift otherwise, each with its
  sigma. This absorbs tasks 4 and 5 of the isotope-shift plan and extends them to the alkalis.
- Complete sums. Polarizabilities of every state go through the Sternheimer solver that the
  ground state already uses (`sternheimer_rpa_continuum`), which includes the continuum and has
  no window to clamp. The sum rule becomes a built-in completeness test.
- One-electron limit. Dirac energies with recoil for hydrogen-like systems, with the omitted
  radiative terms as the model error.
- Sr and Yb decay. Finish the validity-domain switch of the low-n dipole plan so low levels use
  the configuration-interaction dipoles. Add core-polarization-corrected radial integrals,
  radiative decay of closed channels, and blackbody photoionization. A channel that cannot be
  computed is reported and widens the uncertainty.

### WP4. Coverage for the Sr machine

Order by what a tweezer experiment needs: Rydberg levels, lifetimes, Stark shifts and C6 for
gates first, then isotope shifts and hyperfine structure for 87Sr. 30 hyperfine constants and 14
g-factor rows are quantities fugu cannot compute today.

## Survey before stage 1

Error estimation for atomic calculations is an open problem, so stage 1 does not start from this
document alone. A literature survey is under way on three questions: what the atomic-structure
community does (hierarchy convergence, gauge agreement, scaling, evaluation against experiment),
what neighbouring fields do when the main error is truncation of a many-body expansion (nuclear
effective field theory, coupled-cluster thermochemistry, ensemble density functionals), and what
statistics and metrology prescribe for stating and testing an uncertainty. Its references go into
the knowledge base, and the uncertainty section above is rewritten with citations before any
code is planned.

## Research directions

- Calibrated uncertainty for atomic-structure calculators. No public tool states error bars that
  are tested against thousands of measurements. Coverage and sharpness on a frozen, held-out set,
  with ARC and PairInteraction beside it, is a result on its own and a candidate first paper.
- Do internal diagnostics predict the true error? On the rows with held-out measurements, compare the actual residual
  with the hierarchy step and with the length-velocity difference, per method. If a diagnostic
  covers the residual in 95 % of measured cases after one scale factor, it can carry the error
  bar into regimes with no measurement. If it does not, that is worth knowing and publishing too.
- Model-error models. A Gaussian process over effective quantum number in the style of Kennedy
  and O'Hagan, or conformal prediction for coverage without distribution assumptions, in place of
  the single scale factor.
- Joint multichannel fits. Fit energies, lifetimes, g-factors and Stark shifts of a series
  together, as Peper and others did for Yb, so that channel mixing is constrained by more than
  energies. Sr has no such model with dipoles.
- Consistency of isotope data. King-plot linearity as a third self-check of the database, next to
  pair agreement and Ritz closure.
- Lifetimes of perturbed Sr Rydberg states. Measured lifetimes of the 1D2 series are up to ten
  times shorter than fugu's. Closed-channel decay is the suspected cause and is a publishable
  comparison of model against measurement.

## Order and gates

| Stage | Content | Gate |
| --- | --- | --- |
| 0 | WP0 | Report shows sigma changes, coverage and sharpness; build checks in place |
| 1 | WP1 and WP2 for level energies of all species | Held-out energy rows: coverage at least 99 %, sharpness between 55 % and 80 % |
| 2 | WP3 isotopes and complete sums | Isotope and polarizability failures gone without any sigma growing unexplained |
| 3 | WP3 series, labels and decay for Sr and Yb | Sr scorecard: no failure, no missing answer on mapped rows |
| 4 | WP4 and the write-up | Sr coverage of the gate-relevant quantities |

Each stage is one plan for Codex, written after the stage before it has passed its gate.

## What this plan does not do

- It does not change a database row because fugu disagrees with it.
- It does not tune a number until a row passes.
- It does not touch motcap-rs or natwin.

## Decisions taken

1. The two real bugs found by the diagnoses, the clamp in the polarizability sum and the sign of
   the tensor part, are fixed in stage 0. Each fix comes with a structural test, not a tuned
   number.
2. The first uncertainty engine is ensemble propagation for input errors and a two-resolution
   check for numerical errors. Automatic differentiation is not needed for
   this and would not reach the model error either. Model error is stated only where held-out measurements exist, and is
   "not available" elsewhere.
3. Holdout is by source. When two or more papers measured levels of a series, all rows of one
   paper are kept out of the fit and used only to judge it. A paper's rows share its systematic
   errors, so rows of the same paper on both sides would make the test too easy. With a single
   paper, every third level is kept out.
