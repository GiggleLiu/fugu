# Validation strategy for fugu: design

Date: 9 December 2026. Status: approved by the user on 9 December 2026.

## 1. Why

A user asked fugu for the Sr 5s5p ³P₀ to 5s6s ³S₁ line strength and got 1.354 e a₀ with a 5 % error bar. The measured value is 1.970(17). The formula behind the number is sound for Rydberg states and was applied to states with effective quantum number near 2.

An audit of the repository on 9 December 2026 found a class of fault, not one bug.

- The same Coulomb integral has 14 call sites in 6 files and no call site checks its range.
- `uncertainty.rs` attaches flat constants: 5 % to every divalent dipole, 6 % to divalent lifetimes, 8 % to divalent C6, 1.5 % to every Stark shift.
- No test compares a divalent dipole between two excited low-lying states with an external number. The 20 rows of `benchmarks/precision_rows.json` are display-only.

## 2. The strategy

One test, applied to everything fugu prints.

> **fugu's own error bar must cover the measurement.**

For a measured value `ref ± s_ref` and a fugu output `calc ± s_calc`, the pull is `(calc - ref) / sqrt(s_calc^2 + s_ref^2)`. A row passes when the absolute pull is at most 3. A failing row breaks the build.

Three parts make this work.

1. **A ground-truth database of measurements.** One JSON file per element under `benchmarks/ground_truth/`, for example `Sr.json`. Each row holds a value exactly as its source prints it, the uncertainty, the unit, the source with a table or page locator, and the source's own convention. The database knows nothing about fugu, so other tools can use it. A second file per element, `Sr.fugu.json`, maps a row id to the fugu CLI call that produces the same quantity and to the unit or convention change needed to compare.
2. **The coverage test.** It runs every row and applies the pull rule. No tolerance is chosen by hand, so there is nothing to tune.
3. **No measurement, no error bar.** A quantity class of a species with no ground-truth row prints its number with the label `unvalidated` and without an uncertainty. The published catalog leaves it out.

Nothing else is prescribed. A failing row can be fixed in three ways only, and all three are honest: improve the method, widen the error bar to what the data support, or stop answering for that range. Range checks and calibrated error bars are therefore consequences of the test and need no machinery of their own.

The Sr fault would have failed this test with a pull of about −9.

### One extension for states with no measurement

Where two independent methods inside fugu both give an answer, the same pull rule is applied between them. For example, the Coulomb integral and the four-component CI table are compared on every Sr level they share. A disagreement marks the cell without any literature value.

## 3. Rules for references

The test is only as strong as the rows.

- A row is taken from the primary source by one agent and re-read from the source by a second agent that does not see the first entry. No number comes from memory.
- Rows are entered before fugu is scored against them, and never edited or removed because of a score.
- The agent that writes fugu code does not enter rows.
- Only measurements decide pass or fail. Published calculations and other codes (ARC, PairInteraction) may be listed for information.

## 4. Approaches considered

- **A. Measure first (chosen by the user on 9 December 2026).** Build the Sr ground-truth file, score fugu as it is, then fix by priority.
- **B. Guard first.** Add range checks at all 14 call sites before measuring. The size of the problem stays unknown.
- **C. Wholesale comparison with ARC and PairInteraction.** Those codes share fugu's approximations, so their errors correlate with fugu's.

Calls made by the author, not yet confirmed by the user: species order Sr, then Yb, then Rb and Cs, then the rest.

## 5. Phases

1. **Measure Sr.** Ground-truth rows for ⁸⁸Sr and ⁸⁷Sr, the coverage test, and a scorecard of fugu as it is today. No physics code changes. Rows that fail today are listed in `benchmarks/ground_truth/open_failures.json`. The test asserts that the failing set equals that list, so the build stays green, a new failure breaks it, and each fix removes a line.
2. **Fix what fails, worst first.** The low-n line-strength work already in progress is the first fix. The scorecard shows its rows leave the failure list.
3. **Repeat for Yb, then Rb and Cs, then the rest.**

The scorecard is one generated table: every row with its deviation and pull, and every quantity class per species with its row count and status. It is the only report.

## 6. Limits

- The test shows agreement where measurements exist. Many divalent cells outside Sr and Yb will end as `unvalidated`. That is the honest label.
- It adds no physics method and tunes no parameter.

## 7. Sources to consult for Sr

This list names where to look and carries no values. The citations are from memory, and an entry agent that finds one wrong corrects it.

- Levels and transition frequencies: NIST Atomic Spectra Database; Sansonetti and Nave, J. Phys. Chem. Ref. Data 39, 033103 (2010).
- Line strengths, lifetimes, branching ratios, isotope shifts: Pucher et al., arXiv:2507.10487, and the measurements it cites. Okamoto, Aoki and Torii, arXiv:2510.22184, for ¹D₂.
- Rydberg series: Couturier et al., Phys. Rev. A 99, 022503 (2019); Ding et al., Phys. Rev. A 98, 042505 (2018) for ⁸⁷Sr.
- Rydberg lifetimes and Stark shifts: Madjarov et al., Nat. Phys. 16, 857 (2020); Millen et al., J. Phys. B 44, 184001 (2011).
- Polarizabilities, magic and tune-out wavelengths: Middelmann et al., Phys. Rev. Lett. 109, 263004 (2012); Heinz et al., Phys. Rev. Lett. 124, 203201 (2020).
- Ground-state C6: Stein, Knöckel and Tiemann, Eur. Phys. J. D 57, 171 (2010).
