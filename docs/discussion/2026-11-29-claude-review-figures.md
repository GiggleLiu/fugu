I've read all 8 figures and the captions and text in Secs. 2–8. The full review follows.

**Review setup:** all 8 are scientific plots, judged as PRX two-column `figure*` panels about 7 in wide. The reader is a general physics PhD student, not an AMO specialist. I checked plotted values against the captions and text; the numerical mismatches I found are listed figure by figure.

---

## Fig. 1 — `fig1_scales` (length scales + grid)

**Score: 6/10.** The core idea (one atom spans many decades of length, so a uniform grid fails) gets across in about 5 s. But (a) has too many labels and clipped curves, and (b) packs two unrelated quantities onto twin axes.

**Defects**
- **HIGH: Clipped curves.** The 50s and 150s peaks run off the top of (a). The 50s peak, the takeaway for Rydberg size, is never shown. Use a separate y-scale for r > 55 a₀ (normalize each orbital to its own peak), or put the Rydberg curves on a log-y axis.
- **HIGH: (b) right axis contradicts the caption.** The caption says 1−M(r) reaches "7% to 10%" near the nucleus. Both orange curves leave the frame above 12.5% at r ≈ 0.01 a₀. Either clip the curves at a stated nuclear radius or fix the caption.
- **HIGH: Text collisions.**
  - "Asymptotic Rydberg solver (x = √r)" is crossed by the 50s spike.
  - "150s Rydberg" is crossed by the green curve.
  - "5s valence" touches the pink dashed match line.
  - "22 finite-element boundaries (175 nodes)" sits on top of the 1s curve.
- **MED: The 50s density is jagged** (a staircase of wiggles from 10³ to 4×10³ a₀). It reads as numerical noise. Either sample more finely or say in the caption that it is true nodal structure averaged per ln r.
- **MED: Region shading is misleading.** "Relativistic core" (pink) ends at 0.5 a₀ and "Finite-element cavity" starts there. But the FE grid covers 0–55 a₀ and is the thing that treats the core relativistically. Shade a single FE region from 0 to 55 a₀ with a relativistic sub-band inside it.
- **MED: The blue dotted vertical line at 55 a₀ (cavity wall) is unlabeled.** The pink dashed match line at 32 a₀ is labeled. Readers can't tell the two apart.
- **MED: The twin y-axes in (b) are log on the left and linear on the right.** They are colour-coded, but the legend mixes both quantities. Split (b) into (b) Δr and a small (c) for 1−M(r), or drop 1−M into a single annotation.
- **LOW:**
  - The y-label renders as "rP²" with odd glyph spacing. Write "r|P(r)|²".
  - "a₀" is a Unicode subscript in the legend but mathtext on the axis.
  - The caption says "five orders of magnitude", but the plot spans 1s at 0.04 a₀ to 150s at 4.5×10⁴ a₀, about 6 decades.

**Jargon:** "x = √r", "Numerov step", "Relativistic 1−M(r)", "finite-element boundaries", "polarizable" (4p core), "smooth match r_m".

**Caption mismatches:**
- The 1−M overshoot (above).
- The blue dotted line is not mentioned in the caption.
- The green Numerov line starts at 32 a₀ at about 0.1 a₀ step. The caption never says this is a step in r converted from x.

**Fixes:** Replace the region headers with a three-part top banner (Dirac FE core | FE valence | √r Rydberg) placed outside the axes. Move the Rydberg labels into the empty area at y ≈ 1.0 near 10³ a₀. Add a "cavity wall 55 a₀" tag.

---

## Fig. 2 — `fig2_core_ladder`

**Score: 5/10.** (a) works: the error collapses when screening is added. (b) has hidden bars, and (c) is a different story (convergence) sharing the frame.

**Defects**
- **HIGH: (b) bars are invisible.** The "Direct core screening" and "Full exchange screening" bars are hairlines at 0. The "+0.21%" arrow points at a pink −1.2% bar, not at the blue bar it labels. Label every final (blue) bar with its value, or add a zoomed sub-axis covering ±2%.
- **HIGH: Pink and blue overlap in (a).** They sit on top of each other near 0, so the step between "direct" and "full exchange" screening is invisible. Use a broken axis or an inset covering ±2%, or plot |error| on a log scale.
- **HIGH: Greyscale/CVD.** Vermilion and amber bars in (b) are indistinguishable in greyscale. Add hatching or an outline-only style for one of them.
- **MED: The top legend uses line+marker glyphs, but (b) is bars**, and (c) has its own legend. It is ambiguous whether the top legend covers (b) and (c). Scope it explicitly to "(a, b)", or use a bar-style legend in (b).
- **MED: Lines in (a) connect categorical species, even across the neutral/ion divider.** That implies a trend in a non-ordered variable. Use markers only, or break the line at the divider.
- **MED: The (c) x-label "…polynomial order p" is clipped at the right edge.**
- **LOW:**
  - Rotated isotope labels without superscripts ("7Li").
  - "(dimensionless)" on the (c) y-label is noise.
  - Small white gap artifact in the "Rb sum-rule identity" legend handle.

**Jargon:** "Dirac-Fock", "Core-valence corr. (bare r)", "Direct core screening", "Full exchange screening", "Cooper" minimum, "5S–4D" (not marked as quadrupole/E2), "sum-rule identity", "finite-element polynomial order".

**Caption mismatches:**
- In (c), the H energy and polarizability errors plateau at 10⁻¹³–3×10⁻¹³ from p = 9. This is the floating-point floor, but it is never stated.
- The caption says "four approximations" in (b), but only two are visible per group.
- The shaded ±1% band in (b) is not mentioned; (a) mentions its band.

**Fixes:**
- Split the figure into Fig. 2(a,b) for the ablation, and move (c) to Fig. 1 or an appendix.
- In (b), group the bars as "naive → ours" pairs with numeric labels.
- Annotate "machine-precision floor" in (c).

---

## Fig. 3 — `fig3_traps`

**Score: 6/10.** (b) lands quickly. (a) value labels sit apart from their bars. In (c) the "trap" is drawn as a hill, which confuses non-specialists.

**Defects**
- **HIGH: (b) benchmark line is invisible** under the blue curve. Since the claim is "locks onto the benchmark", draw the benchmark as a thick grey band behind the data (±0.1%) or offset it.
- **HIGH: Labels in (a) sit at y = +0.4 above bars that point negative.** Only one orange bar (−14.7) is labeled, rotated inside the bar. Label all bars the same way, at the bar tips.
- **MED: Text vs plot.** The text says nuclear recoil is "−7.1 ppm in ⁸⁷Rb". The F=1 orange bar reads about −7.7. Check this.
- **MED: The legend mixes what is omitted ("Infinite nuclear mass", "No core polarizability") with what is included ("Full reduced-mass + RPA").** Use a consistent ladder: "point nucleus", "+ reduced mass", "+ core pol. (RPA)".
- **MED: Terminology.** The (a) y-label says "Zero-shift wavelength", but the caption and text say "tune-out". Pick one (state "tune-out (zero light shift)" once).
- **MED: (c) axis range.** y runs from −5 to 30 MHz but the data are ≥0; trim to 0–27. The figure omits the beam parameters (10 mW, w₀ = 0.8 µm, 1064 nm); add them as a corner tag.
- **LOW:**
  - The (b) y-label "(a₀³)" crowds the right edge of (a).
  - Unicode "a₀³" in the legend vs mathtext on the axis.
  - The (a) y-range extends to −17.5 for no reason.

**Jargon:** "Zero-shift wavelength", "RPA", "Vector |α_v|", "Neighbor shells summed (±Δn)", "Sum-rule subtraction", "Bottle beam", "finite orbit".

**Caption mismatches:**
- The shaded band in (a) (±1.5 ppm) is not in the caption.
- Why a positive potential means repulsion for a Rydberg electron (ponderomotive) is not explained. The "Trapped (dark center)" label doesn't give the trap depth (about 2.3 MHz).
- The inset's true |α_v| value is not shown, so "error" has no reference.
- The inset shows a gap of about 10⁶, while the caption says ">10⁵×" and the text says "six orders". Make them agree.

**Fixes:**
- In (c), add "repulsive ↑" on the y-axis and a bracket for the trap depth on the bottle curve.
- In (b), plot "Δα₀ vs benchmark" on a symlog axis instead of raw α₀, so the convergence is visible.

---

## Fig. 4 — `fig4_rydberg`

**Score: 4/10.** The key effect (value-only vs smooth matching) is a 1.7% shift that can't be seen in (a). The legends in (a) and (c) cover data, and (b) contradicts the text.

**Defects**
- **HIGH: (b) contradicts the text.** The text and intro say Rb 300 K lifetimes agree with ARC to "+0.25% and +0.35%". The plotted Rb 300 K diamonds sit at about 0.0–0.1%. One of them is wrong.
- **HIGH: Missing curve in (b).** There is no "Cs 0 K smooth" curve, yet the caption claims smooth matching "eliminates the +1.85% cutoff drift in Cs". The evidence for that claim is not plotted.
- **HIGH: (b) Rb value-only point at n=20** sits at −0.3%, then jumps to −3.6% at n=30. The text says a "flat −3.5% from n=30 to 80" and never explains n=20.
- **HIGH: (a) overlaps.** "Bridge seam" overlaps the curves and the star. The legend covers the blue curve where it rises out of the frame at n ≈ 7. The curve is clipped at the top.
- **HIGH: (c) legend covers the lower ends of the 62D and 68S+71S curves.** They visibly fade behind it. Move the legend to the upper right, or label the curves directly at their upper ends.
- **HIGH: The takeaway of (a) is invisible.** The orange and blue curves differ by 1.7%. Replace (a) with a ratio plot, (value-only − smooth)/smooth, or add a residual sub-panel.
- **MED: In (c), the reference circle at R ≈ 6.2 µm sits between the yellow and pink curves**, so it's unclear which curve it belongs to. Colour-fill the reference markers to match their curve.
- **MED: Inset in (a).**
  - The y ticks show 10⁻⁶, 10⁻⁷, 10⁻⁹ but skip 10⁻⁸.
  - The dotted line at 10⁻⁶ is unexplained.
  - The x-axis (n) is unlabeled.
- **LOW:**
  - The shaded ±1% band in (b) is not in the caption.
  - "C₆<0" is a Unicode subscript.
  - The star is nearly hidden under the curves.

**Jargon:** "Value-only match (slope kink)", "Smooth match", "bridge seam", "Gordon error", "order-5", "C₆<0", "PairInt", "bare cutoff", "ARC", "|d|ν^{3/2}".

**Fixes:**
- Rebuild (a) as a residual plot.
- Add the Cs 0 K smooth series to (b).
- Reconcile the 300 K numbers.
- Label the curves in (c) directly ("53D", "62D", …) and remove the legend.

---

## Fig. 5 — `fig5_divalent_gw`

**Score: 7/10.** This is the clearest data-vs-baseline figure in the set. Labeling inconsistencies cost it.

**Defects**
- **HIGH: (b) labels skip the worst bar.** The values for Mg, Sr and Yb are shown, but the worst blue bar (⁴⁰Ca, about −0.9%) is unlabeled. Referees will read that as hiding something. Label all four blue bars.
- **MED: The arrow "+11.2 nm shift" points to the bottom of the blue Ca bar.** The 11.2 nm is the difference between the orange and blue bars. Draw a bracket between the two bars instead.
- **MED: Filled/open marks dev vs unseen only for the blue series.** The orange series is always filled. Apply the encoding to both series, or note "(blue only)".
- **MED: "(unseen)(unseen)" x labels collide** at Ba/Yb. Drop the parentheticals and rely on the filled/open markers, or use a two-row label.
- **MED: Inset.** The y-axis (250, 320) and x-axis (780–840) have no units. The drawn crossing looks to sit at about 816 nm, slightly right of the dotted 813 line. Check it against the 813.4 nm claim.
- **LOW:**
  - Bands are ±1.5% in (a) and ±1% in (b); neither is in the caption.
  - "−0.05%" is placed above a negative bar.
  - Lines connect categorical species.
  - He is not an alkaline earth (the caption says "alkaline-earth sequence").

**Jargon:** "Pauli γ₀ = 1/2", "Unrestricted GW", "Bare two-electron CI", "core intruder 4f¹³5d6s²", "¹S₀/³P₀", "Clock magic wavelength", "dev species".

**Fixes:** Add a one-line definition in the panel: "magic λ: wavelength where both clock states shift equally". Add units to the inset. Label all bars.

---

## Fig. 6 — `fig6_mqdt_hyperfine`

**Score: 4/10.** Non-specialists can't read a Lu-Fano plot cold. In (b), the agreement with experiment is invisible on a 3-decade log axis.

**Defects**
- **HIGH: (b) experiment band is hidden** under the blue line. Agreement within ±9% can't be seen on a log-log plot. Plot C₆ (V·R⁶) vs θ, or V·R⁶ vs R, with the experimental band as a horizontal strip. That turns the agreement into a visible result.
- **HIGH: Citation mismatch.** The legend says "Peper 2025 exp."; the caption cites `peper_2024_spectroscopy`.
- **HIGH: Missing units.** The legend gives "C₆ = +34.9" with no GHz µm⁶.
- **MED: (a) series and branches swap.** ¹D₂ circles sit on branch 1 in one place and branch 2 in another, and the same happens for the triangles. That is correct mod-1 physics but reads as a mistake. Colour the curves by series, or add "curves wrap at μ = 1" arrows.
- **MED: The spurious-pole artifact is three disconnected dotted segments**, but the arrow points at only one. The caption says "spike", singular.
- **MED: The right 40% of (a) (x from 0.72 to 0.97) is empty** apart from the artifact. High-n points pile up at x ≈ 0.71. Trim the x-range, or move the pile-up into an inset.
- **MED: The status box ("refused (rank 4.0)") is jargon** placed on top of the data area.
- **MED: Inset in (b).** The star is at ν ≈ 45.5, but the label says "n=50". The ν ↔ n mapping isn't explained, and the star marks a singlet % while the comparison quoted is a splitting in GHz. These two encodings don't match.
- **LOW:**
  - Possible stray marker showing through the semi-transparent legend at about (0.82, 0.88). Check it.
  - Odd log ticks "2.5, 3.0, 4.0, 5.0, 7.0".
  - Two unrelated atoms (Yb blockade, Sr hyperfine) share panel (b).

**Jargon:** "Lu-Fano", "ν₄d mod 1", "μ mod 1", "pole-safe MQDT branch", "pole-zero", "guard", "stray poles", "swaps", "rank 4.0", "I = 9/2", "Singlet %", "Effective ν", θ (angle relative to what? the quantization axis isn't shown).

**Fixes:**
- Add a small schematic or a sentence in the caption: "each point is one measured level; smooth curves = good fit".
- Redesign (b) as described above.
- Show θ with a tiny two-atom pictogram.

---

## Fig. 7 — `fig7_validation`

**Score: 5/10.** The overfitting-collapse story in (a) is strong. (b) shows points beyond the 1% line next to "65/65 PASS" with no pass thresholds drawn.

**Defects**
- **HIGH: The "1 ppm" label in (a) is cut off by the legend.** It reads "1 ppn".
- **HIGH: The bottom row of (a) puts reduced χ² on the same axis as relative error.** That is a category error. Give that row its own axis segment, or use a separate small panel.
- **HIGH: Pass criteria missing in (b).** Many Lifetime and Blockade points lie to the right of the 1% line (3–10%), yet the box says "All 65/65 PASS". Draw each domain's pass threshold as a tick or bracket, or plot error / tolerance so pass means < 1.
- **MED: The 7 colours in (b) duplicate the row labels** and carry no extra information. Use a single colour with the medians emphasized.
- **MED: The x tick labels in (b) (10⁻¹⁴ … 10⁻¹⁰) touch each other.** Label every other decade.
- **MED: The (a) row labels take about 35% of the panel width**, rows are widely spaced, and the dev/holdout markers overlap completely. Shorten the labels, or put a single dev→holdout dumbbell per row.
- **LOW:**
  - "786,980!": drop the exclamation mark.
  - "Measured relative error" should be "computed".
  - The holdout marker sits at the axis edge.
  - The "PASS" box crowds the Blockade row.

**Jargon:** "[C1]/[C2]" (Campaign never defined on the figure), "p95", "zero-shot", "Sealed holdout", "Development split", "E2", "Förster", "MQDT", "6ch", "D₂".

**Fixes:** Add a legend line "C1/C2 = tuning campaign 1/2". Redraw (b) as error/threshold with a single vertical line at 1 marked PASS.

---

## Fig. 8 — `fig8_walls`

**Score: 5/10.** Showing where the method fails is the right instinct. But the label in (a) collides with the bars, (b) repeats Fig. 5(a), and some points in (c) sit below the floor they are supposed to stay above.

**Defects**
- **HIGH: Points below the "floor" in (c).** The fugu |Δα₀| at Rb and Cs (about 0.04% and 0.03%) and |Δd| at Cs and Fr sit **below** the shaded QED+Breit floor and below the Fairhall QED shifts. A floor that data falls below is either not a floor, or the agreement is a fortuitous cancellation. State which, in the caption and on the figure.
- **HIGH: "Forbidden by Cauchy-Schwarz (rank-10 SVD RMS = 0.029)" in (a)** is dark red text printed across the blue Att. 26 and Vaillant bars. Move it to the empty strip at y ≈ 0.3 between bars, or put it outside the axes.
- **HIGH: The element labels at the bottom of (c) collide with data.** "Li" is hidden behind its blue marker, and "Na" and "K" are crammed together. Use a secondary top x-axis with element symbols.
- **MED: The hatched orange segment of the Vaillant bar is not in the legend.** The grey Att. 24 bar isn't either. Drawing a solid bar up to 2.204 implies the value equals 2.204, when it's only a lower bound. End the bar with an upward arrow "≥".
- **MED: The pink "forbidden" region spans 0–2.2 behind the Att. 26 blue part and the target bar.** That makes the target look physically realized. Add a legend entry and a lighter fill.
- **MED: (b) duplicates the blue data from Fig. 5(a).** Cut it, or reduce it to a sentence pointing back to Fig. 5(a). That frees space for a larger (c).
- **MED: (c) has 6 series**, joined by lines across Z gaps. Use markers only and split into "fugu residuals" vs "QED shifts".
- **LOW:**
  - The y-label "reduced χ²_red" says "reduced" twice.
  - "Att.", "(unreach.)", "Vaillant (bound)" are abbreviations.
  - "steals ~18% strength" is not in the caption.

**Jargon:** "Cauchy-Schwarz", "rank-10 SVD RMS", "10D model subspace", "Orthogonal residual", "Att. 24/26", "Vaillant", "4f¹³5d6s² intruder", "QED + Breit floor", "Fairhall", "Cooper", "ns–np".

**Fixes:**
- (a): Rename the bars "Best previous / Best ours / Literature model (lower bound) / Required". Use an arrow for the bound.
- (c): Add a caption sentence on cancellation below the floor.

---

## Problems shared across figures

- **Colour meaning is mostly consistent and a strength:** vermilion = naive/failure, blue = ours, green band = tolerance. It breaks in Fig. 1 (vermilion = 1s), 7(b) (orange = blockade) and 8(c) (vermilion = floor/Fairhall).
- **Shaded tolerance bands appear in Figs. 2, 3, 4, 5 and 8 at different widths (±1%, ±1.5 ppm, ±1.5%).** They are captioned in only about half the cases.
- **Typography is inconsistent.** Unicode subscripts (a₀, C₆, α₀, χ²) are mixed with mathtext throughout. Isotopes are written "87Rb" in figures but ⁸⁷Rb in captions.
- **Legends cover data** in Figs. 4(a), 4(c) and 7(a). Direct labels would fix all three.
- **Lines connect categorical x values** in Figs. 2(a), 5(a) and 8(c).

---

## Top 10 checklist (most important first)

1. **Fix the plot/text contradictions.**
   - Rb 300 K lifetimes: plot shows about 0.05%, text says +0.25/+0.35% (Fig. 4b).
   - Peper 2024 vs 2025 (Fig. 6b).
   - Caption says 1−M "7–10%", curves pass 12.5% (Fig. 1b).
   - Rb recoil −7.1 vs about −7.7 ppm (Fig. 3a).
   - Check that the Sr magic crossing sits at 813 nm (Fig. 5 inset).
2. **Plot the missing evidence:**
   - A Cs 0 K smooth series (Fig. 4b).
   - Pass thresholds in the 65/65 scorecard (Fig. 7b).
   - The final-model bar values in Fig. 2(b).
3. **Make the "small difference" panels show the difference.** Use a residual or ratio for Fig. 4(a), Δα₀ for Fig. 3(b), and C₆ / V·R⁶ with the experimental band for Fig. 6(b).
4. **Remove every legend that covers data or labels:** Fig. 4(a) and (c) (direct labels), Fig. 7(a) "1 ppm".
5. **Fix text collisions:** Fig. 1(a) labels, Fig. 4(a) "Bridge seam", Fig. 8(a) "Forbidden…", Fig. 8(c) element labels, Fig. 5(a) "(unseen)(unseen)".
6. **Explain the data below the "floor"** in Fig. 8(c), and the n=20 outlier in Fig. 4(b). Add the machine-precision plateau to the Fig. 2(c) caption.
7. **Remove the χ² row from the relative-error axis** in Fig. 7(a). End the Fig. 8(a) bound bar with a "≥" arrow, and add the hatched and grey bars to the legend.
8. **Remove jargon from on-figure labels.** Define or replace C1/C2, Att., p95, Lu-Fano axes, "bare r", "order-5", γ₀, "Gordon", "rank 4.0". Use plain wording ("tune-out", "required target", "campaign 1").
9. **Make one style sheet:** mathtext everywhere, superscript isotopes, one band style captioned every time, vermilion reserved for naive/failure, no lines between categorical points, hatching for greyscale (Fig. 2b, Fig. 3a).
10. **Cut or split redundant panels:** drop Fig. 8(b), which duplicates Fig. 5(a). Move Fig. 2(c) out of the ablation figure. Split Fig. 1(b)'s twin axes. Trim the dead ranges in Fig. 3(a) and (c) and Fig. 6(a), and give the space to the takeaway data.

I didn't edit any files. Want me to save this as `paper/figures/figure-review-2026-11-29.md`?
