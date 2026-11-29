# Referee report: "How to compute a real atom to high precision" (fugu, PRX submission)

I read every file in `paper/sections/`, `main.tex` and `popular_summary.md`, and checked numbers against `paper/data/*.json`, the figure script, and the hard-coded references in `crates/`. No files were edited. Each paragraph in the `.tex` files sits on one physical line, so `file:line` below points to a paragraph.

---

## 1. Executive verdict

**Recommendation as it stands: major revision. As a PRX research article it would most likely be rejected.**

PRX asks for a significant, broadly interesting advance. This manuscript is three things at once: a tutorial for non-specialists, a software paper, and a set of research claims (the γ₀ = ½ Pauli factor, the C¹ bridge, causal MQDT, and three "proved physical walls"). Mixing them hurts each one. Specialists will not accept the tutorial framing as a research result, and the research claims do not hold up well enough to carry the paper.

**Strongest assets**
- One open code that goes from Z = 1 to 87, from 1 pm to 2 µm, and from one to two valence electrons, with every figure regenerated from live JSON. That reproducibility is real and uncommon.
- The ablation ladders: Fig. 2 (DF → Σ₁ → direct RPA → exchange RPA) and Fig. 5 (bare CI → GW with γ₀ = 1 → γ₀ = ½). They teach something.
- The Campaign 1 holdout collapse, reported openly. Few papers admit a failure like that.

**Single biggest vulnerability**
The paper's central selling points ("first-principles", "zero-shot", "cutoff-free", "verified/proved walls", "65/65") do not survive checking against its own appendices and data:
- Alkali Hamiltonians are scaled to experimental energies (`app_b_rpa.tex:56`).
- The Rydberg bridge tunes an empirical radius ρ (`app_d_rydberg.tex:41–46`).
- Most "benchmarks" are other calculations, or ARC itself.
- Wall 1 bounds a single parameter vector, not a model family.
- Wall 3 does not appear in the paper's own residuals.
- Several headline numbers disagree with `paper/data` (Be sign, ARC 300 K values, "sub-0.4%", "sub-ppm").

Given that, the AI-use statement that "every … numerical benchmark … was independently verified" (`09_conclusion.tex:18`) is currently false and should not be published as written.

---

## 2. High-level scientific and story critique

### 2.1 Claims vs. evidence: the "first-principles" label

1. **Alkali results are semi-empirical.** In `app_b_rpa.tex:56`, λ_l (0.75–1.05) is fitted per l "to the lowest valence doublet anchor", and leftover fine-structure errors of 5–15 cm⁻¹ are "applied purely to the lowest eigenstate energy". That is Brueckner-orbital scaling to experimental energies, plus a hand patch on the energies.
   - The main text only hints at this ("binds with the exact experimental energy", `03_core.tex:18`) and never calls it empirical.
   - Tune-out wavelengths, α₀ (about 95% from the D lines), and the reduced-mass discussion all inherit experimental energies.
   - **Fix:** say plainly in Sec. III and in Table I that the alkali pipeline is calibrated to the experimental D₁/D₂ energies. List the inputs per species.
2. **"Cutoff-free" and "zero empirical cutoff" are semantic** (`05_rydberg.tex:20`, Table II). The bridge tunes the core-polarization radius ρ for each state until the slopes match (`app_d_rydberg.tex:41–46`). That swaps ARC's r_in for a tuned ρ.
3. **Rydberg energies at "1 ppm" are interpolation of measured data.** `app_g_validation.tex:40` says alkali levels "propagate published Ritz and anchor uncertainties". The "first-principles generalizes, fitting fails" contrast in `08_validation.tex:6` therefore compares two fits: a low-dimensional smooth Ritz extrapolation and a 6-channel rational MQDT fit. The real lesson is about model dimensionality and conditioning, not first principles vs. fitting.
4. **ARC is used both as the reference and as the example of the flawed method.**
   - Rb lifetimes are "validated" against ARC to −0.03%. Yet fugu's own "bare inner-cutoff" (ARC-style) Rb 50S lifetime is 128.83 µs against ARC's 128.76 µs (+0.05%; `fig4_rydberg.json`). For Rb, the whole C¹ machinery changes the answer by <0.1% relative to the method it claims to fix.
   - The −3.5% error belongs to the authors' own C⁰ splice (`05_rydberg.tex:8`, "we discovered"). It is a straw man: nobody in production matches value only, and log-derivative matching is textbook R-matrix.
   - For Cs, the "+1.85% cutoff drift" is measured against ARC, which itself uses a cutoff. The C¹ result still sits +0.4–0.7% from ARC. With no experimental lifetime comparison, you cannot tell which code is closer to nature.
   - **Fix:** compare to measured lifetimes (e.g. Branden 2010 / Beterov-type data) with their few-% uncertainties. Present ARC agreement as a cross-code check, not as validation.
5. **Two different ARC numbers for the same quantity.** The text gives 62.43 / 146.51 µs (hard-coded "ARC / Šibalić 2017", `crates/fugu-cli/src/main.rs:2577–2586`). The live `data/arc_lifetimes.json` gives 62.56 / 146.92 µs.
   - Against the live ARC values, fugu is +0.05% / +0.07%, not +0.25% / +0.35%.
   - The 0.2–0.3% spread between the two ARC values is larger than the "agreement" being claimed. That alone shows the 0.03% figures are below the reference's own noise.

### 2.2 Experimental vs. numerical precision: still muddled

The new paragraph in `01_intro.tex:4` correctly says the two are different numbers. Several of the "accuracy bars" that follow are still not real laboratory requirements:

- **Magic wavelengths "within 1% to select trapping lasers"** (`01_intro.tex:4`, `06_divalent.tex:4`). One percent of 813 nm is 8 nm. Lattice clocks need the magic wavelength to the pm level or better, and they find it by scanning. A 1% prediction only says where to start looking. Say that.
- **BBR arithmetic does not close.** Bounding a 5×10⁻¹⁵ shift at 10⁻¹⁷ needs Δα accurate to about 0.2%, not 0.5–1% (0.5% gives 2.5×10⁻¹⁷; 1% gives 5×10⁻¹⁷).
  - The paper never computes the quantity that actually enters the BBR shift: the differential static polarizability Δα(¹S₀–³P₀), or its dynamic correction. Only ground-state α₀ is reported.
  - Sr Δα has been measured very precisely (Middelmann et al. 2012). Without that comparison, the clock motivation is unsupported.
- **"Rydberg binding energies within a few MHz, or roughly 1 ppm"**: ppm of what?
  - For Rb 70S the binding energy is 24.54 cm⁻¹ ≈ 736 GHz, so 1 ppm ≈ 0.7 MHz.
  - Measured from the ground state, 1 ppm ≈ 1 GHz.
  - The verify gate for "87Rb 70S E_bind" is ±0.002 cm⁻¹ = 60 MHz ≈ 80 ppm of the binding energy (`fig7_validation.json`). That is 80× looser than the stated bar.
  - The "0.22 ppm" alkali-extrapolation metric in `08_validation.tex:6` is never normalized. State the denominator everywhere.
- **Tune-out "ppm" overstates predictive power.**
  - A wavelength error in ppm of 790 nm is not the natural measure. The D₁–D₂ interval is about 15 nm (≈19,000 ppm), so the meaningful metric is the error relative to that interval, or the implied error in the D₂/D₁ matrix-element ratio and background polarizability.
  - Against experimental uncertainty, the residuals are 20σ for Rb F = 2 (0.82 ppm vs. 0.04 ppm) and 5σ for F = 1. The paper never says so.
- **Agreement better than the reference uncertainty means nothing.** "−0.04% in Rb at 319.68 vs 319.8" sits inside the experimental error bar. Report residuals in units of the reference σ.
  - Please re-check the Rb reference "319.8 ± 0.5 a.u. (Gregoire 2015)" (`paper_data.rs:246`). My recollection is that Gregoire et al. reported about 318.8(1.4) a.u. for Rb. If so, the residual is about +0.28% and the quoted uncertainty is about 3× too small. I could not confirm this offline; please check.
- **Most "benchmarks" are calculations, not measurements.**
  - Divalent α₀ for Be, Ba, Yb and Sr comes from Mitroy / Safronova calculations.
  - All Fr references are theory.
  - The Ca "magic wavelength" 735.5 nm is credited to "Degenhardt 2005" in the JSON, but that citation is absent from the Fig. 5 caption. As far as I know, there is no operating Ca ³P₀ lattice clock. Please confirm whether 735.5 nm is experimental.
  - **Fix:** add a column or marker separating experiment from theory in every comparison.

### 2.3 Overclaiming and text–data mismatches (all verifiable)

| Claim | Location | Data says |
|---|---|---|
| "sub-0.4% alkali … polarizabilities" | abstract (`main.tex:28`); conclusion "below 0.4%" | Na +0.424%, K +0.42% (`fig2_core_ladder.json`) |
| "+0.56% on ⁹Be" | `06_divalent.tex:21`; `08_validation.tex:17` | 37.547 vs 37.74 → **−0.51%** (wrong sign and magnitude). Screening also made Be worse than bare CI (+0.07%). |
| "sub-ppm tune-out wavelengths" | `09_conclusion.tex:4` | Rb F=1 is −1.43 ppm |
| "snaps every single benchmark into sub-percent agreement" | `03_core.tex:22` | Cs 6s–7p₃/₂ Cooper line −1.00% (`fig8_zora_fs_wall.json`), never mentioned. Exchange RPA *worsens* K (+0.07→+0.42%) and Na (+0.34→+0.42%). |
| "Mean-field DF off by 16% to 62%" across five alkalis | Table I, `01_intro.tex:35` | Li DF is +2.9% |
| "Substituting experimental low-lying energies … tightens Mg and Sr" | `06_divalent.tex:21` | The same substitution moves **Yb to 741.24 nm (−2.39%)**, omitted. Selective reporting. |
| FE-DVR "energies … accurate to better than 10⁻¹¹ across every element" | `02_cavity.tex:4` | Rb ground energy error 1.5×10⁻⁶ at p = 8, and a **2% spike at p = 9** (`fig2_spectral_conv.json`, `rb_e1s_rel_err = 0.0197`). Only the hydrogen curve is plotted. |
| Commutator identity "10⁻¹⁴" | `01_intro.tex:35`, `02_cavity.tex:23` | Verify gate reports 1.57×10⁻¹²; Sec. VIII says 1.3×10⁻¹¹. Three numbers for one identity. |
| "constant 1 GHz core hyperfine splitting" in ⁸⁷Sr⁺ | `07_mqdt.tex:21`, `app_f_mqdt.tex:42` | 1.0005 GHz is the A constant. The splitting is A(I+½) ≈ **5.0 GHz**. The code uses A correctly (`hyperfine_mqdt.rs:323`), so this is a text error, but it is inconsistent with the Yb number (12.64 GHz is a splitting). |
| C₆(0°) = 27.4 "lying squarely inside" 34.0 ± 3.0 | `07_mqdt.tex:21` | Only the 90° value is inside. 27.4 is >2σ out. State which angle was measured. |
| "Exact operators … generalize" | `08_validation.tex:6` | Algebraic identities hold for any input. Counting them as generalization evidence inflates the dichotomy. |

The p = 9 Rb spike needs an explanation: a ghost state, an SCF landing on the wrong root, or a node-placement problem. A non-monotonic 2% jump undercuts "exponential convergence" and "rock-solid discrete foundation" (`02_cavity.tex:25`).

### 2.4 The three "walls"

**Wall 1 (Cauchy–Schwarz, ⁸⁸Sr) is logically mis-stated.**
- `app_g_validation.tex:17` says the bound tests "whether further parameter tuning inside the 6-channel linear-K MQDT family could ever reach 1.50" and calls it "model-independent". The inequality in Eq. (G-cs) bounds only the single vector v_V24 (Vaillant's published fit). Any other prediction vector whose orthogonal displacement lines up with r⊥ makes T⊥ → 0. Nothing bounds the family.
- Fig. 8(a) shades 0–2.204 as "Forbidden by Cauchy-Schwarz" and labels the 1.50 target "unreach." That is wrong as drawn.
- What the analysis actually shows is a data-quality statement: Vaillant's own fit gets χ²_red = 5.84 on its 14 training lines, so the stated 0.001 cm⁻¹ uncertainties are underestimated. That is useful, but it is not a physical wall.
- **Seal leakage.** Fifteen validator scores were used to reconstruct the projection of the sealed target. That is exactly the adaptive-data-analysis leakage of Dwork et al. 2015, which the paper cites approvingly. Say so, and say what that means for how "sealed" Campaign 1's 81-level set really was.
- **Bookkeeping errors:**
  - "15 scored attempts from Attempt 011 to 026" is 16 integers.
  - D = [v¹¹ − v²⁶, …, v²⁵ − v²⁶] has 15 columns, but is declared as ℝ^{81×14}.
  - χ²_red divides by N = 81, ignoring the parameter count.
  - The level counts 81 / 58 / 102 / 14 / "40+" for the same Sr ¹,³D₂ system are never reconciled. In particular, the "81 held-out levels in Vaillant 2024" conflict with "fitted to all 40+ experimental levels".

**Wall 2 (Yb 4f intruder) is asserted, not shown.**
- "This is not a basis defect": no basis-convergence test is shown.
- "Any frozen-4f¹⁴ two-valence solver hits this exact ~5% ceiling": CI+all-order treatments that keep 4f¹⁴ in the core (Safronova/Porsev/Dzuba) land near 139–141 a.u. I believe the 139.4 reference itself comes from such a calculation. Please check. If true, the claim is directly contradicted.
- Direction of the effect: "mixing … pushing dipole strength upward" (`08_validation.tex:33`). Leaving the mixing out gives +4.7%, which means the real mixing *reduces* the 6s6p ¹P₁ strength. Reword.

**Wall 3 (QED/Breit floor) is not visible in the paper's own data.**
- Rb and Cs α₀ are at −0.04% / +0.03%, principal lines at 0.06–0.22%, and Fr principal at −0.02%. Fugu's residuals are already below the Fairhall QED shifts (0.05–0.18%), so errors are cancelling. The floor comes from external QED estimates plus a heuristic (Zα)² curve, not from fugu residuals.
- "Pushing heavy alkalis below 0.1%" contradicts the paper's own sub-0.1% results.
- Part of the floor is self-inflicted: the paper chose ZORA over DKB Dirac. `fig8_zora_fs_wall.json` shows ZORA-DF fine-structure errors of −17% (K) to −29% (Fr), and **+114% for Li**, which looks like a bug. None of this is mentioned. A method choice is not a "physical wall".
- "0.1% to 1% QED and Breit floor" (abstract): no source gives 1%. The largest Fairhall number quoted is 0.45%.

### 2.5 The γ₀ = ½ "exact Pauli factor"

- **"Exact" is unjustified.** The self-interaction part of a shell's density bubble scales like 1/N_shell, not 1/(2s+1). Removing all same-spin contributions is closer to a crude exchange (RPAx-like) correction than to removing self-screening. Present it as a physically motivated approximation, with a derivation, or drop "exact".
- **Inconsistent use.** γ₀ = 1 is used in the two-body V₂ while γ₀ = ½ is used in Σ₁ (`app_e_ci_gw.tex:22` vs. 24–31). Justify that, or test γ₀ = ½ in both.
- **Evidence base.** Two holdout species (Ca, Yb) improve. The development species Sr gets *worse* (−0.14% → +0.47%). Ground-state α₀ barely moves. Show evidence (dated commits) that γ₀ = ½ was fixed before Ca and Yb were opened. Otherwise the "unseen holdout" label is contaminated.
- **"In an extended metal this self-screening error vanishes with system volume"** (`06_divalent.tex:19`) is false for localized d/f states in solids. That is precisely where Nelson 2007 and Aryasetiawan find it matters.
- **γ_lf values are hidden.** They are 0.07–0.19, and 0 for Mg and Be (`fig5_divalent_gw.json`), so k ≥ 1 screening in W is almost switched off. Report this and discuss it.
- **"Dominant monopole (k = 0) core-valence contraction"** (`06_divalent.tex:17`, `app_e_ci_gw.tex:24`). Core polarization is normally dominated by the dipole term. Back the claim with a k-resolved breakdown.

### 2.6 Missing physics and baselines

- **α_vc (core–valence Pauli-blocking) is missing** from the alkali α₀ formula (`app_c_traps.tex:22`), although it appears in App. E. It is about −0.4 a.u. for Rb and about −0.7 for Cs, i.e. ~0.1–0.2%, which matters at the claimed 0.04% level and at ppm tune-outs. State whether it is included.
- **BBR photoionization** is omitted from τ(300 K) (`app_d_rydberg.tex:58–60`). It contributes at the % level for n ≈ 50–70, so the "1% at 300 K" claim versus nature is unproven. ARC omits it too, which makes the ARC agreement circular.
- **Finite nuclear size**: V_loc = −Z/r (`app_a_fedvr.tex:44`). For Cs and Fr s-states this matters, and λ_l probably absorbs it silently.
- **Unnecessary-complexity argument** (`05_rydberg.tex:6`). Exchange and RPA kernels have support only where the core orbitals live (r ≲ 10 a₀), so a large FE-DVR box does not make them dense. Give actual cost numbers, or the case for the bridge is weak.
- **The 1064 nm Rydberg benchmark is nearly trivial.** −536.2 = −1/ω² (−545.3) + α_core (9.1) + a residual of about 10⁻³. "Locks onto −536.24 at Δn = 2" demonstrates algebra, not physics. Present Fig. 3(b) as an illustration only.
- **"False claims"** of attractive traps attributed to Topcu & Derevianko 2013 (`04_traps.tex:18`) is a strong attribution. Quote what they actually claimed, or soften it.
- **LG₀₁ is a doughnut, not a bottle beam.** It confines only in 2D. Dark-center trapping of negative-α atoms is standard (Barredo et al. 2020), so the result is not new.

### 2.7 Table II fairness

- **Missing fugu limitations:** no Breit, no QED, no finite nucleus(?), ZORA instead of 4c, empirical λ_l, ≤2 valence electrons. Competitor rows list "4c Dirac + Breit + QED" while fugu's row lists only strengths.
- **"Manual sensitivity" / "None inline" vs. "Inline 1σ + sealed holdout"** is loaded. fugu's 1σ values are calibrated after the fact from residuals against the same benchmarks (`app_g_validation.tex:40`). ampsci, AMBiT and pCI papers publish extensive uncertainty analyses.
- **The comparison is not apples to apples.** pCI and GRASP are not Rydberg codes, and ARC and PairInteraction are not structure codes. Either add accuracy columns (best α₀ for Cs, a Cooper line, a tune-out) with literature numbers from each code, or call the table a "capability map".
- **Absent tools:** JAC, Dzuba–Flambaum CI+all-order codes, `mqdtfit` (Robertson/Potvliege, cited but not tabulated), and the alkali.ne / Rydcalc-type calculators.
- **The real competition on accuracy is the Safronova all-order / Dzuba CI+all-order line of work.** They reach comparable α₀ and Cooper-minimum accuracy without energy fitting. The paper never makes that comparison.

---

## 3. Readability audit for non-AMO, non-quantum-chemistry readers

The reader I have in mind is a first-year condensed-matter or quantum-information PhD student. Entries are ordered by first appearance.

| # | Term / jump | Location (quote) | Fix |
|---|---|---|---|
| 1 | Spectroscopic notation (5S₁/₂, ¹S₀, ³P₀, ¹D₂, 4f¹³5d6s², nS, nD) | First at `01_intro.tex:35` "5S to 6P₃/₂"; `06_divalent.tex:4` "^1S_0 … ^3P_0" | A boxed primer in Sec. II: nl_j and ^{2S+1}L_J, with one Rb and one Sr example. Never explained anywhere today. |
| 2 | "Dirac", "four-component", "positron continuum", "variational collapse" | `02_cavity.tex:17` | One sentence: the Dirac Hamiltonian is unbounded below, so a variational basis can mix in negative-energy states. |
| 3 | "FE-DVR", "Gauss-Lobatto", "Lagrange-mesh" | `02_cavity.tex:19` | A sketch of one element with p+1 nodes, and one sentence on why the potential is diagonal (quadrature collocation). |
| 4 | "ZORA", "zeroth-order regular approximation" | `02_cavity.tex:21` | Say what is expanded and in what: E/(2c² − V). |
| 5 | "multipole kernels G^(k)", "Hartree direct", "Fock exchange", "nonlocal" | `02_cavity.tex:21` | Hartree–Fock in two lines, framed as the mean field CM readers know. |
| 6 | "generalized commutator Thomas-Reiche-Kuhn sum rule", "length-velocity gauge identity" | `02_cavity.tex:23` | Write TRK, Σf = N, once, and say why it is a basis-independent consistency test. |
| 7 | Reduced matrix element ⟨a‖d‖b⟩ | `03_core.tex:4` | One line on Wigner–Eckart: the double bar strips the m-dependence. |
| 8 | "frozen core", "Dirac-Fock", "mean-field" | `03_core.tex:6` | Map to Hartree–Fock and the frozen-core approximation in CM language. |
| 9 | "Cooper minimum" | `03_core.tex:18` | Good partial explanation. Add a sign-change sketch of ∫u r u dr. |
| 10 | "Brueckner Σ₁", "self-energy", "Goldstone diagrams", "2p1h/1p2h" | `03_core.tex:20`, `app_b_rpa.tex:44` | Tie to the GW self-energy CM students know; show one diagram. |
| 11 | "TDHF-RPA", "core holes and virtual excitations", "j-subshell" | `03_core.tex:20` | Say it is the atomic analogue of RPA dielectric screening in solids, with exchange (RPAx). |
| 12 | "D₁ and D₂ lines", "hyperfine F", "F = 1, 2" | `04_traps.tex:6`, Fig. 3 | Define: the two fine-structure components of ns→np, and F = I + J. |
| 13 | "Tune-out wavelength" | `04_traps.tex:4` | Defined. Add why anyone measures it (it pins the D₁/D₂ ratio). |
| 14 | "Sternheimer equation" | `04_traps.tex:20` | Say it is linear-response DFPT-style: solve (H − E ± ω)ψ¹ = −Vψ⁰ instead of summing over states. CM readers know DFPT. |
| 15 | "ponderomotive", "vector polarizability α_v" | `04_traps.tex:18` | Define α_v as the spin-dependent (circular-light) part, and ponderomotive as the free-electron quiver energy. |
| 16 | "Laguerre-Gaussian bottle beam" | `04_traps.tex:24` | Doughnut beam (and see 2.6). |
| 17 | **Quantum defect δ, μ; effective quantum number ν** | Used at `05_rydberg.tex:8` ("quantum-defect mismatch Δδ"); never defined in the main text | Define E = −R/(n−δ)² = −R/ν² at first use. This is the single most important missing definition. |
| 18 | Why scale by ν^{3/2} | `05_rydberg.tex:8`, Fig. 4a | Rydberg wavefunction normalization near the core ∝ ν^{−3/2}. |
| 19 | "Numerov", "x = √r", "inner cutoff" | `05_rydberg.tex:6` | One line each. |
| 20 | "C⁰ / C¹" | `05_rydberg.tex:8` | Fine for physicists, but say "value-only / value-and-slope" first. |
| 21 | "Bloch-derivative bridge", "R-matrix", "Chebyshev-Seaton", "Whittaker", "Dirichlet poles", "atan2" | `05_rydberg.tex:20` | Too many in one paragraph. Keep "R-matrix (log-derivative matching)" and move the rest to App. D. |
| 22 | "Gordon formula" | `05_rydberg.tex:22` | "Exact closed-form hydrogen dipole matrix elements". |
| 23 | "order-5 multipole", "C₅, C₆", "Förster resonance" | `05_rydberg.tex:22`, `07_mqdt.tex:21` | Define V = C_p/R^p and the sign convention (not stated anywhere). Define Förster resonance as a near-degenerate pair-state crossing. |
| 24 | "erasure-encoded neutral-atom qubits" | `06_divalent.tex:4` | One clause or drop. |
| 25 | Why the clock transition is narrow | `06_divalent.tex:4` "Because two electron spins can pair…" | That is a non-sequitur. Narrowness comes from J = 0 → J = 0 being forbidden, opened only by hyperfine or field mixing. |
| 26 | "V^{N−2}", "CI", "CI+MBPT", "Sturmian", "dual basis" | `06_divalent.tex:6,17` | Define CI as exact diagonalization in a truncated two-particle basis (QI readers will relate). Define Sturmian. |
| 27 | "GW", "bubble chain", "local-field factor γ_lf", "quasiparticle weight Z_v" | `06_divalent.tex:17,23` | CM readers know GW; AMO readers don't. Define both directions once. |
| 28 | "MQDT", "channel", "open/closed", "reaction matrix K", "Lu-Fano plot", "perturber" | `07_mqdt.tex:4–6` | Needs a figure-level primer: a two-channel toy with one avoided crossing. |
| 29 | "Froissart doublet", "sloppy-model geometry" | `07_mqdt.tex:6` | Define Froissart doublet as a spurious pole–zero pair from noise. |
| 30 | "circular asymptotic defect μ_ref" | `07_mqdt.tex:17` | "Circular mean (μ is defined mod 1)". |
| 31 | "LS → jj → FJ", "9j/6j", "frame transformation" | `07_mqdt.tex:21` | One sentence: a change of angular-momentum basis between the short-range and long-range regions. |
| 32 | "g-factor g_J", "Landé" | `07_mqdt.tex:19` | One clause. |
| 33 | ML jargon: "zero-shot", "development/holdout split", "sealed", "p95", "leakage", "blind fitter", "Campaign", "Attempt 26", "gates" | `01_intro.tex:37`, `08_validation.tex:6` | Define in physics terms. "Zero-shot" is ambiguous: no species inputs, or held out? "Blind" and "gates" are never defined. |
| 34 | "structure radiation", "Brueckner normalization", "Flambaum-Ginges radiative potential", "dual-kinetic-balance" | `08_validation.tex:35`, `09_conclusion.tex:6` | Either define or remove from the main text. |

**Notation collisions** that will trip any reader:
- **a₀** is the Bohr radius (= 1) and also the first element endpoint "a₀ = 0" (`app_a_fedvr.tex:4` vs. 10). This is an outright contradiction on the page.
- **α** means the fine-structure constant, α₀/α_v/α_d/α_core (polarizabilities), α(i) (local index, App. A), and α (eigenchannel, App. F).
- **β** means β_core and the channel index β = (l, j). `app_b_rpa.tex:27` defines β_core as a sum over β.
- **ρ** means cylindrical radius, the tuned core-polarization radius, the scaled coordinate Z_net r (App. D), the induced density δρ, the polar density ρ_ljm(μ), and DVR products ρ_j.
- **μ** means quantum defect, reduced-mass subscript, cos θ, and the vector index r_μ.
- **κ** means the Dirac quantum number and the condition number κ(J).
- **T** means kinetic matrix, χ² total T^(a), and T_RPA.
- **Z** means nuclear charge, Z_v, and Z_o.
- **E** means energy and the electric field (`app_d_rydberg.tex:62`), while ℰ is used elsewhere.
- **K** means reaction matrix, K_ex, and K^(0) kernel.
- **I** means identity, nuclear spin, threshold I₀, and intensity.
- **p** means polynomial order, pole index, and probability p_i.
- **u(0)** means "at ω = 0" (`app_b_rpa.tex:27`) and also the boundary value u(0) = 0.

**Fix:** add a notation table to App. A and rename the worst offenders (e.g. Bohr radius a_B, element endpoints x_e, core radius r_cp).

---

## 4. Line-by-line findings

### HIGH

1. **`06_divalent.tex:21`, "+0.56% on ⁹Be"**: the data gives −0.51% against 37.74. Correct the number and sign here, in `08_validation.tex:17`, and in Fig. 7.
2. **`05_rydberg.tex:22`, "62.59 vs 62.43 µs and 147.03 vs 146.51 µs"**: `arc_lifetimes.json` gives 62.56 / 146.92. Use one ARC source, state its version and settings, and report the ARC-vs-ARC spread.
3. **`main.tex:28`, "sub-0.4% alkali and trapped-ion polarizabilities"**: Na and K are 0.42%. Write "≤0.42%". Same in `09_conclusion.tex:4`.
4. **`09_conclusion.tex:4`, "sub-ppm tune-out wavelengths"**: Rb F = 1 is 1.43 ppm. Write "0.6–1.4 ppm".
5. **`app_g_validation.tex:17`, "test whether further parameter tuning inside the 6-channel … family could ever reach 1.50 … model-independent geometric lower bound"**: the proof bounds one vector. Restate as a bound on v_V24 only, and fix Fig. 8(a)'s "Forbidden" shading.
6. **`app_g_validation.tex:17,19`, "15 scored attempts from Attempt 011 to Attempt 026" / "D ∈ ℝ^{81×14}" with columns 11…25**: the counts are inconsistent. List the attempt IDs explicitly.
7. **`02_cavity.tex:4`, "energies and exact operator identities stay accurate to better than 10⁻¹¹ across every element"**: the Rb energy is 1.5×10⁻⁶, with a 2% spike at p = 9. Restrict the claim to hydrogen, show the Rb curve in Fig. 2(c), and explain the spike.
8. **`app_b_rpa.tex:56`, λ_l scaling and the hand-applied fine-structure patch**: this is not disclosed in the main text. Add it to Sec. III and Table I, and drop "first-principles" for alkalis.
9. **`06_divalent.tex:21`, "Substituting experimental low-lying energies … tightens ²⁴Mg … and ⁸⁸Sr"**: Yb worsens to −2.39%. Report all four species.
10. **`07_mqdt.tex:21`, `app_f_mqdt.tex:42`, "1 GHz core hyperfine splitting" / "1.00 GHz in ⁸⁷Sr⁺"**: that is A. The splitting is ≈5.0 GHz.
11. **`app_c_traps.tex:44` (Eq. pat_vector)**: sign error. Starting from the naive α_v = −Σ s_k ω|d|²/(ΔE² − ω²) and the identity on line 39, dropping the 1/ω term leaves α_v = **−**Σ s_k ΔE²|d|²/[ω(ΔE² − ω²)]. The printed formula has +. Fix one of the two expressions.
12. **`app_a_fedvr.tex:70`, "Splitting y_k(r) = y_k^(0)(r) + (r/r_max)^k Q_k/r_max^k"**: r^k is not a homogeneous solution of −d² + k(k+1)/r². It should be (r/r_max)^{k+1}. Eq. (poisson_kernel) is consistent with k+1, so this is a text typo, but it is wrong.
13. **`app_b_rpa.tex:40`, "Setting u_aβ = 0 … recovers the direct-RPA-only ablation"**: δV_dir is built from u (via δρ ∝ ψ_a u), so setting u = 0 also kills direct screening. Say "drop the two exchange terms while keeping δV_dir".
14. **`03_core.tex:22`, "snaps every single benchmark into sub-percent agreement"**: Cs Cooper is −1.00%, and exchange worsens K and Na. Rephrase and report the Cs Cooper line.
15. **`08_validation.tex:35`, "Pushing heavy alkalis below 0.1% requires replacing ZORA…"**: Rb and Cs are already below 0.1% on α₀. Reframe Wall 3 as an expected floor for future precision, not a wall shown in the data, and separate the ZORA error from QED/Breit.
16. **`09_conclusion.tex:18`, "Every … numerical benchmark … was independently verified"**: false given items 1–4. Fix the numbers or soften the statement.

### MED

17. **`01_intro.tex:4`, 69-word "In optical lattice clocks…" sentence; BBR arithmetic**: 0.5–1% gives 2.5–5×10⁻¹⁷, not ~10⁻¹⁷. Correct it, split the sentence, and admit Δα is not computed.
18. **`main.tex:28`, the 80-word "By combining … transformations" sentence listing nine methods**: cut to three concepts and move the methods into the body.
19. **`04_traps.tex:6`, "nuclear recoil shifts the predicted tune-out wavelength by −14.7 ppm" / "tilts … by −5.4 ppm"**: these are residuals, not shifts. The shift is −14.1 ppm for K and −4.6 ppm for Rb F = 2 (`fig3_traps.json`, `fig3_nocore_tuneout.json`). Say "residual without X".
20. **`04_traps.tex:20`, "continuum completeness is automatic"**: the data shows bound-only vs. full differs by 0.009 ppm for K and 0.2 ppm for Rb. Say continuum effects are below the current residual.
21. **`04_traps.tex:24` "three-dimensional paraxial…" vs. Fig. 3(c) caption, App. C title and `09_conclusion.tex:4` "two-dimensional"**: Eq. (pond_eta) is a 3D (r, μ, φ) average. Unify the wording.
22. **`04_traps.tex:24`, "70S orbit has diameter ~0.5 µm"**: 2n²a₀ ≈ 0.52 µm is the outer-turning-point radius. Also, `02_cavity.tex:6` uses 2n²a₀ as a "width". Be consistent.
23. **`02_cavity.tex:17`, "7% to 10% mass enhancement"** vs. Fig. 1 "kinetic mass defect 1 − M(r) reaching 7–10% near the nucleus"**: 1 − M → 1 as r → 0, so state the radius (e.g. at the 1s peak). Also, M < 1 is not a "mass enhancement" in the ZORA convention. Pick one word.
24. **`05_rydberg.tex:8`, amplitude factor "sin φ_out / sin(φ_out + πΔδ)"**: appears without derivation, and App. D does not have one. Add it.
25. **`05_rydberg.tex:20`, "pole-free phase angle"** vs. `app_d_rydberg.tex:46`, "jumps across ±π at Dirichlet poles"**: contradictory wording.
26. **`05_rydberg.tex:22`, "8S … 0.717 versus 0.710"**: that is +1.0%, the only low-n anchor of the bridge, and right at the 1% bar. Say so.
27. **`05_rydberg.tex:22`, "C₅ = +0.207 … at 4 µm where we obtain −3.568 vs −3.476 MHz"**: −3.568 is the total V, dominated by C₆/R⁶, not the C₅ shift. The 2.6% gap is also close to the 3% bar. Also explain C₆(53D) = −16.6 vs. C₆(62D) = −766, about 8× off n¹¹ scaling (near-Förster?).
28. **`07_mqdt.tex:17` and `app_f_mqdt.tex:15`, "physical causality dμ/dE > 0 holds automatically everywhere"**:
    - The background term K^(1)(E − I₀)/E_scale breaks this unless K^(1) is constrained to be PSD.
    - Wigner's causality bound allows bounded negative slopes, so "causality ⇒ dμ/dE > 0" is not a theorem.
    - The cot form is the exact Schur complement only for uncoupled closed channels with energy-independent couplings and a phase-shifted reference. State the assumptions.
29. **`app_f_mqdt.tex:23`, |Z_o|² = (1 + π⁻¹ dμ/dν_o)⁻¹**: with μ in cycles, the standard open-channel weight is (1 + dμ/dν)⁻¹. Check the π⁻¹.
30. **`app_f_mqdt.tex:42`, "|((s_c l_r) L, (s_c s_r) S) J…⟩"**: the first s_c should be l_c (= 0), which is what the 9j's first row {0, ½, ½} encodes.
31. **`07_mqdt.tex:19`, "SVD guard detects rank deficiency at r_eff = 4.0"**: with 4 training levels, refusal follows from n_train < n_params alone. Don't present it as an SVD result.
32. **`07_mqdt.tex:19`, "g_J = 1.048 for ⁸⁸Sr 16 ¹D₂"**: no reference value or citation.
33. **`07_mqdt.tex:21`, "short-range MQDT parameters remain exact"**: replace with "transfer to within X". Isotope and hyperfine-induced short-range changes exist.
34. **`08_validation.tex:6,31`, "81 held-out levels" used as the *development* score**: this collides with "sealed holdout (102 levels)". Rename it (e.g. "validator set").
35. **`08_validation.tex:6`, "10 of 11 development gates"; "blind 6-channel MQDT fitter"**: undefined terms.
36. **`08_validation.tex:33`, "mixing roughly 18% … pushing dipole strength upward"**: the direction is reversed relative to the +4.7% overestimate, and the 18% needs a specific citation.
37. **`app_e_ci_gw.tex:35–37`**: w_{ω,q} is undefined (Jacobian of the ω(x) map). It is unclear whether the m-sum includes core states (sign conventions). ΔW(Δ_m) is evaluated on the real axis although W is only defined on the imaginary axis.
38. **`app_e_ci_gw.tex:46`**: k runs to 2l_max = 6, but screening is computed only for k ≤ 4. Main-text "Σ₂" (`06_divalent.tex:17`) implies more diagrams than the RPA-type ΔW actually used.
39. **`app_d_rydberg.tex:50`**: ∫₀^{r_m} u_out² should start at the Numerov inner point r_min > 0.
40. **`app_d_rydberg.tex:58`**: write |ω₀ₖ|³ for upward (BBR absorption) terms.
41. **`app_a_fedvr.tex:10`, "grow geometrically from h_min"**: with a₁ = h_min (r_mid/h_min)^{1/12}, the first width is 0.0057 a₀, not h_min.
42. **`app_g_validation.tex:40`, "physics-calibrated 1σ"**: these are post-hoc residual-calibrated, so say that, and state coverage (what fraction of benchmarks fall within 1σ).
43. **`09_conclusion.tex:6`, "millisecond-to-second evaluations"**: no timing data appears anywhere. Add a timing table (essential for a software claim).
44. **`09_conclusion.tex:15` / Table III, "branch paper"**: not archival. Add a Zenodo DOI for the tagged release.
45. **Fig. 7(b) / `app_g_validation.tex:12`, "65/65 passing"**: the tolerances are self-chosen (e.g. ±0.002 cm⁻¹, ±2 a.u. for Rb α₀ in the CLI). A 100% pass rate is uninformative without tolerance ≈ k·σ_ref. Report z-scores.

### LOW

46. **Fig. 1 caption, "22 graded finite-element boundaries"**: 22 elements have 23 boundaries.
47. **Fig. 3(b) caption, "diverges"**: it is a truncation error, not a divergence.
48. **`06_divalent.tex:21`, "all six closed-shell alkaline-earth species from helium"**: He is not an alkaline earth.
49. **`main.tex:28`, "sub-0.91%"**: an odd construction. Write "≤0.9%". Likewise "0/10 stray-pole multichannel fits" reads badly.
50. **`09_conclusion.tex:4`, "from 15% to 62%"** vs. `01_intro.tex:35` "16% to 62%"**: the two disagree (and both exclude Li).
51. **`09_conclusion.tex:6`, "three quantitative walls … chart four concrete research frontiers"**: the fourth frontier isn't from a wall.
52. **`app_d_rydberg.tex:44`, "∈ (−π, π)"**: atan2's range is (−π, π]. The arguments u_m and u′ also have different dimensions; mention the length scale.
53. **`app_c_traps.tex:64`**: SI ε₀, c with α in a.u. Say "α in SI units".
54. **Repetition (DRY):**
    - Rb multiscale numbers (1.4 pm, 27% c, 2.3 µm) appear in the abstract, `01_intro.tex:6`, `02_cavity.tex:6`, and the popular summary.
    - The full result list appears three times (abstract, intro enumerate, conclusion paragraph 1).
    - Hartree units are defined twice (`01_intro.tex:6`, `app_a_fedvr.tex:4`).
    - The 200,000× collapse appears five times.
    - **Fix:** cut the intro enumerate to one sentence per item, and make the conclusion lessons-only.
55. **Overlong single-sentence paragraphs**: `05_rydberg.tex:20` (bridge, about 230 words in four sentences, 9 technical terms), `07_mqdt.tex:17`, `08_validation.tex:31`, `09_conclusion.tex:4` (a 160-word sentence). Split them.
56. **Breathless register**: "watches nature break it", "snaps", "plummets", "numerical disaster", "Worse, …!", "Being completely transparent", "rock-solid", "unmistakable", "proved". PRX referees read this as salesmanship. Use neutral verbs and remove the exclamation marks (`03_core.tex:18`, `04_traps.tex:18`).
57. **Title**: "How to compute…" signals a tutorial, and "verified physical limits" is not supported (see 2.4).

### Popular summary (`popular_summary.md`)

- **Line 1, "(238 words)"**: the body is about 245 words.
- **Line 3, "two micrometers, wider than a living cell"**: most cells are 10–100 µm. The main text says "bacterial cell". Use "about the size of a bacterium".
- **Line 5, "Until now, physicists had to split…"**: overclaim. Hybrid approaches exist (e.g. PairInteraction v2 with MQDT, and the R-matrix codes in your own Table II).
- **Line 5, "three exact physical walls"**: not exact, and not all physical.
- **Line 5, "matching 65 cross-species benchmarks"**: the benchmarks are self-selected with self-chosen tolerances.

---

## 5. Top 8 highest-leverage edits

1. **Reconcile every number with `paper/data` and regenerate.** Be −0.51%; ARC 300 K from a single source; ≤0.42%; 0.6–1.4 ppm; Cs Cooper −1.0%; Yb with experimental energies −2.4%; ⁸⁷Sr⁺ splitting 5.0 GHz; the 10⁻¹⁴ / 1.6×10⁻¹² / 1.3×10⁻¹¹ commutator figures; the Rb p = 9 spike. Add a CI check that greps the `.tex` for numbers and diffs them against the JSON. This is non-negotiable before resubmission.
2. **Rewrite the "first-principles" claims honestly.** Add an "inputs per pipeline" table: λ_l fitted to experimental D lines, tuned ρ in the bridge, Ritz quantum defects for Rydberg energies, γ_lf, γ₀. Rename "zero-shot" to "no species-specific parameters" and keep "holdout" for species that were actually unseen.
3. **Fix Wall 1 or drop the word "wall".** Restate it as a lower bound on the published Vaillant fit, showing the 0.001 cm⁻¹ uncertainties are underestimated. Correct Fig. 8(a), acknowledge the seal leakage from 15 validator queries, and fix the attempt and level counts.
4. **Turn Walls 2 and 3 from assertions into evidence.**
   - Wall 2: show basis convergence, and confront the frozen-4f CI+all-order literature values.
   - Wall 3: separate the ZORA error (including the undisclosed −17% to −29% DF fine-structure deficit and the +114% Li anomaly) from QED/Breit, and stop calling a floor "proved" when your residuals are below it.
5. **Re-base validation on experiment.**
   - Mark experiment vs. theory in every comparison and report z-scores against reference σ.
   - Add experimental Rydberg lifetimes (and BBR photoionization).
   - Compute and compare Sr/Yb Δα(¹S₀–³P₀), which is the quantity the clock motivation actually needs.
   - Treat ARC agreement as a cross-code check only.
6. **Recalibrate the "precision bars" in the intro and abstract.** Correct the BBR arithmetic, define the ppm denominator, admit that magic-wavelength and Rydberg-energy predictions serve as search guides rather than set points, and express tune-out errors relative to the D₁–D₂ interval and to experimental σ.
7. **Justify or soften γ₀ = ½.** Give a derivation or label it an approximation. Apply it consistently to Σ₁ and V₂ (or explain why not), report γ_lf values and k-resolved contributions, and document that γ₀ was frozen before Ca and Yb were opened. Remove "exact".
8. **Restructure for readability and fairness.**
   - Add a one-page "atomic physics primer" box: term symbols, quantum defect / ν, reduced matrix elements, D lines / hyperfine F, the clock transition, MQDT channels in a two-channel toy.
   - Add a notation table and resolve the a₀ / α / β / ρ / μ collisions.
   - Rebuild Table II as a capability-plus-accuracy table that includes fugu's limitations (no Breit/QED/finite nucleus, ZORA, empirical scaling, ≤2 valence) and numbers from the all-order codes.
   - Cut the triple-repeated result lists, and fix the HIGH appendix items: vector-polarizability sign, the r^{k+1} typo, the u = 0 ablation, |Z_o|², and the s_c → l_c label.

**Venue note:** if the authors want to keep the tutorial-plus-software framing, a long-form venue (Rev. Mod. Phys. colloquium, Comput. Phys. Commun., or SciPost Physics Codebases), plus a separate short PRX/PRA paper on one sharp result (e.g. γ₀ self-screening in clock magic wavelengths, with a proper derivation), would fit better than forcing all three goals into one PRX article.
