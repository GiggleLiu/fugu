// fugu planning note: what to cut, what to improve, what to research.
// Build from repository root:
//   typst compile --root . docs/note/autoresearch-problems.typ docs/build/fugu-autoresearch-problems.pdf
// The bibliography file next to this note was built from Semantic Scholar and Crossref records, not typed by hand.
#set document(title: "fugu: what to cut, what to improve, what to research")
#set page(paper: "a4", margin: (x: 2.1cm, y: 2.0cm), numbering: "1")
#set text(font: "New Computer Modern", size: 10.2pt, fill: rgb("253a34"))
#set par(justify: true, leading: 0.62em, spacing: 0.88em)
#set heading(numbering: "1.")
#show link: set text(fill: rgb("#1f5fa8"))
#show table: set par(justify: false)
#show raw: set text(size: 0.92em)
#set table(inset: 4.5pt, stroke: (x: none, y: 0.4pt + rgb("d6ded8")), align: left)

// Provenance tag for a number: L live binary, W website data sheets, C code reading,
// P paper branch, B Lab files, S delegated full-text reading, R recalled.
#let src(body) = super(text(size: 7pt, fill: rgb("#1f5f8b"), weight: "bold", body))
#let box-note(body) = block(fill: rgb("#f3f6fa"), inset: 9pt, radius: 3pt, width: 100%, stroke: (left: 2pt + rgb("#1f5fa8")), body)
#let field(name, body) = block(spacing: 0.7em)[#text(weight: "bold", fill: rgb("#1f5f8b"))[#{name}.] #body]
#let small(body) = block[
  #set text(size: 8.6pt)
  #show raw: set text(size: 7.8pt)
  #body
]
#let c(..keys) = keys.pos().map(k => cite(label(k))).join()
#let st(m, l, j) = $attach(upright(#l), tl: #[#m], br: #[#j])$

#align(center)[
  #image("../../assets/fugu-logo.png", width: 44pt)
  #v(3pt)
  #text(size: 16pt, weight: "bold")[fugu: what to cut, what to improve, what to research] \
  #v(2pt)
  #text(size: 10.5pt)[Experimental needs, existing tools, and research problems refereed by the Lab's sealed holdout] \
  #v(2pt)
  #text(size: 9pt, fill: luma(90))[fugu planning note · draft for discussion · 2026-12-07 · numbers measured at `438fde2`, head is `9b567a8`]
]
#v(6pt)

#box-note[
  *Summary.* The goal is a polished package that computes atomic properties, mainly from first principles, for researchers who now collect these numbers from papers. This note sorts fugu's features into three piles from evidence. The evidence is a reading of 20 experimental papers for the numbers they needed (@sec-needs), an inventory of what ARC, PairInteraction, rydcalc, mqdtfit and the Delaware portal already deliver (@sec-tools), and a literature survey for each research question (@sec-research). Research problems are refereed by the sealed holdout of the existing validator in `rydberg-autoresearch`, extended with new tracks (@sec-lab).

  #table(
    columns: (auto, 1fr),
    stroke: none, inset: (x: 4pt, y: 2.6pt),
    [*Cut*], [The design calculators `coherence`, `raman-gate` and `rabi`. The `surface` command and the surface option of `pair`. Three of the four pair engines. The tabulated clock path. Two of the three ab initio flags. `molecule` is removed for now.],
    [*Improve*], [Make the four-component engine the tested core. Polarizability at any wavelength with magic and tune-out points. Lifetimes and branching ratios. Hyperfine constants and $g$ factors. Curated quantum-defect tables. One pair engine with a truncation estimate. Computed Ritz tables where no measured one exists.],
    [*Research*], [R1 open-core polarizabilities, Yb first. R2 predictive quantum defect models for Sr and Yb Rydberg series. R3 converged correlation at laptop cost. R4 calibrated uncertainties. R5 dipole ratios at tune-out precision. R6 ab initio quantum defects.],
  )
]

#box-note[
  *Decisions taken on 2026-12-07.* The rest of this note is read in their light.

  + *Input policy.* Measured energies and quantum defects may enter a calculation. Dipoles, polarizabilities, lifetimes and hyperfine constants are always computed, never looked up. A strict mode with only $Z$ and $A$ stays available as a check.
  + *Ritz tables are a product feature.* A measured table is used where one exists. Otherwise fugu computes one with the four-component engine and stores it in the library with a source tag, a $sigma$ and a validity floor in $n$. A species outside the stored set is computed on the fly.
  + *Scope and generic methods.* The catalog and benchmarks cover the species used in cold-atom experiments. The solver is generic. It takes $Z$, $A$, charge and valence configuration and runs for any atom in a class it supports, with no species-specific branch in solver code. Atoms it cannot compute yet are listed as research targets (@sec-tiers).
  + *The bar for a shipped number.* Every number carries a $sigma$ derived from input propagation and a convergence ladder, every method class has a benchmark in the default tests, and a convergence failure is an error. Statistical calibration through R4 comes later.
  + *One many-body engine.* The four-component engine computes the atom. The FE-DVR and quantum-defect layer handles the Rydberg electron, Stark maps and pair potentials, fed by Ritz tables. The ZORA tier is retired once the four-component route with measured energies reproduces its best results, starting with the Rb tune-out. Catalog answers come from precomputed tables.
  + *Interface and research code.* The CLI is the main interface. fugu has no Python bindings today and none are planned. The WebAssembly crate for the site stays. A research candidate is a fugu binary built without embedded data and scored by the Lab's sealed holdout.
  + *Cuts.* `molecule`, `surface` with the surface option of `pair`, and the three design calculators `coherence`, `raman-gate` and `rabi` are removed. `cooling` and `breit-rabi` stay, because they are properties of the atom. `fit-mqdt` stays for now, because the site plan scores holdout rows through it.
  + *First campaign.* Converged correlation scored on quantum defects, R3 with R6. Then R1. R2 can run alongside.
]

*How to read the numbers.* A tag follows every number.
*L* is live output of the release binary built 2026-12-06 from `438fde2`.
*W* comes from the catalog data sheets built on the `feat/website-precision` branch.
*C* was read in the code at the cited line.
*P* comes from the text and tables on the `paper` branch.
*B* was read in the files of `rydberg-autoresearch`, aggregate reports only. Nobody opened the vault.
*S* was read in the full text of the cited paper by a delegated reader. We re-checked thirteen such quotes and numbers against the source text and all thirteen matched. The rest are unchecked.
*R* is recalled and unverified.
A bracketed number is a reference whose identifier and title we checked against Semantic Scholar or Crossref records this session. What we say about a reference comes from its abstract unless a tag says otherwise.
Arithmetic on tagged numbers is ours.

= What experiments need <sec-needs>

A delegated reader opened 20 experimental papers from 2019 to 2026 on tweezer arrays, Rydberg gates and lattice clocks, and recorded every atomic number the experiment took from theory or from a tool#src[S]. The sample is small and tilted toward neutral atoms. Trapped-ion work is underrepresented.

#small[#table(
  columns: (1.5fr, 0.5fr, 1.5fr, 1.6fr),
  table.header([*Number needed*], [*Papers of 20*], [*Who supplies it today*], [*Where it falls short*]),
  [Magic or tune-out wavelength], [9], [Delaware portal for 28 species, cited theory papers], [Yb, Hg, Cd, lanthanides. No error bar offline],
  [Trap polarizability at a given wavelength], [8], [Same], [Same],
  [Rydberg lifetime], [7], [ARC, PairInteraction], [No uncertainty. Divalent atoms are thin],
  [Rydberg polarizability, Stark shift, core polarizability], [7], [ARC, PairInteraction], [Divalent Rydberg states, ion-core polarizability at the trap wavelength],
  [Rydberg levels and quantum defects], [6], [Tables inside ARC, PairInteraction, rydcalc], [Stale tables, Yb models],
  [Dipole matrix elements], [6], [Delaware portal, ARC], [],
  [Low-state lifetimes and branching], [5], [Delaware portal], [Yb inner-shell states],
  [Hyperfine constants and $g$ factors], [5], [Measurements, Delaware portal for $A$], [],
  [Pair $C_6$, $C_3$, potentials], [4], [ARC, PairInteraction], [No error bar. Yb resonances],
  [Blackbody shift coefficient], [4], [Cited theory], [Needs clock-state lifetimes and polarizabilities],
)]

The 20 papers name ARC twice, PairInteraction once and rydcalc never#src[S]. Most numbers came from the group's own measurement, its own fit, or a cited theory paper. So the working practice is to collect numbers by hand, and the competitor for a new package is the literature search more than any code.

The same papers say where theory let them down.

#small[#table(
  columns: (0.95fr, 0.5fr, 3fr),
  table.header([*Paper*], [*Species*], [*What the authors report*]),
  [Höhn 2023 #c("hohn_2023_state")], [Yb], [Predicting the clock-state polarizabilities from first principles "can be extremely challenging". Models disagree with the measurements by 10 to 15% below about 556 nm#src[S]],
  [Ishiyama 2023 #c("ishiyama_2023_observation")], [Yb], [The $4 f^(13) 5 d 6 s^2$ $J = 2$ state lives 5.9(1.3) s. Three calculations predicted about 60, 200 and 190 s#src[S]],
  [Grün 2024 #c("grn_2024_optical")], [Er], [A "substantial mismatch" between predicted and observed magic conditions, attributed to "the inherent difficulty in calculating $alpha$ for lanthanides"#src[S]],
  [Ma 2025 #c("ma_2025_magic")], [Sr], [Magic wavelength measured at 476.82362(8) nm. Theory differs by 0.061(54) nm, an error "mainly dominated by the uncertainty in the theoretical calculation"#src[S]],
  [Peper 2024 #c("peper_2024_spectroscopy")], [Yb], [An obstacle is "the relative lack of spectroscopic information and models for the behavior of the Rydberg states". The work found "a previously unknown Förster resonance"#src[S]],
  [Kuroda 2025 #c("kuroda_2025_microwave")], [Yb], [Measured $6 s n p$ levels "deviated significantly from the theoretical predictions obtained from the presented MQDT model"#src[S]],
  [Allinson 2025 #c("allinson_2025_determination")], [Cs], [Intervals differ from the collated quantum defects by "over 100 MHz" for $p arrow.r d$ at low $n$ and by "tens of MHz" for $d arrow.r f$ and $f arrow.r g$#src[S]],
  [Hölzl 2024 #c("hlzl_2024_long")], [Sr], [For circular states "the quantum defects are likely not accurate enough to find the optimal parameters"#src[S]],
  [Wilson 2019 #c("wilson_2019_trapping")], [Yb#super[+]], [The measured core polarizability at 532 nm agrees with calculation only within 12%#src[S]],
  [Anand 2024 #c("anand_2024_dual")], [Rb, Cs], [PairInteraction gives an interspecies $C_6$ of 745(1) GHz μm#super[6]. The fit to data gives 662(21)#src[S]],
  [Aeppli 2024 #c("aeppli_2024_clock")], [Sr], [The blackbody correction of the best clock was revised by measuring the #st(3, "D", 1) lifetime#src[S]],
)]

The complaints fall into four groups. Polarizabilities of Yb and the lanthanides are off by several percent or more. Rydberg models for divalent atoms are missing or wrong where spectroscopy is sparse. Quantum-defect tables inside the tools go stale. And when theory is compared with a precise measurement, the theory error bar dominates. No paper complained about alkali Rydberg levels from measured defects, alkali Stark maps or alkali pair potentials at the 10% level.

= What existing tools already deliver <sec-tools>

A delegated reader installed ARC and PairInteraction locally and read the documentation of the others#src[S].

#small[#table(
  columns: (1.05fr, 1.25fr, 1.8fr, 0.9fr),
  table.header([*Tool*], [*Species*], [*Delivers*], [*Error bars*]),
  [ARC #c("ibali_2016_arc")], [H, Li, Na, K, Rb, Cs. Ca, Sr, Yb as single channels], [Rydberg levels, dipoles, lifetimes with blackbody, Stark and Zeeman maps, pair potentials. Input is measured quantum defects and model potentials], [None],
  [PairInteraction #c("weber_2016_calculation", "mgerle_2026_pairinteraction")], [Alkalis. #super[88]Sr, #super[87]Sr, #super[171]Yb, #super[173]Yb, #super[174]Yb through multichannel models], [Pair potentials in fields, single-atom Rydberg properties, structured electromagnetic environments], [None],
  [rydcalc #c("peper_2024_spectroscopy")], [#super[174]Yb, #super[171]Yb, alkalis], [Same class as PairInteraction, built around the Yb models], [None],
  [mqdtfit #c("potvliege_2024_mqdtfit")], [Any], [Fits a multichannel quantum defect model to levels the user supplies], [Fit residuals],
  [Delaware portal #c("kiruga_2025_portal")], [28 atoms and ions. One-valence systems, some highly charged ions, and Mg, Ca, Sr], [Energies, dipole elements, rates, lifetimes, branching, polarizabilities with magic and tune-out points, hyperfine $A$. Precomputed by all-order and CI+all-order], [Yes. Web only. No Rydberg or pair data. Yb entries are experimental values#src[S]],
  [pCI #c("cheung_2024_pci"), EXP-T #c("oleynichenko_2020_towards"), ampsci, GRASP, AMBiT], [Any, by an expert], [General first-principles codes that run on a cluster], [By hand. No shipped tables],
)]

For alkali Rydberg physics from measured defects, ARC and PairInteraction are good enough and the papers say so by not complaining. For low-lying states of one-valence systems and of Mg, Ca and Sr, the portal has numbers with error bars. fugu should match these cases, not out-research them.

No tool supplies the following.

- A local, scriptable source of first-principles numbers with error bars. The portal has the error bars but is a website with precomputed tables. The codes behind it need a cluster and an expert.
- An uncertainty on any Rydberg or pair quantity.
- Computed polarizabilities for Yb, Yb#super[+], Hg, Cd, Ba, Er, Dy or Ho#src[S].
- Pair data for Mg, Ba, Hg, Cd, lanthanides, Fr or ions#src[S].
- Low-lying and Rydberg properties of one species from one model. The trap light shift of a Rydberg state needs both.

That list is the opening for fugu. The product is on-demand first-principles numbers at laptop cost, with honest error bars, for low-lying and Rydberg states in one package.

= Where fugu stands <sec-status>

All 65 checks of `fugu verify --all` pass#src[L]. By our count about 24 compare against a measurement, 20 against published theory or fits, 6 against ARC or PairInteraction, and 15 are exact identities or sign checks. The code has 23 subcommands and 65,447 source lines#src[C]. Five layers deserve separate verdicts.

#small[#table(
  columns: (0.75fr, 1.35fr, 1.9fr, 1.2fr),
  table.header([*Layer*], [*What the code does*], [*Evidence today*], [*Verdict*]),
  [Numerics], [FE-DVR basis, Seaton matching, angular algebra], [H at $n = 150$ to $9.4 times 10^(-14)$, TRK residual $2.5 times 10^(-12)$, He#super[+] to $8 times 10^(-12)$#src[L]], [Solid],
  [Calibrated one-valence], [Measured quantum defects and anchor levels, ZORA Dirac-Fock, RPA, second-order self-energy scaled per $l$ to the anchors (`alkali.rs:341-416`)#src[C]], [#super[87]Rb $F = 2$ tune-out 0.9 ppm below measurement, D lines 0.06% to 0.24% above reference#src[L]. Rydberg energies for $l <= 3$ come from literature tables (`alkali.rs:630-660`)#src[C]], [Ahead of ARC on tune-out and $alpha_0$. Rydberg energies are lookups],
  [Divalent], [Literature K matrices for Rydberg series, two-electron CI+MBPT for clock states], [Zero-shot #super[88]Sr magic wavelength 817.22 nm, 0.47% high#src[L]. #super[174]Yb $6 s n s$ #st(1, "S", 0) defect 4.636 against the literature 4.278#src[L]#src[R]], [Uneven, with table errors],
  [Four-component ab initio], [CCSD in a small space (5 core subshells, $l <= 4$, 18 virtuals per $kappa$) plus additive corrections (`sigma_inf.rs:2348-2352`, `2468-2478`)#src[C]], [Ionization energies within 0.21%, D lines within 0.4%, $alpha_0$ within 0.75% for eight species#src[P]. The `dcb` command has no `verify` check and the eight-species test is `#[ignore]` (`dcb_ccsdpt_and_bloch.rs:77-79`)#src[C]], [Plausible, asserted by no default test],
  [Pair interactions], [Four engines, truncated diagonalization with fixed basis caps (`pair.rs:942-993`, `pair_3d.rs:1459`)#src[C]], [#super[87]Rb $70 S$ $C_6$ equals the ARC value. The $53 D_(3\/2)$ order-5 shift at 4 μm is 2.4% from PairInteraction#src[L]], [Truncation uncontrolled],
)]

Four findings from the code reading shape the decisions.

+ *The error bars are assigned, not computed.* `uncertainty.rs:165-247, 328-364, 469-581` picks $sigma$ from the method name, $Z$ and state class#src[C]. Two spot checks show the cost. `fugu level 87Rb 7S1/2` returns a binding energy of 7346.320(4) cm#super[-1]#src[L] while the measured level puts it near 7379.4 cm#super[-1]#src[R], a miss of 33 cm#super[-1] against a stated 0.5 ppm. `fugu level 174Yb 50_1S0` is off by about 25 GHz with a stated 0.003 cm#super[-1]#src[L]#src[R].
+ *The four-component numbers are recorded runs.* The paper branch has one convergence ladder. The #super[87]Rb seven-channel defect error is 0.00055 at `l_cc = 4`, 0.00041 at 5 and 0.00043 at 6, and #super[133]Cs goes from 0.00102 to 0.00109#src[P]. The angular cutoff is settled, and what remains is not that cutoff. The solvers return the last iterate when they fail to converge (`all_order.rs:2117-2122`)#src[C].
+ *The `--ab-initio-ccsdpt` dipoles are not coupled-cluster matrix elements.* They are RPA elements between Brueckner orbitals whose self-energy is rescaled to reproduce the coupled-cluster energy (`sigma_inf.rs:2611-2634`)#src[C].
+ *The open-core Yb result overshoots.* The $4 f^(13) 5 d 6 s^2$ intruder lands at 27,100 cm#super[-1] against 28,857 measured, and the #st(1, "S", 0) $arrow.r$ #st(1, "P", 1) dipole moves from 16.6% high with $4 f$ frozen to 3.3% low#src[P]. The hole configurations sit on a fixed, uncorrelated $6 s^2$ spectator (`ci_mbpt.rs:2936-2959`)#src[C].

= Decisions <sec-decisions>

The rule has three lines. Cut a feature when another tool does it as well and it is not a first-principles calculation. Improve a feature when the papers show a need and a published method reaches the target. Research it when the papers show a need and no published method reaches the target.

== Cut

#small[#table(
  columns: (1.05fr, 2.2fr, 1.35fr),
  table.header([*Feature*], [*Evidence*], [*Decision*]),
  [`coherence`, `raman-gate`, `rabi`], [Experiment-design calculators that need a beam power, a waist and a detuning. `rabi` has one `verify` check, which asserts two transition wavelengths#src[C]. The redesigned site on `feat/website-precision` shows none of them#src[C]], [Remove. The wavelength check moves under `transition`],
  [`cooling`, `breit-rabi`], [Doppler limit, recoil, saturation intensity and the Zeeman levels of the ground state. These are properties of the atom#src[C]], [Keep],
  [`surface`], [658 lines with no `verify` check#src[C]. PairInteraction now models structured electromagnetic environments #c("mgerle_2026_pairinteraction"). No paper in the sample needed it. The 3D pair engine imports it for the `--surface-z-um` option of `pair`#src[C]], [Remove, with the surface option of `pair`],
  [`molecule`], [1,048 lines. The binding-energy test accepts anything from $-15$ to $-35$ MHz (`molecule_fermi_omont.rs:71`)#src[C]. No other tool offers Rydberg-molecule potentials, and no paper in the sample asked for them], [Remove for now. Its key input, the electron-atom scattering length, is a literature parameter, which the input policy excludes],
  [Three of four pair engines, and `forster` as its own command], [`pair.rs` and `pair_3d.rs` alone hold 4,038 lines with caps fixed in code#src[C]], [One engine. `forster` becomes an option of `pair`],
  [Tabulated clock path], [`clock_magic_wavelength_nm` (`divalent.rs:2656`) finds the crossing of published CI+all-order dipole sums for Sr and Yb#src[C]. Literature in, literature out], [Cut as a prediction. Published values stay as labelled references],
  [`--ab-initio-z`, `--ab-initio-dcb`, `--ab-initio-ccsdpt`], [Three flags that answer one question#src[C]], [One ab initio mode with a level option. The ZORA tier is retired once the four-component route with measured energies reproduces its best results],
  [`fit-mqdt` as a command], [The fitter is scored on the library's own output and writes a format the level solver does not read (`mqdt_fit.rs:1996-2047`)#src[C]. mqdtfit and rydcalc already fit], [Keep for now. Three `verify` checks use the fitter and the site plan scores holdout rows through the command#src[C]. Revisit in R2],
  [Dead weight inside `dcb/`], [`all_order.rs` has 15,487 lines with superseded correction tiers, sentinel remapping and test-only code#src[C]], [Delete once the engine tests of the next table exist],
)]

== Improve

Each row has a published method. The need column counts papers of the 20.

#small[#table(
  columns: (0.55fr, 2.1fr, 1.55fr),
  table.header([*Need*], [*Gap in fugu today*], [*Known method*]),
  [9, 8], [Finite-frequency RPA keeps one amplitude per channel, exact only at zero frequency (`rpa4c.rs:177-182`). Tune-out omits the valence-core term (`alkali.rs:1296`). The ground-state vector polarizability is hard-coded to zero (`alkali.rs:1678`)#src[C]], [Two-amplitude RPA with Breit in the kernel. Known terms],
  [6, 5], [Ab initio dipoles omit structure radiation and normalization#src[C]. Metastable lifetimes are missing for Ca#super[+] $3 D$, Sr#super[+] $4 D$, Ba#super[+] $5 D$ and divalent #st(3, "P", 2), though the E2 rates are computed#src[W]], [True coupled-cluster transition elements. `lccsd_reduced_e1` already accepts the amplitudes (`all_order.rs:10738`)#src[C]. Sum E2 and M1 channels],
  [7], [Total Rydberg lifetime leaves out blackbody photoionization (`fields.rs:706`)#src[C]], [Known term],
  [6], [The Rb S-series table carries a coefficient $delta_4 = -1.8$ that its sources do not#src[C]#src[R]. #super[174]Yb #st(1, "S", 0) is off by 0.36 in the defect#src[L]#src[R], and a better model sits unused at `hyperfine_mqdt.rs:3452`#src[C]], [One published fit per series with a stated validity floor in $n$. Refresh Cs from #c("shen_2024_ultraprecise", "allinson_2025_determination")],
  [5], [No hyperfine $A$ or $B$ constant and no $g_J$ for any species#src[W]], [Hyperfine operator with RPA and Brueckner corrections in the four-component engine. Published accuracy is 0.2% to 0.4% for Rb and Cs #c("roberts_2020_nuclear")#src[S]],
  [7], [No Rydberg polarizability for any divalent atom. No lifetime or dipole for hyperfine-resolved #super[171]Yb, #super[173]Yb, #super[87]Sr#src[W]. #super[87]Sr and #super[173]Yb are single-channel frame transformations (`hyperfine_mqdt.rs:1503`)#src[C]], [Sum over channel functions as PairInteraction and rydcalc do. Build both isotopes from the #super[88]Sr and #super[174]Yb multichannel models],
  [9, 5], [Divalent levels with $J >= 2$, the intercombination line, Einstein $A$, branching and the #st(3, "P", 1), #st(3, "P", 2), #st(1, "P", 1) polarizabilities are missing. #super[138]Ba is empty#src[W]. Sr $Delta alpha$ is 1.2% low#src[P]], [Run the CI in every $J$ sector. CI+all-order #c("safronova_2009_development") gives 247.5 against the measured 247.379(7) #c("safronova_2012_blackbody")],
  [4], [Four pair engines with fixed caps and a fixed-percentage $sigma$ (`uncertainty.rs:813-898`)#src[C]], [One engine with an energy window, a coupling threshold, a convergence sweep and a second-order estimate of the discarded space],
  [all], [The `dcb` command has no `verify` check, the headline test is ignored and failed iterations return silently#src[C]], [Assert the headline numbers in default tests. Fail loudly],
  [all], [The 2016 QED potential codes $A_d = A_(s p) - 0.5$ where the paper has $A_d = 0$ and its own $B_d$ (`qed.rs:117, 130-131`)#src[C]. A table of nuclear-radius uncertainties has no caller (`nucleus.rs:78`)#src[C]], [Published coefficients #c("ginges_2016_atomic"). Propagate input uncertainties],
  [all], [Low-lying energies on the site come from the fast mode at about 1%, and the Rb $4 D$ fine structure has the wrong sign#src[W]. Several references are theory values labelled as measurements#src[C]], [Four-component values as the primary number once tested. Tag every reference],
  [6], [A species without a measured Ritz table gets no Rydberg levels, and the level path depends on hand-entered tables#src[C]], [Compute the table with the four-component engine, as `ritz_qdt.rs` already does for Rb and Cs at about $4 times 10^(-4)$#src[P]. Store it with a source tag, a $sigma$ and a validity floor],
  [all], [Solver code branches on species, for example the $Z = 38$ and $Z = 70$ clock tables in `divalent.rs`#src[C]], [Solvers take $Z$, $A$, charge and configuration. Species data lives in data files only],
  [], [#super[1]H has no tables. Ions have no Rydberg tables#src[W]], [Analytic Dirac levels. The engine already supports net charge 2],
)]

== Research

Six gaps pass the rule. Each has a shown need, no published method that reaches the target, and a referee.

#small[#table(
  columns: (auto, 1.4fr, 1.6fr, 1.5fr),
  table.header([], [*Problem*], [*Need shown by*], [*Best published result*]),
  [R1], [Open-core polarizabilities], [Höhn, Ishiyama, Grün], [Yb clock $Delta alpha$ 4% high#src[S]. Nothing for Hg, Cd, lanthanides in any tool],
  [R2], [Predictive models for Sr and Yb Rydberg series], [Peper, Kuroda, Hölzl], [Empirical fits that need dense spectroscopy],
  [R3], [Converged correlation at laptop cost], [Every first-principles row], [Cluster codes with iterated triples],
  [R4], [Calibrated uncertainties], [Ma, Aeppli, every error budget], [Spread between two approximations, chosen by judgment],
  [R5], [Dipole ratios at tune-out precision], [9 of 20 papers use these wavelengths], [Rb ratio fifteen times less precise than experiment#src[S]],
  [R6], [Ab initio quantum defects], [Allinson, species without data], [About $4 times 10^(-4)$ in the defect, implied by energies],
)]

Pair potentials are in the improve pile. The published diagonalization methods are adequate, the measurements are at 3% to 10%, and the errors that hurt experiments come from the single-atom input, which is R2.

= The Lab we build on <sec-lab>

`rydberg-autoresearch` already has a validator with a sealed holdout. New research should extend it. A second validator would duplicate the hard part.

== What exists

The contract, version 2, is blind#src[B]. A candidate is a Python program. It receives a problem file with anonymized species and query tokens, $Z$, the mass, the measured ionization energy, core polarizabilities and a set of training levels. It returns predictions. The targets sit in a vault outside the repository. Reports are aggregates only, and the holdout may be queried once per three cycles. Candidates run in a sandbox for at most 300 s and may not import `arc`, `pairinteraction`, `mqdtfit`, `rydcalc`, `ampsci` or `fugu`. Thirteen control cheaters must fail. The validator plants mass-shifted and synthetic-potential twins the candidate cannot recognize, and it computes symmetry, norm, eigenpair, gauge and sum-rule residuals on its own side.

#small[#table(
  columns: (0.6fr, 2.6fr, 1fr),
  table.header([*Suite*], [*Level queries by family*], [*Other records*]),
  [Development], [489 training levels. Alkali extrapolation 69, unseen high $l$ 43, unseen isotope 8, divalent perturbed 138], [25 transitions, 13 interactions, 4 exact operators],
  [Holdout], [522 training levels. Unseen species Li 34 and Na 8, unseen isotope 62, alkali extrapolation 56, unseen high $l$ 25, divalent perturbed 56], [19 transitions, 15 interactions],
)]

The species are #super[6]Li, #super[7]Li, #super[23]Na, #super[39]K, #super[41]K, #super[85]Rb, #super[87]Rb, #super[133]Cs, #super[88]Sr, #super[87]Sr, #super[174]Yb and #super[171]Yb#src[B]. The interaction records are six tune-out or magic wavelengths, eight dipole amplitudes and the Rb D2 to D1 ratio, three ground-state polarizabilities, four Cs Rydberg polarizabilities at 1064 nm, four Rb $C_6$ and $C_3$ values, and a #super[171]Yb $C_6$ with its Förster defect#src[B].

ARC 3.10.2 is already scored as a baseline#src[B]. Its median spectral error is $1.5 times 10^(-7)$, it fails the unseen high-$l$ family at $5.4 times 10^(-5)$ against a bar of $10^(-5)$, its interaction $chi^2$ is 2.14 against 1.5, and its Rb D2 to D1 amplitude ratio is 1.41261 against the measured 1.41144(1).

== What two campaigns taught

+ *A gate nobody can pass wastes a campaign.* The Sr interaction gate asked for $chi^2 <= 1.5$ when the published oracle scores 2.2#src[B]. Every gate below is checked against the best published calculation before the first attempt.
+ *The holdout does its job.* Campaign 1 ran 27 attempts. The best passed 10 of 11 development gates and 6 of 11 on the holdout, and was rejected#src[B]. Fits with many parameters failed on unseen Na and on perturbed divalent levels. The part computed from first principles, core polarization for high $l$, held at 0.72 ppm#src[B].
+ *A gate the candidate computes gets gamed.* The first sum-rule gate was passed by a hardcoded constant#src[B]. The validator now computes it.
+ *The written gate and the enforced gate must be the same.* Campaign 2 promoted its seventh attempt into fugu v0.5.0. Its holdout report says `passed_goal: false`, and the state file records no override#src[B]. The benchmark builder accepts a calibrated magic wavelength within 0.30 nm for Mg, 3.0 for Sr, 2.0 for Ca and 3.0 for Yb, where the goal file says 0.05 nm for #super[88]Sr and #super[174]Yb#src[B]. The promotion note counts a Sr miss of 0.938 nm as a pass#src[B]. This needs a decision, either a rerun against the written gates or a recorded override.

== What is missing for the problems below

The contract hands the candidate the measured ionization energy and training levels. It referees fits. A package that claims first-principles numbers needs a mode with no measured input. The records also stop short of what experiments asked for in @sec-needs. There are no lifetimes, branching ratios, hyperfine constants, $g$ factors, ions, Fr, or open-core responses beyond Yb levels#src[B].

#small[#table(
  columns: (0.85fr, 2.6fr, 0.6fr),
  table.header([*New track*], [*Change to the validator*], [*Serves*]),
  [Zero-shot mode], [The problem file carries $Z$, $A$, nuclear spin, charge and nuclear radius. No ionization energy and no training levels], [R1, R3, R5, R6],
  [Scored $sigma$], [Every prediction carries a $sigma$. The report adds one-sigma and two-sigma coverage and a mean interval score per suite. Three new control cheaters return zero, constant and inflated $sigma$], [R4, all],
  [Learning curve], [The same query set is scored with 0, 3, 10 and all training lines per series], [R2],
  [New sealed records], [Lifetimes, branching ratios, hyperfine $A$ and $B$, $g$ factors. Ca#super[+], Sr#super[+], Ba#super[+], Yb#super[+], Ra#super[+] and Fr. Yb, Cd and Hg responses. Sr and Yb high-$l$ intervals], [R1, R2, R5, R6],
  [Convergence references], [Energies of a stated Hamiltonian computed once at brute force by the validator, with shifted-$Z$ twins computed fresh], [R3],
)]

The sandbox, vault loader, anonymizer, control pattern and report format are generic and can be reused. Each track needs its own builder, schema, validator-side scorer, sealed tolerances and cheat controls#src[B]. Campaign 2's validator is a forked copy with absolute paths and should be folded back.

One rule changes. The sealed holdout does not depend on the candidate's language. The ban on fugu exists because the fugu binary embeds measured quantum defects and literature values, and some of those are holdout answers. So the candidate becomes a fugu binary built with a flag that leaves every data file and literature table out, run in the same sandbox. Measured inputs reach it only through the problem file. A problem file with training levels tests the input policy, and one without tests the strict mode. The twins detect a candidate that still looks answers up. The same flag enforces the generic-methods decision, because a solver that runs with the tables removed cannot lean on species data.

= Research problems <sec-research>

Five search passes on a cheaper model collected the literature, by web search only, because no literature database server is configured here. We then checked 128 identifiers against Semantic Scholar and Crossref records and read the abstracts of the papers characterized below. "Not found" means these searches did not find it. It is a lead, and each claim of novelty needs a full-text search before anyone repeats it outside this note.

Each idea is listed with the mechanism, the closest prior work, the smallest experiment that would tell us something, and the main risk.

== R1. Open-core polarizabilities: Yb first, then Cd and Hg, then lanthanides

#field("Question")[Can a first-principles calculation give the Yb clock-state polarizabilities and the magic and tune-out wavelengths within 1% at laptop cost, when the $4 f$ shell opens?]

#field("Why it matters")[Yb is a leading tweezer qubit and a primary clock, and it is where every tool is weakest. Höhn, Ishiyama and Grün in @sec-needs report misses of 10% to a factor of ten. The portal has no computed Yb entry. The same failure blocks Er and Dy, where trap design now relies on measured polarizabilities #c("bloch_2024_anisotropic", "journeaux_2026_determination").]

#field("Where it stands")[CI+all-order with a closed $4 f$ shell works for the Yb ground state. It gives a Yb dimer $C_6$ of 1929(39) against the measured 1932(35) #c("safronova_2012_ytterbium"). For the clock transition it gives $Delta alpha$ near 152 against the measured 145.726(3)#src[S] #c("sherman_2011_high"), 4% high. The same method reaches 0.05% for Sr #c("safronova_2012_blackbody"), so the method is sound and the $4 f$ shell is the problem. Earlier many-body work on the Yb clock states is #c("dzuba_2009_dynamic"). fugu's open-core run is 7.8% low in $Delta alpha$#src[P].

The standard single-reference methods each leave out one class of states, by our reading. Seen from the closed-shell ground state $4 f^(14) 6 s^2$, both $6 s 6 p$ and the intruder $4 f^(13) 5 d 6 s^2$ are single excitations, so an equation-of-motion calculation mixes them correctly. But $6 p^2$, which the #st(3, "P", 0) polarizability needs, is a double excitation and comes out poorly. Fock-space coupled cluster from Yb#super[2+] has $6 s^2$, $6 s 6 p$ and $6 p^2$ in its model space, but a $4 f$ hole is then a one-hole, three-particle state outside the standard sectors. The YbF study #c("pototschnig_2021_electronic") compares three such methods on exactly this question of filled against partly filled $4 f$.

CI over many valence electrons exists. Dzuba's CIPT treats the high-energy configurations perturbatively and was shown on Yb #c("dzuba_2016_combining"). pCI with neural-network selection of configurations scales further on a cluster #c("cheung_2024_pci", "bilous_2024_neural"). Lanthanide polarizabilities are computed by sum over states with adjusted parameters #c("li_2016_optical", "becher_2017_anisotropic"). Not found for an isolated heavy atom: selected CI with spin-orbit coupling applied to polarizabilities, a relativistic matrix-product state, or a valence-space decoupling that puts $4 f$ in the valence space.]

#small[#table(
  columns: (0.8fr, 1.75fr, 0.95fr, 1.6fr),
  table.header([*Idea*], [*How it works*], [*Closest prior work*], [*First experiment and main risk*]),
  [Correlate the spectator pair], [The hole configurations now sit on a frozen $6 s^2$. Let that pair relax and correlate inside the hole sector], [fugu's own open-core code], [Recompute the intruder energy and the #st(1, "P", 1) dipole. A day's work. The gain is small if the error is $4 f$ correlation],
  [Ground-state equation of motion with active triples], [Both troublesome odd states are single excitations of $4 f^(14) 6 s^2$. Triples restricted to $4 f$, $5 d$, $6 s$, $6 p$ repair the double-excitation states], [#c("pototschnig_2021_electronic", "oleynichenko_2020_towards")], [Four-component EOM-CCSD for the intruder and the dipole, as a baseline. Without triples the excitation energy may be several percent off#src[R]],
  [Selected CI with a dressed Hamiltonian], [Sixteen valence electrons. Select configurations by integral size times angular coefficient, add a second-order remainder, extrapolate to zero threshold. Core correlation enters through a second-order or all-order dressing], [#c("dzuba_2016_combining", "mussard_2017_one", "stumpf_2015_importance", "bilous_2024_neural")], [Replace the hand-built configuration space and watch the extrapolated intruder energy against threshold. The error may sit in $5 s$, $5 p$ to $4 f$ correlation and not in CI size],
  [Multishell valence-space decoupling], [A similarity transformation decouples $4 f$, $5 d$, $6 s$, $6 p$ from everything else without perturbation theory, so the intruder is in the model space and not in an energy denominator], [#c("miyagi_2020_ab") for nuclei where cross-shell intruders matter. #c("tichai_2022_combining")], [The Yb#super[+] $4 f^(14) 6 s$ to $4 f^(13) 6 s^2$ interval. The flow may not converge when $5 p$ and $4 f$ are not separated in energy],
  [Tensor network on shells with $J$ symmetry], [One site per subshell, bonds labelled by particle number and $J$. It solves the valence problem that CI cannot reach], [#c("knecht_2013_communication", "battaglia_2017_efficient") for molecules, #c("tichai_2022_combining") for nuclei], [The minimal space is 32 spinors and 16 electrons, $6 times 10^8$ determinants, which CI can do. Test with two correlating shells per $l$. It pays off only beyond about 40 spinors],
)]

#field("Referee")[A zero-shot track on the Lab validator. Development uses Yb $Delta alpha$ 145.726(3) #c("sherman_2011_high"), the Yb dimer $C_6$ #c("safronova_2012_ytterbium"), the intruder energy and the 759 nm magic wavelength, with Sr as a regression set at 247.379(7) #c("safronova_2012_blackbody") and 476.82362(8) nm #c("ma_2025_magic"). The holdout is the Yb #st(3, "P", 0) tune-out at 519.920(9) THz #c("hohn_2024_determining"), the blue and green magic wavelengths of #c("hohn_2023_state"), the inner-shell clock state with magic wavelengths 797.2(4) and 834.2(1) nm and its lifetime #c("ishiyama_2023_observation"), Cd at 419.88(14) nm #c("yamaguchi_2019_narrow"), and Hg once its value is sourced. Gate: Yb $Delta alpha$, the #st(1, "P", 1) dipole and the intruder energy each within 1%. For scale, published theory misses Cd by 0.22 nm. As a control, a run with $4 f$ frozen must return the known wrong dipole of 4.84#src[P]. Er and Dy are the stretch, with #c("becher_2017_anisotropic", "bloch_2024_anisotropic", "journeaux_2026_determination") as referees.]

== R2. Predictive quantum defect models for two-valence Rydberg series

#field("Question")[Can a first-principles short-range calculation plus at most ten measured lines per series predict the remaining Sr and Yb Rydberg levels, other isotopes included, at the few-MHz level?]

#field("Why it matters")[Peper, Kuroda and Hölzl in @sec-needs each hit the limit of the available models. Pair interactions inherit every error, because the Rydberg structure of the hyperfine isotopes is dense and sensitive #c("hummel_2024_engineering", "robicheaux_2019_calculations"). The published Sr model needed an addendum ten years later #c("vaillant_2014_multichannel", "vaillant_2024_addendum"). Ba, Ra, Hg and Ho have even less data.]

#field("Where it stands")[The models in use are empirical fits #c("vaillant_2014_multichannel", "peper_2024_spectroscopy", "kuroda_2025_microwave"), and mqdtfit automates the fitting #c("potvliege_2024_mqdtfit"). The eigenchannel R-matrix method computes channel parameters of the alkaline earths from model potentials and explains their perturbed series #c("aymar_1996_multichannel"). The machinery for two electrons on a finite-element grid exists #c("mccurdy_2004_solving"). fugu has a Bloch R-matrix solver whose tests accept 0.01 to 0.015 in the defect, with no channel coupling outside the box (`mqdt_bloch.rs:863`, `1914`)#src[C].

A defect error of $10^(-3)$ is 53 MHz at $nu = 50$. No calculation alone will reach the MHz level, so the gain has to come from combining a calculation with a few lines. Two results show how far the combination can go when the short-range part is computed well. For H#sub[2]#super[+], quantum-defect parameters from new ab initio calculations let Rydberg series from $n = 28$ to 115 be extrapolated to the ion levels #c("doran_2024_rotational"). For helium, Hylleraas calculations up to $n = 35$ plus defect expansions give ionization energies up to $n = 102$ #c("drake_2026_theory", "drake_1991_quantum"). Not found: a first-principles model for Sr or Yb with a quantified accuracy in the MHz to GHz range, a Bayesian or sloppy-model analysis of these fits, or an emulator for the inner-region solve.]

#small[#table(
  columns: (0.8fr, 1.75fr, 0.95fr, 1.6fr),
  table.header([*Idea*], [*How it works*], [*Closest prior work*], [*First experiment and main risk*]),
  [First-principles prior, few-line fit], [The computed K matrix and its energy slope are the prior mean. A discrepancy term absorbs model error. The posterior gives a $sigma$ for every predicted level], [Bayesian R-matrix fits in nuclear physics #c("odell_2021_performing"). Discrepancy models #c("kennedy_2001_bayesian", "brynjarsdttir_2014_learning")], [Sr #st(1, "S", 0), #st(1, "D", 2), #st(3, "D", 2). Error against the number of training lines, next to a data-only fit. A prior that is off by more than the perturber width hurts when lines are few],
  [Fit only the stiff directions], [Diagonalize the Fisher matrix of the fit. Fit the well-constrained combinations, pin the rest to computed values, and report which predictions depend on pinned directions], [Sloppy models #c("transtrum_2015_perspective")], [The Hessian spectrum of the published Yb model at its own data. The stiff directions may change with the dataset],
  [Core route for high $l$], [For $l >= 4$ the outer electron does not penetrate. The levels follow from the multipole polarizabilities of Sr#super[+] and Yb#super[+] with nonadiabatic terms. Those are one-valence properties, which the four-component engine computes best], [#c("drake_1991_quantum"). The Lab's 0.72 ppm on alkali high $l$#src[B]. Core polarizability matters for trapping too #c("wilson_2019_trapping")], [Sr $5 s n g$ and $5 s n h$ intervals against microwave data. Yb#super[+] has low core excitations that make the nonadiabatic terms large],
  [Emulator for the inner region], [Eigenvector continuation over energy and Hamiltonian parameters evaluates the K matrix in milliseconds, so the full posterior can be sampled], [#c("frame_2017_eigenvector", "furnstahl_2020_efficient", "drischler_2021_toward", "knig_2019_eigenvector")], [K matrix of one Sr symmetry from five snapshots. It speeds up the fit and adds no accuracy],
)]

#field("Referee")[The existing divalent-perturbed and unseen-isotope suites, with the new learning-curve scoring. Proposed gates, to be checked against the published fits first: with ten lines per series, median error at or below 3 MHz and 95th percentile at or below 20 MHz for $30 <= nu <= 70$. With no lines, every symmetry within $3 times 10^(-3)$ in the defect. #super[171]Yb levels predicted from a #super[174]Yb model with a median error at or below 5 MHz. The candidate must beat a data-only fit at the same number of lines, or the calculation adds nothing. Controls are synthetic K-matrix recovery, a shuffled-label run, and a branch-swap detector that can fire. The current one always returns zero (`mqdt_fit.rs:1348`)#src[C].]

== R3. Converged correlation at laptop cost

#field("Question")[Can the four-component coupled-cluster answer for a heavy atom be brought within a stated distance of its own basis-set and triples limit in minutes?]

#field("Why it matters")[Every first-principles number in the package rests on this step, and so does every honest $sigma$. Today an accuracy figure describes one truncation. R1, R5 and R6 each get cheaper by whatever factor this problem wins.]

#field("Where it stands")[fugu solves CCSD in a small space and adds the rest from lower-level differences and a single-point partial-wave tail#src[C]. Its defect error stops improving at `l_cc = 5`#src[P], so the remainder is in the method. The field agrees on where it is. For Cs dipoles, nonlinear terms and valence triples make large contributions #c("tan_2023_precision"). Iterated triples for core and valence were first tested on transition properties in 2025, for Ra#super[+] #c("li_2025_lifetimes"). Fr $9 p$ and $10 p$ energies carry a residual global offset #c("lassgues_2026_energies"). Kozlov estimates high partial waves by valence perturbation theory to make error assessment more reliable #c("kozlov_2026_high"). All of these run on clusters.

Other fields have cheaper routes. Frozen natural spinors from a second-order density make four-component coupled cluster converge faster in the virtual space, for molecules #c("chamoli_2022_reduced"). Nuclear theory uses perturbative natural orbitals the same way #c("hoppe_2020_natural"). Factorized integrals cut the cost of second and third order #c("hohenstein_2012_tensor") and of the triples correction #c("jiang_2022_tensor", "zhao_2024_prospects"), and nuclear theory has its own version #c("tichai_2018_tensor", "tichai_2019_pre"). Explicit correlation removes the slow partial-wave tail #c("klopper_1987_m"), its relativistic coalescence conditions are worked out #c("li_2012_relativistic"), and transcorrelation moves the same idea into the Hamiltonian #c("cohen_2019_similarity", "mrchen_2024_non"). Not found in any relativistic atomic all-order code: natural-orbital truncation, factorized triples, or explicit correlation.]

#small[#table(
  columns: (0.8fr, 1.75fr, 0.95fr, 1.6fr),
  table.header([*Idea*], [*How it works*], [*Closest prior work*], [*First experiment and main risk*]),
  [Natural orbitals per $kappa$], [For a closed-shell core the second-order density is block diagonal in $kappa$. Diagonalize each small block in the full spline space, keep the leading orbitals, and correct for the rest at second order. Halving the virtuals cuts the triples cost sixteenfold], [#c("chamoli_2022_reduced", "hoppe_2020_natural")], [Rb and Cs removal energy and D1 dipole against retained virtuals per $kappa$, next to the current energy-ordered cut. A core-dominated density describes diffuse valence orbitals badly, so the valence pairs need their own weight],
  [Pair-resolved tails with an uncertainty], [Fit the partial-wave tail of each pair class separately at second order, where $l = 10$ is cheap, and transfer the ratio to coupled-cluster pairs. A random-walk ensemble over possible continuations gives the extrapolation error], [#c("kozlov_2026_high", "wang_2021_rates"). The random-walk estimate #c("lang_2025_estimating")], [Predict the $l = 8$ to 10 increments of the Cs $6 s$ self-energy from $l <= 6$. The relativistic tail may not follow the nonrelativistic exponents],
  [Grid-factorized integrals, optimized contraction order], [On a radial quadrature grid every Slater integral is exactly a product of orbital values and a multipole kernel. No fitting is needed, unlike in molecules. Second order, third order and triples become tensor networks over orbital, grid, denominator and angular indices, and a contraction-order optimizer picks the cheapest path], [#c("hohenstein_2012_tensor", "jiang_2022_tensor"). Automated angular reduction #c("tichai_2020_symmetry")], [Second-order self-energy in factorized form. Accuracy against grid size and denominator quadrature, and operation count against the current code. Denominators that span deep core levels need many quadrature points],
  [Explicitly correlated tail], [A short-range pair function supplies only the partial waves above the cutoff], [#c("klopper_1987_m", "li_2012_relativistic")], [Second-order pair energy of He-like and Be-like ions against known limits. The integrals and the kinetic balance are hard. Highest risk of the four],
)]

#field("Referee")[The convergence track. The validator runs the same Hamiltonian once at brute force, with all core shells and partial waves to a demonstrated plateau, and seals the energies. Shifted-charge twins such as $Z = 37.05$ are computed fresh, so stored answers fail. Gate: maximum deviation at or below 1 cm#super[-1] from Li to Cs and 3 cm#super[-1] for Fr and Ra#super[+], within 300 s per species. The returned error estimate must cover the true error in at least 90% of cases. For scale, 1 cm#super[-1] on the Cs $6 s$ energy is $3 times 10^(-5)$ in the quantum defect.]

== R4. Calibrated uncertainties

#field("Question")[Can every number carry a $sigma$ whose stated coverage holds on sealed data, without bars so wide that they say nothing?]

#field("Why it matters")[Experimentalists copy $sigma$ into error budgets. Ma and Aeppli in @sec-needs show comparisons limited by the theory bar. ARC, PairInteraction and rydcalc print none. fugu's own $sigma$ is a lookup that is twice too wide on average, with an RMS standardized residual of 0.44 on 51 checks#src[P], and wrong by orders of magnitude where a table is wrong.]

#field("Where it stands")[Atomic theory has guidelines #c("chung_2016_uncertainty", "dobaczewski_2014_error") and a critical-evaluation practice #c("kramida_2024_evaluation"). The usual estimate is the spread between two approximations. It has failed in public. Theory and experiment for the multipolar polarizabilities of the Sr clock differed substantially #c("wu_2019_dynamic") until negative-energy states were included #c("porsev_2023_contribution").

Nuclear theory went further. A Gaussian-process model treats the coefficients of an expansion as draws from one distribution and predicts the size of the omitted orders #c("melendez_2019_quantifying"), and later tests mapped where that assumption holds #c("millican_2024_assessing", "millican_2025_assessing"). A common framework combines models with data #c("phillips_2020_get"). Emulators make sampling affordable #c("knig_2019_eigenvector", "ekstrm_2019_global", "duguet_2023_eigenvector"), and history matching carried the approach to #super[208]Pb #c("hu_2021_ab"). Quantum chemistry has a review that finds no common standard for reporting or validating prediction uncertainty #c("pernot_2022_long"), and a random-walk estimate of basis-set extrapolation error #c("lang_2025_estimating"). Plane-wave density functional theory has computable error bounds from residuals #c("cancs_2021_practical", "herbst_2020_posteriori", "bordignon_2024_fully"). Automatic differentiation through a quantum chemistry code exists #c("tamayomendoza_2017_automatic", "zhang_2022_differentiable"). Not found: any of these applied to atomic structure, or a retrospective study of how often published atomic theory error bars covered later measurements.]

#small[#table(
  columns: (0.8fr, 1.75fr, 0.95fr, 1.6fr),
  table.header([*Idea*], [*How it works*], [*Closest prior work*], [*First experiment and main risk*]),
  [Retrospective coverage study], [Collect predictions that preceded a precise measurement and score how often the stated bar covered it. This sets the baseline that "calibrated" has to beat], [Not found], [Start from the cases in this note: Sr 477 nm, Cd 420 nm, the Yb inner-shell lifetime, the Sr multipolar terms. Selection bias, since failures get published],
  [The ladder as an expansion], [fugu's sequence from Dirac-Fock through RPA, second order, all-order, triples, Breit and QED gives order-by-order corrections. Model their scaled sizes across species and states as one Gaussian process, and read the missing-order $sigma$ from it], [#c("melendez_2019_quantifying", "millican_2024_assessing")], [Leave-one-species-out coverage on the 51 checks. The ladder has no small parameter, and the regularity assumption fails in places even for nuclear forces #c("millican_2025_assessing")],
  [Residuals as predictors], [The validator already computes gauge, sum-rule and commutator residuals. Regress the true error on them across the ladder and use the map to predict $sigma$], [Lab validator#src[B]], [The 44 transitions of the Lab database at every rung. A method can satisfy gauge invariance and still be wrong],
  [Mix the two pipelines], [The calibrated and the first-principles pipeline often both give the number. Combine them with weights learned on development data and a discrepancy term for the calibrated one], [#c("phillips_2020_get", "kennedy_2001_bayesian")], [Polarizabilities where both exist. The two share inputs, so their errors are correlated],
  [Bound what can be bounded], [Input sensitivities by differentiation through the solver. Basis and pair-space truncation from residuals and a second-order remainder], [#c("cancs_2021_practical", "zhang_2022_differentiable", "lang_2025_estimating")], [The pair potential with a second-order estimate of the discarded states. No bound exists for the many-body truncation itself],
)]

#field("Referee")[The scored-$sigma$ track, with a proper scoring rule #c("gneiting_2007_strictly") on sealed measurements at least five times more precise than fugu's $sigma$, including unseen species and unseen property classes. Proposed gates: mean interval score better than the lookup baseline by a margin fixed in advance, one-sigma coverage of $68 plus.minus 8$ percent, two-sigma coverage of at least 92 percent, and no standardized residual above 5. Controls: a degraded basis must widen $sigma$ and still cover, and a planted table error must be flagged and not absorbed into a wider bar.]

== R5. Dipole amplitudes at tune-out precision

#field("Question")[Can first-principles dipole amplitudes and their ratios reach the precision of tune-out measurements, a few parts in $10^5$?]

#field("Why it matters")[Magic and tune-out wavelengths are the most requested numbers in @sec-needs, and they are the only dipole observables measured better than $10^(-4)$. Matching them is the one way to show matrix elements at that level, and the credibility carries to lifetimes and light shifts that no experiment checks as well.]

#field("Where it stands")[The #super[87]Rb tune-out between the D lines is 790.03235(3) nm, which fixes the line-strength ratio at 1.99219(3) #c("leonard_2015_high"). A later revision moved the last digits#src[R]. The best calculation gives 1.9919(5)#src[S] #c("roberts_2022_electric"), about fifteen times less precise. The same group worked out QED corrections to the amplitudes #c("fairhall_2022_qed"). Cs is measured at 880.21790(40) nm#src[S] #c("ratkata_2021_measurement"). For Cs, normalized amplitude ratios deviate strongly from the nonrelativistic limit near Cooper-like minima #c("tan_2023_precision"). fugu's calibrated mode lands 0.7 pm low for Rb#src[L], with one correlation scale factor shared by $p_(1\/2)$ and $p_(3\/2)$ (`alkali.rs:337-339`)#src[C]. Building true coupled-cluster dipoles is in the improve pile and comes first. The research starts where that result stops.]

#small[#table(
  columns: (0.8fr, 1.75fr, 0.95fr, 1.6fr),
  table.header([*Idea*], [*How it works*], [*Closest prior work*], [*First experiment and main risk*]),
  [Compute the departure from 2 directly], [The ratio is $2(1 + epsilon)$ with $epsilon = -0.39%$ for Rb. Obtain $epsilon$ as a response to the $j$-dependent part of the Hamiltonian with one set of amplitudes, so basis and truncation errors cancel. One percent of $epsilon$ is $4 times 10^(-5)$ on the ratio], [#c("tan_2023_precision") for ratios], [A term-by-term budget of the Rb ratio in the four-component engine. QED and Breit corrections #c("fairhall_2022_qed") enter at this level and do not cancel],
  [Select triples by their effect on the dipole], [Estimate each valence triple's contribution to the amplitude at second order, keep those above a threshold and extrapolate], [#c("tan_2023_precision", "li_2025_lifetimes")], [Cs $6 s$ to $6 p$. The fraction of triples that recovers 90% of the full shift. The estimate may rank triples badly near a Cooper minimum],
  [Use the residuals], [Length and velocity forms and the sum rule constrain the amplitude. Weight the hierarchy of approximations by how well each satisfies them], [Lab validator#src[B]], [Shared with R4],
)]

#field("Referee")[The existing interaction suite in zero-shot mode. It already holds six wavelengths, eight amplitudes and the Rb ratio#src[B]. New sealed records add lifetimes and branching ratios, for example the Ra#super[+] $6 d$ lifetimes of 303.8(1.5) and 642(9) ms #c("li_2025_lifetimes"). Proposed gates: Rb tune-out within 0.2 pm, which is about $6 times 10^(-5)$ in the ratio by our sensitivity estimate, and K and Cs within 1 pm. The holdout adds the Rb $5 s$ to $6 p$ light-shift cancellation points #c("herold_2012_precision") and the #super[7]Li tune-out #c("copenhaver_2019_measurement").]

== R6. Ab initio quantum defects for one-valence atoms

#field("Question")[Can a four-component calculation predict the quantum defects of alkali atoms and alkali-like ions to $10^(-4)$ with no measured level and no measured ionization energy?]

#field("Why it matters")[Computed Ritz tables are a product feature by decision. Any species without a measured table gets its Rydberg levels from this calculation, and the catalog stores the result. For the common alkalis the need is weaker. Their defects are measured to $10^(-6)$ or better #c("mack_2011_measurement", "peper_2019_precision", "shen_2024_ultraprecise"), and the stale-table problem that Allinson found is solved by better tables. The value is elsewhere. Fr had no data for $p$ states above $n = 8$ until 2026 #c("lassgues_2026_energies"), and Ra#super[+] and the Rydberg series of ion qubits are no better off. A group planning such an experiment needs lines before buying lasers. It is also the sharpest test of the engine, with a seven-digit referee where dipoles offer four.]

#field("Where it stands")[Published all-order energies of low states are good to about 0.1% #c("dzuba_2013_all"), and to 0.04% for Cs $6 s$#src[S] #c("roberts_2022_electric"). That implies about $4 times 10^(-4)$ in the defect, or 21 MHz at $nu = 50$. fugu's recorded best is 0.00041 for #super[87]Rb and 0.0010 for #super[133]Cs#src[P]. Not found: any published first-principles defect near $n = 60$ for an alkali atom.]

#small[#table(
  columns: (0.8fr, 1.75fr, 0.95fr, 1.6fr),
  table.header([*Idea*], [*How it works*], [*Closest prior work*], [*First experiment and main risk*]),
  [Energy-dependent self-energy at threshold], [The defect is a smooth function of energy. Evaluate a correlated self-energy on the matching surface at a few energies near threshold, and one calculation gives the whole series with its Ritz slope], [Coupled-cluster Green's function #c("bhaskarannair_2016_coupled"). The all-order correlation potential #c("dzuba_2013_all")], [Rb $s$, $p$, $d$ defects and slopes against #c("mack_2011_measurement"). The accuracy is limited by the same missing triples as R3, so the gain is coverage],
  [Learn the residual across species], [The error of the computed defect is smooth in $Z$, $l$ and $j$. A Gaussian process trained on species with data predicts the correction and its $sigma$ for species without], [Not found for atoms], [Leave one alkali out of K, Rb, Cs and predict it. With four or five species the model has little to learn from],
)]

#field("Referee")[The level suites in zero-shot mode, where the unseen-species families already exist for Li and Na#src[B]. New sealed species are Fr and the ions. Gate: RMS defect error at or below $10^(-4)$ over $S$ to $F$ channels on holdout species, which is 3.6 MHz for Rb $60 S$. Controls: the mass-shifted twin must reproduce the measured #super[85]Rb to #super[87]Rb shift, and the inverted Rb $n D$ fine structure must come out with the right sign.]

= Scope by electronic-structure class <sec-tiers>

The species list below is recalled and needs a lookup before anyone relies on it#src[R]. What fugu can promise depends on the class.

#small[#table(
  columns: (1.1fr, 2fr, 1.7fr),
  table.header([*Class*], [*Cold-atom species*], [*Status*]),
  [One valence electron], [H, Li, Na, K, Rb, Cs, Fr. Be#super[+], Mg#super[+], Ca#super[+], Sr#super[+], Ba#super[+], Yb#super[+], Ra#super[+]], [Computed with a derived $sigma$],
  [Two valence electrons, closed core], [Mg, Ca, Sr, Ba, Ra, Zn, Cd, Hg. Al#super[+], In#super[+], Lu#super[+]], [Computed with a derived $sigma$, by a published method],
  [Open core], [Yb], [Rydberg tables now. Polarizabilities are a research target, R1],
  [Open shell], [Cr, Er, Dy, Ho, Tm, Eu, Ti, metastable noble gases], [Research target after R1. No data sheet until computed],
)]

= Order of work

#small[#table(
  columns: (auto, 1.25fr, 1.5fr, 1.2fr, 1.5fr),
  table.header([], [*Problem*], [*Lab work first*], [*Depends on*], [*First experiment*]),
  [R3], [Converged correlation], [Convergence references, data-free build], [Engine tests], [Natural orbitals per $kappa$],
  [R6], [Ab initio defects and Ritz tables], [Zero-shot mode, Fr and ion records], [Same campaign as R3], [Self-energy at threshold for Rb],
  [R1], [Open-core polarizabilities], [Yb, Cd, Hg records], [R3 for cost], [Correlate the spectator pair],
  [R2], [Sr and Yb Rydberg models], [Learning curve], [Table repairs], [Prior plus few lines on Sr],
  [R5], [Dipole ratios], [Lifetime and branching records], [R3, true coupled-cluster dipoles], [Rb ratio budget],
  [R4], [Calibrated uncertainties], [Scored $sigma$], [Derived $sigma$ in place], [Retrospective coverage study],
)]

The cuts and the engine tests come before any research, because a campaign should not spend attempts on a table error or an untested engine. The Lab changes come next: the data-free build, the gate mismatch of Campaign 2, zero-shot mode and scored $sigma$.

The first campaign joins R3 and R6. The four-component engine is now the only many-body engine, so its convergence comes first, and the quantum defect is its sharpest referee. The same campaign produces the Ritz generator the catalog needs. R1 follows, since it is the loudest complaint from experiments and it builds on a converged engine. R2 touches different code and can run alongside either. R1 and R2 match the roadmap of issue 9. R5 waits for true coupled-cluster dipoles. R4 moves behind the derived $sigma$, which ships first and gives the calibration something to calibrate.

= Still open

+ Plans are in `docs/superpowers/plans/`. `2026-12-07-polished-core-roadmap.md` covers the program and `2026-12-07-phase1-removals.md` covers the removals task by task.
+ Campaign 2. Our call is to rerun its holdout against the written gates and to refuse promotion on a failed holdout without a recorded override.

#set text(size: 8.6pt)
#bibliography("autoresearch-problems.bib", title: "Sources", style: "ieee")
