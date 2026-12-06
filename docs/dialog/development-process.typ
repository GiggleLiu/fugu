// fugu development process and conversation-dump summary report.
// Build from repository root:
//   typst compile --root . docs/dialog/development-process.typ docs/build/fugu-dev-history.pdf
#set document(title: "fugu development process, prompt history, and conversation-dump analysis")
#set page(paper: "a4", margin: (x: 2.0cm, y: 1.9cm), numbering: "1")
#set text(font: "New Computer Modern", size: 9.8pt, fill: rgb("253a34"))
#set par(justify: true, leading: 0.60em, spacing: 0.80em)
#set heading(numbering: "1.")
#show link: set text(fill: rgb("#1f5fa8"))
#show table: set par(justify: false)
#set table(inset: 4.2pt, stroke: (x: none, y: 0.4pt + rgb("d6ded8")), align: left)
#let box-note(body) = block(
  fill: rgb("#f3f6fa"),
  inset: 9pt,
  radius: 3pt,
  width: 100%,
  stroke: (left: 2pt + rgb("#1f5fa8")),
  body,
)

#align(center)[
  #image("../../assets/fugu-logo.png", width: 42pt)
  #v(3pt)
  #text(size: 15.5pt, weight: "bold")[fugu development process and prompt history] \
  #v(2pt)
  #text(size: 10pt)[Autoresearch campaigns, Rust foundry releases, multi-tool orchestration, and 6-dimension conversation analysis] \
  #v(2pt)
  #text(size: 8.8pt, fill: luma(90))[Branch `docs/dev-history` · Nov 25 to Dec 6, 2026 · 14 sessions · 312 human turns + 4 automated reviews]
]
#v(6pt)

#box-note[
  *Executive summary.* Over 11 days (November 25 to December 6, 2026), `fugu` grew from a single autoresearch prompt into a pure-Rust atomic structure library, CLI, 28-isotope AMO catalog, zero-dependency browser WASM calculator, and a Physical Review X manuscript. The complete history spans two repositories (`rydberg-autoresearch` and `fugu`, including its `paper` and `feat/website-precision` worktrees), 14 chat sessions across four tools (`antigravity`, `claude`, `pi`, and agent-dispatched `codex` audits), 312 human user prompts, 4 agent-dispatched cross-model reviews, and 21 Antigravity subagent runs. Across all 312 human prompts, `evaluate` is the top Bloom level (85 turns, 27.2%), higher-order prompts (`analyze`, `evaluate`, `create`) make up 52.2%, and 69.2% operate at `deep` Graesser depth.
]

= Multi-tool workflow

Each agent tool held a distinct role rather than repeating the same loop. The autoresearch repository (`../rydberg-autoresearch`) remains intact on disk, and its archive plus 168-paper markdown knowledge base was also migrated onto the `paper` branch in commit `076ac0e`.

#table(
  columns: (auto, auto, auto, auto, 1fr),
  [*Tool*], [*Sessions*], [*Human*], [*Auto*], [*Role in this project*],
  [`antigravity`], [1 (+21 sub)], [275], [0], [Primary 11-day thread (`d4138f7e`) spanning `rydberg-autoresearch` Campaigns 1 and 2, `fugu` v0.1.0 to v0.6.0+, pure ab initio Ritz breakthroughs, and `fugu-paper`.],
  [`claude`], [4], [20], [2], [Two agent-dispatched PRX reviews (referee and visual editor) on Nov 29; two interactive human sessions for the numerical-methods study exam (`f20009a6`) and the precision-first website redesign (`dc27cb3a`).],
  [`pi`], [7], [17], [0], [Fast side-channel for concept lookups (`what is MQDT?`, `what is BBR-PI`), repo sync/status checks, and adversarial precision audits against ARC that fed back into `d4138f7e`.],
  [`codex`], [2], [0], [2], [Agent-dispatched physics audits on Nov 29: a 6-gap precision audit across core Rust modules and the mathematical blueprint for Tier-1 4-component DKB DCB+QED+RPA+LCCSD.],
  [*Total*], [*14*], [*312*], [*4*], [Enriched JSONs live in `docs/dialog/<source>/<topic>/`; full untruncated transcripts live in `docs/dialog/full/`.],
)

= Chronological development arc (9 phases)

== Phase 1: Autoresearch Campaign 1 (Nov 25 to Nov 28)

*Sessions:* Antigravity `d4138f7e` turns 1 to 26; Pi `2026-11-26T11-31-04` turns 1 to 3. *Repo:* `../rydberg-autoresearch` (`3cfdc70` through `d2f67f8`, 39 commits across `main` and `attempt-001`..`attempt-027`).

Turn 1 critiqued ARC and PairInteraction for low numerical accuracy and dependence on experimental line tables, invoking the `sci-brain` autoresearch skill to pursue machine-precision line data and $C_6$/$C_3$ parameters. Stage 1 (`3cfdc70`) locked 11 acceptance gates inside a 300 s local CPU budget; Stage 2 (`12039fd`) built a 24-paper KB, NIST/experimental DBs, and exact 128-bit synthetic operator benchmarks; Stage 3 (`9f62c5b`, `cfab84a`) sealed the sandboxed validator, dev/holdout split, 3 baselines (`ARC`, `PairInteraction v2`, `rydcalc`/`mqdtfit`/`ampsci`), and passed 9/9 negative anti-cheat controls.

Human prompts steered the campaign through a 2-page Typst status report (turn 9), probing ARC's error sources and ZORA vs X2C (turns 10 to 12), setting a multi-element generality bar prioritizing alkalis and alkaline earths (turn 14), enforcing the 5-minute compute budget (turns 15, 18, 20), unpacking the final failing metric on #super[88]Sr (turns 21 to 23), setting the product vision for Rydberg atom array scientists (turn 25), and approving the single sealed holdout run (turn 26). In Pi on Nov 26, you created the private `GiggleLiu/rydberg-autoresearch` remote, synced all 16 worktrees, and asked `"what are H operators in this repo?"`.

#table(
  columns: (auto, auto, auto, auto, 1fr),
  [*Cycle*], [*Attempts*], [*Best dev*], [*Gates*], [*Key advances*],
  [Cycle 1 (`3a0fc93`)], [001 to 006], [`2.65e6`], [Synthesis], [Unified FE-DVR inner-box R-matrix baseline; 5.3x drop from `1.40e7` and `2.04e8`.],
  [Cycle 2 (`0b1eaa4`)], [007 to 012], [`45.02`], [58,858x drop], [Relativistic frozen-core DFCP (934x drop on `unseen_high_l`), exact Lu-Fano MQDT (`4.95e-7` med), exact `j`-subshell RPA (`inter_chi2 = 1.245`).],
  [Cycle 3 (`43d9916`)], [013 to 018], [`3.6265`], [9 / 11], [Spectral Casida GW-BSE eigensolver, dressed-propagator $Sigma^((2+3+4))$, Numerov R-matrix matching; `alkali_extrap`, `divalent_perturbed`, and `tuneout` pass.],
  [Cycle 4 (`61c2c79`)], [019 to 024], [`3.3720`], [10 / 11], [Pauli-BSE `2h-1p` screening and dipole-scaled $Sigma^((3,4))$ solve `unseen_high_l` (`0.73`/`5.59` ppm) in `109.3 s`.],
  [Cycle 5 (`adb3682`)], [025 to 027], [`2.6550`], [10 / 11], [14-parameter $L S$-$j j$ $D_2$ MQDT cuts #super[88]Sr $chi^2_"red"$ to `3.982`; Attempt 027 passes 1,009/1,009 states across 15 isotopes (`Z = 3..87`) in `114.2 s`. Proved via SVD + Cauchy-Schwarz that Vaillant 2024 Table III satisfies $chi^2_"red" >= 2.204$.],
  [Holdout (`d2f67f8`)], [027], [6 / 11], [Rejected (`148.1 s`)], [Exact H `4.38e-12`, local/nonlocal operators `~1e-11`, `alkali_extrap_fs` `2.24e-7`, `unseen_high_l` `7.24e-7` pass. Exposed sparse-MQDT stray-pole blowup (`chi2_red = 786,980`).],
)

== Phase 2: Lab-to-Foundry `fugu` (v0.1 to v0.5.1) and Campaign 2 (Nov 28 to Nov 29)

*Sessions:* Antigravity `d4138f7e` turns 27 to 40. *Commits:* `5e314c1` through `1f12980` (`v0.2.0` to `v0.5.1`); Campaign 2 `campaigns/m4-two-electron/` (`attempt-001` to `attempt-007`).

You commissioned a pure-Rust CLI package modeled on `motcap-rs` with a tutorial, Typst API manual, and technical note (turn 27), rejected `rydberg-rs` for `"blowfish"` -> `fugu` (turn 28), required 36-case user benchmarks, GitHub Pages, 1-sigma CLI uncertainty estimates, a pufferfish logo, prioritized milestones, and the `RESEARCH.md` Lab-to-Foundry protocol (turns 29 to 36). Releases `v0.2.0` (M1 alkali completeness), `v0.3.0` (M2 divalent parity and $F J$ hyperfine MQDT), and `v0.4.0` (M3 27-species catalog, $Z_"net" = 2$ trapped ions, `--ab-initio-z`) shipped on Nov 28.

To conquer Milestone 4 (turns 37 to 38), Campaign 2 in `rydberg-autoresearch/campaigns/m4-two-electron/` (`attempt-007`, `93.6 s` dev / `163.2 s` holdout) eliminated the Campaign 1 holdout failure completely: *0 stray poles and 0 branch swaps* across all 10 dev/holdout MQDT splits, plus first-principles two-electron `CI+MBPT(GW)+TDHF-RPA` reaching `0.0091%` energy and `0.052%` $alpha_0$ on #super[4]He and zero-shot clock magic wavelengths within `0.051%` (#super[24]Mg), `0.466%` (#super[88]Sr), `0.423%` (#super[174]Yb), and `0.905%` (#super[40]Ca). Both promoted into `v0.5.0` (`3b89bdc`). In turn 39, challenging tutorial errors above `1e-6` (`"Isn't accuracy our best selling point?"`) and demanding UTF-8 CLI symbols drove `v0.5.1` (`1f12980`, Brueckner $Sigma_1$, full nonlocal RPA, $C^1$ FE-DVR matching).

== Phase 3: PRX manuscript, cross-model reviews, and `v0.6.0` 4c DCB (Nov 29 to Nov 30)

*Sessions:* Antigravity `d4138f7e` turns 41 to 63; automated Claude reviews `d8b689a7` and `3cc35db5`; automated Codex audits `rollout-2026-11-29T09-35-46` and `rollout-2026-11-29T12-47-23`. *Commits:* `paper` (`a8f5bcb`..`6797925`) and `main` (`1373993`, `v0.6.0`).

You launched a PRX manuscript targeted at a first-year physics PhD student without AMO or quantum-chemistry background (turns 41 to 44), caught experimental vs numerical precision conflation in paragraph 1 (turn 45), stripped meta-guidelines out of prose (turns 47 to 48), added a benchmark table, atom schematic, radial grid figure, and co-author Guo Chen (turns 49 to 52). Two short directives triggered cross-model adversarial audits: turn 46 dispatched Claude Code as both PRX referee (`d8b689a7`) and visual editor (`3cc35db5`, inspecting all 8 PNG figures), and turn 53 queried Codex CLI to close 6 physics gaps and design the Tier-1 4-component Shabaev DKB DCB+QED+RPA+LCCSD architecture. Selecting Tier 1 as the sweet spot (turn 56) delivered `fugu dcb` in `v0.6.0` (`1373993`).

== Phase 4: Self-education sprint in Chinese, exam, and CeTZ diagram (Nov 30)

*Sessions:* Pi `2026-11-30T04-00-15` (1 turn); Claude `f20009a6` (10 turns); Pi `2026-11-30T08-42-18` (2 turns); Antigravity `d4138f7e` turns 64 to 108 (45 turns).

You paused feature work to master the numerical methods yourself: first asking Claude (`f20009a6`) to write an exam and cheatsheet scoped strictly to numerical-method mathematics with inline highlights and 4 consolidated study categories, then switching to Chinese in Antigravity (`d4138f7e` turns 64 to 96) to verify every link from first principles. You compared Gauss-Lobatto quadrature to Runge-Kutta, separated quadrature from ODE solving, questioned why Numerov is insufficient, unpacked Hartree-Fock exchange, caught the DHF vs Dirac relativity contradiction, requested a concrete $V_"QED"$ example, marked unrecovered approximations in yellow with explicit error definitions, and split physical models from numerical algorithms into two separate notes. Turns 97 to 108 iterated on a CeTZ atomic force diagram, fixing color semantics, overlapping labels, wavy interaction lines, and 45 to 60 degree electron placement.

== Phase 5: Qubit coherence, 27-isotope AMO catalog, and WASM (Nov 30 to Dec 1)

*Sessions:* Antigravity `d4138f7e` turns 109 to 132. *Commits:* `main` (`df6dce0`, PRs `#12` and `#13`).

Prompts asked whether `fugu` can estimate $T_1$ and $T_2$ (turn 109), compared #super[87]Rb coherence against experiments (turns 110 to 113), then brainstormed an AMO Atom Catalog website built around cooling, pulse design, Forster energy landscapes, downloadable data, 1-sigma precision annotations, unified navigation/templates, and a browser WASM calculator (turns 119 to 132).

== Phase 6: Pipeline Q&A and pure ab initio Ritz breakthrough (Dec 1 to Dec 3)

*Sessions:* Antigravity `d4138f7e` turns 133 to 216 (84 turns); Pi `2026-12-02T08-20-14` (2 turns). *Commits:* `c4a668b` (`#14`), `5d06875` (`#15`).

A 44-turn teardown of `fugu`'s pipeline (LCCSD vs CCSD, $Lambda$-equations, RPA core relaxation, non-Hermitian LCCSD, QDT/MQDT phase shifts, and empirical Ritz table completeness) culminated in turns 175 to 184: `"Can we compute Ritz table with ab initio method in fugu?"`, `"think harder, do survey, consider innovative approaches"` (spawning 5 parallel survey workers), and *`"let us try pure ab initio"`*.

Subsequent steering injected `ab_initio_rydberg_atoms.pdf` (compact-box Bloch R-matrix insights, turn 195), demanded goal-anchored 2-sentence reporting (turns 196 to 198), split single-valence (`#14`, Dirac-Bloch QDT + `CBS-EA-CCSD(T)`) and two-valence (`#15`, 4c divalent CI+MBPT + Dirac-Bloch MQDT + `[Xe]4f14` Yb+) into two clean PRs, sharded slow CI, and consolidated linear algebra onto `tensor4all/colmat-rs` as a single backend (turns 208 to 216). In Pi on Dec 2, you audited both repos and confirmed `rydberg-autoresearch` remains useful as an evidence archive.

== Phase 7: Collaborator lab requests, archive migration, and 10#super[-6] push (Dec 3 to Dec 5)

*Sessions:* Antigravity `d4138f7e` turns 217 to 247 (31 turns); Pi `2026-12-04T13-02-16` (1 turn) and `2026-12-05T00-48-09` (6 turns). *Commits:* `main` (`759797f`, `15caa12`, `3e8bb3c`, `71d068a`, `8eb8218`); `paper` (`076ac0e`..`7b57191`).

In turn 218, pasting a real lab chat between collaborator Guo Chen and experimentalist LL identified two missing capabilities: short-range divalent pair interactions and complex high-$L$ states. That directly drove `759797f` and `15caa12` (high-$L$ $F/G/H$, #super[173]Yb inverted-HFS $F J$ MQDT, 3D/heteronuclear order-5 pairs, Fermi-Omont dimers, planar Casimir-Polder). Turn 231 migrated `rydberg-autoresearch` and the 168-paper KB onto `paper` (`076ac0e`).

On Dec 4 and 5, independent audits in Pi challenged whether ab initio line structure actually hit the original $10^(-6)$ bar and measured periodic-table Ritz coverage (`11%` in `fugu`, `7.6%` in ARC 3.0). Bringing that critique into Antigravity turn 242 (`"I recieved negative comments, with current Ritz value from a.b. initio calculation, it can never give us 10^-6 line structure precision, is it true?"`) triggered `71d068a` (`open-core 4p1h/2p2h MR-RPA clocks` and direct Bloch R-matrix `EA-CCSD(T)+PP` QDT) and the 28-isotope web sync (`8eb8218`).

== Phase 8: Pruning, 4-step paper ladder, and table audit (Dec 5 to Dec 6)

*Sessions:* Antigravity `d4138f7e` turns 248 to 275; Pi `2026-12-06T01-55-48` (`what is BBR-PI`). *Commits:* `main` (`f55a061`); `paper` (`be2dfa0`..`dd49325`).

Guided by `"I care about precision the most"` (turn 250), `f55a061` pruned unused `x2c_xtc` and superseded methods. Turn 251 reorganized the manuscript into a 4-step easy-to-hard capability ladder (`be2dfa0`), turn 257 trimmed non-core sections like BBR-PI (`99b8cc7`), turns 259 to 261 added 16 visual anchors and a unified plotting library (`a677d97`, `6c82eab`), and turns 263 to 275 stripped cluttered cell shading, inline remarks, runtime columns, and red/green colors while splitting Table III into clean `x +/- y` line-first tables and catching ARC experimental vs numerical baseline confusion (`dd49325`). Turns 253, 254, and 262 were accidental cross-project messages retracted immediately in the following turn.

== Phase 9: Precision-first website redesign (Dec 6)

*Sessions:* Claude `dc27cb3a` (10 human turns). *Commits:* `main` (`9f36984`, `61507cd`) and worktree `feat/website-precision` (`070f1e5`..`6908aec`).

Inspecting rendered `_site/` screenshots together, you kept the two-page experimentalist layout, cut `"under the hood"` details in favor of a side-by-side ARC/PairInteraction precision table distinguishing experiment from theory, approved the design spec and implementation plan, and built live baseline snapshots, held-out MQDT scoring (`fit-mqdt --from-anchors`), and cleaner polarizability plots in one session.

= `conversation-dump` 6-dimension analysis (312 human turns)

All 10 human sessions (312 turns) were classified across the six `sci-brain/skills/conversation-dump` academic dimensions; 4 agent-dispatched review sessions (Claude x2, Codex x2) were tagged `automated` and excluded from human distributions while preserving full transcripts.

#grid(
  columns: (1fr, 1fr),
  gutter: 10pt,
  [
    *Bloom cognitive level (`bloom:`)*
    #table(
      columns: (1fr, auto, auto),
      [*Tag*], [*Count*], [*Share*],
      [`evaluate`], [85], [27.2%],
      [`apply`], [61], [19.6%],
      [`remember`], [44], [14.1%],
      [`understand`], [44], [14.1%],
      [`analyze`], [44], [14.1%],
      [`create`], [34], [10.9%],
    )
  ],
  [
    *Graesser depth (`depth:` tier & top 5)*
    #table(
      columns: (1fr, auto, auto),
      [*Tag*], [*Count*], [*Share*],
      [`deep` (all)], [216], [69.2%],
      [`shallow` (all)], [57], [18.3%],
      [`intermediate` (all)], [39], [12.5%],
      [`deep/instrumental`], [99], [31.7%],
      [`shallow/verification`], [51], [16.3%],
      [`deep/judgmental`], [39], [12.5%],
    )
  ],
)
#v(4pt)
#grid(
  columns: (1fr, 1fr),
  gutter: 10pt,
  [
    *Paul and Elder probes (`probe:`)*
    #table(
      columns: (1fr, auto, auto),
      [*Tag*], [*Count*], [*Share*],
      [`none`], [191], [61.2%],
      [`clarification`], [45], [14.4%],
      [`assumption-probe`], [31], [9.9%],
      [`evidence-probe`], [15], [4.8%],
      [`perspective`], [12], [3.8%],
      [`implication`], [12], [3.8%],
      [`meta-question`], [6], [1.9%],
    )
  ],
  [
    *Walton presupposition quality (`presup:`)*
    #table(
      columns: (1fr, auto, auto),
      [*Tag*], [*Count*], [*Share*],
      [`sound`], [282], [90.4%],
      [`factive-gap`], [8], [2.6%],
      [`leading`], [6], [1.9%],
      [`ambiguous`], [5], [1.6%],
      [`loaded`], [4], [1.3%],
      [`missing-context`], [3], [1.0%],
      [`existential-gap` / `complex`], [2 / 2], [0.6% / 0.6%],
    )
  ],
)
#v(4pt)
#grid(
  columns: (1fr, 1fr),
  gutter: 10pt,
  [
    *Long and Sato discourse (`discourse:`)*
    #table(
      columns: (1fr, auto, auto),
      [*Tag*], [*Count*], [*Share*],
      [`indirect-request`], [139], [44.6%],
      [`referential`], [88], [28.2%],
      [`confirmation-check`], [60], [19.2%],
      [`clarification-request`], [23], [7.4%],
      [`rhetorical`], [2], [0.6%],
    )
  ],
  [
    *Graesser mechanism (`mechanism:`)*
    #table(
      columns: (1fr, auto, auto),
      [*Tag*], [*Count*], [*Share*],
      [`action-coordination`], [104], [33.3%],
      [`common-ground`], [63], [20.2%],
      [`knowledge-deficit`], [59], [18.9%],
      [`conversation-control`], [42], [13.5%],
      [`exploration`], [27], [8.7%],
      [`debugging`], [17], [5.4%],
    )
  ],
)

*Per-topic summary:* `research` (5 sessions, 286 turns, 68.9% deep), `brainstorming` (1 session, 10 turns, 60.0% deep), `documentation` (1 session, 10 turns, 100.0% deep), `project-setup` (2 sessions, 5 turns, 60.0% deep), `paper-review` (1 session, 1 turn), and `automated` (4 sessions, 0 human turns).

= Key patterns and workflow friction

Ten short human steering decisions changed the scientific trajectory of `fugu`: setting the 6-digit + 300 s + anti-cheat bar up front; separating lab (`rydberg-autoresearch`) from foundry (`fugu`); refusing errors above `1e-6` in the tutorial (`v0.5.1`); triggering Claude/Codex cross-model reviews (`v0.6.0`); pausing to master the physics and math in Chinese; asking `"Can we compute Ritz table ab initio?"`; feeding in Guo Chen's lab pain points on short-range divalent pairs and high-$L$ states; using Pi as a skeptical second opinion on Dec 5; pruning superseded methods and restructuring the paper into 4 steps; and reframing the site around experimentalist precision tables.

Three small friction patterns also stood out in the 30 flagged presupposition turns: (1) *cross-project terminal bleed* (`missing-context`, 3 turns: `d4138f7e` #253, #254, #262) when juggling parallel long-horizon agents; (2) *long-turn opacity* (`"why take so long?"` in `d4138f7e` #15, #18, #20, #208 and Claude `dc27cb3a` #10); and (3) *terminology ambiguity* on `"line structure"` (Pi `12-05` #1 and `d4138f7e` #245), where naming optical transition vs binding energy vs fine-structure splitting explicitly avoids an extra clarification round.
