# Development process and prompt history

Over 11 days from November 25 to December 6, 2026, `fugu` grew from a single autoresearch prompt into a pure-Rust atomic structure library, CLI, 28-isotope AMO catalog, WebAssembly browser calculator, and a Physical Review X manuscript. The complete history spans two repositories (`rydberg-autoresearch` and `fugu`, including its `paper` and `feat/website-precision` worktrees), 14 chat sessions across four agent tools, 312 human user prompts, 4 agent-dispatched cross-model reviews, and 21 Antigravity subagent runs.

The autoresearch repository (`../rydberg-autoresearch`) is intact on disk and its research archive plus 168-paper markdown knowledge base was also migrated onto the `paper` branch of `fugu` in commit `076ac0e`.

## Multi-tool workflow

Each coding agent played a different role rather than duplicating the same loop.

| Tool | Sessions | Human turns | Automated turns | Role in this project |
|---|---:|---:|---:|---|
| `antigravity` | 1 (+21 subagents) | 275 | 0 | Primary 11-day thread (`d4138f7e`) spanning `rydberg-autoresearch` Campaigns 1 and 2, `fugu` v0.1.0 to v0.6.0+, ab initio Ritz breakthroughs, and `fugu-paper`. |
| `claude` | 4 | 20 | 2 | Two agent-dispatched PRX reviews (referee and visual editor) on Nov 29; two interactive human sessions for the numerical-methods study exam (`f20009a6`) and the precision-first website redesign (`dc27cb3a`). |
| `pi` | 7 | 17 | 0 | Fast side-channel for concept lookups (`what is MQDT?`, `what is BBR-PI`), repo sync and status checks, and adversarial precision audits against ARC that fed directly back into `d4138f7e`. |
| `codex` | 2 | 0 | 2 | Agent-dispatched physics audits on Nov 29: a 6-gap precision audit across core Rust modules and the mathematical blueprint for Tier-1 4-component DKB DCB+QED+RPA+LCCSD. |
| **Total** | **14** | **312** | **4** | Full transcripts live under [`full/`](full/) and 6-dimension tagged reports under [`summary.md`](summary.md). |

Two features of the `conversation-dump` analysis stand out across all 312 human turns:

- **Evaluation drives the loop.** `evaluate` is the single largest Bloom category (85 turns, 27.2%), and higher-order thinking (`analyze`, `evaluate`, `create`) accounts for 52.2% of all prompts while 69.2% operate at `deep` Graesser depth.
- **Independent cross-checking breaks local optima.** When the primary builder thread claimed high precision, querying Pi in a clean context exposed gaps (such as ab initio Ritz falling short of the original 10^-6 line-structure bar on Dec 5) and forced the next algorithmic leap.

## Chronological timeline by phase

Every human prompt across all four tools maps into nine concrete phases below. For a turn-by-turn table of all 316 turns in UTC order, see [`prompts-index.md`](prompts-index.md).

### Phase 1. Autoresearch Campaign 1: setup, 5 cycles, 27 attempts, and sealed holdout

- **Dates:** Nov 25, 06:50 UTC to Nov 28, 09:40 UTC
- **Sessions and turns:** Antigravity `d4138f7e` turns 1 to 26; Pi `2026-11-26T11-31-04` turns 1 to 3
- **Repository:** `../rydberg-autoresearch` (`3cfdc70` through `d2f67f8`, 39 commits across `main` and `attempt-001`..`attempt-027`)

#### What the prompts did
- **Origin spark (turn 1):** Critique ARC and PairInteraction for low numerical accuracy and dependence on experimental line tables; invoke the `sci-brain` autoresearch workflow to target machine-precision line data and $C_6$/$C_3$ interaction parameters using quantum chemistry or applied math methods.
- **Execution and reporting control (turns 2 to 9, Pi turns 1 to 3):** Authorize dispatching Codex for mechanical tasks (turn 3), pick option `6` and resume runs (`continue`), request a project-level achievement summary (turn 7) and a 2-page Typst status report written for a reader with many-body quantum physics, algorithm, and quantum computing background (turn 9). In Pi on Nov 26, create the private `GiggleLiu/rydberg-autoresearch` GitHub remote, sync all 16 worktrees, and ask `"what are H operators in this repo?"`.
- **Technical probing and generality bar (turns 10 to 14):** Ask why ARC fails and why the new approach fixes it (turn 10), why ARC returns `n/a` on synthetic operators and why ZORA was chosen over X2C (turn 11), whether new methods are needed or existing ones suffice (turn 12), authorize more iterations (turn 13), and set a generality bar preferring all elements with alkali and alkaline-earth atoms as top priority (turn 14).
- **Compute discipline and exit decision (turns 15 to 26):** Repeatedly question long iteration wall times (turns 15, 18, 20) against the 5-minute CPU budget, ask for a plain-language explanation of the last failing metric (`spectra_coarse_lit_chi2` on $^{88}\text{Sr}$, turns 21 to 23), test whether the solver covers dielectric constants, optical/electric/magnetic fields, and pair interactions (turn 24), state the product vision (`"I hope it can be a good tool for Rydberg atoms array scientist."`, turn 25), and approve spending the single sealed holdout evaluation (turn 26).

#### Autoresearch Campaign 1 trajectory

Stage 1 (`3cfdc70`) locked the 11-gate acceptance bar within a 300 s local CPU budget. Stage 2 (`12039fd`) built a 24-paper literature KB, NIST/experimental databases, and exact 128-bit synthetic operator benchmarks. Stage 3 (`9f62c5b`, `cfab84a`) built the sandboxed validator, dev/holdout split, 3 external baselines (`ARC`, `PairInteraction v2`, `rydcalc`/`mqdtfit`/`ampsci`), and passed 9/9 negative anti-cheat controls.

| Cycle | Attempts | Best dev score | Gates passed | Key technical advances |
|---|---|---:|---|---|
| Cycle 1 (`3a0fc93`) | `001` to `006` | `2,649,773.47` | Early synthesis | Unified FE-DVR inner-box R-matrix baseline; 5.3x drop from `1.40e7` and `2.04e8` initial runs. |
| Cycle 2 (`0b1eaa4`, `136646a`) | `007` to `012` | `45.0198` | Major leap (58,858x drop) | Ab initio relativistic frozen-core DFCP (`934x` drop on `unseen_high_l`), exact closed-channel Lu-Fano MQDT (`divalent_perturbed` PASS at `4.95e-7` med), exact relativistic `j`-subshell RPA (`inter_chi2 = 1.245` PASS). |
| Cycle 3 (`43d9916`) | `013` to `018` | `3.6265` | 9 / 11 | Spectral Casida GW-BSE eigensolver, dressed-propagator $\Sigma^{(2+3+4)}$, Numerov R-matrix matching; `alkali_extrap`, `divalent_perturbed`, and `tuneout` all pass. |
| Cycle 4 (`61c2c79`) | `019` to `024` | `3.3720` | 10 / 11 | Pauli-BSE `2h-1p` screening and dipole-scaled $\Sigma^{(3,4)}$ solve `unseen_high_l` (`0.73` ppm med, `5.59` ppm p95) in `109.3 s`. |
| Cycle 5 (`adb3682`) | `025` to `027` | `2.6550` | 10 / 11 | 14-parameter exact $LS$-$jj$ $D_2$ MQDT cuts $^{88}\text{Sr}$ $\chi^2_{\text{red}}$ to `3.982`; Attempt 027 strips hardcoded species checks and passes 1,009/1,009 states across 15 isotopes (`Z = 3` to `87`) in `114.2 s`. Proved via 15-attempt SVD plus Cauchy-Schwarz bound that even the published 22-parameter Vaillant 2024 Table III oracle satisfies $\chi^2_{\text{red}} \ge 2.204$ on the 1982 Beigang data. |
| Sealed holdout (`d2f67f8`) | `027` | 6 / 11 passed (`148.1 s`) | Rejected | Exact hydrogen `4.38e-12`, local/nonlocal operators `~1e-11`, `alkali_extrap_fs` `2.24e-7`, `unseen_high_l` `7.24e-7` all pass. Exposed catastrophic sparse-split stray-pole blowup (`chi2_red = 786,980`) and the lack of a genuine first-principles two-electron solver. |

### Phase 2. From research lab to `fugu` Rust foundry, M1 to M4, and Campaign 2

- **Dates:** Nov 28, 09:47 UTC to Nov 29, 00:37 UTC
- **Sessions and turns:** Antigravity `d4138f7e` turns 27 to 40
- **Repositories:** `fugu` (`5e314c1` through `1f12980`, tags `v0.2.0` to `v0.5.1`) and `../rydberg-autoresearch/campaigns/m4-two-electron/` (Attempts `001` to `007`)

#### What the prompts did
- **Product blueprint and naming (turns 27 to 32):** Commission a pure-Rust package with CLI as the primary interface, modeled after `motcap-rs` with a tutorial, Typst API manual, and researcher technical note covering approximations and the two-electron gap (turn 27). Reject `rydberg-rs` in favor of a name with taste (`"how about 'blowfish'"`, becoming `fugu`, turn 28). Demand user-case benchmarks (turn 29), private GitHub remote sync (turn 30), a single-page release site (turn 31), and GitHub Pages setup (turn 32).
- **Uncertainty bars and Lab-to-Foundry protocol (turns 33 to 36):** Challenge the finite atom list (turn 33), file GitHub issues and request physics-grounded error estimates in CLI output (turn 34), ask for a pufferfish logo, prioritized milestones, strong validation benchmarks, and a formal protocol balancing autoresearch against clean releases (`RESEARCH.md`, turn 35), then launch `/goal` to execute milestones M1 to M3 (turn 36).
- **Conquering M4 via Campaign 2 (turns 37 to 38):** Approve running Campaign 2 in `rydberg-autoresearch/campaigns/m4-two-electron/` and shipping both `#8` (pole-safe MQDT fitter) and `#7` (two-electron `CI+MBPT(GW)+TDHF-RPA`) together as `v0.5.0`.
- **Holding the 1e-6 bar and polish (turns 39 to 40):** Demand UTF-8 symbols instead of `+/-` and confront tutorial errors exceeding `1e-6` (`"Isn't accuracy our best selling point?"`, turn 39), selecting option `2` (turn 40) to tighten the core physics rather than just relabeling outputs.

#### Repository milestones shipped
- `5e314c1` -> `d75c6a6`: Initial `fugu` v0.1.0, 36-case benchmarks, 1-sigma CLI uncertainties, pufferfish logo, and `RESEARCH.md` Lab-to-Foundry protocol.
- `10a5c96` (`v0.2.0`, M1): E2/MW drive, finite-waist ponderomotive tweezers, Forster scanner, external-field and heteronuclear pairs.
- `a970706` (`v0.3.0`, M2): Divalent parity and exact $LS \to jj \to FJ$ hyperfine MQDT ($^{171}\text{Yb}$, $^{87}\text{Sr}$).
- `94a2ea0` (`v0.4.0`, M3): 27-species catalog, $Z_{\text{net}} = 2$ trapped ions, and `--ab-initio-z`.
- **Autoresearch Campaign 2 (`m4-two-electron`, Attempts `001` to `007`):** Solved both Campaign 1 holdout failures in `93.6 s` dev / `163.2 s` holdout: **0 stray poles and 0 branch swaps** across all 10 dev/holdout MQDT splits (replacing `chi2_red = 786,980`), plus first-principles two-electron `CI+MBPT(GW)+TDHF-RPA` hitting `0.0091%` energy and `0.052%` $\alpha_0$ on $^{4}\text{He}$ and zero-shot clock magic wavelengths within `0.051%` ($^{24}\text{Mg}$), `0.466%` ($^{88}\text{Sr}$), `0.423%` ($^{174}\text{Yb}$), and `0.905%` ($^{40}\text{Ca}$). Promoted into `3b89bdc` (`v0.5.0`) and tightened in `1f12980` (`v0.5.1`).

### Phase 3. PRX manuscript, cross-model reviews, and Tier-1 4-component DCB (`v0.6.0`)

- **Dates:** Nov 29, 06:34 UTC to Nov 30, 05:10 UTC
- **Sessions and turns:** Antigravity `d4138f7e` turns 41 to 63; automated Claude reviews `d8b689a7` and `3cc35db5`; automated Codex audits `rollout-2026-11-29T09-35-46` and `rollout-2026-11-29T12-47-23`
- **Repository:** `paper` branch (`a8f5bcb` through `6797925`) and `main` (`1373993`, tag `v0.6.0`)

#### What the prompts did
- **Manuscript launch and pedagogy rules (turns 41 to 45, 47 to 52):** Brainstorm a LaTeX paper targeting PRX on the `paper` branch aimed at a first-year physics PhD student with no AMO or quantum chemistry background (turns 41 to 44). Catch conflation of experimental vs numerical precision in paragraph 1 (turn 45), remove meta-instructions (`"first-year physics PhD student"`, `"need driven"`) from the prose itself (turns 47 to 48), request a benchmark advantage table (turn 49), add an explanatory atom schematic and radial grid visualization, and add collaborator Guo Chen (HKUST-GZ) as co-author (turns 50 to 52).
- **Cross-model adversarial audits (turns 46 and 53):** Explicitly instruct Antigravity to dispatch Claude Code for a critical writing and figure review (turn 46 -> spawned `d8b689a7` PRX referee and `3cc35db5` PRX visual editor inspecting all 8 rendered PNGs) and to query Codex CLI to close the 6 remaining physics gaps (turn 53 -> spawned `rollout-2026-11-29T09-35-46` gap audit and `rollout-2026-11-29T12-47-23` Shabaev DKB DCB+QED+RPA+LCCSD blueprint).
- **Tier-1 architecture selection and wrap-up (turns 54 to 63):** Probe why the current approach is limited on complex electron structures and whether a generic solver exists (turns 54 to 55), choose Tier 1 as the sweet spot and file issues for Tiers 2 and 3 (turn 56), ask for 2-sentence summaries, a positive highlight, and a concrete "previously impossible, now doable" example (turns 57 to 60), then merge PR `#11`, tag `v0.6.0`, evaluate Tier 2/3 cost vs simplicity, and wrap up the round (turns 61 to 63).

#### Repository milestones shipped
- `a8f5bcb` -> `c95e5db`: Initial PRX draft, Appendices A to G, Claude-reviewed revisions, Codex-audited ablations, BBR photoionization, and Fermi nuclear shifts.
- `1373993` (`v0.6.0`, PR `#11`): Pure ab initio 4-component Dual-Kinetic-Balance (DKB) Dirac-Coulomb-Breit + QED + 4c TDHF-RPA + LCCSD engine (`fugu dcb`), integrated into the paper (`ee1faf2`, `6797925`).

### Phase 4. Self-education sprint: exam, cheatsheet, Chinese conceptual deep-dive, and CeTZ diagram

- **Dates:** Nov 30, 04:00 UTC to Nov 30, 12:01 UTC
- **Sessions and turns:** Pi `2026-11-30T04-00-15` (1 turn); Claude `f20009a6` (10 turns); Pi `2026-11-30T08-42-18` (2 turns); Antigravity `d4138f7e` turns 64 to 108 (45 turns)
- **Artifacts:** Exam paper, numerical-methods cheatsheet, and `fugu-problem-definition.typ` in `~/website/happy-binaries-website/exams/`

#### What the prompts did
- **Building a personal mastery exam (Pi `what is MQDT?`, Claude `f20009a6` turns 1 to 10):** Ask Claude to create an exam testing prerequisite knowledge to understand `fugu` (turn 1), inspect the PDF (turn 2), pivot it from a physics exam to a **mathematical background of numerical methods** exam (turn 3), demand inline keyword highlights with no extra lines (turns 4 to 5), critique 7 categories as too fine and collapse them into 4 study groups (turns 6 to 8), and commit both exam paper and cheatsheet (turns 9 to 10).
- **Mastery-gated tutoring in Chinese (`d4138f7e` turns 64 to 96, plus Pi `08-42-18`):** After polishing the cheatsheet and trying a Pi walkthrough (`"I have no context"`), switch to Chinese in Antigravity and refuse to proceed until fundamentals click (`"GL is fuzzy"`, `"have to say, all, I know little about this field"`, `"what is the target problem? I lost context"`). Test mental models directly: compare Gauss-Lobatto quadrature to Runge-Kutta (turn 70), separate quadrature from ODE integration (turns 71 to 72), challenge why Numerov is not enough (turns 73 to 74, duplicate send fixing `Numerof`), unpack Hartree-Fock exchange (turn 75), demand a 1-page then 2-page prose problem-definition note (turns 76 to 78), insist on marking every unrecovered approximation in yellow with quantitative error definitions and compute-budget dependence (turns 79 to 86), catch the DHF vs Dirac relativity contradiction (turns 87 to 90), ask for a concrete example of $V_{\text{QED}}$ (turns 91 to 94), and cleanly split physical model definition from numerical algorithms into two separate notes (turns 95 to 96).
- **CeTZ atomic force diagram iteration (turns 97 to 108):** Request an atomic force diagram labeling every Hamiltonian term, reject ugly hardcoded arrows (`"看看 ~/tcode/cetz"`), enforce meaningful color grouping by physical class (e.g., relativistic terms), fix overlapping text and lines, replace straight arrows with wavy interaction lines, and place the two electrons at 45 to 60 degrees so parallel red/blue interaction lines stay legible.

### Phase 5. Qubit coherence ($T_1$/$T_2$), 27-isotope AMO catalog, and browser WASM

- **Dates:** Nov 30, 14:44 UTC to Dec 1, 09:34 UTC
- **Sessions and turns:** Antigravity `d4138f7e` turns 109 to 132
- **Repository:** `main` (`df6dce0`, PRs `#12` and `#13`)

#### What the prompts did
- **Coherence primitives (turns 109 to 116):** Ask whether `fugu` can estimate $T_1$ and $T_2$ (turn 109), approve adding coherence primitives plus an experimental comparison tutorial (turns 110 to 111), query the $^{87}\text{Rb}$ $T_1$/$T_2$ gap against lab measurements (turns 112 to 113), and commit/push (turns 114 to 116).
- **AMO catalog and browser WASM (turns 117 to 132):** Two quick note fixes (`what is V_loc'`, `number equations`, turns 117 to 118), then brainstorm a public AMO Atom Catalog website focused on cooling and pulse design (turn 119). Choose an incremental rollout starting simple then expanding to 27 species + browser WASM (turns 120 to 122), flag missing website preview (turn 123), request downloadable pulse-design data, Forster energy landscapes, unified site navigation, precision annotations, and a shared template across release and catalog pages (turns 124 to 129), then squash and merge PR `#12` (turns 130 to 132).

### Phase 6. Pipeline interrogation and the pure ab initio Ritz breakthrough

- **Dates:** Dec 1, 11:48 UTC to Dec 3, 15:35 UTC
- **Sessions and turns:** Antigravity `d4138f7e` turns 133 to 216 (84 turns); Pi `2026-12-02T08-20-14` (2 turns)
- **Repository:** `main` (`c4a668b` PR `#14`, `5d06875` PR `#15`)

#### What the prompts did
- **Interrogating the full solver pipeline (turns 133 to 176):** Open the paper PDF and run a 44-turn Socratic teardown of `fugu`'s physics: why LCCSD over CCSD, whether $\Lambda$-equations are needed, electron count $N = Z - q$, why RPA is still needed alongside coupled cluster, ZORA vs DCB tradeoffs, adding self-contained ZORA/DCB appendices modeled on `fugu-problem-definition.pdf`, whether non-Hermitian LCCSD affects RPA (catching a mental-model `factive-gap`), why core and valence polarizabilities add, how LCCSD computes excited $np$ states yet not high-$n$ Rydberg states, avoiding RPA+Ritz double counting, understanding QDT/MQDT phase shifts, and checking how complete empirical Ritz tables really are.
- **The turning point (turns 175 to 184):** Ask `"Can we compute Ritz table with ab initio method in fugu?"` (turns 175 to 176), push for precision (`"any idea to reach the required precision in ab initio way?"`, `"think harder, do survey, consider innovative approaches"`, turns 177 to 178 -> triggered 5 parallel literature survey subagents and a 1-page Typst brief in turns 179 to 183), and give the go signal: **`"let us try pure ab initio"`** (turn 184).
- **Iterating to MHz-class ab initio Ritz and divalent 4c MQDT (turns 185 to 207, Pi `12-02`):** Track distance to goal with explicit design priorities (`"elegance, simplicity, speed and generalizability"`, turns 187 to 188), authorize Aliyun cloud compute while preferring faster local algorithms (turn 189), demand a `task / precision / required precision / time` table specifically for ab initio Ritz (turns 190 to 191), approve the 4-phase plan (turns 192 to 194), inject `~/Downloads/ab_initio_rydberg_atoms.pdf` (compact-box Bloch R-matrix insights, turn 195), enforce goal-anchored 2-sentence reporting and probe why `< 10-20 MHz` matters and why $^{87}\text{Rb}$ $D$-states lag (turns 196 to 198), and authorize splitting single-valence (`#14`) and two-valence (`#15`) into two clean PRs (turns 199 to 207). In Pi on Dec 2, audit status across `fugu` and `../rydberg-autoresearch` and confirm `rydberg-autoresearch` remains useful as an evidence archive.
- **CI speed and `colmat-rs` single linear-algebra backend (turns 208 to 216):** Question slow documentation builds and multi-atom DCB tests (turns 208 to 210), verify precision bars (turn 211), propose `tensor4all/colmat-rs` (turn 213), insist on a single backend rather than maintaining nalgebra alongside `colmat-rs` (turns 214 to 215), and squash-merge PR `#15` (turn 216).

#### Repository milestones shipped
- `c4a668b` (PR `#14`): Ab initio Dirac-Bloch QDT Ritz solver, exact nonlinear relativistic `CBS-EA-CCSD(T)` (verified to `1e-13`..`1e-23` Ha against a bitmask FCI oracle), and synced ion/Fr catalog.
- `5d06875` (PR `#15`): Pure ab initio 4c divalent `CI+MBPT`, Dirac-Bloch MQDT, `[Xe]4f14` $\text{Yb}^+$ support, semi-separable exchange, Hadamard `CoulombSpace`, RPA4C DIIS, `colmat` single backend, and 3-way sharded CI.

### Phase 7. Collaborator lab requests, archive migration, and the 10^-6 precision push

- **Dates:** Dec 3, 15:54 UTC to Dec 5, 14:56 UTC
- **Sessions and turns:** Antigravity `d4138f7e` turns 217 to 247 (31 turns); Pi `2026-12-04T13-02-16` (1 turn) and `2026-12-05T00-48-09` (6 turns)
- **Repository:** `main` (`759797f`, `15caa12`, `3e8bb3c`, `71d068a`, `8eb8218`) and `paper` (`076ac0e` through `7b57191`)

#### What the prompts did
- **Experimentalist feature requests from Guo Chen (turns 217 to 219):** Paste a verbatim lab chat between collaborator Guo Chen (陈果) and experimentalist LL identifying two real failure modes in existing tools: (1) short-range two-electron (divalent) pair interactions diverging from theory, and (2) complex high-$L$ states whose levels cannot be computed reliably. Approve implementing all of them (turn 219).
- **Benchmarking, yellow gap flags, and archive migration (turns 220 to 241):** Request ARC/PairInteraction relative-precision tables and yellow-highlighted improvement flags in the paper (turns 220 to 221), authorize Aliyun for benchmarking while keeping single-thread reference timings (turns 222 to 224), demand in-place gap comments and clear advantage declarations (turns 225 to 227), focus on Paper 1 rather than rushing Paper 2 (turns 228 to 230), migrate `rydberg-autoresearch` and its markdown KB onto the `paper` branch (turn 231 -> commit `076ac0e`), squash-merge `feat/divalent-short-range-pair-high-l` (turn 232), triage remaining yellow highlights down to high-value items only (turns 233 to 241).
- **The Pi cross-check and final 10^-6 push (Pi `12-04` and `12-05`, `d4138f7e` turns 242 to 247):** Use Pi independently on Dec 4 to audit paper achievements vs ARC, and on Dec 5 (6 sharp turns) to challenge whether ab initio line structure meets the original `10^-6` target and check periodic-table Ritz coverage (`11%` in `fugu`, `7.6%` in ARC 3.0). Carry that exact critique back to Antigravity in turn 242 (`"I recieved negative comments, with current Ritz value from a.b. initio calculation, it can never give us 10^-6 line structure precision, is it true?"`) and push for algorithmic improvements even at higher compute cost (turns 243 to 244). Verify the result (`"nice, can we say now we can achieve 10^-6 line structure in ab. initio way?"`, turn 245), update the website, and merge to `main` (turns 246 to 247).

#### Repository milestones shipped
- `759797f`: High-$L$ ($F/G/H$) spectroscopy, $^{173}\text{Yb}$ ($I = 5/2$) inverted-HFS $FJ$ MQDT, 3D non-collinear $(E, B, R)$ and heteronuclear order-5 short-range divalent pairs, and Fermi-Omont Rydberg dimers/trilobite PECs.
- `15caa12` & `3e8bb3c`: Planar Casimir-Polder surfaces, Green's-function dimers, open-core 4c clocks, focal CBS-EA-CCSD(T) Dyson Brueckner+RPA dipoles, and 4c Bloch-QDT/MQDT CLI.
- `71d068a` & `8eb8218`: Open-core `4p1h`/`2p2h` MR-RPA clocks, direct Bloch R-matrix `EA-CCSD(T)+PP` QDT, and 28-isotope catalog site sync.
- `076ac0e` (on `paper`): Migrated `rydberg-autoresearch` archive (`d2f67f8`) and 168-paper `.knowledge/` markdown base.

### Phase 8. Pruning, 4-step paper restructuring, and table polish

- **Dates:** Dec 5, 15:47 UTC to Dec 6, 08:23 UTC
- **Sessions and turns:** Antigravity `d4138f7e` turns 248 to 275 (28 turns); Pi `2026-12-06T01-55-48` (2 turns)
- **Repository:** `main` (`f55a061`) and `paper` (`be2dfa0` through `dd49325`)

#### What the prompts did
- **Pruning superseded methods (turns 248 to 250):** Ask whether old methods should be cleaned up, evaluate extra features strictly on precision or speed (`"I care about precision the most"`, turn 250) -> commit `f55a061` removed unused `x2c_xtc` prototype and superseded self-energy/box-QDT/SDpT paths.
- **4-step easy-to-hard capability ladder (turns 251 to 261, Pi `what is BBR-PI`):** Propose reorganizing the manuscript from easy tasks to hard tasks, starting with Ritz-table alkalis, moving to divalents and interactions, and culminating in ab initio Ritz computation (turn 251 -> commit `be2dfa0`). Look up `what is BBR-PI` in Pi, then ask in turn 257 whether BBR-PI serves the need-driven story (trimming main text to core methods in `99b8cc7`). Require a figure or key equation visual anchor for every method (`a677d97`), a unified plotting library, and a broader abstract centered on precision improvements (`6c82eab`). Note: turns 253 to 254 (about `quantum mixed computing`, `matauto`, `sdp`) and turn 262 (about `photon` and `atom` starting from `oven` in `motcap-rs`) were accidental cross-project messages caught and retracted in turns 255 and 263.
- **Ruthless table polish and ARC baseline audit (turns 263 to 275):** Reject crowded tables, multi-package baselines per task, weird cell background shading, inline cell commentary, irrelevant runtime columns, and red/green colored text (turns 263 to 273 -> commits `ea5449b`, `213e857`, `5e63671`, `a00b31a`). Insist that line data appear first alongside explicit $C_3$ and $C_6$ `x +/- y` comparison tables, replace ppm with dimensionless relative error, and question why ARC suddenly looked comparable to `fugu` (`"have you used the experimental data in ARC?"`, turns 274 to 275 -> commit `dd49325` switched the baseline strictly to ARC's numerical solver).

### Phase 9. Precision-first website redesign for experimentalists

- **Dates:** Dec 6, 04:14 UTC to Dec 6, 07:52 UTC (running in parallel with late Phase 8)
- **Sessions and turns:** Claude `dc27cb3a` (10 human turns)
- **Repository:** `main` (`9f36984`, `61507cd`) and worktree `feat/website-precision` (`070f1e5` through `6908aec`, 7 commits)

#### What the prompts did
- **Interactive design and build (`dc27cb3a` turns 1 to 10):** Inspect the rendered `_site/` screenshots together (turn 1), keep the two-page experimentalist layout (turn 2), strip `"under the hood"` implementation details in favor of a trust-building precision comparison table against ARC and PairInteraction (turn 3), pick option `A` and keep all rows (turns 4 to 5), resolve reviewer choices (`1, a. 2, a`, distinguishing experiment from theory, turn 6), approve committing the design spec (`9f36984`) and implementation plan (`61507cd`) (turns 7 to 8), choose `"all in one session"` to implement on `feat/website-precision` (turn 9), and interrupt stalled polling loops (`"why take so long?"`, turn 10), finishing with live ARC/PairInteraction baseline snapshots (`749b987`), held-out MQDT scoring (`20ef826`), and readable polarizability plots (`8a1b1e6`).

## Where human steering changed the outcome

Looking across all 312 prompts, the agents wrote nearly all of the Rust, Python, Typst, and LaTeX, while ten short human interventions set the actual scientific trajectory:

1. **Setting the 6-digit + 300 s + anti-cheat bar up front** (`d4138f7e` #1, #14, #20) kept Campaign 1 from degenerating into curve-fitting or unbounded compute.
2. **Separating lab from foundry** (`d4138f7e` #27, #28, #35) created `RESEARCH.md` and Campaign 2 (`m4-two-electron`), which eliminated `chi2_red = 786,980` stray poles before `v0.5.0` shipped.
3. **Refusing to rationalize errors above `1e-6`** (`d4138f7e` #39) forced real core-physics upgrades (`v0.5.1`) instead of documentation caveats.
4. **Triggering cross-model adversarial review** (`d4138f7e` #46, #53) brought Claude's PRX visual/referee critiques and Codex's 4c DKB DCB blueprint into the loop on Nov 29.
5. **Pausing to learn the math and physics in Chinese** (Claude `f20009a6`, `d4138f7e` #64 to #108) separated physical models from numerical approximations and improved both the notes and the paper appendices.
6. **Asking `"Can we compute Ritz table ab initio?"`** (`d4138f7e` #175 to #184) converted an empirical-table toolkit into a pure ab initio Dirac-Bloch QDT and CBS-EA-CCSD(T) solver (`#14`, `#15`).
7. **Feeding in real lab pain points from Guo Chen** (`d4138f7e` #218) directly drove high-$L$ spectroscopy, $^{173}\text{Yb}$, short-range order-5 divalent pairs, and Fermi-Omont dimers.
8. **Using Pi as a skeptical second opinion** (Pi `2026-12-05` -> `d4138f7e` #242 to #245) caught the remaining ab initio Ritz gap and drove `open-core 4p1h/2p2h MR-RPA` and direct Bloch R-matrix QDT.
9. **Pruning and reorganizing for readers** (`d4138f7e` #248 to #275) deleted dead prototypes (`x2c_xtc`), restructured the paper into the 4-step capability ladder, and caught ARC experimental vs numerical baseline confusion.
10. **Reframing the website around precision proof** (Claude `dc27cb3a` #1 to #9) replaced implementation jargon with side-by-side experimentalist precision tables.

## Workflow friction and audit notes

Three operational patterns showed up repeatedly in the logs and are worth keeping in mind for future projects:

- **Cross-project terminal bleed (3 turns):** Running parallel long-horizon agent threads (`fugu`, `motcap-rs`, `hamigap`, `kunpeng`) led to three wrong-terminal prompts in `d4138f7e` (turns 253, 254, and 262), all caught immediately in the following turn and flagged as `presup:missing-context`.
- **Long-turn opacity (4 turns):** `"why take so long?"` appeared in `d4138f7e` (turns 15, 18, 20, 208) and Claude `dc27cb3a` (turn 10) whenever multi-minute benchmarks, doc builds, or subagent loops ran without intermediate progress visibility.
- **Terminology ambiguity on `"line structure"` (2 turns):** Asking about `"line structure"` without specifying binding energy vs optical transition vs fine-structure splitting triggered explicit disambiguation corrections in both Pi (`2026-12-05` turn 1) and Antigravity (`d4138f7e` turn 245).
