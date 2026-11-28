# Research and Release Protocol

This document defines how `fugu` balances two competing goals: shipping reliable, clean, fast releases for neutral-atom experimentalists while running disciplined, high-ambition autoresearch campaigns on hard open atomic-structure problems.

## Core architecture: Lab to Foundry

Keep two repositories with distinct responsibilities rather than mixing high-churn research exploration and sealed holdouts into the release codebase:

| Role | Repository | Purpose | What lives there |
|---|---|---|---|
| **Research Lab** | `rydberg-autoresearch` | Open algorithmic discovery, sealed-holdout scoring, baseline head-to-head benchmarking | `.worktrees/attempt-NNN`, locked Python/C++ baselines (`ARC`, `PairInteraction v2`, `mqdtfit`, `rydcalc`, `ampsci`), `research/benchmark/private/` sealed holdouts, sandboxed 300 s validator |
| **Production Foundry** | `fugu` | Clean pure-Rust library, CLI, provenance-backed catalog, public regression tests, Typst manuals, and GitHub Pages releases | `crates/fugu`, `crates/fugu-cli`, `atoms/`, `benchmarks/roadmap.json`, `docs/`, `pages/` |

### Why not merge autoresearch into `fugu`?

1. **Sealed holdouts must stay physically separate from public releases.** Keeping `research/benchmark/private/` outside `fugu` prevents coding agents, contributors, or future open-source releases from accidentally reading or fitting against sealed 2024 to 2026 spectroscopy.
2. **Baseline toolkits are forbidden dependencies in `fugu`.** `rydberg-autoresearch` builds and runs `ARC`, `PairInteraction v2`, `rydcalc`, `mqdtfit`, and `ampsci` as scoring baselines. `fugu` ships a self-contained zero-dependency Rust binary that must never import or link against those toolkits.
3. **Clean release velocity.** Running 20 to 40 speculative research attempts per milestone creates noisy branches and prototype Python scripts that should never block or clutter `fugu` release builds and CI.

## Two development tracks

Every roadmap milestone is explicitly routed to one of two tracks depending on algorithmic risk:

- **Foundry track (`fugu` directly):** Well-posed physics and engineering features where the equations and numerical methods are settled. Implement directly on a feature branch in `fugu`, verified against `benchmarks/roadmap.json` and `make check`.
- **Lab-to-Foundry track (`rydberg-autoresearch` first, then `fugu`):** Open algorithmic research frontiers where the winning approximation, basis, or regularizer is not yet known. Prototype and validate under sealed holdouts in `rydberg-autoresearch` inside the 300 s compute budget, then port only verified winners to pure Rust in `fugu`.

## Milestone roadmap by priority

| Priority | Milestone | Release | Track | Issues | Status | Strong acceptance goal |
|---|---|---|---|---|---|---|
| 1 | `M1: Alkali lab completeness` | `v0.2` | Foundry | `#2`, `#3`, `#4` | **Shipped (`v0.2.0`)** | Reproduce Ravets 2014 `59D3/2` Forster field `32 +/- 4 mV/cm` (`29.38 mV/cm`), `87Rb + 133Cs` interspecies `C6` within `0.3%`, exact hydrogenic `E2` `< 1e-6`, `87Rb 5S-4D5/2` E2 within `0.5%`, and exact finite-waist Gaussian/bottle ponderomotive averaging. |
| 2 | `M2: Divalent parity & hyperfine MQDT` | `v0.3` | Hybrid | `#5`, `#6` | **Shipped (`v0.3.0`)** | Full divalent workflow parity (`88Sr 61 3S1` 300 K lifetime `97.82 us` vs `96.5 us`, `16 1D2 g_J = 1.0481`, `174Yb 30 1D2 g_J = 1.0235`, channel-weighted dipoles within `1.2%`, non-perturbative `V(R)` curves) plus exact `LS -> jj -> FJ` hyperfine MQDT (`171Yb C6 = +34.75` vs `34.0 +/- 3.0 GHz um^6`, Forster `2.46` vs `3.0 +/- 2.0 MHz`, `1.6 MHz` median error, and `87Sr I = 9/2` `5sns` mixing). |
| 3 | `M3: Expanded isotope & trapped-ion catalog` | `v0.4` | Foundry | `#1` | **Shipped (`v0.4.0`)** | Expanded catalog to 27 built-in species (`1H`, `40K`, `84Sr`, `86Sr`, `172Yb`, `24Mg`, `40Ca`, `138Ba`, and `Z_net = 2` trapped ions `9Be+`, `24Mg+`, `40Ca+`, `88Sr+`, `138Ba+`, `171Yb+`); exact `1H alpha_0 = 4.5000000000`, `He+` Seaton `2.77e-12`, `40Ca+` `75.52 vs 76.1 a0^3`, `88Sr+` `90.26 vs 91.3 a0^3` with `Sr2+ RPA = 5.813`, and `--ab-initio-z` with ab initio dipole+quadrupole RPA. |
| 4 | `M4: Two-electron research frontier` | `v0.5` | Lab -> Foundry | `#8`, `#7` | **Shipped (`v0.5.0`)** | Promoted from `rydberg-autoresearch` Campaign 2 `attempt-007`: `0` stray poles and `0` branch swaps across all 10 dev and sealed holdout MQDT splits (`2.14e-6` dev / `6.10e-6` holdout on `174Yb`, `8.54e-5` med on `88Sr`, automatic SVD refusal); first-principles two-electron `CI+MBPT(GW)+TDHF-RPA` hits `9.1e-5` `E0` and `5.2e-4` `alpha_0` on `4He`, `0.56%` on `9Be`, `0.60%` on `138Ba`, and zero-shot clock magic wavelengths at `0.051%` (`24Mg`), `0.466%` (`88Sr`), `0.423%` (`174Yb`), and `0.905%` (`40Ca`), with the frozen-`4f14` `4f^13 5d 6s^2` intruder boundary in `174Yb` documented explicitly. |

## Program-level strong acceptance gate (`v0.5`)

Machine-checked definitions live in [`benchmarks/roadmap.json`](benchmarks/roadmap.json) and are schema-verified in [`crates/fugu/tests/roadmap_targets.rs`](crates/fugu/tests/roadmap_targets.rs). Across all milestones, `fugu` must uphold five non-negotiable standards:

1. **Exact numerical foundations:** `<= 1e-10` relative error on analytic hydrogenic `E1`, `E2`, static polarizability, Seaton `n = 150`, and finite-waist ponderomotive limits; `<= 1e-11` commutator gauge and TRK residuals.
2. **Held-out spectral accuracy:** `<= 1e-5` 95th-percentile binding-energy error across alkali high-`n` extrapolation and unseen high-`l` `F`/`G` series; `<= 5 MHz` median error on `171Yb` and `87Sr` hyperfine-mixed MQDT series; `0` stray poles and `0` branch swaps on sparse divalent cross-validation.
3. **Interaction and response accuracy:** Reduced `chi2_red <= 1.5` on experimental polarizabilities, tune-out and magic wavelengths, lifetimes, `C3`, `C6`, and Forster tuning fields; `<= 0.5%` zero-shot ab initio accuracy for `CI+RPA` divalent clock magic wavelengths across `Mg`, `Ca`, `Sr`, and `Yb`.
4. **Anti-cheat negative controls:** Every new solver passes perturbed nuclear-mass and Rydberg-constant response probes, zero-field / infinite-waist / zero-HFS analytic reduction checks, and carries zero runtime imports of `ARC`, `PairInteraction`, `mqdtfit`, `rydcalc`, or `ampsci`.
5. **Compute and UX budget:** Autoresearch training plus evaluation completes inside `<= 300 s` on local CPU; cached `fugu` CLI queries finish in `< 1 s` and report calibrated 1-sigma `+/-` error bars and regime caveats.

## The 5-step Promotion Gate from Lab to Foundry

Before any algorithm discovered in `rydberg-autoresearch` merges into `fugu`, it must pass all five checks:

1. **Sealed-holdout pass:** Passes the milestone's sealed holdout and `synthetic_shift_pass` negative controls in `rydberg-autoresearch` inside the `300 s` CPU budget.
2. **Baseline parity or win:** Matches or outperforms `PairInteraction v2`, `rydcalc`, `mqdtfit`, or `ampsci` on the identical data split and compute budget, documented in a short promotion note.
3. **Clean Rust port:** Implemented idiomatically in `crates/fugu` with zero forbidden dependencies, matching the winning prototype's reference outputs to `< 1e-6` (or the exact operator tolerance).
4. **Executable conformance & honest error bars:** Un-ignores and passes the corresponding targets in `benchmarks/roadmap.json` and `crates/fugu/tests/benchmarks.rs`, adds live checks to `fugu verify --all`, and calibrates `crates/fugu/src/uncertainty.rs` from measured dev and holdout residuals.
5. **Documentation sync:** Updates `docs/manual.typ`, `docs/tutorial.typ`, and moves the corresponding badge in `docs/note/note.typ` from `OPEN GAP` to `PARTLY CHECKED` or `CHECKED`.

## Practical operating rhythm

To keep both releases and research moving without stalling either side:

- **Never block a Foundry release on a Lab frontier.** Ship `v0.2` (`M1`), `v0.3` (`M2`), and `v0.4` (`M3`) on clean minor tags as soon as their issues and `benchmarks/roadmap.json` gates turn green.
- **Time-box Lab campaigns to 10-attempt cycles.** Launch a dedicated autoresearch cycle in `rydberg-autoresearch` for each `M4` frontier (`#8` pole-safe/beyond-linear-`K` MQDT, `#7` two-electron `CI+RPA`, or alkali `SR+N`). At the end of each cycle, record an explicit **Promote**, **Iterate**, or **Park** decision on the corresponding `fugu` GitHub issue.
- **Promote immediately when a Lab breakthrough lands.** A promoted algorithm ships in the next minor release regardless of where the Foundry track currently sits, keeping `fugu` continuously ahead on physics without sacrificing CLI stability.
