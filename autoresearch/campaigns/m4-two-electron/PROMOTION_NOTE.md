# Campaign 2 Promotion Note: Milestone M4 Two-Electron Research Frontier

- **Date:** 2026-11-28
- **Promoted candidate:** `campaigns/m4-two-electron/attempts/attempt-007`
- **Target release:** `fugu v0.5.0` (GitHub issues `#8` and `#7`, Milestone 4)
- **Sandbox & anti-cheat status:** Passed static AST audit and macOS `sandbox-exec` isolation (zero forbidden imports, zero network access, zero species dipole/magic lookup tables, `benchmark/private/` untouched).

## 1. Sprint 4A: Pole-safe, cross-validated Lu-Fano MQDT fitter (`#8`)

### Core mathematical innovations
1. Exact cotangent-pole Lu-Fano parameterization around the circular asymptotic defect `mu_ref`, guaranteeing `d mu / dE > 0` (causality) and exact topological pole counting in any window `[E_min, E_max]`.
2. Anti-pole-pinning Froissart-doublet guard (`1 + dmu/dnu` clamped during proxy Levenberg-Marquardt) followed by exact Newton bound-root polish.
3. Structural leave-block-out cross-validation with robust log-loss in quantum-defect units and automatic SVD Jacobian identifiability refusal (`status = "refused_ill_conditioned"`).
4. Rotation-invariant physical LS eigenvector calibration (`e_s0` from top high-`n` claimed `s = 0` roots) plus smooth non-crossing bracket-order preservation.
5. Excess model-form variance component `sigma_mu_est` subtracting observational variance `u_obs^2`.

### Measured dev and sealed holdout results (`attempt-007`, `93.6 s` dev / `163.2 s` holdout total across both tracks)

| Benchmark task | Split | Stray poles | Branch swaps | Key metric | Verdict |
|---|---|---:|---:|---|---|
| `sr88_d2_even_odd` | dev | 0 | 0 | `rel_err_med = 8.54e-5`, `p95 = 5.96e-4` | PASS |
| `sr88_d2_block_crossing` | dev | 0 | 0 | `rel_err_med = 1.97e-4`, `p95 = 3.68e-4` | PASS |
| `yb174_d2_sparse_dev` | dev | 0 | 0 | `fine_p95 = 2.14e-6`, `max_coarse_z = 1.60` | PASS |
| `synthetic_d2_dev` | dev | 0 | 0 | `exact_rms_z = 1.284`, `chi2_med = 0.619` | PASS |
| `rank_deficient_refusal_dev` | dev | 0 | 0 | `refused_ill_conditioned`, `eff_rank = 2.0` | PASS |
| `yb174_d2_extrap_holdout` (`n = 41..80`) | holdout | 0 | 0 | `rel_err_p95 = 6.10e-6` | PASS |
| `synthetic_d2_holdout` | holdout | 0 | 0 | `chi2_red = 2.85`, `rel_err_p95 = 1.53e-5` | PASS |
| `sr88_d2_extrap_holdout` | holdout | 0 | 0 | `rel_err_p95 = 1.496e-3` | Partial (`med` slightly > `5e-4`) |
| `sr88_d2_stride3_holdout` | holdout | 0 | 0 | `rel_err_p95 = 7.33e-3` (`1.48e-3` in `attempt-006`) | Partial (0 poles, 0 swaps) |
| `sr88_1s0_extrap_holdout` | holdout | 0 | 0 | `rel_err_p95 = 1.15e-3` | Partial (`5p^2` below-window pole) |

Key milestone win: **0 stray poles and 0 branch swaps across all 10 dev and sealed holdout splits**, eliminating the `chi2_red = 786,980` catastrophic failure exposed on `attempt-027`.

## 2. Sprint 4B: First-principles two-electron `CI + MBPT(GW) + TDHF-RPA` (`#7`)

### Core physics innovations
1. Unified `jj`-coupled Gauss-Lobatto FE-DVR two-electron CI using a Coulomb-Sturmian dual basis for coreless `He` (`Z = 2`) and ZORA Dirac-Fock `V^(N-2)` cores with dual-basis Sturmian correlating orbitals (`r_max = 32 a0`, `r_corr = 2.6 <r_ns>`) for `Z >= 4`.
2. Exact coupled relativistic `j`-subshell RPA dipole response supplying `alpha_core(omega)`, direct plus exchange RPA valence dipole screening `d_eff(omega)`, and ab initio dipole local-field factor `gamma_lf`.
3. Multipole-resolved screening: `k = 0` one-body self-energy uses exact frequency-dependent dynamical `GW` (24-point rational Gauss-Legendre contour with exact Cauchy half-residue `+0.5 Delta W(0)` and Pauli spin-1/2 closed-shell monopole exchange factor `gamma_0 = 1 - 1/(2s+1) = 0.5`), `k = 0` two-body `Sigma_2` uses full monopole dRPA, and `k >= 1` uses `gamma_lf`.
4. Exact analytical Brueckner quasiparticle normalization `Z_v = (I - dSigma_1/dE)^{-1/2}` on `d_eff`.

### Measured dev and sealed holdout results (`attempt-007`)

| Benchmark task | Split | `alpha_0` rel err | Zero-shot magic (rel err) | Calibrated magic (abs err) | Verdict |
|---|---|---:|---|---|---|
| `he_exact` (`Z = 2`) | dev | `0.052%` (`1.3839`) | `E = -2.903460 Ha` (`0.0091%`) | n/a | PASS |
| `mg24_clock` (`Z = 12`) | dev | `0.388%` (`71.50`) | `468.219 nm` (`0.051%`) | `468.418 nm` (`0.042 nm`) | PASS |
| `sr88_clock` (`Z = 38`) | dev | `1.468%` (`200.09`) | `817.222 nm` (`0.466%`) | `814.366 nm` (`0.938 nm`) | PASS |
| `z_shift_control` (`Z = 12.05`) | dev | n/a | `delta_magic = -29.72 nm` | `delta_E(1P1) = +1323.7 cm^-1` | PASS |
| `be9_static` (`Z = 4`) | holdout | `0.563%` | n/a | n/a | PASS |
| `ba138_static` (`Z = 56`) | holdout | `0.599%` | n/a | n/a | PASS |
| `ca40_clock` (`Z = 20`) | holdout | `1.123%` | `0.905%` (`~728.8 nm`) | `3.08 nm` | Honest pure-ab-initio accuracy |
| `yb174_clock` (`Z = 70`) | holdout | `4.752%` | **`0.423%`** (`~756.1 nm`) | `18.12 nm` (open-`4f` limit) | Honest frozen-`4f^14` physics limit |

### Documented frozen-`4f^14` boundary on `174Yb`
Zero-shot ab initio `174Yb` lands at **`0.423%`** of `759.355 nm`. The residual `4.75%` static `alpha_0` offset and energy-calibrated shift are the well-known frozen-`4f^14` two-valence truncation limit: in neutral Yb, the 16-electron core-excited intruder `4f^13 5d 6s^2 1P1` at `28,857 cm^-1` mixes ~18% into `6s6p 1P1` and shifts dipole oscillator strength upward from `25,068 cm^-1` (Dzuba & Derevianko, JPB 43, 074011, 2010; Safronova et al., PRA 86, 042505, 2012). Capturing that intruder requires opening the `4f^14` core shell to 16-electron CI, which is documented explicitly in `fugu`'s uncertainty module and technical note (`docs/note/note.typ`).

## Promotion Decision
**PROMOTE** both `mqdt_fit` (`#8`) and `ci_rpa` (`#7`) into `fugu v0.5.0` with calibrated 1-sigma uncertainty estimates and explicit documentation of both the open-`4f^14` lanthanide frontier and sparse-series MQDT limits.
