# Campaign 2 Goal: Milestone M4 Two-Electron Research Frontier (`fugu v0.5.0`)

## Scope

Two Lab-to-Foundry problems tracked in `GiggleLiu/fugu` Milestone 4:

1. **Issue #8 — Pole-safe cross-validated MQDT fitter:** Eliminate the blind-refit holdout blowup observed in Campaign 1 `attempt-027` (`chi2_red = 786,980`) via topologically pole-safe closed-channel parameterization, overlap/Levinson branch tracking, exact implicit Jacobians with SVD rank-deficiency diagnostics, and structural leave-block-out cross-validation.
2. **Issue #7 — Generic two-electron valence `CI+MBPT+RPA` clock magic wavelength solver:** Compute two-electron energies, `E1` transition dipoles, static polarizabilities, and `1S0 - 3P0` clock magic wavelengths across alkaline-earth and divalent atoms (`He`, `9Be`, `24Mg`, `40Ca`, `88Sr`, `138Ba`, `174Yb`) from first principles on the FE-DVR basis with zero species dipole lookup tables.

## Acceptance gates

### Track 4A (`#8` Pole-safe MQDT fitter)
- `mqdt_stray_poles_total == 0` across all dev and holdout splits.
- `mqdt_branch_swaps_total == 0` across all dev and holdout splits.
- `mqdt_sr88_oracle_ratio <= 1.15` on sparse `88Sr 1D2/3D2` folds (or strictly beats the full-data linear-`K` oracle `chi2_red`).
- `mqdt_yb174_p95 <= 1.0e-5` on sparse and extrapolated `174Yb 1D2/3D2` splits.
- `mqdt_synthetic_chi2_red <= 1.15` on synthetic noisy `K(E)` recovery with `0` stray poles.
- `mqdt_rank_deficient_refused == True` with explicit SVD condition number and effective rank diagnostic on ill-conditioned inputs.

### Track 4B (`#7` Two-electron `CI+MBPT+RPA`)
- `ci_he_energy_rel_err <= 1.0e-3` and `ci_he_alpha0_rel_err <= 1.0e-3` vs exact `He` (`-2.903724377 Ha`, `1.383192 a0^3`).
- `ci_magic_zero_shot_rel_err_max <= 5.0e-3` (`0.5%`) across dev (`24Mg`, `88Sr`) and sealed holdout (`40Ca`, `174Yb`) with zero empirical energies or dipole tables.
- `ci_magic_calibrated_abs_err_nm`: `<= 0.05 nm` on `88Sr` and `174Yb`, `<= 0.30 nm` on `24Mg`.
- `ci_static_alpha0_rel_err_max <= 0.03` across `24Mg`, `88Sr`, `9Be`, `40Ca`, `138Ba`, and `174Yb`.
- `ci_z_shift_control_pass == True` on synthetic non-integer nuclear charge `Z = 12.05`.

### Global guards
- Wall-clock runtime `<= 300 s` inside macOS `sandbox-exec`.
- Zero imports of `arc`, `pairinteraction`, `mqdtfit`, `rydcalc`, or `ampsci`.
- Zero species-name branching or hardcoded magic-wavelength / dipole lookup tables in the `CI+RPA` solver.
