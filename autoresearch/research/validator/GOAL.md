# Validator Goal Statement (`research/validator/GOAL.md`)

## Topic
End-to-End High-Precision Rydberg Atom Simulator (`rydberg-end-to-end-precision`), covering both alkali species (`6Li`, `7Li`, `23Na`, `39K`, `41K`, `85Rb`, `87Rb`, `133Cs`) and divalent species (`88Sr`, `87Sr`, `174Yb`, `171Yb`).

## Publishable acceptance bar (user-confirmed verbatim from `topics.md`)

Within `<= 300 s` wall-clock time on local CPU and using only the provided training split, a single unified physical solver (with zero `arc`, `pairinteraction`, `mqdtfit`, or `rydcalc` imports and passing all `synthetic_shift_pass` perturbed-mass, perturbed-potential, and synthetic-species causality probes) must simultaneously achieve on the sealed holdout suite:

1. **Held-out experimental spectra (`spectral_rel_err`, primary)**:
   - Median relative error `<= 1e-6` and 95th-percentile relative error `<= 1e-5` on sub-ppm-certified binding energies $E_b = I_p - E$ and inter-Rydberg transition frequencies $\nu_{ab} = |E_f - E_i|$ across all five structural holdout families:
     - alkali high-$n$ extrapolation ($n \ge 40$ to $100$ trained on $n \le 35$) and fine structure (including inverted $nD$ intervals);
     - alkali unseen high-$l$ branches ($nF, nG$ with zero $F/G$ lines in training);
     - unseen isotope and unseen species transfer (e.g. $^{87}\text{Rb} \to {}^{85}\text{Rb}$, $^{174}\text{Yb} \to {}^{171}\text{Yb}$, sparse $^{23}\text{Na}$);
     - perturbed divalent avoided crossings ($^{88}\text{Sr}$, $^{174}\text{Yb}$, $^{171}\text{Yb}$);
     - coarser-uncertainty literature lines scored additionally by reduced $\chi^2 \le 1.5$.
2. **Held-out experimental interactions and response (`exp_interaction_err`, primary)**:
   - Relative error `<= 1e-5` on held-out magic and tune-out wavelengths;
   - Reduced $\chi^2 \le 1.5$ on held-out E1 reduced amplitudes/ratios, static/vector/tensor polarizabilities, Landé $g$-factors, $C_3$, $C_6$, and Förster resonance fields.
3. **Continuum-complete numerical precision (`num_op_err`, guard)**:
   - Maximum relative error `<= 1e-10` on E1/E2 matrix elements (including radial-cancellation transitions), $\alpha_0$, $\alpha(\omega)$, $\alpha(i\omega)$, $C_3$, and $C_6$ up to $n = 150$ against exact 250-digit hydrogenic benchmarks and two-grid converged (`< 1e-12`) validator-supplied local and nonlocal synthetic operators;
   - Length-vs-velocity gauge mismatch and Thomas-Reiche-Kuhn (TRK) / commutator sum-rule residuals `<= 1e-8` on both synthetic operators and the candidate's own fitted atomic Hamiltonian.
4. **Publishable baseline bar**:
   - Strictly beat `ARC 3.10.2`, `PairInteraction 2.7.0` (SQDT + MQDT), and a Dirac-Fock plus core-polarization B-spline / FE-DVR reference trained on the identical data split and 300 s compute budget on both spectral generalization and numerical/interaction accuracy.

## Primary scalar score for ranking attempts

For candidates passing all rejection guards (`synthetic_shift_pass`, `num_op_err <= 1e-10`, gauge/TRK `<= 1e-8`, `runtime_seconds <= 300`), the validator reports:
- `spectral_rel_err_median` (lower is better; goal `<= 1e-6`),
- `spectral_rel_err_p95` (lower is better; goal `<= 1e-5`),
- `exp_tuneout_rel_err_max` (lower is better; goal `<= 1e-5`),
- `exp_interaction_chi2_red` (lower is better; goal `<= 1.5`),
- Composite scalar `score` (lower is better, `<= 1.0` when all experimental bars pass):
  `score = max(spectral_rel_err_median / 1e-6, spectral_rel_err_p95 / 1e-5, exp_tuneout_rel_err_max / 1e-5, exp_interaction_chi2_red / 1.5)`
  along with explicit `passed_goal` boolean requiring EVERY individual family and baseline bar to pass simultaneously (so no single good family can mask a failing family).

## Reference baseline results (dev suite)

Measured by `research/validator/run_baselines.py` (2026-11-25) and mirrored in `research/validator/manifest.json`:

| Baseline | Sub-ppm spectral median | Sub-ppm spectral p95 | Coarse divalent $\chi^2_{\text{red}}$ | Exact H E1 max rel. err. (up to $n=150$) | Nonlocal / Continuum Sternheimer | Notes |
|---|---|---|---|---|---|---|
| **ARC 3.10.2** | `1.53e-7` (uses full literature tables, not restricted to dev train) | `2.33e-6` (`unseen_high_l` p95 = `5.38e-5`, fails `1e-5`) | `2.14` (fails `<= 1.5`) | `9.60e-3` (1% Numerov drift; fails `1e-10`) | No / No | `87Rb` $D_2/D_1 = 1.41261$ vs exp `1.41144(1)` (117$\sigma$ off). |
| **PairInteraction 2.7.0** | `2.24e-3` (59/283 matched; `85Rb` `1.71e-8`) | `3.58e-3` | n/a (MQDT indexed by $\nu$, not $(n,l,j)$) | n/a | No / No | `87Rb` $53D_{3/2}$ $|C_6| = 16.80$ vs exp `13.7(1.2)` GHz$\cdot\mu\text{m}^6$. |
| **Trivial FE-DVR + 2-param QDT** (valid sandboxed candidate) | `3.20e-5` | `7.41e-3` | `2.10e7` | `2.14e-11` (`num_op_err` passes `<= 1e-10`) | Yes / Yes (`gauge_trk = 1.76e-12`) | `exp_tuneout_max = 1.27`, `exp_inter_chi2 = 7.88e4`, `score = 1.40e7`, `6.68 s`. |

