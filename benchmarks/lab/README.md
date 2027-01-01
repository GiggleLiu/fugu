# Laboratory dynamics benchmark

The [scorecard](SUMMARY.md) tracks 31 experiments and numerical controls at
300 reference times. It has two purposes. The Sr curves measure how well fitted
rates transfer to a neighboring trap depth. Independent calculations test
whether the simulator propagates the specified model correctly.

## Run from the repository root

```sh
make score-lab-plan
make score-lab
make score-lab SUITE=sr88
make check-lab
```

Use `SUITE=sr87`, `sr88`, `ramp` or `noise` with either scoring target.
The plan lists every selected case without building Fugu. The live scorer
builds the release CLI or uses an explicit `LAB_FUGU=path/to/fugu`.
It runs one fresh `fugu lab --problem ... --json` command per case. There
is no result cache. A working Fugu binary and the Python standard library
suffice for offline scoring.

A full run writes `target/lab/full/{scores.json,SUMMARY.md}`. A filtered run
writes to the corresponding suite directory. Neither overwrites the frozen
[scores](scores.json). The data fingerprint must match the baseline before
scoring. `make check` includes the quick offline tests in `make check-lab`.
The live simulations are part of the opt-in `make validate-physics`.

| Suite | Cases | Times | Reference |
| --- | ---: | ---: | --- |
| sr87 | 10 | 98 | Held-out ⁸⁷Sr ground and excited signals |
| sr88 | 10 | 92 | Held-out ⁸⁸Sr ground and excited signals |
| ramp | 8 | 88 | Independent four-state master equation |
| noise | 3 | 22 | Analytic echo and two Gaussian coherence envelopes |

## What a change means

**Measured curves.** [sr.json](sr.json) stores both original channels, reported
errors, the time grid in seconds, the archive member and suffix, and the
recorded depth in recoil energies. The suffix identifies an array in the
archive. We make no density assignment. Each isotope has seven available
depths. For each suffix we withhold both signals and the control at one
interior depth, then fit only the two adjacent settings. A ground-prepared
control fixes the ground loss rate at each training depth. The excited-prepared
signals supply a shared gain and three rates for ground return, excited loss
and mean-field pair loss. The four rates in s⁻¹ are interpolated linearly in
depth and frozen. Routine scoring never refits them.

For each held-out pair divide both measured signals by the first measured
excited signal. Apply the same rule to the simulated populations using their
own first excited value. Omit the first time and average the absolute errors
over the remaining times for each channel. JSON stores fractions. The table
reports percentage points. Any individual channel MAE that grows by more
than 10⁻⁸ in fractional units relative to its frozen value fails the run.
This margin allows for numerical roundoff and solver error. Improvements in
one channel cannot compensate for regressions in another.

This is a test of normalized curve shapes within one experiment. Several
folds share calibration data. Detector gain, absolute atom number, thermal
averaging of trap depth and shot covariance remain unresolved. The supplied
errors are fit weights at calibration depths. The table makes no claim of
three-sigma agreement or intrinsic-lifetime accuracy.

**Deterministic propagation.** For the same Sr inputs, `reference_ground`
and `reference_excited` are model outputs computed independently by analytic
decay and numerical quadrature. The [synthetic controls](controls.json)
include eight simultaneous ramps of electric field, magnetic field, probe
power, phase, detuning and trap depth. The reference uses a dense four-state
Lindblad equation with SciPy DOP853 in the common rotating frame. The echo
replays two frequency classes whose phases cancel and refocus. For these
checks a single absolute error above 10⁻⁸ fails, including the magnitude of
the complex coherence error on ramps. Sample counts, times, total probability
and recapture are checked independently.

**Sampled noise.** Both Gaussian cases use 4,096 seeded histories and a short
resonant π/2 pulse. For each dark time, the accumulated phase variance is
`V = (2πσ)² wᵀ R w`. The weights are the elapsed times in each noise bin
after preparation. The static case has unit correlations. The correlated
case has `Rᵢⱼ = exp(−|i−j| Δt/τ)`. The expected signed quadrature
`−2 Im ⟨ρₑg⟩` is `exp(−V/2)`. Its standard error for N independent histories
is `(1−exp(−V))/√(2N)`. The guard is five standard errors plus a finite
preparation allowance of `2πσ t_pulse`. This checks a stochastic prediction
without requiring one particular random sequence. The errors at different
times are correlated.

## Provenance and regeneration

The experimental source is Jonathan Dolde, Dhruva Ganapathy, Shimon Kolkowitz
and Xin Zheng, [Zenodo v1](https://doi.org/10.5281/zenodo.16621155),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See the
[associated paper](https://doi.org/10.1103/f6pt-flnt). Changes include
selecting the interior depths, relabeling fields, fitting neighboring curves,
adding calculated references and computing residuals. The original signals
and errors are preserved. The archive checksum is verified before fitting.

Only regenerating the fixtures needs NumPy and SciPy. The original freeze
used NumPy 2.0.2 and SciPy 1.13.1. The generators reuse the independent
[study calculations](../../articles/2027-01-01-sr-dynamics-review/README.md).
They do not call Fugu.

```sh
curl --fail --location 'https://zenodo.org/records/16621155/files/standard_readout.zip?download=1' --output target/standard_readout.zip
python3 -B benchmarks/lab/freeze_sr.py target/standard_readout.zip
python3 -B benchmarks/lab/freeze_controls.py
```

For an intentional dataset or model revision, review changes to every case
and its source first. Build the release CLI, then generate a separate full
candidate with the command below. It still enforces the independent physics
checks. Compare both files against the committed snapshot and document any
changed predictions before replacing the reviewed scores and summary together.

```sh
python3 benchmarks/lab/score.py --record --out target/lab-candidate
git diff --no-index benchmarks/lab/SUMMARY.md target/lab-candidate/full/SUMMARY.md
```
