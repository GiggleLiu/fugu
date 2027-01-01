# Clock dynamics in the laboratory

Use `fugu lab` to predict what a state-selective measurement sees after a sequence
of pulses and holds. A decaying excited-state signal can mean return to ground,
transfer to another trapped level, or actual loss. The simulator reports each
separately, along with the phase and amplitude of the optical coherence.

## First run

From the repository root, build an executable and run an experiment file.

```sh
cargo build -p fugu-cli
examples=crates/fugu-cli/tests/data/lab
target/debug/fugu lab --problem "$examples/sr88_noisy_ramsey.json"
target/debug/fugu lab --problem "$examples/echo.json" --json
```

| Input | Question it answers |
| --- | --- |
| [⁸⁷Sr hold](../crates/fugu-cli/tests/data/lab/sr87_hold.json) | How much ³P₀ population returns in 100 s with only the intrinsic rate inferred by [Dolde et al.](https://doi.org/10.1103/f6pt-flnt)? |
| [⁸⁸Sr hold](../crates/fugu-cli/tests/data/lab/sr88_hold.json) | How do return, shelving and escape compete in the 15-recoil tweezer budget of [Young et al.](https://doi.org/10.1038/s41586-020-3009-y)? |
| [⁸⁸Sr Ramsey](../crates/fugu-cli/tests/data/lab/sr88_ramsey.json) | How do a static electric field and a magnetic step change the result of a pair of magnetically induced pulses? The sequence is synthetic and uses [weak-field coefficients](https://doi.org/10.1103/PhysRevA.98.053443). |
| [Noisy ⁸⁸Sr Ramsey](../crates/fugu-cli/tests/data/lab/sr88_noisy_ramsey.json) | How much contrast survives when the same pulse sequence includes tweezer loss and correlated detuning noise? This is a synthetic sensitivity study combining the previous two inputs. |
| [Echo](../crates/fugu-cli/tests/data/lab/echo.json) | Can two detuning histories erase the ensemble coherence and then refocus without losing atoms? |

The holds use different experimental assumptions. For an isotope comparison,
supply the same trap and readout calibration and vary only the independently
measured isotope-dependent inputs. Each file records its sources and omissions.

Rust callers can deserialize the same experiment with `serde_json` and call
`fugu::pulse::lab::simulate` directly.

```rust
use fugu::pulse::lab::{simulate, LabProblem, LabResult};

fn predict(input: &str) -> anyhow::Result<LabResult> {
    let problem: LabProblem = serde_json::from_str(input)?;
    simulate(&problem)
}
```

## Separate loss from dephasing

Compare the noisy ⁸⁸Sr example with a copy that omits only the top-level
`noise` object. Both runs retain the same field step and population loss rates.
This command runs the comparison using only the Python standard library.

```sh
python3 - <<'PYTHON'
import json, pathlib, subprocess, tempfile
problem = json.loads(pathlib.Path("crates/fugu-cli/tests/data/lab/sr88_noisy_ramsey.json").read_text())
with tempfile.TemporaryDirectory() as directory:
    path = pathlib.Path(directory) / "ramsey.json"
    for label in ("with noise", "without noise"):
        path.write_text(json.dumps(problem))
        data = subprocess.check_output(["target/debug/fugu", "lab", "--problem", path, "--json"])
        samples = json.loads(data)["samples"]
        print(label, samples[-2]["ramsey_amplitude"], samples[-1]["recapture"])
        problem.pop("noise", None)
PYTHON
```

At the supplied seed with 256 histories, the pre-analysis amplitude falls
from 0.980 to 0.915 while the final recapture stays at 0.987 to three decimals.
This illustrates how a noisy phase can reduce the observed fringe even when
the trapped fraction barely changes. The fluctuation spectrum is illustrative.

## Experiment file

Specify a descriptive `system`, a `calibration` string documenting the input
sources or assumptions, and one or more consecutive `segments`. The label never
selects an isotope-specific preset. The initial state is an incoherent mixture
in the order **ground, excited, trapped dark, lost**. It defaults to all ground.
Here is a synthetic excited-state hold with a destructive ground measurement
between two windows.

```json
{
  "system": "Resolved clock pair",
  "calibration": "Synthetic return and escape example",
  "initial": [0, 1, 0, 0],
  "rates_s_inv": {"return_to_ground": 0.01, "excited_loss": 0.005},
  "segments": [
    {"duration_s": 10, "clear_ground": true},
    {"duration_s": 20, "intervals": 4}
  ]
}
```

Each segment specifies a positive `duration_s` and optionally `intervals`
(equal output intervals, default 1). The output includes time zero. Internal
steps adapt independently and split at envelope knots and noise changes.
`clear_ground` transfers the true ground population to lost and clears the
coherence **after** the segment's last sample. Its effect appears in subsequent
samples. Leave it off when each delay uses a freshly prepared ensemble.

## Pulse and field conventions

Time is in seconds, frequencies in ordinary Hz, phases in radians and rates in
s⁻¹. Omitted control, response and rate coefficients are zero. Each segment
starts with a complete `controls` record. Giving `end_controls` interpolates
linearly to that complete record, including any zero defaults. Repeat fields
that should stay constant. The optional `envelope` accepts `{"kind":"square"}`
(default), `sin2`, `blackman`, `gaussian` with optional `sigma_frac` (default
1/6), or `{"kind":"piecewise","points":[[0,0],[0.5,1],[1,0]]}`. Knot times
are fractions of the segment.

| Control | Interpretation and corresponding top-level `response` coefficients |
| --- | --- |
| `detuning_hz`, `phase_rad` | Laser minus field-free resonance, and additional drive phase. Include known Doppler or thermal offsets in the detuning. Use unwrapped phases for ramps. |
| `electric_v_m` | Three Cartesian components in V/m. For excited minus ground static polarizability `delta_alpha_si` in C m²/V, the transition shift is −Δα E²/(2h). |
| `magnetic_t` | Three components in T. `linear_zeeman_hz_per_t` multiplies Bz and `quadratic_zeeman_hz_per_t2` multiplies B². `magnetic_return_s_inv_per_t2` adds a B²-dependent rate of return. |
| `trap_depth_er` | Effective depth in recoil energies. Multiply by `trap_shift_hz_per_er`, `return_s_inv_per_er` and `shelving_s_inv_per_er` to add the residual shift and two transfer rates. |
| `rabi_hz` | Signed Rabi frequency for a directly calibrated pulse. One resonant square π pulse has duration 1/(2 abs(rabi_hz)). |
| `probe_mw_cm2` | Intensity I in mW/cm². The probe shift is `probe_shift_hz_per_mw_cm2` times I. For a probe-derived drive, the Rabi frequency is √I times the sum of `rabi_hz_per_sqrt_mw_cm2` and `magnetic_rabi_hz_per_t_sqrt_mw_cm2` times B projected onto `probe_polarization` (real unit vector, default +z). |

The envelope multiplies the Rabi amplitude and its square multiplies the
probe shift. Use only one source of Rabi frequency per segment. In the
rotating frame the excited diagonal of H/h is minus the effective detuning
(laser detuning minus the summed shifts), and the excited–ground entry is
`rabi_hz × exp(−i phase_rad) / 2` with the effective amplitude. Avoid counting
the same chirp through both phase and detuning.

## Population transfer and noise

Set `rates_s_inv` globally or replace that whole record for one segment.
Field and trap contributions add to these baselines. Each physical process
should enter only once.

- `return_to_ground` feeds the ground level from the excited level.
  `shelving` feeds a trapped, optically inactive level from the excited level.
- `ground_loss`, `excited_loss` and `dark_loss` send the corresponding population
  irreversibly to lost. In the separate `fugu pulse` interface, the
  `--gamma-decay` override denotes leakage in µs⁻¹.
- `dephasing` damps the coherence directly. Population departures contribute
  half the sum of the ground and excited departure rates in addition.
- `two_body` adds mean-field loss −b Pₑ² per second and coherence damping
  b Pₑ/2. Its coefficient absorbs the initial density for normalized populations.
  Leave it zero for single occupancy.

Omitting `noise` runs one deterministic history. For shot-to-shot static
Gaussian detuning use a top-level entry like the following.

```json
{"noise":{"kind":"gaussian","seed":42,"histories":256,"sigma_hz":0.1}}
```

Add `step_s` for fresh offsets on a fixed physical grid. A positive
`correlation_s` gives stationary Gaussian samples with adjacent correlation
exp(−step_s/correlation_s), held constant between updates. A zero correlation
time gives independent samples. Check convergence by increasing the number of
histories and reducing the step when approximating a continuous process.

For measured noise, use `{"kind":"replay","histories":[...]}` as in the echo
file. Each equally weighted history starts at `time_s: 0`, then supplies
strictly increasing times before the end of the schedule. Each record gives
simultaneous additive offsets in `detuning_hz`, `phase_rad`, `electric_v_m`
and `magnetic_t`. The optical field is multiplied by 1 + `amplitude_fraction`.
Offsets hold until the next record, where omitted offsets reset to zero.

## Reading the result

`--json` includes the source labels, history count, seed and `samples`.
Populations are fractions of the initial ensemble. `recapture` sums all three
trapped populations. `flows` stores cumulative transfer, escape, pair loss and
clearing separately. A driven atom can return more than once. A 4 × 4
`readout` matrix optionally maps true states (rows) to recorded outcomes
(columns) in the same state order. Each row must sum to one. `detected`
defaults to ideal populations.

Read `ramsey_amplitude` immediately **before** the final analysis pulse. It is
twice the magnitude of the ensemble mean of ρₑg. `coherence` gives the real
and imaginary parts of that mean. `ramsey_phase_rad` is its argument and is
null at amplitudes ≤ 10⁻¹⁰. After the pulse use `excited` or `detected` to
compare against a population measurement.

The experimental model assumes one resolved pair, weak fields and a fixed
quantization axis. It integrates the reduced Lindblad equation using the
pulse solver and analytic propagation for constant one-body dark holds.
The optional pair term is a nonlinear approximation. Motion, strong-field
mixing, repump dynamics and many-atom correlations require additional modeling.
Noise averages describe the chosen histories. Calibration uncertainty remains
unavailable. See the [Sr survey and validation](../articles/2027-01-01-sr-dynamics-review/README.md).

## Track predictions

Run `make score-lab-plan` to see the cases and `make score-lab` to compare the
current CLI with the [frozen scorecard](../benchmarks/lab/SUMMARY.md).
Use `SUITE=sr87`, `sr88`, `ramp` or `noise` for a targeted run. The
[benchmark guide](../benchmarks/lab/README.md) describes the measurements,
independent controls and regression thresholds.
