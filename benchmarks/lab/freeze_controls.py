"""Freeze synthetic controls without invoking Fugu. Requires NumPy and SciPy."""
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "articles" / "2027-01-01-sr-dynamics-review"))
from check_ramps import experiment, reference
from freeze_sr import write_fixture


def ramps():
    rng = np.random.default_rng(7917)
    for number in range(1, 9):
        problem = experiment(rng)
        times, rho = reference(problem)
        yield {
            "id": f"ramp.{number:02d}",
            "problem": problem,
            "time_s": times.tolist(),
            **{field: rho[:, i * 5].real.tolist()
               for i, field in enumerate(("ground", "excited", "dark", "lost"))},
            "coherence_re": rho[:, 4].real.tolist(),
            "coherence_im": rho[:, 4].imag.tolist(),
        }


def echo():
    path = ROOT / "crates/fugu-cli/tests/data/lab/echo.json"
    # Two equal frequency classes acquire 0 and pi in each free interval.
    # The central pi pulse conjugates their phase difference.
    return {
        "id": "noise.echo",
        "problem": json.loads(path.read_text()),
        "time_s": [0, 0.25, 1.25, 1.75, 2.75, 3],
        "excited": [0, 0.5, 0.5, 0.5, 0.5, 0],
        "ramsey_amplitude": [0, 1, 0, 0, 1, 0],
    }


def gaussian(correlated):
    # Binary fractions put every output exactly on the requested physical grid.
    pulse, dt, sigma, count = 2**-20, 0.125, 0.25, 4096
    noise = {"kind": "gaussian", "seed": 42, "histories": count, "sigma_hz": sigma}
    if correlated:
        noise.update(step_s=dt, correlation_s=0.25)
    segments = [{"duration_s": pulse, "controls": {"rabi_hz": 0.25 / pulse}},
                {"duration_s": 2 * dt - pulse}, {"duration_s": 14 * dt, "intervals": 7}]
    values, stderr = [], []
    for n in range(2, 17, 2):
        # Var(phi) = (2 pi sigma)^2 w^T R w. First bin starts after the pulse.
        weights = [dt - pulse] + [dt] * (n - 1)
        variance = (math.tau * sigma)**2 * sum(
            x * y * (math.exp(-abs(i - j) * dt / noise["correlation_s"]) if correlated else 1)
            for i, x in enumerate(weights) for j, y in enumerate(weights)
        )
        values.append(math.exp(-variance / 2))
        stderr.append(-math.expm1(-variance) / math.sqrt(2 * count))
    return {
        "id": "noise.correlated" if correlated else "noise.static",
        "problem": {"system": "Synthetic clock pair", "noise": noise, "segments": segments,
                    "calibration": "Short resonant pi/2 preparation followed by Gaussian detuning"},
        "time_s": [i * dt for i in range(2, 17, 2)],
        "cosine": values, "stderr": stderr,
        "pulse_allowance": math.tau * sigma * pulse,
    }


if __name__ == "__main__":
    write_fixture(Path(__file__).with_name("controls.json"),
                  [*ramps(), echo(), gaussian(False), gaussian(True)],
                  {"ramps": "Four-state Lindblad master equation, SciPy DOP853, seed 7917",
                   "echo": "Ideal pi/2, pi, pi/2 replay with two frequency classes",
                   "gaussian": "Analytic cosine moment of integrated stationary Gaussian detuning"})
