"""Cross-check fugu lab against an independent dense Lindblad calculation.

Synthetic parameters exercise all response terms together. These are numerical
controls, with no claim that the coefficients describe one physical isotope.
"""
import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from scipy.integrate import solve_ivp


def controls(rng):
    return {
        "electric_v_m": rng.uniform(-500, 500, 3).tolist(),
        "magnetic_t": rng.uniform(-0.001, 0.001, 3).tolist(),
        "detuning_hz": rng.uniform(-20, 15),
        "phase_rad": rng.uniform(-3, 3),
        "probe_mw_cm2": rng.uniform(1, 200),
        "trap_depth_er": rng.uniform(0, 50),
    }


def experiment(rng):
    return {
        "system": "Synthetic resolved clock pair",
        "calibration": "Independent four-state test with simultaneous linear ramps",
        "response": {
            "delta_alpha_si": 4.07873e-39,
            "linear_zeeman_hz_per_t": 1000,
            "quadratic_zeeman_hz_per_t2": -23.8e6,
            "probe_shift_hz_per_mw_cm2": -0.018,
            "trap_shift_hz_per_er": 0.002,
            "rabi_hz_per_sqrt_mw_cm2": 0.3,
            "magnetic_rabi_hz_per_t_sqrt_mw_cm2": 198,
            "magnetic_return_s_inv_per_t2": 1e4,
            "return_s_inv_per_er": 0.004,
            "shelving_s_inv_per_er": 0.003,
        },
        "rates_s_inv": {
            "return_to_ground": 0.1, "shelving": 0.02, "ground_loss": 0.04,
            "excited_loss": 0.03, "dark_loss": 0.02, "dephasing": 0.06,
        },
        "segments": [{
            "duration_s": rng.uniform(0.08, 0.23), "intervals": 10,
            "controls": controls(rng), "end_controls": controls(rng),
            "envelope": {"kind": "sin2"},
        }],
    }


def derivative(t, y, segment):
    # Write the oracle directly in the common rotating frame, including
    # the full complex off-diagonal matrix element and explicit loss state.
    u = t / segment["duration_s"]
    start, end = segment["controls"], segment["end_controls"]
    c = {k: (1 - u) * np.array(v) + u * np.array(end[k]) for k, v in start.items()}
    electric, magnetic = c["electric_v_m"], c["magnetic_t"]
    depth, intensity = c["trap_depth_er"], c["probe_mw_cm2"]
    envelope = np.sin(np.pi * u) ** 2
    detuning = (
        c["detuning_hz"] + 4.07873e-39 * (electric @ electric) / (2 * 6.62607015e-34)
        - 1000 * magnetic[2] + 23.8e6 * (magnetic @ magnetic)
        + 0.018 * intensity * envelope**2 - 0.002 * depth
    )
    drive = (envelope * np.sqrt(intensity) * (0.3 + 198 * magnetic[2])
             * np.exp(-1j * c["phase_rad"]))
    h = np.zeros((4, 4), complex)
    h[0, 1], h[1, 0], h[1, 1] = drive.conjugate() / 2, drive / 2, -detuning
    rho = y.reshape((4, 4))
    out = -2j * np.pi * (h @ rho - rho @ h)
    for source, target, rate in (
        (1, 0, 0.1 + depth * 0.004 + 1e4 * (magnetic @ magnetic)),
        (1, 2, 0.02 + 0.003 * depth),
        (0, 3, 0.04), (1, 3, 0.03), (2, 3, 0.02),
        (1, 1, 2 * 0.06),  # A projector jump damps coherence at half its rate.
    ):
        jump = np.zeros((4, 4), complex)
        jump[target, source] = np.sqrt(rate)
        product = jump.T.conj() @ jump
        out += jump @ rho @ jump.T.conj() - (product @ rho + rho @ product) / 2
    return out.ravel()


def reference(problem):
    """Return time and the independently propagated density matrix at each output."""
    segment = problem["segments"][0]
    duration = segment["duration_s"]
    times = np.linspace(0, duration, segment["intervals"] + 1)
    dense = solve_ivp(
        derivative, (0, duration), np.diag([1, 0, 0, 0]).astype(complex).ravel(),
        args=(segment,), method="DOP853", t_eval=times, rtol=1e-11, atol=1e-13,
    )
    if not dense.success:
        raise RuntimeError(dense.message)
    return times, dense.y.T


def check(binary, path, problem):
    path.write_text(json.dumps(problem))
    result = json.loads(subprocess.check_output(
        [str(binary), "lab", "--json", "--problem", str(path)]
    ))
    times, matrices_ref = reference(problem)
    samples = result["samples"]
    np.testing.assert_allclose([s["time_s"] for s in samples], times, atol=1e-14, rtol=0)
    matrices = []
    for row in samples:
        rho = np.diag([row[k] for k in ("ground", "excited", "dark", "lost")]).astype(complex)
        rho[1, 0] = complex(*row["coherence"])
        rho[0, 1] = rho[1, 0].conjugate()
        matrices.append(rho.ravel())
    np.testing.assert_allclose(matrices, matrices_ref, atol=1e-8, rtol=0, equal_nan=False)
    return np.max(np.abs(matrices - matrices_ref))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fugu", type=Path, required=True)
    args = parser.parse_args()
    rng = np.random.default_rng(7917)
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "problem.json"
        error = max(check(args.fugu.resolve(), path, experiment(rng)) for _ in range(8))
    print(f"Eight field ramps, 11 samples each. Maximum matrix element error {error:.4g}")


if __name__ == "__main__":
    main()
