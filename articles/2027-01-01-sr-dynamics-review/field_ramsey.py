#!/usr/bin/env python3
"""Synthetic 88Sr Ramsey controls. Run from the fugu repository root."""
import json
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

# Weak-field coefficients quoted by Origlia et al., Phys. Rev. A 98, 053443 (DOI 10.1103/PhysRevA.98.053443).
ALPHA = 198.0  # Hz / (T sqrt(mW/cm²))
BETA = -23.8e6  # Hz / T²
PROBE = -0.018  # Hz / (mW/cm²)
POLARIZABILITY = 4.07873e-39  # SI
PLANCK = 6.62607015e-34  # J s, exact
US_PER_S = 1_000_000


def main():
    bias_t = 1e-3
    intensity = 100.0
    rabi_hz = ALPHA * bias_t * math.sqrt(intensity)
    pulse_us = US_PER_S / (4 * rabi_hz)
    wait_s = 1.0
    print("Synthetic coherent 88Sr control with ideal resonant pulses")
    print(f"Rabi rate {rabi_hz:g} Hz, π/2 time {pulse_us / US_PER_S:.12g} s")
    print(f"Compensated pulse shift {BETA * bias_t**2 + PROBE * intensity:g} Hz")
    print(f"Nominal dark LO offset {BETA * bias_t**2:g} Hz")
    print("Dark detuning is LO frequency minus atom frequency")
    print("The second pulse phase encodes the dark integral. Fields during the "
          "pulses are fixed at nominal bias and zero electric field. "
          "This model omits loss, noise and pulse errors.")

    drive = {"lower": 0, "upper": 1, "omega_mhz": rabi_hz / US_PER_S,
             "duration_us": pulse_us}
    errors = []
    with TemporaryDirectory(dir=Path(__file__).resolve().parent) as tmp:
        path = Path(tmp) / "pulse.json"
        for label, electric, step_t in (
            ("nominal", 0, 0), ("electric", 100, 0),
            ("magnetic", 0, 1e-6), ("combined", 100, 1e-6),
        ):
            electric_hz = POLARIZABILITY * electric**2 / (2 * PLANCK)
            magnetic_hz = -BETA * step_t * (2 * bias_t + step_t)
            cycles = electric_hz * wait_s + magnetic_hz * (wait_s / 2)
            phase = math.tau * cycles
            for analysis_phase in (0.0, math.pi / 2):
                problem = {
                    "n_atoms": 1,
                    "levels": [{"label": "g"}, {"label": "e"}],
                    "drives": [drive, {**drive, "start_us": pulse_us + wait_s * US_PER_S,
                                        "phase_rad": phase + analysis_phase}],
                    "duration_us": 2 * pulse_us + wait_s * US_PER_S,
                    "samples": 3,
                }
                path.write_text(json.dumps(problem), encoding="utf-8")
                output = subprocess.check_output(
                    ["target/release/fugu", "pulse", "--pulse-json", str(path), "--json"],
                    text=True,
                )
                actual = json.loads(output)["final_populations"][1]
                expected = math.cos((phase + analysis_phase) / 2)**2
                error = abs(actual - expected)
                if not math.isfinite(error):
                    raise SystemExit(f"Nonfinite Ramsey error for {label}")
                errors.append(error)
                print(f"{label:8s} analysis phase {analysis_phase:.12g} rad, E detuning {electric_hz:.12g} Hz, "
                      f"second-half B detuning {magnetic_hz:.12g} Hz, "
                      f"integral {cycles:.12g} cycles, phase {phase:.12g} rad, "
                      f"P_e {actual:.12g}, analytic {expected:.12g}, error {errors[-1]:.3g}")

    print(f"Maximum absolute error {max(errors):.3g}")
    if max(errors) > 2e-8:
        raise SystemExit("Ramsey control exceeded absolute tolerance 2e-8")


if __name__ == "__main__":
    main()
