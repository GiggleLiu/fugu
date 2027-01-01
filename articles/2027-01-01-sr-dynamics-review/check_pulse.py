#!/usr/bin/env python3
"""Run synthetic numerical controls from the fugu repository root."""
import json
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

US_PER_S = 1_000_000
OMEGA_MHZ = 0.25
PULSE_US = 1.0
TOLERANCE = 2e-8


def run_pulse(path, duration_us, detuning_hz=0.0, **schedule):
    problem = {
        "n_atoms": 1,
        "levels": [
            {"label": "g"},
            {"label": "e", "detuning_mhz": detuning_hz / US_PER_S},
        ],
        "duration_us": duration_us,
        "samples": 3,
        **schedule,
    }
    path.write_text(json.dumps(problem), encoding="utf-8")
    return json.loads(subprocess.check_output(
        ["target/release/fugu", "pulse", "--pulse-json", str(path), "--json"],
        text=True,
    ))


def check(label, actual, expected):
    error = abs(actual - expected)
    print(f"{label:30s} {actual:.12g}  expected {expected:.12g}  |error| {error:.3g}")
    if not math.isclose(actual, expected, abs_tol=TOLERANCE, rel_tol=0):
        raise ValueError(f"{label} exceeded absolute tolerance {TOLERANCE}")


def pulse(start_us):
    return {
        "lower": 0, "upper": 1, "omega_mhz": OMEGA_MHZ,
        "start_us": start_us, "duration_us": PULSE_US,
    }


def main():
    print("Synthetic numerical controls with illustrative rates and drives")
    with TemporaryDirectory(dir=Path(__file__).resolve().parent) as tmp:
        path = Path(tmp) / "pulse.json"
        rate = 0.01 / US_PER_S
        survival = math.exp(-1)
        lost = 1 - survival
        for name, channel, expected_ground, expected_leakage in [
            ("return", {"kind": "jump", "to": 0}, lost, 0),
            ("sink", {"kind": "leakage"}, 0, lost),
        ]:
            result = run_pulse(
                path, 100 * US_PER_S, initial_state=1,
                decays=[{**channel, "from": 1, "rate_us_inv": rate}],
            )
            ground, excited = result["final_populations"]
            check(f"{name} P_g at 100 s", ground, expected_ground)
            check(f"{name} P_e at 100 s", excited, survival)
            check(f"{name} sink at 100 s", result["final_leakage"], expected_leakage)

        wait_us = US_PER_S
        for detuning_hz in (0.0, 0.5):
            result = run_pulse(
                path, wait_us + 2 * PULSE_US, detuning_hz,
                drives=[pulse(0), pulse(wait_us + PULSE_US)],
            )
            detuning_mhz = detuning_hz / US_PER_S
            effective_mhz = math.hypot(OMEGA_MHZ, detuning_mhz)
            half_pulse = math.pi * effective_mhz * PULSE_US
            half_wait = math.pi * detuning_mhz * wait_us
            # Exact result for two equal square pulses and a constant detuning.
            transfer = math.sin(half_pulse) * OMEGA_MHZ / effective_mhz
            interference = (
                math.cos(half_wait) * math.cos(half_pulse)
                - detuning_mhz / effective_mhz * math.sin(half_wait) * math.sin(half_pulse)
            )
            check(f"Ramsey P_e at {detuning_hz:g} Hz", result["final_populations"][1],
                  4 * (transfer * interference) ** 2)

        # Quantify the finite pulse's preparation separately, then test free decay
        # of coherence using purity and verify both populations throughout the wait.
        gamma_phi = 1 / US_PER_S
        dephasing = [{"kind": "dephasing", "state": 1, "rate_us_inv": gamma_phi}]
        prep = run_pulse(path, PULSE_US, drives=[pulse(0)], decays=dephasing)
        final = run_pulse(path, PULSE_US + wait_us, drives=[pulse(0)], decays=dephasing)
        ground, excited = prep["final_populations"]
        for label, index, probability in [("g", 0, ground), ("e", 1, excited)]:
            for sample in (1, 2):
                check(f"dephasing P_{label}, sample {sample}",
                      final["populations"][index][sample], probability)
        check("dephasing final sink", final["final_leakage"], 0)
        diagonal_purity = ground**2 + excited**2
        check("dephasing final purity", final["final_purity"],
              diagonal_purity + (prep["final_purity"] - diagonal_purity) * math.exp(-2))


if __name__ == "__main__":
    main()
