#!/usr/bin/env python3
"""Hold out interior depths and compare fugu lab to standard-readout curves.

Paper: J. Dolde et al., "Direct measurement of the 3P0 clock state natural
lifetime in 87Sr," https://doi.org/10.1103/f6pt-flnt.
Data: J. Dolde, D. Ganapathy, S. Kolkowitz, and X. Zheng,
https://zenodo.org/records/16621155 (CC BY 4.0).

This empirical prediction test uses effective rates and a common fitted
signal amplitude at each calibration depth. Signal gain may differ between
channels or depths. The archived metadata do not characterize those gains
or supply a density correction here. The output CSV contains derived errors.
"""
import argparse
import csv
import hashlib
import json
import subprocess
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from scipy.integrate import quad
from scipy.optimize import least_squares

from balance import ARCHIVE_MD5, CONTROL_PATH, weighted_control_fit

RATE_NAMES = ("return_to_ground", "ground_loss", "excited_loss", "two_body")


def excited(t, loss, two_body):
    decay = np.exp(-loss * t)
    interaction_time = -np.expm1(-loss * t) / loss if loss else t
    return decay / (1 + two_body * interaction_time)


def populations(times, gamma, ground_loss, excited_loss, two_body):
    loss = gamma + excited_loss
    pe = excited(times, loss, two_body)
    pg = np.array([
        gamma * quad(
            lambda s: excited(s, loss, two_body) * np.exp(-ground_loss * (t - s)),
            0, t, epsabs=1e-10, epsrel=1e-10,
        )[0]
        for t in times
    ])
    return np.array([pg, pe])


def calibration(control, signal, suffix):
    x_ground, yg_ground, err_ground = (
        np.asarray(control[key], dtype=float)
        for key in (f"x{suffix}", f"yg{suffix}", f"yg{suffix}_err")
    )
    _, ground_loss = weighted_control_fit(x_ground, yg_ground, err_ground)
    times = np.asarray(signal[f"x{suffix}"], dtype=float)
    observed = np.array([signal[f"yg{suffix}"], signal[f"ye{suffix}"]])
    errors = np.array([signal[f"yg{suffix}_err"], signal[f"ye{suffix}_err"]])

    def residual(params):
        gamma, excited_loss, two_body, amplitude = params
        predicted = amplitude * populations(times, gamma, ground_loss, excited_loss, two_body)
        return ((predicted - observed) / errors).ravel()

    initial_rate = 1 / times[-1]
    fit = least_squares(
        residual,
        (initial_rate, initial_rate, initial_rate, max(1.0, observed[1, 0])),
        bounds=([0, 0, 0, np.finfo(float).tiny], np.inf),
        x_scale="jac",
        ftol=1e-10, xtol=1e-10, gtol=1e-10,
    )
    if not fit.success:
        raise RuntimeError(f"Excited-signal fit failed at depth {signal['depth']}: {fit.message}")
    gamma, excited_loss, two_body, _ = fit.x
    return np.array([gamma, ground_loss, excited_loss, two_body])


def load_curves(archive):
    if hashlib.md5(archive.read_bytes()).hexdigest() != ARCHIVE_MD5:
        raise ValueError("Archive MD5 does not match the standard-readout data.")
    curves = {87: {}, 88: {}}
    with ZipFile(archive) as source:
        for path in source.namelist():
            match = CONTROL_PATH.fullmatch(path)
            if match is None:
                continue
            isotope = int(match.group(1))
            ground = json.loads(source.read(path))
            signal = json.loads(source.read(path.removesuffix("_g.json") + "_e.json"))
            depth = float(signal["depth"])
            if depth != float(ground["depth"]) or depth in curves[isotope]:
                raise ValueError(f"Inconsistent or duplicate depth in {path}.")
            curves[isotope][depth] = (ground, signal)
    if any(len(group) != 7 for group in curves.values()):
        raise ValueError("Expected seven depths per isotope.")
    return curves


def run_lab(binary, problem_path, isotope, rates, times):
    problem = {
        "system": f"{isotope}Sr",
        "calibration": "Rates linearly interpolated from adjacent standard-readout depths",
        "initial": [0, 1, 0, 0],
        "rates_s_inv": dict(zip(RATE_NAMES, rates.tolist())),
        "segments": [{"duration_s": dt} for dt in np.diff(times, prepend=0).tolist()],
    }
    problem_path.write_text(json.dumps(problem))
    result = subprocess.run(
        [str(binary), "lab", "--problem", str(problem_path), "--json"],
        check=True, stdout=subprocess.PIPE, text=True,
    )
    samples = json.loads(result.stdout)["samples"][1:]
    if len(samples) != len(times):
        raise ValueError(f"Expected {len(times)} native samples, got {len(samples)}.")
    native = np.array([[row["ground"], row["excited"]] for row in samples]).T
    # Separate numerical propagation errors from the mismatch with the observations.
    reference = populations(times, *rates)
    np.testing.assert_allclose(
        native, reference, atol=1e-8, rtol=0, equal_nan=False,
        err_msg=f"{isotope}Sr lab propagation differs from analytic decay plus quadrature",
    )
    return native


def benchmark(curves, predict):
    for isotope, group in curves.items():
        depths = sorted(group)
        for suffix in (0, 1):
            fitted = {}
            for left, depth, right in zip(depths, depths[1:], depths[2:]):
                for neighbor in (left, right):
                    if neighbor not in fitted:
                        fitted[neighbor] = calibration(*group[neighbor], suffix)
                fraction = (depth - left) / (right - left)
                rates = fitted[left] + fraction * (fitted[right] - fitted[left])
                _, signal = group[depth]
                times = np.asarray(signal[f"x{suffix}"], dtype=float)
                observed = np.array([signal[f"yg{suffix}"], signal[f"ye{suffix}"]])
                predicted = predict(isotope, rates, times)
                if observed[1, 0] <= 0 or predicted[1, 0] <= 0:
                    raise ValueError("Expected positive first excited signals for normalizing.")
                difference = observed / observed[1, 0] - predicted / predicted[1, 0]
                ground_mae, excited_mae = np.abs(difference[:, 1:]).mean(axis=1)
                yield dict(
                    isotope=isotope, suffix=suffix, depth_Erec=depth,
                    left_depth_Erec=left, right_depth_Erec=right,
                    ground_mae=ground_mae, excited_mae=excited_mae,
                    **dict(zip(RATE_NAMES, rates)),
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("archive", type=Path)
    parser.add_argument("--fugu", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        predict = partial(run_lab, args.fugu.resolve(), Path(tmp) / "problem.json")
        rows = list(benchmark(load_curves(args.archive), predict))
    if args.output:
        with args.output.open("w", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    for row in rows:
        print("Sr-{isotope}, {depth_Erec:g} Erec, suffix {suffix}, "
              "ground MAE {ground_mae:.5f}, excited MAE {excited_mae:.5f}".format(**row))
    for isotope in (87, 88):
        group = [row for row in rows if row["isotope"] == isotope]
        ground = np.median([row["ground_mae"] for row in group])
        excited_error = np.median([row["excited_mae"] for row in group])
        print(f"Sr-{isotope} median MAE over {len(group)} depths and suffixes, "
              f"ground {ground:.5f}, excited {excited_error:.5f}")


if __name__ == "__main__":
    main()
