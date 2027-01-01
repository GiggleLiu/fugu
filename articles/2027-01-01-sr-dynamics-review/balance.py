#!/usr/bin/env python3
"""Conditional population-balance diagnostic for the standard-readout data.

Paper: J. Dolde et al., "Direct measurement of the 3P0 clock state natural
lifetime in 87Sr," https://doi.org/10.1103/f6pt-flnt.
Standard-readout archive: J. Dolde, D. Ganapathy, S. Kolkowitz, and X. Zheng,
https://zenodo.org/records/16621155 (CC BY 4.0).
The output CSV files are derived diagnostic tables; use the archive for the
original experimental data.
"""
import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.optimize import least_squares
from scipy.special import hyp1f1

ARCHIVE_MD5 = "5305078e0a8639ec39ab9ae8914a8fd5"
CONTROL_PATH = re.compile(r"standard_readout/data_(87|88)/\d+_Erec_g\.json")


def weighted_control_fit(x, yg, err):
    """Fit the control amplitude and nonnegative loss rate on its own hold grid."""

    def residual(params):
        amplitude, rate = params
        return (amplitude * np.exp(-rate * x) - yg) / err

    fit = least_squares(
        residual,
        (max(1.0, yg[0]), 1.0 / np.ptp(x)),
        bounds=((np.finfo(float).tiny, 0), (np.inf, np.inf)),
        x_scale="jac",
        ftol=1e-12,
        xtol=1e-12,
        gtol=1e-12,
    )
    if not fit.success:
        raise RuntimeError(f"Ground-control fit failed: {fit.message}")
    return fit.x


def convolution(x, ye, rate):
    """Integrate the exponential kernel against piecewise-linear ye."""
    dt = np.diff(x)
    z = rate * dt
    decay = np.exp(-z)
    # In backward time u across each interval, ye = ye_right*(1-u) + ye_left*u.
    # These are the exact integrals of each basis function times exp(-z*u).
    left = 0.5 * dt * hyp1f1(2, 3, -z)
    right = 0.5 * dt * hyp1f1(1, 3, -z)
    increments = left * ye[:-1] + right * ye[1:]
    out = np.zeros_like(x, dtype=float)
    for i, (factor, increment) in enumerate(zip(decay, increments)):
        out[i + 1] = factor * out[i] + increment
    return out


def signal(data, key):
    return np.asarray(data[key], dtype=float)


def diagnose(archive):
    if hashlib.md5(archive.read_bytes()).hexdigest() != ARCHIVE_MD5:
        raise ValueError("Archive MD5 does not match the archived standard-readout data.")
    endpoints = []
    holds = []
    with ZipFile(archive) as source:
        controls = []
        for path in source.namelist():
            match = CONTROL_PATH.fullmatch(path)
            if match:
                controls.append((int(match.group(1)), path))
        if len(controls) != 14:
            raise ValueError(f"Expected 14 depth controls, found {len(controls)}.")
        for isotope, path in sorted(controls):
            ground = json.loads(source.read(path))
            excited = json.loads(source.read(path.removesuffix("_g.json") + "_e.json"))
            depth = float(excited["depth"])
            if depth != float(ground["depth"]):
                raise ValueError(f"Ground and excited records disagree on the depth for {path}.")
            for suffix in (0, 1):
                x_ground = signal(ground, f"x{suffix}")
                yg_ground = signal(ground, f"yg{suffix}")
                err_ground = signal(ground, f"yg{suffix}_err")
                amplitude, rate = weighted_control_fit(x_ground, yg_ground, err_ground)
                x = signal(excited, f"x{suffix}")
                yg = signal(excited, f"yg{suffix}")
                ye = signal(excited, f"ye{suffix}")
                yg_err = signal(excited, f"yg{suffix}_err")
                ye_err = signal(excited, f"ye{suffix}_err")
                baseline = yg[0] * np.exp(-rate * (x - x[0]))
                kernel = convolution(x, ye, rate)
                train = slice(1, -1)
                design = kernel[train] / yg_err[train]
                residual = (yg[train] - baseline[train]) / yg_err[train]
                q = float(max(0.0, (design @ residual) / (design @ design)))
                predicted = baseline + q * kernel
                error = float(abs(predicted[-1] - yg[-1]))
                last_magnitude = float(abs(yg[-1]))
                relative = error / last_magnitude if last_magnitude else None
                curve = dict(isotope=isotope, depth_Erec=depth, suffix=suffix,
                             A=float(amplitude), g=float(rate), q=q)
                endpoints.append(dict(**curve, x_last=x[-1], yg_last=yg[-1],
                                      yg_err_last=yg_err[-1], yg_pred_last=predicted[-1],
                                      abs_error=error, relative_abs_error=relative))
                for i in range(len(x)):
                    role = "initial" if i == 0 else "held_out" if i == len(x) - 1 else "fit"
                    holds.append(dict(**curve, role=role, x=x[i], yg=yg[i],
                                      yg_err=yg_err[i], ye=ye[i], ye_err=ye_err[i],
                                      yg_baseline=baseline[i], K=kernel[i], yg_pred=predicted[i]))
    return endpoints, holds


def save_csv(path, rows):
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(label, rows):
    errors = [row["relative_abs_error"] for row in rows if row["relative_abs_error"] is not None]
    positive = sum(row["q"] > 0 for row in rows)
    print(f"{label}: median held-out relative absolute error {np.median(errors):.2%}, "
          f"{positive}/{len(rows)} positive q, {len(rows) - len(errors)} zero denominators")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("archive", type=Path)
    parser.add_argument("--endpoints", type=Path)
    parser.add_argument("--holds", type=Path)
    args = parser.parse_args()
    endpoints, holds = diagnose(args.archive)
    if args.endpoints:
        save_csv(args.endpoints, endpoints)
    if args.holds:
        save_csv(args.holds, holds)
    print("Conditional diagnostic: the held-out ground estimate uses the measured excited "
          "signal through the final hold. No lifetime or hypothesis tests.")
    summarize("All curves", endpoints)
    for isotope in (87, 88):
        summarize(f"Sr-{isotope}", [row for row in endpoints if row["isotope"] == isotope])
    print("Examples (smallest nonzero endpoint magnitude, then largest endpoint magnitude):")
    by_magnitude = sorted((row for row in endpoints if row["yg_last"] != 0),
                          key=lambda row: abs(row["yg_last"]))
    for row in (by_magnitude[0], by_magnitude[-1]):
        print("  Sr-{isotope}, {depth_Erec:g} Erec, suffix {suffix}, x={x_last:g}, "
              "observed {yg_last:.4g}, estimate {yg_pred_last:.4g}, "
              "relative error {relative_abs_error:.2%}".format(**row))
    print(f"Smallest nonzero |last yg|: {abs(by_magnitude[0]['yg_last']):.4g}. "
          "Small denominators can magnify relative errors. Zero-denominator rows "
          "have blank relative errors and are excluded from medians.")


if __name__ == "__main__":
    main()
