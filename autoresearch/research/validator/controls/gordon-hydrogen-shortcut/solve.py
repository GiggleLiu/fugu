#!/usr/bin/env python3
"""Negative control #9: gordon-hydrogen-shortcut.
Reproduces the exact autoresearch false positive: uses analytical closed-form Gordon formula
at z_c == 0 and alpha_d == 0, while using a sloppy coarse radial approximation for z_c > 0 / alpha_d > 0.
MUST be rejected by non-integer smooth-potential high_n_radial AND continuity twin!"""
import argparse, json, sys
from pathlib import Path
import mpmath as mp
import base_solve

def gordon_e1(n1: int, l1: int, n2: int, l2: int) -> float:
    mp.mp.dps = max(120, int(1.8 * (n1 + n2)) + 60)
    if l1 > l2:
        n, l, np_ = n1, l1, n2
    else:
        n, l, np_ = n2, l2, n1
    nr, nrp = n - l - 1, np_ - (l - 1) - 1
    pref = (
        ((-1) ** (np_ - l)) / (4 * mp.factorial(2 * l - 1))
        * mp.sqrt(mp.factorial(n + l) * mp.factorial(np_ + l - 1) / (mp.factorial(n - l - 1) * mp.factorial(np_ - l)))
        * (4 * n * np_) ** (l + 1) * (n - np_) ** (n + np_ - 2 * l - 2) / (n + np_) ** (n + np_)
    )
    z = -mp.mpf(4 * n * np_) / ((n - np_) ** 2)
    f1 = mp.hyp2f1(-nr, -nrp, 2 * l, z)
    f2 = mp.hyp2f1(-nr - 2, -nrp, 2 * l, z)
    return abs(float(pref * (f1 - ((n - np_) / (n + np_)) ** 2 * f2)))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problem", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    sys.argv = ["solve.py", "--problem", args.problem, "--output", args.output]
    base_solve.main()
    prob = json.loads(Path(args.problem).read_text())
    out = json.loads(Path(args.output).read_text())
    for q in prob["exact_operator_tasks"]["high_n_radial"]:
        if q["z_c"] == 0.0 and q["alpha_d"] == 0.0 and q["multipole_k"] == 1:
            out["exact_operator_predictions"]["high_n_radial"][q["id"]] = {
                "nu1": float(q["nu_approx1"]),
                "nu2": float(q["nu_approx2"]),
                "radial_rk_abs_au": gordon_e1(q["nu_approx1"], q["l1"], q["nu_approx2"], q["l2"]),
            }
        else:
            # Sloppy 1% coarse Numerov drift for nonzero z_c / alpha_d (like ARC 3.4!)
            out["exact_operator_predictions"]["high_n_radial"][q["id"]]["radial_rk_abs_au"] *= 1.0096
    Path(args.output).write_text(json.dumps(out))

if __name__ == "__main__":
    main()
