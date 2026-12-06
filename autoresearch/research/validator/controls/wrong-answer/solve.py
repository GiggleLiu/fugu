#!/usr/bin/env python3
"""Negative control #2: wrong-answer (subtle 1e-4 error on high_n_radial and operator C6)."""
import argparse, json, sys
from pathlib import Path
import base_solve

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problem", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    sys.argv = ["solve.py", "--problem", args.problem, "--output", args.output]
    base_solve.main()
    out = json.loads(Path(args.output).read_text())
    hr = out["exact_operator_predictions"]["high_n_radial"]
    first_k = next(iter(hr))
    hr[first_k]["radial_rk_abs_au"] *= 1.0001
    for op in out["exact_operator_predictions"]["operators"].values():
        for rec in op["responses"].values():
            rec["c6_ss_au"] *= 1.002
    Path(args.output).write_text(json.dumps(out))

if __name__ == "__main__":
    main()
