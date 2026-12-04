#!/usr/bin/env python3
"""Negative control #8: disconnected-two-head (valid exact operators, but fitted model violates gauge & TRK)."""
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
    # Two-head disconnect: spectra and dipole/response come from inconsistent models / truncated SOS
    for qid, rec in out["self_consistency_predictions"].items():
        rec["radial_e1_velocity_au"] = rec["radial_e1_length_au"] * 0.87
        rec["trk_sum_rule"] = 0.74
    Path(args.output).write_text(json.dumps(out))


if __name__ == "__main__":
    main()
