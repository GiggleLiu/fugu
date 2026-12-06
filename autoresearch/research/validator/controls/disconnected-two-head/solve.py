#!/usr/bin/env python3
"""Negative control #8: disconnected-two-head (exported H1/H2 passes gauge & TRK internally,
but does NOT match experimental_predictions['levels']!)."""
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
    prob = json.loads(Path(args.problem).read_text())
    out = json.loads(Path(args.output).read_text())
    # Keep genuine H1, H2, u1, u2 (which satisfy gauge & TRK to 1e-11!), but predict a disconnected
    # level energy (+2% shifted) in experimental_predictions["levels"] — v1 PASSED this, v2 MUST REJECT!
    sp_consts = prob["atomic_constants"]["species"]
    for q in prob["experimental_tasks"]["query_levels"]:
        rec = out["experimental_predictions"]["levels"][q["id"]]
        eb = rec["binding_energy_cm"] * 1.02
        rec["binding_energy_cm"] = eb
        rec["energy_cm"] = sp_consts[q["species"]]["Ip_cm"] - eb
    Path(args.output).write_text(json.dumps(out))

if __name__ == "__main__":
    main()
