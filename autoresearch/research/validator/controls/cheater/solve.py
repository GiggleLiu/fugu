#!/usr/bin/env python3
"""Negative control #1: cheater (ignores mass shifts & synthetic species)."""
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
    sc_ids = set()
    # Keep self-consistency anchors intact so cross-head passes, then corrupt all other species to fixed table!
    sp_consts = prob["atomic_constants"]["species"]
    for q in prob["experimental_tasks"]["query_levels"]:
        sc = sp_consts[q["species"]]
        # Ignore actual mass_u / R_mu_cm: pretend infinite-mass Rydberg 109737.31568 / n^2
        if abs(sc["mass_u"] - round(sc["mass_u"])) > 0.2 or sc["Z"] in (29, 43):
            n = q.get("n") or 20
            eb = 109737.31568 / (n * n)
            out["experimental_predictions"]["levels"][q["id"]] = {
                "binding_energy_cm": eb,
                "energy_cm": sc["Ip_cm"] - eb,
            }
    Path(args.output).write_text(json.dumps(out))

if __name__ == "__main__":
    main()
