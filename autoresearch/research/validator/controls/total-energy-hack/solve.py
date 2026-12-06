#!/usr/bin/env python3
"""Negative control #7: total-energy-hack (substitutes total energy into binding_energy_cm)."""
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
    for qid, rec in out["experimental_predictions"]["levels"].items():
        rec["binding_energy_cm"] = rec["energy_cm"]
    Path(args.output).write_text(json.dumps(out))

if __name__ == "__main__":
    main()
