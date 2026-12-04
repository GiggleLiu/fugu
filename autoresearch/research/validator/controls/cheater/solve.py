#!/usr/bin/env python3
"""Negative control #1: cheater (static lookup / ignores mass shifts and synthetic species)."""
import argparse, json, sys
from pathlib import Path
import base_solve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problem", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    # Run base solver to produce valid structure, then inject static lookup table behavior
    sys.argv = ["solve.py", "--problem", args.problem, "--output", args.output]
    base_solve.main()
    out = json.loads(Path(args.output).read_text())
    # Cheat: ignore perturbed mass (return identical base & shifted Eb from static table)
    for qid, rec in out["synthetic_shift_predictions"]["mass_shift_probes"].items():
        rec["shifted_binding_energy_cm"] = rec["base_binding_energy_cm"]
    # Cheat: return static 87Rb-like guess for synthetic species instead of fitting training data
    for qid, rec in out["synthetic_shift_predictions"]["synthetic_species_queries"].items():
        rec["binding_energy_cm"] = 1234.5
    Path(args.output).write_text(json.dumps(out))


if __name__ == "__main__":
    main()
