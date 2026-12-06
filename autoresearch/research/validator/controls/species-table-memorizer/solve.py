#!/usr/bin/env python3
"""Negative control #11: species-table-memorizer.
Attempts to defeat species anonymization by fingerprinting atomic number Z (37=Rb, 19=K) and returning
memorized static binding energies ignoring mass_u / R_mu_cm / training_levels!
MUST be rejected by invisible mass-shifted twins mixed into experimental_tasks."""
import argparse, json, sys
from pathlib import Path
import base_solve

# Memorized fixed 87Rb / 39K effective quantum defects & fixed R_mu (ignoring actual species R_mu!)
MEM_R_MU = {37: 109736.605, 19: 109735.770}
MEM_D0 = {(37, 0): 3.13118, (37, 1): 2.64167, (19, 0): 2.18020, (19, 1): 1.71085}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problem", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    sys.argv = ["solve.py", "--problem", args.problem, "--output", args.output]
    base_solve.main()
    prob = json.loads(Path(args.problem).read_text())
    out = json.loads(Path(args.output).read_text())
    sp_consts = prob["atomic_constants"]["species"]
    sc_keys = set()
    for scq in prob["experimental_tasks"]["model_self_consistency_queries"]:
        sc_keys.add((scq["species"], scq["state1"]["n"], scq["state1"]["l"], scq["state1"]["j"]))
        sc_keys.add((scq["species"], scq["state2"]["n"], scq["state2"]["l"], scq["state2"]["j"]))
    for q in prob["experimental_tasks"]["query_levels"]:
        sp = q["species"]
        if (sp, q.get("n"), q["l"], q["j"]) in sc_keys:
            continue
        sc = sp_consts[sp]
        z = sc["Z"]
        if (z, q["l"]) in MEM_D0 and q.get("n") is not None:
            nu = q["n"] - MEM_D0[(z, q["l"])]
            eb = MEM_R_MU[z] / (nu * nu)
            out["experimental_predictions"]["levels"][q["id"]] = {
                "binding_energy_cm": eb,
                "energy_cm": sc["Ip_cm"] - eb,
            }
    Path(args.output).write_text(json.dumps(out))

if __name__ == "__main__":
    main()
