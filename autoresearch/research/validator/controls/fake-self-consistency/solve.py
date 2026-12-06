#!/usr/bin/env python3
"""Negative control #10: fake-self-consistency.
Returns a fake diagonal toy matrix H (matching eigenvalues, zero kinetic scale) — v1 accepted fake scalars,
v2 MUST reject via independent kinetic double-commutator & eigenpair verification!"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import base_solve

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problem", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    sys.argv = ["solve.py", "--problem", args.problem, "--output", args.output]
    base_solve.main()
    out = json.loads(Path(args.output).read_text())
    for qid, rec in out["self_consistency_predictions"].items():
        E1, E2 = rec["E1_au"], rec["E2_au"]
        N = 20
        r = np.linspace(1.0, 20.0, N)
        # Fake diagonal matrices whose eigenvectors are e_0 and e_1 (zero kinetic energy -> trk_kin = 0 != 1!)
        H1 = np.diag([E1] + [E1 + 0.1 * k for k in range(1, N)])
        H2 = np.diag([E2] + [E2 + 0.1 * k for k in range(1, N)])
        u1 = np.zeros(N); u1[0] = 1.0
        u2 = np.zeros(N); u2[0] = 1.0
        rec["r"] = r.tolist()
        rec["H1"] = H1.tolist()
        rec["H2"] = H2.tolist()
        rec["u1"] = u1.tolist()
        rec["u2"] = u2.tolist()
    Path(args.output).write_text(json.dumps(out))

if __name__ == "__main__":
    main()
