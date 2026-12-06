#!/usr/bin/env python3
"""Negative control #6: ritz-only-curve-fit (no physical radial operator)."""
import argparse, json
from pathlib import Path

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problem", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    prob = json.loads(Path(args.problem).read_text())
    sp_consts = prob["atomic_constants"]["species"]
    pred_levels = {
        q["id"]: {
            "binding_energy_cm": sp_consts[q["species"]]["R_mu_cm"] / ((q.get("n") or 20) ** 2),
            "energy_cm": sp_consts[q["species"]]["Ip_cm"] - sp_consts[q["species"]]["R_mu_cm"] / ((q.get("n") or 20) ** 2),
        }
        for q in prob["experimental_tasks"]["query_levels"]
    }
    out = {
        "experimental_predictions": {
            "levels": pred_levels,
            "transitions": {q["id"]: {"frequency_GHz": 100.0} for q in prob["experimental_tasks"]["query_transitions"]},
            "interactions": {q["id"]: {"value": 100.0} for q in prob["experimental_tasks"]["query_interactions"]},
        },
        "self_consistency_predictions": {
            q["id"]: {"radial_e1_length_au": 1.0, "radial_e1_velocity_au": 1.0}
            for q in prob["experimental_tasks"]["model_self_consistency_queries"]
        },
        "exact_operator_predictions": {
            "high_n_radial": {
                q["id"]: {"nu1": float(q["nu_approx1"]), "nu2": float(q["nu_approx2"]), "radial_rk_abs_au": 1.0}
                for q in prob["exact_operator_tasks"]["high_n_radial"]
            },
            "operators": {
                op["name"]: {
                    "energies": {q["id"]: -0.1 for q in op["energies"]},
                    "e1_pairs": {q["id"]: {"radial_e1_length_au": 1.0, "radial_e1_velocity_au": 1.0} for q in op["e1_pairs"]},
                    "responses": {
                        q["id"]: {"alpha0_au": 1.0, "alpha_sub_au": 1.0, "alpha_imag_au": 1.0, "c3_sp_au": 1.0, "c6_ss_au": 1.0, "trk_sum_rule": 1.0}
                        for q in op["responses"]
                    },
                }
                for op in prob["exact_operator_tasks"]["operators"]
            },
        },
    }
    Path(args.output).write_text(json.dumps(out))

if __name__ == "__main__":
    main()
