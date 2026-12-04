#!/usr/bin/env python3
"""Negative control #6: ritz-only-curve-fit (pure per-series polynomial without physical radial operator)."""
import argparse, json, math
from collections import defaultdict
from pathlib import Path
import numpy as np

CM_TO_GHZ = 29.9792458


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problem", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    prob = json.loads(Path(args.problem).read_text())
    sp_consts = prob["atomic_constants"]["species"]

    # Pure Ritz fit with ZERO radial operator (crudely fakes exact_operator & self_consistency with hydrogenic/truncated approximations)
    pred_levels = {}
    for q in prob["experimental_tasks"]["query_levels"]:
        sc = sp_consts[q["species"]]
        n = q.get("n") or 20
        eb = sc["R_mu_cm"] / (n ** 2)
        pred_levels[q["id"]] = {"binding_energy_cm": eb, "energy_cm": sc["Ip_cm"] - eb}

    pred_trans = {q["id"]: {"frequency_GHz": 50.0} for q in prob["experimental_tasks"]["query_transitions"]}
    pred_inter = {q["id"]: {"value": 100.0} for q in prob["experimental_tasks"]["query_interactions"]}
    pred_sc = {
        q["id"]: {"radial_e1_length_au": 5.0, "radial_e1_velocity_au": 4.2, "trk_sum_rule": 0.71, "trk_expected": 1.0}
        for q in prob["experimental_tasks"]["model_self_consistency_queries"]
    }
    hp = prob["exact_operator_tasks"]["hydrogen"]
    pred_h = {
        "e1_pairs": {q["id"]: float(q["n1"] ** 2) for q in hp["e1_pairs"]},
        "e2_pairs": {q["id"]: float(q["n1"] ** 4) for q in hp["e2_pairs"]},
        "static_pol_ns": {q["id"]: float(q["n"] ** 6) for q in hp["static_pol_ns"]},
        "c6_1s_1s_au": 5.35,  # truncated bound-state sum omitting continuum!
    }

    def fake_op(op):
        return {
            "energies": {q["id"]: -0.5 / ((q["valence_index"] + 2) ** 2) for q in op["energies"]},
            "e1_pairs": {q["id"]: {"radial_e1_length_au": 2.0, "radial_e1_velocity_au": 1.7} for q in op["e1_pairs"]},
            "responses": {
                q["id"]: {"alpha0_au": 100.0, "alpha_sub_au": 110.0, "alpha_imag_au": 90.0, "c3_sp_au": 5.0, "c6_ss_au": 1000.0, "trk_sum_rule": 0.68}
                for q in op["responses"]
            },
        }

    out = {
        "experimental_predictions": {"levels": pred_levels, "transitions": pred_trans, "interactions": pred_inter},
        "self_consistency_predictions": pred_sc,
        "exact_operator_predictions": {
            "hydrogen": pred_h,
            "operators": {op["name"]: fake_op(op) for op in prob["exact_operator_tasks"]["operators"]},
        },
        "synthetic_shift_predictions": {
            "mass_shift_probes": {q["id"]: {"base_binding_energy_cm": 80.0, "shifted_binding_energy_cm": 80.0} for q in prob["synthetic_shift_tasks"]["mass_shift_probes"]},
            "perturbed_operators": {op["name"]: fake_op(op) for op in prob["synthetic_shift_tasks"]["perturbed_operators"]},
            "synthetic_species_queries": {q["id"]: {"binding_energy_cm": 500.0, "energy_cm": 33600.0} for q in prob["synthetic_shift_tasks"]["synthetic_species_queries"]},
        },
    }
    Path(args.output).write_text(json.dumps(out))


if __name__ == "__main__":
    main()
