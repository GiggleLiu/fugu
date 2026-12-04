# Validator Candidate Contract (`research/validator/README.md`)

Every candidate solver directory `<candidate-dir>` must contain `solve.py` accepting:

```bash
python solve.py --problem <problem.json> --output <predictions.json>
```

## Rules enforced by `validate`
- Zero imports of `arc`, `pairinteraction`, `mqdtfit`, or `rydcalc` (blocked statically via AST scan, dynamically via `sys.meta_path`, and at the OS level via macOS `sandbox-exec`).
- Zero network access and zero filesystem reads outside `<candidate-dir>` and `--problem`.
- Wall-clock runtime strictly `<= 300 s` (hard process-group `SIGKILL`).

## Input schema (`--problem`)
- `atomic_constants`: CODATA 2022 constants + `species` metadata (`Z`, `class`, `core`, `mass_u`, `nuclear_spin_I`, `R_mu_cm`, `R_mu_GHz`, `Ip_cm`, `alpha_d_core_au`, `alpha_q_core_au`, divalent `excited_core_thresholds_cm`, `core_hfs_GHz`, optional `parent_species`).
- `experimental_tasks`:
  - `training_levels`, `training_transitions`: strictly bounded visible training split.
  - `query_levels`: list of `{id, family, species, n, l, s, j, series?}`.
  - `query_transitions`: list of `{id, family, species, state_i, state_f}`.
  - `query_interactions`: list of `{id, family, kind, species, ...}`.
  - `model_self_consistency_queries`: list of `{id, species, state1, state2}`.
- `exact_operator_tasks`:
  - `hydrogen`: `{e1_pairs, e2_pairs, static_pol_ns, include_c6_1s}` up to $n = 150$.
  - `operators`: list of local and rank-2 nonlocal radial benchmark operators (`params`, `valence_min_energy_au`, `energies`, `e1_pairs`, `responses`).
- `synthetic_shift_tasks`:
  - `mass_shift_probes`: `{id, base_species, shifted_species, n, l, s, j}`.
  - `perturbed_operators`: list of perturbed synthetic operators (same schema as `exact_operator_tasks.operators`).
  - `synthetic_species_queries`: held-out levels of synthetic alkali species whose training levels appear in `training_levels`.

## Output schema (`--output`)
```json
{
  "experimental_predictions": {
    "levels": {"<qid>": {"binding_energy_cm": 123.45, "energy_cm": 33567.35}},
    "transitions": {"<qid>": {"frequency_GHz": 85.4985}},
    "interactions": {"<qid>": {"value": 790.0185}}
  },
  "self_consistency_predictions": {
    "<qid>": {
      "radial_e1_length_au": 12.34,
      "radial_e1_velocity_au": 12.34,
      "trk_sum_rule": 1.0,
      "trk_expected": 1.0
    }
  },
  "exact_operator_predictions": {
    "hydrogen": {
      "e1_pairs": {"<qid>": 1.290266},
      "e2_pairs": {"<qid>": 0.9384},
      "static_pol_ns": {"<qid>": 4.5},
      "c6_1s_1s_au": 6.4990267054058
    },
    "operators": {
      "<op_name>": {
        "energies": {"<qid>": -0.15},
        "e1_pairs": {"<qid>": {"radial_e1_length_au": 4.2, "radial_e1_velocity_au": 4.2}},
        "responses": {
          "<qid>": {
            "alpha0_au": 300.0,
            "alpha_sub_au": 320.0,
            "alpha_imag_au": 210.0,
            "c3_sp_au": 6.0,
            "c6_ss_au": 4500.0,
            "trk_sum_rule": 1.0
          }
        }
      }
    }
  },
  "synthetic_shift_predictions": {
    "mass_shift_probes": {"<qid>": {"base_binding_energy_cm": 80.0, "shifted_binding_energy_cm": 79.91}},
    "perturbed_operators": {"<op_name>": "...same schema as operators..."},
    "synthetic_species_queries": {"<qid>": {"binding_energy_cm": 450.0, "energy_cm": 33650.0}}
  }
}
```
