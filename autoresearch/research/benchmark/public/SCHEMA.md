# Blind-Task Autoresearch Validator Schema (`research/benchmark/public/SCHEMA.md`)

Candidates NEVER see concrete benchmark tasks before the validation stage.
During development, only this schema contract and the 100% synthetic toy fixture
`research/benchmark/public/schema_smoke.json` (used by `--precheck`) are visible.

At validation time (`validate <candidate-dir> --instances dev|holdout`), the validator
loads sealed tasks from an isolated out-of-repo vault, dynamically anonymizes all species
tokens and query IDs, shuffles task ordering, invisibly mixes metamorphic mass-shifted and
synthetic-potential species directly into `experimental_tasks`, and dynamically synthesizes
randomized non-integer-$\nu$ high-$n$ radial tasks.

## Entrypoint
```bash
python solve.py --problem <blind_problem.json> --output <predictions.json>
```

## Input Schema (`--problem`)
- `schema_version`: `"2.0-blind"`
- `run_nonce`: opaque per-run hex token
- `atomic_constants`:
  - `codata_2022`: `{c_m_s, cm_to_GHz, R_inf_cm, m_e_u, hartree_cm}`
  - `species`: `{ "<sp_token>": { Z, class ("alkali"|"divalent"), mass_u, nuclear_spin_I, Ip_cm, R_mu_cm, R_mu_GHz, alpha_d_core_au, alpha_q_core_au, [excited_core_thresholds_cm, core_hfs_GHz] } }`
    - All species keys are opaque per-run tokens (`sp_<8hex>`). Real atoms, mass-shifted twins, and synthetic-potential atoms share this exact schema with zero distinguishing metadata.
- `experimental_tasks`:
  - `training_levels`: list of `{ species, n, l, s, j, [series], energy_cm, binding_energy_cm, uncertainty_cm }`
  - `training_transitions`: list of `{ species, state_i, state_f, frequency_GHz, uncertainty_GHz }`
  - `query_levels`: list of `{ id, species, n, l, s, j, [series] }`
  - `query_transitions`: list of `{ id, species, state_i, state_f }`
  - `query_interactions`: list of `{ id, kind, species, ... }`
  - `model_self_consistency_queries`: list of `{ id, species, state1: {n, l, j}, state2: {n, l, j} }`
- `exact_operator_tasks`:
  - `high_n_radial`: list of general smooth-potential high-$n$ radial tasks (NO separate analytical hydrogen bucket):
    `{ id, z_net, z_c, a1, alpha_d, r_c, nu_approx1, l1, nu_approx2, l2, multipole_k }`
    where $V(r) = -(z_{\mathrm{net}} + z_c e^{-a_1 r})/r - \alpha_d / [2(r^2 + r_c^2)^2]$.
    Each state is the unique regular bound eigenstate ($u(0)=0, u(\infty)=0$) in the unit interval
    around `nu_approx`. Candidate returns `{ "nu1": float, "nu2": float, "radial_rk_abs_au": float }`.
  - `operators`: list of anonymized local and rank-2 nonlocal radial operators (including bare-Coulomb,
    multi-electron, and perturbed twins under opaque names `op_<8hex>`):
    `{ name, is_nonlocal, params, valence_min_energy_au, energies, e1_pairs, responses }`.

## Output Schema (`--output`)
```json
{
  "experimental_predictions": {
    "levels": { "<qid>": { "binding_energy_cm": 123.45, "energy_cm": 33567.35 } },
    "transitions": { "<qid>": { "frequency_GHz": 85.4985 } },
    "interactions": { "<qid>": { "value": 790.0185 } }
  },
  "self_consistency_predictions": {
    "<qid>": {
      "r": [0.01, "..."],
      "H1": [[ "... symmetric N x N matrix in orthonormal radial basis (N <= 400) ..." ]],
      "H2": [[ "... symmetric N x N matrix in orthonormal radial basis (N <= 400) ..." ]],
      "u1": [ "... unit-norm eigenvector of H1 ..." ],
      "u2": [ "... unit-norm eigenvector of H2 ..." ],
      "E1_au": -0.1535,
      "E2_au": -0.0962
    }
  },
  "exact_operator_predictions": {
    "high_n_radial": {
      "<qid>": { "nu1": 148.9382055001, "nu2": 119.9872655326, "radial_rk_abs_au": 26.2871591072 }
    },
    "operators": {
      "<op_token>": {
        "energies": { "<qid>": -0.15 },
        "e1_pairs": { "<qid>": { "radial_e1_length_au": 4.2, "radial_e1_velocity_au": 4.2 } },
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
  }
}
```
Note on `self_consistency_predictions`: the validator NEVER trusts self-reported gauge or TRK numbers.
It independently checks symmetry of `H1`/`H2`, unit normalization, eigenpair residuals `||H u - E u||`,
exact commutator length-vs-velocity equivalence, full-spectrum TRK sum rule against `[[H, r], r]`,
and cross-head binding-energy agreement with `experimental_predictions["levels"]`.
