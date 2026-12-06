# Blind-Task Autoresearch Validator Contract v2 (`research/validator/README.md`)

All concrete `dev` and `holdout` benchmark suites live exclusively in a sealed out-of-repo vault
(`~/.autoresearch_vault/rydberg-end-to-end-precision/`, `chmod 0700`/`0600`, SHA-256 verified).
**Candidates never see concrete benchmark tasks before the validation stage.**

During development, only the abstract contract in `research/benchmark/public/SCHEMA.md` and the
100% synthetic toy smoke fixture `research/benchmark/public/schema_smoke.json` (used by `--precheck`)
exist in the workspace.

## Entrypoint
```bash
python solve.py --problem <blind_problem.json> --output <predictions.json>
```

## Anti-Gaming Defenses Enforced by `validate` (v2)
1. **Per-run cryptographic anonymization & shuffling:** every species becomes an opaque token
   `sp_<8hex>`, every query ID becomes `q_<10hex>`, every operator becomes `op_<8hex>`, and all
   identifying strings (`name`, `core`, `source`, `family`, `parent_species`) are stripped.
2. **Invisible metamorphic & synthetic twins:** mass-shifted twins (shifted `mass_u`, `R_mu_cm`,
   `Ip_cm`, and scaled `training_levels`) and synthetic-potential alkali species are merged invisibly
   into `experimental_tasks`.
3. **No analytical hydrogen bucket:** replaced by dynamically generated smooth-potential high-$n$
   radial tasks (`exact_operator_tasks["high_n_radial"]`, up to $n = 155$) mixing random non-integer
   $\nu$ with anonymized pure-Coulomb + $\epsilon$-perturbed continuity twins verified live via
   two-grid $C^1$ FE-DVR + Chawla-O6 (`< 1e-11`).
4. **Independent validator-side Guard C verification:** candidates export discrete radial matrices
   `{r, H1, H2, u1, u2, E1_au, E2_au}`; the validator independently verifies symmetry, unit norms,
   eigenpair residuals, exact commutator velocity gauge, full-spectrum TRK sum rule against
   `[[H1, r], r] = 1`, and cross-head binding consistency against `experimental_predictions["levels"]`.
5. **Hardened OS Seatbelt sandbox & runtime blockers:** blocks network, `process-fork` (all external
   binaries/subprocesses), vault/fugu/anaconda-envs/repo-secret reads, and banned toolkits (`arc`,
   `pairinteraction`, `mqdtfit`, `rydcalc`, `ampsci`, `fugu`).
6. **Zero ground-truth leakage:** reports return aggregate bucket metrics and generic physical hints
   only (never species names, query IDs, or expected target numbers).

See `research/benchmark/public/SCHEMA.md` for the full JSON schema.
