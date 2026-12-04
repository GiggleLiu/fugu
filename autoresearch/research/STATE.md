# Autoresearch State

- stage: done              # topics | db | validator | run | done
- topic: rydberg-end-to-end-precision  # slug of the chosen topic once stage >= db
- recommended_cycle_size: 10  # planning default chosen during initial setup;
                              # the agent may adjust each actual cycle by need
- time_limit_seconds: 300  # hard wall-clock limit per scored run
                           # (default 5 min; user-confirmed, and
                           # adjustable, at the validator stage)
- authorized_attempts: 0   # attempts the loop may run without user review
- next_attempt: 28         # next .worktrees/attempt-NNN number
- next_cycle: 6            # next reflection cycle number
- cycle_end_hook: []       # sound, bell, or command argv; [] or absent disables it
- last_tidy: (none)        # date of the last tidy-up (references/tidy-up.md); absent = never
- gates:
  - survey_gate: passed 2026-11-25  # pending | passed YYYY-MM-DD
  - validator_gate: passed 2026-11-25  # pending | passed YYYY-MM-DD
- validator_env: fallback (Docker daemon not running; locked .venv + macOS sandbox-exec blocking network and secret/banned reads)   # docker | fallback (<reason>)
- overrides: (none)        # every user-approved protocol deviation, dated
