# Autoresearch State (Campaign 2: Milestone M4 Two-Electron Frontier)

- stage: promoted
- topic: m4-two-electron-mqdt-and-ci-rpa
- recommended_cycle_size: 10
- time_limit_seconds: 300
- authorized_attempts: 20
- next_attempt: 8
- next_cycle: 2
- promoted_attempt: attempt-007
- promoted_target: fugu v0.5.0 (#7, #8)
- cycle_end_hook: []
- last_tidy: (none)
- gates:
  - survey_gate: passed 2026-11-28  # inherited from Campaign 1 .knowledge/ and research/INSIGHTS.md
  - validator_gate: passed 2026-11-28
- validator_env: fallback (macOS sandbox-exec + locked .venv blocking network, private/, research/, third_party/, and forbidden imports)
- overrides: (none)
