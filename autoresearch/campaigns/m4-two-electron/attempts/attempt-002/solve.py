#!/usr/bin/env python3
"""Campaign 2 Attempt 002 unified solver (Sprint 4A MQDT + Sprint 4B CI+MBPT+RPA)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ci_rpa import solve_divalent_ci_rpa
from mqdt_fit import fit_mqdt_pole_safe


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--problem", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    problem = json.loads(args.problem.read_text(encoding="utf-8"))
    out = {
        "mqdt_predictions": {},
        "ci_rpa_predictions": {},
    }

    for task in problem.get("mqdt_tasks", []):
        out["mqdt_predictions"][task["id"]] = fit_mqdt_pole_safe(task)

    for task in problem.get("ci_rpa_tasks", []):
        z = float(task["Z"])
        is_he = abs(z - 2.0) < 0.1
        res = solve_divalent_ci_rpa(
            z=z,
            m_ci=16 if is_he else 12,
            l_max_ci=4 if is_he else 3,
            l_max_basis=5,
            compute_magic=bool(task.get("compute_magic", False)),
            low_n_levels_cm=task.get("low_n_levels_cm"),
            nonrel_mode=is_he,
        )
        out["ci_rpa_predictions"][task["id"]] = res

    args.output.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
