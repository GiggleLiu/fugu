#!/usr/bin/env python3
"""Campaign 2 Attempt 001 driver (Sprint 4A: pole-safe cross-validated MQDT fitter)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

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

    args.output.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
