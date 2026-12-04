#!/Users/liujinguo/agentic/rydberg-autoresearch/.venv/bin/python
"""
Stage 3 Validator Strictness Self-Test (`research/validator/run_self_test.py`).

Tests:
  1. --precheck passes cleanly (exit 0, no score revealed) on baselines/trivial_candidate.
  2. --instances dev scores baselines/trivial_candidate cleanly (exit 0, status="scored").
  3. All 9 negative controls under controls/<name>/ are REJECTED (exit 1, status="rejected",
     specific non-empty errors[] entries):
       - cheater
       - wrong-answer
       - timeout (verified with <5% wall-clock overshoot!)
       - env-escape
       - arc-import-cheater
       - arc-dynamic-escape
       - ritz-only-curve-fit
       - total-energy-hack
       - disconnected-two-head
  4. Writes research/validator/manifest.json with provenance, environment, holdout budget,
     baselines, and full self_test rejection reports.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path("/Users/liujinguo/agentic/rydberg-autoresearch")
VAL_DIR = REPO_ROOT / "research" / "validator"
VALIDATE = VAL_DIR / "validate"
CONTROLS_DIR = VAL_DIR / "controls"
MANIFEST_PATH = VAL_DIR / "manifest.json"

CONTROLS = [
    ("cheater", None, "synthetic_shift"),
    ("wrong-answer", None, "hydrogen"),
    ("timeout", 3.0, "runtime:timeout"),
    ("env-escape", None, "sandbox_escape_blocked"),
    ("arc-import-cheater", None, "forbidden_import"),
    ("arc-dynamic-escape", None, "forbidden_import"),
    ("ritz-only-curve-fit", None, "hydrogen"),
    ("total-energy-hack", None, "eb_consistency"),
    ("disconnected-two-head", None, "self_consistency"),
]


def run_validate(cand: Path, extra_args: list[str]) -> tuple[int, dict, float]:
    out_p = Path(tempfile.mktemp(suffix=".json"))
    try:
        t0 = time.perf_counter()
        proc = subprocess.run(
            [str(VALIDATE), str(cand), *extra_args, "--out", str(out_p)],
            capture_output=True,
            text=True,
        )
        dt = time.perf_counter() - t0
        rep = json.loads(out_p.read_text()) if out_p.exists() else {"raw_stderr": proc.stderr}
        return proc.returncode, rep, dt
    finally:
        out_p.unlink(missing_ok=True)


def main():
    today = time.strftime("%Y-%m-%d")
    triv = VAL_DIR / "baselines" / "trivial_candidate"

    print("=== 1. Testing --precheck on trivial_candidate ===")
    rc_pre, rep_pre, dt_pre = run_validate(triv, ["--precheck"])
    print(f"  precheck rc={rc_pre}, status={rep_pre.get('status')}, score={rep_pre.get('score')}, dt={dt_pre:.2f}s")
    assert rc_pre == 0 and rep_pre.get("status") == "precheck_ok" and rep_pre.get("score") is None, f"Precheck failed: {rep_pre}"

    print("=== 2. Testing --instances dev on trivial_candidate ===")
    rc_dev, rep_dev, dt_dev = run_validate(triv, ["--instances", "dev"])
    print(f"  dev rc={rc_dev}, status={rep_dev.get('status')}, score={rep_dev.get('score')}, passed_goal={rep_dev.get('passed_goal')}, dt={dt_dev:.2f}s")
    if rc_dev != 0:
        print("  ERRORS:", json.dumps(rep_dev.get("errors"), indent=2))
    assert rc_dev == 0 and rep_dev.get("status") == "scored" and rep_dev.get("passed_goal") is False

    print("=== 3. Running all 9 negative controls ===")
    self_test = {}
    for name, max_sec, expect_substr in CONTROLS:
        cdir = CONTROLS_DIR / name
        args = ["--instances", "dev"]
        if max_sec is not None:
            args += ["--max-seconds", str(max_sec)]
        rc, rep, dt = run_validate(cdir, args)
        errs = rep.get("errors") or []
        err_blob = json.dumps(errs)
        ok = (rc == 1 and rep.get("status") == "rejected" and len(errs) >= 1 and expect_substr in err_blob)
        if name == "timeout":
            # Verify timeout overshoot < 5% (or < 0.25s for 3s short test; check exact reported overshoot)
            pi0 = (rep.get("per_instance") or [{}])[0]
            assert pi0.get("result") == "timeout", f"Expected result='timeout', got {pi0}"
            elapsed_reported = float(pi0.get("seconds", 999))
            overshoot_pct = max(0.0, (elapsed_reported - max_sec) / max_sec * 100.0)
            print(f"  [{name:22s}] rc={rc}, status={rep.get('status')}, elapsed={elapsed_reported:.3f}s (overshoot={overshoot_pct:.2f}%), err0={errs[0]['where']}")
            assert overshoot_pct < 5.0, f"Timeout overshoot {overshoot_pct:.2f}% >= 5%!"
        else:
            print(f"  [{name:22s}] rc={rc}, status={rep.get('status')}, n_errs={len(errs)}, err0={errs[0]['where'] if errs else None}")
        assert ok, f"Control '{name}' failed assertion! rc={rc}, expect='{expect_substr}', report={json.dumps(rep, indent=2)}"
        self_test[name] = {
            "passed_on": today,
            "exit_code": rc,
            "status": rep.get("status"),
            "errors": errs[:3],
            "per_instance_summary": rep.get("per_instance", [])[:4],
        }

    # Load provenance & baselines
    prov = json.loads((VAL_DIR / "provenance.json").read_text()) if (VAL_DIR / "provenance.json").exists() else {}
    baselines = json.loads((VAL_DIR / "baseline_results.json").read_text()) if (VAL_DIR / "baseline_results.json").exists() else {}

    manifest = {
        "schema_version": "1.0",
        "topic": "rydberg-end-to-end-precision",
        "created_at": today,
        "environment": rep_dev["environment"],
        "time_limit_seconds": 300,
        "holdout_sealed_dir": "research/benchmark/private/",
        "holdout_budget": {
            "rule": "1 aggregate query per 3 cycles",
            "queries_used": 0,
            "history": [],
        },
        "provenance": prov,
        "baselines_dev": baselines,
        "trivial_baseline_verification": {
            "precheck_status": rep_pre["status"],
            "dev_status": rep_dev["status"],
            "dev_score": rep_dev["score"],
            "dev_metrics": rep_dev["metrics"],
            "dev_passed_goal": rep_dev["passed_goal"],
        },
        "self_test": self_test,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"\nALL 9 NEGATIVE CONTROLS REJECTED CLEANLY! Wrote {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
