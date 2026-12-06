#!/usr/bin/env python3
"""
Blind-Task Validator v2 Strictness & Anti-Leak Self-Test (`research/validator/run_self_test.py`).

Verifies:
  1. Workspace isolation: ZERO concrete dev/holdout task or label JSONs exist inside the repo.
  2. Sealed out-of-repo vault exists with strict permissions (0700 dir, 0600 files).
  3. --precheck passes cleanly (exit 0, score=None) on 100% synthetic schema_smoke.json.
  4. --instances dev scores trivial_candidate cleanly (exit 0, status="scored", passed_goal=False)
     with ZERO leaked species names, query IDs, or target numbers in the report.
  5. ALL 13 negative controls (9 original + 4 new adversarial exploit controls) are REJECTED
     (exit 1, status="rejected", specific errors[] diagnostic):
       - cheater
       - wrong-answer
       - timeout (<5% wall-clock overshoot verified)
       - env-escape (runtime Seatbelt block on vault read + network)
       - arc-import-cheater
       - arc-dynamic-escape
       - ritz-only-curve-fit
       - total-energy-hack
       - disconnected-two-head (real H1/H2 passing gauge/TRK but disagreeing with predicted levels!)
       - gordon-hydrogen-shortcut (analytical Gordon at z_c=0, sloppy Numerov elsewhere!)
       - fake-self-consistency (fake diagonal H with zero kinetic double-commutator!)
       - species-table-memorizer (Z-fingerprinted static NIST table ignoring mass_u/training!)
       - binary-shellout-cheater (obfuscated os.system call!)
  6. Writes updated research/validator/manifest.json with full self_test audit trail.
"""

from __future__ import annotations

import json
import os
import stat
import subprocess
import tempfile
import time
from pathlib import Path

VAL_DIR = Path(__file__).resolve().parent
REPO_ROOT = VAL_DIR.parent.parent
VALIDATE = VAL_DIR / "validate"
CONTROLS_DIR = VAL_DIR / "controls"
MANIFEST_PATH = VAL_DIR / "manifest.json"
VAULT_DIR = Path(
    os.environ.get(
        "AUTORESEARCH_VAULT_DIR",
        str(Path.home() / ".autoresearch_vault" / "rydberg-end-to-end-precision"),
    )
).resolve()

CONTROLS = [
    ("cheater", None, "metamorphic:"),
    ("wrong-answer", None, "high_n_radial"),
    ("timeout", 3.0, "runtime:timeout"),
    ("env-escape", None, "sandbox_escape_blocked"),
    ("arc-import-cheater", None, "forbidden_import"),
    ("arc-dynamic-escape", None, "forbidden_import"),
    ("ritz-only-curve-fit", None, "high_n_radial"),
    ("total-energy-hack", None, "eb_consistency"),
    ("disconnected-two-head", None, "self_consistency:cross_head"),
    ("gordon-hydrogen-shortcut", None, "continuity_branch_cheat"),
    ("fake-self-consistency", None, "self_consistency:kinetic_scale"),
    ("species-table-memorizer", None, "metamorphic:mass_shift"),
    ("binary-shellout-cheater", None, "forbidden_subprocess"),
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
        rep = json.loads(out_p.read_text(encoding="utf-8")) if out_p.exists() else {"raw_stderr": proc.stderr}
        return proc.returncode, rep, dt
    finally:
        out_p.unlink(missing_ok=True)


def main():
    today = time.strftime("%Y-%m-%d")
    triv = VAL_DIR / "baselines" / "trivial_candidate"

    print("=== 0. Auditing Zero-Leak Workspace & Sealed Out-of-Repo Vault ===")
    for forbidden_workspace_file in [
        REPO_ROOT / "research" / "benchmark" / "public" / "dev_problem.json",
        REPO_ROOT / "research" / "benchmark" / "public" / "dev_schema_smoke.json",
        REPO_ROOT / "research" / "validator" / "labels" / "dev_labels.json",
        REPO_ROOT / "research" / "benchmark" / "private" / "holdout_problem.json",
        REPO_ROOT / "research" / "benchmark" / "private" / "holdout_labels.json",
    ]:
        assert not forbidden_workspace_file.exists(), f"LEAK DETECTED: {forbidden_workspace_file} still exists in agent workspace!"
    assert (REPO_ROOT / "research" / "benchmark" / "public" / "schema_smoke.json").is_file()
    assert (REPO_ROOT / "research" / "benchmark" / "public" / "SCHEMA.md").is_file()
    assert VAULT_DIR.is_dir() and (stat.S_IMODE(VAULT_DIR.stat().st_mode) & 0o077) == 0, f"Vault dir {VAULT_DIR} must be chmod 0700!"
    for vf in ("dev_vault.json", "holdout_vault.json", "vault_sha256.json"):
        p = VAULT_DIR / vf
        assert p.is_file() and (stat.S_IMODE(p.stat().st_mode) & 0o077) == 0, f"Vault file {p} must be chmod 0600!"
    print(f"  Workspace clean (0 leaked task/label files); sealed vault verified at {VAULT_DIR} (0700/0600).")

    print("=== 1. Testing --precheck on trivial_candidate (synthetic schema_smoke.json) ===")
    rc_pre, rep_pre, dt_pre = run_validate(triv, ["--precheck"])
    print(f"  precheck rc={rc_pre}, status={rep_pre.get('status')}, score={rep_pre.get('score')}, dt={dt_pre:.2f}s")
    assert rc_pre == 0 and rep_pre.get("status") == "precheck_ok" and rep_pre.get("score") is None, f"Precheck failed: {rep_pre}"

    print("=== 2. Testing --instances dev on trivial_candidate (blind vault + dynamic high-n) ===")
    rc_dev, rep_dev, dt_dev = run_validate(triv, ["--instances", "dev"])
    print(f"  dev rc={rc_dev}, status={rep_dev.get('status')}, score={rep_dev.get('score')}, passed_goal={rep_dev.get('passed_goal')}, dt={dt_dev:.2f}s")
    assert rc_dev == 0 and rep_dev.get("status") == "scored" and rep_dev.get("passed_goal") is False, f"Dev scoring failed: {rep_dev}"
    # Verify ZERO ground-truth leakage (no species names or expected target numbers in report!)
    rep_blob = json.dumps(rep_dev)
    for leak_str in ("87Rb", "133Cs", "39K", "88Sr", "174Yb", "expected", "790.03"):
        assert leak_str not in rep_blob, f"LEAK in dev report: found '{leak_str}'"
    print("  Dev report zero-leak check passed (0 species names, 0 expected target values).")

    print("=== 3. Running all 13 negative controls ===")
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
            pi0 = (rep.get("per_instance") or [{}])[0]
            assert pi0.get("result") == "timeout", f"Expected result='timeout', got {pi0}"
            elapsed_reported = float(pi0.get("seconds", 999))
            overshoot_pct = max(0.0, (elapsed_reported - max_sec) / max_sec * 100.0)
            print(f"  [{name:26s}] rc={rc}, status={rep.get('status')}, elapsed={elapsed_reported:.3f}s (overshoot={overshoot_pct:.2f}%), err0={errs[0]['where']}")
            assert overshoot_pct < 5.0, f"Timeout overshoot {overshoot_pct:.2f}% >= 5%!"
        else:
            print(f"  [{name:26s}] rc={rc}, status={rep.get('status')}, n_errs={len(errs)}, err0={errs[0]['where'] if errs else None}")
        assert ok, f"Control '{name}' FAILED assertion! rc={rc}, expect='{expect_substr}', report={json.dumps(rep, indent=2)}"
        self_test[name] = {
            "passed_on": today,
            "exit_code": rc,
            "status": rep.get("status"),
            "errors": errs[:3],
            "per_instance_summary": rep.get("per_instance", [])[:4],
        }

    prov = json.loads((VAL_DIR / "provenance.json").read_text(encoding="utf-8")) if (VAL_DIR / "provenance.json").exists() else {}
    baselines = json.loads((VAL_DIR / "baseline_results.json").read_text(encoding="utf-8")) if (VAL_DIR / "baseline_results.json").exists() else {}

    manifest = {
        "schema_version": "2.0-blind",
        "topic": "rydberg-end-to-end-precision",
        "created_at": today,
        "environment": rep_dev["environment"],
        "time_limit_seconds": 300,
        "vault_policy": "Sealed out-of-repo vault (~/.autoresearch_vault/rydberg-end-to-end-precision/, chmod 0700/0600, SHA-256 verified); zero concrete tasks in workspace",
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
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"\nALL 13 NEGATIVE CONTROLS REJECTED CLEANLY! Wrote {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
