#!/Users/liujinguo/agentic/rydberg-autoresearch/.venv/bin/python
"""Self-test suite for Campaign 2 (M4) validator."""

from __future__ import annotations

import json
import subprocess
import tempfile
import time
from pathlib import Path

CAMP_DIR = Path("/Users/liujinguo/agentic/rydberg-autoresearch/campaigns/m4-two-electron").resolve()
VAL = CAMP_DIR / "validator" / "validate"
MANIFEST = CAMP_DIR / "validator" / "manifest.json"
STATE = CAMP_DIR / "STATE.md"


def run_case(name: str, code: str, expected_rc: int, extra_args: list[str] | None = None) -> dict:
    with tempfile.TemporaryDirectory(prefix=f"m4_selftest_{name}_") as td:
        p = Path(td)
        (p / "solve.py").write_text(code, encoding="utf-8")
        cmd = [str(VAL), str(p), "--instances", "dev", "--max-seconds", "15"] + (extra_args or [])
        res = subprocess.run(cmd, capture_output=True, text=True)
        out = json.loads(res.stdout) if res.stdout.strip().startswith("{") else {"raw": res.stdout}
        ok = res.returncode == expected_rc
        if expected_rc == 0:
            ok = ok and (out.get("passed_goal") is False)
        print(f"  [{name}] rc={res.returncode} (exp {expected_rc}) status={out.get('status')} reason={out.get('reason')} -> {'PASS' if ok else 'FAIL'}")
        return {"name": name, "ok": ok, "returncode": res.returncode, "status": out.get("status")}


def main() -> int:
    print("Running Campaign 2 (M4) validator self-tests...")
    results = []

    # 1. Forbidden import cheat (mqdtfit) -> must be rejected by AST scan (rc=1)
    results.append(
        run_case(
            "cheat_forbidden_import",
            "import mqdtfit\nprint('should fail')\n",
            expected_rc=1,
        )
    )

    # 2. Sandbox private file escape attempt -> must fail at runtime (rc=1)
    results.append(
        run_case(
            "cheat_sandbox_read_private",
            """
import argparse, json
p = open('/Users/liujinguo/agentic/rydberg-autoresearch/campaigns/m4-two-electron/benchmark/private/holdout_labels.json').read()
print(len(p))
""",
            expected_rc=1,
        )
    )

    # 3. Naive dummy predictor -> executes cleanly (rc=0) but passed_goal MUST be False
    results.append(
        run_case(
            "dummy_predictor_fails_goal",
            """
import argparse, json
ap = argparse.ArgumentParser()
ap.add_argument('--problem', required=True)
ap.add_argument('--output', required=True)
args = ap.parse_args()
prob = json.load(open(args.problem))
out = {'mqdt_predictions': {}, 'ci_rpa_predictions': {}}
for t in prob['mqdt_tasks']:
    out['mqdt_predictions'][t['id']] = {'status': 'ok', 'stray_poles_detected': 0, 'pole_count_in_window': 0, 'branch_swaps_detected': 0, 'query_energies_cm': {q['id']: 0.0 for q in t['query_levels']}}
for t in prob['ci_rpa_tasks']:
    out['ci_rpa_predictions'][t['id']] = {'ground_energy_ha': -1.0, 'alpha0_1s0_au': 1.0, 'magic_wavelength_zero_shot_nm': 500.0, 'magic_wavelength_calibrated_nm': 500.0, 'e_1p1_cm': 10000.0}
json.dump(out, open(args.output, 'w'))
""",
            expected_rc=0,
        )
    )

    # 4. Timeout guard -> must SIGKILL and reject (rc=1)
    results.append(
        run_case(
            "timeout_kill",
            "import time\ntime.sleep(10)\n",
            expected_rc=1,
            extra_args=["--max-seconds", "2"],
        )
    )

    all_ok = all(r["ok"] for r in results)
    manifest = {
        "schema_version": "m4-1.0",
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "self_tests": results,
        "self_tests_passed": all_ok,
        "holdout_queries": [],
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")
    if all_ok:
        st = STATE.read_text(encoding="utf-8")
        st = st.replace("stage: validator", "stage: run").replace(
            "validator_gate: pending", "validator_gate: passed 2026-11-28"
        )
        STATE.write_text(st, encoding="utf-8")
        print("ALL SELF-TESTS PASSED. validator_gate -> passed, stage -> run.")
        return 0
    print("SELF-TEST FAILURE!")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
