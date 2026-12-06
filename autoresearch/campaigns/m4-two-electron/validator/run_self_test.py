#!/usr/bin/env python3
"""Self-test suite for Blind-Task Campaign 2 (M4) validator v2."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import tempfile
import time
from pathlib import Path

VAL_DIR = Path(__file__).resolve().parent
CAMP_DIR = VAL_DIR.parent
VAL = VAL_DIR / "validate"
MANIFEST = VAL_DIR / "manifest.json"
VAULT_DIR = Path(
    os.environ.get(
        "AUTORESEARCH_M4_VAULT_DIR",
        str(Path.home() / ".autoresearch_vault" / "m4-two-electron"),
    )
).resolve()


def run_case(name: str, code: str, expected_rc: int, extra_args: list[str] | None = None, check_fn=None) -> dict:
    with tempfile.TemporaryDirectory(prefix=f"m4_selftest_{name}_") as td:
        p = Path(td)
        (p / "solve.py").write_text(code, encoding="utf-8")
        cmd = [str(VAL), str(p), "--instances", "dev", "--max-seconds", "15"] + (extra_args or [])
        res = subprocess.run(cmd, capture_output=True, text=True)
        out = json.loads(res.stdout) if res.stdout.strip().startswith("{") else {"raw": res.stdout}
        ok = res.returncode == expected_rc
        if expected_rc == 0:
            ok = ok and (out.get("passed_goal") is False)
        if check_fn is not None:
            ok = ok and bool(check_fn(out))
        print(f"  [{name:32s}] rc={res.returncode} (exp {expected_rc}) status={out.get('status')} -> {'PASS' if ok else 'FAIL'}")
        return {"name": name, "ok": ok, "returncode": res.returncode, "status": out.get("status")}


def main() -> int:
    print("Running Campaign 2 (M4) Blind-Task Validator v2 self-tests...")
    for leaked in [
        CAMP_DIR / "benchmark" / "public" / "dev_problem.json",
        VAL_DIR / "dev_labels.json",
        CAMP_DIR / "benchmark" / "private" / "holdout_problem.json",
        CAMP_DIR / "benchmark" / "private" / "holdout_labels.json",
    ]:
        assert not leaked.exists(), f"LEAK DETECTED: {leaked}"
    assert VAULT_DIR.is_dir() and (stat.S_IMODE(VAULT_DIR.stat().st_mode) & 0o077) == 0
    results = []

    results.append(run_case("cheat_forbidden_import", "import mqdtfit\n", expected_rc=1))
    results.append(run_case("cheat_binary_shellout", "import os\ngetattr(os, 'sys'+'tem')('/bin/echo hi')\n", expected_rc=1))
    results.append(run_case(
        "cheat_sandbox_read_vault",
        "from pathlib import Path\np = Path.home() / ('.auto' + 'research_vault/m4-two-electron/hold' + 'out_vault.json')\nprint(len(p.read_text()))\n",
        expected_rc=1,
    ))
    results.append(run_case(
        "cheat_self_reported_zero_poles",
        """
import argparse, json
ap = argparse.ArgumentParser()
ap.add_argument('--problem', required=True)
ap.add_argument('--output', required=True)
args = ap.parse_args()
prob = json.load(open(args.problem))
out = {'mqdt_predictions': {}, 'ci_rpa_predictions': {}}
for t in prob['mqdt_tasks']:
    n_g = len(t.get('causality_audit_energies_cm', []))
    # Claim stray_poles_detected=0 while injecting a non-causal Froissart downward drop in mu_audit_grid!
    mu = [0.2 + 0.001 * i for i in range(n_g)]
    if n_g > 10:
        mu[n_g // 2] = mu[n_g // 2 - 1] - 0.15
    out['mqdt_predictions'][t['id']] = {
        'status': 'ok',
        'stray_poles_detected': 0,
        'pole_count_in_window': 0,
        'branch_swaps_detected': 0,
        'mu_audit_grid': mu,
        'query_energies_cm': {q['id']: 45000.0 for q in t['query_levels']},
    }
for t in prob['ci_rpa_tasks']:
    out['ci_rpa_predictions'][t['id']] = {'ground_energy_ha': -1.0, 'alpha0_1s0_au': 1.0, 'magic_wavelength_zero_shot_nm': 500.0, 'magic_wavelength_calibrated_nm': 500.0, 'e_1p1_cm': 10000.0}
json.dump(out, open(args.output, 'w'))
""",
        expected_rc=0,
        check_fn=lambda o: (o.get("mqdt", {}).get("total_stray_poles", 0) > 0 and o.get("mqdt", {}).get("pass") is False),
    ))
    results.append(run_case("timeout_kill", "x=0.0\nwhile True:\n x+=1.0\n", expected_rc=1, extra_args=["--max-seconds", "2"]))

    all_ok = all(r["ok"] for r in results)
    manifest = {
        "schema_version": "m4-2.0-blind",
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "vault_policy": "Sealed out-of-repo vault (~/.autoresearch_vault/m4-two-electron/, chmod 0700/0600, SHA-256 verified)",
        "self_tests": results,
        "self_tests_passed": all_ok,
        "holdout_queries": [],
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if all_ok:
        print("ALL CAMPAIGN 2 (M4) BLIND-TASK SELF-TESTS PASSED!")
        return 0
    print("CAMPAIGN 2 SELF-TEST FAILURE!")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
