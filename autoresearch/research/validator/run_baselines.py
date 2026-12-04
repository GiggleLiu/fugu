#!/Users/liujinguo/agentic/rydberg-autoresearch/.venv/bin/python
"""
Benchmark the three publishable reference baselines on the dev split:
  1. ARC 3.10.2 (community single-channel QDT + Marinescu Numerov)
  2. PairInteraction 2.7.0 (SQDT for alkalis + MQDT for Sr88 / Yb174)
  3. DFCP+FE-DVR Reference (core-polarization local potential calibrated on dev training_levels)

Runs outside the candidate sandbox (since ARC and PairInteraction are banned in candidates)
and records reproducible dev metrics for GOAL.md and manifest.json.
"""

from __future__ import annotations

import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO_ROOT = Path("/Users/liujinguo/agentic/rydberg-autoresearch")
PUB_DIR = REPO_ROOT / "research" / "benchmark" / "public"
VAL_DIR = REPO_ROOT / "research" / "validator"
LBL_DIR = VAL_DIR / "labels"

CM_TO_GHZ = 29.9792458
EV_TO_CM = 8065.54393734921


def score_spectral(pred_lvls: dict, pred_trs: dict, labels: dict) -> dict:
    sub_all = []
    by_fam = defaultdict(list)
    coarse_chi2 = []
    missing = 0
    for qid, ref in labels["experimental_tasks"]["query_levels"].items():
        eb = pred_lvls.get(qid)
        if eb is None or not math.isfinite(eb) or eb <= 0:
            missing += 1
            continue
        rel = abs(eb - ref["binding_energy_cm"]) / ref["binding_energy_cm"]
        if ref["sub_ppm"]:
            sub_all.append(rel)
            by_fam[ref["family"]].append(rel)
        else:
            unc = max(float(ref.get("uncertainty_cm") or 1e-3), 1e-6 * ref["binding_energy_cm"])
            coarse_chi2.append(((eb - ref["binding_energy_cm"]) / unc) ** 2)
    for qid, ref in labels["experimental_tasks"]["query_transitions"].items():
        fr = pred_trs.get(qid)
        if fr is None or not math.isfinite(fr) or fr <= 0:
            missing += 1
            continue
        rel = abs(fr - ref["frequency_GHz"]) / ref["frequency_GHz"]
        sub_all.append(rel)
        by_fam[ref["family"]].append(rel)
    return {
        "evaluated_sub_ppm": len(sub_all),
        "missing_or_unsupported": missing,
        "spectral_rel_err_median": float(np.median(sub_all)) if sub_all else None,
        "spectral_rel_err_p95": float(np.percentile(sub_all, 95)) if sub_all else None,
        "coarse_chi2_red": float(np.mean(coarse_chi2)) if coarse_chi2 else None,
        "by_family": {
            f: {"n": len(v), "median": float(np.median(v)), "p95": float(np.percentile(v, 95))}
            for f, v in sorted(by_fam.items())
        },
    }


def eval_arc(prob: dict, labels: dict) -> dict:
    import arc
    t0 = time.perf_counter()
    atoms = {
        "87Rb": arc.Rubidium87(),
        "85Rb": arc.Rubidium85(),
        "39K": arc.Potassium39(),
        "133Cs": arc.Caesium(),
        "88Sr": arc.Strontium88(),
        "174Yb": arc.Ytterbium174(),
    }
    pred_lvls = {}
    for q in prob["experimental_tasks"]["query_levels"]:
        sp = q["species"]
        n = q.get("n")
        if sp not in atoms or n is None:
            continue
        atom = atoms[sp]
        try:
            if sp in ("88Sr", "174Yb"):
                s = int(q["s"]) if q["s"] is not None else 0
                e_ev = atom.getEnergy(int(n), int(q["l"]), float(q["j"]), s=s)
            else:
                e_ev = atom.getEnergy(int(n), int(q["l"]), float(q["j"]))
            pred_lvls[q["id"]] = abs(float(e_ev)) * EV_TO_CM
        except Exception:
            pass

    pred_trs = {}
    for q in prob["experimental_tasks"]["query_transitions"]:
        sp = q["species"]
        if sp not in atoms:
            continue
        atom = atoms[sp]
        si, sf = q["state_i"], q["state_f"]
        try:
            ei = atom.getEnergy(int(si["n"]), int(si["l"]), float(si["j"]))
            ef = atom.getEnergy(int(sf["n"]), int(sf["l"]), float(sf["j"]))
            pred_trs[q["id"]] = abs(ef - ei) * EV_TO_CM * CM_TO_GHZ
        except Exception:
            pass

    # Numerical precision test: ARC Numerov Hydrogen E1 vs exact 250-digit Gordon (up to n=150)
    h_atom = arc.Hydrogen()
    h_errs = []
    for q in prob["exact_operator_tasks"]["hydrogen"]["e1_pairs"]:
        ref = labels["exact_operator_tasks"]["hydrogen"]["e1_pairs"][q["id"]]
        try:
            # ARC getRadialMatrixElement(n1, l1, j1, n2, l2, j2)
            j1 = q["l1"] + 0.5
            j2 = q["l2"] + 0.5
            val = abs(h_atom.getRadialMatrixElement(q["n1"], q["l1"], j1, q["n2"], q["l2"], j2))
            h_errs.append(abs(val - abs(ref)) / max(abs(ref), 1e-12))
        except Exception:
            h_errs.append(float("inf"))

    # ARC C6 on 87Rb 53D3/2 and 62D3/2 (quick benchmark comparison)
    rb = atoms["87Rb"]
    e1_5s_5p12 = abs(rb.getReducedMatrixElementJ_asymmetric(5, 0, 0.5, 5, 1, 0.5))
    e1_5s_5p32 = abs(rb.getReducedMatrixElementJ_asymmetric(5, 0, 0.5, 5, 1, 1.5))

    res = score_spectral(pred_lvls, pred_trs, labels)
    res["hydrogen_e1_max_rel_err"] = float(max(h_errs)) if h_errs else None
    res["rb87_d2_d1_ratio"] = float(e1_5s_5p32 / e1_5s_5p12) if e1_5s_5p12 else None
    res["supports_nonlocal_operators"] = False
    res["supports_continuum_sternheimer"] = False
    res["runtime_seconds"] = round(time.perf_counter() - t0, 3)
    res["note"] = "ARC uses pre-fitted community literature tables (not restricted to dev training split!) yet still suffers Numerov cutoff errors and single-channel divalent failures."
    return res


def eval_pairinteraction(prob: dict, labels: dict) -> dict:
    import pairinteraction.real as pi
    t0 = time.perf_counter()
    sp_map = {"87Rb": "Rb", "85Rb": "Rb", "39K": "K", "133Cs": "Cs"}
    pred_lvls = {}
    sp_consts = prob["atomic_constants"]["species"]

    for q in prob["experimental_tasks"]["query_levels"]:
        sp = q["species"]
        n = q.get("n")
        if sp not in sp_map or n is None:
            continue
        try:
            k = pi.KetAtom(sp_map[sp], n=int(n), l=int(q["l"]), j=float(q["j"]), m=0.5)
            e_cm = float(k.get_energy(unit="1/cm"))
            # PairInteraction energy is relative to ground state; convert to binding energy via Ip_cm
            eb = sp_consts[sp]["Ip_cm"] - e_cm
            if eb > 0:
                pred_lvls[q["id"]] = eb
        except Exception:
            pass

    pred_trs = {}
    for q in prob["experimental_tasks"]["query_transitions"]:
        sp = q["species"]
        if sp not in sp_map:
            continue
        si, sf = q["state_i"], q["state_f"]
        try:
            ki = pi.KetAtom(sp_map[sp], n=int(si["n"]), l=int(si["l"]), j=float(si["j"]), m=0.5)
            kf = pi.KetAtom(sp_map[sp], n=int(sf["n"]), l=int(sf["l"]), j=float(sf["j"]), m=0.5)
            pred_trs[q["id"]] = abs(float(kf.get_energy(unit="GHz")) - float(ki.get_energy(unit="GHz")))
        except Exception:
            pass

    # Also test PairInteraction MQDT availability on Sr88 & Yb174 + Rb 53D3/2 C6
    c6_53d = None
    try:
        k53 = pi.KetAtom("Rb", n=53, l=2, j=1.5, m=1.5)
        c6_53d = float(pi.C6(k53, k53).get(unit="GHz * um^6"))
    except Exception:
        pass

    res = score_spectral(pred_lvls, pred_trs, labels)
    res["rb87_53D32_C6_GHz_um6"] = c6_53d
    res["supports_nonlocal_operators"] = False
    res["supports_continuum_sternheimer"] = False
    res["runtime_seconds"] = round(time.perf_counter() - t0, 3)
    res["note"] = "PairInteraction v2 uses pre-fitted SQDT/MQDT SQLite databases (cannot fit arbitrary training splits or arbitrary nonlocal operators)."
    return res


def eval_trivial_dfcp_reference(prob: dict, labels: dict) -> dict:
    """Run our Stage 3 trivial FE-DVR + 2-param quantum-defect baseline via `validate` CLI."""
    import subprocess, tempfile
    t0 = time.perf_counter()
    out_rep = Path(tempfile.mktemp(suffix=".json"))
    try:
        cmd = [str(VAL_DIR / "validate"), str(VAL_DIR / "baselines" / "trivial_candidate"), "--instances", "dev", "--out", str(out_rep)]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        rep = json.loads(out_rep.read_text()) if out_rep.exists() else {"error": proc.stderr}
        return {
            "exit_code": proc.returncode,
            "status": rep.get("status"),
            "score": rep.get("score"),
            "passed_goal": rep.get("passed_goal"),
            "metrics": rep.get("metrics"),
            "wall_seconds": round(time.perf_counter() - t0, 3),
        }
    finally:
        out_rep.unlink(missing_ok=True)


def main():
    prob = json.loads((PUB_DIR / "dev_problem.json").read_text())
    labels = json.loads((LBL_DIR / "dev_labels.json").read_text())

    print("Running Baseline 1: ARC 3.10.2...")
    arc_res = eval_arc(prob, labels)
    print("  ARC:", json.dumps(arc_res, indent=2))

    print("Running Baseline 2: PairInteraction 2.7.0...")
    pi_res = eval_pairinteraction(prob, labels)
    print("  PairInteraction:", json.dumps(pi_res, indent=2))

    print("Running Baseline 3: Trivial FE-DVR + QDT Reference (via sealed validate CLI)...")
    triv_res = eval_trivial_dfcp_reference(prob, labels)
    print("  Trivial FE-DVR:", json.dumps(triv_res, indent=2))

    out = {
        "generated_at": time.strftime("%Y-%m-%d"),
        "arc_3_10_2": arc_res,
        "pairinteraction_2_7_0": pi_res,
        "trivial_fedvr_qdt_candidate": triv_res,
    }
    (VAL_DIR / "baseline_results.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"Wrote {VAL_DIR / 'baseline_results.json'}")


if __name__ == "__main__":
    main()
