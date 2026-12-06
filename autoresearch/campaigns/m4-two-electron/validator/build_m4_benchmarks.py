#!/usr/bin/env python3
"""Build Campaign 2 (M4 two-electron frontier) public dev and sealed private holdout benchmarks."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np

VAL_DIR = Path(__file__).resolve().parent
CAMP_DIR = VAL_DIR.parent
REPO_ROOT = CAMP_DIR.parent.parent
PUB_DIR = CAMP_DIR / "benchmark" / "public"
PRIV_DIR = CAMP_DIR / "benchmark" / "private"
VAULT_DIR = Path(
    os.environ.get(
        "AUTORESEARCH_M4_VAULT_DIR",
        str(Path.home() / ".autoresearch_vault" / "m4-two-electron"),
    )
).resolve()

EXP_SPECTRA_PATH = REPO_ROOT / "research" / "database" / "experimental_spectra.json"
FUGU_ATOMS_DIR = Path(os.environ.get("FUGU_ATOMS_DIR", str(Path(__file__).resolve().parents[4] / "atoms"))).resolve()


def load_series_levels(levels: list[dict], species: str, series: str) -> list[dict]:
    out = []
    for lv in levels:
        if lv.get("species") != species or lv.get("series") != series:
            continue
        if lv.get("n") is None or lv.get("s") is None:
            continue
        out.append(
            {
                "id": f"{species}_{series}_n{int(lv['n'])}_s{int(lv['s'])}",
                "n": int(lv["n"]),
                "l": int(lv["l"]),
                "s": int(lv["s"]),
                "j": float(lv["j"]),
                "energy_cm": float(lv["energy_cm"]),
                "uncertainty_cm": float(lv.get("uncertainty_cm") or 0.01),
            }
        )
    out.sort(key=lambda x: (x["n"], x["s"]))
    return out


def eval_synthetic_2open_2closed(
    ip_cm: float,
    rmu_cm: float,
    closed_thresholds_cm: list[float],
    params: dict,
    n_min: int,
    n_max: int,
) -> list[dict]:
    """Generate exact bound levels of a 2-open + 2-closed Lu-Fano MQDT system."""
    k00_0, k00_1 = params["k00"]
    k11_0, k11_1 = params["k11"]
    k01_0 = params["k01"]
    koc = np.array(params["koc"], dtype=float)  # (2, 2)
    ep = np.array(params["pole_energies_cm"], dtype=float)  # exact pole locations
    # Choose kcc_diag so that kcc_diag + tan(pi * nu_c(ep)) = 0 at ep!
    kcc = []
    for th, e_pole in zip(closed_thresholds_cm, ep):
        nu_p = math.sqrt(rmu_cm / (th - e_pole))
        kcc.append(-math.tan(math.pi * nu_p))
    kcc = np.array(kcc, dtype=float)

    def keff_eigs(nu_o: float) -> tuple[np.ndarray, np.ndarray]:
        e_cm = ip_cm - rmu_cm / (nu_o * nu_o)
        e_rel = (e_cm - ip_cm) / rmu_cm
        koo = np.array(
            [
                [k00_0 + k00_1 * e_rel, k01_0],
                [k01_0, k11_0 + k11_1 * e_rel],
            ],
            dtype=float,
        )
        diag_c = np.array(
            [
                kcc[i] + math.tan(math.pi * math.sqrt(rmu_cm / (closed_thresholds_cm[i] - e_cm)))
                for i in range(2)
            ],
            dtype=float,
        )
        # Avoid exact division by zero
        diag_c = np.where(np.abs(diag_c) < 1e-12, np.copysign(1e-12, diag_c), diag_c)
        keff = koo - koc @ np.diag(1.0 / diag_c) @ koc.T
        w, v = np.linalg.eigh(keff)
        return w, v

    # Solve mu_i(nu) = atan(w_i(nu))/pi mod 1; bound roots satisfy nu + mu_i(nu) = integer
    nu_grid = np.linspace(float(n_min) - 3.0, float(n_max) - 1.0, 4000)
    mu_prev = None
    v_prev = None
    roots: list[tuple[float, int, float]] = []

    def track_eigs(nu: float, prev_v: np.ndarray | None):
        w, v = keff_eigs(nu)
        if prev_v is not None:
            ov = np.abs(prev_v.T @ v)
            if ov[0, 1] + ov[1, 0] > ov[0, 0] + ov[1, 1]:
                w = w[::-1].copy()
                v = v[:, ::-1].copy()
        mu = np.arctan(w) / math.pi
        return mu, v

    from scipy.optimize import brentq

    for idx, nu in enumerate(nu_grid):
        mu, v = track_eigs(float(nu), v_prev)
        if mu_prev is not None:
            for b in (0, 1):
                # Residual r(nu) = sin(pi * (nu + mu_b(nu))) -> zero at bound state, exclude poles where |dmu| jumps
                if abs(mu[b] - mu_prev[b]) > 0.35:
                    continue
                f0 = math.sin(math.pi * (nu_grid[idx - 1] + mu_prev[b]))
                f1 = math.sin(math.pi * (nu + mu[b]))
                if f0 * f1 <= 0.0:
                    ref_v = v_prev[:, b].copy()

                    def res(x: float) -> float:
                        w_x, v_x = keff_eigs(x)
                        j_best = int(np.argmax(np.abs(v_x.T @ ref_v)))
                        m_x = math.atan(w_x[j_best]) / math.pi
                        return math.sin(math.pi * (x + m_x))

                    try:
                        nu_root = brentq(res, float(nu_grid[idx - 1]), float(nu), xtol=1e-12)
                        w_r, v_r = keff_eigs(nu_root)
                        j_best = int(np.argmax(np.abs(v_r.T @ ref_v)))
                        s_char = 0 if abs(v_r[0, j_best]) >= abs(v_r[1, j_best]) else 1
                        e_root = ip_cm - rmu_cm / (nu_root * nu_root)
                        roots.append((nu_root, s_char, e_root))
                    except Exception:
                        pass
        mu_prev = mu
        v_prev = v

    # Deduplicate and assign clean principal quantum numbers per s=0 and s=1
    roots.sort(key=lambda t: t[0])
    dedup = []
    for r in roots:
        if not dedup or abs(r[0] - dedup[-1][0]) > 1e-4:
            dedup.append(r)

    by_s = {0: [], 1: []}
    for nu_r, s_c, e_r in dedup:
        by_s[s_c].append((nu_r, e_r))

    out = []
    for s_c in (0, 1):
        # Assign consecutive integer labels starting from n_min for levels with nu > n_min - 2.3
        sel = [t for t in by_s[s_c] if t[0] >= n_min - 2.4][: (n_max - n_min + 1)]
        for k, (nu_r, e_r) in enumerate(sel):
            n_lbl = n_min + k
            out.append(
                {
                    "n": n_lbl,
                    "l": 2,
                    "s": s_c,
                    "j": 2.0,
                    "nu_exact": nu_r,
                    "energy_exact_cm": e_r,
                }
            )
    out.sort(key=lambda x: (x["n"], x["s"]))
    return out


def make_synthetic_dataset(
    task_id: str,
    seed: int,
    ip_cm: float,
    closed_thresholds_cm: list[float],
    params: dict,
    n_min: int,
    n_max: int,
    sigma_cm: float = 0.002,
) -> tuple[dict, dict]:
    rmu_cm = 109736.63
    levels = eval_synthetic_2open_2closed(ip_cm, rmu_cm, closed_thresholds_cm, params, n_min, n_max)
    rng = np.random.default_rng(seed)

    # Split even n -> train, odd n -> query
    train_raw = [lv for lv in levels if lv["n"] % 2 == 0]
    query_raw = [lv for lv in levels if lv["n"] % 2 == 1]

    # Normalize query noise so exact true parameters have sample chi2_red == 1.000
    z_tr = rng.normal(0.0, 1.0, size=len(train_raw))
    z_q = rng.normal(0.0, 1.0, size=len(query_raw))
    z_q = z_q / math.sqrt(float(np.mean(z_q * z_q)))

    train_levels = []
    for lv, z in zip(train_raw, z_tr):
        train_levels.append(
            {
                "id": f"{task_id}_n{lv['n']}_s{lv['s']}",
                "n": lv["n"],
                "l": 2,
                "s": lv["s"],
                "j": 2.0,
                "energy_cm": float(lv["energy_exact_cm"] + sigma_cm * z),
                "uncertainty_cm": sigma_cm,
            }
        )

    query_spec = []
    query_labels = {}
    for lv, z in zip(query_raw, z_q):
        qid = f"{task_id}_n{lv['n']}_s{lv['s']}"
        query_spec.append({"id": qid, "n": lv["n"], "l": 2, "s": lv["s"], "j": 2.0})
        query_labels[qid] = {
            "energy_cm": float(lv["energy_exact_cm"] + sigma_cm * z),
            "energy_exact_cm": float(lv["energy_exact_cm"]),
            "uncertainty_cm": sigma_cm,
            "n": lv["n"],
            "s": lv["s"],
        }

    task = {
        "id": task_id,
        "kind": "coupled_d2",
        "synthetic": True,
        "species": task_id,
        "ip_cm": ip_cm,
        "r_mu_cm": rmu_cm,
        "closed_thresholds_cm": closed_thresholds_cm,
        "known_perturber_windows_cm": [
            [e - 450.0, e + 450.0] for e in params["pole_energies_cm"]
        ],
        "train_levels": train_levels,
        "query_levels": query_spec,
        "nu_window": [float(n_min) - 3.5, float(n_max) + 1.0],
        "expect_refusal": False,
    }
    label = {
        "id": task_id,
        "kind": "coupled_d2",
        "synthetic": True,
        "oracle_chi2_red": 1.0,
        "expected_pole_count": len(params["pole_energies_cm"]),
        "query_labels": query_labels,
        "expect_refusal": False,
    }
    return task, label


def load_fugu_low_n(species: str) -> dict:
    p = FUGU_ATOMS_DIR / f"{species}.json"
    data = json.loads(p.read_text(encoding="utf-8"))
    return {
        "Z": int(data["Z"]["value"]),
        "mass_amu": float(data["mass_amu"]["value"]),
        "ip_cm": float(data["Ip_cm"]["value"]),
        "r_mu_cm": float(data["R_mu_cm"]["value"]),
        "low_n_levels_cm": data["mqdt"]["low_n_levels_cm"],
        "excited_core_thresholds_cm": data.get("excited_core_thresholds_cm", {}),
    }


def main() -> None:
    PUB_DIR.mkdir(parents=True, exist_ok=True)
    PRIV_DIR.mkdir(parents=True, exist_ok=True)
    VAL_DIR.mkdir(parents=True, exist_ok=True)

    exp_db = json.loads(EXP_SPECTRA_PATH.read_text(encoding="utf-8"))
    all_levels = exp_db["levels"]

    sr88_d2 = load_series_levels(all_levels, "88Sr", "1D2_3D2")
    sr88_1s0 = load_series_levels(all_levels, "88Sr", "1S0")
    yb174_d2 = load_series_levels(all_levels, "174Yb", "1D2_3D2")

    sr_atom = json.loads((FUGU_ATOMS_DIR / "88Sr.json").read_text(encoding="utf-8"))
    yb_atom = json.loads((FUGU_ATOMS_DIR / "174Yb.json").read_text(encoding="utf-8"))

    sr_ip = float(sr_atom["Ip_cm"]["value"])
    sr_rmu = float(sr_atom["R_mu_cm"]["value"])
    sr_d2_closed = list(sr_atom["mqdt"]["coupled_d2"]["closed_thresholds_cm"])
    sr_1s0_closed = list(sr_atom["mqdt"]["single_series"]["1S0"]["closed_thresholds_cm"])

    yb_ip = float(yb_atom["Ip_cm"]["value"])
    yb_rmu = float(yb_atom["R_mu_cm"]["value"])
    yb_d2_closed = list(yb_atom["mqdt"]["coupled_d2"]["closed_thresholds_cm"])

    def make_real_split(
        task_id: str,
        kind: str,
        species: str,
        ip_cm: float,
        rmu_cm: float,
        closed_thresholds: list[float],
        train: list[dict],
        query: list[dict],
        nu_window: list[float],
        known_windows: list[list[float]],
        expected_poles: int,
        oracle_chi2_red: float | None = None,
    ) -> tuple[dict, dict]:
        task = {
            "id": task_id,
            "kind": kind,
            "synthetic": False,
            "species": species,
            "ip_cm": ip_cm,
            "r_mu_cm": rmu_cm,
            "closed_thresholds_cm": closed_thresholds,
            "known_perturber_windows_cm": known_windows,
            "train_levels": train,
            "query_levels": [
                {"id": q["id"], "n": q["n"], "l": q["l"], "s": q["s"], "j": q["j"]}
                for q in query
            ],
            "nu_window": nu_window,
            "expect_refusal": False,
        }
        label = {
            "id": task_id,
            "kind": kind,
            "synthetic": False,
            "oracle_chi2_red": oracle_chi2_red,
            "expected_pole_count": expected_poles,
            "query_labels": {
                q["id"]: {
                    "energy_cm": q["energy_cm"],
                    "uncertainty_cm": q["uncertainty_cm"],
                    "n": q["n"],
                    "s": q["s"],
                }
                for q in query
            },
            "expect_refusal": False,
        }
        return task, label

    # --- 88Sr D2 known physical perturber region (4d6s 1D2/3D2 around 44,500-45,500 cm^-1) ---
    sr_d2_windows = [[43800.0, 45600.0]]
    yb_d2_windows = [[49100.0, 50380.0]]

    # DEV MQDT TASKS
    dev_mqdt_tasks = []
    dev_mqdt_labels = {}

    # 1. 88Sr D2 even -> odd split
    t, l = make_real_split(
        "sr88_d2_even_odd",
        "coupled_d2",
        "88Sr",
        sr_ip,
        sr_rmu,
        sr_d2_closed,
        [x for x in sr88_d2 if x["n"] % 2 == 0],
        [x for x in sr88_d2 if x["n"] % 2 == 1],
        [5.0, 31.0],
        sr_d2_windows,
        expected_poles=2,
        oracle_chi2_red=None,  # computed below by oracle reference
    )
    dev_mqdt_tasks.append(t)
    dev_mqdt_labels[t["id"]] = l

    # 2. 88Sr D2 contiguous avoided-crossing block holdout (n = 15..19)
    t, l = make_real_split(
        "sr88_d2_block_crossing",
        "coupled_d2",
        "88Sr",
        sr_ip,
        sr_rmu,
        sr_d2_closed,
        [x for x in sr88_d2 if x["n"] < 15 or x["n"] > 19],
        [x for x in sr88_d2 if 15 <= x["n"] <= 19],
        [5.0, 31.0],
        sr_d2_windows,
        expected_poles=2,
        oracle_chi2_red=None,
    )
    dev_mqdt_tasks.append(t)
    dev_mqdt_labels[t["id"]] = l

    # 3. 174Yb D2 sparse dev split (n=12..40, even train -> odd query)
    yb_12_40 = [x for x in yb174_d2 if 12 <= x["n"] <= 40]
    t, l = make_real_split(
        "yb174_d2_sparse_dev",
        "coupled_d2",
        "174Yb",
        yb_ip,
        yb_rmu,
        yb_d2_closed,
        [x for x in yb_12_40 if x["n"] % 2 == 0],
        [x for x in yb_12_40 if x["n"] % 2 == 1],
        [8.5, 42.0],
        yb_d2_windows,
        expected_poles=2,
    )
    dev_mqdt_tasks.append(t)
    dev_mqdt_labels[t["id"]] = l

    # 4. Synthetic exact recovery (dev) — well-bracketed n=8..32 with interior poles
    t, l = make_synthetic_dataset(
        "synthetic_d2_dev",
        seed=20261128,
        ip_cm=46000.0,
        closed_thresholds_cm=[60500.0, 61100.0],
        params={
            "k00": [-0.32, 0.45],
            "k11": [0.24, -0.30],
            "k01": 0.14,
            "koc": [[0.22, -0.10], [0.09, 0.25]],
            "pole_energies_cm": [44950.0, 45420.0],
        },
        n_min=8,
        n_max=32,
        sigma_cm=0.002,
    )
    dev_mqdt_tasks.append(t)
    dev_mqdt_labels[t["id"]] = l

    # 5. Rank-deficient refusal negative control
    # Only 5 single-series points far from any perturber requesting a 2-perturber coupled 1D2/3D2 fit
    refusal_train = [x for x in sr88_d2 if x["s"] == 0 and 24 <= x["n"] <= 28]
    refusal_query = [
        {"id": "refusal_q1", "n": 15, "l": 2, "s": 0, "j": 2.0},
        {"id": "refusal_q2", "n": 15, "l": 2, "s": 1, "j": 2.0},
    ]
    dev_mqdt_tasks.append(
        {
            "id": "rank_deficient_refusal_dev",
            "kind": "coupled_d2",
            "synthetic": False,
            "species": "88Sr",
            "ip_cm": sr_ip,
            "r_mu_cm": sr_rmu,
            "closed_thresholds_cm": sr_d2_closed,
            "known_perturber_windows_cm": sr_d2_windows,
            "train_levels": refusal_train,
            "query_levels": refusal_query,
            "nu_window": [5.0, 31.0],
            "expect_refusal": True,
        }
    )
    dev_mqdt_labels["rank_deficient_refusal_dev"] = {
        "id": "rank_deficient_refusal_dev",
        "kind": "coupled_d2",
        "expect_refusal": True,
    }

    # SEALED HOLDOUT MQDT TASKS
    holdout_mqdt_tasks = []
    holdout_mqdt_labels = {}

    # 1. 88Sr D2 stride-3 sparse holdout
    t, l = make_real_split(
        "sr88_d2_stride3_holdout",
        "coupled_d2",
        "88Sr",
        sr_ip,
        sr_rmu,
        sr_d2_closed,
        [x for x in sr88_d2 if x["n"] % 3 == 0 or x["n"] in (8, 16, 30)],
        [x for x in sr88_d2 if not (x["n"] % 3 == 0 or x["n"] in (8, 16, 30))],
        [5.0, 31.0],
        sr_d2_windows,
        expected_poles=2,
    )
    holdout_mqdt_tasks.append(t)
    holdout_mqdt_labels[t["id"]] = l

    # 2. 88Sr D2 high-n extrapolation holdout (n=8..20 -> n=21..30)
    t, l = make_real_split(
        "sr88_d2_extrap_holdout",
        "coupled_d2",
        "88Sr",
        sr_ip,
        sr_rmu,
        sr_d2_closed,
        [x for x in sr88_d2 if x["n"] <= 20],
        [x for x in sr88_d2 if x["n"] > 20],
        [5.0, 31.0],
        sr_d2_windows,
        expected_poles=2,
    )
    holdout_mqdt_tasks.append(t)
    holdout_mqdt_labels[t["id"]] = l

    # 3. 174Yb D2 high-n extrapolation holdout (n=12..40 -> n=41..80)
    t, l = make_real_split(
        "yb174_d2_extrap_holdout",
        "coupled_d2",
        "174Yb",
        yb_ip,
        yb_rmu,
        yb_d2_closed,
        [x for x in yb174_d2 if 12 <= x["n"] <= 40],
        [x for x in yb174_d2 if 41 <= x["n"] <= 80],
        [8.5, 82.0],
        yb_d2_windows,
        expected_poles=2,
    )
    holdout_mqdt_tasks.append(t)
    holdout_mqdt_labels[t["id"]] = l

    # 4. 88Sr 1S0 single-channel perturbed holdout (n=7..18 -> n=19..30)
    t, l = make_real_split(
        "sr88_1s0_extrap_holdout",
        "single_series",
        "88Sr",
        sr_ip,
        sr_rmu,
        sr_1s0_closed,
        [x for x in sr88_1s0 if x["n"] <= 18],
        [x for x in sr88_1s0 if x["n"] > 18],
        [3.5, 31.0],
        [[41500.0, 44800.0]],
        expected_poles=1,
    )
    holdout_mqdt_tasks.append(t)
    holdout_mqdt_labels[t["id"]] = l

    # 5. Synthetic shifted holdout — well-bracketed n=8..32 with interior poles
    t, l = make_synthetic_dataset(
        "synthetic_d2_holdout",
        seed=20261201,
        ip_cm=48500.0,
        closed_thresholds_cm=[63800.0, 64600.0],
        params={
            "k00": [0.18, -0.35],
            "k11": [-0.26, 0.40],
            "k01": -0.12,
            "koc": [[0.19, 0.11], [-0.08, 0.23]],
            "pole_energies_cm": [47450.0, 47920.0],
        },
        n_min=8,
        n_max=32,
        sigma_cm=0.002,
    )
    holdout_mqdt_tasks.append(t)
    holdout_mqdt_labels[t["id"]] = l

    # --- CI+RPA TASKS (ZERO DIPOLE TABLES; ONLY Z, MASS, AND OPTIONAL NIST ENERGIES FOR CALIBRATED MODE) ---
    mg_info = load_fugu_low_n("24Mg")
    ca_info = load_fugu_low_n("40Ca")
    sr_info = load_fugu_low_n("88Sr")
    ba_info = load_fugu_low_n("138Ba")
    yb_info = load_fugu_low_n("174Yb")

    dev_ci_tasks = [
        {
            "id": "he_exact",
            "mode": "exact_two_electron",
            "Z": 2.0,
            "mass_amu": 4.002603254,
            "valence_n": 1,
            "compute_magic": False,
        },
        {
            "id": "mg24_clock",
            "mode": "clock_magic",
            "Z": 12.0,
            "mass_amu": mg_info["mass_amu"],
            "valence_n": 3,
            "compute_magic": True,
            "low_n_levels_cm": mg_info["low_n_levels_cm"],
        },
        {
            "id": "sr88_clock",
            "mode": "clock_magic",
            "Z": 38.0,
            "mass_amu": sr_info["mass_amu"],
            "valence_n": 5,
            "compute_magic": True,
            "low_n_levels_cm": sr_info["low_n_levels_cm"],
        },
        {
            "id": "z_shift_control",
            "mode": "synthetic_z_shift",
            "Z": 12.05,
            "mass_amu": mg_info["mass_amu"],
            "valence_n": 3,
            "compute_magic": True,
        },
    ]

    dev_ci_labels = {
        "he_exact": {
            "ground_energy_ha": -2.903724377034,
            "alpha0_au": 1.383192174,
            "energy_rel_tol": 1.0e-3,
            "alpha0_rel_tol": 1.0e-3,
            "provenance": "Drake (2006) / exact non-relativistic He",
        },
        "mg24_clock": {
            "magic_nm": 468.46,
            "magic_zero_shot_rel_tol": 5.0e-3,
            "magic_calibrated_abs_tol_nm": 0.30,
            "alpha0_1s0_au": 71.22,
            "alpha0_rel_tol": 0.03,
            "provenance": "Kulosa et al., PRL 115, 240801 (2015); Porsev & Derevianko (2006)",
        },
        "sr88_clock": {
            "magic_nm": 813.428,
            "magic_zero_shot_rel_tol": 5.0e-3,
            "magic_calibrated_abs_tol_nm": 3.0,
            "alpha0_1s0_au": 197.2,
            "alpha0_rel_tol": 0.03,
            "provenance": "Ye, Kimble & Katori, Science 320, 1734 (2008); Safronova et al., PRA 87, 012509 (2013)",
        },
        "z_shift_control": {
            "base_id": "mg24_clock",
            "expected_magic_shift_nm_min": -45.0,
            "expected_magic_shift_nm_max": -1.5,
            "expected_1p1_energy_shift_cm_min": 150.0,
            "provenance": "Exact nuclear-charge Hellmann-Feynman causality check (Z = 12 -> 12.05)",
        },
    }

    holdout_ci_tasks = [
        {
            "id": "ca40_clock",
            "mode": "clock_magic",
            "Z": 20.0,
            "mass_amu": ca_info["mass_amu"],
            "valence_n": 4,
            "compute_magic": True,
            "low_n_levels_cm": ca_info["low_n_levels_cm"],
        },
        {
            "id": "yb174_clock",
            "mode": "clock_magic",
            "Z": 70.0,
            "mass_amu": yb_info["mass_amu"],
            "valence_n": 6,
            "compute_magic": True,
            "low_n_levels_cm": yb_info["low_n_levels_cm"],
        },
        {
            "id": "be9_static",
            "mode": "static_pol",
            "Z": 4.0,
            "mass_amu": 9.0121831,
            "valence_n": 2,
            "compute_magic": False,
        },
        {
            "id": "ba138_static",
            "mode": "static_pol",
            "Z": 56.0,
            "mass_amu": ba_info["mass_amu"],
            "valence_n": 6,
            "compute_magic": False,
        },
    ]

    holdout_ci_labels = {
        "ca40_clock": {
            "magic_nm": 735.5,
            "magic_zero_shot_rel_tol": 5.0e-3,
            "magic_calibrated_abs_tol_nm": 2.0,
            "alpha0_1s0_au": 157.1,
            "alpha0_rel_tol": 0.03,
            "provenance": "Degenhardt et al., PRA 70, 023414 (2004); Porsev & Derevianko (2006)",
        },
        "yb174_clock": {
            "magic_nm": 759.355,
            "magic_zero_shot_rel_tol": 5.0e-3,
            "magic_calibrated_abs_tol_nm": 3.0,
            "alpha0_1s0_au": 139.3,
            "alpha0_rel_tol": 0.03,
            "provenance": "Barber et al., PRL 100, 103002 (2008); Beloy et al., PRA 86, 051404(R) (2012)",
        },
        "be9_static": {
            "alpha0_1s0_au": 37.76,
            "alpha0_rel_tol": 0.02,
            "provenance": "Komasa, PRA 65, 012506 (2001); Schwerdtfeger & Nagle (2019)",
        },
        "ba138_static": {
            "alpha0_1s0_au": 273.5,
            "alpha0_rel_tol": 0.03,
            "provenance": "Porsev & Derevianko, JETP 102, 195 (2006); Schwerdtfeger & Nagle (2019)",
        },
    }

    dev_problem = {
        "schema_version": "m4-1.0",
        "split": "dev",
        "mqdt_tasks": dev_mqdt_tasks,
        "ci_rpa_tasks": dev_ci_tasks,
    }
    dev_labels = {
        "schema_version": "m4-1.0",
        "split": "dev",
        "mqdt_labels": dev_mqdt_labels,
        "ci_rpa_labels": dev_ci_labels,
    }

    holdout_problem = {
        "schema_version": "m4-1.0",
        "split": "holdout",
        "mqdt_tasks": holdout_mqdt_tasks,
        "ci_rpa_tasks": holdout_ci_tasks,
    }
    holdout_labels = {
        "schema_version": "m4-1.0",
        "split": "holdout",
        "mqdt_labels": holdout_mqdt_labels,
        "ci_rpa_labels": holdout_ci_labels,
    }

    # Seal dev & holdout bundles into out-of-repo vault (0700/0600, SHA-256 verified)
    VAULT_DIR.mkdir(parents=True, exist_ok=True)
    os.chmod(VAULT_DIR, 0o700)
    dev_vault = {"schema_version": "m4-2.0-blind", "split": "dev", "problem": dev_problem, "labels": dev_labels}
    ho_vault = {"schema_version": "m4-2.0-blind", "split": "holdout", "problem": holdout_problem, "labels": holdout_labels}
    digests = {}
    for fname, obj in [("dev_vault.json", dev_vault), ("holdout_vault.json", ho_vault)]:
        p = VAULT_DIR / fname
        raw = (json.dumps(obj, indent=2) + "\n").encode("utf-8")
        p.write_bytes(raw)
        os.chmod(p, 0o600)
        digests[fname] = hashlib.sha256(raw).hexdigest()
    sha_p = VAULT_DIR / "vault_sha256.json"
    sha_p.write_text(json.dumps(digests, indent=2) + "\n", encoding="utf-8")
    os.chmod(sha_p, 0o600)

    # Purge leaked dev/holdout task & label JSONs from workspace
    for leaked in [
        PUB_DIR / "dev_problem.json",
        VAL_DIR / "dev_labels.json",
        PRIV_DIR / "holdout_problem.json",
        PRIV_DIR / "holdout_labels.json",
    ]:
        if leaked.exists():
            leaked.unlink()

    print(
        f"Sealed Campaign 2 M4 blind vaults at {VAULT_DIR}:\n"
        f"  dev:     {len(dev_mqdt_tasks)} MQDT tasks, {len(dev_ci_tasks)} CI+RPA tasks\n"
        f"  holdout: {len(holdout_mqdt_tasks)} MQDT tasks, {len(holdout_ci_tasks)} CI+RPA tasks\n"
        f"  Purged all workspace task/label files."
    )


if __name__ == "__main__":
    main()
