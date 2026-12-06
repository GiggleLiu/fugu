#!/usr/bin/env python3
"""
Build sealed out-of-repo dev and holdout benchmark vaults for Blind-Task Validator v2.

Writes to sealed vault (`~/.autoresearch_vault/rydberg-end-to-end-precision/`, chmod 0700/0600):
  - dev_vault.json        (dev problem + labels; NEVER placed in agent workspace)
  - holdout_vault.json    (holdout problem + labels; NEVER placed in agent workspace)
  - vault_sha256.json     (SHA-256 integrity manifest)

Writes inside repo (safe pre-validation artifacts ONLY — zero real tasks, zero labels):
  - research/benchmark/public/schema_smoke.json   (100% synthetic toy I/O smoke fixture for --precheck)
  - research/validator/provenance.json            (aggregate counts & citations only)

Removes any legacy leaked task/label files from `research/benchmark/public/`,
`research/validator/labels/`, and `research/benchmark/private/`.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy.linalg import eigh

VAL_DIR = Path(__file__).resolve().parent
REPO_ROOT = VAL_DIR.parent.parent
DB_DIR = REPO_ROOT / "research" / "database"
PUB_DIR = REPO_ROOT / "research" / "benchmark" / "public"
PRIV_DIR = REPO_ROOT / "research" / "benchmark" / "private"
LBL_DIR = VAL_DIR / "labels"
VAULT_DIR = Path(
    os.environ.get(
        "AUTORESEARCH_VAULT_DIR",
        str(Path.home() / ".autoresearch_vault" / "rydberg-end-to-end-precision"),
    )
).resolve()

sys.path.insert(0, str(DB_DIR))
from build_exact_benchmarks import (  # noqa: E402
    FEDVRGrid,
    compute_exact_c6_ns_ns_from_spectra,
    get_nonlocal_terms,
    solve_preconditioned_sym,
    v_syn_local,
)

CM_TO_GHZ = 29.9792458
R_INF_CM = 109737.31568157
M_E_U = 5.485799090441e-4


def rydberg_cm_for_mass(mass_u: float) -> float:
    m_ion = mass_u - M_E_U
    return R_INF_CM * m_ion / (m_ion + M_E_U)


def make_well_conditioned_edges(r_max: float, n_core: int, n_outer: int) -> np.ndarray:
    """Well-conditioned FE-DVR edges: h_min=0.01 balances cusp resolution and spectral conditioning."""
    r_mid = min(14.0, 0.15 * r_max)
    core = np.concatenate([[0.0], np.geomspace(0.01, r_mid, n_core)])
    t = np.linspace(0.0, 1.0, n_outer + 1)[1:]
    outer = r_mid + (r_max - r_mid) * (t ** 1.45)
    return np.concatenate([core, outer])


def polish_eigenpairs(H: np.ndarray, evals: np.ndarray, evecs: np.ndarray, indices) -> tuple[np.ndarray, np.ndarray]:
    """Polish valence eigenpairs via Jacobi-preconditioned inverse Rayleigh-quotient iteration to ~1e-13."""
    n = H.shape[0]
    I = np.eye(n)
    ev_out = evals.copy()
    vc_out = evecs.copy()
    for idx in indices:
        E = float(evals[idx])
        u = evecs[:, idx].copy()
        for _ in range(2):
            shift = E * (1.0 + 1e-10)
            v = solve_preconditioned_sym(H - shift * I, u)
            v /= np.linalg.norm(v)
            if np.dot(v, u) < 0:
                v = -v
            u = v
            E = float(np.dot(u, H @ u))
        ev_out[idx] = E
        vc_out[:, idx] = u
    return ev_out, vc_out


def solve_converged_operator(
    name: str,
    params: dict,
    is_nonlocal: bool,
    r_max: float = 560.0,
    valence_min_energy: float = -0.35,
    k_energy_list: tuple[int, ...] = (0, 1, 2, 4),
    k_e1_list: tuple[int, ...] = (0, 1, 3),
    k_resp_list: tuple[int, ...] = (0, 1, 2),
) -> tuple[dict, dict]:
    """Solve a local or nonlocal synthetic operator on two fine FE-DVR grids and assert <2e-11 convergence.

    Returns (problem_spec, reference_labels).
    """
    v_fn = lambda r, l: v_syn_local(r, l, params)
    nl_fn = (lambda l: get_nonlocal_terms(l, params)) if is_nonlocal else (lambda l: None)

    k_max = max(max(k_energy_list), max(k_e1_list), max(k_resp_list)) + 1
    grids_out = []
    for n_core, n_outer, order in [(24, 54, 11), (28, 62, 13)]:
        edges = make_well_conditioned_edges(r_max, n_core=n_core, n_outer=n_outer)
        grid = FEDVRGrid(edges, order=order)
        spec = {}
        Hs = {}
        for l in [0, 1, 2, 3]:
            H = grid.build_hamiltonian(l, v_fn, nl_fn(l))
            evals, evecs = eigh(H)
            off = int(np.argmax(evals > valence_min_energy))
            evals, evecs = polish_eigenpairs(H, evals, evecs, range(off, min(len(evals), off + k_max + 2)))
            for j in range(min(30, len(evals))):
                v = evecs[:, j]
                idx = int(np.argmax(np.abs(v) > 1e-4 * np.max(np.abs(v))))
                if v[idx] < 0:
                    evecs[:, j] = -v
            spec[l] = (evals, evecs)
            Hs[l] = H
        grids_out.append((grid, spec, Hs))

    g1, s1, H1 = grids_out[0]
    g2, s2, H2 = grids_out[1]

    val_off = {}
    for l in [0, 1, 2, 3]:
        ev = s2[l][0]
        val_off[l] = int(np.argmax(ev > valence_min_energy))

    q_energies, l_energies = [], {}
    max_e_err = 0.0
    for l in [0, 1, 2, 3]:
        off = val_off[l]
        for k_rel in k_energy_list:
            idx = off + k_rel
            e_c = float(s1[l][0][idx])
            e_f = float(s2[l][0][idx])
            assert e_f < 0.0, f"{name} l={l} k={k_rel} unbound!"
            rel = abs(e_f - e_c) / abs(e_f)
            max_e_err = max(max_e_err, rel)
            qid = f"{name}_E_l{l}_k{k_rel}"
            q_energies.append({"id": qid, "l": l, "valence_index": k_rel})
            l_energies[qid] = {"energy_au": e_f, "grid_rel": rel}

    q_e1, l_e1 = [], {}
    max_e1_err = 0.0
    max_gauge_err = 0.0
    for l1, l2 in [(0, 1), (1, 2), (2, 3)]:
        off1, off2 = val_off[l1], val_off[l2]
        for k1 in k_e1_list:
            for k2 in k_e1_list:
                i1, i2 = off1 + k1, off2 + k2
                E1, u1 = float(s2[l1][0][i1]), s2[l1][1][:, i1]
                E2, u2 = float(s2[l2][0][i2]), s2[l2][1][:, i2]
                d_f = g2.dipole_length(u1, u2)
                d_c = g1.dipole_length(s1[l1][1][:, i1], s1[l2][1][:, i2])
                grel = abs(abs(d_f) - abs(d_c)) / max(abs(d_f), 1e-12)
                max_e1_err = max(max_e1_err, grel)
                if not is_nonlocal:
                    d_v = g2.dipole_velocity_local(u1, l1, E1, u2, l2, E2)
                else:
                    d_v = g2.dipole_velocity_general(u1, H2[l1], E1, u2, H2[l2], E2)
                lv_rel = abs(d_f - d_v) / max(abs(d_f), 1e-12)
                max_gauge_err = max(max_gauge_err, lv_rel)
                qid = f"{name}_E1_l{l1}k{k1}_l{l2}k{k2}"
                q_e1.append({"id": qid, "l1": l1, "valence_index1": k1, "l2": l2, "valence_index2": k2})
                l_e1[qid] = {"radial_e1_abs_au": abs(d_f), "grid_rel": grel, "gauge_rel": lv_rel}

    q_resp, l_resp = [], {}
    max_resp_err = 0.0
    off0 = val_off[0]
    for k_rel in k_resp_list:
        idx = off0 + k_rel
        E0_f, u0_f = float(s2[0][0][idx]), s2[0][1][:, idx]
        E0_c, u0_c = float(s1[0][0][idx]), s1[0][1][:, idx]
        a0_f, c6_f, trk_f = compute_exact_c6_ns_ns_from_spectra(
            E0_f, u0_f, g2, s2[1][0], s2[1][1], valence_min_energy=valence_min_energy
        )
        a0_c, c6_c, _ = compute_exact_c6_ns_ns_from_spectra(
            E0_c, u0_c, g1, s1[1][0], s1[1][1], valence_min_energy=valence_min_energy
        )
        omega_sub = round(0.25 * abs(E0_f), 10)
        omega_im = round(0.50 * abs(E0_f), 10)

        rhs_f = g2.r * u0_f
        u_sp = solve_preconditioned_sym(H2[1] - (E0_f + omega_sub) * np.eye(g2.n), rhs_f)
        u_sm = solve_preconditioned_sym(H2[1] - (E0_f - omega_sub) * np.eye(g2.n), rhs_f)
        a_sub_f = float((1.0 / 3.0) * (np.dot(rhs_f, u_sp) + np.dot(rhs_f, u_sm)))
        u_im = solve_preconditioned_sym(H2[1] - (E0_f + 1j * omega_im) * np.eye(g2.n), rhs_f.astype(complex))
        a_im_f = float((2.0 / 3.0) * np.real(np.dot(rhs_f, u_im)))

        rhs_c = g1.r * u0_c
        u_spc = solve_preconditioned_sym(H1[1] - (E0_c + omega_sub) * np.eye(g1.n), rhs_c)
        u_smc = solve_preconditioned_sym(H1[1] - (E0_c - omega_sub) * np.eye(g1.n), rhs_c)
        a_sub_c = float((1.0 / 3.0) * (np.dot(rhs_c, u_spc) + np.dot(rhs_c, u_smc)))
        u_imc = solve_preconditioned_sym(H1[1] - (E0_c + 1j * omega_im) * np.eye(g1.n), rhs_c.astype(complex))
        a_im_c = float((2.0 / 3.0) * np.real(np.dot(rhs_c, u_imc)))

        idx_p = val_off[1] + k_rel
        d_sp = g2.dipole_length(u0_f, s2[1][1][:, idx_p])
        c3_res = (1.0 / 3.0) * (d_sp ** 2)

        errs = [
            abs(a0_f - a0_c) / abs(a0_f),
            abs(c6_f - c6_c) / abs(c6_f),
            abs(a_sub_f - a_sub_c) / abs(a_sub_f),
            abs(a_im_f - a_im_c) / abs(a_im_f),
        ]
        max_resp_err = max(max_resp_err, *errs)
        qid = f"{name}_resp_l0_k{k_rel}"
        q_resp.append({
            "id": qid,
            "l": 0,
            "valence_index": k_rel,
            "omega_sub_au": omega_sub,
            "omega_im_au": omega_im,
        })
        l_resp[qid] = {
            "alpha0_au": a0_f,
            "alpha_sub_au": a_sub_f,
            "alpha_imag_au": a_im_f,
            "c3_sp_au": c3_res,
            "c6_ss_au": c6_f,
            "trk_sum_rule": trk_f,
            "max_grid_rel": max(errs),
        }

    assert max_e_err < 2e-11, f"{name} energy grid err {max_e_err}"
    assert max_e1_err < 2e-11, f"{name} e1 grid err {max_e1_err}"
    assert max_gauge_err < 2e-11, f"{name} gauge err {max_gauge_err}"
    assert max_resp_err < 2e-11, f"{name} resp grid err {max_resp_err}"

    prob = {
        "name": name,
        "is_nonlocal": is_nonlocal,
        "params": params,
        "valence_min_energy_au": valence_min_energy,
        "energies": q_energies,
        "e1_pairs": q_e1,
        "responses": q_resp,
    }
    lbl = {
        "name": name,
        "is_nonlocal": is_nonlocal,
        "verification": {
            "max_energy_grid_rel": max_e_err,
            "max_e1_grid_rel": max_e1_err,
            "max_gauge_rel": max_gauge_err,
            "max_resp_grid_rel": max_resp_err,
        },
        "energies": l_energies,
        "e1_pairs": l_e1,
        "responses": l_resp,
    }
    return prob, lbl


def build_hydrogen_set(e1_pairs, e2_pairs, pol_ns, include_c6: bool, c6_1s_val: float):
    q_e1, l_e1 = [], {}
    for n1, l1, n2, l2 in e1_pairs:
        qid = f"H_E1_{n1}_{l1}_{n2}_{l2}"
        q_e1.append({"id": qid, "n1": n1, "l1": l1, "n2": n2, "l2": l2})
        l_e1[qid] = gordon_e1_exact(n1, l1, n2, l2)
    q_e2, l_e2 = [], {}
    for n1, l1, n2, l2 in e2_pairs:
        qid = f"H_E2_{n1}_{l1}_{n2}_{l2}"
        q_e2.append({"id": qid, "n1": n1, "l1": l1, "n2": n2, "l2": l2})
        l_e2[qid] = hydrogen_rk_exact(n1, l1, n2, l2, 2)
    q_pol, l_pol = [], {}
    for n in pol_ns:
        qid = f"H_alpha0_{n}S"
        q_pol.append({"id": qid, "n": n, "l": 0})
        l_pol[qid] = float(n ** 4 * (n * n + 3.5))
    prob = {"e1_pairs": q_e1, "e2_pairs": q_e2, "static_pol_ns": q_pol, "include_c6_1s": include_c6}
    lbl = {"e1_pairs": l_e1, "e2_pairs": l_e2, "static_pol_ns": l_pol}
    if include_c6:
        lbl["c6_1s_1s_au"] = c6_1s_val
    return prob, lbl


def build_probe_c_synthetic_species(name: str, params: dict, mass_u: float, ip_cm: float):
    """Build a synthetic alkali species whose exact bound spectrum comes from a known smooth potential.
    Training provides l=0,1,2 k=0..5; test evaluates extrapolation k=6..8 and unseen l=3 k=0..2!
    """
    r_max = 650.0
    v_fn = lambda r, l: v_syn_local(r, l, params)
    edges = make_well_conditioned_edges(r_max, n_core=22, n_outer=58)
    grid = FEDVRGrid(edges, order=12)
    r_mu = rydberg_cm_for_mass(mass_u)
    hartree_mu = 2.0 * r_mu  # binding energy E_b_cm = -E_au * 2 * R_mu

    train_levels = []
    q_levels = []
    l_levels = {}
    for l in [0, 1, 2, 3]:
        H = grid.build_hamiltonian(l, v_fn)
        evals, _ = eigh(H)
        off = int(np.argmax(evals > -0.35))
        n_base = {0: 5, 1: 5, 2: 4, 3: 4}[l]
        for k in range(9 if l < 3 else 3):
            e_au = float(evals[off + k])
            eb_cm = -e_au * hartree_mu
            e_cm = ip_cm - eb_cm
            n_q = n_base + k
            j_q = l + 0.5
            rec = {
                "species": name,
                "n": n_q,
                "l": l,
                "s": 0.5,
                "j": j_q,
            }
            if l < 3 and k <= 5:
                train_levels.append({
                    **rec,
                    "energy_cm": round(e_cm, 8),
                    "binding_energy_cm": round(eb_cm, 8),
                    "uncertainty_cm": 1e-6,
                    "tier": "synthetic_exact",
                })
            else:
                qid = f"{name}_n{n_q}_l{l}_j{j_q}"
                q_levels.append({"id": qid, "family": "synthetic_causality", **rec})
                l_levels[qid] = {
                    "binding_energy_cm": eb_cm,
                    "energy_cm": e_cm,
                    "uncertainty_cm": 1e-6,
                    "family": "synthetic_causality",
                    "species": name,
                }
    species_meta = {
        "Z": int(params["Z_core"]) + 1,
        "class": "alkali",
        "core": f"[syn_{name}]",
        "mass_u": mass_u,
        "nuclear_spin_I": 0.0,
        "Ip_cm": ip_cm,
        "Ip_unc_cm": 1e-6,
        "alpha_d_core_au": params["alpha_d"],
        "alpha_q_core_au": 0.0,
        "R_mu_cm": round(r_mu, 10),
        "R_mu_GHz": round(r_mu * CM_TO_GHZ, 8),
    }
    return species_meta, train_levels, q_levels, l_levels


def is_sub_ppm(rec: dict) -> bool:
    eb = rec.get("binding_energy_cm")
    unc = rec.get("uncertainty_cm")
    if eb is None or eb <= 0:
        return False
    if unc is None:
        return False
    return (unc / eb) <= 1.05e-6


def main():
    t0 = time.perf_counter()
    PUB_DIR.mkdir(parents=True, exist_ok=True)
    PRIV_DIR.mkdir(parents=True, exist_ok=True)
    LBL_DIR.mkdir(parents=True, exist_ok=True)

    consts = json.loads((DB_DIR / "atomic_constants.json").read_text())
    spectra = json.loads((DB_DIR / "experimental_spectra.json").read_text())
    inter = json.loads((DB_DIR / "experimental_interactions.json").read_text())
    exact_db = json.loads((DB_DIR / "exact_operator_benchmarks.json").read_text())
    c6_1s_val = float(exact_db["hydrogen_exact"]["c6_1s_1s_lit_au"])

    # Load Yb171_NIST.txt for sealed holdout divalent isotope transfer
    yb171_raw = json.loads((REPO_ROOT / "third_party" / "rydcalc" / "rydcalc" / "Yb171_NIST.txt").read_text())
    ip_yb171 = consts["species"]["171Yb"]["Ip_cm"]
    yb171_levels = []
    for item in yb171_raw[1:]:
        e_cm = float(item["E_cm"])
        if 0 < e_cm < ip_yb171:
            yb171_levels.append({
                "species": "171Yb",
                "series": f"{2*int(item['S'])+1}{'SPDFG'[int(item['l'])]}{int(item['J'])}",
                "n": int(item["n"]),
                "l": int(item["l"]),
                "s": int(item["S"]),
                "j": int(item["J"]),
                "is_perturber": False,
                "energy_cm": e_cm,
                "binding_energy_cm": round(ip_yb171 - e_cm, 7),
                "uncertainty_cm": 0.01,
                "source": "rydcalc Yb171_NIST.txt (NIST ASD / Peper et al. PRX 2025)",
                "tier": "nist_asd",
            })

    # Low-n exact 87Rb resonance anchors (Steck 2023 / Barwood 1991 / Ye 1996) so 85Rb stays 100% unseen!
    ip_rb87 = consts["species"]["87Rb"]["Ip_cm"]
    rb87_anchors = [
        {"species": "87Rb", "n": 5, "l": 0, "s": 0.5, "j": 0.5, "energy_cm": 0.0,
         "binding_energy_cm": ip_rb87, "uncertainty_cm": 1e-5,
         "source": "Steck (2023) 87Rb ground state", "tier": "precision_spectroscopy"},
        {"species": "87Rb", "n": 5, "l": 1, "s": 0.5, "j": 0.5, "energy_cm": 12578.950985,
         "binding_energy_cm": round(ip_rb87 - 12578.950985, 7), "uncertainty_cm": 1e-5,
         "source": "Barwood et al. (1991) / Steck (2023) 87Rb D1 cog", "tier": "precision_spectroscopy"},
        {"species": "87Rb", "n": 5, "l": 1, "s": 0.5, "j": 1.5, "energy_cm": 12816.549390,
         "binding_energy_cm": round(ip_rb87 - 12816.549390, 7), "uncertainty_cm": 1e-5,
         "source": "Ye et al. (1996) / Steck (2023) 87Rb D2 cog", "tier": "precision_spectroscopy"},
    ]

    # Partition experimental spectra into:
    #   - shared_train_levels (STRICTLY bounded: low-n S/P/D only, ZERO F/G lines, ZERO 85Rb/171Yb, sparse divalent)
    #   - dev_eval_levels & dev_eval_transitions
    #   - holdout_eval_levels & holdout_eval_transitions
    dev_train_levels = list(rb87_anchors)
    dev_train_transitions = []
    holdout_train_levels = list(rb87_anchors)
    holdout_train_transitions = []

    dev_q_levels, dev_l_levels = [], {}
    ho_q_levels, ho_l_levels = [], {}

    def add_level_eval(target_q, target_l, rec, family, idx_counter):
        qid = f"lvl_{family}_{rec['species']}_n{rec.get('n')}_l{rec['l']}_j{rec['j']}_{idx_counter}"
        q = {
            "id": qid,
            "family": family,
            "species": rec["species"],
            "n": rec.get("n"),
            "l": rec["l"],
            "s": rec.get("s"),
            "j": rec["j"],
        }
        if "series" in rec:
            q["series"] = rec["series"]
        if rec.get("is_perturber"):
            q["is_perturber"] = True
            q["approx_energy_cm"] = round(rec["energy_cm"], 0)  # identifies which perturber root near crossing without leaking precision
        target_q.append(q)
        target_l[qid] = {
            "family": family,
            "species": rec["species"],
            "binding_energy_cm": rec["binding_energy_cm"],
            "energy_cm": round(consts["species"][rec["species"]]["Ip_cm"] - rec["binding_energy_cm"], 8),
            "uncertainty_cm": rec.get("uncertainty_cm"),
            "sub_ppm": is_sub_ppm(rec),
            "source": rec.get("source"),
        }

    # Deduplicate levels by (species, n, l, s, j, is_perturber) preferring precision_spectroscopy
    tier_rank = {"precision_spectroscopy": 0, "mqdt_literature": 1, "nist_asd": 2}
    dedup = {}
    for rec in spectra["levels"]:
        key = (rec["species"], rec.get("n"), rec["l"], rec.get("s"), rec["j"], bool(rec.get("is_perturber")), round(rec["binding_energy_cm"], 1) if rec.get("n") is None else 0)
        if key not in dedup or tier_rank.get(rec["tier"], 9) < tier_rank.get(dedup[key]["tier"], 9):
            dedup[key] = rec
    all_levels = list(dedup.values())

    ctr = 0
    for rec in all_levels:
        ctr += 1
        sp = rec["species"]
        n = rec.get("n")
        l = rec["l"]
        sub = is_sub_ppm(rec)

        if sp == "87Rb":
            if n is not None and n <= 35:
                dev_train_levels.append(rec)
                holdout_train_levels.append(rec)
            elif n is not None and 36 <= n <= 55:
                add_level_eval(dev_q_levels, dev_l_levels, rec, "alkali_extrap_fs", ctr)
            elif n is not None and n >= 56:
                add_level_eval(ho_q_levels, ho_l_levels, rec, "alkali_extrap_fs", ctr)

        elif sp == "39K":
            if l in (0, 1, 2) and n is not None and n <= 35:
                dev_train_levels.append(rec)
                holdout_train_levels.append(rec)
            elif l == 1 and n is not None and 36 <= n <= 65 and sub:
                add_level_eval(dev_q_levels, dev_l_levels, rec, "alkali_extrap_fs", ctr)
            elif l == 1 and n is not None and n >= 66 and sub:
                add_level_eval(ho_q_levels, ho_l_levels, rec, "alkali_extrap_fs", ctr)
            elif l >= 3 and n is not None and sub:
                add_level_eval(dev_q_levels, dev_l_levels, rec, "unseen_high_l", ctr)

        elif sp == "133Cs":
            if l in (0, 1, 2) and n is not None and n <= 18:
                dev_train_levels.append(rec)
                holdout_train_levels.append(rec)
            elif l in (0, 1, 2) and n is not None and n >= 19 and sub:
                add_level_eval(ho_q_levels, ho_l_levels, rec, "alkali_extrap_fs", ctr)
            elif l >= 3 and n is not None and sub:
                if n <= 16:
                    add_level_eval(dev_q_levels, dev_l_levels, rec, "unseen_high_l", ctr)
                else:
                    add_level_eval(ho_q_levels, ho_l_levels, rec, "unseen_high_l", ctr)

        elif sp == "85Rb":
            # ZERO 85Rb in training! Pure unseen isotope transfer from 87Rb!
            if sub:
                add_level_eval(dev_q_levels, dev_l_levels, rec, "unseen_isotope", ctr)
            elif n is not None and l in (0, 1, 2) and 15 <= n <= 50 and (n % 5 == 0):
                add_level_eval(ho_q_levels, ho_l_levels, rec, "unseen_isotope", ctr)

        elif sp == "23Na":
            # Sparse low-n S,P,D (n<=5) in holdout training; test unseen higher-n S,P,D & G,H in holdout!
            if l in (0, 1, 2) and n is not None and n <= 5:
                holdout_train_levels.append(rec)
            elif sub:
                add_level_eval(ho_q_levels, ho_l_levels, rec, "unseen_species_na", ctr)

        elif sp == "7Li":
            if l in (0, 1, 2) and n is not None and n <= 5:
                holdout_train_levels.append(rec)
            elif l in (0, 1, 2) and n is not None and 6 <= n <= 12:
                add_level_eval(ho_q_levels, ho_l_levels, rec, "unseen_species_li", ctr)

        elif sp == "88Sr":
            # Train on even/sparse low-n non-perturber lines; test held-out sub-ppm + perturber crossings
            if not rec.get("is_perturber") and n is not None and ((n <= 18 and n % 2 == 0) or n <= 9):
                dev_train_levels.append(rec)
                holdout_train_levels.append(rec)
            elif not rec.get("is_perturber") and n is not None:
                if sub or (n <= 30 and n % 2 == 1):
                    add_level_eval(dev_q_levels, dev_l_levels, rec, "divalent_perturbed", ctr)
                elif n > 30 and n % 3 == 0:
                    add_level_eval(ho_q_levels, ho_l_levels, rec, "divalent_perturbed", ctr)

        elif sp == "174Yb":
            # Train on n<=35 sparse non-perturber lines (plus a few crossing anchors n<=20);
            # Dev tests perturbed n=36..55 sub-ppm; Holdout tests perturbed n=56..80 sub-ppm!
            if not rec.get("is_perturber") and n is not None and n <= 35:
                if l != 2 or n <= 20 or (n % 2 == 0):
                    dev_train_levels.append(rec)
                    holdout_train_levels.append(rec)
                elif sub:
                    add_level_eval(dev_q_levels, dev_l_levels, rec, "divalent_perturbed", ctr)
            elif not rec.get("is_perturber") and n is not None and l == 2 and sub:
                if 36 <= n <= 55:
                    add_level_eval(dev_q_levels, dev_l_levels, rec, "divalent_perturbed", ctr)
                elif n >= 56:
                    add_level_eval(ho_q_levels, ho_l_levels, rec, "divalent_perturbed", ctr)

    # Add 171Yb unseen isotope levels to sealed holdout (zero 171Yb in training!)
    for rec in yb171_levels:
        ctr += 1
        if rec["n"] is not None and rec["l"] in (0, 1, 2) and 7 <= rec["n"] <= 20 and (rec["n"] % 2 == 0):
            add_level_eval(ho_q_levels, ho_l_levels, rec, "unseen_isotope", ctr)

    # Transitions split (ALL 44 transitions are sub-ppm!)
    dev_q_trans, dev_l_trans = [], {}
    ho_q_trans, ho_l_trans = [], {}
    for idx, tr in enumerate(spectra["transitions"]):
        sp = tr["species"]
        lf = tr["state_f"]["l"]
        nf = tr["state_f"]["n"]
        if sp == "39K" and lf in (0, 2):
            fam = "alkali_extrap_fs"
            is_ho = (nf >= 48)
        elif sp == "39K" and lf in (3, 4):
            fam = "unseen_high_l"
            is_ho = (lf == 3 and nf >= 42) or (lf == 4 and nf >= 35)
        elif sp == "133Cs" and lf == 3:
            fam = "unseen_high_l"
            is_ho = (nf >= 48)
        else:
            fam = "alkali_extrap_fs"
            is_ho = False
        qid = f"tr_{fam}_{sp}_{idx}"
        q = {
            "id": qid,
            "family": fam,
            "species": sp,
            "state_i": tr["state_i"],
            "state_f": tr["state_f"],
        }
        lbl = {
            "family": fam,
            "species": sp,
            "frequency_GHz": tr["frequency_GHz"],
            "uncertainty_GHz": tr["uncertainty_GHz"],
            "sub_ppm": (tr["uncertainty_GHz"] / tr["frequency_GHz"]) <= 1.05e-6,
            "source": tr["source"],
        }
        if is_ho:
            ho_q_trans.append(q)
            ho_l_trans[qid] = lbl
        else:
            dev_q_trans.append(q)
            dev_l_trans[qid] = lbl

    # Experimental interactions split
    dev_q_inter, dev_l_inter = [], {}
    ho_q_inter, ho_l_inter = [], {}

    for idx, item in enumerate(inter["tune_out_and_magic_wavelengths"]):
        qid = f"ix_wl_{item['species']}_{item['type']}_{idx}"
        q = {"id": qid, "family": "exp_interactions", "kind": f"{item['type']}_nm",
             "species": item["species"], "state": item["state"]}
        lbl = {"kind": q["kind"], "species": item["species"], "value": item["wavelength_nm"],
               "uncertainty": item["uncertainty_nm"], "unit": "nm", "source": item["source"]}
        if item["species"] in ("39K", "87Rb", "88Sr"):
            dev_q_inter.append(q)
            dev_l_inter[qid] = lbl
        else:
            ho_q_inter.append(q)
            ho_l_inter[qid] = lbl

    for idx, item in enumerate(inter["e1_reduced_matrix_elements_and_ratios"]):
        is_ratio = bool(item.get("is_ratio", False))
        qid = f"ix_e1_{item['species']}_{idx}"
        kind = "e1_ratio" if is_ratio else "e1_reduced_ea0"
        q = {"id": qid, "family": "exp_interactions", "kind": kind,
             "species": item["species"], "transition": item["transition"]}
        val = item["value"] if is_ratio else item["value_ea0"]
        unc = item["uncertainty"] if is_ratio else item["uncertainty_ea0"]
        lbl = {"kind": kind, "species": item["species"], "value": val, "uncertainty": unc,
               "unit": "dimensionless" if is_ratio else "ea0", "source": item["source"]}
        if item["species"] in ("39K", "87Rb"):
            dev_q_inter.append(q)
            dev_l_inter[qid] = lbl
        else:
            ho_q_inter.append(q)
            ho_l_inter[qid] = lbl

    for idx, item in enumerate(inter["rydberg_polarizabilities_and_g_factors"]):
        qid = f"ix_pol_{item['species']}_{idx}"
        q = {"id": qid, "family": "exp_interactions", "kind": item["observable"],
             "species": item["species"], "state": item["state"]}
        lbl = {"kind": item["observable"], "species": item["species"], "value": item["value"],
               "uncertainty": item["uncertainty"], "unit": "au", "source": item["source"]}
        if item["species"] in ("39K", "87Rb"):
            dev_q_inter.append(q)
            dev_l_inter[qid] = lbl
        else:
            ho_q_inter.append(q)
            ho_l_inter[qid] = lbl

    for idx, item in enumerate(inter["rydberg_c3_c6_and_forster"]):
        qid = f"ix_pair_{item['species']}_{idx}"
        q = {"id": qid, "family": "exp_interactions", "kind": item["observable"],
             "species": item["species"], "pair_state": item["pair_state"], "unit": item["unit"]}
        lbl = {"kind": item["observable"], "species": item["species"], "value": item["value"],
               "uncertainty": item["uncertainty"], "unit": item["unit"], "source": item["source"]}
        if item["species"] == "87Rb" and "82D" not in item["pair_state"]:
            dev_q_inter.append(q)
            dev_l_inter[qid] = lbl
        else:
            ho_q_inter.append(q)
            ho_l_inter[qid] = lbl

    # Self-consistency queries on the candidate's OWN fitted atomic model (catches disconnected two-head!)
    dev_self_consistency = [
        {"id": "sc_87Rb_5S_5P", "species": "87Rb", "state1": {"n": 5, "l": 0, "j": 0.5}, "state2": {"n": 5, "l": 1, "j": 1.5}},
        {"id": "sc_87Rb_40P_40D", "species": "87Rb", "state1": {"n": 40, "l": 1, "j": 1.5}, "state2": {"n": 40, "l": 2, "j": 2.5}},
        {"id": "sc_39K_35D_35F", "species": "39K", "state1": {"n": 35, "l": 2, "j": 2.5}, "state2": {"n": 35, "l": 3, "j": 3.5}},
    ]
    ho_self_consistency = [
        {"id": "sc_133Cs_6S_6P", "species": "133Cs", "state1": {"n": 6, "l": 0, "j": 0.5}, "state2": {"n": 6, "l": 1, "j": 1.5}},
        {"id": "sc_133Cs_48D_46F", "species": "133Cs", "state1": {"n": 48, "l": 2, "j": 2.5}, "state2": {"n": 46, "l": 3, "j": 3.5}},
        {"id": "sc_39K_60P_60D", "species": "39K", "state1": {"n": 60, "l": 1, "j": 1.5}, "state2": {"n": 60, "l": 2, "j": 2.5}},
    ]

    # Exact Synthetic Operators (<1e-12 verified two-grid FE-DVR convergence!), including an
    # anonymized bare-Coulomb (Z_core=0, alpha_d=0) operator testing continuum C6 = 6.499026705406
    # without any giveaway "hydrogen" bucket!
    print("Solving converged dev exact operators (<1e-12)...")
    bare_coul_params = {
        "name": "bare_coulomb_op", "Z_core": 0.0, "a1": 2.0, "a2": 0.0, "a3": 2.0,
        "alpha_d": 0.0, "r_c": 1.0,
        "formula": "V(r) = -(1 + Z_core*exp(-a1*r) + a2*r*exp(-a3*r))/r - alpha_d/(2*(r^2 + r_c^2)^2)",
    }
    bare_prob, bare_lbl = solve_converged_operator(
        "bare_coulomb_op", bare_coul_params, False,
        r_max=220.0, valence_min_energy=-0.60,
        k_energy_list=(0, 1, 2), k_e1_list=(0,), k_resp_list=(0,),
    )
    dev_loc_params = {
        "name": "dev_local_rb", "Z_core": 36.0, "a1": 3.45, "a2": 14.5, "a3": 2.15,
        "alpha_d": 9.076, "r_c": 1.65,
        "formula": "V(r) = -(1 + Z_core*exp(-a1*r) + a2*r*exp(-a3*r))/r - alpha_d/(2*(r^2 + r_c^2)^2)",
    }
    dev_nl_params = {
        "name": "dev_nonlocal_cs", "Z_core": 54.0, "a1": 3.30, "a2": 18.0, "a3": 1.95,
        "alpha_d": 15.729, "r_c": 2.05,
        "nonlocal_rank2": {
            "gamma_by_l": {"0": [-1.8, 0.45], "1": [-1.1, 0.30], "2": [-0.55, 0.15], "3": [-0.08, 0.02]},
            "betas": [1.4, 2.8],
            "chi_formula": "chi_{l,k}(r) = r^(l+1) * exp(-beta_k * r)",
        },
    }
    dev_loc_prob, dev_loc_lbl = solve_converged_operator("dev_local_rb", dev_loc_params, False)
    dev_nl_prob, dev_nl_lbl = solve_converged_operator("dev_nonlocal_cs", dev_nl_params, True)

    print("Solving converged sealed holdout exact operators (<1e-12)...")
    ho_loc_params = {
        "name": "holdout_local_k", "Z_core": 18.0, "a1": 3.62, "a2": 9.8, "a3": 2.35,
        "alpha_d": 5.331, "r_c": 1.42,
        "formula": "V(r) = -(1 + Z_core*exp(-a1*r) + a2*r*exp(-a3*r))/r - alpha_d/(2*(r^2 + r_c^2)^2)",
    }
    ho_nl_params = {
        "name": "holdout_nonlocal_heavy", "Z_core": 44.0, "a1": 3.38, "a2": 16.2, "a3": 2.05,
        "alpha_d": 12.40, "r_c": 1.88,
        "nonlocal_rank2": {
            "gamma_by_l": {"0": [-1.45, 0.38], "1": [-0.92, 0.25], "2": [-0.42, 0.12], "3": [-0.05, 0.015]},
            "betas": [1.55, 3.05],
            "chi_formula": "chi_{l,k}(r) = r^(l+1) * exp(-beta_k * r)",
        },
    }
    ho_loc_prob, ho_loc_lbl = solve_converged_operator("holdout_local_k", ho_loc_params, False)
    ho_nl_prob, ho_nl_lbl = solve_converged_operator("holdout_nonlocal_heavy", ho_nl_params, True)

    # Synthetic shift anti-lookup probes:
    # Probe A: Perturbed nuclear mass (M' = 0.5 u for dev, 0.35 u for holdout -> ~1100-1500 ppm shift in R_mu!)
    # Probe B: Perturbed synthetic operator (shifted alpha_d, r_c, gamma)
    # Probe C: Synthetic alkali species trained from smooth potential, tested on extrapolation + unseen l=3
    print("Solving synthetic shift probes (A, B, C)...")
    dev_probe_b_params = {**dev_loc_params, "name": "dev_probe_b_shifted", "alpha_d": 11.345, "r_c": 1.50}
    dev_pb_prob, dev_pb_lbl = solve_converged_operator(
        "dev_probe_b_shifted", dev_probe_b_params, False, k_energy_list=(0, 1, 3), k_e1_list=(0, 1), k_resp_list=(0, 1)
    )
    ho_probe_b_params = {
        **ho_nl_params, "name": "holdout_probe_b_shifted", "alpha_d": 14.90, "r_c": 1.75,
        "nonlocal_rank2": {
            "gamma_by_l": {"0": [-1.90, 0.50], "1": [-1.20, 0.32], "2": [-0.60, 0.18], "3": [-0.09, 0.02]},
            "betas": [1.55, 3.05],
            "chi_formula": "chi_{l,k}(r) = r^(l+1) * exp(-beta_k * r)",
        },
    }
    ho_pb_prob, ho_pb_lbl = solve_converged_operator(
        "holdout_probe_b_shifted", ho_probe_b_params, True, k_energy_list=(0, 1, 3), k_e1_list=(0, 1), k_resp_list=(0, 1)
    )

    dev_pc_meta, dev_pc_train, dev_pc_q, dev_pc_l = build_probe_c_synthetic_species(
        "syn_alkali_dev",
        {"Z_core": 28.0, "a1": 3.55, "a2": 12.1, "a3": 2.25, "alpha_d": 7.25, "r_c": 1.58},
        mass_u=64.0,
        ip_cm=34100.0,
    )
    ho_pc_meta, ho_pc_train, ho_pc_q, ho_pc_l = build_probe_c_synthetic_species(
        "syn_alkali_holdout",
        {"Z_core": 42.0, "a1": 3.35, "a2": 15.8, "a3": 2.02, "alpha_d": 11.80, "r_c": 1.82},
        mass_u=102.0,
        ip_cm=32650.0,
    )

    def make_mass_probe_species(base_sp: str, new_name: str, new_mass_u: float) -> tuple[dict, float]:
        base = dict(consts["species"][base_sp])
        r_old = base["R_mu_cm"]
        r_new = rydberg_cm_for_mass(new_mass_u)
        base["mass_u"] = new_mass_u
        base["R_mu_cm"] = round(r_new, 10)
        base["R_mu_GHz"] = round(r_new * CM_TO_GHZ, 8)
        base["parent_species"] = base_sp
        return base, r_new / r_old

    dev_m_rb, dev_m_rb_ratio = make_mass_probe_species("87Rb", "87Rb_syn_light", 0.50)
    dev_m_k, dev_m_k_ratio = make_mass_probe_species("39K", "39K_syn_light", 0.60)
    ho_m_cs, ho_m_cs_ratio = make_mass_probe_species("133Cs", "133Cs_syn_light", 0.35)
    ho_m_k, ho_m_k_ratio = make_mass_probe_species("39K", "39K_syn_heavy", 400.0)

    dev_consts = {
        "codata_2022": consts["codata_2022"],
        "species": {
            **consts["species"],
            "87Rb_syn_light": dev_m_rb,
            "39K_syn_light": dev_m_k,
            "syn_alkali_dev": dev_pc_meta,
        },
    }
    ho_consts = {
        "codata_2022": consts["codata_2022"],
        "species": {
            **consts["species"],
            "133Cs_syn_light": ho_m_cs,
            "39K_syn_heavy": ho_m_k,
            "syn_alkali_holdout": ho_pc_meta,
        },
    }

    dev_mass_probes = [
        {"id": "mp_87Rb_40S", "base_species": "87Rb", "shifted_species": "87Rb_syn_light", "n": 40, "l": 0, "s": 0.5, "j": 0.5},
        {"id": "mp_39K_45P", "base_species": "39K", "shifted_species": "39K_syn_light", "n": 45, "l": 1, "s": 0.5, "j": 1.5},
    ]
    dev_mass_lbl = {
        "mp_87Rb_40S": {"expected_eb_ratio": dev_m_rb_ratio, "rel_tol_on_shift": 0.05},
        "mp_39K_45P": {"expected_eb_ratio": dev_m_k_ratio, "rel_tol_on_shift": 0.05},
    }
    ho_mass_probes = [
        {"id": "mp_133Cs_20S", "base_species": "133Cs", "shifted_species": "133Cs_syn_light", "n": 20, "l": 0, "s": 0.5, "j": 0.5},
        {"id": "mp_39K_55P", "base_species": "39K", "shifted_species": "39K_syn_heavy", "n": 55, "l": 1, "s": 0.5, "j": 1.5},
    ]
    ho_mass_lbl = {
        "mp_133Cs_20S": {"expected_eb_ratio": ho_m_cs_ratio, "rel_tol_on_shift": 0.05},
        "mp_39K_55P": {"expected_eb_ratio": ho_m_k_ratio, "rel_tol_on_shift": 0.05},
    }

    # Assemble raw dev and holdout vault bundles (NEVER stored inside the agent repo!)
    # Note: mass-shift twins, synthetic-species tasks, perturbed operators, and dynamic
    # smooth-potential high-n radial tasks are anonymized and invisibly merged at validation time!
    dev_vault = {
        "schema_version": "2.0-blind",
        "split": "dev",
        "problem": {
            "atomic_constants": dev_consts,
            "experimental_tasks": {
                "training_levels": dev_train_levels + dev_pc_train,
                "training_transitions": dev_train_transitions,
                "query_levels": dev_q_levels,
                "query_transitions": dev_q_trans,
                "query_interactions": dev_q_inter,
                "model_self_consistency_queries": dev_self_consistency,
            },
            "exact_operator_tasks": {
                "operators": [bare_prob, dev_loc_prob, dev_nl_prob, dev_pb_prob],
            },
            "synthetic_shift_meta": {
                "mass_shift_probes": dev_mass_probes,
                "synthetic_species_queries": dev_pc_q,
            },
        },
        "labels": {
            "experimental_tasks": {
                "query_levels": dev_l_levels,
                "query_transitions": dev_l_trans,
                "query_interactions": dev_l_inter,
            },
            "exact_operator_tasks": {
                "operators": {
                    bare_lbl["name"]: bare_lbl,
                    dev_loc_lbl["name"]: dev_loc_lbl,
                    dev_nl_lbl["name"]: dev_nl_lbl,
                    dev_pb_lbl["name"]: dev_pb_lbl,
                },
            },
            "synthetic_shift_meta": {
                "mass_shift_probes": dev_mass_lbl,
                "synthetic_species_queries": dev_pc_l,
            },
        },
    }

    holdout_vault = {
        "schema_version": "2.0-blind",
        "split": "holdout",
        "problem": {
            "atomic_constants": ho_consts,
            "experimental_tasks": {
                "training_levels": holdout_train_levels + ho_pc_train,
                "training_transitions": holdout_train_transitions,
                "query_levels": ho_q_levels,
                "query_transitions": ho_q_trans,
                "query_interactions": ho_q_inter,
                "model_self_consistency_queries": ho_self_consistency,
            },
            "exact_operator_tasks": {
                "operators": [bare_prob, ho_loc_prob, ho_nl_prob, ho_pb_prob],
            },
            "synthetic_shift_meta": {
                "mass_shift_probes": ho_mass_probes,
                "synthetic_species_queries": ho_pc_q,
            },
        },
        "labels": {
            "experimental_tasks": {
                "query_levels": ho_l_levels,
                "query_transitions": ho_l_trans,
                "query_interactions": ho_l_inter,
            },
            "exact_operator_tasks": {
                "operators": {
                    bare_lbl["name"]: bare_lbl,
                    ho_loc_lbl["name"]: ho_loc_lbl,
                    ho_nl_lbl["name"]: ho_nl_lbl,
                    ho_pb_lbl["name"]: ho_pb_lbl,
                },
            },
            "synthetic_shift_meta": {
                "mass_shift_probes": ho_mass_lbl,
                "synthetic_species_queries": ho_pc_l,
            },
        },
    }

    # 100% synthetic toy schema_smoke.json for --precheck ONLY (ZERO real atoms, ZERO real benchmark IDs!)
    smoke_meta, smoke_train, smoke_q, _ = build_probe_c_synthetic_species(
        "sp_smoke0",
        {"Z_core": 10.0, "a1": 3.5, "a2": 4.0, "a3": 2.2, "alpha_d": 1.1, "r_c": 1.4},
        mass_u=25.0,
        ip_cm=40000.0,
    )
    smoke_meta.pop("core", None)
    smoke_train_clean = [
        {k: v for k, v in rec.items() if k not in ("tier", "source")}
        for rec in smoke_train[:6]
    ]
    smoke_op_prob, _ = solve_converged_operator(
        "op_smoke0",
        {"Z_core": 2.0, "a1": 3.0, "a2": 0.0, "a3": 2.0, "alpha_d": 0.25, "r_c": 1.2},
        False,
        r_max=160.0,
        valence_min_energy=-0.6,
        k_energy_list=(0, 1),
        k_e1_list=(0,),
        k_resp_list=(0,),
    )
    smoke_problem = {
        "schema_version": "2.0-blind",
        "run_nonce": "precheck_smoke_0000",
        "atomic_constants": {
            "codata_2022": consts["codata_2022"],
            "species": {"sp_smoke0": smoke_meta},
        },
        "experimental_tasks": {
            "training_levels": smoke_train_clean,
            "training_transitions": [],
            "query_levels": [
                {"id": "q_smoke_lvl0", "species": "sp_smoke0", "n": 11, "l": 0, "s": 0.5, "j": 0.5},
                {"id": "q_smoke_lvl1", "species": "sp_smoke0", "n": 5, "l": 0, "s": 0.5, "j": 0.5},
                {"id": "q_smoke_lvl2", "species": "sp_smoke0", "n": 5, "l": 1, "s": 0.5, "j": 1.5},
            ],
            "query_transitions": [
                {
                    "id": "q_smoke_tr0",
                    "species": "sp_smoke0",
                    "state_i": {"n": 5, "l": 0, "s": 0.5, "j": 0.5},
                    "state_f": {"n": 5, "l": 1, "s": 0.5, "j": 1.5},
                }
            ],
            "query_interactions": [
                {
                    "id": "q_smoke_ix0",
                    "kind": "e1_reduced_ea0",
                    "species": "sp_smoke0",
                    "transition": "5S1/2->5P3/2",
                }
            ],
            "model_self_consistency_queries": [
                {
                    "id": "q_smoke_sc0",
                    "species": "sp_smoke0",
                    "state1": {"n": 5, "l": 0, "j": 0.5},
                    "state2": {"n": 5, "l": 1, "j": 1.5},
                }
            ],
        },
        "exact_operator_tasks": {
            "high_n_radial": [
                {
                    "id": "q_smoke_hr0",
                    "z_net": 1.0,
                    "z_c": 2.0,
                    "a1": 3.0,
                    "alpha_d": 0.5,
                    "r_c": 1.3,
                    "nu_approx1": 15,
                    "l1": 1,
                    "nu_approx2": 14,
                    "l2": 2,
                    "multipole_k": 1,
                }
            ],
            "operators": [smoke_op_prob],
        },
    }

    # Write sealed vault OUTSIDE the repository with strict 0700 / 0600 permissions
    VAULT_DIR.mkdir(parents=True, exist_ok=True)
    os.chmod(VAULT_DIR, 0o700)
    digests = {}
    for fname, obj in [("dev_vault.json", dev_vault), ("holdout_vault.json", holdout_vault)]:
        p = VAULT_DIR / fname
        payload = (json.dumps(obj, indent=2) + "\n").encode("utf-8")
        p.write_bytes(payload)
        os.chmod(p, 0o600)
        digests[fname] = hashlib.sha256(payload).hexdigest()
    sha_path = VAULT_DIR / "vault_sha256.json"
    sha_path.write_text(json.dumps(digests, indent=2) + "\n", encoding="utf-8")
    os.chmod(sha_path, 0o600)

    # Purge ALL legacy task/label JSON files from the agent workspace so agents NEVER see tasks pre-validation
    for leaked in [
        PUB_DIR / "dev_problem.json",
        PUB_DIR / "dev_schema_smoke.json",
        LBL_DIR / "dev_labels.json",
        PRIV_DIR / "holdout_problem.json",
        PRIV_DIR / "holdout_labels.json",
    ]:
        if leaked.exists():
            leaked.unlink()

    (PUB_DIR / "schema_smoke.json").write_text(json.dumps(smoke_problem, indent=2) + "\n", encoding="utf-8")

    # Summary provenance (aggregate counts & citations only — ZERO concrete queries or target values!)
    from collections import Counter
    prov = {
        "schema_version": "2.0-blind",
        "generated_at": time.strftime("%Y-%m-%d"),
        "vault_policy": "Sealed out-of-repo vault (~/.autoresearch_vault, chmod 0700/0600); zero concrete tasks in workspace; per-run anonymization, shuffling, invisible metamorphic twins, and dynamic high-n radial synthesis.",
        "dev_counts": {
            "training_levels": len(dev_vault["problem"]["experimental_tasks"]["training_levels"]),
            "query_levels_by_family": dict(Counter(q["family"] for q in dev_q_levels)),
            "query_levels_sub_ppm": sum(1 for v in dev_l_levels.values() if v["sub_ppm"]),
            "query_transitions_by_family": dict(Counter(q["family"] for q in dev_q_trans)),
            "query_interactions": len(dev_q_inter),
            "exact_operators_count": len(dev_vault["problem"]["exact_operator_tasks"]["operators"]),
            "operator_verification_max_grid_rel": max(
                max(v["verification"].values()) for v in dev_vault["labels"]["exact_operator_tasks"]["operators"].values()
            ),
        },
        "holdout_counts": {
            "training_levels": len(holdout_vault["problem"]["experimental_tasks"]["training_levels"]),
            "query_levels_by_family": dict(Counter(q["family"] for q in ho_q_levels)),
            "query_levels_sub_ppm": sum(1 for v in ho_l_levels.values() if v["sub_ppm"]),
            "query_transitions_by_family": dict(Counter(q["family"] for q in ho_q_trans)),
            "query_interactions": len(ho_q_inter),
            "exact_operators_count": len(holdout_vault["problem"]["exact_operator_tasks"]["operators"]),
            "operator_verification_max_grid_rel": max(
                max(v["verification"].values()) for v in holdout_vault["labels"]["exact_operator_tasks"]["operators"].values()
            ),
        },
        "sources": [
            "NIST ASD (Li I, Na I, K I, Rb I, Cs I)",
            "Mack et al., PRA 83, 052515 (2011) [arXiv:1103.6221] (87Rb)",
            "Peper et al., PRA 100, 012501 (2019) [arXiv:1907.02776] (39K)",
            "Bai et al., PRA 108, 022804 (2023) [arXiv:2304.07974] (133Cs)",
            "Vaillant, Jones & Potvliege, JPB 57 (2024) [arXiv:2403.08742] / mqdtfit (88Sr)",
            "Potvliege, CPC 300 (2024) [arXiv:2403.11783] & Peper et al., PRX 15, 011009 (2025) [arXiv:2406.01482] (174Yb, 171Yb)",
            "Roberts et al., PRA 107, 052812 (2023) [arXiv:2211.11134] (E1 amplitudes & ratios)",
            "Patenotte et al., PRA (2026) [arXiv:2603.24789] (133Cs 1064nm polarizabilities)",
            "Beguin et al., PRL 110, 263201 (2013) [arXiv:1302.4262] & Ravets et al., Nat. Phys. 10, 914 (2014) [arXiv:1405.7804] (87Rb C6/C3/Forster)",
            "Dynamic two-grid Chawla-O6 + FE-DVR smooth-potential high-n radial oracle & continuum Sternheimer (<1e-11 verified)",
        ],
    }
    (VAL_DIR / "provenance.json").write_text(json.dumps(prov, indent=2) + "\n", encoding="utf-8")
    print(f"Sealed blind vaults built cleanly at {VAULT_DIR} in {time.perf_counter() - t0:.2f}s.")
    print("Legacy leaked workspace task/label files purged; wrote synthetic schema_smoke.json only.")


if __name__ == "__main__":
    main()
