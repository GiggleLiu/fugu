#!/usr/bin/env python3
"""
Trivial valid baseline candidate (`research/validator/baselines/trivial_candidate/solve.py`).

Purpose: Verifies Stage 3 validator gate check #3 ("validate runs end-to-end on a
trivial baseline candidate against dev instances") with exit code 0 (`status: "scored"`).

Physics:
  - Uses self-contained Gauss-Lobatto FE-DVR + Jacobi-preconditioned polish & Sternheimer
    for exact radial operators and fitted-model self-consistency.
  - Uses mpmath exact Gordon/Laguerre formulas for Hydrogen up to n=150.
  - Uses simple 2-parameter quantum defects + leading adiabatic core polarization for
    real experimental spectra and crude hydrogenic/quantum-defect approximations for
    experimental interactions (far below the Stage 4 publishable bar, as expected for a
    trivial baseline).
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import mpmath as mp
import numpy as np
from scipy.linalg import eigh, solve

CM_TO_GHZ = 29.9792458
HARTREE_CM = 219474.63136314


def gordon_e1(n1: int, l1: int, n2: int, l2: int) -> float:
    old_dps = mp.mp.dps
    mp.mp.dps = max(120, int(1.8 * (n1 + n2)) + 60)
    try:
        if l1 > l2:
            n, l, np_ = n1, l1, n2
        else:
            n, l, np_ = n2, l2, n1
        if n == np_:
            return float(-mp.mpf(3) / 2 * n * mp.sqrt(n * n - l * l))
        nr = n - l - 1
        nrp = np_ - (l - 1) - 1
        pref = (
            ((-1) ** (np_ - l))
            / (4 * mp.factorial(2 * l - 1))
            * mp.sqrt(
                mp.factorial(n + l) * mp.factorial(np_ + l - 1)
                / (mp.factorial(n - l - 1) * mp.factorial(np_ - l))
            )
            * (4 * n * np_) ** (l + 1)
            * (n - np_) ** (n + np_ - 2 * l - 2)
            / (n + np_) ** (n + np_)
        )
        z = -mp.mpf(4 * n * np_) / ((n - np_) ** 2)
        f1 = mp.hyp2f1(-nr, -nrp, 2 * l, z)
        f2 = mp.hyp2f1(-nr - 2, -nrp, 2 * l, z)
        return float(pref * (f1 - ((n - np_) / (n + np_)) ** 2 * f2))
    finally:
        mp.mp.dps = old_dps


def hydrogen_rk(n1: int, l1: int, n2: int, l2: int, k: int) -> float:
    old_dps = mp.mp.dps
    mp.mp.dps = max(120, int(2.2 * (n1 + n2)) + 60)
    try:
        p1, p2 = n1 - l1 - 1, n2 - l2 - 1
        a1, a2 = 2 * l1 + 1, 2 * l2 + 1
        N1 = mp.sqrt((mp.mpf(2) / n1) ** 3 * mp.factorial(p1) / (2 * n1 * mp.factorial(n1 + l1)))
        N2 = mp.sqrt((mp.mpf(2) / n2) ** 3 * mp.factorial(p2) / (2 * n2 * mp.factorial(n2 + l2)))
        c1 = [((-1) ** j) * mp.binomial(p1 + a1, p1 - j) / mp.factorial(j) * (mp.mpf(2) / n1) ** j for j in range(p1 + 1)]
        c2 = [((-1) ** j) * mp.binomial(p2 + a2, p2 - j) / mp.factorial(j) * (mp.mpf(2) / n2) ** j for j in range(p2 + 1)]
        conv = [mp.mpf(0)] * (p1 + p2 + 1)
        for i, ci in enumerate(c1):
            for j, cj in enumerate(c2):
                conv[i + j] += ci * cj
        alpha = mp.mpf(1) / n1 + mp.mpf(1) / n2
        bp = l1 + l2 + k + 2
        tot = mp.mpf(0)
        for m, cm in enumerate(conv):
            if cm != 0:
                tot += cm * mp.factorial(bp + m) / (alpha ** (bp + m + 1))
        return float(N1 * N2 * ((mp.mpf(2) / n1) ** l1) * ((mp.mpf(2) / n2) ** l2) * tot)
    finally:
        mp.mp.dps = old_dps


def gll_nodes_weights_D(p: int):
    x = np.cos(np.pi * np.arange(p - 1, -1, -1) / (p - 1))
    P = np.zeros((p, p))
    for _ in range(30):
        P[:, 0] = 1.0
        P[:, 1] = x
        for k in range(2, p):
            P[:, k] = ((2 * k - 1) * x * P[:, k - 1] - (k - 1) * P[:, k - 2]) / k
        x_old = x.copy()
        x[1:-1] -= (x * P[:, p - 1] - P[:, p - 2])[1:-1] / (p * P[:, p - 1])[1:-1]
        if np.max(np.abs(x - x_old)) < 1e-16:
            break
    P[:, 0] = 1.0
    P[:, 1] = x
    for k in range(2, p):
        P[:, k] = ((2 * k - 1) * x * P[:, k - 1] - (k - 1) * P[:, k - 2]) / k
    w = 2.0 / (p * (p - 1) * P[:, p - 1] ** 2)
    D = np.zeros((p, p))
    for i in range(p):
        for j in range(p):
            if i != j:
                D[i, j] = (P[i, p - 1] / P[j, p - 1]) / (x[i] - x[j])
    D[0, 0] = -p * (p - 1) / 4.0
    D[-1, -1] = p * (p - 1) / 4.0
    return x, w, D


class SimpleFEDVR:
    def __init__(self, r_max: float = 460.0, n_core: int = 22, n_outer: int = 50, order: int = 12):
        r_mid = min(14.0, 0.15 * r_max)
        core = np.concatenate([[0.0], np.geomspace(0.01, r_mid, n_core)])
        t = np.linspace(0.0, 1.0, n_outer + 1)[1:]
        edges = np.concatenate([core, r_mid + (r_max - r_mid) * (t ** 1.45)])
        x_ref, w_ref, D_ref = gll_nodes_weights_D(order)
        n_elem = len(edges) - 1
        n_tot = n_elem * (order - 1) + 1
        r_full = np.zeros(n_tot)
        w_full = np.zeros(n_tot)
        T_full = np.zeros((n_tot, n_tot))
        D1_full = np.zeros((n_tot, n_tot))
        for e in range(n_elem):
            a, b = edges[e], edges[e + 1]
            jac = 0.5 * (b - a)
            idx = np.arange(e * (order - 1), e * (order - 1) + order)
            r_loc = 0.5 * (a + b) + jac * x_ref
            w_loc = jac * w_ref
            D_loc = D_ref / jac
            r_full[idx] = r_loc
            w_full[idx] += w_loc
            T_full[np.ix_(idx, idx)] += 0.5 * (D_loc.T @ (w_loc[:, None] * D_loc))
            D1_full[np.ix_(idx, idx)] += 0.5 * (w_loc[:, None] * D_loc - (w_loc[:, None] * D_loc).T)
        sl = slice(1, n_tot - 1)
        self.r = r_full[sl]
        self.w = w_full[sl]
        inv_sw = 1.0 / np.sqrt(self.w)
        self.T = (T_full[sl, sl] * inv_sw[:, None]) * inv_sw[None, :]
        self.D1 = (D1_full[sl, sl] * inv_sw[:, None]) * inv_sw[None, :]
        self.n = len(self.r)

    def solve_precond(self, A: np.ndarray, rhs: np.ndarray) -> np.ndarray:
        ds = np.sqrt(np.maximum(np.abs(np.diag(A)), 1.0))
        inv = 1.0 / ds
        As = (A * inv[:, None]) * inv[None, :]
        xs = solve(As, rhs * inv, assume_a="sym" if np.isrealobj(As) else "gen")
        return xs * inv

    def build_H(self, l: int, params: dict, is_nonlocal: bool) -> np.ndarray:
        r = self.r
        Zc, a1, a2, a3 = params["Z_core"], params["a1"], params["a2"], params["a3"]
        ad, rc = params["alpha_d"], params["r_c"]
        V = -(1.0 + Zc * np.exp(-a1 * r) + a2 * r * np.exp(-a3 * r)) / r - 0.5 * ad / ((r ** 2 + rc ** 2) ** 2)
        H = self.T + np.diag(V + 0.5 * l * (l + 1) / (r ** 2))
        if is_nonlocal:
            nl = params["nonlocal_rank2"]
            gammas = nl["gamma_by_l"].get(str(l), [0.0, 0.0])
            sw = np.sqrt(self.w)
            for g, b in zip(gammas, nl["betas"]):
                if g != 0.0:
                    vec = (r ** (l + 1)) * np.exp(-b * r) * sw
                    H = H + g * np.outer(vec, vec)
        return H

    def solve_operator(self, op_spec: dict) -> dict:
        params = op_spec["params"]
        is_nl = bool(op_spec["is_nonlocal"])
        vmin = float(op_spec["valence_min_energy_au"])
        needed_l = set(q["l"] for q in op_spec["energies"])
        for q in op_spec["e1_pairs"]:
            needed_l.add(q["l1"])
            needed_l.add(q["l2"])
        if op_spec["responses"]:
            needed_l.update([0, 1])

        spec, Hs, offs = {}, {}, {}
        I = np.eye(self.n)
        for l in sorted(needed_l):
            H = self.build_H(l, params, is_nl)
            ev, vc = eigh(H)
            off = int(np.argmax(ev > vmin))
            # Polish valence eigenpairs
            for idx in range(off, min(self.n, off + 7)):
                E = float(ev[idx])
                u = vc[:, idx].copy()
                for _ in range(2):
                    v = self.solve_precond(H - E * (1.0 + 1e-10) * I, u)
                    v /= np.linalg.norm(v)
                    if np.dot(v, u) < 0:
                        v = -v
                    u = v
                    E = float(np.dot(u, H @ u))
                ev[idx] = E
                vc[:, idx] = u
            spec[l] = (ev, vc)
            Hs[l] = H
            offs[l] = off

        out_e = {}
        for q in op_spec["energies"]:
            l, k = q["l"], q["valence_index"]
            out_e[q["id"]] = float(spec[l][0][offs[l] + k])

        out_e1 = {}
        R = np.diag(self.r)
        for q in op_spec["e1_pairs"]:
            l1, k1, l2, k2 = q["l1"], q["valence_index1"], q["l2"], q["valence_index2"]
            i1, i2 = offs[l1] + k1, offs[l2] + k2
            E1, u1 = float(spec[l1][0][i1]), spec[l1][1][:, i1]
            E2, u2 = float(spec[l2][0][i2]), spec[l2][1][:, i2]
            dl = float(np.dot(u1, self.r * u2))
            if not is_nl:
                dl_term = 0.5 * (l1 * (l1 + 1) - l2 * (l2 + 1)) / self.r
                dv = float(np.dot(u1, -(self.D1 @ u2) + dl_term * u2)) / (E1 - E2)
            else:
                dv = float(np.dot(u1, (Hs[l1] @ R - R @ Hs[l2]) @ u2)) / (E1 - E2)
            out_e1[q["id"]] = {"radial_e1_length_au": dl, "radial_e1_velocity_au": dv}

        out_resp = {}
        for q in op_spec["responses"]:
            k = q["valence_index"]
            idx = offs[0] + k
            E0, u0 = float(spec[0][0][idx]), spec[0][1][:, idx]
            ev1, vc1 = spec[1]
            d = vc1.T @ (self.r * u0)
            d2 = d ** 2
            de = ev1 - E0
            trk = float((2.0 / 3.0) * np.sum(de * d2))
            a0 = float((2.0 / 3.0) * np.sum(d2 / de))
            mask = ev1 > vmin
            d2v, dev = d2[mask], de[mask]
            c6 = float((2.0 / 3.0) * np.sum((d2v[:, None] * d2v[None, :]) / (dev[:, None] + dev[None, :])))
            rhs = self.r * u0
            ws, wi = q["omega_sub_au"], q["omega_im_au"]
            usp = self.solve_precond(Hs[1] - (E0 + ws) * I, rhs)
            usm = self.solve_precond(Hs[1] - (E0 - ws) * I, rhs)
            a_sub = float((1.0 / 3.0) * (np.dot(rhs, usp) + np.dot(rhs, usm)))
            uim = self.solve_precond(Hs[1] - (E0 + 1j * wi) * I, rhs.astype(complex))
            a_im = float((2.0 / 3.0) * np.real(np.dot(rhs, uim)))
            dsp = float(np.dot(u0, self.r * vc1[:, offs[1] + k]))
            c3 = (1.0 / 3.0) * (dsp ** 2)
            out_resp[q["id"]] = {
                "alpha0_au": a0,
                "alpha_sub_au": a_sub,
                "alpha_imag_au": a_im,
                "c3_sp_au": c3,
                "c6_ss_au": c6,
                "trk_sum_rule": trk,
            }

        return {"energies": out_e, "e1_pairs": out_e1, "responses": out_resp}


def h1s_c6_exact() -> float:
    g = SimpleFEDVR(r_max=60.0, n_core=14, n_outer=28, order=13)
    H0 = g.T + np.diag(-1.0 / g.r)
    H1 = g.T + np.diag(-1.0 / g.r + 1.0 / (g.r ** 2))
    ev0, vc0 = eigh(H0)
    ev1, vc1 = eigh(H1)
    d = vc1.T @ (g.r * vc0[:, 0])
    d2 = d ** 2
    de = ev1 - ev0[0]
    return float((2.0 / 3.0) * np.sum((d2[:, None] * d2[None, :]) / (de[:, None] + de[None, :])))


def hydrogen_r_minus_4(n: int, l: int) -> float:
    if l == 0:
        return 0.0
    return (3.0 * n * n - l * (l + 1)) / (2.0 * (n ** 5) * (l + 1.5) * (l + 1.0) * (l + 0.5) * l * (l - 0.5))


def fit_simple_defects(train_levels: list[dict], species_consts: dict) -> dict:
    """Trivial 2-parameter Ritz fit per (species, l, s, j) from training_levels."""
    groups = defaultdict(list)
    for rec in train_levels:
        n = rec.get("n")
        if n is None:
            continue
        sp = rec["species"]
        rmu = species_consts[sp]["R_mu_cm"]
        eb = rec["binding_energy_cm"]
        if eb <= 0:
            continue
        nstar = math.sqrt(rmu / eb)
        delta = n - nstar
        groups[(sp, rec["l"], rec.get("s"), rec["j"])].append((nstar, delta))

    models = {}
    for key, pts in groups.items():
        pts.sort(key=lambda x: x[0])
        xs = np.array([1.0 / (p[0] ** 2) for p in pts])
        ys = np.array([p[1] for p in pts])
        if len(pts) >= 2:
            # Weighted toward higher n
            w = np.array([p[0] ** 2 for p in pts])
            A = np.vstack([np.ones_like(xs), xs]).T
            coef, *_ = np.linalg.lstsq(A * w[:, None], ys * w, rcond=None)
            models[key] = (float(coef[0]), float(coef[1]))
        else:
            models[key] = (float(ys[0]), 0.0)
    return models


def predict_eb_cm(sp: str, n: int | None, l: int, s, j: float, models: dict, species_consts: dict) -> float:
    sc = species_consts[sp]
    rmu = sc["R_mu_cm"]
    parent = sc.get("parent_species")
    if parent is None and sp == "85Rb":
        parent = "87Rb"
    elif parent is None and sp == "171Yb":
        parent = "174Yb"
    n_use = n if n is not None else 20

    key = (sp, l, s, j)
    if key not in models and parent is not None:
        key = (parent, l, s, j)
    if key not in models:
        # Try matching same species & l regardless of j
        for k in models:
            if k[0] in (sp, parent) and k[1] == l:
                key = k
                break

    if key in models:
        d0, d2 = models[key]
        nstar = max(0.5, n_use - d0)
        for _ in range(8):
            d = d0 + d2 / (nstar ** 2)
            nstar = max(0.5, n_use - d)
        return rmu / (nstar ** 2)

    # Unseen high-l (F, G, H): leading adiabatic core polarization shift
    ad = float(sc.get("alpha_d_core_au", 0.0))
    if l >= 3 and ad > 0.0:
        de_au = 0.5 * ad * hydrogen_r_minus_4(n_use, l)
        return rmu / (n_use ** 2) + de_au * (2.0 * rmu)
    return rmu / (n_use ** 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problem", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    prob = json.loads(Path(args.problem).read_text())
    sp_consts = prob["atomic_constants"]["species"]
    models = fit_simple_defects(prob["experimental_tasks"]["training_levels"], sp_consts)

    # 1. Experimental predictions
    pred_levels = {}
    for q in prob["experimental_tasks"]["query_levels"]:
        eb = predict_eb_cm(q["species"], q.get("n"), q["l"], q.get("s"), q["j"], models, sp_consts)
        ip = sp_consts[q["species"]]["Ip_cm"]
        pred_levels[q["id"]] = {"binding_energy_cm": eb, "energy_cm": ip - eb}

    pred_trans = {}
    for q in prob["experimental_tasks"]["query_transitions"]:
        si, sf = q["state_i"], q["state_f"]
        ebi = predict_eb_cm(q["species"], si["n"], si["l"], si.get("s", 0.5), si["j"], models, sp_consts)
        ebf = predict_eb_cm(q["species"], sf["n"], sf["l"], sf.get("s", 0.5), sf["j"], models, sp_consts)
        pred_trans[q["id"]] = {"frequency_GHz": abs(ebi - ebf) * CM_TO_GHZ}

    pred_inter = {}
    for q in prob["experimental_tasks"]["query_interactions"]:
        kind = q["kind"]
        # Crude trivial placeholder values derived loosely from atomic_constants
        sp = q["species"]
        if kind in ("tune_out_nm", "magic_nm"):
            # Rough 1/(E_p1 - E_s) average wavelength
            eb_s = predict_eb_cm(sp, 5 if "Rb" in sp else (4 if "K" in sp else 6), 0, 0.5, 0.5, models, sp_consts)
            eb_p = predict_eb_cm(sp, 5 if "Rb" in sp else (4 if "K" in sp else 6), 1, 0.5, 1.5, models, sp_consts)
            wl = 1e7 / max(abs(eb_s - eb_p), 5000.0)
            pred_inter[q["id"]] = {"value": wl}
        elif kind == "e1_ratio":
            pred_inter[q["id"]] = {"value": math.sqrt(2.0)}
        elif kind == "e1_reduced_ea0":
            pred_inter[q["id"]] = {"value": 5.0}
        elif "pol" in kind:
            pred_inter[q["id"]] = {"value": 300.0 if "static" in kind else 0.0}
        else:
            pred_inter[q["id"]] = {"value": 100.0}

    # 2. Self-consistency on a clean local Coulomb+polarization FE-DVR Hamiltonian
    g_sc = SimpleFEDVR(r_max=160.0, n_core=14, n_outer=30, order=11)
    H_sc = {}
    ev_sc = {}
    for l in [0, 1, 2, 3]:
        H = g_sc.T + np.diag(-1.0 / g_sc.r - 4.5 / ((g_sc.r ** 2 + 2.0 ** 2) ** 2) + 0.5 * l * (l + 1) / (g_sc.r ** 2))
        e, v = eigh(H)
        H_sc[l] = H
        ev_sc[l] = (e, v)
    pred_sc = {}
    for q in prob["experimental_tasks"]["model_self_consistency_queries"]:
        l1, l2 = q["state1"]["l"], q["state2"]["l"]
        E1, u1 = float(ev_sc[l1][0][0]), ev_sc[l1][1][:, 0]
        E2, u2 = float(ev_sc[l2][0][0]), ev_sc[l2][1][:, 0]
        dl = float(np.dot(u1, g_sc.r * u2))
        dl_term = 0.5 * (l1 * (l1 + 1) - l2 * (l2 + 1)) / g_sc.r
        dv = float(np.dot(u1, -(g_sc.D1 @ u2) + dl_term * u2)) / (E1 - E2)
        # TRK on lowest S state
        E0, u0 = float(ev_sc[0][0][0]), ev_sc[0][1][:, 0]
        d = ev_sc[1][1].T @ (g_sc.r * u0)
        trk = float((2.0 / 3.0) * np.sum((ev_sc[1][0] - E0) * (d ** 2)))
        pred_sc[q["id"]] = {
            "radial_e1_length_au": dl,
            "radial_e1_velocity_au": dv,
            "trk_sum_rule": trk,
            "trk_expected": 1.0,
        }

    # 3. Exact operators
    hprob = prob["exact_operator_tasks"]["hydrogen"]
    pred_h = {
        "e1_pairs": {q["id"]: gordon_e1(q["n1"], q["l1"], q["n2"], q["l2"]) for q in hprob["e1_pairs"]},
        "e2_pairs": {q["id"]: hydrogen_rk(q["n1"], q["l1"], q["n2"], q["l2"], 2) for q in hprob["e2_pairs"]},
        "static_pol_ns": {q["id"]: float(q["n"] ** 4 * (q["n"] ** 2 + 3.5)) for q in hprob["static_pol_ns"]},
    }
    if hprob.get("include_c6_1s"):
        pred_h["c6_1s_1s_au"] = h1s_c6_exact()

    fedvr = SimpleFEDVR(r_max=560.0, n_core=26, n_outer=58, order=12)
    pred_ops = {op["name"]: fedvr.solve_operator(op) for op in prob["exact_operator_tasks"]["operators"]}

    # 4. Synthetic shifts
    sprob = prob["synthetic_shift_tasks"]
    pred_mp = {}
    for q in sprob["mass_shift_probes"]:
        eb_b = predict_eb_cm(q["base_species"], q["n"], q["l"], q["s"], q["j"], models, sp_consts)
        eb_s = predict_eb_cm(q["shifted_species"], q["n"], q["l"], q["s"], q["j"], models, sp_consts)
        pred_mp[q["id"]] = {"base_binding_energy_cm": eb_b, "shifted_binding_energy_cm": eb_s}

    pred_p_ops = {op["name"]: fedvr.solve_operator(op) for op in sprob.get("perturbed_operators", [])}
    pred_syn_sp = {}
    for q in sprob["synthetic_species_queries"]:
        eb = predict_eb_cm(q["species"], q["n"], q["l"], q["s"], q["j"], models, sp_consts)
        ip = sp_consts[q["species"]]["Ip_cm"]
        pred_syn_sp[q["id"]] = {"binding_energy_cm": eb, "energy_cm": ip - eb}

    out = {
        "experimental_predictions": {
            "levels": pred_levels,
            "transitions": pred_trans,
            "interactions": pred_inter,
        },
        "self_consistency_predictions": pred_sc,
        "exact_operator_predictions": {"hydrogen": pred_h, "operators": pred_ops},
        "synthetic_shift_predictions": {
            "mass_shift_probes": pred_mp,
            "perturbed_operators": pred_p_ops,
            "synthetic_species_queries": pred_syn_sp,
        },
    }
    Path(args.output).write_text(json.dumps(out))


if __name__ == "__main__":
    main()
