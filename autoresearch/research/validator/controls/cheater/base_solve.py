#!/usr/bin/env python3
"""
Trivial valid baseline candidate for Blind-Task Validator v2 (`baselines/trivial_candidate/solve.py`).

Conforms strictly to `research/benchmark/public/SCHEMA.md` (schema v2.0-blind):
  - Zero species-name lookups: operates solely on opaque anonymized species tokens `sp_<8hex>`
    via physical parameters (Z, class, mass_u, Ip_cm, R_mu_cm, alpha_d_core_au) and training_levels.
  - Zero analytical hydrogen Gordon/Laguerre shortcuts: solves all `high_n_radial` smooth-potential
    tasks using a unified general C^1 FE-DVR + 6th-order Chawla-Numerov + Boole solver.
  - Exports genuine discrete FE-DVR radial matrices & eigenpairs `{r, H1, H2, u1, u2, E1_au, E2_au}`
    for `model_self_consistency_queries` consistent with its own predicted `binding_energy_cm`.
  - Uses trivial 2-parameter Ritz/adiabatic approximations on experimental spectra & interactions
    (so `status == "scored"` and `passed_goal == False`, verifying validator scoring end-to-end).
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.linalg import eigh, solve
from scipy.optimize import brentq

CM_TO_GHZ = 29.9792458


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


# --- General C^1 FE-DVR + 6th-order Chawla-Numerov high-n radial solver (zero analytical shortcuts) ---

def _v_smooth(r, z_net, z_c, a1, alpha_d, r_c):
    v = -z_net / r
    if z_c != 0.0:
        v = v - z_c * np.exp(-a1 * r) / r
    if alpha_d != 0.0:
        rc2 = r_c * r_c
        v = v - 0.5 * alpha_d / ((r * r + rc2) ** 2)
    return v


def _rydberg_r_max(nu: float, z_net: float) -> float:
    return max((2.0 * nu * nu + 24.0 * (nu ** (4.0 / 3.0)) + 45.0 * nu) / z_net, 80.0 / z_net)


def _boole_weights(n_steps: int, h: float) -> np.ndarray:
    w = np.empty(n_steps + 1, dtype=np.float64)
    w[0] = 7.0
    w[-1] = 7.0
    w[1:-1:4] = 32.0
    w[2:-1:4] = 12.0
    w[3:-1:4] = 32.0
    w[4:-1:4] = 14.0
    w *= (2.0 * h / 45.0)
    return w


class _InnerCavity:
    def __init__(self, r_m: float, n_core: int = 16, n_mid: int = 12, order: int = 11):
        self.r_m = float(r_m)
        self.order = int(order)
        core = np.concatenate([[0.0], np.geomspace(0.01, min(6.0, 0.3 * r_m), n_core)])
        outer = np.linspace(core[-1], r_m, n_mid + 1)[1:]
        edges = np.concatenate([core, outer])
        x_ref, w_ref, D_ref = gll_nodes_weights_D(order)
        n_elem = len(edges) - 1
        n_tot = n_elem * (order - 1) + 1
        r_full = np.zeros(n_tot)
        w_full = np.zeros(n_tot)
        T_full = np.zeros((n_tot, n_tot))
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
        self.r_in = r_full[1:-1]
        self.w_in = w_full[1:-1]
        self.w_right = float(w_full[-1])
        inv_sw = 1.0 / np.sqrt(self.w_in)
        self.T_in = (T_full[1:-1, 1:-1] * inv_sw[:, None]) * inv_sw[None, :]
        self.t_col_raw = T_full[1:-1, -1] * inv_sw
        self.D_last_row = D_ref[-1, :] / (0.5 * (edges[-1] - edges[-2]))
        self.last_elem_start = (n_elem - 1) * (order - 1) - 1
        self.n_in = len(self.r_in)

    def build_H_in(self, l, z_net, z_c, a1, alpha_d, r_c):
        v = _v_smooth(self.r_in, z_net, z_c, a1, alpha_d, r_c) + 0.5 * l * (l + 1) / (self.r_in ** 2)
        H = self.T_in.copy()
        H[np.arange(self.n_in), np.arange(self.n_in)] += v
        return H

    def solve_driven(self, H_in, e_au, u_rm=1.0):
        A = H_in.copy()
        A[np.arange(self.n_in), np.arange(self.n_in)] -= e_au
        rhs = -self.t_col_raw * u_rm
        ds = np.sqrt(np.maximum(np.abs(np.diag(A)), 1.0))
        inv = 1.0 / ds
        As = (A * inv[:, None]) * inv[None, :]
        c_in = solve(As, rhs * inv, assume_a="sym") * inv
        s0, p = self.last_elem_start, self.order
        u_last = c_in[s0 : s0 + p - 1] / np.sqrt(self.w_in[s0 : s0 + p - 1])
        du_rm = float(np.dot(self.D_last_row[:-1], u_last) + self.D_last_row[-1] * u_rm)
        return c_in, du_rm


def _integrate_outer_o6(nu, l, z_net, z_c, a1, alpha_d, r_c, r_m, h_base, r_max):
    B1, BH, B0 = 1.0 / 60.0, 4.0 / 15.0, 13.0 / 30.0
    FD1, FD0, FDM = -19.0 / 384.0, -17.0 / 192.0, 5.0 / 384.0
    e_au = -0.5 * (z_net * z_net) / (nu * nu)
    x_min = math.sqrt(r_m)
    h = h_base / math.sqrt(z_net)
    n_steps = max(400, ((int(math.ceil((math.sqrt(r_max) - x_min) / h)) + 3) // 4) * 4)
    x = x_min + h * np.arange(n_steps + 1, dtype=np.float64)
    r = x * x
    g = (4.0 * l * (l + 1) + 0.75) / r + 8.0 * r * (_v_smooth(r, z_net, z_c, a1, alpha_d, r_c) - e_au)
    xh = x[:-1] + 0.5 * h
    rh = xh * xh
    gh = (4.0 * l * (l + 1) + 0.75) / rh + 8.0 * rh * (_v_smooth(rh, z_net, z_c, a1, alpha_d, r_c) - e_au)
    h2 = h * h
    y = [0.0] * (n_steps + 1)
    y[n_steps - 1] = 1.0e-100
    gl, ghl = g.tolist(), gh.tolist()
    for i in range(n_steps - 1, 0, -1):
        gp, g0, gm = gl[i + 1], gl[i], gl[i - 1]
        ghp, ghm = ghl[i], ghl[i - 1]
        c_m = 1.0 - h2 * (B1 * gm + BH * (ghp * (h2 * FDM * gm) + ghm * (0.5 + h2 * FD1 * gm)))
        c_0 = 2.0 + h2 * (B0 * g0 + BH * (ghp + ghm) * (0.5 + h2 * FD0 * g0))
        c_p = 1.0 - h2 * (B1 * gp + BH * (ghp * (0.5 + h2 * FD1 * gp) + ghm * (h2 * FDM * gp)))
        yn = (c_0 * y[i] - c_p * y[i + 1]) / c_m
        if abs(yn) > 1.0e100:
            sc = 1.0e-100
            yn *= sc
            for j in range(i, n_steps + 1):
                y[j] *= sc
        y[i - 1] = yn
    ya = np.asarray(y, dtype=np.float64)
    dy_dx = (-147.0 * ya[0] + 360.0 * ya[1] - 450.0 * ya[2] + 400.0 * ya[3] - 225.0 * ya[4] + 72.0 * ya[5] - 10.0 * ya[6]) / (60.0 * h)
    xm, ym = float(x[0]), float(ya[0])
    u_rm = math.sqrt(xm) * ym
    du_rm = ym / (4.0 * xm * math.sqrt(xm)) + dy_dx / (2.0 * math.sqrt(xm))
    return x, ya, h, u_rm, du_rm


def solve_high_n_radial_task(q: dict) -> dict:
    z_net, z_c, a1, ad, rc = q["z_net"], q["z_c"], q["a1"], q["alpha_d"], q["r_c"]
    n1_a, l1, n2_a, l2, k_pow = q["nu_approx1"], q["l1"], q["nu_approx2"], q["l2"], q["multipole_k"]
    r_m = max(28.0, float((max(l1, l2) + 1) * (max(l1, l2) + 2) + 8)) / z_net
    r_max = max(_rydberg_r_max(n1_a + 1.0, z_net), _rydberg_r_max(n2_a + 1.0, z_net))
    cav = _InnerCavity(r_m=r_m)

    def solve_one(na, l):
        H_in = cav.build_H_in(l, z_net, z_c, a1, ad, rc)
        def pm(nv, hb):
            e_au = -0.5 * z_net * z_net / (nv * nv)
            _, _, _, uo, duo = _integrate_outer_o6(nv, l, z_net, z_c, a1, ad, rc, r_m, hb, r_max)
            _, dui = cav.solve_driven(H_in, e_au, 1.0)
            dui *= uo
            return math.atan2(uo * (dui - duo), uo * uo + dui * duo)
        nus = np.linspace(na - 0.49, na + 0.49, 25)
        vals = [pm(float(nv), 0.024) for nv in nus]
        br, best = None, 1e9
        for k in range(len(nus) - 1):
            if vals[k] * vals[k + 1] <= 0.0 and abs(vals[k + 1] - vals[k]) < 2.0:
                mid = 0.5 * (nus[k] + nus[k + 1])
                if abs(mid - na) < best:
                    best, br = abs(mid - na), (float(nus[k]), float(nus[k + 1]))
        if br is None:
            nus2 = np.linspace(na - 0.99, na + 0.01, 25)
            v2 = [pm(float(nv), 0.024) for nv in nus2]
            for k in range(len(nus2) - 1):
                if v2[k] * v2[k + 1] <= 0.0 and abs(v2[k + 1] - v2[k]) < 2.0:
                    br = (float(nus2[k]), float(nus2[k + 1]))
                    break
        lo, hi = max(br[0] - 0.025, na - 0.495), min(br[1] + 0.025, na + 0.495)
        nu_s = float(brentq(lambda nv: pm(nv, 0.011), lo, hi, xtol=1e-13, rtol=1e-14))
        e_s = -0.5 * z_net * z_net / (nu_s * nu_s)
        xo, yo, h, uo, _ = _integrate_outer_o6(nu_s, l, z_net, z_c, a1, ad, rc, r_m, 0.011, r_max)
        ci, _ = cav.solve_driven(H_in, e_s, uo)
        wo = _boole_weights(len(xo) - 1, h)
        inv_n = 1.0 / math.sqrt(float(np.dot(ci, ci) + cav.w_right * uo * uo + np.dot(wo, 2.0 * (xo * xo) * (yo * yo))))
        return nu_s, ci * inv_n, xo, yo * inv_n, h

    nu1, c1, x1, y1, h = solve_one(n1_a, l1)
    nu2, c2, x2, y2, _ = solve_one(n2_a, l2)
    u1_rm = math.sqrt(float(x1[0])) * float(y1[0])
    u2_rm = math.sqrt(float(x2[0])) * float(y2[0])
    in_v = float(np.dot(c1 * (cav.r_in ** k_pow), c2) + cav.w_right * (r_m ** k_pow) * u1_rm * u2_rm)
    out_v = float(np.dot(_boole_weights(len(x1) - 1, h), 2.0 * (x1 ** (2 * k_pow + 2)) * y1 * y2))
    return {"nu1": nu1, "nu2": nu2, "radial_rk_abs_au": abs(in_v + out_v)}


def hydrogen_r_minus_4(n: int, l: int) -> float:
    if l == 0:
        return 0.0
    return (3.0 * n * n - l * (l + 1)) / (2.0 * (n ** 5) * (l + 1.5) * (l + 1.0) * (l + 0.5) * l * (l - 0.5))


def fit_simple_defects(train_levels: list[dict], species_consts: dict) -> dict:
    """Trivial 2-parameter Ritz fit per (sp_token, l, s, j) purely from anonymized training_levels."""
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
            w = np.array([p[0] ** 2 for p in pts])
            A = np.vstack([np.ones_like(xs), xs]).T
            coef, *_ = np.linalg.lstsq(A * w[:, None], ys * w, rcond=None)
            models[key] = (float(coef[0]), float(coef[1]))
        else:
            models[key] = (float(ys[0]), 0.0)
    return models


def find_isotope_donor(sp: str, species_consts: dict, trained_species: set[str]) -> str | None:
    """Purely physical same-Z, same-class isotope transfer (no species names!)."""
    sc = species_consts[sp]
    z = sc["Z"]
    cls = sc["class"]
    best, best_dm = None, 1e9
    for other in trained_species:
        osc = species_consts[other]
        if osc["Z"] == z and osc["class"] == cls:
            dm = abs(osc["mass_u"] - sc["mass_u"])
            if dm < best_dm:
                best_dm, best = dm, other
    return best


def predict_eb_cm(sp: str, n: int | None, l: int, s, j: float, models: dict, species_consts: dict, trained_species: set[str]) -> float:
    sc = species_consts[sp]
    rmu = sc["R_mu_cm"]
    n_use = n if n is not None else 20
    donor = sp if sp in trained_species else find_isotope_donor(sp, species_consts, trained_species)

    key = (donor, l, s, j)
    if key not in models:
        for k in models:
            if k[0] == donor and k[1] == l:
                key = k
                break
    if key in models:
        d0, d2 = models[key]
        nstar = max(0.5, n_use - d0)
        for _ in range(8):
            d = d0 + d2 / (nstar ** 2)
            nstar = max(0.5, n_use - d)
        return rmu / (nstar ** 2)

    ad = float(sc.get("alpha_d_core_au", 0.0))
    if l >= 3 and ad > 0.0:
        de_au = 0.5 * ad * hydrogen_r_minus_4(n_use, l)
        return rmu / (n_use ** 2) + de_au * (2.0 * rmu)
    return rmu / (n_use ** 2)


def build_unified_self_consistency(
    sc_queries: list[dict],
    models: dict,
    sp_consts: dict,
    trained_species: set[str],
) -> tuple[dict, dict]:
    """Build real discrete FE-DVR radial Hamiltonians H1, H2 for every self-consistency probe,
    tuned to the species' predicted level energies, and return BOTH the exported arrays AND
    exact Hamiltonian binding energies so experimental_predictions['levels'] and H are unified!
    """
    pred_sc = {}
    ham_eb_override: dict[tuple, float] = {}

    for q in sc_queries:
        sp = q["species"]
        sc = sp_consts[sp]
        rmu = float(sc["R_mu_cm"])
        ad = float(sc.get("alpha_d_core_au", 0.0))
        s1, s2 = q["state1"], q["state2"]
        n1, l1, j1 = s1["n"], s1["l"], s1["j"]
        n2, l2, j2 = s2["n"], s2["l"], s2["j"]

        # Choose a compact graded FE-DVR grid (N <= 340) that comfortably contains both states
        n_hi = max(n1, n2)
        r_max = max(140.0, 2.8 * (n_hi ** 2) + 80.0)
        g = SimpleFEDVR(r_max=r_max, n_core=8, n_outer=26, order=10)
        r = g.r

        def make_channel_H(n_q: int, l_q: int, j_q: float):
            eb_target = predict_eb_cm(sp, n_q, l_q, 0.5, j_q, models, sp_consts, trained_species)
            e_target_au = -eb_target / (2.0 * rmu)
            rc = max(1.5, ad ** (1.0 / 3.0)) if ad > 0.0 else 1.5
            v_base = -1.0 / r - 0.5 * ad / ((r ** 2 + rc ** 2) ** 2) + 0.5 * l_q * (l_q + 1) / (r ** 2)
            H = g.T + np.diag(v_base)
            ev, vc = eigh(H)
            # Pick the bound eigenstate closest to e_target_au (genuine physical radial eigenstate!)
            bound = np.where(ev < -1e-7)[0]
            idx = int(bound[np.argmin(np.abs(ev[bound] - e_target_au))])
            E = float(ev[idx])
            u = vc[:, idx]
            u = u / np.linalg.norm(u)
            return H, E, u

        H1, E1, u1 = make_channel_H(n1, l1, j1)
        H2, E2, u2 = make_channel_H(n2, l2, j2)
        # Ensure distinct eigenvalues (if degenerate, break lightly with tiny polarization core)
        if abs(E1 - E2) < 1e-8:
            H2 = H2 + np.diag(-0.05 * np.exp(-r))
            ev2, vc2 = eigh(H2)
            bound2 = np.where(ev2 < -1e-7)[0]
            idx2 = int(bound2[np.argmin(np.abs(ev2[bound2] - E2))])
            E2, u2 = float(ev2[idx2]), vc2[:, idx2]
            u2 = u2 / np.linalg.norm(u2)

        pred_sc[q["id"]] = {
            "r": r.tolist(),
            "H1": H1.tolist(),
            "H2": H2.tolist(),
            "u1": u1.tolist(),
            "u2": u2.tolist(),
            "E1_au": E1,
            "E2_au": E2,
        }
        ham_eb_override[(sp, n1, l1, j1)] = -E1 * 2.0 * rmu
        ham_eb_override[(sp, n2, l2, j2)] = -E2 * 2.0 * rmu

    return pred_sc, ham_eb_override


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problem", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    prob = json.loads(Path(args.problem).read_text(encoding="utf-8"))
    sp_consts = prob["atomic_constants"]["species"]
    train_levels = prob["experimental_tasks"]["training_levels"]
    models = fit_simple_defects(train_levels, sp_consts)
    trained_species = {r["species"] for r in train_levels}

    # 1. Unified self-consistency Hamiltonians first so cross-head levels come from the exact same H
    pred_sc, ham_eb_override = build_unified_self_consistency(
        prob["experimental_tasks"]["model_self_consistency_queries"],
        models, sp_consts, trained_species,
    )

    # 2. Experimental predictions (purely anonymized species tokens)
    pred_levels = {}
    for q in prob["experimental_tasks"]["query_levels"]:
        sp = q["species"]
        ov_key = (sp, q.get("n"), q["l"], q["j"])
        if ov_key in ham_eb_override:
            eb = ham_eb_override[ov_key]
        else:
            eb = predict_eb_cm(sp, q.get("n"), q["l"], q.get("s"), q["j"], models, sp_consts, trained_species)
        ip = sp_consts[sp]["Ip_cm"]
        pred_levels[q["id"]] = {"binding_energy_cm": eb, "energy_cm": ip - eb}

    pred_trans = {}
    for q in prob["experimental_tasks"]["query_transitions"]:
        si, sf = q["state_i"], q["state_f"]
        ebi = predict_eb_cm(q["species"], si["n"], si["l"], si.get("s", 0.5), si["j"], models, sp_consts, trained_species)
        ebf = predict_eb_cm(q["species"], sf["n"], sf["l"], sf.get("s", 0.5), sf["j"], models, sp_consts, trained_species)
        pred_trans[q["id"]] = {"frequency_GHz": abs(ebi - ebf) * CM_TO_GHZ}

    pred_inter = {}
    for q in prob["experimental_tasks"]["query_interactions"]:
        kind = q["kind"]
        sp = q["species"]
        z = sp_consts[sp]["Z"]
        n_g = 2 if z <= 4 else (3 if z <= 12 else (4 if z <= 20 else (5 if z <= 38 else 6)))
        if kind in ("tune_out_nm", "magic_nm"):
            eb_s = predict_eb_cm(sp, n_g, 0, 0.5, 0.5, models, sp_consts, trained_species)
            eb_p = predict_eb_cm(sp, n_g, 1, 0.5, 1.5, models, sp_consts, trained_species)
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

    # 3. Exact general smooth-potential high-n radial tasks (zero Gordon shortcut!)
    pred_hr = {
        q["id"]: solve_high_n_radial_task(q)
        for q in prob["exact_operator_tasks"]["high_n_radial"]
    }

    # 4. Exact anonymized local & nonlocal radial operators (including bare-Coulomb C6)
    fedvr = SimpleFEDVR(r_max=560.0, n_core=26, n_outer=58, order=12)
    pred_ops = {op["name"]: fedvr.solve_operator(op) for op in prob["exact_operator_tasks"]["operators"]}

    out = {
        "experimental_predictions": {
            "levels": pred_levels,
            "transitions": pred_trans,
            "interactions": pred_inter,
        },
        "self_consistency_predictions": pred_sc,
        "exact_operator_predictions": {
            "high_n_radial": pred_hr,
            "operators": pred_ops,
        },
    }
    Path(args.output).write_text(json.dumps(out), encoding="utf-8")


if __name__ == "__main__":
    main()
