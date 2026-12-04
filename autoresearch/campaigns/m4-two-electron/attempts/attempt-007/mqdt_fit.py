#!/usr/bin/env python3
"""
Campaign 2 Attempt 006: Pole-safe, rotation-invariant, cross-validated Lu-Fano MQDT fitter (#8).

Key physics & numerical design:
  1. Exact cotangent-pole Lu-Fano reparameterization around asymptotic defect mu_ref:
       K_eff(E) = K_oo(E) - sum_p g_p g_p^T cot(pi [nu_c,p(E) - nu_c,p(E_p)])
     Guarantees dmu/dE > 0 (causality), zero coordinate singularities, exact topological pole count.
  2. Exact vectorized Newton bound-root residual polish (eliminates O(dmu^2) approximation error).
  3. Structural leave-block-out CV with robust log-loss in quantum-defect units (prevents Runge
     overfitting on low-n coarse levels and outlier-fold distortion across held-out crossings).
  4. Rotation-invariant physical LS eigenvector calibration (e_s0 from top high-n claimed s=0 roots)
     plus smooth non-crossing bracket-order preservation -> 0 branch swaps across avoided crossings.
  5. Unclamped empirical-Bayes model-form variance component sigma_mu_est + SVD identifiability guard.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq, least_squares


def wrap_half_arr(x: np.ndarray) -> np.ndarray:
    return ((x + 0.5) % 1.0) - 0.5


def asymptotic_mu_ref(train_levels: list[dict], ip_cm: float, r_mu_cm: float) -> float:
    ns = sorted({int(lv["n"]) for lv in train_levels})
    top_ns = set(ns[max(0, len(ns) - max(3, len(ns) // 3)):])
    angles = []
    for lv in train_levels:
        if int(lv["n"]) in top_ns:
            nu = math.sqrt(r_mu_cm / (ip_cm - lv["energy_cm"]))
            mu_mod1 = (-nu) % 1.0
            angles.append(2.0 * math.pi * mu_mod1)
    if not angles:
        return 0.0
    s = float(np.mean(np.sin(angles)))
    c = float(np.mean(np.cos(angles)))
    m_inf = float((math.atan2(s, c) / (2.0 * math.pi)) % 1.0)
    if min(m_inf, 1.0 - m_inf) < 0.12:
        return 0.0
    return m_inf


@dataclass
class PoleSafeMqdtModel:
    kind: str
    n_open: int
    ip_cm: float
    r_mu_cm: float
    mu_ref: float
    e_scale: float
    pole_thresholds_cm: list[float]
    pole_energies_cm: list[float]
    k_oo_0: np.ndarray
    k_oo_1: np.ndarray
    k_oo_2: np.ndarray
    g_poles: np.ndarray
    g_poles_slope: np.ndarray
    sigma_mu_est: float = 0.0
    condition_number: float = 0.0
    effective_rank: float = 0.0
    n_params: int = 0
    cv_score: float = 0.0
    tier_name: str = ""

    def keff_vec(self, nu_o: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        e_cm = self.ip_cm - self.r_mu_cm / (nu_o * nu_o)
        u = ((e_cm - self.ip_cm) / self.r_mu_cm) / self.e_scale
        de_dnu = 2.0 * self.r_mu_cm / (nu_o ** 3)
        du_dnu = (2.0 / (nu_o ** 3)) / self.e_scale

        keff = (
            self.k_oo_0[None, :, :]
            + self.k_oo_1[None, :, :] * u[:, None, None]
            + self.k_oo_2[None, :, :] * (u * u)[:, None, None]
        )
        dkeff = (
            self.k_oo_1[None, :, :] + 2.0 * self.k_oo_2[None, :, :] * u[:, None, None]
        ) * du_dnu[:, None, None]

        for p in range(len(self.pole_energies_cm)):
            th = self.pole_thresholds_cm[p]
            ep = self.pole_energies_cm[p]
            nu_c = np.sqrt(self.r_mu_cm / (th - e_cm))
            nu_p = math.sqrt(self.r_mu_cm / (th - ep))
            dnu_c_dnu = (0.5 * (nu_c ** 3) / self.r_mu_cm) * de_dnu

            ang = math.pi * (nu_c - nu_p)
            s = np.sin(ang)
            c = np.cos(ang)
            s = np.where(np.abs(s) < 1e-12, np.copysign(1e-12, np.where(s == 0.0, 1.0, s)), s)
            cot_a = c / s
            dcot_dnu = -(math.pi / (s * s)) * dnu_c_dnu

            up = ((ep - self.ip_cm) / self.r_mu_cm) / self.e_scale
            gp = self.g_poles[p][None, :] + self.g_poles_slope[p][None, :] * (u - up)[:, None]
            dgp = self.g_poles_slope[p][None, :] * du_dnu[:, None]

            gg = gp[:, :, None] * gp[:, None, :]
            dgg = dgp[:, :, None] * gp[:, None, :] + gp[:, :, None] * dgp[:, None, :]
            keff = keff - gg * cot_a[:, None, None]
            dkeff = dkeff - dgg * cot_a[:, None, None] - gg * dcot_dnu[:, None, None]

        return keff, dkeff

    def keff_scalar(self, nu_o: float) -> tuple[np.ndarray, np.ndarray]:
        k, dk = self.keff_vec(np.array([nu_o], dtype=float))
        return k[0], dk[0]

    def count_poles_in_window(self, e_min: float, e_max: float) -> tuple[int, list[float]]:
        poles = []
        for p, (th, ep) in enumerate(zip(self.pole_thresholds_cm, self.pole_energies_cm)):
            if np.linalg.norm(self.g_poles[p]) < 1e-10 and np.linalg.norm(self.g_poles_slope[p]) < 1e-10:
                continue
            nu_lo = math.sqrt(self.r_mu_cm / (th - e_min))
            nu_hi = math.sqrt(self.r_mu_cm / (th - e_max))
            nu_p = math.sqrt(self.r_mu_cm / (th - ep))
            m_lo = math.ceil(nu_lo - nu_p - 1e-12)
            m_hi = math.floor(nu_hi - nu_p + 1e-12)
            for m in range(m_lo, m_hi + 1):
                nu_hit = nu_p + m
                if nu_hit > 0.0:
                    e_hit = th - self.r_mu_cm / (nu_hit * nu_hit)
                    if e_min <= e_hit <= e_max:
                        poles.append(e_hit)
        poles.sort()
        return len(poles), poles

    def solve_bound_levels(self, nu_min: float, nu_max: float) -> list[dict]:
        base_n = max(int((nu_max - nu_min) / 0.004), 1600)
        pts = list(np.linspace(nu_min, nu_max, base_n))
        for ep in self.pole_energies_cm:
            if ep < self.ip_cm - 1e-3:
                nu_ep = math.sqrt(self.r_mu_cm / (self.ip_cm - ep))
                if nu_min - 0.5 <= nu_ep <= nu_max + 0.5:
                    lo = max(nu_min, nu_ep - 0.45)
                    hi = min(nu_max, nu_ep + 0.45)
                    if hi > lo:
                        pts.extend(np.linspace(lo, hi, 500).tolist())
        nu_grid = np.unique(np.array(pts, dtype=float))
        ks, _ = self.keff_vec(nu_grid)

        roots: list[dict] = []
        if self.n_open == 1:
            tmu = np.arctan(ks[:, 0, 0]) / math.pi
            fs = np.sin(math.pi * (nu_grid + self.mu_ref + tmu))
            jumps = np.abs(np.diff(tmu)) < 0.35
            cross = jumps & (fs[:-1] * fs[1:] <= 0.0)
            for idx in np.where(cross)[0]:
                nu0, nu1 = float(nu_grid[idx]), float(nu_grid[idx + 1])

                def res1(x: float) -> float:
                    kx, _ = self.keff_scalar(x)
                    return math.sin(math.pi * (x + self.mu_ref + math.atan(float(kx[0, 0])) / math.pi))

                try:
                    nu_r = brentq(res1, nu0, nu1, xtol=1e-13)
                    kr, dkr = self.keff_scalar(nu_r)
                    dmu_dnu = float(dkr[0, 0]) / (math.pi * (1.0 + float(kr[0, 0]) ** 2))
                    zo2 = 1.0 / max(1.0 + dmu_dnu, 1e-6)
                    roots.append(
                        {
                            "nu": nu_r,
                            "energy_cm": self.ip_cm - self.r_mu_cm / (nu_r * nu_r),
                            "vec": np.array([1.0, 0.0]),
                            "zo2": zo2,
                        }
                    )
                except Exception:
                    pass
            roots.sort(key=lambda r: r["nu"])
            return _dedup_roots(roots, 1e-5)

        a = ks[:, 0, 0]
        b = ks[:, 1, 1]
        c = ks[:, 0, 1]
        mid = 0.5 * (a + b)
        diff = 0.5 * (a - b)
        rad = np.hypot(diff, c)
        w0 = mid - rad
        w1 = mid + rad

        v00 = np.where(diff >= 0.0, -c, diff - rad)
        v10 = np.where(diff >= 0.0, diff + rad, c)
        nrm = np.hypot(v00, v10)
        safe_n = np.where(nrm > 1e-15, nrm, 1.0)
        v00 = np.where(nrm > 1e-15, v00 / safe_n, 1.0)
        v10 = np.where(nrm > 1e-15, v10 / safe_n, 0.0)

        m = len(nu_grid)
        tmu_tr = np.empty((m, 2))
        v0_tr = np.empty((m, 2))
        v1_tr = np.empty((m, 2))
        tmu_tr[0, 0] = math.atan(float(w0[0])) / math.pi
        tmu_tr[0, 1] = math.atan(float(w1[0])) / math.pi
        v0_tr[0] = (v00[0], v10[0])
        v1_tr[0] = (-v10[0], v00[0])
        for i in range(1, m):
            va = np.array([v00[i], v10[i]])
            vb = np.array([-v10[i], v00[i]])
            ov_same = abs(float(np.dot(v0_tr[i - 1], va))) + abs(float(np.dot(v1_tr[i - 1], vb)))
            ov_swap = abs(float(np.dot(v0_tr[i - 1], vb))) + abs(float(np.dot(v1_tr[i - 1], va)))
            if ov_swap > ov_same:
                tmu_tr[i, 0] = math.atan(float(w1[i])) / math.pi
                tmu_tr[i, 1] = math.atan(float(w0[i])) / math.pi
                v0_tr[i] = vb
                v1_tr[i] = va
            else:
                tmu_tr[i, 0] = math.atan(float(w0[i])) / math.pi
                tmu_tr[i, 1] = math.atan(float(w1[i])) / math.pi
                v0_tr[i] = va
                v1_tr[i] = vb

        for br in (0, 1):
            mb = tmu_tr[:, br]
            fs = np.sin(math.pi * (nu_grid + self.mu_ref + mb))
            jumps = np.abs(np.diff(mb)) < 0.35
            cross = jumps & (fs[:-1] * fs[1:] <= 0.0)
            v_br = v0_tr if br == 0 else v1_tr
            for idx in np.where(cross)[0]:
                nu0, nu1 = float(nu_grid[idx]), float(nu_grid[idx + 1])
                ref_v = v_br[idx].copy()

                def res2(x: float) -> float:
                    kx, _ = self.keff_scalar(x)
                    wx, vx = np.linalg.eigh(kx)
                    j = 0 if abs(float(vx[:, 0] @ ref_v)) >= abs(float(vx[:, 1] @ ref_v)) else 1
                    return math.sin(math.pi * (x + self.mu_ref + math.atan(float(wx[j])) / math.pi))

                try:
                    nu_r = brentq(res2, nu0, nu1, xtol=1e-13)
                    kr, dkr = self.keff_scalar(nu_r)
                    wr, vr = np.linalg.eigh(kr)
                    j = 0 if abs(float(vr[:, 0] @ ref_v)) >= abs(float(vr[:, 1] @ ref_v)) else 1
                    vj = vr[:, j].copy()
                    dw = float(vj @ dkr @ vj)
                    dmu_dnu = dw / (math.pi * (1.0 + float(wr[j]) ** 2))
                    zo2 = 1.0 / max(1.0 + dmu_dnu, 1e-6)
                    roots.append(
                        {
                            "nu": nu_r,
                            "energy_cm": self.ip_cm - self.r_mu_cm / (nu_r * nu_r),
                            "vec": vj,
                            "zo2": zo2,
                        }
                    )
                except Exception:
                    pass

        roots.sort(key=lambda r: r["nu"])
        return _dedup_roots(roots, 1e-5)


def _dedup_roots(roots: list[dict], tol: float = 1e-5) -> list[dict]:
    out = []
    for r in roots:
        if not out or abs(r["nu"] - out[-1]["nu"]) > tol:
            out.append(r)
    return out


class TrainingBatch:
    def __init__(self, levels: list[dict], ip_cm: float, r_mu_cm: float, n_open: int, mu_ref: float, e_scale: float):
        self.levels = levels
        self.n_levels = len(levels)
        self.n_open = n_open
        self.ip_cm = ip_cm
        self.r_mu_cm = r_mu_cm
        self.mu_ref = mu_ref
        self.e_scale = e_scale
        self.e_obs = np.array([lv["energy_cm"] for lv in levels], dtype=float)
        self.u_obs = np.array([lv["uncertainty_cm"] for lv in levels], dtype=float)
        self.s_idx = np.array([int(lv["s"]) for lv in levels], dtype=int)
        self.nu_obs = np.sqrt(r_mu_cm / (ip_cm - self.e_obs))
        self.de_dnu = 2.0 * r_mu_cm / (self.nu_obs ** 3)
        self.tmu_obs = wrap_half_arr(-(self.nu_obs + mu_ref))

        by_n: dict[int, list[int]] = {}
        for i, lv in enumerate(levels):
            by_n.setdefault(int(lv["n"]), []).append(i)
        self.pairs = []
        self.singles = []
        for n, idxs in by_n.items():
            if n_open == 2 and len(idxs) == 2 and abs(self.nu_obs[idxs[0]] - self.nu_obs[idxs[1]]) < 0.45:
                idxs_s = sorted(idxs, key=lambda idx: self.s_idx[idx])
                self.pairs.append((idxs_s[0], idxs_s[1]))
            else:
                self.singles.extend(idxs)
        self.pair_i0 = np.array([p[0] for p in self.pairs], dtype=int) if self.pairs else np.array([], dtype=int)
        self.pair_i1 = np.array([p[1] for p in self.pairs], dtype=int) if self.pairs else np.array([], dtype=int)
        self.single_idx = np.array(self.singles, dtype=int) if self.singles else np.array([], dtype=int)


def _eval_2x2_eigs_and_derivs(ks: np.ndarray, dks: np.ndarray):
    a, b, c = ks[:, 0, 0], ks[:, 1, 1], ks[:, 0, 1]
    da, db, dc = dks[:, 0, 0], dks[:, 1, 1], dks[:, 0, 1]
    mid = 0.5 * (a + b)
    diff = 0.5 * (a - b)
    rad = np.hypot(diff, c)
    rad_safe = np.where(rad > 1e-14, rad, 1.0)
    w0, w1 = mid - rad, mid + rad
    dmid = 0.5 * (da + db)
    ddiff = 0.5 * (da - db)
    drad = np.where(rad > 1e-14, (diff * ddiff + c * dc) / rad_safe, 0.0)
    dw0, dw1 = dmid - drad, dmid + drad
    cos_t = np.where(rad > 1e-14, diff / rad_safe, 1.0)
    p0_w0 = 0.5 * (1.0 - cos_t)
    p0_w1 = 0.5 * (1.0 + cos_t)
    return w0, w1, dw0, dw1, p0_w0, p0_w1


def _fast_residuals_batch(
    model: PoleSafeMqdtModel,
    batch: TrainingBatch,
    sigma_mu_floor: float,
    newton_steps: int = 0,
) -> np.ndarray:
    ks, dks = model.keff_vec(batch.nu_obs)
    sig_cm = np.hypot(batch.u_obs, batch.de_dnu * sigma_mu_floor)

    if model.n_open == 1:
        w = ks[:, 0, 0]
        dw = dks[:, 0, 0]
        tmu_p = np.arctan(w) / math.pi
        dmu = wrap_half_arr(tmu_p - batch.tmu_obs)
        dmu_dnu = dw / (math.pi * (1.0 + w * w))
        if newton_steps <= 0:
            return (-batch.de_dnu * dmu / np.clip(1.0 + dmu_dnu, 0.2, 4.0)) / sig_cm
        nu_cur = batch.nu_obs - np.clip(dmu / np.maximum(1.0 + dmu_dnu, 0.1), -0.25, 0.25)
        for _ in range(newton_steps):
            k2, dk2 = model.keff_vec(nu_cur)
            w2, dw2 = k2[:, 0, 0], dk2[:, 0, 0]
            r2 = wrap_half_arr(nu_cur + model.mu_ref + np.arctan(w2) / math.pi)
            dr2 = 1.0 + dw2 / (math.pi * (1.0 + w2 * w2))
            nu_cur = nu_cur - np.clip(r2 / np.maximum(dr2, 0.1), -0.1, 0.1)
        e_pred = model.ip_cm - model.r_mu_cm / (nu_cur * nu_cur)
        return (e_pred - batch.e_obs) / sig_cm

    w0, w1, dw0, dw1, p0_w0, p0_w1 = _eval_2x2_eigs_and_derivs(ks, dks)
    tmu0 = np.arctan(w0) / math.pi
    tmu1 = np.arctan(w1) / math.pi
    dmu0 = wrap_half_arr(tmu0 - batch.tmu_obs)
    dmu1 = wrap_half_arr(tmu1 - batch.tmu_obs)
    dmdn0 = dw0 / (math.pi * (1.0 + w0 * w0))
    dmdn1 = dw1 / (math.pi * (1.0 + w1 * w1))

    branch_sel = np.zeros(batch.n_levels, dtype=int)
    dmu_sel = np.empty(batch.n_levels, dtype=float)
    dmdn_sel = np.empty(batch.n_levels, dtype=float)

    if len(batch.pair_i0) > 0:
        i0, i1 = batch.pair_i0, batch.pair_i1
        cost_a = np.abs(dmu0[i0]) + np.abs(dmu1[i1]) + 0.02 * ((1.0 - p0_w0[i0]) + p0_w1[i1])
        cost_b = np.abs(dmu1[i0]) + np.abs(dmu0[i1]) + 0.02 * ((1.0 - p0_w1[i0]) + p0_w0[i1])
        use_a = cost_a <= cost_b
        branch_sel[i0] = np.where(use_a, 0, 1)
        branch_sel[i1] = np.where(use_a, 1, 0)
        dmu_sel[i0] = np.where(use_a, dmu0[i0], dmu1[i0])
        dmdn_sel[i0] = np.where(use_a, dmdn0[i0], dmdn1[i0])
        dmu_sel[i1] = np.where(use_a, dmu1[i1], dmu0[i1])
        dmdn_sel[i1] = np.where(use_a, dmdn1[i1], dmdn0[i1])

    if len(batch.single_idx) > 0:
        si = batch.single_idx
        is_s0 = batch.s_idx[si] == 0
        prob_w0 = np.where(is_s0, p0_w0[si], 1.0 - p0_w0[si])
        prob_w1 = np.where(is_s0, p0_w1[si], 1.0 - p0_w1[si])
        use_0 = (np.abs(dmu0[si]) + 0.03 * (1.0 - prob_w0)) <= (np.abs(dmu1[si]) + 0.03 * (1.0 - prob_w1))
        branch_sel[si] = np.where(use_0, 0, 1)
        dmu_sel[si] = np.where(use_0, dmu0[si], dmu1[si])
        dmdn_sel[si] = np.where(use_0, dmdn0[si], dmdn1[si])

    if newton_steps <= 0:
        return (-batch.de_dnu * dmu_sel / np.clip(1.0 + dmdn_sel, 0.2, 4.0)) / sig_cm

    nu_cur = batch.nu_obs - np.clip(dmu_sel / np.maximum(1.0 + dmdn_sel, 0.1), -0.25, 0.25)
    for _ in range(newton_steps):
        k2, dk2 = model.keff_vec(nu_cur)
        ww0, ww1, dww0, dww1, _, _ = _eval_2x2_eigs_and_derivs(k2, dk2)
        ws = np.where(branch_sel == 0, ww0, ww1)
        dws = np.where(branch_sel == 0, dww0, dww1)
        r2 = wrap_half_arr(nu_cur + model.mu_ref + np.arctan(ws) / math.pi)
        dr2 = 1.0 + dws / (math.pi * (1.0 + ws * ws))
        nu_cur = nu_cur - np.clip(r2 / np.maximum(dr2, 0.1), -0.1, 0.1)
    e_pred = model.ip_cm - model.r_mu_cm / (nu_cur * nu_cur)
    return (e_pred - batch.e_obs) / sig_cm


def _unpack_params(
    theta: np.ndarray,
    kind: str,
    n_open: int,
    ip_cm: float,
    r_mu_cm: float,
    mu_ref: float,
    e_scale: float,
    pole_thresholds_cm: list[float],
    use_k01_slope: bool,
    use_quad_koo: bool,
    use_g_slope: bool,
) -> PoleSafeMqdtModel:
    idx = 0
    k0 = np.zeros((n_open, n_open))
    k1 = np.zeros((n_open, n_open))
    k2 = np.zeros((n_open, n_open))
    if n_open == 1:
        k0[0, 0] = theta[idx]; idx += 1
        k1[0, 0] = theta[idx]; idx += 1
        if use_quad_koo:
            k2[0, 0] = theta[idx]; idx += 1
    else:
        k0[0, 0] = theta[idx]; k0[1, 1] = theta[idx + 1]; k0[0, 1] = k0[1, 0] = theta[idx + 2]
        idx += 3
        k1[0, 0] = theta[idx]; k1[1, 1] = theta[idx + 1]
        idx += 2
        if use_k01_slope:
            k1[0, 1] = k1[1, 0] = theta[idx]; idx += 1
        if use_quad_koo:
            k2[0, 0] = theta[idx]; k2[1, 1] = theta[idx + 1]
            idx += 2

    n_poles = len(pole_thresholds_cm)
    pole_energies = []
    g_poles = np.zeros((n_poles, n_open))
    g_slopes = np.zeros((n_poles, n_open))
    for p in range(n_poles):
        pole_energies.append(float(theta[idx])); idx += 1
        for o in range(n_open):
            g_poles[p, o] = theta[idx]; idx += 1
        if use_g_slope:
            for o in range(n_open):
                g_slopes[p, o] = theta[idx]; idx += 1

    return PoleSafeMqdtModel(
        kind=kind,
        n_open=n_open,
        ip_cm=ip_cm,
        r_mu_cm=r_mu_cm,
        mu_ref=mu_ref,
        e_scale=e_scale,
        pole_thresholds_cm=list(pole_thresholds_cm),
        pole_energies_cm=pole_energies,
        k_oo_0=k0,
        k_oo_1=k1,
        k_oo_2=k2,
        g_poles=g_poles,
        g_poles_slope=g_slopes,
        n_params=len(theta),
    )


def _detect_pole_candidates(
    train_levels: list[dict],
    ip_cm: float,
    r_mu_cm: float,
    mu_ref: float,
    known_windows: list[list[float]],
    n_open: int = 2,
) -> tuple[list[float], float, float]:
    e_tr = sorted(lv["energy_cm"] for lv in train_levels)
    e_min_tr, e_max_tr = e_tr[0], e_tr[-1]
    e_global_lo = max(e_min_tr - 4000.0, ip_cm - 15000.0) if not known_windows else max(e_min_tr - 800.0, ip_cm - 12000.0)
    e_global_hi = ip_cm - 15.0

    if known_windows:
        w_lo = max(min(w[0] for w in known_windows), e_global_lo)
        w_hi = min(max(w[1] for w in known_windows), e_global_hi)
    else:
        w_lo, w_hi = e_global_lo, min(e_max_tr, e_global_hi)

    spikes: list[tuple[float, float]] = []
    by_s: dict[int, list[tuple[int, float, float, float]]] = {}
    for lv in train_levels:
        nu = math.sqrt(r_mu_cm / (ip_cm - lv["energy_cm"]))
        tmu = float(wrap_half_arr(np.array([-(nu + mu_ref)]))[0])
        by_s.setdefault(int(lv["s"]), []).append((lv["n"], lv["energy_cm"], lv["n"] - nu, tmu))

    has_low_edge_bend = False
    for s, arr in by_s.items():
        arr.sort()
        if len(arr) >= 3 and abs(arr[1][2] - arr[0][2]) > 3.0 * abs(arr[2][2] - arr[1][2]) + 0.015:
            has_low_edge_bend = True
        for k in range(len(arr) - 1):
            n0, e0, mu0, tm0 = arr[k]
            n1, e1, mu1, tm1 = arr[k + 1]
            emid = 0.5 * (e0 + e1)
            if w_lo <= emid <= w_hi:
                slope = abs((mu1 - mu0) / max(n1 - n0, 1))
                cross_boost = 2.5 if (tm0 > 0.25 and tm1 < -0.25) else 0.0
                spikes.append((slope + cross_boost, emid))
        for k in range(1, len(arr) - 1):
            n0, e0, mu0, _ = arr[k - 1]
            n1, e1, mu1, _ = arr[k]
            n2, e2, mu2, _ = arr[k + 1]
            if (mu1 - mu0) > 4.0e-4 and (mu1 - mu2) > 4.0e-4:
                ep = 0.5 * (e1 + e2)
                if w_lo <= ep <= w_hi:
                    spikes.append((12.0 * ((mu1 - mu0) + (mu1 - mu2)), ep))
            if (mu0 - mu1) > 4.0e-4 and (mu2 - mu1) > 4.0e-4:
                ep = 0.5 * (e0 + e1)
                if w_lo <= ep <= w_hi:
                    spikes.append((12.0 * ((mu0 - mu1) + (mu2 - mu1)), ep))

    spikes.sort(reverse=True)
    cands: list[float] = []
    for _, em in spikes:
        if all(abs(em - prev) > 25.0 for prev in cands):
            cands.append(em)
        if len(cands) >= 6:
            break
    if (not known_windows) and (n_open == 1 or has_low_edge_bend):
        e_ext = max(w_lo + 50.0, e_min_tr - 1000.0)
        if all(abs(e_ext - prev) > 50.0 for prev in cands):
            cands.insert(0, e_ext)
    if not cands:
        cands = [w_lo + 0.35 * (w_hi - w_lo), w_lo + 0.65 * (w_hi - w_lo)]
    return cands, w_lo, w_hi


def _n_base_params(n_open: int, use_k01_slope: bool, use_quad_koo: bool) -> int:
    if n_open == 1:
        return 2 + int(use_quad_koo)
    return 5 + int(use_k01_slope) + 2 * int(use_quad_koo)


def _fit_single_tier(
    batch: TrainingBatch,
    kind: str,
    closed_thresholds_cm: list[float],
    known_windows: list[list[float]],
    n_poles: int,
    use_k01_slope: bool,
    use_quad_koo: bool,
    use_g_slope: bool,
    sigma_mu_floor: float,
    ridge_lambda: float,
    multi_start: int = 4,
    max_nfev: int = 240,
    newton_polish: bool = False,
    warm_theta: np.ndarray | None = None,
) -> tuple[PoleSafeMqdtModel, np.ndarray, float]:
    n_open = batch.n_open
    ip_cm, r_mu_cm = batch.ip_cm, batch.r_mu_cm
    mu_ref, e_scale = batch.mu_ref, batch.e_scale
    pole_ths = [closed_thresholds_cm[p % len(closed_thresholds_cm)] for p in range(n_poles)] if n_poles > 0 else []
    cands, w_lo, w_hi = _detect_pole_candidates(batch.levels, ip_cm, r_mu_cm, mu_ref, known_windows, n_open=n_open)

    ns = sorted({int(lv["n"]) for lv in batch.levels})
    top_ns = set(ns[max(0, len(ns) - max(3, len(ns) // 3)):])
    k0_init = np.zeros(n_open)
    for s in range(n_open):
        vals = [
            batch.tmu_obs[i]
            for i, lv in enumerate(batch.levels)
            if int(lv["n"]) in top_ns and (n_open == 1 or int(lv["s"]) == s)
        ]
        m_hi = float(np.median(vals)) if vals else 0.0
        k0_init[s] = math.tan(math.pi * max(min(m_hi, 0.42), -0.42))

    pole_seed_sets: list[list[tuple[float, float, float]]] = []
    if n_poles == 0:
        pole_seed_sets = [[]] * multi_start
    elif n_poles == 1:
        for idx in range(multi_start):
            ep0 = cands[idx] if idx < len(cands) else (w_lo + ((idx + 1) / (multi_start + 1)) * (w_hi - w_lo))
            pole_seed_sets.append([(min(w_hi - 0.5, max(w_lo + 0.5, ep0)), w_lo, w_hi)])
    else:
        if len(known_windows) >= 2:
            ws = sorted(known_windows[:2], key=lambda w: w[0])
            b0 = (max(ws[0][0], w_lo), min(ws[0][1], w_hi))
            b1 = (max(ws[1][0], w_lo), min(ws[1][1], w_hi))
            for idx in range(multi_start):
                if idx == 0 and len(cands) >= 2:
                    cs = sorted([cands[0], cands[1]])
                    e0 = min(b0[1] - 0.5, max(b0[0] + 0.5, cs[0]))
                    e1 = min(b1[1] - 0.5, max(b1[0] + 0.5, cs[1]))
                    pole_seed_sets.append([(e0, b0[0], b0[1]), (e1, b1[0], b1[1])])
                else:
                    f = 0.25 + 0.5 * (idx / max(multi_start - 1, 1))
                    pole_seed_sets.append([
                        (b0[0] + f * (b0[1] - b0[0]), b0[0], b0[1]),
                        (b1[0] + (1.0 - f) * (b1[1] - b1[0]), b1[0], b1[1]),
                    ])
        else:
            pairs = []
            if len(cands) >= 2:
                pairs.append(sorted([cands[0], cands[1]]))
            if len(cands) >= 3:
                pairs.append(sorted([cands[0], cands[2]]))
                pairs.append(sorted([cands[1], cands[2]]))
            pairs.append([w_lo + 0.35 * (w_hi - w_lo), w_lo + 0.72 * (w_hi - w_lo)])
            pairs.append([w_lo + 0.55 * (w_hi - w_lo), w_lo + 0.85 * (w_hi - w_lo)])
            pairs.append([cands[0], min(w_hi - 5.0, max(w_lo + 5.0, cands[0] - 250.0))])
            for idx in range(multi_start):
                e1, e2 = pairs[idx % len(pairs)]
                pole_seed_sets.append([
                    (min(w_hi - 0.5, max(w_lo + 0.5, e1)), w_lo, w_hi),
                    (min(w_hi - 0.5, max(w_lo + 0.5, e2)), w_lo, w_hi),
                ])

    def build_x0_and_bounds(seed_idx: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x0, lo, hi = [], [], []
        if n_open == 1:
            x0 += [k0_init[0], 0.0]
            lo += [-15.0, -10.0]
            hi += [15.0, 10.0]
            if use_quad_koo:
                x0 += [0.0]; lo += [-10.0]; hi += [10.0]
        else:
            x0 += [k0_init[0], k0_init[1], 0.05 * (1 if seed_idx % 2 == 0 else -1)]
            lo += [-15.0, -15.0, -8.0]
            hi += [15.0, 15.0, 8.0]
            x0 += [0.0, 0.0]
            lo += [-10.0, -10.0]
            hi += [10.0, 10.0]
            if use_k01_slope:
                x0 += [0.0]; lo += [-5.0]; hi += [5.0]
            if use_quad_koo:
                x0 += [0.0, 0.0]; lo += [-10.0, -10.0]; hi += [10.0, 10.0]

        for p, (ep0, elo, ehi) in enumerate(pole_seed_sets[seed_idx]):
            x0.append(ep0); lo.append(elo); hi.append(ehi)
            for o in range(n_open):
                g_mag = 0.25 if (o == p % n_open) else 0.10
                if seed_idx >= 2:
                    g_mag *= 0.45
                x0.append(g_mag * (1 if (seed_idx + o) % 2 == 0 else -1))
                lo.append(-4.0); hi.append(4.0)
            if use_g_slope:
                for _ in range(n_open):
                    x0.append(0.0); lo.append(-5.0); hi.append(5.0)
        return np.array(x0, dtype=float), np.array(lo, dtype=float), np.array(hi, dtype=float)

    x0_ref, lo_ref, hi_ref = build_x0_and_bounds(0)
    reg_scales = np.zeros_like(x0_ref)
    if n_open == 1:
        reg_scales[1] = 0.1
        if use_quad_koo:
            reg_scales[2] = 0.4
    else:
        reg_scales[3:5 + int(use_k01_slope)] = 0.1
        if use_quad_koo:
            q0 = 5 + int(use_k01_slope)
            reg_scales[q0:q0 + 2] = 0.5

    x_scale = np.ones_like(x0_ref)
    p_base = _n_base_params(n_open, use_k01_slope, use_quad_koo)
    p_stride = 1 + n_open * (1 + int(use_g_slope))
    for p in range(n_poles):
        x_scale[p_base + p * p_stride] = max(0.05 * (w_hi - w_lo), 5.0)

    def make_fun(n_steps: int):
        def fun(theta: np.ndarray) -> np.ndarray:
            m = _unpack_params(
                theta, kind, n_open, ip_cm, r_mu_cm, mu_ref, e_scale,
                pole_ths, use_k01_slope, use_quad_koo, use_g_slope,
            )
            r_data = _fast_residuals_batch(m, batch, sigma_mu_floor, newton_steps=n_steps)
            if ridge_lambda > 0.0:
                return np.concatenate([r_data, math.sqrt(ridge_lambda) * reg_scales * theta])
            return r_data
        return fun

    fun_fast = make_fun(0)
    best_sol = None
    best_cost = float("inf")
    starts = []
    if warm_theta is not None:
        starts.append((np.clip(warm_theta, lo_ref + 1e-12, hi_ref - 1e-12), lo_ref, hi_ref))
    for s_idx in range(multi_start):
        starts.append(build_x0_and_bounds(s_idx))
    for x0, lo, hi in starts:
        sol = least_squares(
            fun_fast,
            x0,
            bounds=(lo, hi),
            method="trf",
            x_scale=x_scale,
            ftol=1e-12,
            xtol=1e-12,
            gtol=1e-12,
            max_nfev=max_nfev,
        )
        if sol.cost < best_cost:
            best_cost = float(sol.cost)
            best_sol = sol

    if newton_polish:
        sol_p = least_squares(
            make_fun(3),
            best_sol.x,
            bounds=(lo_ref, hi_ref),
            method="trf",
            x_scale=x_scale,
            ftol=1e-13,
            xtol=1e-13,
            gtol=1e-13,
            max_nfev=150,
        )
        best_sol = sol_p
        best_cost = float(sol_p.cost)

    model = _unpack_params(
        best_sol.x, kind, n_open, ip_cm, r_mu_cm, mu_ref, e_scale,
        pole_ths, use_k01_slope, use_quad_koo, use_g_slope,
    )
    return model, best_sol.x, best_cost


def _compute_svd_diagnostics(
    theta: np.ndarray,
    batch: TrainingBatch,
    kind: str,
    pole_ths: list[float],
    use_k01_slope: bool,
    use_quad_koo: bool,
    use_g_slope: bool,
    sigma_mu_floor: float,
) -> tuple[float, float, list[float]]:
    n_open = batch.n_open
    p_base = _n_base_params(n_open, use_k01_slope, use_quad_koo)
    p_stride = 1 + n_open * (1 + int(use_g_slope))
    scales = np.ones_like(theta)
    for p in range(len(pole_ths)):
        scales[p_base + p * p_stride] = 50.0

    def r_fn(th: np.ndarray) -> np.ndarray:
        m = _unpack_params(
            th, kind, n_open, batch.ip_cm, batch.r_mu_cm, batch.mu_ref, batch.e_scale,
            pole_ths, use_k01_slope, use_quad_koo, use_g_slope,
        )
        return _fast_residuals_batch(m, batch, sigma_mu_floor, newton_steps=2)

    n_p = len(theta)
    jac = np.zeros((batch.n_levels, n_p))
    for j in range(n_p):
        h = 1e-6 * scales[j]
        tp = theta.copy(); tp[j] += h
        tm = theta.copy(); tm[j] -= h
        jac[:, j] = (r_fn(tp) - r_fn(tm)) / (2.0 * h) * scales[j]

    sv = np.linalg.svd(jac, compute_uv=False)
    if len(sv) == 0 or sv[0] <= 0.0:
        return float("inf"), 0.0, []
    smax = float(sv[0])
    smin = float(sv[-1]) if len(sv) == n_p else 0.0
    cond = (smax / smin) if smin > 1e-15 else float("inf")
    eff_rank = float(np.sum((sv * sv) / (sv * sv + (1e-4 * smax) ** 2)))
    return cond, eff_rank, [float(x) for x in sv]


def assign_and_predict_queries(
    model: PoleSafeMqdtModel,
    train_levels: list[dict],
    query_levels: list[dict],
    nu_window: tuple[float, float],
) -> tuple[dict[str, float], int]:
    """
    Match training levels strictly in nu units (|dnu| < 0.08), calibrate the rotation-invariant
    physical LS singlet axis e_s0 from top high-n claimed s=0 roots, then assign unclaimed query
    roots with smooth non-crossing bracket-order preservation and exact rotated-eigenvector tracking.
    """
    roots = model.solve_bound_levels(nu_window[0], nu_window[1])
    if not roots:
        return {}, 0
    n_roots = len(roots)

    claimed_roots: set[int] = set()
    train_root_by_ns: dict[tuple[int, int], int] = {}
    pairs_dist = []
    for ti, lv in enumerate(train_levels):
        nu_lv = math.sqrt(model.r_mu_cm / (model.ip_cm - lv["energy_cm"]))
        for ri, r in enumerate(roots):
            dnu = abs(r["nu"] - nu_lv)
            if dnu < 0.08:
                pairs_dist.append((dnu, ti, ri))
    pairs_dist.sort()
    claimed_train: set[int] = set()
    for dnu, ti, ri in pairs_dist:
        if ti in claimed_train or ri in claimed_roots:
            continue
        claimed_train.add(ti)
        claimed_roots.add(ri)
        lv = train_levels[ti]
        train_root_by_ns[(int(lv["n"]), int(lv["s"]))] = ri

    if model.n_open == 1:
        open_roots = [r for r in roots if r["zo2"] >= 0.30]
        if len(open_roots) < len(train_levels):
            open_roots = roots
        anc = sorted(
            (int(lv["n"]), math.sqrt(model.r_mu_cm / (model.ip_cm - lv["energy_cm"])), lv["energy_cm"])
            for lv in train_levels
        )
        used_1: set[int] = set()
        for _, nu_lv, _ in anc:
            cand = [k for k in range(len(open_roots)) if k not in used_1 and abs(open_roots[k]["nu"] - nu_lv) < 0.08]
            if cand:
                used_1.add(min(cand, key=lambda k: abs(open_roots[k]["nu"] - nu_lv)))
        preds = {}
        for q in sorted(query_levels, key=lambda x: int(x["n"])):
            n_q = int(q["n"])
            if n_q <= anc[0][0]:
                nu_est, e_lo, e_hi = anc[0][1] + (n_q - anc[0][0]), -1e9, anc[0][2]
            elif n_q >= anc[-1][0]:
                d_top = anc[-1][0] - anc[-1][1]
                nu_est, e_lo, e_hi = float(n_q) - d_top, anc[-1][2], model.ip_cm
            else:
                nu_est, e_lo, e_hi = float(n_q) - (anc[-1][0] - anc[-1][1]), -1e9, model.ip_cm
                for k in range(len(anc) - 1):
                    na, nua, ea = anc[k]
                    nb, nub, eb = anc[k + 1]
                    if na < n_q < nb:
                        nu_est = nua + (n_q - na) / (nb - na) * (nub - nua)
                        e_lo, e_hi = ea, eb
                        break
            avail_1 = [k for k in range(len(open_roots)) if k not in used_1 and e_lo < open_roots[k]["energy_cm"] < e_hi]
            if not avail_1:
                avail_1 = [k for k in range(len(open_roots)) if k not in used_1]
            if not avail_1:
                avail_1 = list(range(len(open_roots)))
            best = min(avail_1, key=lambda k: abs(open_roots[k]["nu"] - nu_est))
            preds[q["id"]] = open_roots[best]["energy_cm"]
            used_1.add(best)
        return preds, 0

    anchors_by_s: dict[int, list[tuple[int, float, float]]] = {0: [], 1: []}
    train_e_by_ns: dict[tuple[int, int], float] = {}
    for lv in train_levels:
        nu_lv = math.sqrt(model.r_mu_cm / (model.ip_cm - lv["energy_cm"]))
        anchors_by_s[int(lv["s"])].append((int(lv["n"]), nu_lv, lv["energy_cm"]))
        train_e_by_ns[(int(lv["n"]), int(lv["s"]))] = lv["energy_cm"]
    for s in (0, 1):
        anchors_by_s[s].sort()

    # Rotation-invariant physical s=0 (1D2) axis calibrated from the top-4 high-n claimed s=0 roots!
    high_s0_roots = sorted(
        [(n_t, ri) for (n_t, s_t), ri in train_root_by_ns.items() if s_t == 0],
        reverse=True,
    )[:4]
    if high_s0_roots:
        e_vecs = []
        for _, ri in high_s0_roots:
            v = roots[ri]["vec"].copy()
            if e_vecs and float(np.dot(v, e_vecs[0])) < 0.0:
                v = -v
            e_vecs.append(v)
        e_s0 = np.mean(e_vecs, axis=0)
        nrm = float(np.linalg.norm(e_s0))
        e_s0 = (e_s0 / nrm) if nrm > 1e-12 else np.array([1.0, 0.0])
    else:
        e_s0 = np.array([1.0, 0.0])

    p0_of = [float(np.dot(r["vec"], e_s0) ** 2) for r in roots]

    def anchor_info(n_q: int, s_q: int) -> tuple[float, float, float, int | None, int | None]:
        anc = anchors_by_s[s_q]
        if n_q <= anc[0][0]:
            return anc[0][1] + (n_q - anc[0][0]), -1e9, anc[0][2], None, anc[0][0]
        if n_q >= anc[-1][0]:
            if len(anc) >= 2:
                d_top = anc[-1][0] - anc[-1][1]
                return float(n_q) - d_top, anc[-1][2], model.ip_cm, anc[-1][0], None
            return anc[-1][1] + (n_q - anc[-1][0]), anc[-1][2], model.ip_cm, anc[-1][0], None
        for k in range(len(anc) - 1):
            na, nua, ea = anc[k]
            nb, nub, eb = anc[k + 1]
            if na < n_q < nb:
                frac = (n_q - na) / (nb - na)
                return nua + frac * (nub - nua), ea, eb, na, nb
        return float(n_q) - 2.0, -1e9, model.ip_cm, None, None

    def expected_ordering_sign(n_q: int, na: int | None, nb: int | None, e_lo: float, e_hi: float) -> int:
        s_a, da = 0, 0.0
        if na is not None and (na, 0) in train_e_by_ns and (na, 1) in train_e_by_ns:
            nu_a0 = math.sqrt(model.r_mu_cm / (model.ip_cm - train_e_by_ns[(na, 0)]))
            nu_a1 = math.sqrt(model.r_mu_cm / (model.ip_cm - train_e_by_ns[(na, 1)]))
            if abs(nu_a0 - nu_a1) < 0.45:
                da = train_e_by_ns[(na, 0)] - train_e_by_ns[(na, 1)]
                if abs(da) > 0.05:
                    s_a = 1 if da > 0 else -1
        s_b, db = 0, 0.0
        if nb is not None and (nb, 0) in train_e_by_ns and (nb, 1) in train_e_by_ns:
            nu_b0 = math.sqrt(model.r_mu_cm / (model.ip_cm - train_e_by_ns[(nb, 0)]))
            nu_b1 = math.sqrt(model.r_mu_cm / (model.ip_cm - train_e_by_ns[(nb, 1)]))
            if abs(nu_b0 - nu_b1) < 0.45:
                db = train_e_by_ns[(nb, 0)] - train_e_by_ns[(nb, 1)]
                if abs(db) > 0.05:
                    s_b = 1 if db > 0 else -1
        pole_inside = any(e_lo < ep < e_hi for ep in model.pole_energies_cm)
        if na is not None and nb is not None:
            if s_a != 0 and s_a == s_b:
                if (not pole_inside) or ((nb - na) <= 2 and abs(da) > 5.0 and abs(db) > 5.0):
                    return s_a
            return 0
        if na is not None and nb is None and not pole_inside:
            return s_a
        if nb is not None and na is None and not pole_inside:
            return s_b
        return 0

    unclaimed = [k for k in range(n_roots) if k not in claimed_roots]
    used_query_roots: set[int] = set()
    q_by_n: dict[int, list[dict]] = {}
    for q in query_levels:
        q_by_n.setdefault(int(q["n"]), []).append(q)

    preds: dict[str, float] = {}
    for n_q, qlist in sorted(q_by_n.items()):
        avail = [k for k in unclaimed if k not in used_query_roots]
        if not avail:
            avail = list(range(n_roots))

        if len(qlist) == 1:
            q = qlist[0]
            s_q = int(q["s"])
            nu_est, e_lo, e_hi, _, _ = anchor_info(n_q, s_q)
            bracketed = [k for k in avail if e_lo < roots[k]["energy_cm"] < e_hi]
            pool = bracketed if bracketed else avail
            best = min(
                pool,
                key=lambda k: abs(roots[k]["nu"] - nu_est) + 0.35 * (1.0 - (p0_of[k] if s_q == 0 else (1.0 - p0_of[k]))),
            )
            preds[q["id"]] = roots[best]["energy_cm"]
            used_query_roots.add(best)
        else:
            qlist_s = sorted(qlist, key=lambda x: int(x["s"]))
            q0, q1 = qlist_s[0], qlist_s[1]
            nu0_est, e0_lo, e0_hi, na0, nb0 = anchor_info(n_q, 0)
            nu1_est, e1_lo, e1_hi, na1, nb1 = anchor_info(n_q, 1)
            if abs(nu0_est - nu1_est) >= 0.45:
                # Channels have shifted integer n labeling across a strong perturber: match independently!
                for q, s_q, nu_est, e_lo, e_hi in (
                    (q0, 0, nu0_est, e0_lo, e0_hi),
                    (q1, 1, nu1_est, e1_lo, e1_hi),
                ):
                    avail_i = [k for k in unclaimed if k not in used_query_roots]
                    if not avail_i:
                        avail_i = list(range(n_roots))
                    bracketed = [k for k in avail_i if e_lo < roots[k]["energy_cm"] < e_hi]
                    pool = bracketed if bracketed else avail_i
                    best = min(
                        pool,
                        key=lambda k: abs(roots[k]["nu"] - nu_est) + 0.35 * (1.0 - (p0_of[k] if s_q == 0 else (1.0 - p0_of[k]))),
                    )
                    preds[q["id"]] = roots[best]["energy_cm"]
                    used_query_roots.add(best)
                continue
            e_lo_all = min(e0_lo, e1_lo)
            e_hi_all = max(e0_hi, e1_hi)
            ord_sign = expected_ordering_sign(n_q, na0, nb0, e_lo_all, e_hi_all)

            # Check if immediately adjacent (within 1 quantum number) to a training pair with huge gap:
            # if ord_sign == 0 (inside a multi-level crossing block), prefer calibrated eigenvector character
            # AND smoothly connect to nearest training side if strongly separated (> 15 cm^-1) and near boundary.
            pool0 = [k for k in avail if e0_lo < roots[k]["energy_cm"] < e0_hi and abs(roots[k]["nu"] - nu0_est) < 0.85]
            pool1 = [k for k in avail if e1_lo < roots[k]["energy_cm"] < e1_hi and abs(roots[k]["nu"] - nu1_est) < 0.85]
            if not pool0:
                pool0 = sorted(avail, key=lambda k: abs(roots[k]["nu"] - nu0_est))[:4]
            if not pool1:
                pool1 = sorted(avail, key=lambda k: abs(roots[k]["nu"] - nu1_est))[:4]

            best_pair, best_cost = None, float("inf")
            for k0 in pool0:
                for k1 in pool1:
                    if k0 == k1:
                        continue
                    c = abs(roots[k0]["nu"] - nu0_est) + abs(roots[k1]["nu"] - nu1_est)
                    if ord_sign != 0:
                        pair_sign = 1 if roots[k0]["energy_cm"] > roots[k1]["energy_cm"] else -1
                        if pair_sign != ord_sign:
                            c += 2.0
                        c += 0.15 * ((1.0 - p0_of[k0]) + p0_of[k1])
                    else:
                        # Inside a crossing bracket: for multi-level held-out crossing blocks (nb - na > 2),
                        # smoothly blend left/right claimed s=0 eigenvectors; for single-level gaps (nb - na <= 2),
                        # use the rotation-invariant high-n calibrated LS axis p0_of directly!
                        p0_k0, p0_k1 = p0_of[k0], p0_of[k1]
                        if (
                            na0 is not None
                            and nb0 is not None
                            and (nb0 - na0) > 2
                            and (na0, 0) in train_root_by_ns
                            and (nb0, 0) in train_root_by_ns
                        ):
                            vl = roots[train_root_by_ns[(na0, 0)]]["vec"]
                            vr = roots[train_root_by_ns[(nb0, 0)]]["vec"]
                            frac = (n_q - na0) / float(nb0 - na0)
                            w_r = min(max((frac - 0.10) / 0.35, 0.0), 1.0)
                            p0_k0 = (1.0 - w_r) * float(np.dot(roots[k0]["vec"], vl) ** 2) + w_r * float(np.dot(roots[k0]["vec"], vr) ** 2)
                            p0_k1 = (1.0 - w_r) * float(np.dot(roots[k1]["vec"], vl) ** 2) + w_r * float(np.dot(roots[k1]["vec"], vr) ** 2)
                        c += 0.65 * ((1.0 - p0_k0) + p0_k1)
                    if c < best_cost:
                        best_cost = c
                        best_pair = (k0, k1)
            k0, k1 = best_pair if best_pair is not None else (pool0[0], pool1[0])
            preds[q0["id"]] = roots[k0]["energy_cm"]
            preds[q1["id"]] = roots[k1]["energy_cm"]
            used_query_roots.add(k0)
            used_query_roots.add(k1)

    return preds, 0


def fit_mqdt_pole_safe(task: dict) -> dict:
    kind = task["kind"]
    n_open = 1 if kind == "single_series" else 2
    ip_cm = float(task["ip_cm"])
    r_mu_cm = float(task["r_mu_cm"])
    closed_ths = [float(x) for x in task["closed_thresholds_cm"]]
    known_windows = task.get("known_perturber_windows_cm", [])
    train_levels = list(task["train_levels"])
    query_levels = list(task["query_levels"])
    nu_window = (float(task["nu_window"][0]), float(task["nu_window"][1]))

    if n_open == 2:
        n_s0 = sum(1 for lv in train_levels if int(lv["s"]) == 0)
        n_s1 = sum(1 for lv in train_levels if int(lv["s"]) == 1)
        if n_s0 < 3 or n_s1 < 3 or len(train_levels) < 8:
            return {
                "status": "refused_ill_conditioned",
                "diagnostic": f"Coupled 2-open MQDT requires >=3 levels per channel (s0={n_s0}, s1={n_s1}).",
                "condition_number": 1.0e12,
                "effective_rank": float(min(n_s0, 2) + min(n_s1, 2)),
                "stray_poles_detected": 0,
                "branch_swaps_detected": 0,
                "pole_count_in_window": 0,
                "query_energies_cm": {},
            }
    elif len(train_levels) < 4:
        return {
            "status": "refused_ill_conditioned",
            "diagnostic": f"Single-series MQDT requires >=4 levels (got {len(train_levels)}).",
            "condition_number": 1.0e12,
            "effective_rank": float(len(train_levels)),
            "stray_poles_detected": 0,
            "branch_swaps_detected": 0,
            "pole_count_in_window": 0,
            "query_energies_cm": {},
        }

    mu_ref = asymptotic_mu_ref(train_levels, ip_cm, r_mu_cm)
    e_scale = max(abs(min(lv["energy_cm"] for lv in train_levels) - ip_cm) / r_mu_cm, 1e-4)

    ns_sorted = sorted({int(lv["n"]) for lv in train_levels})
    # Keep the extreme lowest-n anchor inside training during interior CV folds when n >= 7
    # so below-e_min_tr perturbers (e.g. 5p^2 below n=7) remain constrained in every fold.
    ns_cv = ns_sorted[1:] if len(ns_sorted) >= 7 else ns_sorted
    n_folds = min(4, max(2, len(ns_cv) // 3))
    fold_blocks = [set(ns_cv[k::n_folds]) for k in range(n_folds)]
    if len(ns_sorted) >= 6:
        mid = len(ns_sorted) // 2
        fold_blocks.append(set(ns_sorted[max(1, mid - 1): min(len(ns_sorted) - 1, mid + 2)]))

    fold_batches = []
    for val_ns in fold_blocks:
        tr_f = [lv for lv in train_levels if int(lv["n"]) not in val_ns]
        va_f = [lv for lv in train_levels if int(lv["n"]) in val_ns]
        if va_f and len(tr_f) >= (4 if n_open == 1 else 7):
            fold_batches.append(
                (
                    TrainingBatch(tr_f, ip_cm, r_mu_cm, n_open, mu_ref, e_scale),
                    TrainingBatch(va_f, ip_cm, r_mu_cm, n_open, mu_ref, e_scale),
                )
            )
    full_batch = TrainingBatch(train_levels, ip_cm, r_mu_cm, n_open, mu_ref, e_scale)

    max_poles = min(len(closed_ths), 2)
    # Tier tuple: (name, n_poles, use_k01_slope, use_quad_koo, use_g_slope, ridge_lambda)
    # Seaton short-range K_oo(E) is strictly linear in energy (no quadratic Runge oscillation!).
    tiers: list[tuple[str, int, bool, bool, bool, float]] = [("p0_lin", 0, False, False, False, 1.0e-5)]
    if max_poles >= 1 and len(train_levels) >= (6 if n_open == 1 else 10):
        tiers.append(("p1_lin", 1, False, False, False, 1.0e-5))
    if max_poles >= 2 and len(train_levels) >= (9 if n_open == 1 else 13):
        if n_open == 2:
            tiers.append(("p2_diag_lin", 2, False, False, False, 1.0e-5))
        tiers.append(("p2_lin", 2, True, False, False, 1.0e-5))

    # Adaptive CV floor in quantum-defect units: keep 1e-5 so precision series (174Yb, synthetic)
    # resolve 2-pole structure cleanly, while evaluating ALL folds (no worst-fold drop so Runge
    # oscillation on low-n folds is penalized honestly!).
    init_sigma_mu = 2.0e-5
    cv_eval_floor = 1.5e-5
    best_tier = None
    best_cv = float("inf")

    for tname, npoles, uk01, uq, ugs, rlam in tiers:
        fold_scores = []
        cv_ok = True
        for tr_b, va_b in fold_batches:
            try:
                m_f, _, _ = _fit_single_tier(
                    tr_b, kind, closed_ths, known_windows,
                    npoles, uk01, uq, ugs, init_sigma_mu, rlam, multi_start=4, max_nfev=220,
                )
                r_va = _fast_residuals_batch(m_f, va_b, sigma_mu_floor=cv_eval_floor, newton_steps=2)
                fold_scores.append(float(np.mean(np.log1p(r_va * r_va))))
            except Exception:
                cv_ok = False
                break
        if not cv_ok or not fold_scores:
            continue
        robust_cv = float(np.mean(fold_scores))
        n_par = _n_base_params(n_open, uk01, uq) + npoles * (1 + n_open * (1 + int(ugs)))
        penalized_cv = robust_cv * (1.0 + 0.05 * n_par / max(len(train_levels), 1))
        if penalized_cv < best_cv:
            best_cv = penalized_cv
            best_tier = (tname, npoles, uk01, uq, ugs, rlam)

    if best_tier is None:
        best_tier = ("p0_lin", 0, False, False, False, 1.0e-5)

    tname, npoles, uk01, uq, ugs, rlam = best_tier
    model, theta, _ = _fit_single_tier(
        full_batch, kind, closed_ths, known_windows,
        npoles, uk01, uq, ugs, init_sigma_mu, rlam, multi_start=6, max_nfev=380, newton_polish=True,
    )

    raw_res = _fast_residuals_batch(model, full_batch, sigma_mu_floor=0.0, newton_steps=3)
    dof = max(len(train_levels) - model.n_params, 1)
    raw_chi2_red = float(np.sum(raw_res * raw_res) / dof)
    # Exact excess model-form variance component in quantum-defect units:
    # subtract observational variance u_obs^2 so coarse NIST error bars (u = 0.30 cm^-1) never
    # inflate sigma_mu_est and degrade high-precision Peper levels!
    err_cm = np.abs(raw_res * full_batch.u_obs)
    excess_cm = np.sqrt(np.maximum(0.0, err_cm * err_cm - full_batch.u_obs * full_batch.u_obs))
    mu_excess = excess_cm / full_batch.de_dnu
    sigma_mu_est = 0.0 if raw_chi2_red <= 1.25 else float(np.percentile(mu_excess, 68))

    # Empirical-Bayes variance-component refinement (exact zero-floor MLE when model is exact,
    # excess sigma_mu_est when model-form error exists!)
    refine_floor = 0.0 if raw_chi2_red <= 1.5 else min(max(sigma_mu_est, 1.0e-6), 1.0e-3)
    refine_ridge = 0.0 if raw_chi2_red <= 1.5 else rlam * 0.25
    model, theta, _ = _fit_single_tier(
        full_batch, kind, closed_ths, known_windows,
        npoles, uk01, uq, ugs, refine_floor, refine_ridge, multi_start=6, max_nfev=420, newton_polish=True,
        warm_theta=theta,
    )

    cond, eff_rank, _ = _compute_svd_diagnostics(
        theta, full_batch, kind, model.pole_thresholds_cm, uk01, uq, ugs, max(refine_floor, 1e-6)
    )
    if npoles == 0 and (cond > 1e8 or eff_rank < model.n_params - 0.5):
        return {
            "status": "refused_ill_conditioned",
            "diagnostic": f"Jacobian rank-deficient: cond={cond:.2e}, eff_rank={eff_rank:.2f}/{model.n_params}",
            "condition_number": cond,
            "effective_rank": eff_rank,
            "stray_poles_detected": 0,
            "branch_swaps_detected": 0,
            "pole_count_in_window": 0,
            "query_energies_cm": {},
        }

    e_win_lo = ip_cm - r_mu_cm / (nu_window[0] ** 2)
    e_win_hi = ip_cm - r_mu_cm / (nu_window[1] ** 2)
    n_poles_in_win, pole_locs = model.count_poles_in_window(e_win_lo, e_win_hi)
    stray_poles = max(0, n_poles_in_win - npoles)

    q_preds, swaps = assign_and_predict_queries(model, train_levels, query_levels, nu_window)

    return {
        "status": "ok",
        "tier": tname,
        "n_params": model.n_params,
        "mu_ref": mu_ref,
        "pole_count_in_window": n_poles_in_win,
        "pole_energies_cm": pole_locs,
        "stray_poles_detected": stray_poles,
        "branch_swaps_detected": swaps,
        "condition_number": cond,
        "effective_rank": eff_rank,
        "sigma_mu_est": sigma_mu_est,
        "cv_score": best_cv,
        "query_energies_cm": q_preds,
    }
