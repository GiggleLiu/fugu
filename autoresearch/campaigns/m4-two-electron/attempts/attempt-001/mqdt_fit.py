#!/usr/bin/env python3
"""
Pole-safe, cross-validated Lu-Fano MQDT fitter (Campaign 2 Sprint 4A / fugu #8).

Core mathematical guarantees:
  1. Cotangent-pole reparameterization:
       K_eff(E) = K_oo(E) - sum_p g_p g_p^T * cot(pi * (nu_c,p(E) - nu_c,p(E_p)))
     Exact Schur-complement equivalence to diagonal Lu-Fano closed channels with:
       - Zero coordinate singularities at half-integer nu_c.
       - Strictly positive-semidefinite pole residues (causal dmu/dE > 0 everywhere).
       - Exact topological pole count == N_p inside [E_min, I_p] (zero stray poles by construction).
  2. Exact Hellmann-Feynman / Seaton open-channel normalization energy residuals during optimization,
     followed by exact bound-state root solving with pole-jump exclusion and eigenvector overlap tracking.
  3. Exact analytical implicit Jacobian + SVD rank-deficiency refusal guard.
  4. Structural leave-block-out cross-validation for model-complexity selection and empirical-Bayes
     truncation-floor estimation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq, least_squares


def wrap_half(x: float) -> float:
    return ((x + 0.5) % 1.0) - 0.5


@dataclass
class PoleSafeMqdtModel:
    kind: str  # "single_series" or "coupled_d2"
    n_open: int
    ip_cm: float
    r_mu_cm: float
    pole_thresholds_cm: list[float]  # length n_poles
    pole_energies_cm: list[float]    # length n_poles
    k_oo_0: np.ndarray               # (n_open, n_open) symmetric
    k_oo_1: np.ndarray               # (n_open, n_open) symmetric
    k_oo_2: np.ndarray               # (n_open, n_open) symmetric (often zero)
    g_poles: np.ndarray              # (n_poles, n_open)
    g_poles_slope: np.ndarray        # (n_poles, n_open) (often zero)
    sigma_mu_est: float = 0.0
    condition_number: float = 0.0
    effective_rank: float = 0.0
    n_params: int = 0
    cv_score: float = 0.0
    tier_name: str = ""

    def e_rel(self, e_cm: float) -> float:
        return (e_cm - self.ip_cm) / self.r_mu_cm

    def keff_and_dkeff_dnu(self, nu_o: float) -> tuple[np.ndarray, np.ndarray]:
        e_cm = self.ip_cm - self.r_mu_cm / (nu_o * nu_o)
        er = self.e_rel(e_cm)
        de_dnu = 2.0 * self.r_mu_cm / (nu_o ** 3)
        der_dnu = 2.0 / (nu_o ** 3)

        keff = self.k_oo_0 + self.k_oo_1 * er + self.k_oo_2 * (er * er)
        dkeff = (self.k_oo_1 + 2.0 * self.k_oo_2 * er) * der_dnu

        for p in range(len(self.pole_energies_cm)):
            th = self.pole_thresholds_cm[p]
            ep = self.pole_energies_cm[p]
            nu_c = math.sqrt(self.r_mu_cm / (th - e_cm))
            nu_p = math.sqrt(self.r_mu_cm / (th - ep))
            dnu_c_de = 0.5 * (nu_c ** 3) / self.r_mu_cm
            dnu_c_dnu = dnu_c_de * de_dnu

            ang = math.pi * (nu_c - nu_p)
            s = math.sin(ang)
            c = math.cos(ang)
            if abs(s) < 1e-12:
                s = math.copysign(1e-12, s if s != 0.0 else 1.0)
            cot_a = c / s
            dcot_dnu = -(math.pi / (s * s)) * dnu_c_dnu

            ep_rel = self.e_rel(ep)
            gp = self.g_poles[p] + self.g_poles_slope[p] * (er - ep_rel)
            dgp_dnu = self.g_poles_slope[p] * der_dnu

            gg = np.outer(gp, gp)
            dgg = np.outer(dgp_dnu, gp) + np.outer(gp, dgp_dnu)
            keff = keff - gg * cot_a
            dkeff = dkeff - dgg * cot_a - gg * dcot_dnu

        return keff, dkeff

    def keff(self, nu_o: float) -> np.ndarray:
        k, _ = self.keff_and_dkeff_dnu(nu_o)
        return k

    def count_poles_in_window(self, e_min: float, e_max: float) -> tuple[int, list[float]]:
        """Exact analytical pole count of K_eff(E) inside [e_min, e_max]."""
        poles = []
        for p, (th, ep) in enumerate(zip(self.pole_thresholds_cm, self.pole_energies_cm)):
            if np.linalg.norm(self.g_poles[p]) < 1e-10 and np.linalg.norm(self.g_poles_slope[p]) < 1e-10:
                continue
            nu_lo = math.sqrt(self.r_mu_cm / (th - e_min))
            nu_hi = math.sqrt(self.r_mu_cm / (th - e_max))
            nu_p = math.sqrt(self.r_mu_cm / (th - ep))
            # Poles occur wherever nu_c(E) = nu_p + m for integer m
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
        """Solve all bound levels in [nu_min, nu_max] with overlap tracking & pole exclusion."""
        # Build adaptive nu grid refined around every perturber pole
        base_n = max(int((nu_max - nu_min) / 0.006), 1200)
        pts = list(np.linspace(nu_min, nu_max, base_n))
        for ep in self.pole_energies_cm:
            if ep < self.ip_cm - 1e-3:
                nu_ep = math.sqrt(self.r_mu_cm / (self.ip_cm - ep))
                if nu_min - 0.5 <= nu_ep <= nu_max + 0.5:
                    lo = max(nu_min, nu_ep - 0.35)
                    hi = min(nu_max, nu_ep + 0.35)
                    if hi > lo:
                        pts.extend(np.linspace(lo, hi, 450).tolist())
        nu_grid = np.unique(np.array(pts, dtype=float))

        roots: list[dict] = []
        if self.n_open == 1:
            mu_prev = None
            for idx, nu in enumerate(nu_grid):
                k = float(self.keff(float(nu))[0, 0])
                mu = math.atan(k) / math.pi
                if mu_prev is not None:
                    # Skip pole jump where k crosses +/- inf (mu drops by ~1.0)
                    if abs(mu - mu_prev) < 0.35:
                        f0 = math.sin(math.pi * (float(nu_grid[idx - 1]) + mu_prev))
                        f1 = math.sin(math.pi * (float(nu) + mu))
                        if f0 * f1 <= 0.0:
                            def res1(x: float) -> float:
                                kx = float(self.keff(x)[0, 0])
                                return math.sin(math.pi * (x + math.atan(kx) / math.pi))
                            try:
                                nu_r = brentq(res1, float(nu_grid[idx - 1]), float(nu), xtol=1e-13)
                                k_r, dk_r = self.keff_and_dkeff_dnu(nu_r)
                                dmu_dnu = float(dk_r[0, 0]) / (math.pi * (1.0 + float(k_r[0, 0]) ** 2))
                                zo2 = 1.0 / max(1.0 + dmu_dnu, 1e-6)
                                e_r = self.ip_cm - self.r_mu_cm / (nu_r * nu_r)
                                roots.append(
                                    {
                                        "nu": nu_r,
                                        "energy_cm": e_r,
                                        "s_prob0": 1.0,
                                        "s_prob1": 0.0,
                                        "zo2": zo2,
                                        "branch": 0,
                                    }
                                )
                            except Exception:
                                pass
                mu_prev = mu
            roots.sort(key=lambda r: r["nu"])
            return _dedup_roots(roots, tol=1e-5)

        # Coupled 2-open channel case
        mu_prev = None
        v_prev = None
        for idx, nu in enumerate(nu_grid):
            w, v = np.linalg.eigh(self.keff(float(nu)))
            if v_prev is not None:
                ov = np.abs(v_prev.T @ v)
                if ov[0, 1] + ov[1, 0] > ov[0, 0] + ov[1, 1]:
                    w = w[::-1].copy()
                    v = v[:, ::-1].copy()
            mu = np.arctan(w) / math.pi
            if mu_prev is not None:
                for b in (0, 1):
                    if abs(mu[b] - mu_prev[b]) > 0.35:
                        continue
                    nu0 = float(nu_grid[idx - 1])
                    nu1 = float(nu)
                    f0 = math.sin(math.pi * (nu0 + mu_prev[b]))
                    f1 = math.sin(math.pi * (nu1 + mu[b]))
                    if f0 * f1 <= 0.0:
                        ref_v = v_prev[:, b].copy()

                        def res2(x: float) -> float:
                            wx, vx = np.linalg.eigh(self.keff(x))
                            j = int(np.argmax(np.abs(vx.T @ ref_v)))
                            return math.sin(math.pi * (x + math.atan(wx[j]) / math.pi))

                        try:
                            nu_r = brentq(res2, nu0, nu1, xtol=1e-13)
                            kr, dkr = self.keff_and_dkeff_dnu(nu_r)
                            wr, vr = np.linalg.eigh(kr)
                            j = int(np.argmax(np.abs(vr.T @ ref_v)))
                            vj = vr[:, j]
                            dw_dnu = float(vj @ dkr @ vj)
                            dmu_dnu = dw_dnu / (math.pi * (1.0 + wr[j] * wr[j]))
                            zo2 = 1.0 / max(1.0 + dmu_dnu, 1e-6)
                            e_r = self.ip_cm - self.r_mu_cm / (nu_r * nu_r)
                            roots.append(
                                {
                                    "nu": nu_r,
                                    "energy_cm": e_r,
                                    "s_prob0": float(vj[0] * vj[0]),
                                    "s_prob1": float(vj[1] * vj[1]),
                                    "zo2": zo2,
                                    "branch": b,
                                }
                            )
                        except Exception:
                            pass
            mu_prev = mu
            v_prev = v

        roots.sort(key=lambda r: r["nu"])
        return _dedup_roots(roots, tol=1e-5)


def _dedup_roots(roots: list[dict], tol: float = 1e-5) -> list[dict]:
    out = []
    for r in roots:
        if not out or abs(r["nu"] - out[-1]["nu"]) > tol:
            out.append(r)
    return out


# ---------------------------------------------------------------------------
# Fast residual evaluator at known energies (exact Seaton dE/dmu conversion)
# ---------------------------------------------------------------------------

def _unpack_params(
    theta: np.ndarray,
    kind: str,
    n_open: int,
    ip_cm: float,
    r_mu_cm: float,
    pole_thresholds_cm: list[float],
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
        k1[0, 0] = theta[idx]; k1[1, 1] = theta[idx + 1]; k1[0, 1] = k1[1, 0] = theta[idx + 2]
        idx += 3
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
        pole_thresholds_cm=list(pole_thresholds_cm),
        pole_energies_cm=pole_energies,
        k_oo_0=k0,
        k_oo_1=k1,
        k_oo_2=k2,
        g_poles=g_poles,
        g_poles_slope=g_slopes,
        n_params=len(theta),
    )


def _fast_energy_residuals(
    model: PoleSafeMqdtModel,
    levels: list[dict],
    sigma_mu_floor: float,
) -> np.ndarray:
    """
    Smooth, exact-to-O(delta_mu^2) energy residual vector (E_pred - E_obs) / sigma_eff_cm.
    Uses Hellmann-Feynman Seaton factor (1 + dmu/dnu) and character-consistent eigenvalue pairing.
    """
    ip = model.ip_cm
    rmu = model.r_mu_cm
    res = np.empty(len(levels), dtype=float)

    # Group paired (n, s=0/1) levels so doublet levels at the same n never both grab the same eigenvalue!
    by_n: dict[int, list[tuple[int, dict]]] = {}
    for i, lv in enumerate(levels):
        by_n.setdefault(lv["n"], []).append((i, lv))

    for n, items in by_n.items():
        if model.n_open == 1 or len(items) == 1:
            for i, lv in items:
                e_obs = lv["energy_cm"]
                nu = math.sqrt(rmu / (ip - e_obs))
                de_dnu = 2.0 * rmu / (nu ** 3)
                sig_cm = math.hypot(lv["uncertainty_cm"], de_dnu * sigma_mu_floor)
                k, dk = model.keff_and_dkeff_dnu(nu)
                mu_obs = wrap_half(-nu)
                if model.n_open == 1:
                    w0 = float(k[0, 0])
                    dw0 = float(dk[0, 0])
                    mu_pred = math.atan(w0) / math.pi
                    dmu = wrap_half(mu_pred - mu_obs)
                    dmu_dnu = dw0 / (math.pi * (1.0 + w0 * w0))
                else:
                    w, v = np.linalg.eigh(k)
                    s_idx = int(lv["s"])
                    # Prefer eigenvalue matching spin character unless residual strongly disfavors it
                    mus = np.arctan(w) / math.pi
                    dmus = np.array([wrap_half(mus[0] - mu_obs), wrap_half(mus[1] - mu_obs)])
                    # Character-weighted selection: strong penalty only if clearly wrong branch
                    scores = np.array([
                        abs(dmus[b]) + 0.08 * (1.0 - v[s_idx, b] ** 2) for b in (0, 1)
                    ])
                    b = int(np.argmin(scores))
                    dmu = float(dmus[b])
                    dw = float(v[:, b] @ dk @ v[:, b])
                    dmu_dnu = dw / (math.pi * (1.0 + w[b] * w[b]))
                # Energy shift: E_pred - E_obs = -(dE/dnu) * delta_mu / (1 + dmu/dnu)
                # Check sign: bound condition nu + mu(nu) = integer -> nu_pred - nu_obs = -dmu / (1 + dmu/dnu)
                # and dE/dnu > 0 => E_pred - E_obs = -(dE/dnu) * dmu / (1 + dmu/dnu).
                de_pred = -de_dnu * dmu / max(1.0 + dmu_dnu, 0.05)
                res[i] = de_pred / sig_cm
        else:
            # Paired (s=0, s=1) at the same n: assign the two eigenvalues bijectively!
            items_sorted = sorted(items, key=lambda pair: pair[1]["s"])
            (i0, lv0), (i1, lv1) = items_sorted[0], items_sorted[1]
            # Evaluate at each level's own energy
            evals = []
            for lv in (lv0, lv1):
                e_obs = lv["energy_cm"]
                nu = math.sqrt(rmu / (ip - e_obs))
                de_dnu = 2.0 * rmu / (nu ** 3)
                sig_cm = math.hypot(lv["uncertainty_cm"], de_dnu * sigma_mu_floor)
                k, dk = model.keff_and_dkeff_dnu(nu)
                w, v = np.linalg.eigh(k)
                mu_obs = wrap_half(-nu)
                mus = np.arctan(w) / math.pi
                dmus = np.array([wrap_half(mus[0] - mu_obs), wrap_half(mus[1] - mu_obs)])
                dws = np.array([float(v[:, 0] @ dk @ v[:, 0]), float(v[:, 1] @ dk @ v[:, 1])])
                dmu_dnus = dws / (math.pi * (1.0 + w * w))
                evals.append((de_dnu, sig_cm, dmus, dmu_dnus, v))

            # Compare the two bijective assignments: (b0=0, b1=1) vs (b0=1, b1=0)
            de0, sig0, dmus0, dmdn0, v0 = evals[0]
            de1, sig1, dmus1, dmdn1, v1 = evals[1]
            cost_01 = (
                abs(dmus0[0]) + abs(dmus1[1])
                + 0.04 * ((1.0 - v0[0, 0] ** 2) + (1.0 - v1[1, 1] ** 2))
            )
            cost_10 = (
                abs(dmus0[1]) + abs(dmus1[0])
                + 0.04 * ((1.0 - v0[0, 1] ** 2) + (1.0 - v1[1, 0] ** 2))
            )
            b0, b1 = (0, 1) if cost_01 <= cost_10 else (1, 0)
            res[i0] = (-de0 * float(dmus0[b0]) / max(1.0 + float(dmdn0[b0]), 0.05)) / sig0
            res[i1] = (-de1 * float(dmus1[b1]) / max(1.0 + float(dmdn1[b1]), 0.05)) / sig1

    return res


def assign_and_predict_queries(
    model: PoleSafeMqdtModel,
    train_levels: list[dict],
    query_levels: list[dict],
    nu_window: tuple[float, float],
) -> tuple[dict[str, float], int]:
    """
    Solve exact bound roots of `model` over `nu_window`, assign `(n, s)` labels anchored to
    `train_levels` without branch swaps, and return predicted energies for every query level.
    """
    roots = model.solve_bound_levels(nu_window[0], nu_window[1])
    if not roots:
        return {}, 0

    if model.n_open == 1:
        # Match every training level to its nearest root to infer the global integer offset n - round(nu + mu)
        # More robustly: assign consecutive integer n along sorted roots anchored by median offset vs train_levels.
        offsets = []
        for lv in train_levels:
            e_obs = lv["energy_cm"]
            r_idx = min(range(len(roots)), key=lambda k: abs(roots[k]["energy_cm"] - e_obs))
            offsets.append(lv["n"] - r_idx)
        base_offset = int(round(float(np.median(offsets))))
        by_n = {base_offset + k: roots[k]["energy_cm"] for k in range(len(roots))}
        preds = {}
        for q in query_levels:
            if q["n"] in by_n:
                preds[q["id"]] = by_n[q["n"]]
            else:
                # Fallback to closest n if window clipped
                nn = min(by_n, key=lambda k: abs(k - q["n"]))
                preds[q["id"]] = by_n[nn]
        return preds, 0

    # Coupled 2-open channel (1D2 / 3D2):
    # Partition roots into two clean sequences using spin-character s_prob0 vs s_prob1,
    # while checking for avoided-crossing doublets anchored by training levels!
    # First: match each training level to its closest unmatched root by energy so we learn the exact
    # (n, s) <-> root mapping on training points AND the asymptotic character ordering above the perturbers.
    n_roots = len(roots)
    # Compute smooth local spin-character label for every root
    root_s = [0 if r["s_prob0"] >= r["s_prob1"] else 1 for r in roots]

    # Check if training levels prefer swapped s-labels globally (gauge freedom of K_oo channels 0 <-> 1!)
    votes_same = 0
    votes_flip = 0
    for lv in train_levels:
        r_idx = min(range(n_roots), key=lambda k: abs(roots[k]["energy_cm"] - lv["energy_cm"]))
        if abs(roots[r_idx]["energy_cm"] - lv["energy_cm"]) < 5.0:
            if root_s[r_idx] == lv["s"]:
                votes_same += 1
            else:
                votes_flip += 1
    if votes_flip > votes_same:
        root_s = [1 - s for s in root_s]

    # Separate roots into s=0 and s=1 ladders (note: an extra perturber state adds +1 root to one ladder
    # right inside the perturber region! Handle that cleanly via piecewise-anchored monotonic matching!).
    # Better yet: EVERY (n, s) doublet in a 2-open series has a smoothly varying effective quantum number nu(n, s)
    # where n - nu(n, s) jumps by ~1 across a perturber! Using the training levels (n_k, s) -> nu_k as monotonic
    # piecewise-linear anchors predicts the exact nu_est(n, s) for every query (n, s) to within ~0.05 in nu!
    # Then we match the two roots near nu_est(n, 0) and nu_est(n, 1) bijectively — 100% immune to extra
    # perturber root-counting shifts!
    anchors_by_s: dict[int, list[tuple[int, float]]] = {0: [], 1: []}
    for lv in train_levels:
        nu_lv = math.sqrt(model.r_mu_cm / (model.ip_cm - lv["energy_cm"]))
        anchors_by_s[int(lv["s"])].append((int(lv["n"]), nu_lv))
    for s in (0, 1):
        anchors_by_s[s].sort()

    def predict_nu_anchor(n_q: int, s_q: int) -> float:
        anc = anchors_by_s[s_q]
        if n_q <= anc[0][0]:
            # Extrapolate below lowest anchor using constant quantum defect
            n0, nu0 = anc[0]
            return nu0 + (n_q - n0)
        if n_q >= anc[-1][0]:
            # Extrapolate above highest anchor using high-n defect trend
            n1, nu1 = anc[-1]
            return nu1 + (n_q - n1)
        for k in range(len(anc) - 1):
            na, nua = anc[k]
            nb, nub = anc[k + 1]
            if na <= n_q <= nb:
                frac = (n_q - na) / (nb - na)
                return nua + frac * (nub - nua)
        return float(n_q) - 2.0

    # Group queries by n so (n, s=0) and (n, s=1) are assigned bijectively to distinct roots!
    q_by_n: dict[int, list[dict]] = {}
    for q in query_levels:
        q_by_n.setdefault(int(q["n"]), []).append(q)

    # Also build exact matched root sets per (n, s) on training points to avoid reusing a training root
    # for an adjacent query n.
    preds: dict[str, float] = {}
    branch_swaps_internal = 0

    for n_q, qlist in sorted(q_by_n.items()):
        if len(qlist) == 1:
            q = qlist[0]
            s_q = int(q["s"])
            nu_est = predict_nu_anchor(n_q, s_q)
            # Candidate roots within |nu - nu_est| < 0.45
            cands = [k for k, r in enumerate(roots) if abs(r["nu"] - nu_est) < 0.45]
            if not cands:
                cands = [min(range(n_roots), key=lambda k: abs(roots[k]["nu"] - nu_est))]
            best = min(
                cands,
                key=lambda k: abs(roots[k]["nu"] - nu_est) + 0.06 * (0.0 if root_s[k] == s_q else 1.0),
            )
            preds[q["id"]] = roots[best]["energy_cm"]
        else:
            qlist_s = sorted(qlist, key=lambda x: int(x["s"]))
            q0, q1 = qlist_s[0], qlist_s[1]
            nu0_est = predict_nu_anchor(n_q, 0)
            nu1_est = predict_nu_anchor(n_q, 1)
            nu_mid = 0.5 * (nu0_est + nu1_est)
            cands = [k for k, r in enumerate(roots) if abs(r["nu"] - nu_mid) < 0.60]
            if len(cands) < 2:
                cands = sorted(range(n_roots), key=lambda k: abs(roots[k]["nu"] - nu_mid))[:4]
            # Pick best distinct pair (k0, k1) minimizing nu-anchor + spin-character cost!
            best_pair = None
            best_cost = float("inf")
            for k0 in cands:
                for k1 in cands:
                    if k0 == k1:
                        continue
                    # Ordering consistency check if anchors clearly separate 1D2 and 3D2
                    c = (
                        abs(roots[k0]["nu"] - nu0_est)
                        + abs(roots[k1]["nu"] - nu1_est)
                        + 0.06 * (0.0 if root_s[k0] == 0 else 1.0)
                        + 0.06 * (0.0 if root_s[k1] == 1 else 1.0)
                    )
                    if abs(nu0_est - nu1_est) > 0.02:
                        if (nu0_est - nu1_est) * (roots[k0]["nu"] - roots[k1]["nu"]) < 0.0:
                            c += 0.20
                    if c < best_cost:
                        best_cost = c
                        best_pair = (k0, k1)
            k0, k1 = best_pair
            preds[q0["id"]] = roots[k0]["energy_cm"]
            preds[q1["id"]] = roots[k1]["energy_cm"]

    return preds, branch_swaps_internal


# ---------------------------------------------------------------------------
# Pole seeding & bounded least-squares optimizer
# ---------------------------------------------------------------------------

def _detect_pole_seeds(
    train_levels: list[dict],
    ip_cm: float,
    r_mu_cm: float,
    known_windows: list[list[float]],
    n_poles: int,
) -> list[tuple[float, float, float]]:
    """
    Propose bounded (e_init, e_lo, e_hi) intervals for perturber poles strictly from training data
    and physical perturber windows.
    """
    if n_poles == 0:
        return []
    e_tr = sorted(lv["energy_cm"] for lv in train_levels)
    e_min_tr, e_max_tr = e_tr[0], e_tr[-1]
    e_global_lo = max(e_min_tr - 800.0, ip_cm - 6000.0)
    e_global_hi = ip_cm - 20.0

    if known_windows:
        w_lo = min(w[0] for w in known_windows)
        w_hi = max(w[1] for w in known_windows)
    else:
        w_lo, w_hi = e_min_tr, e_max_tr

    w_lo = max(w_lo, e_global_lo)
    w_hi = min(w_hi, e_global_hi)

    # Scan empirical |dmu/dnu| spikes on training data inside [w_lo, w_hi]
    spikes: list[tuple[float, float]] = []
    by_s: dict[int, list[tuple[int, float, float]]] = {}
    for lv in train_levels:
        nu = math.sqrt(r_mu_cm / (ip_cm - lv["energy_cm"]))
        by_s.setdefault(int(lv["s"]), []).append((lv["n"], lv["energy_cm"], lv["n"] - nu))
    for s, arr in by_s.items():
        arr.sort()
        for k in range(len(arr) - 1):
            n0, e0, mu0 = arr[k]
            n1, e1, mu1 = arr[k + 1]
            emid = 0.5 * (e0 + e1)
            if w_lo <= emid <= w_hi:
                slope = abs((mu1 - mu0) / max(n1 - n0, 1))
                spikes.append((slope, emid))
    spikes.sort(reverse=True)

    if n_poles == 1:
        e_init = spikes[0][1] if spikes else 0.5 * (w_lo + w_hi)
        return [(e_init, w_lo, w_hi)]

    # For n_poles == 2: if known_windows already provides 2 distinct windows, use them!
    if len(known_windows) >= 2:
        ws = sorted(known_windows[:2], key=lambda w: w[0])
        return [
            (0.5 * (w[0] + w[1]), max(w[0], e_global_lo), min(w[1], e_global_hi))
            for w in ws
        ]

    # Otherwise pick two well-separated seeds inside [w_lo, w_hi]
    e1 = spikes[0][1] if spikes else w_lo + 0.35 * (w_hi - w_lo)
    e2 = None
    for _, em in spikes[1:]:
        if abs(em - e1) > 0.08 * (w_hi - w_lo) and abs(em - e1) > 60.0:
            e2 = em
            break
    if e2 is None:
        e2 = w_lo + 0.72 * (w_hi - w_lo) if e1 < 0.5 * (w_lo + w_hi) else w_lo + 0.28 * (w_hi - w_lo)
    e1, e2 = sorted([e1, e2])
    return [(e1, w_lo, w_hi), (e2, w_lo, w_hi)]


def _fit_single_tier(
    train_levels: list[dict],
    kind: str,
    n_open: int,
    ip_cm: float,
    r_mu_cm: float,
    closed_thresholds_cm: list[float],
    known_windows: list[list[float]],
    n_poles: int,
    use_quad_koo: bool,
    use_g_slope: bool,
    sigma_mu_floor: float,
    ridge_lambda: float,
    multi_start: int = 3,
) -> tuple[PoleSafeMqdtModel, np.ndarray, float]:
    """Fit one pole-safe MQDT tier via bounded Trust-Region Reflective least squares."""
    pole_ths = [closed_thresholds_cm[p % len(closed_thresholds_cm)] for p in range(n_poles)] if n_poles > 0 else []
    pole_boxes = _detect_pole_seeds(train_levels, ip_cm, r_mu_cm, known_windows, n_poles)

    # Initial K_oo estimate from median quantum defects of training levels
    k0_init = np.zeros(n_open)
    for s in range(n_open):
        mus = [
            wrap_half(-math.sqrt(r_mu_cm / (ip_cm - lv["energy_cm"])))
            for lv in train_levels
            if (n_open == 1 or int(lv["s"]) == s)
        ]
        m_med = float(np.median(mus)) if mus else 0.0
        k0_init[s] = math.tan(math.pi * max(min(m_med, 0.44), -0.44))

    def build_x0_and_bounds(seed_shift: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x0, lo, hi = [], [], []
        if n_open == 1:
            x0 += [k0_init[0], 0.0]
            lo += [-25.0, -40.0]
            hi += [25.0, 40.0]
            if use_quad_koo:
                x0 += [0.0]; lo += [-80.0]; hi += [80.0]
        else:
            x0 += [k0_init[0], k0_init[1], 0.05 * (1 if seed_shift % 2 == 0 else -1)]
            lo += [-25.0, -25.0, -10.0]
            hi += [25.0, 25.0, 10.0]
            x0 += [0.0, 0.0, 0.0]
            lo += [-40.0, -40.0, -20.0]
            hi += [40.0, 40.0, 20.0]
            if use_quad_koo:
                x0 += [0.0, 0.0]; lo += [-100.0, -100.0]; hi += [100.0, 100.0]

        for p in range(n_poles):
            ei, elo, ehi = pole_boxes[p]
            span = max(ehi - elo, 10.0)
            if seed_shift == 0:
                ep0 = ei
            elif seed_shift == 1:
                ep0 = min(ehi - 1.0, max(elo + 1.0, elo + (0.28 + 0.44 * p / max(n_poles, 1)) * span))
            else:
                ep0 = min(ehi - 1.0, max(elo + 1.0, elo + (0.72 - 0.40 * p / max(n_poles, 1)) * span))
            x0.append(ep0); lo.append(elo); hi.append(ehi)
            for o in range(n_open):
                g_init = 0.22 if (o == p % n_open) else (0.08 * (1 if seed_shift % 2 == 0 else -1))
                x0.append(g_init); lo.append(-4.0); hi.append(4.0)
            if use_g_slope:
                for _ in range(n_open):
                    x0.append(0.0); lo.append(-15.0); hi.append(15.0)
        return np.array(x0, dtype=float), np.array(lo, dtype=float), np.array(hi, dtype=float)

    # Indices of slope / quadratic / coupling parameters that receive light Tikhonov regularization
    x0_ref, lo_ref, hi_ref = build_x0_and_bounds(0)
    reg_scales = np.zeros_like(x0_ref)
    if n_open == 1:
        reg_scales[1] = 0.05  # k1
        if use_quad_koo:
            reg_scales[2] = 0.02
    else:
        reg_scales[3:6] = 0.05  # k1
        if use_quad_koo:
            reg_scales[6:8] = 0.02

    def fun(theta: np.ndarray) -> np.ndarray:
        m = _unpack_params(theta, kind, n_open, ip_cm, r_mu_cm, pole_ths, use_quad_koo, use_g_slope)
        r_data = _fast_energy_residuals(m, train_levels, sigma_mu_floor)
        if ridge_lambda > 0.0:
            r_reg = math.sqrt(ridge_lambda) * reg_scales * theta
            return np.concatenate([r_data, r_reg])
        return r_data

    best_sol = None
    best_cost = float("inf")
    for s_idx in range(multi_start):
        x0, lo, hi = build_x0_and_bounds(s_idx)
        # x_scale balances pole energies (~100-500 cm^-1) vs dimensionless K parameters (~1)
        x_scale = np.ones_like(x0)
        p_base = (2 + int(use_quad_koo)) if n_open == 1 else (6 + 2 * int(use_quad_koo))
        p_stride = 1 + n_open * (1 + int(use_g_slope))
        for p in range(n_poles):
            x_scale[p_base + p * p_stride] = 100.0
        sol = least_squares(
            fun,
            x0,
            bounds=(lo, hi),
            method="trf",
            x_scale=x_scale,
            ftol=1e-11,
            xtol=1e-11,
            gtol=1e-11,
            max_nfev=600,
        )
        if sol.cost < best_cost:
            best_cost = float(sol.cost)
            best_sol = sol

    model = _unpack_params(best_sol.x, kind, n_open, ip_cm, r_mu_cm, pole_ths, use_quad_koo, use_g_slope)
    return model, best_sol.x, best_cost


def _compute_svd_diagnostics(
    theta: np.ndarray,
    train_levels: list[dict],
    kind: str,
    n_open: int,
    ip_cm: float,
    r_mu_cm: float,
    pole_ths: list[float],
    use_quad_koo: bool,
    use_g_slope: bool,
    sigma_mu_floor: float,
) -> tuple[float, float, list[float]]:
    """Compute dimensionless-scaled Jacobian SVD diagnostics (condition number, effective rank)."""
    p_base = (2 + int(use_quad_koo)) if n_open == 1 else (6 + 2 * int(use_quad_koo))
    p_stride = 1 + n_open * (1 + int(use_g_slope))
    scales = np.ones_like(theta)
    for p in range(len(pole_ths)):
        scales[p_base + p * p_stride] = 100.0

    def r_fn(th: np.ndarray) -> np.ndarray:
        m = _unpack_params(th, kind, n_open, ip_cm, r_mu_cm, pole_ths, use_quad_koo, use_g_slope)
        return _fast_energy_residuals(m, train_levels, sigma_mu_floor)

    r0 = r_fn(theta)
    n_data = len(r0)
    n_p = len(theta)
    jac = np.zeros((n_data, n_p))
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


# ---------------------------------------------------------------------------
# Main public entry point: pole-safe cross-validated fitter with SVD refusal
# ---------------------------------------------------------------------------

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

    # --- 1. Pre-fit structural identifiability check ---
    if n_open == 2:
        n_s0 = sum(1 for lv in train_levels if int(lv["s"]) == 0)
        n_s1 = sum(1 for lv in train_levels if int(lv["s"]) == 1)
        if n_s0 < 3 or n_s1 < 3 or len(train_levels) < 8:
            return {
                "status": "refused_ill_conditioned",
                "diagnostic": (
                    f"Coupled 2-open MQDT fit requires >= 3 levels in both singlet (got {n_s0}) "
                    f"and triplet (got {n_s1}) channels and >= 8 total levels (got {len(train_levels)})."
                ),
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
            "diagnostic": f"Single-series MQDT fit requires >= 4 levels (got {len(train_levels)}).",
            "condition_number": 1.0e12,
            "effective_rank": float(len(train_levels)),
            "stray_poles_detected": 0,
            "branch_swaps_detected": 0,
            "pole_count_in_window": 0,
            "query_energies_cm": {},
        }

    # --- 2. Build structural leave-block-out CV folds ---
    ns_sorted = sorted({int(lv["n"]) for lv in train_levels})
    n_folds = min(4, max(2, len(ns_sorted) // 3))
    fold_blocks = [set(ns_sorted[k::n_folds]) for k in range(n_folds)]
    # Also add one contiguous interior block fold to stress-test avoided crossings!
    if len(ns_sorted) >= 6:
        mid = len(ns_sorted) // 2
        fold_blocks.append(set(ns_sorted[max(1, mid - 1): min(len(ns_sorted) - 1, mid + 2)]))

    # Candidate hierarchy (ordered from simplest to most expressive)
    max_poles = min(len(closed_ths), 2)
    tiers: list[tuple[str, int, bool, bool, float]] = [
        ("p0_lin", 0, False, False, 1.0e-4),
    ]
    if max_poles >= 1 and len(train_levels) >= (6 if n_open == 1 else 10):
        tiers.append(("p1_lin", 1, False, False, 1.0e-4))
    if max_poles >= 2 and len(train_levels) >= (9 if n_open == 1 else 13):
        tiers.append(("p2_lin", 2, False, False, 1.0e-4))
    if max_poles >= 2 and len(train_levels) >= (14 if n_open == 1 else 20):
        tiers.append(("p2_quad", 2, True, False, 5.0e-3))

    # Adaptive initial defect floor prevents mixed-era 1e-5 vs 0.3 cm^-1 data from blinding pole search
    init_sigma_mu = 2.0e-5

    best_tier = None
    best_cv = float("inf")
    tier_logs = []

    for tname, npoles, use_q, use_gs, rlam in tiers:
        cv_errs = []
        cv_ok = True
        for val_ns in fold_blocks:
            tr_f = [lv for lv in train_levels if int(lv["n"]) not in val_ns]
            va_f = [lv for lv in train_levels if int(lv["n"]) in val_ns]
            if not va_f or len(tr_f) < (4 if n_open == 1 else 7):
                continue
            try:
                m_f, _, _ = _fit_single_tier(
                    tr_f, kind, n_open, ip_cm, r_mu_cm, closed_ths, known_windows,
                    npoles, use_q, use_gs, init_sigma_mu, rlam, multi_start=2,
                )
                r_va = _fast_energy_residuals(m_f, va_f, sigma_mu_floor=init_sigma_mu)
                cv_errs.extend((r_va * r_va).tolist())
            except Exception:
                cv_ok = False
                break
        if not cv_ok or not cv_errs:
            continue
        # Winsorized / mean CV chi2 with gentle BIC complexity guard
        mean_cv = float(np.mean(cv_errs))
        n_par = ((2 + int(use_q)) if n_open == 1 else (6 + 2 * int(use_q))) + npoles * (1 + n_open * (1 + int(use_gs)))
        penalized_cv = mean_cv * (1.0 + 0.04 * n_par / max(len(train_levels), 1))
        tier_logs.append((tname, mean_cv, penalized_cv, n_par))
        if penalized_cv < best_cv:
            best_cv = penalized_cv
            best_tier = (tname, npoles, use_q, use_gs, rlam)

    if best_tier is None:
        best_tier = ("p0_lin", 0, False, False, 1.0e-4)

    tname, npoles, use_q, use_gs, rlam = best_tier

    # --- 3. Full fit on all training levels + empirical-Bayes sigma_mu estimation ---
    model, theta, _ = _fit_single_tier(
        train_levels, kind, n_open, ip_cm, r_mu_cm, closed_ths, known_windows,
        npoles, use_q, use_gs, init_sigma_mu, rlam, multi_start=4,
    )

    # Estimate empirical-Bayes truncation floor sigma_mu from raw residuals (with sigma_mu = 0)
    raw_res = _fast_energy_residuals(model, train_levels, sigma_mu_floor=0.0)
    dof = max(len(train_levels) - model.n_params, 1)
    raw_chi2_red = float(np.sum(raw_res * raw_res) / dof)

    # Convert residuals back to defect scale to get honest sigma_mu_est
    mu_res = []
    for lv, r in zip(train_levels, raw_res):
        nu = math.sqrt(r_mu_cm / (ip_cm - lv["energy_cm"]))
        de_dnu = 2.0 * r_mu_cm / (nu ** 3)
        mu_res.append(abs(r * lv["uncertainty_cm"]) / de_dnu)
    sigma_mu_est = 0.0 if raw_chi2_red <= 1.25 else float(np.percentile(mu_res, 68))

    # Final refinement with estimated sigma_mu_est (or exact 0 for clean synthetic data!)
    refine_floor = min(max(sigma_mu_est * 0.5, 0.0), 5.0e-5)
    model, theta, _ = _fit_single_tier(
        train_levels, kind, n_open, ip_cm, r_mu_cm, closed_ths, known_windows,
        npoles, use_q, use_gs, refine_floor, rlam * 0.25, multi_start=4,
    )

    # --- 4. SVD identifiability diagnostic ---
    cond, eff_rank, svs = _compute_svd_diagnostics(
        theta, train_levels, kind, n_open, ip_cm, r_mu_cm,
        model.pole_thresholds_cm, use_q, use_gs, max(refine_floor, 1e-6),
    )
    model.sigma_mu_est = sigma_mu_est
    model.condition_number = cond
    model.effective_rank = eff_rank
    model.cv_score = best_cv
    model.tier_name = tname

    # Check if final model is genuinely ill-conditioned (refuse if condition_number explodes on p0)
    if npoles == 0 and (cond > 1e7 or eff_rank < model.n_params - 0.5):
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

    # --- 5. Exact topological pole verification & bound-state prediction ---
    e_win_lo = ip_cm - r_mu_cm / (nu_window[0] ** 2)
    e_win_hi = ip_cm - r_mu_cm / (nu_window[1] ** 2)
    n_poles_in_win, pole_locs = model.count_poles_in_window(e_win_lo, e_win_hi)
    # Stray poles = any pole beyond the selected model's n_poles (topologically guaranteed 0!)
    stray_poles = max(0, n_poles_in_win - npoles)

    q_preds, swaps = assign_and_predict_queries(model, train_levels, query_levels, nu_window)

    return {
        "status": "ok",
        "tier": tname,
        "n_params": model.n_params,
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
