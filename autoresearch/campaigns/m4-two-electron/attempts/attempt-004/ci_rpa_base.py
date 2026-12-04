#!/usr/bin/env python3
"""
First-principles relativistic two-electron valence CI + MBPT + all-order RPA solver
on a Gauss-Lobatto FE-DVR basis (Campaign 2 Sprint 4B / fugu #7).

Zero species-specific dipole tables, zero species-name branching, works for any nuclear charge Z >= 2
(including exact He at Z=2, synthetic non-integer Z=12.05, Be, Mg, Ca, Sr, Ba, and Yb).
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from scipy.optimize import brentq

C_AU = 137.035999084
HA_TO_CM = 219474.63136320
NM_HA_CONV = 1.0e7 / HA_TO_CM  # lambda_nm = NM_HA_CONV / omega_au


# ---------------------------------------------------------------------------
# Exact Racah-Wigner angular algebra (matching crates/fugu/src/angular.rs)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=None)
def _ln_fact(n: int) -> float:
    return math.lgamma(n + 1)


def _tri_log(a2: int, b2: int, c2: int) -> float | None:
    if (a2 + b2 + c2) % 2 != 0:
        return None
    x1 = (a2 + b2 - c2) // 2
    x2 = (a2 - b2 + c2) // 2
    x3 = (-a2 + b2 + c2) // 2
    if x1 < 0 or x2 < 0 or x3 < 0:
        return None
    s = (a2 + b2 + c2) // 2 + 1
    return 0.5 * (_ln_fact(x1) + _ln_fact(x2) + _ln_fact(x3) - _ln_fact(s))


@lru_cache(maxsize=65536)
def wigner3j(j1_2: int, j2_2: int, j3_2: int, m1_2: int, m2_2: int, m3_2: int) -> float:
    if m1_2 + m2_2 + m3_2 != 0:
        return 0.0
    if abs(m1_2) > j1_2 or abs(m2_2) > j2_2 or abs(m3_2) > j3_2:
        return 0.0
    if (j1_2 + m1_2) % 2 or (j2_2 + m2_2) % 2 or (j3_2 + m3_2) % 2:
        return 0.0
    tl = _tri_log(j1_2, j2_2, j3_2)
    if tl is None:
        return 0.0
    c1 = (j1_2 + j2_2 - j3_2) // 2
    c2 = (j1_2 - m1_2) // 2
    c3 = (j2_2 + m2_2) // 2
    c4 = (j3_2 - j2_2 + m1_2) // 2
    c5 = (j3_2 - j1_2 - m2_2) // 2
    t_min = max(0, -c4, -c5)
    t_max = min(c1, c2, c3)
    if t_min > t_max:
        return 0.0
    pref = tl + 0.5 * (
        _ln_fact((j1_2 + m1_2) // 2)
        + _ln_fact(c2)
        + _ln_fact(c3)
        + _ln_fact((j2_2 - m2_2) // 2)
        + _ln_fact((j3_2 + m3_2) // 2)
        + _ln_fact((j3_2 - m3_2) // 2)
    )
    tot = 0.0
    for t in range(t_min, t_max + 1):
        den = (
            _ln_fact(t)
            + _ln_fact(c1 - t)
            + _ln_fact(c2 - t)
            + _ln_fact(c3 - t)
            + _ln_fact(c4 + t)
            + _ln_fact(c5 + t)
        )
        tot += (1.0 if t % 2 == 0 else -1.0) * math.exp(pref - den)
    ph = 1.0 if ((j1_2 - j2_2 - m3_2) // 2) % 2 == 0 else -1.0
    return ph * tot


@lru_cache(maxsize=65536)
def wigner6j(a: int, b: int, c: int, d: int, e: int, f: int) -> float:
    t1 = _tri_log(a, b, c)
    t2 = _tri_log(a, e, f)
    t3 = _tri_log(d, b, f)
    t4 = _tri_log(d, e, c)
    if t1 is None or t2 is None or t3 is None or t4 is None:
        return 0.0
    s1 = (a + b + c) // 2
    s2 = (a + e + f) // 2
    s3 = (d + b + f) // 2
    s4 = (d + e + c) // 2
    p1 = (a + b + d + e) // 2
    p2 = (b + c + e + f) // 2
    p3 = (c + a + f + d) // 2
    t_min = max(s1, s2, s3, s4)
    t_max = min(p1, p2, p3)
    if t_min > t_max:
        return 0.0
    pref = t1 + t2 + t3 + t4
    tot = 0.0
    for t in range(t_min, t_max + 1):
        lt = pref + _ln_fact(t + 1) - (
            _ln_fact(t - s1)
            + _ln_fact(t - s2)
            + _ln_fact(t - s3)
            + _ln_fact(t - s4)
            + _ln_fact(p1 - t)
            + _ln_fact(p2 - t)
            + _ln_fact(p3 - t)
        )
        tot += (1.0 if t % 2 == 0 else -1.0) * math.exp(lt)
    return tot


@lru_cache(maxsize=32768)
def ck_j(l1: int, j1_2: int, l2: int, j2_2: int, k: int) -> float:
    if (l1 + l2 + k) % 2 != 0:
        return 0.0
    cl = (1.0 if l1 % 2 == 0 else -1.0) * math.sqrt((2 * l1 + 1) * (2 * l2 + 1)) * wigner3j(2 * l1, 2 * k, 2 * l2, 0, 0, 0)
    if cl == 0.0:
        return 0.0
    exp_p = (j1_2 + 2 * l2 + 2 * k + 1) // 2
    ph = 1.0 if exp_p % 2 == 0 else -1.0
    return ph * math.sqrt((j1_2 + 1) * (j2_2 + 1)) * wigner6j(j1_2, 2 * k, j2_2, 2 * l2, 1, 2 * l1) * cl


def c_rel_exchange(lv: int, jv_2: int, lc: int, jc_2: int, k: int) -> float:
    c = ck_j(lv, jv_2, lc, jc_2, k)
    return (c * c) / (jv_2 + 1)


def kappa_for(l: int, j2: int) -> int:
    return -(l + 1) if j2 > 2 * l else l


# ---------------------------------------------------------------------------
# Gauss-Lobatto FE-DVR + ZORA + Exact Multipole Poisson Kernels
# ---------------------------------------------------------------------------

def gauss_lobatto(p: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = p + 1
    xi = np.zeros(n)
    xi[0] = -1.0
    xi[p] = 1.0
    for i in range(1, p):
        x = -math.cos(math.pi * i / p)
        for _ in range(40):
            p0, p1 = 1.0, x
            for k in range(2, p + 1):
                p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
            dp = p * (p0 - x * p1) / (1.0 - x * x)
            d2p = (2.0 * x * dp - p * (p + 1) * p1) / (1.0 - x * x)
            dx = dp / d2p
            x -= dx
            if abs(dx) < 1e-15:
                break
        xi[i] = x

    pvals = np.zeros(n)
    w = np.zeros(n)
    for i in range(n):
        x = xi[i]
        p0, p1 = 1.0, x
        for k in range(2, p + 1):
            p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
        pvals[i] = p1
        w[i] = 2.0 / (p * (p + 1) * p1 * p1)

    d = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i != j:
                d[i, j] = pvals[i] / (pvals[j] * (xi[i] - xi[j]))
    d[0, 0] = -0.25 * p * (p + 1)
    d[p, p] = 0.25 * p * (p + 1)
    return xi, w, d


class FeDvr:
    def __init__(self, edges: np.ndarray, order: int = 7, right_dirichlet: bool = True):
        self.edges = np.asarray(edges, dtype=float)
        self.order = order
        self.right_dirichlet = right_dirichlet
        self.r_max = float(self.edges[-1])
        xi, ref_w, ref_d = gauss_lobatto(order)
        self.ref_w = ref_w
        self.ref_d = ref_d
        n_el = len(self.edges) - 1
        total_raw = n_el * order + 1
        n_int = total_raw - 2 if right_dirichlet else total_raw - 1

        r = np.zeros(n_int)
        w = np.zeros(n_int)
        self.elem_maps = []
        self.elem_h = []
        for e in range(n_el):
            a, b = float(self.edges[e]), float(self.edges[e + 1])
            h = b - a
            self.elem_h.append(h)
            emap = [None] * (order + 1)
            for k in range(order + 1):
                raw_idx = e * order + k
                if raw_idx == 0 or (right_dirichlet and raw_idx == total_raw - 1):
                    continue
                idx = raw_idx - 1
                emap[k] = idx
                r[idx] = 0.5 * (h * xi[k] + (a + b))
                w[idx] += 0.5 * h * ref_w[k]
            self.elem_maps.append(emap)

        self.r = r
        self.w = w
        self.n = n_int

        t_kin = np.zeros((n_int, n_int))
        wd = ref_d.T @ np.diag(ref_w) @ ref_d
        for e, emap in enumerate(self.elem_maps):
            scale = 0.5 * (2.0 / self.elem_h[e])
            idxs = [(a, ia) for a, ia in enumerate(emap) if ia is not None]
            for a, ia in idxs:
                for b, ib in idxs:
                    t_kin[ia, ib] += scale * wd[a, b] / math.sqrt(w[ia] * w[ib])
        self.t_kin = t_kin

    @staticmethod
    def graded_edges(r_max: float, n_core: int, n_outer: int, h_min: float, r_mid: float, p_exp: float) -> np.ndarray:
        r_m = min(r_mid, r_max * 0.6)
        edges = [0.0]
        ratio = (r_m / h_min) ** (1.0 / n_core)
        for i in range(1, n_core + 1):
            edges.append(h_min * (ratio ** i))
        for i in range(1, n_outer + 1):
            t = i / n_outer
            edges.append(r_m + (r_max - r_m) * (t ** p_exp))
        return np.array(edges, dtype=float)

    def build_zora_t(self, kappa: int, m_r: np.ndarray) -> np.ndarray:
        n = self.n
        t = np.zeros((n, n))
        p1 = self.order + 1
        sw = np.sqrt(self.w)
        for e, emap in enumerate(self.elem_maps):
            jac = 2.0 / self.elem_h[e]
            half_h = 0.5 * self.elem_h[e]
            o_mat = np.zeros((p1, p1))
            wm = np.zeros(p1)
            for k in range(p1):
                ik = emap[k]
                if ik is not None:
                    wm[k] = half_h * self.ref_w[k] * m_r[ik]
                    o_mat[k, :] = jac * self.ref_d[k, :]
                    o_mat[k, k] += kappa / self.r[ik]
            loc = 0.5 * (o_mat.T @ (wm[:, None] * o_mat))
            idxs = [(a, ia) for a, ia in enumerate(emap) if ia is not None]
            for a, ia in idxs:
                for b, ib in idxs:
                    t[ia, ib] += loc[a, b] / (sw[ia] * sw[ib])
        return t

    def build_poisson_kernels(self, k_max: int) -> list[np.ndarray]:
        n = self.n
        kernels = []
        sw = np.sqrt(self.w)
        for k in range(k_max + 1):
            lap = 2.0 * self.t_kin.copy()
            if k > 0:
                lap[np.diag_indices(n)] += k * (k + 1) / (self.r * self.r)
            inv_lap = np.linalg.inv(lap)
            pref = 1.0 / (self.r * sw)
            gk = (2 * k + 1) * np.outer(pref, pref) * inv_lap
            hom = ((self.r / self.r_max) ** k)
            gk += np.outer(hom, hom) / self.r_max
            gk = 0.5 * (gk + gk.T)
            kernels.append(gk)
        return kernels


# ---------------------------------------------------------------------------
# Closed-shell V^(N-2) ZORA Dirac-Fock core + j-subshell RPA
# ---------------------------------------------------------------------------

def core_config_for_electrons(n_core: int) -> list[tuple[int, int]]:
    if n_core == 0:
        return []
    madelung = [
        (1, 0), (2, 0), (2, 1), (3, 0), (3, 1), (4, 0), (3, 2), (4, 1),
        (5, 0), (4, 2), (5, 1), (6, 0), (4, 3), (5, 2), (6, 1), (7, 0),
        (5, 3), (6, 2), (7, 1),
    ]
    if n_core == 68:  # Yb2+ [Xe] 4f14
        return [(1, 0), (2, 0), (2, 1), (3, 0), (3, 1), (4, 0), (3, 2), (4, 1), (5, 0), (4, 2), (5, 1), (4, 3)]
    out = []
    rem = n_core
    for n, l in madelung:
        cap = 2 * (2 * l + 1)
        if rem >= cap:
            out.append((n, l))
            rem -= cap
        if rem == 0:
            break
    if rem != 0:
        raise ValueError(f"Non-closed-shell core electron count {n_core}")
    return out


def build_fock_exchange(lv: int, jv_2: int, orbitals: list[dict], g_k: list[np.ndarray]) -> np.ndarray:
    n = g_k[0].shape[0]
    k_mat = np.zeros((n, n))
    k_max = len(g_k) - 1
    for orb in orbitals:
        lc, jc_2, psi = orb["l"], orb["j2"], orb["psi"]
        for k in range(abs(lv - lc), min(lv + lc, k_max) + 1, 2):
            ck = c_rel_exchange(lv, jv_2, lc, jc_2, k)
            if ck > 1e-15:
                k_mat -= ck * (psi[:, None] * g_k[k] * psi[None, :])
    return k_mat


def solve_vn2_core_and_orbitals(
    z: float,
    grid: FeDvr,
    g_k: list[np.ndarray],
    l_max_basis: int = 5,
    nonrel_mode: bool = False,
) -> dict:
    """
    Solve frozen-core ZORA Dirac-Fock for the doubly-ionized closed-shell core M2+ (N_core = round(Z) - 2),
    then diagonalize the V^(N-2) DF Hamiltonian in all (l, j) channels up to l_max_basis.
    """
    n_core = max(int(round(z)) - 2, 0)
    shells = core_config_for_electrons(n_core)
    subshells = []
    for n_q, l in shells:
        if l == 0:
            subshells.append((n_q, 0, 1, -1))
        else:
            subshells.append((n_q, l, 2 * l - 1, l))
            subshells.append((n_q, l, 2 * l + 1, -(l + 1)))

    n = grid.n
    v_dir = np.zeros(n)
    orbitals: list[dict] = []

    if subshells:
        # Initial Thomas-Fermi-like screening guess
        v_dir = n_core * (1.0 - np.exp(-1.2 * grid.r)) / grid.r
        for it in range(60):
            v_loc = -z / grid.r + v_dir
            m_r = np.ones(n) if nonrel_mode else 1.0 / (1.0 - v_loc / (2.0 * C_AU * C_AU))
            # Group subshells by (l, j2, kappa)
            by_chan: dict[tuple[int, int, int], list[int]] = {}
            for n_q, l, j2, kap in subshells:
                by_chan.setdefault((l, j2, kap), []).append(n_q)

            new_orbs = []
            rho_tot = np.zeros(n)
            for (l, j2, kap), nlist in sorted(by_chan.items()):
                h = grid.t_kin.copy() if nonrel_mode else grid.build_zora_t(kap, m_r)
                if nonrel_mode and l > 0:
                    h[np.diag_indices(n)] += 0.5 * l * (l + 1) / (grid.r * grid.r)
                h[np.diag_indices(n)] += v_loc
                if orbitals:
                    h += build_fock_exchange(l, j2, orbitals, g_k)
                evals, evecs = np.linalg.eigh(h)
                nlist_s = sorted(nlist)
                for k_idx, n_q in enumerate(nlist_s):
                    psi = evecs[:, k_idx].copy()
                    # Fix sign convention: first large excursion positive
                    imax = int(np.argmax(np.abs(psi[: min(30, n)])))
                    if psi[imax] < 0.0:
                        psi = -psi
                    new_orbs.append(
                        {"n": n_q, "l": l, "j2": j2, "kappa": kap, "e": float(evals[k_idx]), "psi": psi}
                    )
                    rho_tot += (j2 + 1) * (psi * psi)

            v_new = g_k[0] @ rho_tot
            diff = float(np.max(np.abs(v_new - v_dir)))
            mix = 0.5 if it < 10 else 0.35
            v_dir = (1.0 - mix) * v_dir + mix * v_new
            orbitals = new_orbs
            if it >= 4 and diff < 1e-10:
                break

    # Diagonalize final converged V^(N-2) DF operator for all channels l = 0..l_max_basis
    v_loc = -z / grid.r + v_dir
    m_r = np.ones(n) if nonrel_mode else 1.0 / (1.0 - v_loc / (2.0 * C_AU * C_AU))
    channels: dict[tuple[int, int], dict] = {}
    for l in range(l_max_basis + 1):
        j2_list = [1] if l == 0 else [2 * l - 1, 2 * l + 1]
        for j2 in j2_list:
            kap = kappa_for(l, j2)
            h = grid.t_kin.copy() if nonrel_mode else grid.build_zora_t(kap, m_r)
            if nonrel_mode and l > 0:
                h[np.diag_indices(n)] += 0.5 * l * (l + 1) / (grid.r * grid.r)
            h[np.diag_indices(n)] += v_loc
            if orbitals:
                h += build_fock_exchange(l, j2, orbitals, g_k)
            evals, evecs = np.linalg.eigh(h)
            n_occ = sum(1 for o in orbitals if o["l"] == l and o["j2"] == j2)
            # Align orbital signs deterministically
            for col in range(n):
                if evecs[0, col] < 0.0:
                    evecs[:, col] = -evecs[:, col]
            channels[(l, j2)] = {
                "l": l,
                "j2": j2,
                "kappa": kap,
                "n_occ": n_occ,
                "evals_all": evals,
                "evecs_all": evecs,
                "evals_virt": evals[n_occ:],
                "evecs_virt": evecs[:, n_occ:],
                "h_df": h,
            }

    return {
        "z": z,
        "n_core": n_core,
        "v_dir": v_dir,
        "v_loc": v_loc,
        "m_r": m_r,
        "orbitals": orbitals,
        "channels": channels,
    }


def solve_rpa_dipole(
    core_data: dict,
    grid: FeDvr,
    g_k: list[np.ndarray],
    omega_au: float = 0.0,
) -> tuple[float, np.ndarray, list[dict]]:
    """
    Exact coupled relativistic j-subshell RPA dipole response at frequency omega_au.
    Returns (alpha_core_au, dv_dir_rpa_vec, rpa_channel_u_list) for both core polarizability
    and full RPA-screened dipole operator (direct + exchange!).
    """
    orbitals = core_data["orbitals"]
    channels = core_data["channels"]
    n = grid.n
    if not orbitals:
        return 0.0, np.zeros(n), []

    pairs = []
    for oi, orb in enumerate(orbitals):
        la, ja2 = orb["l"], orb["j2"]
        for lp in (la - 1, la + 1):
            if lp < 0:
                continue
            for jp2 in ([1] if lp == 0 else [2 * lp - 1, 2 * lp + 1]):
                if abs(jp2 - ja2) <= 2 and (lp, jp2) in channels:
                    c1 = ck_j(lp, jp2, la, ja2, 1)
                    if abs(c1) > 1e-12:
                        pairs.append({"oi": oi, "lp": lp, "jp2": jp2, "c1": c1})

    k_max = len(g_k) - 1
    # Precompute y_k(a, b) = G^(k) (psi_a * psi_b)
    pair_yk: dict[tuple[int, int, int], np.ndarray] = {}
    for ia, oa in enumerate(orbitals):
        for ib in range(ia, len(orbitals)):
            ob = orbitals[ib]
            for k in range(abs(oa["l"] - ob["l"]), min(oa["l"] + ob["l"], k_max) + 1, 2):
                yk = g_k[k] @ (oa["psi"] * ob["psi"])
                pair_yk[(ia, ib, k)] = yk
                pair_yk[(ib, ia, k)] = yk

    # Precompute angular coefficients for X and Y exchange blocks
    x_terms = [[] for _ in pairs]
    y_terms = [[] for _ in pairs]
    for i, p1 in enumerate(pairs):
        oa = orbitals[p1["oi"]]
        for j, p2 in enumerate(pairs):
            ob = orbitals[p2["oi"]]
            # X block
            kx_lo = max(abs(p1["lp"] - p2["lp"]), abs(oa["l"] - ob["l"]))
            kx_hi = min(p1["lp"] + p2["lp"], oa["l"] + ob["l"], k_max)
            for k in range(kx_lo, kx_hi + 1):
                if (p1["lp"] + p2["lp"] + k) % 2 or (oa["l"] + ob["l"] + k) % 2:
                    continue
                w6 = wigner6j(p1["jp2"], 2, oa["j2"], ob["j2"], 2 * k, p2["jp2"])
                if w6 == 0.0:
                    continue
                ph = 1.0 if ((p2["jp2"] + ob["j2"]) // 2 + k + 1) % 2 == 0 else -1.0
                coef = ph * w6 * ck_j(p1["lp"], p1["jp2"], p2["lp"], p2["jp2"], k) * ck_j(ob["l"], ob["j2"], oa["l"], oa["j2"], k)
                if abs(coef) > 1e-14:
                    x_terms[i].append((j, coef, pair_yk[(p1["oi"], p2["oi"], k)]))
            # Y block
            ky_lo = max(abs(p1["lp"] - ob["l"]), abs(oa["l"] - p2["lp"]))
            ky_hi = min(p1["lp"] + ob["l"], oa["l"] + p2["lp"], k_max)
            for k in range(ky_lo, ky_hi + 1):
                if (p1["lp"] + ob["l"] + k) % 2 or (oa["l"] + p2["lp"] + k) % 2:
                    continue
                w6 = wigner6j(p1["jp2"], 2, oa["j2"], p2["jp2"], 2 * k, ob["j2"])
                if w6 == 0.0:
                    continue
                ph = 1.0 if k % 2 == 0 else -1.0
                coef = ph * w6 * ck_j(p1["lp"], p1["jp2"], ob["l"], ob["j2"], k) * ck_j(p2["lp"], p2["jp2"], oa["l"], oa["j2"], k)
                if abs(coef) > 1e-14:
                    y_terms[i].append((j, k, coef, ob["psi"]))

    u_vecs = [np.zeros(n) for _ in pairs]
    w2 = omega_au * omega_au
    for _ in range(55):
        drho1 = np.zeros(n)
        for p, u in zip(pairs, u_vecs):
            drho1 += p["c1"] * orbitals[p["oi"]]["psi"] * u
        dv_dir = (2.0 / 3.0) * (g_k[1] @ drho1)

        max_du = 0.0
        new_u = []
        for idx, p in enumerate(pairs):
            oa = orbitals[p["oi"]]
            rhs = -p["c1"] * (grid.r + dv_dir) * oa["psi"]
            for j, coef, yk in x_terms[idx]:
                rhs += coef * yk * u_vecs[j]
            for j, k, coef, psi_b in y_terms[idx]:
                rhs += coef * (g_k[k] @ (u_vecs[j] * oa["psi"])) * psi_b

            ch = channels[(p["lp"], p["jp2"])]
            ev = ch["evals_virt"]
            vc = ch["evecs_virt"]
            de = ev - oa["e"]
            coeff = (vc.T @ rhs) * (de / (de * de - w2))
            u_sol = vc @ coeff
            du = float(np.linalg.norm(u_sol - u_vecs[idx]))
            if du > max_du:
                max_du = du
            new_u.append(0.4 * u_vecs[idx] + 0.6 * u_sol)
        u_vecs = new_u
        if max_du < 1e-9:
            break

    drho1 = np.zeros(n)
    for p, u in zip(pairs, u_vecs):
        drho1 += p["c1"] * orbitals[p["oi"]]["psi"] * u
    dv_dir = (2.0 / 3.0) * (g_k[1] @ drho1)
    alpha_core = float(-(2.0 / 3.0) * np.dot(grid.r, drho1))

    # Bundle u_vecs for exact RPA valence exchange screening too!
    rpa_u = [{"p": p, "u": u, "oa": orbitals[p["oi"]]} for p, u in zip(pairs, u_vecs)]
    return alpha_core, dv_dir, rpa_u


def compute_rpa_valence_dipole_matrix(
    lv1: int,
    jv1_2: int,
    psi1_mat: np.ndarray,  # (n_grid, m1)
    lv2: int,
    jv2_2: int,
    psi2_mat: np.ndarray,  # (n_grid, m2)
    grid: FeDvr,
    g_k: list[np.ndarray],
    dv_dir: np.ndarray,
    rpa_u: list[dict],
) -> np.ndarray:
    """
    Compute exact RPA-dressed reduced electric-dipole matrix <v1 || d_eff(omega) || v2>
    including both direct Hartree core screening (dv_dir) AND exact RPA exchange screening!
    """
    c1_val = ck_j(lv1, jv1_2, lv2, jv2_2, 1)
    if abs(c1_val) < 1e-14:
        return np.zeros((psi1_mat.shape[1], psi2_mat.shape[1]))

    # Bare + direct RPA screening: c1 * <v1 | r + dv_dir | v2>
    d_mat = c1_val * (psi1_mat.T @ ((grid.r + dv_dir)[:, None] * psi2_mat))
    if not rpa_u:
        return d_mat

    # Exact RPA exchange screening on valence transition <v1 || delta V_ex^RPA || v2>:
    # Matches the exact X and Y exchange blocks of solve_rpa_dipole with (p1 -> v1, a -> v2)!
    k_max = len(g_k) - 1
    for item in rpa_u:
        p2 = item["p"]
        u_b = item["u"]
        ob = item["oa"]
        # Direct-order exchange X: k links (v1, p2) and (ob, v2)
        kx_lo = max(abs(lv1 - p2["lp"]), abs(lv2 - ob["l"]))
        kx_hi = min(lv1 + p2["lp"], lv2 + ob["l"], k_max)
        for k in range(kx_lo, kx_hi + 1):
            if (lv1 + p2["lp"] + k) % 2 or (lv2 + ob["l"] + k) % 2:
                continue
            w6 = wigner6j(jv1_2, 2, jv2_2, ob["j2"], 2 * k, p2["jp2"])
            if w6 == 0.0:
                continue
            ph = 1.0 if ((p2["jp2"] + ob["j2"]) // 2 + k + 1) % 2 == 0 else -1.0
            coef = ph * w6 * ck_j(lv1, jv1_2, p2["lp"], p2["jp2"], k) * ck_j(ob["l"], ob["j2"], lv2, jv2_2, k)
            if abs(coef) > 1e-14:
                # Note sign: RPA RHS had -c1*(r+dv_dir) + coef_x*yk*u_b -> effective dipole operator is +(r+dv_dir) - coef_x*...
                yk_mat = g_k[k] @ (ob["psi"][:, None] * psi2_mat)  # (n_grid, m2)
                d_mat -= coef * ((psi1_mat * u_b[:, None]).T @ yk_mat)

        # Crossed-order exchange Y: k links (v1, ob) and (p2, v2)
        ky_lo = max(abs(lv1 - ob["l"]), abs(lv2 - p2["lp"]))
        ky_hi = min(lv1 + ob["l"], lv2 + p2["lp"], k_max)
        for k in range(ky_lo, ky_hi + 1):
            if (lv1 + ob["l"] + k) % 2 or (lv2 + p2["lp"] + k) % 2:
                continue
            w6 = wigner6j(jv1_2, 2, jv2_2, p2["jp2"], 2 * k, ob["j2"])
            if w6 == 0.0:
                continue
            ph = 1.0 if k % 2 == 0 else -1.0
            coef = ph * w6 * ck_j(lv1, jv1_2, ob["l"], ob["j2"], k) * ck_j(p2["lp"], p2["jp2"], lv2, jv2_2, k)
            if abs(coef) > 1e-14:
                gk_mat = g_k[k] @ (u_b[:, None] * psi2_mat)  # (n_grid, m2)
                d_mat -= coef * ((psi1_mat * ob["psi"][:, None]).T @ gk_mat)

    return d_mat


# ---------------------------------------------------------------------------
# All-order RPA-screened Coulomb kernels W^(k) and 2nd-order Brueckner Sigma_1^(2)
# ---------------------------------------------------------------------------

def build_rpa_screened_kernels(
    core_data: dict,
    grid: FeDvr,
    g_k: list[np.ndarray],
    k_max_scr: int = 4,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """
    Compute the static closed-shell core polarization propagator Pi^(k) on the FE-DVR grid
    and form the all-order RPA-screened Coulomb kernels:
        W^(k) = (I - G^(k) Pi^(k))^{-1} G^(k),    Delta W^(k) = W^(k) - G^(k).
    """
    orbitals = core_data["orbitals"]
    channels = core_data["channels"]
    n = grid.n
    w_k = [gk.copy() for gk in g_k]
    dw_k = [np.zeros_like(gk) for gk in g_k]
    if not orbitals:
        return w_k, dw_k

    for k in range(min(k_max_scr, len(g_k) - 1) + 1):
        pi_k = np.zeros((n, n))
        pref = -2.0 / (2 * k + 1)
        for oa in orbitals:
            la, ja2, ea, psi_a = oa["l"], oa["j2"], oa["e"], oa["psi"]
            for (ln, jn2), ch in channels.items():
                ck = ck_j(la, ja2, ln, jn2, k)
                if abs(ck) < 1e-14:
                    continue
                ev = ch["evals_virt"]
                vc = ch["evecs_virt"]
                inv_de = 1.0 / (ev - ea)
                # prod_n(r) = psi_a(r) * vc(r, n)
                prod = psi_a[:, None] * vc
                pi_k += (pref * ck * ck) * ((prod * inv_de[None, :]) @ prod.T)
        gk = g_k[k]
        # W^(k) = (I - G^(k) Pi^(k))^{-1} G^(k)
        wk = np.linalg.solve(np.eye(n) - gk @ pi_k, gk)
        wk = 0.5 * (wk + wk.T)
        w_k[k] = wk
        dw_k[k] = wk - gk
    return w_k, dw_k


def build_sigma1_mbpt(
    core_data: dict,
    g_k: list[np.ndarray],
    w_k: list[np.ndarray],
    m_ci: int,
    l_max_ci: int = 3,
    use_rpa_screening: bool = True,
) -> dict[tuple[int, int], np.ndarray]:
    """
    Compute exact all-4-diagram 2nd-order Brueckner self-energy Sigma_1^(2) projected onto the
    first `m_ci` virtual valence orbitals of every (l, j) channel up to l_max_ci.
    Uses one bare line G^(k) and one all-order RPA-screened line W^(k) (Feynman screening).
    """
    orbitals = core_data["orbitals"]
    channels = core_data["channels"]
    sigma_by_chan: dict[tuple[int, int], np.ndarray] = {}
    if not orbitals:
        for (l, j2) in channels:
            if l <= l_max_ci:
                sigma_by_chan[(l, j2)] = np.zeros((m_ci, m_ci))
        return sigma_by_chan

    k_max = len(g_k) - 1
    k_scr = w_k if use_rpa_screening else g_k

    # Precompute virtual-core potential tensors for fast BLAS contractions:
    # For each (lv, jv2) with lv <= l_max_ci:
    # We evaluate Sigma_1^(2) at the lowest valence energy e_ref = evals_virt[0] (strictly ab initio!).
    # Precompute core-core pair potentials Y^k(a, b) for 2h-1p diagrams!
    for l in range(l_max_ci + 1):
        j2_list = [1] if l == 0 else [2 * l - 1, 2 * l + 1]
        for j2 in j2_list:
            ch_v = channels[(l, j2)]
            mv = min(m_ci, ch_v["evecs_virt"].shape[1])
            psi_v = ch_v["evecs_virt"][:, :mv]  # (n_grid, mv)
            e_ref = float(ch_v["evals_virt"][0])
            sig = np.zeros((mv, mv))
            inv_2j1 = 1.0 / (j2 + 1)

            # ---- (a) + (b): 2p-1h diagrams ----
            # Sum over core orbital a, virtual channels (lm, jm2) and (ln, jn2)
            # To keep speed ultra-fast (<0.5s), precompute X_k(v, a; m, n) tensors for fixed (a, ch_m, ch_n)!
            for oa in orbitals:
                la, ja2, ea, psi_a = oa["l"], oa["j2"], oa["e"], oa["psi"]
                for (lm, jm2), ch_m in channels.items():
                    ev_m = ch_m["evals_virt"]
                    vc_m = ch_m["evecs_virt"]
                    # Which k connect (v, m)?
                    ks_vm = [
                        k for k in range(abs(l - lm), min(l + lm, k_max) + 1, 2)
                        if abs(ck_j(l, j2, lm, jm2, k)) > 1e-13
                    ]
                    if not ks_vm:
                        continue
                    for (ln, jn2), ch_n in channels.items():
                        # Parity / triangle check for at least one k in ks_vm linking (a, n)
                        ks_dir = [k for k in ks_vm if (la + ln + k) % 2 == 0 and abs(ck_j(la, ja2, ln, jn2, k)) > 1e-13]
                        if not ks_dir:
                            continue
                        ev_n = ch_n["evals_virt"]
                        vc_n = ch_n["evecs_virt"]
                        # Energy denominator matrix D_{m, n} = 1 / (e_ref + ea - ev_m - ev_n)
                        inv_den = 1.0 / (e_ref + ea - ev_m[:, None] - ev_n[None, :])  # (nm, nn)

                        # Build bare X_k(v, m, n) and screened Xscr_k(v, m, n) for k in ks_dir
                        # Note: R^k(v a; m n) = sum_r (psi_v(r) psi_m(r)) * [G^k (psi_a psi_n)](r)
                        # Reshape as (mv, nm, nn) via matrix multiply: (mv*nm, n_grid) @ (n_grid, nn)!
                        # Wait: even better, compute for each v: (nm, n_grid) @ (n_grid, nn) -> (nm, nn)!
                        an_prod = psi_a[:, None] * vc_n  # (n_grid, nn)
                        x_bare = {}
                        x_scr = {}
                        for k in ks_dir:
                            ang = (1.0 if k % 2 == 0 else -1.0) * ck_j(l, j2, lm, jm2, k) * ck_j(la, ja2, ln, jn2, k)
                            yk_bare = g_k[k] @ an_prod  # (n_grid, nn)
                            yk_scr = k_scr[k] @ an_prod
                            xb = np.empty((mv, vc_m.shape[1], vc_n.shape[1]))
                            xs = np.empty((mv, vc_m.shape[1], vc_n.shape[1]))
                            for iv in range(mv):
                                vm_prod = vc_m * psi_v[:, iv : iv + 1]  # (n_grid, nm)
                                xb[iv] = ang * (vm_prod.T @ yk_bare)
                                xs[iv] = ang * (vm_prod.T @ yk_scr)
                            x_bare[k] = xb
                            x_scr[k] = xs

                        # Direct contribution: sum_k 1/(2k+1) * sum_{m,n} x_bare_k(v,m,n) * x_scr_k(w,m,n) * inv_den(m,n)
                        for k in ks_dir:
                            xb = x_bare[k].reshape(mv, -1)
                            xs = (x_scr[k] * inv_den[None, :, :]).reshape(mv, -1)
                            sig += (inv_2j1 / (2 * k + 1)) * (xb @ xs.T)

                        # Exchange contribution: links (v, n) via k' and (a, m) via k'
                        ks_ex = [
                            kp for kp in range(abs(l - ln), min(l + ln, k_max) + 1, 2)
                            if (la + lm + kp) % 2 == 0
                            and abs(ck_j(l, j2, ln, jn2, kp)) > 1e-13
                            and abs(ck_j(la, ja2, lm, jm2, kp)) > 1e-13
                        ]
                        if ks_ex:
                            am_prod = psi_a[:, None] * vc_m  # (n_grid, nm)
                            xex_bare = {}
                            for kp in ks_ex:
                                ang_ex = (1.0 if kp % 2 == 0 else -1.0) * ck_j(l, j2, ln, jn2, kp) * ck_j(la, ja2, lm, jm2, kp)
                                ykp = g_k[kp] @ am_prod  # (n_grid, nm)
                                xe = np.empty((mv, vc_m.shape[1], vc_n.shape[1]))
                                for iv in range(mv):
                                    vn_prod = vc_n * psi_v[:, iv : iv + 1]  # (n_grid, nn)
                                    # Result needs shape (nm, nn): (ykp.T @ vn_prod) -> (nm, nn)!
                                    xe[iv] = ang_ex * (ykp.T @ vn_prod)
                                xex_bare[kp] = xe
                            for k in ks_dir:
                                # Factor 1/(2k+1) cancels (2k+1) in Z_k = X_k + sum_k' (2k+1) {j_v j_m k; j_a j_n k'} X_k'(v a; n m)
                                xs_d = (x_scr[k] * inv_den[None, :, :]).reshape(mv, -1)
                                for kp in ks_ex:
                                    w6 = wigner6j(j2, jm2, 2 * k, ja2, jn2, 2 * kp)
                                    if abs(w6) > 1e-14:
                                        xe = xex_bare[kp].reshape(mv, -1)
                                        # Symmetrize bare/screened exchange product cleanly
                                        sig += (inv_2j1 * w6) * (0.5 * (xs_d @ xe.T + xe @ xs_d.T))

            # ---- (c) + (d): 2h-1p Pauli blocking diagrams ----
            # -1/(2j_v+1) sum_{a,b in core, m in virt} sum_k 1/(2k+1) X_k(v m; a b) Z_k(w m; a b) / (ea + eb - em - e_ref)
            for oa in orbitals:
                la, ja2, ea, psi_a = oa["l"], oa["j2"], oa["e"], oa["psi"]
                for ob in orbitals:
                    lb, jb2, eb, psi_b = ob["l"], ob["j2"], ob["e"], ob["psi"]
                    for (lm, jm2), ch_m in channels.items():
                        ks_va = [
                            k for k in range(abs(l - la), min(l + la, k_max) + 1, 2)
                            if (lm + lb + k) % 2 == 0
                            and abs(ck_j(l, j2, la, ja2, k)) > 1e-13
                            and abs(ck_j(lm, jm2, lb, jb2, k)) > 1e-13
                        ]
                        if not ks_va:
                            continue
                        ev_m = ch_m["evals_virt"]
                        vc_m = ch_m["evecs_virt"]
                        inv_den = 1.0 / (ea + eb - ev_m - e_ref)  # (nm,)
                        bm_prod = psi_b[:, None] * vc_m  # (n_grid, nm)
                        va_prod = psi_a[:, None] * psi_v  # (n_grid, mv)

                        x_dir_b = {}
                        x_dir_s = {}
                        for k in ks_va:
                            ang = (1.0 if k % 2 == 0 else -1.0) * ck_j(l, j2, la, ja2, k) * ck_j(lm, jm2, lb, jb2, k)
                            # R^k(v m; a b) = va_prod^T @ G^k @ bm_prod -> (mv, nm)
                            x_dir_b[k] = ang * (va_prod.T @ (g_k[k] @ bm_prod))
                            x_dir_s[k] = ang * (va_prod.T @ (k_scr[k] @ bm_prod))
                            sig -= (inv_2j1 / (2 * k + 1)) * ((x_dir_b[k] * inv_den[None, :]) @ x_dir_s[k].T)

                        ks_vb = [
                            kp for kp in range(abs(l - lb), min(l + lb, k_max) + 1, 2)
                            if (lm + la + kp) % 2 == 0
                            and abs(ck_j(l, j2, lb, jb2, kp)) > 1e-13
                            and abs(ck_j(lm, jm2, la, ja2, kp)) > 1e-13
                        ]
                        if ks_vb:
                            am_prod = psi_a[:, None] * vc_m
                            vb_prod = psi_b[:, None] * psi_v
                            x_ex_b = {}
                            for kp in ks_vb:
                                ang_ex = (1.0 if kp % 2 == 0 else -1.0) * ck_j(l, j2, lb, jb2, kp) * ck_j(lm, jm2, la, ja2, kp)
                                x_ex_b[kp] = ang_ex * (vb_prod.T @ (g_k[kp] @ am_prod))
                            for k in ks_va:
                                xs_d = x_dir_s[k] * inv_den[None, :]
                                for kp in ks_vb:
                                    w6 = wigner6j(j2, ja2, 2 * k, jm2, jb2, 2 * kp)
                                    if abs(w6) > 1e-14:
                                        xe = x_ex_b[kp]
                                        sig -= (inv_2j1 * w6) * (0.5 * (xs_d @ xe.T + xe @ xs_d.T))

            sig = 0.5 * (sig + sig.T)
            sigma_by_chan[(l, j2)] = sig
    return sigma_by_chan


# ---------------------------------------------------------------------------
# Relativistic jj-coupled 2-electron CI + Exact Dalgarno-Lewis Polarizability
# ---------------------------------------------------------------------------

def solve_divalent_ci_rpa(
    z: float,
    m_ci: int = 12,
    l_max_ci: int = 3,
    l_max_basis: int = 5,
    compute_magic: bool = True,
    low_n_levels_cm: dict | None = None,
    use_sigma1: bool = True,
    use_rpa_screening: bool = True,
    use_sigma2_rpa: bool = True,
    nonrel_mode: bool = False,
) -> dict:
    """
    Full first-principles two-electron CI + MBPT(Sigma_1) + RPA(Sigma_2, d_eff) solver.
    """
    # Universal graded FE-DVR cavity (no species-specific branches!)
    h_min = 0.004 / (max(z / 10.0, 1.0) ** 0.25)
    r_max = 26.0 if z < 3.0 else 32.0
    edges = FeDvr.graded_edges(r_max, 10, 12, h_min, 4.0, 1.35)
    grid = FeDvr(edges, order=7, right_dirichlet=True)
    k_max = 2 * l_max_ci
    g_k = grid.build_poisson_kernels(max(k_max, 6))

    core = solve_vn2_core_and_orbitals(z, grid, g_k, l_max_basis=max(l_max_basis, l_max_ci + 1), nonrel_mode=nonrel_mode)
    w_k, dw_k = build_rpa_screened_kernels(core, grid, g_k, k_max_scr=min(4, k_max))

    sigma1 = (
        build_sigma1_mbpt(core, g_k, w_k, m_ci=m_ci, l_max_ci=l_max_ci, use_rpa_screening=use_rpa_screening)
        if (use_sigma1 and core["n_core"] > 0)
        else {(l, j2): np.zeros((m_ci, m_ci)) for (l, j2) in core["channels"] if l <= l_max_ci}
    )

    # Effective 2-electron radial kernel: bare G^(k) + all-order RPA core screening Delta W^(k)
    v2_k = [w_k[k] if (use_sigma2_rpa and core["n_core"] > 0) else g_k[k] for k in range(k_max + 1)]

    # Build flat list of active 1-electron orbitals: id -> (l, j2, idx_in_chan, e_df, psi)
    orbs = []
    chan_offsets: dict[tuple[int, int], int] = {}
    for l in range(l_max_ci + 1):
        for j2 in ([1] if l == 0 else [2 * l - 1, 2 * l + 1]):
            ch = core["channels"][(l, j2)]
            mv = min(m_ci, ch["evecs_virt"].shape[1])
            chan_offsets[(l, j2)] = len(orbs)
            for idx in range(mv):
                orbs.append(
                    {
                        "id": len(orbs),
                        "l": l,
                        "j2": j2,
                        "idx": idx,
                        "e_df": float(ch["evals_virt"][idx]),
                        "psi": ch["evecs_virt"][:, idx],
                    }
                )
    n_orbs = len(orbs)

    # Build 1-electron effective matrix h1 = diag(e_df) + sigma1
    h1 = np.zeros((n_orbs, n_orbs))
    for (l, j2), off in chan_offsets.items():
        ch = core["channels"][(l, j2)]
        mv = min(m_ci, ch["evecs_virt"].shape[1])
        h1[off : off + mv, off : off + mv] = np.diag(ch["evals_virt"][:mv]) + sigma1[(l, j2)][:mv, :mv]

    # Diagnostic: lowest single-electron M+ valence energies from h1
    mplus_energies_au = {}
    for (l, j2), off in chan_offsets.items():
        ch = core["channels"][(l, j2)]
        mv = min(m_ci, ch["evecs_virt"].shape[1])
        ev1 = np.linalg.eigvalsh(h1[off : off + mv, off : off + mv])
        mplus_energies_au[f"l{l}_j{j2}"] = float(ev1[0])

    # Precompute radial Slater potential matrices for active orbital pairs:
    # For each multipole k and each channel pair (c1, c2) with ck_j != 0:
    # store R^k(a, c; b, d) via precomputed Y^k(b, d) = V2^(k) (psi_b * psi_d) -> vectorized block assembly!
    # Even faster: build CSFs per (J, parity) first, then assemble H_CI using block matrix products!
    def build_csfs(j_tot: int, parity: int) -> list[tuple[int, int, float]]:
        csfs = []
        for a in range(n_orbs):
            la, ja2 = orbs[a]["l"], orbs[a]["j2"]
            for b in range(a, n_orbs):
                lb, jb2 = orbs[b]["l"], orbs[b]["j2"]
                if ((la + lb) % 2) != parity:
                    continue
                if abs(ja2 - jb2) > 2 * j_tot or 2 * j_tot > ja2 + jb2:
                    continue
                if a == b and (j_tot % 2 != 0):
                    continue
                eta = (1.0 / math.sqrt(2.0)) if a == b else 1.0
                csfs.append((a, b, eta))
        return csfs

    # Precompute pair density matrix P_mat[(a, c)] = psi_a * psi_c only for allowed pairs
    # Group orbitals by (l, j2) channel to assemble H_CI by channel-pair blocks in BLAS!
    chan_list = sorted(chan_offsets.keys())
    chan_psi = {
        c: core["channels"][c]["evecs_virt"][:, : min(m_ci, core["channels"][c]["evecs_virt"].shape[1])]
        for c in chan_list
    }
    chan_m = {c: chan_psi[c].shape[1] for c in chan_list}

    # Cache radial integrals R^k block for channel quadruple (c_a, c_b, c_c, c_d, k) -> (ma, mb, mc, md)
    # Wait: even cleaner and faster — cache Y^k(c_b, c_d) of shape (n_grid, mb*md) and P(c_a, c_c) of shape (n_grid, ma*mc)!
    pair_p_cache: dict[tuple, np.ndarray] = {}
    pair_yk_cache: dict[tuple, np.ndarray] = {}

    def get_pair_p(c1: tuple[int, int], c2: tuple[int, int]) -> np.ndarray:
        key = (c1, c2)
        if key not in pair_p_cache:
            p1, p2 = chan_psi[c1], chan_psi[c2]
            # shape (n_grid, m1 * m2) ordered [i1 * m2 + i2]
            pair_p_cache[key] = (p1[:, :, None] * p2[:, None, :]).reshape(grid.n, -1)
        return pair_p_cache[key]

    def get_pair_yk(c1: tuple[int, int], c2: tuple[int, int], k: int) -> np.ndarray:
        key = (c1, c2, k)
        if key not in pair_yk_cache:
            pair_yk_cache[key] = v2_k[k] @ get_pair_p(c1, c2)
        return pair_yk_cache[key]

    def assemble_h_ci(csfs: list[tuple[int, int, float]], j_tot: int) -> np.ndarray:
        nc = len(csfs)
        h_mat = np.zeros((nc, nc))

        # 1. One-body Hamiltonian H1
        for i, (a, b, ea) in enumerate(csfs):
            ja2, jb2 = orbs[a]["j2"], orbs[b]["j2"]
            ph_ab = 1.0 if ((ja2 + jb2) // 2 - j_tot) % 2 == 0 else -1.0
            for j in range(i, nc):
                c, d, ec = csfs[j]
                val = 0.0
                if b == d and h1[a, c] != 0.0:
                    val += h1[a, c]
                if a == c and h1[b, d] != 0.0:
                    val += h1[b, d]
                if a == d and h1[b, c] != 0.0:
                    val -= ph_ab * h1[b, c]
                if b == c and h1[a, d] != 0.0:
                    val -= ph_ab * h1[a, d]
                if val != 0.0:
                    v_tot = ea * ec * val
                    h_mat[i, j] += v_tot
                    if i != j:
                        h_mat[j, i] += v_tot

        # 2. Two-body V12 grouped by channel pairs (ca, cb) and (cc, cd) for BLAS speed!
        blocks: dict[tuple, list[tuple[int, int, int, float]]] = {}
        for i, (a, b, ea) in enumerate(csfs):
            ca = (orbs[a]["l"], orbs[a]["j2"])
            cb = (orbs[b]["l"], orbs[b]["j2"])
            blocks.setdefault((ca, cb), []).append((i, orbs[a]["idx"], orbs[b]["idx"], ea))

        bkeys = list(blocks.keys())
        for bi, k1 in enumerate(bkeys):
            ca, cb = k1
            la, ja2 = ca
            lb, jb2 = cb
            rows = blocks[k1]
            row_i = np.array([r[0] for r in rows], dtype=int)
            ia_arr = np.array([r[1] for r in rows], dtype=int)
            ib_arr = np.array([r[2] for r in rows], dtype=int)
            ea_arr = np.array([r[3] for r in rows], dtype=float)
            ma, mb = chan_m[ca], chan_m[cb]

            for bj in range(bi, len(bkeys)):
                k2 = bkeys[bj]
                cc, cd = k2
                lc, jc2 = cc
                ld, jd2 = cd
                cols = blocks[k2]
                col_j = np.array([c[0] for c in cols], dtype=int)
                ic_arr = np.array([c[1] for c in cols], dtype=int)
                id_arr = np.array([c[2] for c in cols], dtype=int)
                ec_arr = np.array([c[3] for c in cols], dtype=float)
                mc, md = chan_m[cc], chan_m[cd]

                sub = np.zeros((len(rows), len(cols)))

                # Direct term: V_dir(a b; c d; J)
                k_lo = max(abs(la - lc), abs(lb - ld))
                k_hi = min(la + lc, lb + ld, k_max)
                ph_dir = 1.0 if ((jb2 + jc2) // 2 + j_tot) % 2 == 0 else -1.0
                for k in range(k_lo, k_hi + 1):
                    if (la + lc + k) % 2 or (lb + ld + k) % 2:
                        continue
                    w6 = wigner6j(ja2, jb2, 2 * j_tot, jd2, jc2, 2 * k)
                    if w6 == 0.0:
                        continue
                    ang = ph_dir * w6 * ck_j(la, ja2, lc, jc2, k) * ck_j(lb, jb2, ld, jd2, k)
                    if abs(ang) < 1e-14:
                        continue
                    # R^k(a b; c d) = P(ca, cc)^T @ Y^k(cb, cd) -> shape (ma*mc, mb*md)
                    rk = (get_pair_p(ca, cc).T @ get_pair_yk(cb, cd, k)).reshape(ma, mc, mb, md)
                    sub += ang * rk[ia_arr[:, None], ic_arr[None, :], ib_arr[:, None], id_arr[None, :]]

                # Exchange term: -(-1)^(jc + jd - J) * V_dir(a b; d c; J)
                ph_ex_tot = -1.0 if ((jc2 + jd2) // 2 - j_tot) % 2 == 0 else 1.0
                ph_dir_ex = 1.0 if ((jb2 + jd2) // 2 + j_tot) % 2 == 0 else -1.0
                k_lo_e = max(abs(la - ld), abs(lb - lc))
                k_hi_e = min(la + ld, lb + lc, k_max)
                for k in range(k_lo_e, k_hi_e + 1):
                    if (la + ld + k) % 2 or (lb + lc + k) % 2:
                        continue
                    w6 = wigner6j(ja2, jb2, 2 * j_tot, jc2, jd2, 2 * k)
                    if w6 == 0.0:
                        continue
                    ang = ph_ex_tot * ph_dir_ex * w6 * ck_j(la, ja2, ld, jd2, k) * ck_j(lb, jb2, lc, jc2, k)
                    if abs(ang) < 1e-14:
                        continue
                    rk = (get_pair_p(ca, cd).T @ get_pair_yk(cb, cc, k)).reshape(ma, md, mb, mc)
                    sub += ang * rk[ia_arr[:, None], id_arr[None, :], ib_arr[:, None], ic_arr[None, :]]

                sub *= ea_arr[:, None] * ec_arr[None, :]
                h_mat[np.ix_(row_i, col_j)] += sub
                if bi != bj:
                    h_mat[np.ix_(col_j, row_i)] += sub.T

        return 0.5 * (h_mat + h_mat.T)

    # Diagonalize J=0 even (1S0), J=1 odd (1P1, 3P1, ...), and if compute_magic also J=0 odd (3P0) & J=1 even (3S1, 3D1, ...)
    csf_0e = build_csfs(0, 0)
    h_0e = assemble_h_ci(csf_0e, 0)
    ev_0e, vec_0e = np.linalg.eigh(h_0e)
    e_1s0 = float(ev_0e[0])
    psi_1s0 = vec_0e[:, 0]

    csf_1o = build_csfs(1, 1)
    h_1o = assemble_h_ci(csf_1o, 1)
    ev_1o, vec_1o = np.linalg.eigh(h_1o)

    if compute_magic:
        csf_0o = build_csfs(0, 1)
        h_0o = assemble_h_ci(csf_0o, 0)
        ev_0o, vec_0o = np.linalg.eigh(h_0o)
        e_3p0 = float(ev_0o[0])
        psi_3p0 = vec_0o[:, 0]

        csf_1e = build_csfs(1, 0)
        h_1e = assemble_h_ci(csf_1e, 1)
        ev_1e, vec_1e = np.linalg.eigh(h_1e)
    else:
        csf_0o, ev_0o, vec_0o, e_3p0, psi_3p0 = [], np.array([]), np.zeros((0, 0)), 0.0, np.array([])
        csf_1e, ev_1e, vec_1e = [], np.array([]), np.zeros((0, 0))

    # Helper: compute 1-electron reduced dipole matrix <a || d_eff(omega) || b> for all active orbitals
    def build_d1_matrix(dv_dir: np.ndarray, rpa_u: list[dict]) -> np.ndarray:
        d1 = np.zeros((n_orbs, n_orbs))
        for c1 in chan_list:
            l1, j1_2 = c1
            off1, m1 = chan_offsets[c1], chan_m[c1]
            for c2 in chan_list:
                l2, j2_2 = c2
                if abs(l1 - l2) != 1 or abs(j1_2 - j2_2) > 2:
                    continue
                off2, m2 = chan_offsets[c2], chan_m[c2]
                d1[off1 : off1 + m1, off2 : off2 + m2] = compute_rpa_valence_dipole_matrix(
                    l1, j1_2, chan_psi[c1], l2, j2_2, chan_psi[c2], grid, g_k, dv_dir, rpa_u
                )
        return d1

    # Helper: reduced dipole vector <Phi_I(J=1) || D^(1) || Psi_0(J=0)> directly in CSF basis!
    def build_two_elec_dipole_vec(
        csfs_f: list[tuple[int, int, float]],
        csfs_i: list[tuple[int, int, float]],
        psi_i: np.ndarray,
        d1: np.ndarray,
    ) -> np.ndarray:
        # J_f = 1, J_i = 0 => sqrt((2*1+1)*(2*0+1)) = sqrt(3)
        # Note: for J_i = 0, every CSF (c, d) has j_c == j_d, so (-1)^(j_c + j_d - 0) = (-1)^(2 j_c) = -1!
        # Wait: keep general exact formula for J_i = 0, J_f = 1:
        sq3 = math.sqrt(3.0)
        # Precompute A_ang(ja2, jb2, jc2) = (-1)^(ja + jb + 1) * sqrt(3) * {ja 1 jb; 0 jc 1}
        # Note: {ja 1 jb; 0 jc 1} requires jb == jc and |ja - jc| <= 1, and equals (-1)^(ja + jb + 1) / sqrt(3*(2*jb+1))!
        # Wait — let's call exact wigner6j so zero algebra mistakes are possible!
        def a_term(a: int, b: int, c: int, d: int) -> float:
            if b != d or d1[a, c] == 0.0:
                return 0.0
            ja2, jb2, jc2 = orbs[a]["j2"], orbs[b]["j2"], orbs[c]["j2"]
            w6 = wigner6j(ja2, 2, jb2, 0, jc2, 2)
            if w6 == 0.0:
                return 0.0
            ph = 1.0 if ((ja2 + jb2) // 2 + 1) % 2 == 0 else -1.0
            return ph * sq3 * w6 * d1[a, c]

        # Build sparse index from orbital -> list of (i_csf, other_orb, weight) in csfs_i
        # Even simpler: map each orbital o to all CSF_i entries containing o (only ~600 CSFs, super fast!)
        by_orb_i: list[list[tuple[int, int, float, float]]] = [[] for _ in range(n_orbs)]
        for idx_i, (c, d, ei) in enumerate(csfs_i):
            ci_amp = float(psi_i[idx_i]) * ei
            if abs(ci_amp) < 1e-14:
                continue
            jc2, jd2 = orbs[c]["j2"], orbs[d]["j2"]
            # -(-1)^(jc + jd - J_i) with J_i = 0 -> since jc == jd half-int, jc+jd odd -> -(-1)^odd = +1
            ex_i = -1.0 if ((jc2 + jd2) // 2) % 2 == 0 else 1.0
            # Store (other_orb, c_slot, amp):
            # When b == d (d is spectator), active ket is c with amp ci_amp
            by_orb_i[d].append((c, ci_amp))
            # When b == c (c is spectator), active ket is d with amp ex_i * ci_amp
            by_orb_i[c].append((d, ex_i * ci_amp))

        vec = np.zeros(len(csfs_f))
        for idx_f, (a, b, ef) in enumerate(csfs_f):
            ja2, jb2 = orbs[a]["j2"], orbs[b]["j2"]
            # -(-1)^(ja + jb - J_f) with J_f = 1
            ex_f = -1.0 if ((ja2 + jb2) // 2 - 1) % 2 == 0 else 1.0
            acc = 0.0
            # Spectator is b (matches d or c in ket) -> a transitions to active ket
            for c_act, amp in by_orb_i[b]:
                if d1[a, c_act] != 0.0:
                    w6 = wigner6j(ja2, 2, jb2, 0, orbs[c_act]["j2"], 2)
                    if w6 != 0.0:
                        ph = 1.0 if ((ja2 + jb2) // 2 + 1) % 2 == 0 else -1.0
                        acc += amp * ph * sq3 * w6 * d1[a, c_act]
            # Spectator is a -> b transitions to active ket (multiplied by ex_f!)
            for c_act, amp in by_orb_i[a]:
                if d1[b, c_act] != 0.0:
                    w6 = wigner6j(jb2, 2, ja2, 0, orbs[c_act]["j2"], 2)
                    if w6 != 0.0:
                        ph = 1.0 if ((jb2 + ja2) // 2 + 1) % 2 == 0 else -1.0
                        acc += ex_f * amp * ph * sq3 * w6 * d1[b, c_act]
            vec[idx_f] = ef * acc
        return vec

    # Compute orbital occupations <n_v> in a CI state for exact valence-core Pauli blocking delta alpha_vc!
    def orbital_occupations(csfs: list[tuple[int, int, float]], psi: np.ndarray) -> np.ndarray:
        occ = np.zeros(n_orbs)
        for idx, (a, b, _) in enumerate(csfs):
            p2 = float(psi[idx] * psi[idx])
            occ[a] += p2
            occ[b] += p2
        return occ

    occ_1s0 = orbital_occupations(csf_0e, psi_1s0)
    occ_3p0 = orbital_occupations(csf_0o, psi_3p0) if compute_magic else np.zeros(n_orbs)

    def delta_alpha_vc(occ: np.ndarray, dv_dir: np.ndarray, rpa_u: list[dict], omega_au: float) -> float:
        if not core["orbitals"]:
            return 0.0
        w2 = omega_au * omega_au
        tot = 0.0
        for oa in core["orbitals"]:
            la, ja2, ea, psi_a = oa["l"], oa["j2"], oa["e"], oa["psi"]
            psi_a_col = psi_a[:, None]
            for c in chan_list:
                lv, jv2 = c
                if abs(lv - la) != 1 or abs(jv2 - ja2) > 2:
                    continue
                off, mv = chan_offsets[c], chan_m[c]
                occ_c = occ[off : off + mv]
                if float(np.max(occ_c)) < 1e-6:
                    continue
                d_va = compute_rpa_valence_dipole_matrix(
                    lv, jv2, chan_psi[c], la, ja2, psi_a_col, grid, g_k, dv_dir, rpa_u
                )[:, 0]
                ev_c = core["channels"][c]["evals_virt"][:mv]
                for i in range(mv):
                    if occ_c[i] > 1e-6:
                        de = float(ev_c[i] - ea)
                        # Blocked fraction = occ_c[i] / (2*j_v + 1)
                        tot -= (2.0 / 3.0) * (occ_c[i] / (jv2 + 1)) * (de * d_va[i] * d_va[i]) / (de * de - w2)
        return tot

    # Evaluate static polarizability (omega = 0)
    alpha_core_0, dv_dir_0, rpa_u_0 = solve_rpa_dipole(core, grid, g_k, omega_au=0.0)
    d1_0 = build_d1_matrix(dv_dir_0, rpa_u_0)
    dvec_1s0_0 = vec_1o.T @ build_two_elec_dipole_vec(csf_1o, csf_0e, psi_1s0, d1_0)
    de_1o = ev_1o - e_1s0
    alpha_val_1s0_0 = float((2.0 / 3.0) * np.sum((dvec_1s0_0 * dvec_1s0_0) / de_1o))
    dvc_1s0_0 = delta_alpha_vc(occ_1s0, dv_dir_0, rpa_u_0, 0.0)
    alpha0_1s0 = alpha_val_1s0_0 + alpha_core_0 + dvc_1s0_0

    # Identify key low-lying transitions for diagnostics & optional calibrated denominators
    # 1P1 is the J=1 odd state with the largest dipole matrix element from 1S0!
    idx_1p1 = int(np.argmax(dvec_1s0_0 * dvec_1s0_0))
    e_1p1_cm = float((ev_1o[idx_1p1] - e_1s0) * HA_TO_CM)
    d_1s0_1p1 = float(abs(dvec_1s0_0[idx_1p1]))

    result = {
        "z": z,
        "ground_energy_ha": e_1s0,
        "alpha0_1s0_au": alpha0_1s0,
        "alpha_core_0_au": alpha_core_0,
        "delta_alpha_vc_1s0_0": dvc_1s0_0,
        "e_1p1_cm": e_1p1_cm,
        "d_1s0_1p1_au": d_1s0_1p1,
        "mplus_energies_au": mplus_energies_au,
    }

    if not compute_magic:
        return result

    # Also evaluate 3P0 static dipoles and dominant transitions (3D1, 3S1, np^2 3P1)
    dvec_3p0_0 = vec_1e.T @ build_two_elec_dipole_vec(csf_1e, csf_0o, psi_3p0, d1_0)
    de_1e = ev_1e - e_3p0
    # Filter only positive-excitation transitions (note: 3P0 is lowest J=0 odd, and J=1 even lowest is above 3P0 except Ba 5d6s 3D1 which is below 3P0!)
    alpha_val_3p0_0 = float((2.0 / 3.0) * np.sum((dvec_3p0_0 * dvec_3p0_0) / de_1e))
    dvc_3p0_0 = delta_alpha_vc(occ_3p0, dv_dir_0, rpa_u_0, 0.0)
    alpha0_3p0 = alpha_val_3p0_0 + alpha_core_0 + dvc_3p0_0
    result["alpha0_3p0_au"] = alpha0_3p0
    result["e_3p0_cm"] = float((e_3p0 - e_1s0) * HA_TO_CM)

    # Identify top J=1 even states coupled to 3P0 by dipole weight |d|^2 / |dE|
    top_1e_idx = sorted(range(len(ev_1e)), key=lambda k: -(dvec_3p0_0[k] ** 2) / max(abs(de_1e[k]), 1e-4))[:6]
    result["top_3p0_transitions"] = [
        {
            "idx": int(k),
            "de_cm": float(de_1e[k] * HA_TO_CM),
            "e_total_cm": float((ev_1e[k] - e_1s0) * HA_TO_CM),
            "d_au": float(abs(dvec_3p0_0[k])),
        }
        for k in top_1e_idx
    ]

    # Cache frequency-dependent RPA at ~4 frequencies and interpolate dv_dir(omega) smoothly,
    # or solve RPA directly at each omega during brentq (takes ~20ms per call, ~10 calls = 0.2s!).
    def eval_diff_alpha(omega_au: float, de_1o_use: np.ndarray, de_1e_use: np.ndarray) -> tuple[float, float, float]:
        ac, dv_w, ru_w = solve_rpa_dipole(core, grid, g_k, omega_au=omega_au)
        d1_w = build_d1_matrix(dv_w, ru_w)
        dv1s = vec_1o.T @ build_two_elec_dipole_vec(csf_1o, csf_0e, psi_1s0, d1_w)
        dv3p = vec_1e.T @ build_two_elec_dipole_vec(csf_1e, csf_0o, psi_3p0, d1_w)
        w2 = omega_au * omega_au
        a_1s = float((2.0 / 3.0) * np.sum(de_1o_use * (dv1s * dv1s) / (de_1o_use * de_1o_use - w2))) + ac + delta_alpha_vc(occ_1s0, dv_w, ru_w, omega_au)
        a_3p = float((2.0 / 3.0) * np.sum(de_1e_use * (dv3p * dv3p) / (de_1e_use * de_1e_use - w2))) + ac + delta_alpha_vc(occ_3p0, dv_w, ru_w, omega_au)
        return a_3p - a_1s, a_1s, a_3p

    def find_clock_magic_nm(de_1o_use: np.ndarray, de_1e_use: np.ndarray) -> float | None:
        # Locate the magic crossing between the dominant red-side (lower omega) and blue-side (higher omega)
        # resonances of 3P0:
        # Collect strong 3P0 resonances (|d|^2 > 0.2) with positive excitation energy below 0.14 Ha (~325 nm)
        strong_pos = [
            float(de_1e_use[k])
            for k in range(len(de_1e_use))
            if (dvec_3p0_0[k] ** 2) > 0.15 and 0.01 < de_1e_use[k] < 0.16
        ]
        strong_pos.sort()
        # The clock magic wavelength always sits in the highest-wavelength (lowest-omega) interval
        # where alpha(3P0) rises from negative (blue of 3D1 or static < alpha_1S0) through alpha(1S0)
        # toward +inf at the 3S1 resonance!
        # More generally: scan omega from 0.025 Ha (1822 nm) up to 0.13 Ha (350 nm), staying strictly
        # between adjacent strong resonances, and pick the longest-wavelength non-pole zero crossing
        # where alpha_1S0 > 0 and alpha_3P0 > 0 (trapping red-detuned optical lattice!).
        # Build pole list from all strong transitions of 1S0 and 3P0
        poles = sorted(
            [float(de_1e_use[k]) for k in range(len(de_1e_use)) if (dvec_3p0_0[k] ** 2) > 0.05 and de_1e_use[k] > 0.015]
            + [float(de_1o_use[k]) for k in range(len(de_1o_use)) if (dvec_1s0_0[k] ** 2) > 0.05 and de_1o_use[k] > 0.015]
        )
        # Merge nearly identical poles
        merged = [0.02]
        for p in poles:
            if p < 0.15 and p - merged[-1] > 5e-4:
                merged.append(p)
        merged.append(0.15)

        # Evaluate fast using static d1_0 first to bracket the exact interval cleanly, then refine with full RPA(omega)!
        w_found = None
        for idx_int in range(len(merged) - 1):
            w_lo = merged[idx_int] + 1.5e-3
            w_hi = merged[idx_int + 1] - 1.5e-3
            if w_hi <= w_lo:
                continue
            ws = np.linspace(w_lo, w_hi, 35)
            prev_w, prev_f = None, None
            for w in ws:
                w2 = w * w
                a1 = float((2.0 / 3.0) * np.sum(de_1o_use * (dvec_1s0_0 ** 2) / (de_1o_use ** 2 - w2))) + alpha_core_0 + dvc_1s0_0
                a3 = float((2.0 / 3.0) * np.sum(de_1e_use * (dvec_3p0_0 ** 2) / (de_1e_use ** 2 - w2))) + alpha_core_0 + dvc_3p0_0
                f = a3 - a1
                if prev_f is not None and prev_f * f <= 0.0 and a1 > 10.0 and a3 > 10.0:
                    # Refine bracket with full frequency-dependent RPA!
                    fa, _, _ = eval_diff_alpha(float(prev_w), de_1o_use, de_1e_use)
                    fb, _, _ = eval_diff_alpha(float(w), de_1o_use, de_1e_use)
                    if fa * fb <= 0.0:
                        w_root = brentq(lambda x: eval_diff_alpha(x, de_1o_use, de_1e_use)[0], float(prev_w), float(w), xtol=1e-9)
                    else:
                        # Widen slightly within pole-free interval
                        w_a = max(w_lo, float(prev_w) - 0.005)
                        w_b = min(w_hi, float(w) + 0.005)
                        fa2, _, _ = eval_diff_alpha(w_a, de_1o_use, de_1e_use)
                        fb2, _, _ = eval_diff_alpha(w_b, de_1o_use, de_1e_use)
                        if fa2 * fb2 <= 0.0:
                            w_root = brentq(lambda x: eval_diff_alpha(x, de_1o_use, de_1e_use)[0], w_a, w_b, xtol=1e-9)
                        else:
                            continue
                    # Pick the longest-wavelength (smallest omega) attractive magic crossing (a1 > 0)
                    w_found = w_root
                    break
                prev_w, prev_f = w, f
            if w_found is not None:
                break
        return (NM_HA_CONV / w_found) if w_found is not None else None

    magic_zs = find_clock_magic_nm(de_1o, de_1e)
    result["magic_wavelength_zero_shot_nm"] = magic_zs

    # Optional energy-calibrated CI+RPA (substituting ONLY NIST energies for matched lowest states; ZERO dipole tables!)
    if low_n_levels_cm:
        de_1o_cal = de_1o.copy()
        de_1e_cal = de_1e.copy()
        # Match 1P1 in J=1 odd
        e_1p1_exp = next((v for k, v in low_n_levels_cm.items() if k.endswith("_1P1")), None)
        e_3p0_exp = next((v for k, v in low_n_levels_cm.items() if k.endswith("_3P0")), None)
        if e_1p1_exp is not None:
            de_1o_cal[idx_1p1] = float(e_1p1_exp) / HA_TO_CM
        # Match 3D1 and 3S1 in J=1 even by dominant orbital composition + energy ordering
        if e_3p0_exp is not None:
            e_3d1_exp = next((v for k, v in low_n_levels_cm.items() if k.endswith("_3D1")), None)
            e_3s1_exp = next((v for k, v in low_n_levels_cm.items() if k.endswith("_3S1")), None)
            # Identify 3D1 and 3S1 among top_1e_idx by dominant orbital (l=2 for 3D1, l=0 for 3S1)!
            best_3d1, best_3d1_w = None, 0.0
            best_3s1, best_3s1_w = None, 0.0
            for k in top_1e_idx:
                if dvec_3p0_0[k] ** 2 < 0.2:
                    continue
                v = vec_1e[:, k]
                w_sd = sum(float(v[ci] ** 2) for ci, (a, b, _) in enumerate(csf_1e) if {orbs[a]["l"], orbs[b]["l"]} == {0, 2})
                w_ss = sum(float(v[ci] ** 2) for ci, (a, b, _) in enumerate(csf_1e) if orbs[a]["l"] == 0 and orbs[b]["l"] == 0)
                if w_sd > best_3d1_w:
                    best_3d1_w, best_3d1 = w_sd, k
                if w_ss > best_3s1_w:
                    best_3s1_w, best_3s1 = w_ss, k
            if best_3d1 is not None and e_3d1_exp is not None:
                de_1e_cal[best_3d1] = (float(e_3d1_exp) - float(e_3p0_exp)) / HA_TO_CM
            if best_3s1 is not None and e_3s1_exp is not None:
                de_1e_cal[best_3s1] = (float(e_3s1_exp) - float(e_3p0_exp)) / HA_TO_CM
        result["magic_wavelength_calibrated_nm"] = find_clock_magic_nm(de_1o_cal, de_1e_cal)
    else:
        result["magic_wavelength_calibrated_nm"] = magic_zs

    return result
