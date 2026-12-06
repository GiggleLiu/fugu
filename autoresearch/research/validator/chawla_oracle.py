#!/usr/bin/env python3
"""
General high-precision radial oracle for dynamic blind high-n Rydberg benchmarks.

Solves the exact regular bound eigenstates and radial E1/E2 matrix elements of arbitrary
smooth Rydberg potentials
    V(r) = -(Z_net + Z_c * exp(-a1 * r)) / r - alpha_d / (2 * (r^2 + r_c^2)^2)
from n = 1 up to n = 160+ by matching an exact spectral FE-DVR inner cavity [0, r_m]
C^1-smoothly onto a 6th-order symmetric Chawla-Numerov outer integrator on [r_m, r_max]
with WKB Airy-tail cutoff and 6th-order Boole quadrature.

Zero closed-form analytical hydrogen shortcuts are used anywhere.
"""

from __future__ import annotations

import math
import numpy as np
from scipy.linalg import solve
from scipy.optimize import brentq


def rydberg_r_max(nu: float, z_net: float) -> float:
    """WKB Airy-tail outer cutoff ensuring exponential tail < 1e-16 for any nu up to 200+."""
    return max((2.0 * nu * nu + 24.0 * (nu ** (4.0 / 3.0)) + 45.0 * nu) / z_net, 80.0 / z_net)


def v_smooth(r: np.ndarray | float, z_net: float, z_c: float, a1: float, alpha_d: float, r_c: float):
    v = -z_net / r
    if z_c != 0.0:
        v = v - z_c * np.exp(-a1 * r) / r
    if alpha_d != 0.0:
        rc2 = r_c * r_c
        v = v - 0.5 * alpha_d / ((r * r + rc2) * (r * r + rc2))
    return v


def _g_vec(
    x: np.ndarray,
    l: int,
    e_au: float,
    z_net: float,
    z_c: float,
    a1: float,
    alpha_d: float,
    r_c: float,
) -> np.ndarray:
    """Stretched-coordinate x = sqrt(r) ODE coefficient g(x) in y''(x) = g(x) y(x)."""
    r = x * x
    v = v_smooth(r, z_net, z_c, a1, alpha_d, r_c)
    return (4.0 * l * (l + 1) + 0.75) / r + 8.0 * r * (v - e_au)


def _gll_nodes_weights_D(p: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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


class InnerCavityFEDVR:
    """Graded FE-DVR cavity on [0, r_m] with exact Dirichlet boundary coupling at r_m."""

    def __init__(self, r_m: float = 28.0, n_core: int = 16, n_mid: int = 10, order: int = 11):
        self.r_m = float(r_m)
        self.order = int(order)
        core = np.concatenate([[0.0], np.geomspace(0.01, min(6.0, 0.3 * r_m), n_core)])
        outer = np.linspace(core[-1], r_m, n_mid + 1)[1:]
        edges = np.concatenate([core, outer])
        x_ref, w_ref, D_ref = _gll_nodes_weights_D(order)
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

        # Interior nodes: indices 1 .. n_tot - 2; right boundary node: index n_tot - 1 (r = r_m)
        self.r_in = r_full[1:-1]
        self.w_in = w_full[1:-1]
        self.w_right = float(w_full[-1])
        inv_sw_in = 1.0 / np.sqrt(self.w_in)
        self.T_in = (T_full[1:-1, 1:-1] * inv_sw_in[:, None]) * inv_sw_in[None, :]
        # Coupling column from right boundary u(r_m) (raw value, NOT sqrt(w) scaled)
        self.t_col_raw = T_full[1:-1, -1] * inv_sw_in
        # Last element spectral derivative coefficients at r_m
        self.last_jac = 0.5 * (edges[-1] - edges[-2])
        self.D_last_row = D_ref[-1, :] / self.last_jac
        self.last_elem_start = (n_elem - 1) * (order - 1) - 1  # offset into interior vector
        self.n_in = len(self.r_in)

    def build_H_in(self, l: int, z_net: float, z_c: float, a1: float, alpha_d: float, r_c: float) -> np.ndarray:
        v = v_smooth(self.r_in, z_net, z_c, a1, alpha_d, r_c) + 0.5 * l * (l + 1) / (self.r_in ** 2)
        H = self.T_in.copy()
        H[np.arange(self.n_in), np.arange(self.n_in)] += v
        return H

    def solve_driven(self, H_in: np.ndarray, e_au: float, u_rm: float = 1.0) -> tuple[np.ndarray, float]:
        """Solve (H_in - e_au I) c_in = -t_col_raw * u_rm; return (c_in, u'_in(r_m^-))."""
        A = H_in.copy()
        A[np.arange(self.n_in), np.arange(self.n_in)] -= e_au
        rhs = -self.t_col_raw * u_rm
        # Jacobi preconditioning for tight conditioning near r = 0
        ds = np.sqrt(np.maximum(np.abs(np.diag(A)), 1.0))
        inv = 1.0 / ds
        As = (A * inv[:, None]) * inv[None, :]
        cs = solve(As, rhs * inv, assume_a="sym")
        c_in = cs * inv
        # Reconstruct raw nodal values on last element to evaluate spectral derivative at r_m
        s0 = self.last_elem_start
        p = self.order
        u_last = c_in[s0 : s0 + p - 1] / np.sqrt(self.w_in[s0 : s0 + p - 1])
        du_rm = float(np.dot(self.D_last_row[:-1], u_last) + self.D_last_row[-1] * u_rm)
        return c_in, du_rm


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


def integrate_outer_chawla_o6(
    nu: float,
    l: int,
    z_net: float,
    z_c: float,
    a1: float,
    alpha_d: float,
    r_c: float,
    r_m: float,
    h_base: float = 0.012,
    r_max_override: float | None = None,
) -> tuple[np.ndarray, np.ndarray, float, float, float]:
    """Integrate y''(x) = g(x) y(x) inward from r_max down to x_m = sqrt(r_m) via Chawla-O6.

    Returns (x, y, h, u_rm, du_rm) where u(r) = sqrt(x) y(x) and u'_out(r_m^+) is evaluated
    to O(h^6) via a 7-point forward finite-difference stencil at x_m.
    """
    B1 = 1.0 / 60.0
    BH = 4.0 / 15.0
    B0 = 13.0 / 30.0
    FD1 = -19.0 / 384.0
    FD0 = -17.0 / 192.0
    FDM = 5.0 / 384.0

    e_au = -0.5 * (z_net * z_net) / (nu * nu)
    r_max = r_max_override if r_max_override is not None else rydberg_r_max(nu, z_net)
    x_min = math.sqrt(r_m)
    h = h_base / math.sqrt(z_net)
    n_raw = int(math.ceil((math.sqrt(r_max) - x_min) / h))
    n_steps = max(400, ((n_raw + 3) // 4) * 4)
    x = x_min + h * np.arange(n_steps + 1, dtype=np.float64)
    g = _g_vec(x, l, e_au, z_net, z_c, a1, alpha_d, r_c)
    gh = _g_vec(x[:-1] + 0.5 * h, l, e_au, z_net, z_c, a1, alpha_d, r_c)

    h2 = h * h
    y = [0.0] * (n_steps + 1)
    y[n_steps] = 0.0
    y[n_steps - 1] = 1.0e-100
    gl = g.tolist()
    ghl = gh.tolist()

    for i in range(n_steps - 1, 0, -1):
        gp = gl[i + 1]
        g0 = gl[i]
        gm = gl[i - 1]
        ghp = ghl[i]
        ghm = ghl[i - 1]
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

    y_arr = np.asarray(y, dtype=np.float64)
    # 7-point O(h^6) forward difference for dy/dx at x[0] = x_m
    dy_dx = (
        -147.0 * y_arr[0]
        + 360.0 * y_arr[1]
        - 450.0 * y_arr[2]
        + 400.0 * y_arr[3]
        - 225.0 * y_arr[4]
        + 72.0 * y_arr[5]
        - 10.0 * y_arr[6]
    ) / (60.0 * h)
    xm = float(x[0])
    ym = float(y_arr[0])
    u_rm = math.sqrt(xm) * ym
    # du/dr = (1/(2x)) * d/dx(x^{1/2} y) = (y/(4 x^{3/2}) + dy/dx / (2 x^{1/2}))
    du_rm = ym / (4.0 * xm * math.sqrt(xm)) + dy_dx / (2.0 * math.sqrt(xm))
    return x, y_arr, h, u_rm, du_rm


def solve_regular_rydberg_state(
    n_target: int,
    l: int,
    z_net: float,
    z_c: float,
    a1: float,
    alpha_d: float,
    r_c: float,
    h_base: float = 0.012,
    r_m: float | None = None,
    r_max_override: float | None = None,
    cavity: InnerCavityFEDVR | None = None,
    nu_star: float | None = None,
    nu_hint: float | None = None,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, float, InnerCavityFEDVR]:
    """Find the exact regular eigenstate (nu, c_in, x_out, y_out, h, cavity) for smooth V(r).

    Uses exact C^1 matching between spectral FE-DVR on [0, r_m] and Chawla-O6 on [r_m, r_max].
    """
    if r_m is None:
        r_m = max(28.0, float((l + 1) * (l + 2) + 8)) / z_net
    if cavity is None:
        cavity = InnerCavityFEDVR(r_m=r_m, n_core=18, n_mid=12, order=11)
    H_in = cavity.build_H_in(l, z_net, z_c, a1, alpha_d, r_c)

    def phase_mismatch_fine(nu_val: float) -> float:
        e_au = -0.5 * (z_net * z_net) / (nu_val * nu_val)
        _, _, _, u_out, du_out = integrate_outer_chawla_o6(
            nu_val, l, z_net, z_c, a1, alpha_d, r_c, r_m, h_base=h_base,
            r_max_override=r_max_override,
        )
        _, du_in_unit = cavity.solve_driven(H_in, e_au, u_rm=1.0)
        du_in = du_in_unit * u_out
        return math.atan2(u_out * (du_in - du_out), u_out * u_out + du_in * du_out)

    if nu_hint is not None:
        lo, hi = nu_hint - 2.0e-4, nu_hint + 2.0e-4
        if phase_mismatch_fine(lo) * phase_mismatch_fine(hi) > 0.0:
            lo, hi = nu_hint - 2.0e-2, nu_hint + 2.0e-2
        nu_star = float(brentq(phase_mismatch_fine, lo, hi, xtol=1e-13, rtol=1e-14))
    else:
        def phase_mismatch(nu_val: float) -> float:
            e_au = -0.5 * (z_net * z_net) / (nu_val * nu_val)
            _, _, _, u_out, du_out = integrate_outer_chawla_o6(
                nu_val, l, z_net, z_c, a1, alpha_d, r_c, r_m, h_base=max(h_base, 0.024),
                r_max_override=r_max_override,
            )
            _, du_in_unit = cavity.solve_driven(H_in, e_au, u_rm=1.0)
            du_in = du_in_unit * u_out
            return math.atan2(u_out * (du_in - du_out), u_out * u_out + du_in * du_out)

        nus = np.linspace(n_target - 0.49, n_target + 0.49, 25)
        vals = [phase_mismatch(float(nv)) for nv in nus]
        bracket = None
        best_dist = 1e9
        for k in range(len(nus) - 1):
            v0, v1 = vals[k], vals[k + 1]
            if v0 * v1 <= 0.0 and abs(v1 - v0) < 2.0:
                mid = 0.5 * (nus[k] + nus[k + 1])
                if abs(mid - n_target) < best_dist:
                    best_dist = abs(mid - n_target)
                    bracket = (float(nus[k]), float(nus[k + 1]))
        if bracket is None:
            nus2 = np.linspace(n_target - 0.99, n_target + 0.01, 25)
            vals2 = [phase_mismatch(float(nv)) for nv in nus2]
            for k in range(len(nus2) - 1):
                v0, v1 = vals2[k], vals2[k + 1]
                if v0 * v1 <= 0.0 and abs(v1 - v0) < 2.0:
                    bracket = (float(nus2[k]), float(nus2[k + 1]))
                    break
        if bracket is None:
            raise RuntimeError(f"Failed to bracket regular eigenstate near nu={n_target}, l={l}")
        d_step = 0.025
        lo = max(bracket[0] - d_step, n_target - 0.495)
        hi = min(bracket[1] + d_step, n_target + 0.495)
        nu_star = float(brentq(phase_mismatch_fine, lo, hi, xtol=1e-13, rtol=1e-14))
    e_star = -0.5 * (z_net * z_net) / (nu_star * nu_star)
    x_out, y_out, h, u_out, _ = integrate_outer_chawla_o6(
        nu_star, l, z_net, z_c, a1, alpha_d, r_c, r_m, h_base=h_base,
        r_max_override=r_max_override,
    )
    c_in, _ = cavity.solve_driven(H_in, e_star, u_rm=u_out)

    # Total exact norm: inner FE-DVR + right boundary weight + outer Boole [r_m, r_max]
    w_out = _boole_weights(len(x_out) - 1, h)
    norm_in = float(np.dot(c_in, c_in) + cavity.w_right * (u_out * u_out))
    norm_out = float(np.dot(w_out, 2.0 * (x_out * x_out) * (y_out * y_out)))
    inv_norm = 1.0 / math.sqrt(norm_in + norm_out)
    c_in *= inv_norm
    y_out *= inv_norm
    return nu_star, c_in, x_out, y_out, h, cavity


def regular_rydberg_rk(
    nu_approx1: int,
    l1: int,
    nu_approx2: int,
    l2: int,
    k_pow: int,
    z_net: float,
    z_c: float,
    a1: float,
    alpha_d: float,
    r_c: float,
    h_base: float = 0.012,
    nu_hints: tuple[float | None, float | None] = (None, None),
) -> tuple[float, float, float]:
    """Compute exact (nu1, nu2, |<1|r^k|2>|) for regular eigenstates of smooth V(r)."""
    r_m = max(28.0, float((max(l1, l2) + 1) * (max(l1, l2) + 2) + 8)) / z_net
    r_max = max(rydberg_r_max(nu_approx1 + 1.0, z_net), rydberg_r_max(nu_approx2 + 1.0, z_net))
    cav = InnerCavityFEDVR(r_m=r_m, n_core=18, n_mid=12, order=11)
    nu1, c1, x1, y1, h, _ = solve_regular_rydberg_state(
        nu_approx1, l1, z_net, z_c, a1, alpha_d, r_c, h_base=h_base, r_m=r_m,
        r_max_override=r_max, cavity=cav, nu_hint=nu_hints[0],
    )
    nu2, c2, x2, y2, _, _ = solve_regular_rydberg_state(
        nu_approx2, l2, z_net, z_c, a1, alpha_d, r_c, h_base=h_base, r_m=r_m,
        r_max_override=r_max, cavity=cav, nu_hint=nu_hints[1],
    )
    # Exact inner FE-DVR integral + boundary node + outer Boole integral
    u1_rm = math.sqrt(float(x1[0])) * float(y1[0])
    u2_rm = math.sqrt(float(x2[0])) * float(y2[0])
    inner_val = float(
        np.dot(c1 * (cav.r_in ** k_pow), c2) + cav.w_right * (r_m ** k_pow) * u1_rm * u2_rm
    )
    w_out = _boole_weights(len(x1) - 1, h)
    outer_val = float(np.dot(w_out, 2.0 * (x1 ** (2 * k_pow + 2)) * y1 * y2))
    return nu1, nu2, abs(inner_val + outer_val)


def verified_regular_rydberg_rk(
    nu_approx1: int,
    l1: int,
    nu_approx2: int,
    l2: int,
    k_pow: int,
    z_net: float,
    z_c: float,
    a1: float,
    alpha_d: float,
    r_c: float,
) -> tuple[float, float, float, float]:
    """Two-grid step-halved regular high-n Rydberg oracle returning (nu1, nu2, val, grid_rel)."""
    nu1_c, nu2_c, v_c = regular_rydberg_rk(
        nu_approx1, l1, nu_approx2, l2, k_pow, z_net, z_c, a1, alpha_d, r_c, h_base=0.010
    )
    nu1_f, nu2_f, v_f = regular_rydberg_rk(
        nu_approx1, l1, nu_approx2, l2, k_pow, z_net, z_c, a1, alpha_d, r_c, h_base=0.005,
        nu_hints=(nu1_c, nu2_c),
    )
    rel = max(
        abs(v_f - v_c) / max(abs(v_f), 1.0e-15),
        abs(nu1_f - nu1_c) / max(abs(nu1_f), 1.0),
        abs(nu2_f - nu2_c) / max(abs(nu2_f), 1.0),
    )
    return nu1_f, nu2_f, v_f, rel


if __name__ == "__main__":
    import time
    t0 = time.perf_counter()
    nu1, nu2, v1, e1 = verified_regular_rydberg_rk(150, 2, 120, 3, 1, 1.0, 0.0, 2.0, 0.0, 1.5)
    nu1b, nu2b, v2, e2 = verified_regular_rydberg_rk(149, 2, 120, 3, 1, 1.0, 18.0, 3.1, 9.076, 1.65)
    nu1c, nu2c, v3, e3 = verified_regular_rydberg_rk(150, 2, 120, 3, 1, 1.0, 1.0e-5, 2.0, 1.0e-6, 1.5)
    dt = time.perf_counter() - t0
    print(f"Pure 150D->120F:      nu=({nu1:.10f}, {nu2:.10f}), val={v1:.15f}, grid_rel={e1:.3e}, vs_exact={abs(v1-22.782406939009984)/22.782406939009984:.3e}")
    print(f"Core+Pol 149D->120F:  nu=({nu1b:.10f}, {nu2b:.10f}), val={v2:.15f}, grid_rel={e2:.3e}")
    print(f"Continuity eps twin:  nu=({nu1c:.10f}, {nu2c:.10f}), val={v3:.15f}, grid_rel={e3:.3e}, diff_pure={abs(v3-v1)/v1:.3e}")
    print(f"Total elapsed: {dt:.3f}s")
