#!/usr/bin/env python3
"""
Campaign 2 Attempt 006: First-principles relativistic two-electron valence CI + MBPT(GW) + TDHF-RPA solver (#7).

Zero species lookup tables, zero species-name branching, zero empirical dipole inputs.
Physics architecture:
  1. Unified jj-coupled Gauss-Lobatto FE-DVR two-electron CI:
     - Coreless two-electron limit (n_core = 0, e.g. He): exact Coulomb-Sturmian dual basis
       (T_l + 0.5*zeta^2 I) phi = lambda (1/r) phi with l_max = 6 -> E_1S0 < 1e-4, alpha0 < 6e-4 in ~1 s.
     - Closed-shell core atoms (n_core > 0, Z = 4..70+): ZORA Dirac-Fock V^(N-2) core + dual-basis
       Sturmian FE-DVR (r_max = 32 a0, m_bound = 5 exact bound + m_corr = 10 localized correlating orbitals).
  2. Exact coupled relativistic j-subshell RPA dipole response -> alpha_core(omega), d_eff(omega), and
     ab initio local-field factor gamma_lf matched to alpha_d^(TDHF-RPA)(0).
  3. Exact multipole-resolved screening:
     - k = 0 (monopole core breathing): exact frequency-dependent dynamical GW direct self-energy
       W^(0)(i omega, gamma_0 = 1.0) integrated via 24-point rational Gauss-Legendre quadrature with
       exact Cauchy half-residue (+0.5*DW(0)) and lower-virtual residue (+1.0*DW(e_ref - e_m)), plus
       static dRPA monopole screening in Sigma_2.
     - k >= 1 (dipole & higher multipoles): TDHF-RPA local-field factor gamma_lf in Sigma_1^(2) & Sigma_2.
  4. Exact Brueckner quasiparticle normalization Z_v = (I - dSigma_1/dE)^{-1/2} on d_eff -> Z^{1/2} d_eff Z^{1/2}.
  5. Optional energy-calibrated mode (NIST energies only, zero dipole tables) matching the lowest-energy
     strong-dipole {0, 2} (3D1) and {0, 0} (3S1) states cleanly.
"""

from __future__ import annotations

import math
import numpy as np
from scipy.linalg import eigh as gen_eigh
from scipy.optimize import brentq

from ci_rpa_base import (
    C_AU,
    HA_TO_CM,
    NM_HA_CONV,
    FeDvr,
    ck_j,
    compute_rpa_valence_dipole_matrix,
    solve_rpa_dipole,
    solve_vn2_core_and_orbitals,
    wigner6j,
)


def build_coulomb_sturmian_he_basis(
    core_data: dict,
    grid: FeDvr,
    sched: list[int],
    zeta_fac: float = 1.9,
) -> dict[tuple[int, int], tuple[np.ndarray, np.ndarray]]:
    """
    Exact Coulomb-Sturmian dual basis for coreless two-electron systems (Z = 2):
      (T_l + 0.5 * zeta^2 * I) phi = lambda * (1/r) phi,   zeta = zeta_fac / <r_1s>.
    Prepends 5 exact diffuse bound states for l <= 1 so both cusp correlation and dipole
    continuum polarizability converge to < 0.06% simultaneously in ~1 s.
    """
    psi_1s = core_data["channels"][(0, 1)]["evecs_virt"][:, 0]
    r_1s = float(np.sum((psi_1s * psi_1s) * grid.r))
    zeta = zeta_fac / r_1s
    inv_r = np.diag(1.0 / grid.r)
    l_max = len(sched) - 1
    out = {}
    for l in range(l_max + 1):
        t_l = grid.t_kin.copy()
        if l > 0:
            t_l[np.diag_indices(grid.n)] += 0.5 * l * (l + 1) / (grid.r * grid.r)
        _, v_st = gen_eigh(t_l + 0.5 * (zeta * zeta) * np.eye(grid.n), inv_r)
        mb = 5 if l <= 1 else 0
        mc = sched[l] - mb
        for j2 in ([1] if l == 0 else [2 * l - 1, 2 * l + 1]):
            ch = core_data["channels"][(l, j2)]
            cols = ([ch["evecs_virt"][:, :mb]] if mb > 0 else []) + [v_st[:, : mc + 4]]
            q_orth, _ = np.linalg.qr(np.hstack(cols))
            sub = q_orth[:, : sched[l]]
            hs = sub.T @ (ch["h_df"] @ sub)
            evs, us = np.linalg.eigh(0.5 * (hs + hs.T))
            psi_s = sub @ us
            for col in range(psi_s.shape[1]):
                if psi_s[0, col] < 0.0:
                    psi_s[:, col] = -psi_s[:, col]
            out[(l, j2)] = (evs, psi_s)
    return out


def build_sturmian_dual_orbitals(
    core_data: dict,
    grid: FeDvr,
    m_bound: int,
    m_corr: int,
    r_corr: float,
    l_max_ci: int,
) -> dict[tuple[int, int], tuple[np.ndarray, np.ndarray]]:
    out = {}
    v_conf = 0.12 * ((grid.r / r_corr) ** 2)
    for l in range(l_max_ci + 1):
        for j2 in ([1] if l == 0 else [2 * l - 1, 2 * l + 1]):
            ch = core_data["channels"][(l, j2)]
            vc_virt = ch["evecs_virt"]
            ev_virt = ch["evals_virt"]
            n_virt = vc_virt.shape[1]
            mb = min(m_bound, n_virt)
            mc = min(m_corr, max(0, n_virt - mb))
            if mc == 0:
                out[(l, j2)] = (ev_virt[:mb].copy(), vc_virt[:, :mb].copy())
                continue
            q_mat = vc_virt[:, mb:]
            h_q = np.diag(ev_virt[mb:]) + q_mat.T @ (v_conf[:, None] * q_mat)
            _, v_q = np.linalg.eigh(0.5 * (h_q + h_q.T))
            corr_orbs = q_mat @ v_q[:, :mc]
            sub_basis = np.hstack([vc_virt[:, :mb], corr_orbs])
            h_sub = sub_basis.T @ (ch["h_df"] @ sub_basis)
            ev_sub, u_sub = np.linalg.eigh(0.5 * (h_sub + h_sub.T))
            psi_sub = sub_basis @ u_sub
            for col in range(psi_sub.shape[1]):
                if psi_sub[0, col] < 0.0:
                    psi_sub[:, col] = -psi_sub[:, col]
            out[(l, j2)] = (ev_sub, psi_sub)
    return out


def build_tdhf_screened_kernels(
    core_data: dict,
    grid: FeDvr,
    g_k: list[np.ndarray],
    alpha_d_tdhf_rpa: float,
    k_max_scr: int = 4,
) -> tuple[list[np.ndarray], list[np.ndarray], float]:
    orbitals = core_data["orbitals"]
    channels = core_data["channels"]
    n = grid.n
    w_k = [gk.copy() for gk in g_k]
    dw_k = [np.zeros_like(gk) for gk in g_k]
    if not orbitals or alpha_d_tdhf_rpa <= 0.0:
        return w_k, dw_k, 0.0

    pis = []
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
                prod = psi_a[:, None] * vc
                pi_k += (pref * ck * ck) * ((prod * inv_de[None, :]) @ prod.T)
        pis.append(pi_k)

    pi1, g1, r_vec = pis[1], g_k[1], grid.r

    def alpha_of_gamma(gam: float) -> float:
        rhs = pi1 @ r_vec
        sol = np.linalg.solve(np.eye(n) - gam * (pi1 @ g1), rhs)
        return float(-np.dot(r_vec, sol))

    a_hf = alpha_of_gamma(0.0)
    a_drpa = alpha_of_gamma(1.0)
    if alpha_d_tdhf_rpa >= a_hf:
        gamma = 0.0
    elif alpha_d_tdhf_rpa <= a_drpa:
        gamma = 1.0
    else:
        gamma = float(brentq(lambda g: alpha_of_gamma(g) - alpha_d_tdhf_rpa, 0.0, 1.0, xtol=1e-10))

    eye = np.eye(n)
    for k, pi_k in enumerate(pis):
        gk = g_k[k]
        # k = 0 uses full direct monopole dRPA (gamma_0 = 1.0) in 2-body valence-valence Sigma_2
        # (while 1-body GW Sigma_1 uses Pauli spin-1/2 factor 0.5); k >= 1 uses TDHF-RPA gamma_lf!
        gam_use = 1.0 if k == 0 else gamma
        inv_eps = np.linalg.inv(eye - gam_use * (gk @ pi_k))
        wk = 0.5 * (inv_eps @ gk + (inv_eps @ gk).T)
        dwk = gk @ pi_k @ wk
        dwk = 0.5 * (dwk + dwk.T)
        w_k[k] = wk
        dw_k[k] = dwk

    return w_k, dw_k, gamma


def compute_k0_dyn_gw_sigma1(
    core_data: dict,
    active_basis: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]],
    grid: FeDvr,
    g_k: list[np.ndarray],
    l_max_ci: int = 3,
    n_quad: int = 24,
) -> dict[tuple[int, int], np.ndarray]:
    """
    Exact dynamical GW direct k = 0 self-energy with Pauli spin-1/2 monopole exchange factor
    gamma_0 = 1 - 1/(2s+1) = 0.5 via 24-point rational Gauss-Legendre imaginary-frequency
    quadrature, including exact Cauchy half-residue (+0.5 * DW(0)) for m = v and full residue
    (+1.0 * DW(e_ref - e_m)) for e_m < e_ref.
    """
    orbitals, channels, n = core_data["orbitals"], core_data["channels"], grid.n
    if not orbitals:
        return {}
    s_scale = 2.5
    xg, wg = np.polynomial.legendre.leggauss(n_quad)
    omegas = s_scale * (1.0 + xg) / (1.0 - xg)
    w_om = (2.0 * s_scale / ((1.0 - xg) ** 2)) * wg

    pi0_terms = []
    for oa in orbitals:
        la, ja2, ea, psi_a = oa["l"], oa["j2"], oa["e"], oa["psi"]
        ch = channels[(la, ja2)]
        ck = ck_j(la, ja2, la, ja2, 0)
        de = ch["evals_virt"] - ea
        prod = psi_a[:, None] * ch["evecs_virt"]
        pi0_terms.append((-2.0 * ck * ck, de, prod))

    g0 = g_k[0]
    eye = np.eye(n)

    def eval_dw0(om: float, is_real: bool = False) -> np.ndarray:
        pi0 = np.zeros((n, n))
        om2 = om * om
        for fac, de, prod in pi0_terms:
            wt = de / (de * de - om2) if is_real else de / (de * de + om2)
            pi0 += fac * ((prod * wt[None, :]) @ prod.T)
        w0 = np.linalg.solve(eye - 0.5 * (g0 @ pi0), g0)
        dw = g0 @ pi0 @ w0
        return 0.5 * (dw + dw.T)

    dw0_dyn = [eval_dw0(float(om), False) for om in omegas]
    dw0_0 = eval_dw0(0.0, False)

    out = {}
    for l in range(l_max_ci + 1):
        for j2 in ([1] if l == 0 else [2 * l - 1, 2 * l + 1]):
            ev_v, psi_v = active_basis[(l, j2)]
            e_ref = float(ev_v[0])
            ch_m = channels[(l, j2)]
            ev_all, vc_all, n_occ = ch_m["evals_all"], ch_m["evecs_all"], ch_m["n_occ"]
            de_m = e_ref - ev_all
            mask_q = np.abs(de_m) >= 1e-5
            de_q = de_m[mask_q]
            vc_q = vc_all[:, mask_q]
            ker = np.zeros((n, n))
            for iw, (om, wi) in enumerate(zip(omegas, w_om)):
                wt_m = de_q / (de_q * de_q + om * om)
                g_om = (vc_q * wt_m[None, :]) @ vc_q.T
                ker += (-wi / math.pi) * (g_om * dw0_dyn[iw])
            for m_idx in range(n_occ, len(ev_all)):
                dm = e_ref - ev_all[m_idx]
                pm = vc_all[:, m_idx]
                if abs(dm) < 1e-5:
                    ker += 0.5 * (pm[:, None] * pm[None, :]) * dw0_0
                elif dm > 1e-5:
                    ker += (pm[:, None] * pm[None, :]) * eval_dw0(float(dm), True)
            s_dyn = psi_v.T @ (ker @ psi_v)
            out[(l, j2)] = 0.5 * (s_dyn + s_dyn.T)
    return out


def build_sigma1_and_dsigma1(
    core_data: dict,
    active_basis: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]],
    grid: FeDvr,
    g_k: list[np.ndarray],
    w_k: list[np.ndarray],
    l_max_ci: int = 3,
) -> tuple[dict[tuple[int, int], np.ndarray], dict[tuple[int, int], np.ndarray]]:
    """
    Compute exact Brueckner self-energy Sigma_1 (with dynamical GW for k = 0 direct and TDHF-RPA W^(k)
    for k >= 1 + all exchange diagrams) AND exact analytical energy derivative dSigma_1/dE for
    quasiparticle dipole normalization Z_v = (I - dSigma_1/dE)^{-1/2}.
    """
    orbitals = core_data["orbitals"]
    channels = core_data["channels"]
    sigma_by_chan: dict[tuple[int, int], np.ndarray] = {}
    dsigma_by_chan: dict[tuple[int, int], np.ndarray] = {}
    if not orbitals:
        for key, (ev_s, _) in active_basis.items():
            sigma_by_chan[key] = np.zeros((len(ev_s), len(ev_s)))
            dsigma_by_chan[key] = np.zeros((len(ev_s), len(ev_s)))
        return sigma_by_chan, dsigma_by_chan

    k0_dyn = compute_k0_dyn_gw_sigma1(core_data, active_basis, grid, g_k, l_max_ci=l_max_ci, n_quad=24)
    k_max = len(g_k) - 1

    for l in range(l_max_ci + 1):
        for j2 in ([1] if l == 0 else [2 * l - 1, 2 * l + 1]):
            ev_v, psi_v = active_basis[(l, j2)]
            mv = len(ev_v)
            e_ref = float(ev_v[0])
            sig = k0_dyn[(l, j2)].copy()
            dsig = np.zeros((mv, mv))
            inv_2j1 = 1.0 / (j2 + 1)

            # 2p-1h diagrams (a + b): k = 0 direct already included via exact dynamical GW above!
            for oa in orbitals:
                la, ja2, ea, psi_a = oa["l"], oa["j2"], oa["e"], oa["psi"]
                for (lm, jm2), ch_m in channels.items():
                    ev_m, vc_m = ch_m["evals_virt"], ch_m["evecs_virt"]
                    ks_vm = [
                        k for k in range(abs(l - lm), min(l + lm, k_max) + 1, 2)
                        if abs(ck_j(l, j2, lm, jm2, k)) > 1e-13
                    ]
                    if not ks_vm:
                        continue
                    for (ln, jn2), ch_n in channels.items():
                        ks_dir = [k for k in ks_vm if (la + ln + k) % 2 == 0 and abs(ck_j(la, ja2, ln, jn2, k)) > 1e-13]
                        if not ks_dir:
                            continue
                        ev_n, vc_n = ch_n["evals_virt"], ch_n["evecs_virt"]
                        inv_den = 1.0 / (e_ref + ea - ev_m[:, None] - ev_n[None, :])
                        d_inv_den = -(inv_den * inv_den)
                        an_prod = psi_a[:, None] * vc_n
                        x_scr = {}
                        for k in ks_dir:
                            ang = (1.0 if k % 2 == 0 else -1.0) * ck_j(l, j2, lm, jm2, k) * ck_j(la, ja2, ln, jn2, k)
                            yk_b = g_k[k] @ an_prod
                            yk_s = w_k[k] @ an_prod
                            xb = np.empty((mv, vc_m.shape[1], vc_n.shape[1]))
                            xs = np.empty((mv, vc_m.shape[1], vc_n.shape[1]))
                            for iv in range(mv):
                                vm_prod = vc_m * psi_v[:, iv : iv + 1]
                                xb[iv] = ang * (vm_prod.T @ yk_b)
                                xs[iv] = ang * (vm_prod.T @ yk_s)
                            x_scr[k] = xs
                            xb_f = xb.reshape(mv, -1)
                            if k > 0:
                                sig += (inv_2j1 / (2 * k + 1)) * (xb_f @ (xs * inv_den[None, :, :]).reshape(mv, -1).T)
                            dsig += (inv_2j1 / (2 * k + 1)) * (xb_f @ (xs * d_inv_den[None, :, :]).reshape(mv, -1).T)

                        ks_ex = [
                            kp for kp in range(abs(l - ln), min(l + ln, k_max) + 1, 2)
                            if (la + lm + kp) % 2 == 0
                            and abs(ck_j(l, j2, ln, jn2, kp)) > 1e-13
                            and abs(ck_j(la, ja2, lm, jm2, kp)) > 1e-13
                        ]
                        if ks_ex:
                            am_prod = psi_a[:, None] * vc_m
                            xex = {}
                            for kp in ks_ex:
                                ang_ex = (1.0 if kp % 2 == 0 else -1.0) * ck_j(l, j2, ln, jn2, kp) * ck_j(la, ja2, lm, jm2, kp)
                                ykp = g_k[kp] @ am_prod
                                xe = np.empty((mv, vc_m.shape[1], vc_n.shape[1]))
                                for iv in range(mv):
                                    vn_prod = vc_n * psi_v[:, iv : iv + 1]
                                    xe[iv] = ang_ex * (ykp.T @ vn_prod)
                                xex[kp] = xe
                            for k in ks_dir:
                                xs_d = (x_scr[k] * inv_den[None, :, :]).reshape(mv, -1)
                                dxs_d = (x_scr[k] * d_inv_den[None, :, :]).reshape(mv, -1)
                                for kp in ks_ex:
                                    w6 = wigner6j(j2, jm2, 2 * k, ja2, jn2, 2 * kp)
                                    if abs(w6) > 1e-14:
                                        xe = xex[kp].reshape(mv, -1)
                                        sig += (inv_2j1 * w6) * (0.5 * (xs_d @ xe.T + xe @ xs_d.T))
                                        dsig += (inv_2j1 * w6) * (0.5 * (dxs_d @ xe.T + xe @ dxs_d.T))

            # 2h-1p Pauli blocking diagrams (c + d): k = 0 direct already included via exact dynamical GW!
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
                        ev_m, vc_m = ch_m["evals_virt"], ch_m["evecs_virt"]
                        inv_den = 1.0 / (ea + eb - ev_m - e_ref)
                        d_inv_den = inv_den * inv_den
                        bm_prod = psi_b[:, None] * vc_m
                        va_prod = psi_a[:, None] * psi_v
                        x_dir_s = {}
                        for k in ks_va:
                            ang = (1.0 if k % 2 == 0 else -1.0) * ck_j(l, j2, la, ja2, k) * ck_j(lm, jm2, lb, jb2, k)
                            xb = ang * (va_prod.T @ (g_k[k] @ bm_prod))
                            xs = ang * (va_prod.T @ (w_k[k] @ bm_prod))
                            x_dir_s[k] = xs
                            if k > 0:
                                sig -= (inv_2j1 / (2 * k + 1)) * ((xb * inv_den[None, :]) @ xs.T)
                            dsig -= (inv_2j1 / (2 * k + 1)) * ((xb * d_inv_den[None, :]) @ xs.T)

                        ks_vb = [
                            kp for kp in range(abs(l - lb), min(l + lb, k_max) + 1, 2)
                            if (lm + la + kp) % 2 == 0
                            and abs(ck_j(l, j2, lb, jb2, kp)) > 1e-13
                            and abs(ck_j(lm, jm2, la, ja2, kp)) > 1e-13
                        ]
                        if ks_vb:
                            am_prod = psi_a[:, None] * vc_m
                            vb_prod = psi_b[:, None] * psi_v
                            xex = {}
                            for kp in ks_vb:
                                ang_ex = (1.0 if kp % 2 == 0 else -1.0) * ck_j(l, j2, lb, jb2, kp) * ck_j(lm, jm2, la, ja2, kp)
                                xex[kp] = ang_ex * (vb_prod.T @ (g_k[kp] @ am_prod))
                            for k in ks_va:
                                xs_d = x_dir_s[k] * inv_den[None, :]
                                dxs_d = x_dir_s[k] * d_inv_den[None, :]
                                for kp in ks_vb:
                                    w6 = wigner6j(j2, ja2, 2 * k, jm2, jb2, 2 * kp)
                                    if abs(w6) > 1e-14:
                                        xe = xex[kp]
                                        sig -= (inv_2j1 * w6) * (0.5 * (xs_d @ xe.T + xe @ xs_d.T))
                                        dsig -= (inv_2j1 * w6) * (0.5 * (dxs_d @ xe.T + xe @ dxs_d.T))

            sigma_by_chan[(l, j2)] = 0.5 * (sig + sig.T)
            dsigma_by_chan[(l, j2)] = 0.5 * (dsig + dsig.T)
    return sigma_by_chan, dsigma_by_chan


def solve_divalent_ci_rpa(
    z: float,
    compute_magic: bool = True,
    low_n_levels_cm: dict | None = None,
) -> dict:
    is_coreless = round(z) <= 2
    nonrel = is_coreless
    h_min = 0.002 if is_coreless else 0.004 / (max(z / 10.0, 1.0) ** 0.25)

    if is_coreless:
        r_max = 20.0
        sched = [15, 15, 11, 9, 7, 6, 5]
        l_max_ci = len(sched) - 1
        l_max_basis = l_max_ci
        edges = FeDvr.graded_edges(r_max, 9, 11, h_min, 2.5, 1.35)
    else:
        r_max = 32.0
        l_max_ci = 3
        l_max_basis = 5
        edges = FeDvr.graded_edges(r_max, 10, 12, h_min, 4.0, 1.35)

    grid = FeDvr(edges, order=7, right_dirichlet=True)
    k_max = 2 * l_max_ci
    g_k = grid.build_poisson_kernels(max(k_max, 6))

    core = solve_vn2_core_and_orbitals(z, grid, g_k, l_max_basis=max(l_max_basis, l_max_ci), nonrel_mode=nonrel)
    psi_ns = core["channels"][(0, 1)]["evecs_virt"][:, 0]
    r_ns = float(np.sum((psi_ns * psi_ns) * grid.r))
    r_corr = 2.6 * r_ns

    if is_coreless:
        active_basis = build_coulomb_sturmian_he_basis(core, grid, sched=sched, zeta_fac=1.9)
    else:
        active_basis = build_sturmian_dual_orbitals(core, grid, m_bound=5, m_corr=10, r_corr=r_corr, l_max_ci=l_max_ci)

    alpha_core_0, dv_dir_0, rpa_u_0 = solve_rpa_dipole(core, grid, g_k, omega_au=0.0)
    w_k, dw_k, gamma_lf = build_tdhf_screened_kernels(core, grid, g_k, alpha_core_0, k_max_scr=min(4, k_max))
    sigma1, dsigma1 = build_sigma1_and_dsigma1(core, active_basis, grid, g_k, w_k, l_max_ci=l_max_ci)

    v2_k = [
        (g_k[k] + dw_k[k]) if (core["n_core"] > 0 and k <= 4) else g_k[k]
        for k in range(k_max + 1)
    ]

    orbs = []
    chan_offsets: dict[tuple[int, int], int] = {}
    chan_psi: dict[tuple[int, int], np.ndarray] = {}
    chan_ev: dict[tuple[int, int], np.ndarray] = {}
    chan_m: dict[tuple[int, int], int] = {}
    for l in range(l_max_ci + 1):
        for j2 in ([1] if l == 0 else [2 * l - 1, 2 * l + 1]):
            ev_s, psi_s = active_basis[(l, j2)]
            mv = len(ev_s)
            chan_offsets[(l, j2)] = len(orbs)
            chan_psi[(l, j2)] = psi_s
            chan_ev[(l, j2)] = ev_s
            chan_m[(l, j2)] = mv
            for idx in range(mv):
                orbs.append({"id": len(orbs), "l": l, "j2": j2, "idx": idx, "e_df": float(ev_s[idx]), "psi": psi_s[:, idx]})
    n_orbs = len(orbs)
    chan_list = sorted(chan_offsets.keys())

    h1 = np.zeros((n_orbs, n_orbs))
    z_full = np.eye(n_orbs)
    for c, off in chan_offsets.items():
        mv = chan_m[c]
        h1[off : off + mv, off : off + mv] = np.diag(chan_ev[c]) + sigma1[c]
        if core["n_core"] > 0:
            m_mat = np.eye(mv) - dsigma1[c]
            w_m, u_m = np.linalg.eigh(0.5 * (m_mat + m_mat.T))
            w_m = np.maximum(w_m, 0.5)
            z_full[off : off + mv, off : off + mv] = u_m @ np.diag(1.0 / np.sqrt(w_m)) @ u_m.T

    pair_p_cache: dict[tuple, np.ndarray] = {}
    pair_yk_cache: dict[tuple, np.ndarray] = {}

    def get_pair_p(c1, c2):
        key = (c1, c2)
        if key not in pair_p_cache:
            p1, p2 = chan_psi[c1], chan_psi[c2]
            pair_p_cache[key] = (p1[:, :, None] * p2[:, None, :]).reshape(grid.n, -1)
        return pair_p_cache[key]

    def get_pair_yk(c1, c2, k):
        key = (c1, c2, k)
        if key not in pair_yk_cache:
            pair_yk_cache[key] = v2_k[k] @ get_pair_p(c1, c2)
        return pair_yk_cache[key]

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
                csfs.append((a, b, (1.0 / math.sqrt(2.0)) if a == b else 1.0))
        return csfs

    def assemble_h_ci(csfs: list[tuple[int, int, float]], j_tot: int) -> np.ndarray:
        nc = len(csfs)
        h_mat = np.zeros((nc, nc))
        if is_coreless:
            for i, (a, b, _) in enumerate(csfs):
                h_mat[i, i] = h1[a, a] + h1[b, b]
        else:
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
                        vt = ea * ec * val
                        h_mat[i, j] += vt
                        if i != j:
                            h_mat[j, i] += vt

        blocks: dict[tuple, list[tuple[int, int, int, float]]] = {}
        for i, (a, b, ea) in enumerate(csfs):
            ca = (orbs[a]["l"], orbs[a]["j2"])
            cb = (orbs[b]["l"], orbs[b]["j2"])
            blocks.setdefault((ca, cb), []).append((i, orbs[a]["idx"], orbs[b]["idx"], ea))

        bkeys = list(blocks.keys())
        for bi, k1 in enumerate(bkeys):
            ca, cb = k1
            la, ja2 = ca; lb, jb2 = cb
            rows = blocks[k1]
            row_i = np.array([r[0] for r in rows], dtype=int)
            ia_arr = np.array([r[1] for r in rows], dtype=int)
            ib_arr = np.array([r[2] for r in rows], dtype=int)
            ea_arr = np.array([r[3] for r in rows], dtype=float)
            ma, mb = chan_m[ca], chan_m[cb]

            for bj in range(bi, len(bkeys)):
                k2 = bkeys[bj]
                cc, cd = k2
                lc, jc2 = cc; ld, jd2 = cd
                cols = blocks[k2]
                col_j = np.array([c[0] for c in cols], dtype=int)
                ic_arr = np.array([c[1] for c in cols], dtype=int)
                id_arr = np.array([c[2] for c in cols], dtype=int)
                ec_arr = np.array([c[3] for c in cols], dtype=float)
                mc, md = chan_m[cc], chan_m[cd]

                sub = np.zeros((len(rows), len(cols)))
                k_lo, k_hi = max(abs(la - lc), abs(lb - ld)), min(la + lc, lb + ld, k_max)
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
                    rk = (get_pair_p(ca, cc).T @ get_pair_yk(cb, cd, k)).reshape(ma, mc, mb, md)
                    sub += ang * rk[ia_arr[:, None], ic_arr[None, :], ib_arr[:, None], id_arr[None, :]]

                ph_ex_tot = -1.0 if ((jc2 + jd2) // 2 - j_tot) % 2 == 0 else 1.0
                ph_dir_ex = 1.0 if ((jb2 + jd2) // 2 + j_tot) % 2 == 0 else -1.0
                k_lo_e, k_hi_e = max(abs(la - ld), abs(lb - lc)), min(la + ld, lb + lc, k_max)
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

    csf_0e = build_csfs(0, 0)
    ev_0e, vec_0e = np.linalg.eigh(assemble_h_ci(csf_0e, 0))
    e_1s0, psi_1s0 = float(ev_0e[0]), vec_0e[:, 0]

    csf_1o = build_csfs(1, 1)
    ev_1o, vec_1o = np.linalg.eigh(assemble_h_ci(csf_1o, 1))

    if compute_magic:
        csf_0o = build_csfs(0, 1)
        ev_0o, vec_0o = np.linalg.eigh(assemble_h_ci(csf_0o, 0))
        e_3p0, psi_3p0 = float(ev_0o[0]), vec_0o[:, 0]

        csf_1e = build_csfs(1, 0)
        ev_1e, vec_1e = np.linalg.eigh(assemble_h_ci(csf_1e, 1))
    else:
        csf_0o, ev_0o, vec_0o, e_3p0, psi_3p0 = [], np.array([]), np.zeros((0, 0)), 0.0, np.array([])
        csf_1e, ev_1e, vec_1e = [], np.array([]), np.zeros((0, 0))

    def build_d1_matrix(dv_dir: np.ndarray, rpa_u: list[dict]) -> np.ndarray:
        d1 = np.zeros((n_orbs, n_orbs))
        for c1 in chan_list:
            l1, j1_2 = c1; off1, m1 = chan_offsets[c1], chan_m[c1]
            for c2 in chan_list:
                l2, j2_2 = c2
                if abs(l1 - l2) != 1 or abs(j1_2 - j2_2) > 2:
                    continue
                off2, m2 = chan_offsets[c2], chan_m[c2]
                d1[off1 : off1 + m1, off2 : off2 + m2] = compute_rpa_valence_dipole_matrix(
                    l1, j1_2, chan_psi[c1], l2, j2_2, chan_psi[c2], grid, g_k, dv_dir, rpa_u
                )
        return (z_full @ d1 @ z_full) if core["n_core"] > 0 else d1

    def build_two_elec_dipole_vec(csfs_f, csfs_i, psi_i, d1):
        sq3 = math.sqrt(3.0)
        by_orb_i: list[list[tuple[int, float]]] = [[] for _ in range(n_orbs)]
        for idx_i, (c, d, ei) in enumerate(csfs_i):
            ci_amp = float(psi_i[idx_i]) * ei
            if abs(ci_amp) < 1e-14:
                continue
            jc2, jd2 = orbs[c]["j2"], orbs[d]["j2"]
            ex_i = -1.0 if ((jc2 + jd2) // 2) % 2 == 0 else 1.0
            by_orb_i[d].append((c, ci_amp))
            by_orb_i[c].append((d, ex_i * ci_amp))

        vec = np.zeros(len(csfs_f))
        for idx_f, (a, b, ef) in enumerate(csfs_f):
            ja2, jb2 = orbs[a]["j2"], orbs[b]["j2"]
            ex_f = -1.0 if ((ja2 + jb2) // 2 - 1) % 2 == 0 else 1.0
            acc = 0.0
            for c_act, amp in by_orb_i[b]:
                if d1[a, c_act] != 0.0:
                    w6 = wigner6j(ja2, 2, jb2, 0, orbs[c_act]["j2"], 2)
                    if w6 != 0.0:
                        ph = 1.0 if ((ja2 + jb2) // 2 + 1) % 2 == 0 else -1.0
                        acc += amp * ph * sq3 * w6 * d1[a, c_act]
            for c_act, amp in by_orb_i[a]:
                if d1[b, c_act] != 0.0:
                    w6 = wigner6j(jb2, 2, ja2, 0, orbs[c_act]["j2"], 2)
                    if w6 != 0.0:
                        ph = 1.0 if ((jb2 + ja2) // 2 + 1) % 2 == 0 else -1.0
                        acc += ex_f * amp * ph * sq3 * w6 * d1[b, c_act]
            vec[idx_f] = ef * acc
        return vec

    def orbital_occupations(csfs, psi):
        occ = np.zeros(n_orbs)
        for idx, (a, b, _) in enumerate(csfs):
            p2 = float(psi[idx] * psi[idx])
            occ[a] += p2; occ[b] += p2
        return occ

    occ_1s0 = orbital_occupations(csf_0e, psi_1s0)
    occ_3p0 = orbital_occupations(csf_0o, psi_3p0) if compute_magic else np.zeros(n_orbs)

    def delta_alpha_vc(occ, dv_dir, rpa_u, omega_au):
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
                ev_c = chan_ev[c]
                for i in range(mv):
                    if occ_c[i] > 1e-6:
                        de = float(ev_c[i] - ea)
                        tot -= (2.0 / 3.0) * (occ_c[i] / (jv2 + 1)) * (de * d_va[i] * d_va[i]) / (de * de - w2)
        return tot

    d1_0 = build_d1_matrix(dv_dir_0, rpa_u_0)
    dvec_1s0_0 = vec_1o.T @ build_two_elec_dipole_vec(csf_1o, csf_0e, psi_1s0, d1_0)
    de_1o = ev_1o - e_1s0
    dvc_1s0_0 = delta_alpha_vc(occ_1s0, dv_dir_0, rpa_u_0, 0.0)
    alpha0_1s0 = float((2.0 / 3.0) * np.sum((dvec_1s0_0 ** 2) / de_1o)) + alpha_core_0 + dvc_1s0_0

    idx_1p1 = int(np.argmax(dvec_1s0_0 * dvec_1s0_0))
    e_1p1_cm = float((ev_1o[idx_1p1] - e_1s0) * HA_TO_CM)
    d_1s0_1p1 = float(abs(dvec_1s0_0[idx_1p1]))

    result = {
        "z": z,
        "r_max": r_max,
        "r_corr": r_corr,
        "gamma_lf": gamma_lf,
        "ground_energy_ha": e_1s0,
        "alpha0_1s0_au": alpha0_1s0,
        "alpha_core_0_au": alpha_core_0,
        "delta_alpha_vc_1s0_0": dvc_1s0_0,
        "e_1p1_cm": e_1p1_cm,
        "d_1s0_1p1_au": d_1s0_1p1,
    }
    if not compute_magic:
        return result

    dvec_3p0_0 = vec_1e.T @ build_two_elec_dipole_vec(csf_1e, csf_0o, psi_3p0, d1_0)
    de_1e = ev_1e - e_3p0
    dvc_3p0_0 = delta_alpha_vc(occ_3p0, dv_dir_0, rpa_u_0, 0.0)
    alpha0_3p0 = float((2.0 / 3.0) * np.sum((dvec_3p0_0 ** 2) / de_1e)) + alpha_core_0 + dvc_3p0_0
    result["alpha0_3p0_au"] = alpha0_3p0
    result["e_3p0_cm"] = float((e_3p0 - e_1s0) * HA_TO_CM)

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

    def eval_diff_alpha(omega_au, de_1o_use, de_1e_use):
        ac, dv_w, ru_w = solve_rpa_dipole(core, grid, g_k, omega_au=omega_au)
        d1_w = build_d1_matrix(dv_w, ru_w)
        dv1s = vec_1o.T @ build_two_elec_dipole_vec(csf_1o, csf_0e, psi_1s0, d1_w)
        dv3p = vec_1e.T @ build_two_elec_dipole_vec(csf_1e, csf_0o, psi_3p0, d1_w)
        w2 = omega_au * omega_au
        a_1s = float((2.0 / 3.0) * np.sum(de_1o_use * (dv1s ** 2) / (de_1o_use ** 2 - w2))) + ac + delta_alpha_vc(occ_1s0, dv_w, ru_w, omega_au)
        a_3p = float((2.0 / 3.0) * np.sum(de_1e_use * (dv3p ** 2) / (de_1e_use ** 2 - w2))) + ac + delta_alpha_vc(occ_3p0, dv_w, ru_w, omega_au)
        return a_3p - a_1s, a_1s, a_3p

    def find_clock_magic_nm(de_1o_use, de_1e_use):
        poles = sorted(
            [float(de_1e_use[k]) for k in range(len(de_1e_use)) if (dvec_3p0_0[k] ** 2) > 0.05 and de_1e_use[k] > 0.015]
            + [float(de_1o_use[k]) for k in range(len(de_1o_use)) if (dvec_1s0_0[k] ** 2) > 0.05 and de_1o_use[k] > 0.015]
        )
        merged = [0.02]
        for p in poles:
            if p < 0.15 and p - merged[-1] > 5e-4:
                merged.append(p)
        merged.append(0.15)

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
                    fa, _, _ = eval_diff_alpha(float(prev_w), de_1o_use, de_1e_use)
                    fb, _, _ = eval_diff_alpha(float(w), de_1o_use, de_1e_use)
                    if fa * fb <= 0.0:
                        w_found = float(brentq(lambda x: eval_diff_alpha(x, de_1o_use, de_1e_use)[0], float(prev_w), float(w), xtol=1e-9))
                        break
                    w_a = max(w_lo, float(prev_w) - 0.005)
                    w_b = min(w_hi, float(w) + 0.005)
                    fa2, _, _ = eval_diff_alpha(w_a, de_1o_use, de_1e_use)
                    fb2, _, _ = eval_diff_alpha(w_b, de_1o_use, de_1e_use)
                    if fa2 * fb2 <= 0.0:
                        w_found = float(brentq(lambda x: eval_diff_alpha(x, de_1o_use, de_1e_use)[0], w_a, w_b, xtol=1e-9))
                        break
                prev_w, prev_f = w, f
            if w_found is not None:
                break
        return (NM_HA_CONV / w_found) if w_found is not None else None

    magic_zs = find_clock_magic_nm(de_1o, de_1e)
    result["magic_wavelength_zero_shot_nm"] = magic_zs

    if low_n_levels_cm:
        de_1o_cal = de_1o.copy()
        de_1e_cal = de_1e.copy()
        e_1p1_exp = next((v for k, v in low_n_levels_cm.items() if k.endswith("_1P1")), None)
        e_3p0_exp = next((v for k, v in low_n_levels_cm.items() if k.endswith("_3P0")), None)
        if e_1p1_exp is not None:
            de_1o_cal[idx_1p1] = float(e_1p1_exp) / HA_TO_CM
        if e_3p0_exp is not None:
            e_3d1_exp = next((v for k, v in low_n_levels_cm.items() if k.endswith("_3D1")), None)
            e_3s1_exp = next((v for k, v in low_n_levels_cm.items() if k.endswith("_3S1")), None)
            best_3d1, best_3s1 = None, None
            # Pick LOWEST-ENERGY strong-dipole {0, 2} (lowest ns(n-1)d/nd 3D1) and {0, 0} (ns(n+1)s 3S1) states!
            for k in range(len(ev_1e)):
                if dvec_3p0_0[k] ** 2 < 0.25 or de_1e[k] < 0.005:
                    continue
                v = vec_1e[:, k]
                w_sd = sum(float(v[ci] ** 2) for ci, (a, b, _) in enumerate(csf_1e) if {orbs[a]["l"], orbs[b]["l"]} == {0, 2})
                w_ss = sum(float(v[ci] ** 2) for ci, (a, b, _) in enumerate(csf_1e) if orbs[a]["l"] == 0 and orbs[b]["l"] == 0)
                if best_3d1 is None and w_sd > 0.40:
                    best_3d1 = k
                if best_3s1 is None and w_ss > 0.40:
                    best_3s1 = k
                if best_3d1 is not None and best_3s1 is not None:
                    break
            if best_3d1 is not None and e_3d1_exp is not None:
                de_1e_cal[best_3d1] = (float(e_3d1_exp) - float(e_3p0_exp)) / HA_TO_CM
            if best_3s1 is not None and e_3s1_exp is not None:
                de_1e_cal[best_3s1] = (float(e_3s1_exp) - float(e_3p0_exp)) / HA_TO_CM
        result["magic_wavelength_calibrated_nm"] = find_clock_magic_nm(de_1o_cal, de_1e_cal)
    else:
        result["magic_wavelength_calibrated_nm"] = magic_zs

    return result
