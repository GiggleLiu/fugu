#!/usr/bin/env python3
"""Generate publication-quality SVG figures directly from live fugu CLI JSON outputs."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "target" / "manual" / "tutorial"
FIG = ROOT / "docs" / "note" / "fig"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.edgecolor": "#4a5a54",
    "axes.linewidth": 0.8,
    "grid.color": "#d6ded8",
    "grid.linewidth": 0.6,
})

TEAL = "#277765"
BLUE = "#1f5fa8"
AMBER = "#c27824"
RED = "#b03a2e"
INK = "#253a34"

# 1. Pair blockade and anisotropy curve (87Rb 70S1/2 and 53D3/2 theta=0 vs 90 deg)
p70 = json.loads((DATA / "pair_rb70s.json").read_text())
p53_0 = json.loads((DATA / "pair_rb53d_0.json").read_text())
p53_90 = json.loads((DATA / "pair_rb53d_90.json").read_text())

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.3), constrained_layout=True)
r70 = np.array([pt["r_um"] for pt in p70["curve"]])
v70 = np.array([pt["energy_shift_mhz"] for pt in p70["curve"]])
vp70 = np.array([pt["perturbative_c6_mhz"] for pt in p70["curve"]])
ov70 = np.array([pt["target_overlap_sq"] for pt in p70["curve"]])

ax1.plot(r70, v70, color=TEAL, lw=2.0, label="Exact pair diag. $70S_{1/2}$")
ax1.plot(r70, vp70, "--", color=INK, lw=1.2, alpha=0.8, label=f"Perturbative $C_6/R^6$ ($C_6={p70['c6_ghz_um6']:.0f}$)")
ax1.axhline(p70["omega_mhz"], color=AMBER, ls=":", lw=1.2, label=f"$\\Omega/2\\pi = {p70['omega_mhz']:.1f}$ MHz ($R_b={p70['blockade_radius_um']:.2f}\\,\\mu$m)")
ax1.axvline(p70["blockade_radius_um"], color=AMBER, ls=":", lw=1.0)
ax1.set_yscale("log")
ax1.set_ylim(0.1, 300.0)
ax1.set_xlabel("Interatomic separation $R$ ($\\mu$m)")
ax1.set_ylabel("$V(R) / h$ (MHz)")
ax1.set_title("$^{87}$Rb $|70S_{1/2}, 70S_{1/2}\\rangle$ blockade curve")
ax1.grid(True, which="both", alpha=0.5)
ax1.legend(fontsize=7.8, frameon=False)

r53 = np.array([pt["r_um"] for pt in p53_0["curve"]])
v53_0 = np.array([abs(pt["energy_shift_mhz"]) for pt in p53_0["curve"]])
v53_90 = np.array([abs(pt["energy_shift_mhz"]) for pt in p53_90["curve"]])
ov53_0 = np.array([pt["target_overlap_sq"] for pt in p53_0["curve"]])
ax2.plot(r53, v53_0, color=BLUE, lw=2.0, label=f"$53D_{{3/2}}$ $\\theta=0^\\circ$ ($C_6={p53_0['c6_ghz_um6']:+.1f}$)")
ax2.plot(r53, v53_90, color=RED, lw=2.0, ls="-.", label=f"$53D_{{3/2}}$ $\\theta=90^\\circ$ ($C_6={p53_90['c6_ghz_um6']:+.1f}$)")
ax2.set_yscale("log")
ax2.set_xlabel("Interatomic separation $R$ ($\\mu$m)")
ax2.set_ylabel("$|V(R, \\theta)| / h$ (MHz)")
ax2.set_title("$^{87}$Rb $|53D_{3/2}, 53D_{3/2}\\rangle$ anisotropy")
ax2.grid(True, which="both", alpha=0.5)
ax2_t = ax2.twinx()
ln3 = ax2_t.plot(r53, ov53_0, ":", color=INK, lw=1.2, label="Bare overlap ($\\theta=0^\\circ$)")
ax2_t.set_ylim(0.0, 1.08)
ax2_t.set_ylabel("Bare overlap $|\\langle s_0 s_0 | \\Psi\\rangle|^2$", color=INK)
h1, l1 = ax2.get_legend_handles_labels()
h2, l2 = ax2_t.get_legend_handles_labels()
ax2.legend(h1 + h2, l1 + l2, fontsize=7.4, loc="lower left", frameon=True, framealpha=0.88, edgecolor="none")
fig.savefig(FIG / "pair_blockade.svg")
plt.close(fig)

# 2. Stark & Zeeman + diamagnetic maps for 87Rb 70S1/2
st = json.loads((DATA / "stark_rb70s.json").read_text())
zm = json.loads((DATA / "zeeman_rb70s.json").read_text())

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.2), constrained_layout=True)
ef = np.array([pt["e_field_v_cm"] for pt in st["points"]])
sh_e = np.array([pt["energy_shift_mhz"] for pt in st["points"]])
quad_e = -0.5 * st["alpha_dc_mhz_per_vcm2"] * ef * ef
ax1.plot(ef, sh_e, "o-", color=TEAL, ms=4, lw=1.8, label="Exact Stark diagonalization")
ax1.plot(ef, quad_e, "--", color=INK, lw=1.2, label=f"$-\\frac{{1}}{{2}}\\alpha_{{\\rm DC}} E^2$ ($\\alpha={st['alpha_dc_mhz_per_vcm2']:.0f}$)")
ax1.set_xlabel("DC electric field $E$ (V/cm)")
ax1.set_ylabel("Energy shift (MHz)")
ax1.set_title("$^{87}$Rb $70S_{1/2}$ ($m_j=1/2$) DC Stark shift")
ax1.grid(True, alpha=0.5)
ax1.legend(fontsize=8.0, frameon=False)

bf = np.array([pt["b_field_gauss"] for pt in zm["points"]])
lin_b = np.array([pt["linear_shift_mhz"] for pt in zm["points"]])
dia_b = np.array([pt["diamagnetic_shift_mhz"] for pt in zm["points"]])
ax2.plot(bf, lin_b, "--", color=BLUE, lw=1.5, label="Linear Zeeman $\\mu_B g_J m_j B$")
ax2.plot(bf, lin_b + dia_b, "o-", color=TEAL, ms=4, lw=1.8, label="Linear + diamagnetic total")
ax2_t = ax2.twinx()
ax2_t.plot(bf, dia_b, "s:", color=RED, ms=3.5, lw=1.3, label="Diamagnetic shift (right)")
ax2.set_xlabel("Magnetic field $B$ (G)")
ax2.set_ylabel("Total shift (MHz)")
ax2_t.set_ylabel("Diamagnetic shift (MHz)", color=RED)
ax2.set_title("$^{87}$Rb $70S_{1/2}$ Zeeman + diamagnetic shift")
ax2.grid(True, alpha=0.5)
ax2.legend(fontsize=7.8, loc="upper left", frameon=False)
fig.savefig(FIG / "stark_zeeman.svg")
plt.close(fig)

# 3. 88Sr Lu-Fano MQDT avoided crossing (1D2 and 3D2 quantum defects + |Zo|^2)
sr1 = json.loads((DATA / "series_sr_1d2.json").read_text())
sr3 = json.loads((DATA / "series_sr_3d2.json").read_text())

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.2), constrained_layout=True)
n1 = np.array([lv["n"] for lv in sr1])
d1 = np.array([lv["quantum_defect"] for lv in sr1])
z1 = np.array([lv["open_channel_fraction"] for lv in sr1])
n3 = np.array([lv["n"] for lv in sr3])
d3 = np.array([lv["quantum_defect"] for lv in sr3])
z3 = np.array([lv["open_channel_fraction"] for lv in sr3])

ax1.plot(n1, d1, "o-", color=TEAL, lw=1.8, ms=4.5, label="$5s\\,nd\\ ^1D_2$")
ax1.plot(n3, d3, "s--", color=BLUE, lw=1.8, ms=4.5, label="$5s\\,nd\\ ^3D_2$")
ax1.axvspan(13.5, 16.5, color=AMBER, alpha=0.14, label="$4d6s$ perturbation zone")
ax1.set_xlabel("Principal quantum number $n$")
ax1.set_ylabel("Quantum defect $\\mu = n - n^*$")
ax1.set_title("$^{88}$Sr coupled 6-channel MQDT defects")
ax1.grid(True, alpha=0.5)
ax1.legend(fontsize=8.0, frameon=False)

ax2.plot(n1, 1.0 - z1, "o-", color=TEAL, lw=1.8, ms=4.5, label="$^1D_2$ closed admixture $1 - |Z_o|^2$")
ax2.plot(n3, 1.0 - z3, "s--", color=BLUE, lw=1.8, ms=4.5, label="$^3D_2$ closed admixture $1 - |Z_o|^2$")
ax2.set_xlabel("Principal quantum number $n$")
ax2.set_ylabel("Closed-channel perturber fraction")
ax2.set_title("Doubly-excited $4d6s$ / $4d^2$ mixing")
ax2.grid(True, alpha=0.5)
ax2.legend(fontsize=8.0, frameon=False)
fig.savefig(FIG / "sr88_mqdt.svg")
plt.close(fig)

# 4. Benchmark accuracy summary (dev vs sealed holdout from autoresearch Cycle 5)
fig, ax = plt.subplots(figsize=(7.8, 3.2), constrained_layout=True)
labels = [
    "Alkali extrap.\n(p95)",
    "Unseen high-$l$\n(p95)",
    "Divalent pert.\n(p95)",
    "Unseen isotope\n/ Na (p95)",
    "Tune-out /\nmagic (max)",
]
dev_vals = [4.07e-6, 5.59e-6, 2.20e-6, 7.22e-6, 6.73e-6]
ho_vals = [1.98e-6, 6.60e-6, 1.235e-5, 2.607e-5, 1.739e-5]
x = np.arange(len(labels))
w = 0.34
ax.bar(x - w/2, [v * 1e6 for v in dev_vals], width=w, color=TEAL, label="Dev benchmark (10/11 pass)")
ax.bar(x + w/2, [v * 1e6 for v in ho_vals], width=w, color=BLUE, alpha=0.85, label="Sealed holdout (6/11 pass)")
ax.axhline(10.0, color=RED, ls="--", lw=1.3, label="Target bar (10 ppm)")
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=8.5)
ax.set_ylabel("Relative error (ppm)")
ax.set_title("Out-of-sample spectral and tune-out benchmark: dev vs sealed holdout")
ax.grid(True, axis="y", alpha=0.5)
ax.legend(fontsize=8.0, frameon=False)
fig.savefig(FIG / "benchmark_summary.svg")
plt.close(fig)

print(f"Generated 4 SVG figures in {FIG}")
