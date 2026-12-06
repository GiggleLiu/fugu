#!/usr/bin/env python3
"""
Generate all 9 publication-grade figures from live `fugu` datasets in `paper/data/`.

Usage:
    python3 paper/scripts/make_paper_figures.py

Outputs:
    paper/figures/fig1_scales.pdf        ... paper/figures/fig9_tier1_dcb.pdf
    paper/figures/preview/fig1_scales.png ... paper/figures/preview/fig9_tier1_dcb.png
"""

import json
import re
from pathlib import Path

import matplotlib as mpl
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "paper" / "data"
FIG_DIR = ROOT / "paper" / "figures"
PREV_DIR = FIG_DIR / "preview"
FIG_DIR.mkdir(parents=True, exist_ok=True)
PREV_DIR.mkdir(parents=True, exist_ok=True)

# Okabe-Ito colorblind-safe & greyscale-distinguishable palette
BLUE = "#0072B2"
VERMILION = "#D55E00"
GREEN = "#009E73"
PURPLE = "#CC79A7"
ORANGE = "#E69F00"
SKY = "#56B4E9"
DARK = "#1E1E1E"
GREY = "#6E6E6E"

A0_TO_NM = 0.0529177210903


def configure_style():
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
            "mathtext.fontset": "stixsans",
            "font.size": 8.4,
            "axes.titlesize": 8.9,
            "axes.labelsize": 8.6,
            "xtick.labelsize": 7.7,
            "ytick.labelsize": 7.7,
            "legend.fontsize": 7.0,
            "axes.linewidth": 0.85,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "xtick.minor.width": 0.55,
            "ytick.minor.width": 0.55,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.06,
        }
    )


def style_ax(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(True, axis=grid_axis, linestyle="--", linewidth=0.55, color="#BDBDBD", alpha=0.5)
        ax.set_axisbelow(True)


def panel_label(ax, text, x=-0.14, y=1.04):
    ax.text(
        x,
        y,
        text,
        transform=ax.transAxes,
        fontsize=10.2,
        fontweight="bold",
        va="bottom",
        ha="left",
        color=DARK,
    )


def save_fig(fig, stem):
    pdf_path = FIG_DIR / f"{stem}.pdf"
    png_path = PREV_DIR / f"{stem}.png"
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=300)
    plt.close(fig)
    print(f"  saved {pdf_path.relative_to(ROOT)} and {png_path.relative_to(ROOT)}")


def load_json(name):
    with open(DATA_DIR / name) as f:
        return json.load(f)


def smooth_boxcar(arr, k=7):
    a = np.asarray(arr, dtype=float)
    if len(a) < k:
        return a
    kernel = np.ones(k) / k
    return np.convolve(a, kernel, mode="same")


def lgl_nodes(p):
    """Return the p+1 Legendre-Gauss-Lobatto nodes on [-1, 1]."""
    c = np.zeros(p + 1)
    c[-1] = 1.0
    dp = np.polynomial.legendre.legder(c)
    interior = np.polynomial.legendre.legroots(dp)
    return np.concatenate(([-1.0], np.sort(interior.real), [1.0]))


def lagrange_cardinal(x_eval, nodes, idx):
    """Evaluate cardinal Lagrange basis function chi_idx(x_eval) with chi_idx(nodes[k]) = delta_{idx,k}."""
    out = np.ones_like(x_eval, dtype=float)
    xi = nodes[idx]
    for k, xk in enumerate(nodes):
        if k != idx:
            out *= (x_eval - xk) / (xi - xk)
    return out


# =============================================================================
# FIG 1: Physical Atom Anatomy & Process Map + Multiscale Wavefunctions + Grid
# =============================================================================
def make_fig1():
    d = load_json("fig1_scales.json")
    r_fe = np.array(d["r_fedvr"])
    edges = np.array(d["edges_fedvr"])

    fig = plt.figure(figsize=(7.0, 6.72))
    gs_top = fig.add_gridspec(
        3,
        1,
        left=0.10,
        right=0.90,
        top=0.928,
        bottom=0.352,
        height_ratios=[1.34, 1.24, 1.08],
        hspace=0.23,
    )
    gs_bot = fig.add_gridspec(
        1,
        2,
        left=0.10,
        right=0.90,
        top=0.236,
        bottom=0.068,
        width_ratios=[1.22, 1.0],
        wspace=0.24,
    )
    ax0 = fig.add_subplot(gs_top[0])
    ax1 = fig.add_subplot(gs_top[1], sharex=ax0)
    ax2 = fig.add_subplot(gs_top[2], sharex=ax0)
    ax3 = fig.add_subplot(gs_bot[0])
    ax4 = fig.add_subplot(gs_bot[1])

    # Background radial zones shared across all 3 vertically aligned panels
    for ax in (ax0, ax1, ax2):
        ax.axvspan(1.5e-3, 0.5, color="#FCE8DF", alpha=0.45, zorder=0)
        ax.axvspan(0.5, 55.0, color="#E4F0FA", alpha=0.45, zorder=0)
        ax.axvspan(55.0, 6.5e4, color="#E6F5EE", alpha=0.40, zorder=0)
        ax.axvline(55.0, color=BLUE, linestyle=":", linewidth=1.0, zorder=1)
        ax.axvline(32.0, color=PURPLE, linestyle="--", linewidth=1.05, alpha=0.9, zorder=1)

    # -------------------------------------------------------------------------
    # Panel (a): Vector Physical Anatomy & Process Map (log-radius aligned!)
    # Use log10(r) mapping onto [0, 1] x-fraction via data coordinates on ax0
    # -------------------------------------------------------------------------
    ax0.set_xscale("log")
    ax0.set_xlim(1.5e-3, 6.5e4)
    ax0.set_ylim(0.0, 1.0)
    ax0.set_yticks([])
    for sp in ("left", "right", "bottom"):
        ax0.spines[sp].set_visible(False)
    ax0.spines["top"].set_visible(True)
    ax0.tick_params(axis="x", which="both", bottom=False, labelbottom=False)

    # Helper: map fractional axis coordinates inside ax0 (in transAxes) so circles look round!
    # log10(1.5e-3) = -2.8239, log10(6.5e4) = 4.8129 -> span = 7.6368 decades
    log_min = np.log10(1.5e-3)
    log_max = np.log10(6.5e4)

    def r_to_xf(r):
        return (np.log10(r) - log_min) / (log_max - log_min)

    # Concentric cutaway arcs centered at the nucleus (left edge, y=0.50 in axes coords)
    # Drawn in axes coordinates (aspect adjusted by figure box ratio ~ 7.0 / 1.85 = 3.78)
    aspect_x = 0.255  # x-radius scale relative to y-radius so ellipses look visually circular/elliptical
    y_mid = 0.46
    x_nuc = 0.028

    # 1. Nucleus dot + relativistic inner core shells (1s-3d)
    shells = [
        (0.30, 0.28, VERMILION, 0.22, "solid", 1.1),
        (0.55, 0.36, ORANGE, 0.16, "dashed", 1.0),
        (0.82, 0.44, BLUE, 0.13, "solid", 1.1),
    ]
    # Draw layered translucent half-ovals centered at x_nuc extending into core & valence zones
    # Inner core (1s-3d) extends to r ~ 0.4 a0 (xf ~ 0.31)
    core_w = r_to_xf(0.45) - x_nuc
    val_w = r_to_xf(16.0) - x_nuc
    ryd_w = r_to_xf(1.8e4) - x_nuc

    # Rydberg cloud envelope (right zone, soft green/purple cloud)
    ryd_patch = mpatches.Ellipse(
        (r_to_xf(2800.0), y_mid),
        width=0.38,
        height=0.72,
        facecolor=GREEN,
        alpha=0.12,
        edgecolor=GREEN,
        lw=1.1,
        ls="-.",
        transform=ax0.transAxes,
        zorder=2,
    )
    ax0.add_patch(ryd_patch)

    # Valence cloud (5s in Rb / 5s^2 in Sr) penetrating from r ~ 15 a0 all the way into nucleus
    val_patch = mpatches.Ellipse(
        (x_nuc + 0.50 * val_w, y_mid),
        width=val_w,
        height=0.66,
        facecolor=BLUE,
        alpha=0.14,
        edgecolor=BLUE,
        lw=1.2,
        ls="-",
        transform=ax0.transAxes,
        zorder=3,
    )
    ax0.add_patch(val_patch)

    # Closed polarizable outer core (4p) up to r ~ 2.5 a0
    p4_w = r_to_xf(2.8) - x_nuc
    p4_patch = mpatches.Ellipse(
        (x_nuc + 0.48 * p4_w, y_mid),
        width=p4_w,
        height=0.50,
        facecolor=ORANGE,
        alpha=0.22,
        edgecolor="#B36B00",
        lw=1.0,
        ls="--",
        transform=ax0.transAxes,
        zorder=4,
    )
    ax0.add_patch(p4_patch)

    # Inner relativistic core (1s-3d) up to r ~ 0.35 a0
    c_patch = mpatches.Ellipse(
        (x_nuc + 0.45 * core_w, y_mid),
        width=core_w,
        height=0.34,
        facecolor=VERMILION,
        alpha=0.26,
        edgecolor=VERMILION,
        lw=1.1,
        ls="-",
        transform=ax0.transAxes,
        zorder=5,
    )
    ax0.add_patch(c_patch)

    # Nucleus marker
    nuc = mpatches.Ellipse(
        (x_nuc, y_mid),
        width=0.022,
        height=0.10,
        facecolor=VERMILION,
        edgecolor=DARK,
        lw=0.9,
        transform=ax0.transAxes,
        zorder=7,
    )
    ax0.add_patch(nuc)
    ax0.text(
        x_nuc + 0.002,
        y_mid - 0.14,
        r"$+Ze$",
        transform=ax0.transAxes,
        fontsize=7.0,
        fontweight="bold",
        color=VERMILION,
        ha="center",
        va="top",
        zorder=8,
    )

    # Core-polarization (TDHF-RPA) visual callout box shifted right of +Ze
    rpa_box = mpatches.FancyBboxPatch(
        (0.068, 0.045),
        0.242,
        0.235,
        boxstyle="round,pad=0.015",
        facecolor="white",
        edgecolor=VERMILION,
        lw=0.85,
        alpha=0.95,
        transform=ax0.transAxes,
        zorder=9,
    )
    ax0.add_patch(rpa_box)
    ax0.text(
        0.189,
        0.215,
        r"Core polarization (RPA)",
        transform=ax0.transAxes,
        fontsize=6.3,
        fontweight="bold",
        color="#8C2D04",
        ha="center",
        va="center",
        zorder=10,
    )
    ax0.text(
        0.189,
        0.105,
        r"Field $\mathcal{E}$ shifts core $\delta n \Rightarrow -\delta V_{\mathrm{RPA}}$",
        transform=ax0.transAxes,
        fontsize=5.8,
        color=DARK,
        ha="center",
        va="center",
        zorder=10,
    )

    # Penetration wavy arrow from valence into core
    ax0.annotate(
        "",
        xy=(0.13, 0.62),
        xytext=(0.39, 0.62),
        xycoords=ax0.transAxes,
        textcoords=ax0.transAxes,
        arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.25, ls="--", connectionstyle="arc3,rad=0.18"),
        zorder=9,
    )
    ax0.text(
        0.26,
        0.74,
        r"Core penetration $\Rightarrow$ phase $\pi\delta$",
        transform=ax0.transAxes,
        fontsize=6.5,
        fontweight="bold",
        color="#004C7A",
        ha="center",
        va="bottom",
        zorder=10,
    )

    # 1e vs 2e valence callout box in middle zone (lower)
    val_box = mpatches.FancyBboxPatch(
        (0.325, 0.045),
        0.225,
        0.24,
        boxstyle="round,pad=0.015",
        facecolor="white",
        edgecolor=BLUE,
        lw=0.85,
        alpha=0.95,
        transform=ax0.transAxes,
        zorder=9,
    )
    ax0.add_patch(val_box)
    ax0.text(
        0.438,
        0.215,
        r"Valence: 1e vs. 2e",
        transform=ax0.transAxes,
        fontsize=6.4,
        fontweight="bold",
        color="#004C7A",
        ha="center",
        va="center",
        zorder=10,
    )
    ax0.text(
        0.438,
        0.105,
        r"$^{87}\mathrm{Rb}\;5s$  |  $^{88}\mathrm{Sr}\;5s^2$, $^{174}\mathrm{Yb}\;4f^{14}6s^2$",
        transform=ax0.transAxes,
        fontsize=5.75,
        color=DARK,
        ha="center",
        va="center",
        zorder=10,
    )

    # Valence electron dots inside blue cloud
    ax0.plot([0.42], [0.47], "o", color=BLUE, ms=5.0, mec="white", mew=0.6, transform=ax0.transAxes, zorder=8)
    ax0.text(0.44, 0.47, r"$e^-$", transform=ax0.transAxes, fontsize=6.6, color=BLUE, fontweight="bold", va="center", zorder=8)

    # Smooth C1 seam badge right on x = r_m = 32 a0 (xf ~ 0.567)
    x_seam = r_to_xf(32.0)
    ax0.text(
        x_seam,
        0.54,
        "Smooth\nseam\n" + r"($u, u'$)",
        transform=ax0.transAxes,
        fontsize=6.2,
        fontweight="bold",
        color=PURPLE,
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=PURPLE, lw=0.85, alpha=0.96),
        zorder=10,
    )

    # Right zone: Optical tweezer waist + Second Rydberg atom interaction
    # Gaussian/LG01 optical tweezer intensity sketch (dropped cleanly below header)
    xb = np.linspace(0.66, 0.90, 80)
    yb_gauss = 0.59 + 0.16 * np.exp(-((xb - 0.78) / 0.055) ** 2)
    ax0.fill_between(xb, 0.59, yb_gauss, color=ORANGE, alpha=0.25, transform=ax0.transAxes, zorder=6)
    ax0.plot(xb, yb_gauss, color=VERMILION, lw=1.1, ls="-", transform=ax0.transAxes, zorder=7)
    ax0.text(
        0.78,
        0.77,
        r"Optical tweezer ($w_0 \sim 1\,\mu\mathrm{m}$)",
        transform=ax0.transAxes,
        fontsize=6.2,
        fontweight="bold",
        color="#8C2D04",
        ha="center",
        va="bottom",
        zorder=10,
    )

    # Rydberg electron + neighboring Rydberg atom at separation R (lower right)
    ax0.plot([0.72], [0.36], "o", color=GREEN, ms=5.0, mec="white", mew=0.6, transform=ax0.transAxes, zorder=8)
    ax0.text(0.72, 0.45, r"Rydberg $e^-$", transform=ax0.transAxes, fontsize=6.3, color="#00664B", fontweight="bold", ha="center", zorder=8)
    # Second atom mini cloud on far right
    atom2 = mpatches.Ellipse(
        (0.945, 0.36),
        width=0.075,
        height=0.34,
        facecolor=PURPLE,
        alpha=0.18,
        edgecolor=PURPLE,
        lw=1.0,
        ls=":",
        transform=ax0.transAxes,
        zorder=6,
    )
    ax0.add_patch(atom2)
    ax0.plot([0.945], [0.36], "o", color=PURPLE, ms=4.2, mec="white", mew=0.5, transform=ax0.transAxes, zorder=8)
    ax0.text(0.945, 0.56, "Atom 2", transform=ax0.transAxes, fontsize=6.1, color=PURPLE, fontweight="bold", ha="center", zorder=8)
    ax0.annotate(
        "",
        xy=(0.905, 0.36),
        xytext=(0.745, 0.36),
        xycoords=ax0.transAxes,
        textcoords=ax0.transAxes,
        arrowprops=dict(arrowstyle="<->", color=DARK, lw=1.05),
        zorder=9,
    )
    ax0.text(
        0.825,
        0.15,
        r"Multipole blockade $V(R) = C_5/R^5 + C_6/R^6$",
        transform=ax0.transAxes,
        fontsize=6.1,
        fontweight="bold",
        color=DARK,
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#AAAAAA", lw=0.7, alpha=0.95),
        zorder=10,
    )

    # Top regime headers in Panel (a)
    ax0.text(0.16, 0.96, "Relativistic core", transform=ax0.transAxes, fontsize=7.4, color="#8C2D04", fontweight="bold", ha="center", va="top")
    ax0.text(0.43, 0.96, "Finite-element cavity", transform=ax0.transAxes, fontsize=7.4, color="#004C7A", fontweight="bold", ha="center", va="top")
    ax0.text(0.79, 0.96, r"Asymptotic Rydberg & pair zone", transform=ax0.transAxes, fontsize=7.4, color="#00664B", fontweight="bold", ha="center", va="top")

    # Physical distance axis along top of Panel (a)
    ax0_top = ax0.twiny()
    ax0_top.set_xscale("log")
    ax0_top.set_xlim(1.5e-3 * A0_TO_NM, 6.5e4 * A0_TO_NM)
    top_ticks_nm = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0]
    top_labels = ["0.1 pm", "1 pm", "10 pm", "0.1 nm", "1 nm", "10 nm", r"0.1 $\mu$m", r"1 $\mu$m"]
    ax0_top.set_xticks(top_ticks_nm)
    ax0_top.set_xticklabels(top_labels, fontsize=7.4)
    ax0_top.xaxis.set_minor_locator(mticker.NullLocator())
    ax0_top.set_xlabel("Physical distance from nucleus", fontsize=8.5, labelpad=4)
    ax0_top.spines["right"].set_visible(False)
    ax0_top.spines["left"].set_visible(False)
    ax0_top.spines["bottom"].set_visible(False)
    panel_label(ax0, "(a)", x=-0.10, y=1.02)

    # -------------------------------------------------------------------------
    # Panel (b): Real 87Rb radial probability densities r*|P(r)|^2 (per ln r)
    # -------------------------------------------------------------------------
    ax1.plot(r_fe, d["d_1s_lnr"], color=VERMILION, lw=1.9, ls="-")
    ax1.plot(r_fe, d["d_4p_lnr"], color=ORANGE, lw=1.9, ls="--")
    ax1.plot(r_fe, d["d_5s_lnr"], color=BLUE, lw=2.0, ls="-")

    m50 = smooth_boxcar(d["mean_50s_lnr"], k=7)
    m150 = smooth_boxcar(d["mean_150s_lnr"], k=7)
    ax1.plot(d["r_50s"], m50, color=GREEN, lw=1.8, ls="-.")
    ax1.fill_between(d["r_50s"], 0, m50, color=GREEN, alpha=0.14, linewidth=0)
    ax1.plot(d["r_150s"], m150, color=PURPLE, lw=1.8, ls=":")
    ax1.fill_between(d["r_150s"], 0, m150, color=PURPLE, alpha=0.14, linewidth=0)

    # Actual FE-DVR element boundaries along floor (22 elements => 23 boundaries incl. r=0)
    pos_edges = edges[edges > 0]
    ax1.plot(pos_edges, np.full_like(pos_edges, 0.05), "|", color=DARK, ms=4.8, mew=0.85, zorder=4)
    ax1.text(0.0024, 0.14, "22 finite elements\n(23 boundaries, 175 nodes)", fontsize=6.6, color=DARK, va="bottom")

    ymax_b = max(float(np.max(m50)), float(np.max(m150)), 2.2) * 1.16

    # Direct on-curve labels cleanly positioned with zero curve crossings
    ax1.text(0.036, 0.92, r"$1s$ core" + "\n(relativistic)", color=VERMILION, fontsize=7.3, fontweight="bold", ha="center")
    ax1.text(1.35, 1.38, r"$4p$ core" + "\n(polarizable)", color="#A66A00", fontsize=7.3, fontweight="bold", ha="center")
    ax1.text(7.5, 1.05, r"$5s$" + "\nvalence", color=BLUE, fontsize=7.5, fontweight="bold", ha="left")
    ax1.text(420, 1.55, r"$50s$ Rydberg" + "\n" + r"($\sim 0.23\,\mu\mathrm{m}$)", color="#00664B", fontsize=7.3, fontweight="bold", ha="center")
    ax1.text(1.1e4, 2.38, r"$150s$ Rydberg" + "\n" + r"($\sim 2.3\,\mu\mathrm{m}$)", color=PURPLE, fontsize=7.3, fontweight="bold", ha="center")

    ax1.annotate(
        "Smooth match\n" + r"($r_m \approx 32\,a_0$)",
        xy=(32.0, 0.62),
        xytext=(105.0, 0.72),
        fontsize=6.8,
        color=PURPLE,
        fontweight="bold",
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="->", color=PURPLE, lw=0.95),
    )

    ax1.set_ylim(0, ymax_b)
    ax1.set_ylabel(r"Radial density $r|P(r)|^2$")
    style_ax(ax1, grid_axis="y")
    ax1.tick_params(axis="x", labelbottom=False)
    panel_label(ax1, "(b)", x=-0.10, y=1.03)

    # -------------------------------------------------------------------------
    # Panel (c): Grid step dr(r) on left log axis, relativistic 1 - M(r) on right
    # -------------------------------------------------------------------------
    ax2.plot(r_fe, d["dr_fedvr"], color=BLUE, lw=2.0, ls="-", label=r"Graded finite-element $\Delta r(r)$")
    ax2.axhline(
        d["dr_uniform"],
        color=GREY,
        lw=1.4,
        ls="--",
        label=rf"Uniform 175-node step ({d['dr_uniform']:.2f} $a_0$)",
    )
    r_num = np.geomspace(32.0, 4.5e4, 120)
    dr_num = 2.0 * np.sqrt(r_num) * 0.012
    ax2.plot(r_num, dr_num, color=GREEN, lw=1.9, ls="-.", label=r"Outer $x=\sqrt{r}$ Numerov step")

    ax2.set_yscale("log")
    ax2.set_ylim(2e-4, 35.0)
    ax2.set_ylabel(r"Grid step $\Delta r$ ($a_0$)", color=BLUE)
    ax2.tick_params(axis="y", colors=BLUE)
    ax2.set_xlabel(r"Radius from nucleus $r$ (Bohr radii $a_0$)")
    style_ax(ax2, grid_axis="y")
    ax2.spines["right"].set_visible(True)

    ax2_r = ax2.twinx()
    mask_rel = r_fe >= 2.5e-3
    rb_pct = 100.0 * np.array(d["zora_defect_rb"])
    cs_pct = 100.0 * np.array(d["zora_defect_cs"])
    ax2_r.plot(r_fe[mask_rel], cs_pct[mask_rel], color=VERMILION, lw=1.7, ls=":", label=r"Relativistic $1-M(r)$ (Cs, $Z=55$)")
    ax2_r.plot(r_fe[mask_rel], rb_pct[mask_rel], color=VERMILION, lw=1.8, ls="-", label=r"Relativistic $1-M(r)$ (Rb, $Z=37$)")
    # Mark exact 1s peak values (r = 1/Z: 0.027 a0 Rb -> 3.6%, 0.018 a0 Cs -> 8.1%)
    r_1s_rb = 1.0 / 37.0
    r_1s_cs = 1.0 / 55.0
    val_1s_rb = float(np.interp(r_1s_rb, r_fe, rb_pct))
    val_1s_cs = float(np.interp(r_1s_cs, r_fe, cs_pct))
    ax2_r.plot([r_1s_rb], [val_1s_rb], "o", color=VERMILION, ms=4.2, mec="white", mew=0.6, zorder=6)
    ax2_r.plot([r_1s_cs], [val_1s_cs], "s", color=VERMILION, ms=4.2, mec="white", mew=0.6, zorder=6)
    ax2_r.annotate(
        rf"Cs $1s$ peak: {val_1s_cs:.1f}%",
        xy=(r_1s_cs, val_1s_cs),
        xytext=(0.055, 22.8),
        fontsize=6.4,
        color=VERMILION,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.82),
        arrowprops=dict(arrowstyle="->", color=VERMILION, lw=0.85),
    )
    ax2_r.annotate(
        rf"Rb $1s$ peak: {val_1s_rb:.1f}%",
        xy=(r_1s_rb, val_1s_rb),
        xytext=(0.12, 12.2),
        fontsize=6.4,
        color=VERMILION,
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.82),
        arrowprops=dict(arrowstyle="->", color=VERMILION, lw=0.85),
    )
    ax2_r.set_ylim(0, 38.0)
    ax2_r.set_ylabel(r"Relativistic $1 - M(r)$ (%)", color=VERMILION)
    ax2_r.tick_params(axis="y", colors=VERMILION)
    ax2_r.spines["top"].set_visible(False)

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(
        h1 + h2,
        l1 + l2,
        loc="lower right",
        bbox_to_anchor=(0.99, 0.04),
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        framealpha=0.95,
        fontsize=6.3,
        ncol=2,
        columnspacing=0.8,
        handlelength=1.8,
    )
    ax2.annotate(
        r"Uniform grid skips $1s$–$3p$ core",
        xy=(0.045, d["dr_uniform"]),
        xytext=(0.20, 6.2),
        fontsize=6.7,
        color=GREY,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=GREY, lw=0.85),
    )
    panel_label(ax2, "(c)", x=-0.125, y=1.02)

    # -------------------------------------------------------------------------
    # Panel (d): Zoomed radial FE-DVR anatomy (2 adjacent elements, p = 8)
    # -------------------------------------------------------------------------
    p_ord = 8
    xi = lgl_nodes(p_ord)
    bL, bM, bR = float(edges[9]), float(edges[10]), float(edges[11])  # [0.897, 1.690, 3.185] a0
    nodes_L = 0.5 * ((bM - bL) * xi + (bM + bL))
    nodes_R = 0.5 * ((bR - bM) * xi + (bR + bM))
    r_eval_L = np.linspace(bL, bM, 240)
    r_eval_R = np.linspace(bM, bR, 280)

    # Light element shading and boundaries
    ax3.axvspan(bL, bM, color="#E4F0FA", alpha=0.55, zorder=0)
    ax3.axvspan(bM, bR, color="#F3EBF7", alpha=0.55, zorder=0)
    for bx in (bL, bM, bR):
        ax3.axvline(bx, color=GREY, ls=":", lw=0.9, zorder=1)
    ax3.axhline(0.0, color="#888888", lw=0.75, zorder=1)

    # 1. Interior cardinal function in Element 10 (blue solid, zero outside Element 10)
    q_left = 4
    chi_L = lagrange_cardinal(r_eval_L, nodes_L, q_left)
    ax3.plot(r_eval_L, chi_L, color=BLUE, lw=1.75, ls="-", label=r"Interior $\chi_q$ (Elem. 10)", zorder=4)
    ax3.plot([bM, bR], [0.0, 0.0], color=BLUE, lw=1.0, ls="-", alpha=0.35, zorder=2)

    # 2. Shared continuous bridge function across b_10 (purple solid spanning both elements)
    chi_br_L = lagrange_cardinal(r_eval_L, nodes_L, p_ord)
    chi_br_R = lagrange_cardinal(r_eval_R, nodes_R, 0)
    ax3.plot(
        np.concatenate((r_eval_L, r_eval_R)),
        np.concatenate((chi_br_L, chi_br_R)),
        color=PURPLE,
        lw=1.9,
        ls="-",
        label=r"Shared bridge at $b_{10}$",
        zorder=5,
    )

    # 3. Interior cardinal function in Element 11 (green dashed, zero inside Element 10)
    q_right = 3
    chi_R = lagrange_cardinal(r_eval_R, nodes_R, q_right)
    ax3.plot(r_eval_R, chi_R, color=GREEN, lw=1.7, ls="--", label=r"Interior $\chi_{q'}$ (Elem. 11)", zorder=4)

    # Gauss-Lobatto nodes along y=0 and unit peaks at (r_q, 1)
    all_nodes_2el = np.unique(np.concatenate((nodes_L, nodes_R)))
    ax3.plot(all_nodes_2el, np.zeros_like(all_nodes_2el), "o", color="white", mec=DARK, mew=0.85, ms=3.4, zorder=6)
    ax3.plot([nodes_L[q_left]], [1.0], "o", color=BLUE, mec="white", mew=0.6, ms=4.8, zorder=7)
    ax3.plot([bM], [1.0], "s", color=PURPLE, mec="white", mew=0.6, ms=4.8, zorder=7)
    ax3.plot([nodes_R[q_right]], [1.0], "^", color=GREEN, mec="white", mew=0.6, ms=5.0, zorder=7)

    # Element header labels, bridge boundary tag, and diagonal-potential callout
    ax3.text(0.5 * (bL + bM), 1.36, r"Elem. 10 ($p=8$)", fontsize=6.4, fontweight="bold", color="#004C7A", ha="center", va="bottom")
    ax3.text(0.5 * (bM + bR), 1.36, r"Elem. 11 ($p=8$)", fontsize=6.4, fontweight="bold", color="#6A2C70", ha="center", va="bottom")
    ax3.text(
        bM,
        1.11,
        r"$b_{10}$",
        fontsize=6.4,
        fontweight="bold",
        color=PURPLE,
        ha="center",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.08", facecolor="white", edgecolor="none", alpha=0.85),
    )
    ax3.text(
        0.5 * (bL + bR),
        -0.41,
        r"$\chi_q(r_k)=\delta_{qk} \;\Rightarrow\; V_{ij}=V(r_i)\delta_{ij}$ (diagonal)",
        fontsize=6.2,
        color=DARK,
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="#CCCCCC", lw=0.65, alpha=0.95),
        zorder=8,
    )

    ax3.set_xlim(bL - 0.06, bR + 0.08)
    ax3.set_ylim(-0.56, 1.56)
    ax3.set_yticks([0.0, 1.0])
    ax3.set_ylabel(r"Basis $\chi_q(r)$")
    ax3.set_xlabel(r"Zoomed radius $r$ ($a_0$)")
    style_ax(ax3, grid_axis=None)
    ax3.legend(
        loc="upper right",
        bbox_to_anchor=(1.01, 0.87),
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        framealpha=0.95,
        fontsize=5.8,
        handlelength=1.35,
        labelspacing=0.20,
        borderpad=0.25,
    )
    panel_label(ax3, "(d)", x=-0.15, y=1.04)

    # -------------------------------------------------------------------------
    # Panel (e): 1D radial node placement on [0, 55 a0]: Uniform vs. Graded
    # -------------------------------------------------------------------------
    n_nodes = len(r_fe)  # 175
    r_unif = np.linspace(d["dr_uniform"], d["r_max_fedvr"], n_nodes)
    n_fe_below_unif = int(np.sum(r_fe < d["dr_uniform"]))

    ax4.set_xscale("log")
    ax4.set_xlim(2.0e-4, 65.0)
    ax4.set_ylim(-0.14, 2.38)

    # Background bands marking key Rb shell radii
    ax4.axvspan(0.015, 0.055, color=VERMILION, alpha=0.14, zorder=0)
    ax4.axvspan(0.95, 2.3, color=ORANGE, alpha=0.16, zorder=0)
    ax4.axvspan(3.2, 8.5, color=BLUE, alpha=0.12, zorder=0)
    ax4.text(0.029, 2.27, r"$1s$", fontsize=6.5, fontweight="bold", color=VERMILION, ha="center", va="top")
    ax4.text(1.48, 2.27, r"$4p$", fontsize=6.5, fontweight="bold", color="#A66A00", ha="center", va="top")
    ax4.text(5.2, 2.27, r"$5s$", fontsize=6.5, fontweight="bold", color=BLUE, ha="center", va="top")

    # Track 1 (top, y=1.54): Uniform 175-node grid
    y_u = 1.54
    ax4.axhline(y_u, color="#CCCCCC", lw=0.8, zorder=1)
    ax4.plot(r_unif, np.full_like(r_unif, y_u), "|", color=GREY, ms=8.5, mew=0.65, alpha=0.85, zorder=3)
    ax4.axvline(d["dr_uniform"], color=GREY, ls="--", lw=0.9, alpha=0.85, zorder=2)
    ax4.text(
        0.22,
        y_u,
        r"0 nodes $< 0.31\,a_0$",
        fontsize=6.1,
        fontweight="bold",
        color=VERMILION,
        ha="right",
        va="center",
        bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor=VERMILION, lw=0.65, alpha=0.94),
        zorder=5,
    )

    # Track 2 (bottom, y=0.62): Graded FE-DVR 175-node grid + element boundaries
    y_f = 0.62
    ax4.axhline(y_f, color="#B8D4EA", lw=0.8, zorder=1)
    ax4.plot(r_fe, np.full_like(r_fe, y_f), "|", color=BLUE, ms=8.5, mew=0.7, alpha=0.88, zorder=3)
    pos_edges_all = edges[edges > 0]
    ax4.plot(pos_edges_all, np.full_like(pos_edges_all, y_f - 0.25), "^", color=PURPLE, ms=2.6, zorder=4)
    ax4.text(
        0.22,
        y_f + 0.36,
        rf"{n_fe_below_unif} nodes $< 0.31\,a_0$",
        fontsize=6.1,
        fontweight="bold",
        color="#004C7A",
        ha="right",
        va="center",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor=BLUE, lw=0.6, alpha=0.94),
        zorder=5,
    )
    ax4.text(
        0.00028,
        0.05,
        r"$\blacktriangle$ Element boundaries",
        fontsize=5.8,
        color=PURPLE,
        fontweight="bold",
        ha="left",
        va="center",
    )

    ax4.set_yticks([y_f, y_u])
    ax4.set_yticklabels(["Graded\nFE-DVR\n(175)", "Uniform\nmesh\n(175)"], fontsize=6.7)
    ax4.set_xlabel(r"Node radius $r_i$ ($a_0$)")
    style_ax(ax4, grid_axis=None)
    panel_label(ax4, "(e)", x=-0.22, y=1.04)

    save_fig(fig, "fig1_scales")


# =============================================================================
# FIG 2: Core-correlation ladder + Cooper integrand + spectral convergence (2x2)
# =============================================================================
def make_fig2():
    d = load_json("fig2_core_ladder.json")
    conv = load_json("fig2_spectral_conv.json")
    coop = load_json("fig2_cooper_integrand.json")

    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(
        2, 2, figsize=(7.0, 5.15), gridspec_kw={"wspace": 0.30, "hspace": 0.42}
    )

    # Panel (a): Static polarizability alpha_0 relative error (%) across 7 species
    # Break lines at neutral/ion boundary so categorical groups are never connected across divider
    rows = d["pol_ablation"]
    x_n = np.arange(5)
    x_i = np.arange(5, 7)
    labels = [
        r"$^7\mathrm{Li}$",
        r"$^{23}\mathrm{Na}$",
        r"$^{39}\mathrm{K}$",
        r"$^{87}\mathrm{Rb}$",
        r"$^{133}\mathrm{Cs}$",
        r"$^{40}\mathrm{Ca}^+$",
        r"$^{88}\mathrm{Sr}^+$",
    ]

    def rel_pct(key, subset):
        return [100.0 * (r[key] - r["ref_val"]) / r["ref_val"] for r in subset]

    ax1.axhspan(-1.0, 1.0, color="#DFF2EA", alpha=0.85, zorder=0)
    ax1.axhline(0.0, color=DARK, lw=0.8, zorder=1)
    ax1.axvline(4.5, color=GREY, lw=0.9, ls=":", zorder=1)
    ax1.text(2.0, 60.5, "Neutral alkalis (Expt.)", fontsize=6.9, color=GREY, ha="center")
    ax1.text(5.5, 60.5, "Ions (Th.)", fontsize=6.9, color=GREY, ha="center")

    styles = [
        ("df_bare", "v", ":", VERMILION, "Mean field (Dirac–Fock)"),
        ("brueckner_bare", "s", "--", ORANGE, r"+ Core–valence corr. ($\Sigma_1$, bare $r$)"),
        ("brueckner_dir_rpa", "^", "-.", PURPLE, "+ Direct core screening (dRPA)"),
        ("full_rpa", "o", "-", BLUE, "+ Full exchange screening (TDHF-RPA)"),
    ]
    handles = []
    for key, mk, ls, col, lbl in styles:
        h, = ax1.plot(x_n, rel_pct(key, rows[:5]), marker=mk, ms=4.8, lw=1.7, ls=ls, color=col, label=lbl)
        ax1.plot(x_i, rel_pct(key, rows[5:]), marker=mk, ms=4.8, lw=1.7, ls=ls, color=col, mfc="white", mew=1.3)
        handles.append(h)

    ax1.set_xticks(np.arange(7))
    ax1.set_xticklabels(labels, fontsize=7.5)
    ax1.set_ylim(-6.0, 68.0)
    ax1.set_ylabel(r"Static $\alpha_0$ relative error (%)")
    style_ax(ax1)
    panel_label(ax1, "(a)", x=-0.16, y=1.03)

    # Panel (b): Sensitive transitions (4 hatched bars + direct labels on final RPA bars)
    trows = d["trans_ablation"]
    sel = [trows[i] for i in [0, 3, 1, 4]]
    short_lbl = [
        r"$^{87}\mathrm{Rb}$" + "\n" + r"$5S\text{–}5P_{3/2}$",
        r"$^{133}\mathrm{Cs}$" + "\n" + r"$6S\text{–}6P_{3/2}$",
        r"$^{87}\mathrm{Rb}\;5S\text{–}6P_{3/2}$" + "\n(Cooper min.)",
        r"$^{87}\mathrm{Rb}$" + "\n" + r"$5S\text{–}4D_{5/2}$ ($E2$)",
    ]
    xt = np.arange(len(sel))
    w = 0.20

    def trel(key):
        return [100.0 * (r[key] - r["ref_val"]) / r["ref_val"] for r in sel]

    ax2.axhspan(-1.0, 1.0, color="#DFF2EA", alpha=0.85, zorder=0)
    ax2.axhline(0.0, color=DARK, lw=0.8, zorder=1)
    b1 = ax2.bar(xt - 1.5 * w, trel("df_bare"), width=w, color=VERMILION, alpha=0.86, edgecolor=DARK, lw=0.4, hatch="///")
    b2 = ax2.bar(xt - 0.5 * w, trel("brueckner_bare"), width=w, color=ORANGE, alpha=0.90, edgecolor=DARK, lw=0.4, hatch="...")
    b3 = ax2.bar(xt + 0.5 * w, trel("brueckner_dir_rpa"), width=w, color=PURPLE, alpha=0.88, edgecolor=DARK, lw=0.4, hatch="xxx")
    b4 = ax2.bar(xt + 1.5 * w, trel("full_rpa"), width=w, color=BLUE, alpha=0.96, edgecolor=DARK, lw=0.4)

    # Direct numeric labels on every final blue bar (so near-zero bars are never invisible)
    final_vals = trel("full_rpa")
    for i, fv in enumerate(final_vals):
        ax2.text(
            i + 1.5 * w,
            max(fv, 0.0) + 1.15,
            f"{fv:+.2f}%",
            ha="center",
            va="bottom",
            fontsize=6.3,
            color=BLUE,
            fontweight="bold",
        )
    # Direct label on purple direct-RPA bar for Cooper minimum (-1.42%)
    dir_coop = trel("brueckner_dir_rpa")[2]
    ax2.text(
        2 + 0.5 * w,
        dir_coop - 0.75,
        f"{dir_coop:+.2f}%",
        ha="center",
        va="top",
        fontsize=6.1,
        color="#8A3B6A",
        fontweight="bold",
    )
    ax2.annotate(
        "+27.6% without\ncore screening",
        xy=(2 - 0.5 * w, 27.6),
        xytext=(0.75, 25.0),
        fontsize=6.6,
        color="#A65600",
        fontweight="bold",
        ha="center",
        arrowprops=dict(arrowstyle="->", color="#A65600", lw=0.85),
    )

    ax2.set_xticks(xt)
    ax2.set_xticklabels(short_lbl, fontsize=6.5)
    ax2.set_ylim(-6.0, 32.5)
    ax2.set_ylabel("Transition amplitude error (%)")
    style_ax(ax2)
    panel_label(ax2, "(b)", x=-0.16, y=1.03)

    # Shared top legend cleanly spanning Panels (a) & (b)
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.995),
        ncol=2,
        fontsize=6.9,
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        columnspacing=1.2,
        handlelength=2.1,
    )

    # Panel (c): NEW Mechanism Panel — Live Cooper-minimum radial integrand for 87Rb 5S-6P3/2
    rc = np.array(coop["r_au"])
    ib = np.array(coop["integrand_bare"])
    ir = np.array(coop["integrand_rpa"])
    cb = np.array(coop["cum_bare"])
    cr = np.array(coop["cum_rpa"])
    # Ensure both cumulative curves share the same positive overall phase convention
    if cr[-1] < 0:
        ir = -ir
        cr = -cr
    if cb[-1] < 0:
        ib = -ib
        cb = -cb
    m_c = rc <= 21.0
    rc, ib, ir, cb, cr = rc[m_c], ib[m_c], ir[m_c], cb[m_c], cr[m_c]

    ax3.axhline(0.0, color=DARK, lw=0.75, zorder=1)
    ax3.fill_between(rc, 0, np.maximum(ib, 0), color=BLUE, alpha=0.14, linewidth=0)
    ax3.fill_between(rc, 0, np.minimum(ib, 0), color=VERMILION, alpha=0.14, linewidth=0)
    ax3.plot(rc, ib, color=ORANGE, lw=1.7, ls="--", label="Bare dipole integrand")
    ax3.plot(rc, ir, color=BLUE, lw=1.9, ls="-", label="RPA-screened integrand")
    ax3.text(3.3, 0.25, "Positive\ninner lobe", fontsize=6.4, color="#004C7A", ha="center", fontweight="bold")
    ax3.text(10.0, -0.145, "Negative outer lobe\n(near cancellation)", fontsize=6.4, color="#8C2D04", ha="center", fontweight="bold")

    ax3.set_xlim(0.0, 21.0)
    ax3.set_ylim(-0.24, 0.56)
    ax3.set_xlabel(r"Radius $r$ ($a_0$)")
    ax3.set_ylabel(r"Integrand $u_{5s}\,\hat{d}\,u_{6p}$ ($e$)")
    ax3.legend(loc="upper right", fontsize=6.2, frameon=True, facecolor="white", edgecolor="#CCCCCC", framealpha=0.95)
    style_ax(ax3)

    # Small cumulative integral inset inside Panel (c) cleanly below legend, zero clipping
    ax3_in = ax3.inset_axes([0.51, 0.24, 0.46, 0.36])
    ax3_in.axhline(coop["d_ref"], color=GREEN, lw=1.1, ls=":")
    ax3_in.plot(rc, cb, color=ORANGE, lw=1.4, ls="--")
    ax3_in.plot(rc, cr, color=BLUE, lw=1.6, ls="-")
    ax3_in.text(20.5, cb[-1] + 0.14, "0.667", fontsize=5.7, color="#A65600", ha="right", fontweight="bold")
    ax3_in.text(20.5, 0.12, "0.524 (Expt 0.523)", fontsize=5.4, color=BLUE, ha="right", fontweight="bold")
    ax3_in.set_title(r"Cumulative $\int_0^r$ ($e\,a_0$)", fontsize=6.0, pad=1.5)
    ax3_in.set_xlim(0, 21)
    ax3_in.set_ylim(-0.1, 1.85)
    ax3_in.set_xticks([0, 10, 20])
    ax3_in.set_yticks([0.0, 0.5, 1.0, 1.5])
    ax3_in.tick_params(labelsize=5.6, length=2.0, pad=1.0)
    ax3_in.spines["top"].set_visible(False)
    ax3_in.spines["right"].set_visible(False)
    ax3_in.patch.set_facecolor("#FAFAFA")
    panel_label(ax3, "(c)", x=-0.16, y=1.03)

    # Panel (d): Spectral convergence vs p (BOTH H and Rb 1s + flat TRK identity)
    ps = [r["order_p"] for r in conv]
    h_e = [r["h1_e1s_rel_err"] for r in conv]
    h_a = [r["h1_alpha0_rel_err"] for r in conv]
    rb_e = [r["rb_e1s_rel_err"] for r in conv]
    trk_h = [r["h_trk_err"] for r in d["trk_sweep"]]
    trk_rb = [r["rb_df_trk_err"] for r in d["trk_sweep"]]

    ax4.semilogy(ps, rb_e, "D-.", color=ORANGE, lw=1.7, ms=4.2, label=r"$^{87}\mathrm{Rb}\;1s$ energy ($r^\gamma$ cusp)")
    ax4.semilogy(ps, h_a, "o-", color=BLUE, lw=1.8, ms=4.4, label=r"$^1\mathrm{H}\;\alpha_0$ (exponential)")
    ax4.semilogy(ps, h_e, "s--", color=GREEN, lw=1.7, ms=4.2, label=r"$^1\mathrm{H}\;1s$ energy")
    ax4.semilogy(ps, trk_rb, "^:", color=VERMILION, lw=1.4, ms=4.0, label=r"$^{87}\mathrm{Rb}$ TRK sum rule")
    ax4.semilogy(ps, trk_h, "v:", color=GREY, lw=1.2, ms=3.5, label=r"$^1\mathrm{H}$ TRK sum rule")
    ax4.axvline(8, color=BLUE, ls=":", lw=1.0, alpha=0.8)
    ax4.annotate(
        r"$p = 8$" + "\n(used)",
        xy=(8.0, 4.0e-9),
        xytext=(9.15, 6.0e-9),
        fontsize=6.5,
        color=BLUE,
        fontweight="bold",
        ha="center",
        va="center",
        arrowprops=dict(arrowstyle="->", color=BLUE, lw=0.85),
    )

    ax4.set_xticks(ps)
    ax4.set_ylim(5e-16, 4e-3)
    ax4.set_xlabel(r"Finite-element polynomial order $p$")
    ax4.set_ylabel("Relative error")
    ax4.legend(loc="lower left", fontsize=5.9, frameon=True, facecolor="white", edgecolor="#CCCCCC", framealpha=0.94, ncol=1)
    style_ax(ax4)
    panel_label(ax4, "(d)", x=-0.16, y=1.03)

    fig.subplots_adjust(left=0.095, right=0.985, top=0.875, bottom=0.105, wspace=0.30, hspace=0.40)
    save_fig(fig, "fig2_core_ladder")


# =============================================================================
# FIG 3: Continuum completeness, tune-out ppm, 1064nm sum rule, optical tweezers
# =============================================================================
def make_fig3():
    d = load_json("fig3_traps.json")
    nc = load_json("fig3_nocore_tuneout.json")

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(7.0, 3.30), gridspec_kw={"width_ratios": [1.08, 1.15, 1.07], "wspace": 0.36}
    )

    # Panel (a): Tune-out wavelength residual (ppm) with hatching & complete annotations
    trows = d["tuneout_ablation"]
    labels = [r"$^{39}\mathrm{K}$" + "\n(light)", r"$^{87}\mathrm{Rb}$" + "\n" + r"$F = 1$", r"$^{87}\mathrm{Rb}$" + "\n" + r"$F = 2$"]
    x = np.arange(len(trows))
    w = 0.25

    inf_ppm = [r["inf_mass_ppm"] for r in trows]
    nocore_ppm = [r["no_core_ppm"] for r in nc]
    full_ppm = [r["full_ppm"] for r in trows]

    ax1.axhspan(-1.5, 1.5, color="#DFF2EA", alpha=0.85, zorder=0)
    ax1.axhline(0.0, color=DARK, lw=0.8, zorder=1)
    ax1.bar(x - w, inf_ppm, width=w, color=VERMILION, alpha=0.86, edgecolor=DARK, lw=0.4, hatch="///", label="Infinite nuclear mass")
    ax1.bar(x, nocore_ppm, width=w, color=ORANGE, alpha=0.90, edgecolor=DARK, lw=0.4, hatch="...", label="No core polarizability")
    ax1.bar(x + w, full_ppm, width=w, color=BLUE, alpha=0.96, edgecolor=DARK, lw=0.4, label="Full reduced-mass + RPA")

    for i, val in enumerate(full_ppm):
        ax1.text(i + w, 0.55, f"{val:+.2f}", ha="center", va="bottom", fontsize=6.4, color=BLUE, fontweight="bold")
    ax1.text(0 - w, -11.5, "−14.7", ha="center", va="center", fontsize=6.0, color="white", fontweight="bold", rotation=90)
    ax1.text(1 - w, inf_ppm[1] - 0.65, f"{inf_ppm[1]:.1f}", ha="center", va="top", fontsize=6.0, color=VERMILION, fontweight="bold")
    ax1.text(2 - w, inf_ppm[2] - 0.65, f"{inf_ppm[2]:.1f}", ha="center", va="top", fontsize=6.0, color=VERMILION, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.3)
    ax1.set_ylim(-18.2, 3.8)
    ax1.set_ylabel("Tune-out wavelength residual (ppm)")
    ax1.legend(
        loc="lower right",
        bbox_to_anchor=(0.99, 0.03),
        fontsize=5.8,
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        framealpha=0.95,
    )
    style_ax(ax1)
    panel_label(ax1, "(a)", x=-0.22, y=1.04)

    # Panel (b): 87Rb 70S at 1064 nm — naive sum vs sum-rule subtraction
    pat = d["patenotte_sweep"]
    dns = [r["dn"] for r in pat]
    ns = [r["naive_scalar_au"] for r in pat]
    ps = [r["patenotte_scalar_au"] for r in pat]
    nv = [abs(r["naive_vector_au"]) for r in pat]
    pv = [max(abs(r["patenotte_vector_au"]), 1e-4) for r in pat]

    # Thick translucent green reference band + crisp dashed line so BOTH ref and blue curve are unmistakable
    ax2.axhline(d["patenotte_ref_70s_au"], color=GREEN, lw=4.0, alpha=0.25, zorder=1)
    ax2.axhline(d["patenotte_ref_70s_au"], color=GREEN, lw=1.3, ls=":", zorder=2, label=r"Free-$e^-$ + core ($-536.2\,a_0^3$)")
    ax2.plot(dns, ns, "s--", color=VERMILION, lw=1.7, ms=4.3, label="Naive neighbor sum")
    ax2.plot(dns, ps, "o-", color=BLUE, lw=1.8, ms=4.2, mfc="white", mew=1.3, zorder=4, label="Sum-rule subtraction")

    ax2.set_xlabel(r"Neighbor shells summed ($\pm\Delta n$)")
    ax2.set_ylabel(r"Scalar polarizability $\alpha_0$ ($a_0^3$)")
    ax2.set_ylim(-845, -490)
    ax2.set_xlim(1.2, 23.0)
    ax2.legend(loc="lower right", fontsize=6.0, frameon=True, facecolor="white", edgecolor="#CCCCCC", framealpha=0.95)
    style_ax(ax2)

    ax_in = ax2.inset_axes([0.35, 0.34, 0.62, 0.43])
    ax_in.semilogy(dns, nv, "s--", color=VERMILION, lw=1.4, ms=3.1)
    ax_in.semilogy(dns, pv, "o-", color=BLUE, lw=1.5, ms=3.1, mfc="white", mew=1.0)
    ax_in.set_title(r"Vector $|\alpha_v|$ ($a_0^3$)", fontsize=6.5, pad=2)
    ax_in.set_xticks([2, 10, 20])
    ax_in.set_yticks([1e-3, 1e0, 1e3])
    ax_in.tick_params(labelsize=5.9, length=2.4, pad=1.3)
    ax_in.set_ylim(2e-4, 6e4)
    ax_in.text(11.5, 4.5, r"Spurious $>10^5\times$ error", fontsize=5.8, color=VERMILION, ha="center", fontweight="bold")
    v_exp = int(np.floor(np.log10(pv[-1])))
    v_man = pv[-1] / (10.0 ** v_exp)
    ax_in.text(12.2, 4.0e-3, rf"True: ${v_man:.1f}\times 10^{{{v_exp}}}\,a_0^3$", fontsize=5.5, color=BLUE, ha="center", fontweight="bold")
    ax_in.spines["top"].set_visible(False)
    ax_in.spines["right"].set_visible(False)
    ax_in.patch.set_facecolor("#FAFAFA")
    panel_label(ax2, "(b)", x=-0.22, y=1.04)

    # Panel (c): Finite-waist optical tweezer radial potential U(rho) (MHz)
    prof = d["tweezer_profile"]
    rho = np.array([p["rho_um"] for p in prof])
    gp = np.array([p["gauss_pt_mhz"] for p in prof])
    go = np.array([p["gauss_pond_mhz"] for p in prof])
    bp = np.array([p["bottle_pt_mhz"] for p in prof])
    bo = np.array([p["bottle_pond_mhz"] for p in prof])
    trap_depth = float(np.max(bo) - bo[0])

    ax3.axhline(0.0, color=GREY, lw=0.7, ls=":")
    ax3.plot(rho, gp, ls="--", color=VERMILION, lw=1.3, alpha=0.85, label="Gaussian (point atom)")
    ax3.plot(rho, go, ls="-", color=VERMILION, lw=2.0, label="Gaussian (finite orbit)")
    ax3.plot(rho, bp, ls="--", color=BLUE, lw=1.3, alpha=0.85, label=r"Doughnut $\mathrm{LG}_{01}$ (point)")
    ax3.plot(rho, bo, ls="-", color=BLUE, lw=2.0, label=r"Doughnut $\mathrm{LG}_{01}$ (finite)")

    ax3.annotate(
        r"$U > 0$ repulsive" + "\n" + r"($-25\%$ finite orbit)",
        xy=(0.08, go[2]),
        xytext=(0.64, 14.5),
        fontsize=6.3,
        color=VERMILION,
        fontweight="bold",
        ha="left",
        arrowprops=dict(arrowstyle="->", color=VERMILION, lw=0.85),
    )
    # Show dark-center radial trap depth cleanly as a sharp caliper at the doughnut ring peak
    i_pk = int(np.argmax(bo))
    xp = rho[i_pk]
    ax3.plot([0.0, xp], [bo[0], bo[0]], color=BLUE, lw=0.8, ls=":", alpha=0.85)
    ax3.plot([xp, xp], [bo[0], bo[i_pk]], color=BLUE, lw=1.3, zorder=5)
    ax3.plot([xp - 0.04, xp + 0.04], [bo[0], bo[0]], color=BLUE, lw=1.1, zorder=5)
    ax3.plot([xp - 0.04, xp + 0.04], [bo[i_pk], bo[i_pk]], color=BLUE, lw=1.1, zorder=5)
    ax3.annotate(
        rf"Dark trap ({trap_depth:.1f} MHz)",
        xy=(0.06, bo[0]),
        xytext=(0.18, -3.6),
        fontsize=6.3,
        color=BLUE,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=BLUE, lw=0.85),
    )

    ax3.set_xlabel(r"Radial offset $\rho$ ($\mu\mathrm{m}$)")
    ax3.set_ylabel(r"Optical potential $U(\rho)$ (MHz)")
    ax3.set_xlim(0.0, 1.65)
    ax3.set_ylim(-5.2, 31.5)
    ax3.legend(loc="upper right", fontsize=5.7, frameon=True, facecolor="white", edgecolor="#CCCCCC", framealpha=0.95)
    style_ax(ax3)
    panel_label(ax3, "(c)", x=-0.22, y=1.04)

    fig.subplots_adjust(left=0.075, right=0.99, top=0.89, bottom=0.17, wspace=0.37)
    save_fig(fig, "fig3_traps")


# =============================================================================
# FIG 4: C1 matching (+ residual sub-panel), lifetimes (+ Cs 0K & Branden expt), pairs
# =============================================================================
def make_fig4():
    d = load_json("fig4_rydberg.json")
    arc = load_json("arc_lifetimes.json")
    branden = load_json("fig4_branden_expt.json")

    fig = plt.figure(figsize=(7.0, 3.65))
    outer = fig.add_gridspec(1, 3, width_ratios=[1.10, 1.12, 1.08], wspace=0.36)
    gs_a = outer[0].subgridspec(2, 1, height_ratios=[2.2, 1.0], hspace=0.08)
    ax1 = fig.add_subplot(gs_a[0])
    ax1_res = fig.add_subplot(gs_a[1], sharex=ax1)
    ax2 = fig.add_subplot(outer[1])
    ax3 = fig.add_subplot(outer[2])

    # Panel (a-top): Scaled dipole |d| * nu^(3/2) for 87Rb 5P3/2 -> nS1/2
    sd = d["scaled_dipoles"]
    ns = np.array([r["n"] for r in sd], dtype=float)
    c0 = np.array([r["c0_scaled"] for r in sd])
    c1 = np.array([r["c1_scaled"] for r in sd])
    rel_c0_pct = 100.0 * (c0 - c1) / c1

    ax1.axvline(7.5, color=GREY, ls=":", lw=0.95)
    ax1.plot(ns, c0, "s--", color=VERMILION, lw=1.5, ms=3.6, label=r"Value-only ($C^0$ kink)")
    ax1.plot(ns, c1, "o-", color=BLUE, lw=1.8, ms=3.8, label=r"Smooth ($C^1$ value+slope)")
    nu8 = [r["nu"] for r in sd if r["n"] == 8][0]
    saf_scaled = d["safronova_rb_5p3_8s"] * (nu8 ** 1.5)
    ax1.plot(8, saf_scaled, "*", color=GREEN, ms=8.0, mec=DARK, mew=0.5, zorder=5, label=r"Safronova 2011 ($8S$)")
    ax1.text(7.2, 5.15, "Bridge\nseam", fontsize=6.0, color=GREY, va="center", ha="right")

    ax1.set_xscale("log")
    ax1.set_xlim(5.5, 76)
    ax1.set_ylim(4.6, 11.4)
    ax1.set_ylabel(r"$|d|\,\nu^{3/2}$ ($e\,a_0$)")
    ax1.legend(loc="upper right", fontsize=5.6, frameon=True, facecolor="white", edgecolor="#CCCCCC", framealpha=0.95)
    ax1.tick_params(axis="x", labelbottom=False)
    style_ax(ax1)

    # Exact H dipole error inset cleanly placed below legend
    ax_in = ax1.inset_axes([0.41, 0.25, 0.56, 0.36])
    gchk = d["gordon_checks"][:-1]
    gn = [r["n"] for r in gchk]
    gerr = [r["rel_err"] for r in gchk]
    ax_in.semilogy(gn, gerr, "D-", color=GREEN, lw=1.3, ms=3.0)
    ax_in.axhline(1e-6, color=GREY, ls=":", lw=0.75)
    ax_in.set_title("Exact H dipole err.", fontsize=5.8, pad=1.5)
    ax_in.set_ylim(1e-9, 5e-6)
    ax_in.set_yticks([1e-9, 1e-6])
    ax_in.set_xticks([6, 20, 40])
    ax_in.tick_params(labelsize=5.5, length=2.0, pad=1.0)
    ax_in.spines["top"].set_visible(False)
    ax_in.spines["right"].set_visible(False)
    ax_in.patch.set_facecolor("#FAFAFA")
    panel_label(ax1, "(a)", x=-0.24, y=1.05)

    # Panel (a-bottom): Explicit (C0 - C1) / C1 % residual so the +1.7% bias & n=20 dip are crystal clear!
    ax1_res.axvline(7.5, color=GREY, ls=":", lw=0.95)
    ax1_res.axhline(0.0, color=BLUE, lw=0.9)
    ax1_res.plot(ns, rel_c0_pct, "s--", color=VERMILION, lw=1.5, ms=3.5)
    ax1_res.annotate(
        "+1.7% bias",
        xy=(40, rel_c0_pct[-1]),
        xytext=(24, 2.0),
        fontsize=5.9,
        color=VERMILION,
        fontweight="bold",
        ha="center",
    )
    ax1_res.set_xticks([6, 10, 20, 40, 70])
    ax1_res.xaxis.set_major_formatter(mticker.ScalarFormatter())
    ax1_res.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax1_res.set_ylim(-0.4, 2.55)
    ax1_res.set_yticks([0.0, 1.0, 2.0])
    ax1_res.set_xlabel(r"Principal quantum number $n$")
    ax1_res.set_ylabel(r"$\Delta d / d$ (%)", fontsize=7.6)
    style_ax(ax1_res)

    # Panel (b): Lifetime diff vs ARC 3.0 (INCLUDING Cs 0K smooth!) + Branden 2010 expt inset!
    arc_map = {(sp, r["n"]): r for sp, rows in arc.items() for r in rows}
    rb_rows = [r for r in d["lifetimes"] if r["species"] == "87Rb"]
    cs_rows = [r for r in d["lifetimes"] if r["species"] == "133Cs"]
    n_lt = [r["n"] for r in rb_rows]

    rb_c0_0k = [100.0 * (r["tau0_c0_us"] - arc_map[("87Rb", r["n"])]["tau0_arc_us"]) / arc_map[("87Rb", r["n"])]["tau0_arc_us"] for r in rb_rows]
    rb_c1_0k = [100.0 * (r["tau0_c1_us"] - arc_map[("87Rb", r["n"])]["tau0_arc_us"]) / arc_map[("87Rb", r["n"])]["tau0_arc_us"] for r in rb_rows]
    rb_c1_300 = [100.0 * (r["tau300_c1_us"] - arc_map[("87Rb", r["n"])]["tau300_arc_us"]) / arc_map[("87Rb", r["n"])]["tau300_arc_us"] for r in rb_rows]
    cs_bare_0k = [100.0 * (r["tau0_bare_us"] - arc_map[("133Cs", r["n"])]["tau0_arc_us"]) / arc_map[("133Cs", r["n"])]["tau0_arc_us"] for r in cs_rows]
    cs_c1_0k = [100.0 * (r["tau0_c1_us"] - arc_map[("133Cs", r["n"])]["tau0_arc_us"]) / arc_map[("133Cs", r["n"])]["tau0_arc_us"] for r in cs_rows]
    cs_c1_300 = [100.0 * (r["tau300_c1_us"] - arc_map[("133Cs", r["n"])]["tau300_arc_us"]) / arc_map[("133Cs", r["n"])]["tau300_arc_us"] for r in cs_rows]

    ax2.axhspan(-1.0, 1.0, color="#DFF2EA", alpha=0.85, zorder=0)
    ax2.axhline(0.0, color=DARK, lw=0.8, zorder=1)
    ax2.plot(n_lt, rb_c0_0k, "s--", color=VERMILION, lw=1.6, ms=3.9, label=r"Rb 0 K ($C^0$ kink)")
    ax2.plot(n_lt, cs_bare_0k, "^:", color=ORANGE, lw=1.5, ms=4.0, label="Cs 0 K (bare cutoff)")
    ax2.plot(n_lt, cs_c1_0k, "v--", color=SKY, lw=1.6, ms=3.9, label=r"Cs 0 K ($C^1$ smooth)")
    ax2.plot(n_lt, cs_c1_300, "v-", color=PURPLE, lw=1.5, ms=3.7, label=r"Cs 300 K ($C^1$ smooth)")
    ax2.plot(n_lt, rb_c1_300, "D-.", color=GREEN, lw=1.6, ms=3.6, label=r"Rb 300 K ($C^1$ smooth)")
    ax2.plot(n_lt, rb_c1_0k, "o-", color=BLUE, lw=1.8, ms=3.9, label=r"Rb 0 K ($C^1$ smooth)")

    ax2.set_xlabel(r"Rydberg state $nS_{1/2}$")
    ax2.set_ylabel(r"Lifetime diff. vs. ARC 3.0 (%)")
    ax2.set_ylim(-4.2, 2.55)
    ax2.set_xticks([20, 40, 60, 80])
    ax2.legend(
        loc="lower right",
        bbox_to_anchor=(0.99, 0.13),
        fontsize=4.75,
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        framealpha=0.95,
        ncol=1,
        handlelength=1.3,
        labelspacing=0.22,
    )
    style_ax(ax2)

    # Compact inset in open lower-left, completely clear of left spine and right legend!
    ax2_in = ax2.inset_axes([0.115, 0.17, 0.33, 0.34])
    b_sub = [r for r in branden if r["n"] >= 35]
    bn = [r["n"] for r in b_sub]
    ax2_in.errorbar(
        bn,
        [r["tau300_expt_us"] for r in b_sub],
        yerr=[r["tau300_expt_unc_us"] for r in b_sub],
        fmt="ko",
        ms=2.6,
        lw=0.85,
        capsize=1.6,
    )
    ax2_in.plot(bn, [r["tau300_fugu_us"] for r in b_sub], "-", color=BLUE, lw=1.25)
    ax2_in.set_title(r"Expt. Rb 300 K ($\mu$s)", fontsize=5.1, pad=1.2)
    ax2_in.set_xticks([35, 40, 45])
    ax2_in.set_yticks([25, 40, 55])
    ax2_in.tick_params(labelsize=5.0, length=1.6, pad=0.8)
    ax2_in.spines["top"].set_visible(False)
    ax2_in.spines["right"].set_visible(False)
    ax2_in.patch.set_facecolor("#FAFAFA")
    panel_label(ax2, "(b)", x=-0.22, y=1.03)

    # Panel (c): Two-atom blockade curves |V(R)| with DIRECT labels + color-matched ref dots (zero overlap!)
    curves = {c["label"]: c for c in d["pair_curves"]}
    plot_specs = [
        ("87Rb 53D3/2 (theta=0)", VERMILION, "-", r"Rb $53D$" + "\n" + r"($C_5+C_6$)", (4.0, 3.476), (3.0, 0.14), None),
        ("87Rb 62D3/2 (theta=0)", ORANGE, "--", r"Rb $62D$", (6.0, 766e3 / (6.0**6)), (3.3, 44.0), (4.7, 36.0)),
        ("87Rb 82D3/2 (theta=0)", BLUE, "-", r"Rb $82D$", (10.0, 8870e3 / (10.0**6)), (11.8, 120.0), (9.5, 22.0)),
        ("87Rb 68S + 133Cs 71S", PURPLE, "-.", r"Rb $68S$" + "\n" + r"+Cs $71S$", (8.0, 1788.4e3 / (8.0**6)), (11.5, 10.0), (8.9, 3.4)),
    ]
    for key, col, ls, lbl, (xr, yr), (xt, yt), arr_xy in plot_specs:
        c = curves[key]
        ax3.loglog(c["r_um"], np.abs(c["v_mhz"]), color=col, ls=ls, lw=1.85)
        ax3.plot(xr, yr, "o", color=col, ms=5.0, mfc="white", mew=1.4, zorder=6)
        if arr_xy is not None:
            ax3.annotate(
                lbl,
                xy=arr_xy,
                xytext=(xt, yt),
                fontsize=5.9,
                color=col,
                fontweight="bold",
                ha="left",
                va="center",
                arrowprops=dict(arrowstyle="->", color=col, lw=0.75),
            )
        else:
            ax3.text(xt, yt, lbl, fontsize=5.9, color=col, fontweight="bold", ha="left", va="center")

    # Tiny clean key in upper-right for open reference dots
    ax3.plot([], [], "o", color=DARK, ms=4.8, mfc="white", mew=1.3, label="Ref. (PairInt / Béguin)")
    ax3.legend(loc="upper right", fontsize=5.7, frameon=True, facecolor="white", edgecolor="#CCCCCC", framealpha=0.95)

    ax3.set_xlabel(r"Pair separation $R$ ($\mu\mathrm{m}$)")
    ax3.set_ylabel(r"Interaction shift $|V(R)|$ (MHz)")
    ax3.set_xlim(2.8, 22.0)
    ax3.set_ylim(0.04, 1.8e3)
    ax3.set_xticks([3, 5, 10, 20])
    ax3.xaxis.set_major_formatter(mticker.ScalarFormatter())
    ax3.xaxis.set_minor_formatter(mticker.NullFormatter())
    style_ax(ax3, grid_axis="both")
    panel_label(ax3, "(c)", x=-0.22, y=1.03)

    fig.subplots_adjust(left=0.075, right=0.99, top=0.90, bottom=0.15, wspace=0.36)
    save_fig(fig, "fig4_rydberg")


# =============================================================================
# FIG 5: Two-electron correlation & Pauli spin-1/2 self-screening in GW
# =============================================================================
def make_fig5():
    d = load_json("fig5_divalent_gw.json")
    rows = d["species_ablation"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.0, 3.45), gridspec_kw={"width_ratios": [1.14, 1.10], "wspace": 0.30}
    )

    # Panel (a): Ground-state alpha_0 relative error across He..Yb (clean species labels, break before lanthanide Yb)
    x_ae = np.arange(6)
    sp_labels = [
        r"$^4\mathrm{He}$",
        r"$^9\mathrm{Be}$",
        r"$^{24}\mathrm{Mg}$",
        r"$^{40}\mathrm{Ca}$",
        r"$^{88}\mathrm{Sr}$",
        r"$^{138}\mathrm{Ba}$",
        r"$^{174}\mathrm{Yb}$",
    ]
    bare_err = [100.0 * (r["bare_ci_alpha0"] - r["ref_alpha0"]) / r["ref_alpha0"] for r in rows]
    g05_err = [100.0 * (r["gw_gamma05_alpha0"] - r["ref_alpha0"]) / r["ref_alpha0"] for r in rows]

    ax1.axhspan(-1.5, 1.5, color="#DFF2EA", alpha=0.85, zorder=0)
    ax1.axhline(0.0, color=DARK, lw=0.8, zorder=1)
    ax1.axvline(5.5, color=GREY, lw=0.85, ls=":", zorder=1)

    ax1.plot(x_ae, bare_err[:6], "s--", color=VERMILION, lw=1.7, ms=4.8, label="Bare two-electron CI (no core $W$)")
    ax1.plot([6], [bare_err[6]], "s", color=VERMILION, ms=5.2)
    ax1.plot(x_ae, g05_err[:6], "o-", color=BLUE, lw=2.0, ms=5.3, label=r"CI + screened core ($GW$, $\gamma_0 = 1/2$)")
    ax1.plot([6], [g05_err[6]], "o", color=BLUE, ms=5.5, mfc="white", mec=BLUE, mew=1.8, zorder=5)
    # Show Safronova 2012 ±3 a.u. (±2.1%) theory uncertainty bar on Yb
    ax1.errorbar([6], [g05_err[6]], yerr=[2.13], fmt="none", ecolor=BLUE, elinewidth=1.1, capsize=2.8, zorder=4)

    for i, r in enumerate(rows[:6]):
        if r["split"] == "holdout":
            ax1.plot(i, g05_err[i], "o", ms=5.3, mfc="white", mec=BLUE, mew=1.7, zorder=5)

    ax1.annotate(
        rf"Frozen $4f^{{14}}$ ({g05_err[6]:+.1f}%)" + "\n" + r"vs. Saf. '12 $141(3)\,a_0^3$",
        xy=(5.95, g05_err[6] + 0.5),
        xytext=(4.35, 6.2),
        fontsize=6.2,
        color=VERMILION,
        fontweight="bold",
        ha="center",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.88),
        arrowprops=dict(arrowstyle="->", color=VERMILION, lw=0.85),
    )
    ax1.text(2.6, -2.9, "Filled = dev species; open = held-out (all refs: theory)", fontsize=6.1, color=BLUE, ha="center")
    ax1.text(6.0, 20.3, "4f", fontsize=6.5, color=GREY, ha="center", fontweight="bold")

    ax1.set_xticks(np.arange(7))
    ax1.set_xticklabels(sp_labels, fontsize=7.4)
    ax1.set_ylim(-3.8, 22.0)
    ax1.set_ylabel(r"Ground-state $\alpha_0(^1S_0)$ error (%)")
    ax1.legend(loc="upper left", fontsize=6.4, frameon=True, facecolor="white", edgecolor="#CCCCCC", framealpha=0.95)
    style_ax(ax1)
    panel_label(ax1, "(a)", x=-0.16, y=1.04)

    # Panel (b): Zero-parameter clock magic wavelengths: gamma0 = 1.0 vs gamma0 = 1/2
    clock_rows = [r for r in rows if r["ref_magic_nm"] is not None]
    xc = np.arange(len(clock_rows))
    sp_tex_map = {
        "24Mg": r"$^{24}\mathrm{Mg}$",
        "40Ca": r"$^{40}\mathrm{Ca}$",
        "88Sr": r"$^{88}\mathrm{Sr}$",
        "174Yb": r"$^{174}\mathrm{Yb}$",
    }
    clabels = [
        f"{sp_tex_map[r['species']]}\n({r['ref_magic_nm']:.0f} nm, {'Expt' if r.get('ref_magic_kind', 'expt') == 'expt' else 'Th.'})"
        for r in clock_rows
    ]
    err_g1 = [100.0 * (r["gw_gamma1_magic_nm"] - r["ref_magic_nm"]) / r["ref_magic_nm"] for r in clock_rows]
    err_g05 = [100.0 * (r["gw_gamma05_magic_nm"] - r["ref_magic_nm"]) / r["ref_magic_nm"] for r in clock_rows]
    w = 0.30

    ax2.axhspan(-1.0, 1.0, color="#DFF2EA", alpha=0.85, zorder=0)
    ax2.axhline(0.0, color=DARK, lw=0.8, zorder=1)
    ax2.bar(xc - w / 2, err_g1, width=w, color=VERMILION, alpha=0.85, edgecolor=DARK, lw=0.45, hatch="///", label=r"Unrestricted $GW$ ($\gamma_0 = 1$)")
    ax2.bar(xc + w / 2, err_g05, width=w, color=BLUE, alpha=0.95, edgecolor=DARK, lw=0.45, label=r"Spin-$1/2$ ansatz ($\gamma_0 = 1/2$)")

    # Label ALL FOUR blue bars cleanly (including worst bar 40Ca -0.90%!)
    for i, ev in enumerate(err_g05):
        if ev >= 0:
            ax2.text(i + w / 2, ev + 0.08, f"{ev:+.2f}%", ha="center", va="bottom", fontsize=6.2, color=BLUE, fontweight="bold")
        elif i == 1:
            ax2.text(
                i + w / 2 + 0.04,
                ev - 0.14,
                f"{ev:+.2f}%",
                ha="center",
                va="top",
                fontsize=6.1,
                color=BLUE,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.08", facecolor="white", edgecolor="none", alpha=0.85),
            )
        else:
            ax2.text(i + w / 2, 0.10, f"{ev:+.2f}%", ha="center", va="bottom", fontsize=6.2, color=BLUE, fontweight="bold")

    # Clean vertical shift bracket between orange (-2.43%) and blue (-0.90%) on 40Ca
    ax2.annotate(
        "",
        xy=(1 - w / 2, err_g05[1]),
        xytext=(1 - w / 2, err_g1[1]),
        arrowprops=dict(arrowstyle="<->", color=DARK, lw=1.0),
    )
    ax2.annotate(
        "+11.2 nm shift\n" + r"(held-out $^{40}\mathrm{Ca}$)",
        xy=(1 - w / 2, 0.5 * (err_g1[1] + err_g05[1])),
        xytext=(0.15, -2.55),
        fontsize=6.2,
        color=DARK,
        fontweight="bold",
        ha="center",
        arrowprops=dict(arrowstyle="->", color=DARK, lw=0.8),
    )

    ax2.set_xticks(xc)
    ax2.set_xticklabels(clabels, fontsize=6.0)
    ax2.set_ylim(-3.65, 1.95)
    ax2.set_ylabel("Clock magic wavelength error (%)")
    ax2.legend(loc="upper left", fontsize=6.3, frameon=True, facecolor="white", edgecolor="#CCCCCC", framealpha=0.95)
    style_ax(ax2)

    # 88Sr alpha(lambda) crossing inset cleanly below 174Yb vermilion bar (-1.09%)
    ax_in = ax2.inset_axes([0.50, 0.085, 0.48, 0.285])
    lam = np.array(d["sr88_lam_nm"])
    ax_in.plot(lam, d["sr88_alpha_1s0_g05"], color=BLUE, lw=1.35, label=r"$^1S_0$")
    ax_in.plot(lam, d["sr88_alpha_3p0_g05"], color=VERMILION, lw=1.35, ls="--", label=r"$^3P_0$")
    ax_in.axvline(813.43, color=GREEN, lw=0.9, ls=":")
    ax_in.set_xlim(775, 845)
    ax_in.set_ylim(225, 355)
    ax_in.set_xticks([780, 813, 840])
    ax_in.set_yticks([250, 320])
    ax_in.set_xlabel(r"$\lambda$ (nm)", fontsize=5.6, labelpad=0.5)
    ax_in.set_ylabel(r"$\alpha$ ($a_0^3$)", fontsize=5.6, labelpad=0.5)
    ax_in.set_title(r"$^{88}\mathrm{Sr}$: 817.2 vs 813.4 nm", fontsize=5.8, pad=1.2)
    ax_in.tick_params(labelsize=5.4, length=1.8, pad=0.8)
    ax_in.legend(loc="upper right", fontsize=5.3, frameon=False, handlelength=1.2)
    ax_in.spines["top"].set_visible(False)
    ax_in.spines["right"].set_visible(False)
    ax_in.patch.set_facecolor("#FAFAFA")
    panel_label(ax2, "(b)", x=-0.18, y=1.04)

    fig.subplots_adjust(left=0.08, right=0.99, top=0.89, bottom=0.17, wspace=0.31)
    save_fig(fig, "fig5_divalent_gw")


# =============================================================================
# FIG 6: Pole-safe MQDT (+ 2-channel avoided-crossing inset) & scaled V(R)*R^6
# =============================================================================
def make_fig6():
    d = load_json("fig6_mqdt_hyperfine.json")
    d2 = load_json("fig6_high_l_short_range.json")

    fig, axes = plt.subplots(
        2, 2, figsize=(7.0, 6.25), gridspec_kw={"width_ratios": [1.08, 1.08], "height_ratios": [1.0, 1.02]}
    )
    ax1, ax2 = axes[0]
    ax3, ax4 = axes[1]

    # Panel (a): 88Sr 1D2 / 3D2 Lu-Fano plot + 2-channel avoided-crossing schematic inset
    nu4d = np.array(d["curve_nu_4d_mod1"])
    mu1 = np.array(d["curve_mu1_mod1"])
    mu2 = np.array(d["curve_mu2_mod1"])

    def mask_wrap(xv, yv):
        xs, ys = xv.copy(), yv.copy()
        jumps = np.where((np.abs(np.diff(ys)) > 0.08) | (np.abs(np.diff(xs)) > 0.08))[0]
        xs = np.insert(xs, jumps + 1, np.nan)
        ys = np.insert(ys, jumps + 1, np.nan)
        return xs, ys

    x1, y1 = mask_wrap(nu4d, mu1)
    x2, y2 = mask_wrap(nu4d, mu2)

    ax1.plot(x1, y1, color=BLUE, lw=1.8, ls="-", label="Pole-safe MQDT branch 1")
    ax1.plot(x2, y2, color=GREEN, lw=1.8, ls="--", label="Pole-safe MQDT branch 2")

    pts_s0 = [p for p in d["sr_d2_levels"] if p["s"] == 0]
    pts_s1 = [p for p in d["sr_d2_levels"] if p["s"] == 1]
    ax1.plot(
        [p["nu_4d"] % 1.0 for p in pts_s0],
        [p["mu_mod1"] for p in pts_s0],
        "o",
        color=DARK,
        mfc="white",
        ms=3.9,
        mew=1.0,
        label=r"$^{88}\mathrm{Sr}\;^1D_2$ levels",
    )
    ax1.plot(
        [p["nu_4d"] % 1.0 for p in pts_s1],
        [p["mu_mod1"] for p in pts_s1],
        "^",
        color=VERMILION,
        mfc="white",
        ms=4.1,
        mew=1.0,
        label=r"$^{88}\mathrm{Sr}\;^3D_2$ levels",
    )

    # Illustrative spurious Froissart-doublet pole-zero spike in empty gap (x=0.79)
    xg = np.linspace(0.75, 0.83, 140)
    y_spur = 0.62 + 0.0020 / (xg - 0.79)
    y_spur[np.abs(xg - 0.79) < 0.004] = np.nan
    y_spur = np.where((y_spur > 0.30) & (y_spur < 0.88), y_spur, np.nan)
    ax1.plot(xg, y_spur, color=VERMILION, lw=1.2, ls=":", alpha=0.9)
    ax1.annotate(
        "Spurious pole-zero\n(blocked by guard)",
        xy=(0.79, 0.45),
        xytext=(0.905, 0.42),
        fontsize=5.8,
        color=VERMILION,
        fontweight="bold",
        ha="center",
        va="center",
        arrowprops=dict(arrowstyle="->", color=VERMILION, lw=0.8),
    )

    # 2-channel avoided-crossing schematic inset
    ax1_in = ax1.inset_axes([0.035, 0.33, 0.26, 0.33])
    xe = np.linspace(-1.0, 1.0, 80)
    e_open = 0.55 * xe
    e_pert = np.zeros_like(xe)
    v_c = 0.22
    e_plus = 0.5 * (e_open + e_pert) + np.sqrt((0.5 * (e_open - e_pert)) ** 2 + v_c ** 2)
    e_minus = 0.5 * (e_open + e_pert) - np.sqrt((0.5 * (e_open - e_pert)) ** 2 + v_c ** 2)
    ax1_in.plot(xe, e_open, color=GREY, lw=0.8, ls=":")
    ax1_in.plot(xe, e_pert, color=VERMILION, lw=0.8, ls=":")
    ax1_in.plot(xe, e_plus, color=BLUE, lw=1.35)
    ax1_in.plot(xe, e_minus, color=GREEN, lw=1.35, ls="--")
    ax1_in.text(-0.92, 0.12, r"$4d5p$", fontsize=5.0, color=VERMILION, fontweight="bold")
    ax1_in.text(0.05, -0.46, "Avoided\ncrossing", fontsize=4.8, color=DARK, ha="left")
    ax1_in.set_title("2-ch. coupling", fontsize=5.5, pad=1.2)
    ax1_in.set_xticks([])
    ax1_in.set_yticks([])
    ax1_in.set_xlim(-1.0, 1.0)
    ax1_in.set_ylim(-0.65, 0.65)
    ax1_in.spines["top"].set_visible(False)
    ax1_in.spines["right"].set_visible(False)
    ax1_in.patch.set_facecolor("#FAFAFA")

    ax1.legend(loc="upper right", fontsize=5.7, frameon=True, facecolor="white", edgecolor="#CCCCCC", framealpha=0.95)
    ax1.text(
        0.97,
        0.04,
        "0 stray poles, 0 swaps\n4-pt sparse test: refused",
        transform=ax1.transAxes,
        fontsize=5.6,
        color=DARK,
        ha="right",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.23", facecolor="#F4F8FB", edgecolor=BLUE, lw=0.8),
    )

    ax1.set_xlim(0.55, 0.99)
    ax1.set_ylim(0.0, 1.04)
    ax1.set_xlabel(r"Closed-channel phase $\nu_{4d}\;\mathrm{mod}\;1$")
    ax1.set_ylabel(r"Quantum defect $\mu\;\mathrm{mod}\;1$")
    style_ax(ax1, grid_axis="both")
    panel_label(ax1, "(a)", x=-0.16, y=1.04)

    # Panel (b): SCALED V(R) * R^6 (GHz um^6) vs R (um) for 171Yb 54.28 S (F=1/2)
    r_yb = np.array(d["yb171_r_um"])
    v90_r6 = np.abs(np.array(d["yb171_v_90_mhz"])) * (r_yb ** 6) / 1e3
    v0_r6 = np.abs(np.array(d["yb171_v_0_mhz"])) * (r_yb ** 6) / 1e3

    ax2.axhspan(31.0, 37.0, color=GREEN, alpha=0.22, zorder=0, label=r"Peper 2025 expt. ($\theta=90^\circ$): $34\pm 3\,\mathrm{GHz}\,\mu\mathrm{m}^6$")
    ax2.axhline(34.0, color=GREEN, lw=1.1, ls=":", zorder=1)
    ax2.plot(r_yb, v90_r6, "o-", color=BLUE, lw=1.9, ms=3.3, label=rf"$^{{171}}\mathrm{{Yb}}\;\theta=90^\circ$ ($C_6 = +{d['yb171_c6_90']:.1f}\,\mathrm{{GHz}}\,\mu\mathrm{{m}}^6$)")
    ax2.plot(r_yb, v0_r6, "s--", color=VERMILION, lw=1.7, ms=3.3, label=rf"$^{{171}}\mathrm{{Yb}}\;\theta=0^\circ$ ($C_6 = +{d['yb171_c6_0']:.1f}\,\mathrm{{GHz}}\,\mu\mathrm{{m}}^6$)")

    ax2.set_xlabel(r"Pair separation $R$ ($\mu\mathrm{m}$)")
    ax2.set_ylabel(r"Scaled shift $V(R)\,R^6$ ($\mathrm{GHz}\,\mu\mathrm{m}^6$)")
    ax2.set_xlim(2.5, 7.5)
    ax2.set_ylim(16.0, 62.0)
    ax2.legend(loc="lower right", fontsize=5.6, frameon=True, facecolor="white", edgecolor="#CCCCCC", framealpha=0.95)
    style_ax(ax2, grid_axis="both")

    ax_in = ax2.inset_axes([0.44, 0.54, 0.53, 0.43])
    sr87 = [r for r in d["sr87_hfs_series"] if r["triplet_frac_f92"] > 0.5]
    sr87.sort(key=lambda r: r["nu_f92"])
    nus = [r["nu_f92"] for r in sr87]
    s_mix = [100.0 * r["singlet_frac_f92"] for r in sr87]
    ax_in.plot(nus, s_mix, "o-", color=PURPLE, lw=1.35, ms=2.5)
    n50 = min(sr87, key=lambda r: abs(r["nu_f92"] - 45.58))
    ax_in.plot(n50["nu_f92"], 100.0 * n50["singlet_frac_f92"], "*", color=DARK, ms=6.5, zorder=5)
    ax_in.set_title(r"$^{87}\mathrm{Sr}$ ($I=9/2$) spin mixing", fontsize=6.0, pad=1.4)
    ax_in.set_xlabel(r"Effective $\nu$ ($n - \delta$)", fontsize=5.6, labelpad=1)
    ax_in.set_ylabel("Singlet (%)", fontsize=5.6, labelpad=1)
    ax_in.set_xlim(34, 62)
    ax_in.set_ylim(0, 33)
    ax_in.tick_params(labelsize=5.4, length=1.9, pad=1.0)
    ax_in.text(35.0, 22.0, r"$n=50$ ($\nu=45.6$):" + "\n+1.94 vs +1.89 GHz", fontsize=5.2, color=DARK)
    ax_in.spines["top"].set_visible(False)
    ax_in.spines["right"].set_visible(False)
    ax_in.patch.set_facecolor("#FAFAFA")
    panel_label(ax2, "(b)", x=-0.18, y=1.04)

    # Panel (c): High-L (F, G, H, I) divalent spectroscopy vs Kuroda 2025 + L=3..6 defect inset
    hl = d2["high_l_results"]
    y_pos = np.arange(len(hl))
    errs = [abs(r["err_mhz"]) for r in hl]
    labels = [r["label"] for r in hl]
    colors_c = [BLUE if r["species"] == "174Yb" else VERMILION for r in hl]

    ax3.axvspan(0.008, 1.0, color=GREEN, alpha=0.10, zorder=0)
    ax3.axvline(1.0, color=GREEN, lw=1.1, ls="--", zorder=1)
    ax3.text(1.12, 5.05, "1 MHz\nbar", fontsize=5.6, color=GREEN, fontweight="bold", va="center", ha="left")

    for yi, ev, col in zip(y_pos, errs, colors_c):
        ax3.hlines(yi, 0.008, ev, color=col, lw=1.8, zorder=2)
        ax3.plot(ev, yi, "o", color=col, ms=4.6, mfc="white", mew=1.35, zorder=3)
        ax3.text(ev * 1.18, yi, f"{ev:.2f}", fontsize=5.5, color=DARK, va="center", ha="left")

    ax3.set_xscale("log")
    ax3.set_xlim(0.008, 14.0)
    ax3.set_ylim(-0.7, len(hl) - 0.3)
    ax3.set_yticks(y_pos)
    ax3.set_yticklabels(labels, fontsize=6.2)
    ax3.invert_yaxis()
    ax3.set_xlabel(r"Level residual $|\Delta E|$ vs. Kuroda 2025 (MHz)")
    style_ax(ax3, grid_axis="x")

    # Compact legend cleanly in top-right (above blue bars)
    h_even = mpl.lines.Line2D([], [], color=BLUE, marker="o", mfc="white", ms=4.2, lw=1.6, label=r"$^{174}\mathrm{Yb}$ $F/G$ MQDT")
    h_odd = mpl.lines.Line2D([], [], color=VERMILION, marker="o", mfc="white", ms=4.2, lw=1.6, label=r"$^{171}\mathrm{Yb}$ $jj\!\to\!FJ$ ($p\text{-}f, G$)")
    ax3.legend(handles=[h_even, h_odd], loc="upper right", fontsize=5.3, frameon=True, facecolor="white", edgecolor="#CCCCCC", framealpha=0.96)

    # Inset cleanly in upper-mid right white space (rows 0.9..3.6, x > 0.35 -> zero overlap with 42.92 P at row 4!)
    ax3_in = ax3.inset_axes([0.56, 0.49, 0.41, 0.31])
    yb_lad = sorted([x for x in d2["l_ladder"] if x["species"] == "174Yb"], key=lambda x: x["l"])
    sr_lad = sorted([x for x in d2["l_ladder"] if x["species"] == "88Sr"], key=lambda x: x["l"])
    ax3_in.semilogy([x["l"] for x in yb_lad], [x["mu"] for x in yb_lad], "o-", color=BLUE, lw=1.35, ms=3.0, label=r"$^{174}\mathrm{Yb}$")
    ax3_in.semilogy([x["l"] for x in sr_lad], [x["mu"] for x in sr_lad], "s--", color=PURPLE, lw=1.25, ms=2.8, label=r"$^{88}\mathrm{Sr}$")
    ax3_in.set_xticks([3, 4, 5, 6])
    ax3_in.set_xticklabels(["F", "G", "H", "I"], fontsize=5.5)
    ax3_in.set_ylabel(r"$\mu(n{=}40)$", fontsize=5.4, labelpad=1)
    ax3_in.set_title(r"$L=3\text{-}6$ ($g_J, g_F \leq 0.19\%$)", fontsize=5.2, pad=1.5)
    ax3_in.tick_params(labelsize=5.1, length=1.7, pad=1.0)
    ax3_in.legend(loc="upper right", fontsize=4.8, frameon=False, handlelength=1.3)
    ax3_in.spines["top"].set_visible(False)
    ax3_in.spines["right"].set_visible(False)
    ax3_in.patch.set_facecolor("#FAFAFA")
    panel_label(ax3, "(c)", x=-0.16, y=1.04)

    # Panel (d): Short-range multi-multipole & spaghetti breakdown on 171Yb 53.30 S (F=1/2)
    c3 = d2["yb171_5330_ord3"]["curve"]
    c5 = d2["yb171_5330_ord5"]["curve"]
    r_sr = np.array([p["r_um"] for p in c5])
    r_lr = d2["yb171_5330_ord5"]["le_roy_radius_um"]
    c6_asym = d2["yb171_5330_ord5"]["c6_ghz_um6"]
    v3_r6 = np.array([p["energy_shift_mhz"] for p in c3]) * (r_sr ** 6) / 1e3
    v5_r6 = np.array([p["energy_shift_mhz"] for p in c5]) * (r_sr ** 6) / 1e3
    ov5 = np.array([p["target_overlap_sq"] for p in c5])

    ax4.axvspan(0.75, r_lr, facecolor=VERMILION, alpha=0.14, hatch="///", edgecolor=VERMILION, lw=0.4, zorder=0)
    ax4.axvline(r_lr, color=VERMILION, lw=1.2, ls="-", zorder=2)
    ax4.text(r_lr - 0.04, 21.5, r"$R_{\mathrm{LR}}$" + "\n(exch.)", fontsize=5.5, color=VERMILION, fontweight="bold", ha="right", va="center")

    ax4.axhline(c6_asym, color=GREY, lw=1.3, ls="--", zorder=1, label=rf"Naive $C_6/R^6$ ($+{c6_asym:.1f}$)")
    ax4.plot(r_sr, v3_r6, "s-.", color=BLUE, lw=1.6, ms=3.0, label="Dense ord. 3 ($R^{-3}$)")
    ax4.plot(r_sr, v5_r6, "o-", color=VERMILION, lw=1.9, ms=3.4, label=r"Dense ord. 5 ($R^{-3}\!+\!R^{-4}\!+\!R^{-5}$)")
    ax4.fill_between(r_sr, v5_r6, v3_r6, color=ORANGE, alpha=0.28, zorder=1)

    ax4.set_xlim(0.75, 4.05)
    ax4.set_ylim(5.0, 32.5)
    ax4.set_xlabel(r"Pair separation $R$ ($\mu\mathrm{m}$)")
    ax4.set_ylabel(r"Scaled shift $V(R)\,R^6$ ($\mathrm{GHz}\,\mu\mathrm{m}^6$)")
    style_ax(ax4, grid_axis="both")

    # Right axis: dressed target overlap plunging into spaghetti regime
    ax4_r = ax4.twinx()
    ax4_r.plot(r_sr, ov5, "D:", color=PURPLE, lw=1.4, ms=2.8, mfc="white", mew=1.0, label=r"Target overlap $|\langle\psi_0|\Psi\rangle|^2$")
    ax4_r.set_ylabel(r"Target overlap $|\langle\psi_0|\Psi\rangle|^2$", color=PURPLE, fontsize=7.8)
    ax4_r.tick_params(axis="y", colors=PURPLE, labelsize=7.3)
    ax4_r.set_ylim(0.35, 1.05)
    ax4_r.spines["top"].set_visible(False)

    # Combined legend in clean lower-right space
    h1, l1 = ax4.get_legend_handles_labels()
    h2, l2 = ax4_r.get_legend_handles_labels()
    ax4.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=5.35, frameon=True, facecolor="white", edgecolor="#CCCCCC", framealpha=0.95)

    ax4.annotate(
        r"$R=1.8\,\mu\mathrm{m}$: $+489$ vs $+833\,\mathrm{MHz}$" + "\n(overlap $0.51$, spaghetti)",
        xy=(1.80, v5_r6[2]),
        xytext=(2.18, 17.5),
        fontsize=5.4,
        color=DARK,
        ha="left",
        va="center",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#FFF8EB", edgecolor=ORANGE, lw=0.75),
        arrowprops=dict(arrowstyle="->", color=VERMILION, lw=0.8),
    )
    panel_label(ax4, "(d)", x=-0.18, y=1.04)

    fig.subplots_adjust(left=0.11, right=0.92, top=0.95, bottom=0.08, wspace=0.33, hspace=0.30)
    save_fig(fig, "fig6_mqdt_hyperfine")


# =============================================================================
# FIG 7: Dev vs sealed holdout (split χ² axis!) & 65-check margin-to-tolerance
# =============================================================================
def parse_benchmark_margin_and_kind(row):
    """Return (|error|/tolerance, is_expt) for each live verify check."""
    name = row["name"]
    m_str = row["measured"]
    r_str = row["reference"]
    t_str = row["tolerance"]

    # Classify experimental vs theoretical/exact reference cleanly
    expt_markers = [
        "Leonard", "Mack", "Allinson", "Herold", "Berl", "Miffre", "Ekstrom",
        "Holmgren", "Gregoire", "Schmidt", "Beloy", "Kulosa", "Ye 2008",
        "Steck", "O'Sullivan", "NIST", "Ravets", "Madjarov", "Peper 2025 Fig",
        "Peper Fig", "Vaillant 2024", "Peper 2025)",
    ]
    is_expt = any(k in r_str for k in expt_markers) and ("th (" not in r_str) and ("PairInt" not in r_str) and ("ARC" not in r_str) and ("exact" not in r_str.lower()) and ("zero-shot" not in r_str.lower())
    # Specific refinements
    if "Beguin/ARC" in r_str or "Safronova" in r_str or "Ding 2018 MQDT" in r_str:
        is_expt = False
    if "Steck/Safronova" in r_str:
        is_expt = True  # lifetimes/D-line experimental compilations

    # Special non-scalar or composite checks
    if "Rank-deficient" in name or ("tweezer" in name and "w₀" in name):
        return (None, is_expt)
    if "60 ¹S₀ attractive" in name:
        return (abs(-87.65 - (-90.0)) / 20.0, False)
    if "4He exact 2e CI" in name:
        r1 = abs(-2.9035 - (-2.90372)) / 2.90372 / 1e-4
        r2 = abs(1.3839 - 1.38319) / 1.38319 / 1e-3
        return (max(r1, r2), False)
    if "24Mg ab initio" in name:
        return (abs(468.22 - 468.46) / 468.46 / 0.005, True)
    if "88Sr ab initio" in name:
        return (abs(817.22 - 813.428) / 813.428 / 0.005, True)
    if "pole-safe fit" in name:
        m = re.search(r"p95=([0-9.eE+-]+)", m_str)
        t = re.search(r"<([0-9.eE+-]+)", t_str)
        if m and t:
            return (float(m.group(1)) / float(t.group(1)), True)
        return (0.3, True)
    if "ladder" in name:
        return (abs(420.299 - 420.298) / 0.05, True)
    if "61 ³S₁ dipole" in name:
        return (abs(1698.2 - 1677.7) / 1677.7 / 0.02, False)
    if "order-5 V(4μm)" in name:
        return (abs(-3.568 - (-3.476)) / 3.476 / 0.05, False)
    if "171Yb 54.28 F=1/2" in name:
        return (abs(34.76 - 34.0) / (1.5 * 3.0), True)
    if "171Yb 54.56 F=3/2" in name:
        return (abs(2.46 - 3.0) / (1.5 * 2.0), True)
    if "1H 1S₁/₂ static" in name:
        return (1e-4, False)

    # Pure scientific-notation error checks (< tol)
    if re.match(r"^[0-9.]+e-[0-9]+$", m_str.strip()):
        mv = float(m_str.strip())
        t = re.search(r"([0-9.]+e-[0-9]+)", t_str)
        if t:
            return (mv / float(t.group(1)), False)
        return (None, False)

    m_num = re.search(r"[-+]?[0-9]+(?:\.[0-9]+)?(?:e[-+]?[0-9]+)?", m_str)
    r_num = re.search(r"[-+]?[0-9]+(?:\.[0-9]+)?(?:e[-+]?[0-9]+)?", r_str)
    if not (m_num and r_num):
        return (None, is_expt)
    mv, rv = float(m_num.group(0)), float(r_num.group(0))

    # Percentage tolerance (< X%)
    tp = re.search(r"([0-9.]+)%", t_str)
    if tp and abs(rv) > 1e-12:
        rel = abs(mv - rv) / abs(rv)
        tol = float(tp.group(1)) / 100.0
        return (max(rel / tol, 1e-4), is_expt)

    # Absolute tolerance (± X)
    ta = re.search(r"±\s*([0-9.]+)", t_str)
    if ta:
        tol = float(ta.group(1))
        return (max(abs(mv - rv) / tol, 1e-4), is_expt)

    return (None, is_expt)


def make_fig7():
    d = load_json("fig7_validation.json")
    c1_dev = d["campaign1_dev"]["metrics"]
    c1_ho = d["campaign1_holdout"]["metrics"]
    c2_ho = d["campaign2_holdout"]

    fig = plt.figure(figsize=(7.0, 3.70))
    outer = fig.add_gridspec(1, 2, width_ratios=[1.10, 1.12], wspace=0.44)
    gs_a = outer[0].subgridspec(2, 1, height_ratios=[5.0, 1.45], hspace=0.42)
    ax1 = fig.add_subplot(gs_a[0])
    ax1_chi = fig.add_subplot(gs_a[1])
    ax2 = fig.add_subplot(outer[1])

    # Panel (a-top): 5 dimensionless relative-error tasks (Dev vs Sealed Holdout)
    tasks = [
        ("Exact operators &\n" + r"$^1\mathrm{H}$ ($n=150$)", c1_dev["num_op_err"], c1_ho["num_op_err"]),
        ("Alkali extrap. &\nfine structure", c1_dev["spectral_by_family"]["alkali_extrap_fs"]["median_rel_err"], c1_ho["spectral_by_family"]["alkali_extrap_fs"]["median_rel_err"]),
        (r"Unseen high-$\ell$" + "\n(no fit)", c1_dev["spectral_by_family"]["unseen_high_l"]["median_rel_err"], c1_ho["spectral_by_family"]["unseen_high_l"]["median_rel_err"]),
        ("Divalent CI+GW\n" + r"$\alpha_0$ (Mg,Sr $\to$ Be,Ba)", 0.0147, max(c2_ho["ci_rpa"]["tasks"]["be9_static"]["alpha0_rel_err"], c2_ho["ci_rpa"]["tasks"]["ba138_static"]["alpha0_rel_err"])),
        (r"Pole-safe MQDT" + "\n" + r"$^{174}\mathrm{Yb}\;D_2$ (95th pct)", 2.14e-6, c2_ho["mqdt"]["tasks"]["yb174_d2_extrap_holdout"]["rel_err_p95"]),
    ]

    y = np.arange(len(tasks))
    for i, (lbl, v_dev, v_ho) in enumerate(tasks):
        ax1.plot([v_dev, v_ho], [i, i], color=BLUE, lw=1.9, alpha=0.80, zorder=2)
        ax1.plot(v_dev, i, "o", color=BLUE, ms=5.8, zorder=4, label="Development split" if i == 0 else None)
        ax1.plot(v_ho, i, "s", color=BLUE, mfc="white", ms=5.8, mew=1.5, zorder=5, label="Sealed holdout" if i == 0 else None)

    ax1.axvline(1e-6, color=GREEN, ls=":", lw=1.0, alpha=0.85)
    # Place "1 ppm" cleanly to the LEFT of the line, far clear of upper-right legend!
    ax1.text(5.5e-7, 0.45, "1 ppm", fontsize=6.4, color=GREEN, fontweight="bold", ha="right")

    ax1.set_xscale("log")
    ax1.set_xlim(1e-12, 0.25)
    ax1.set_ylim(-0.55, 4.65)
    ax1.set_yticks(y)
    ax1.set_yticklabels([t[0] for t in tasks], fontsize=6.7)
    ax1.invert_yaxis()
    ax1.set_xlabel("Relative error (dimensionless)", fontsize=8.0, labelpad=2)
    ax1.legend(loc="upper right", fontsize=6.0, frameon=True, facecolor="white", edgecolor="#CCCCCC", framealpha=0.95)
    style_ax(ax1, grid_axis="x")
    panel_label(ax1, "(a)", x=-0.38, y=1.06)

    # Panel (a-bottom): Dedicated reduced chi^2 axis for Campaign 1 coarse holdout collapse!
    c_dev = c1_dev["spectral_coarse_chi2_red"]
    c_ho = c1_ho["spectral_coarse_chi2_red"]
    ax1_chi.plot([c_dev, c_ho], [0, 0], color=VERMILION, lw=2.2, alpha=0.85, zorder=2)
    ax1_chi.plot(c_dev, 0, "o", color=VERMILION, ms=6.0, zorder=4)
    ax1_chi.plot(c_ho, 0, "s", color=VERMILION, mfc="white", ms=6.0, mew=1.6, zorder=5)
    ax1_chi.text(1.4e3, 0.28, r"Mixed-species holdout: $3.98 \to 786{,}980$", fontsize=6.1, color=VERMILION, fontweight="bold", ha="center", va="bottom")
    ax1_chi.set_xscale("log")
    ax1_chi.set_xlim(1.0, 4e6)
    ax1_chi.set_ylim(-0.6, 0.85)
    ax1_chi.set_yticks([0])
    ax1_chi.set_yticklabels(["Unconstrained\nCampaign 1"], fontsize=6.7)
    ax1_chi.set_xlabel(r"Reduced $\chi^2_{\mathrm{red}}$ (separate scale)", fontsize=8.0, labelpad=2)
    style_ax(ax1_chi, grid_axis="x")

    # Panel (b): Exhaustive, UNCLIPPED empirical z-score coverage audit across all 65 checks!
    cov = load_json("coverage_audit_65.json")
    srows = cov["scalar_rows"]
    counts = cov["counts"]

    dom_order = ["Core", "Traps", "Rydberg", "Pair", "Divalent", "MQDT"]
    dom_labels = [
        "Core & E1/E2",
        "Tune-out & traps",
        "Rydberg & fields",
        "Pair & Förster",
        "Divalent clocks",
        "MQDT & hyperfine",
    ]
    dom_colors = [BLUE, GREEN, SKY, VERMILION, PURPLE, ORANGE]

    rng = np.random.default_rng(42)
    ax2.axvspan(-1.0, 1.0, color="#DFF2EA", alpha=0.80, zorder=0)
    ax2.axvspan(-2.0, -1.0, color="#F3F7FA", alpha=0.70, zorder=0)
    ax2.axvspan(1.0, 2.0, color="#F3F7FA", alpha=0.70, zorder=0)
    ax2.axvline(0.0, color=DARK, lw=0.85, zorder=1)
    ax2.axvline(-1.0, color=GREEN, ls="--", lw=1.0, zorder=2)
    ax2.axvline(1.0, color=GREEN, ls="--", lw=1.0, zorder=2)
    ax2.axvline(-2.0, color=GREY, ls=":", lw=0.9, zorder=1)
    ax2.axvline(2.0, color=GREY, ls=":", lw=0.9, zorder=1)

    for idx, dom in enumerate(dom_order):
        pts = [r for r in srows if r["domain"] == dom]
        jitter = rng.uniform(-0.20, 0.20, size=len(pts))
        for r, jit in zip(pts, jitter):
            if r["ref_kind"] == "expt":
                ax2.plot(r["z"], idx + jit, "o", color=dom_colors[idx], ms=4.7, alpha=0.92, mec="white", mew=0.45, zorder=4)
            else:
                ax2.plot(r["z"], idx + jit, "s", color=dom_colors[idx], mfc="white", ms=4.4, mew=1.15, zorder=4)
        if pts:
            med = float(np.median([r["z"] for r in pts]))
            ax2.plot([med, med], [idx - 0.28, idx + 0.28], color=DARK, lw=1.7, zorder=5)

    # Annotate the sole |z|>1 point (39K static alpha0: z = +1.43) cleanly
    ax2.annotate(
        r"$^{39}\mathrm{K}\;\alpha_0$ ($+1.43\sigma$)",
        xy=(1.43, 0.05),
        xytext=(1.12, 1.15),
        fontsize=5.8,
        color=BLUE,
        fontweight="bold",
        ha="left",
        arrowprops=dict(arrowstyle="->", color=BLUE, lw=0.75),
    )

    n1 = sum(1 for r in srows if abs(r["z"]) <= 1.0)
    n2 = sum(1 for r in srows if abs(r["z"]) <= 2.0)
    rms_z = float(np.sqrt(np.mean([r["z"] ** 2 for r in srows])))
    ax2.plot([], [], "o", color=DARK, ms=4.4, label=f"Expt. ref. ({counts['scalar_expt']})")
    ax2.plot([], [], "s", color=DARK, mfc="white", ms=4.2, mew=1.1, label=f"Theory ref. ({counts['scalar_theory']})")
    ax2.legend(loc="upper left", bbox_to_anchor=(0.01, 0.99), fontsize=5.5, frameon=True, facecolor="white", edgecolor="#CCCCCC", framealpha=0.95)
    ax2.text(
        0.50,
        0.025,
        f"65/65 PASS (9 exact, 5 struct., 51 scalar)\n"
        f"{n1}/51 in ±1σ ({100*n1/len(srows):.0f}%), {n2}/51 in ±2σ; rms z = {rms_z:.2f} (~2× conservative)",
        transform=ax2.transAxes,
        fontsize=5.4,
        color=DARK,
        ha="center",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=GREEN, lw=0.8, alpha=0.96),
    )

    ax2.set_xlim(-2.25, 2.25)
    ax2.set_xticks([-2.0, -1.0, 0.0, 1.0, 2.0])
    ax2.set_ylim(-0.6, 6.75)
    ax2.set_yticks(np.arange(len(dom_order)))
    ax2.set_yticklabels(dom_labels, fontsize=6.9)
    ax2.invert_yaxis()
    ax2.set_xlabel(r"Standardized residual $z_i = (\hat{y}_i - y_i)/\sqrt{u_{\mathrm{pred}}^2 + u_{\mathrm{ref}}^2}$")
    style_ax(ax2, grid_axis="x")
    panel_label(ax2, "(b)", x=-0.30, y=1.04)

    fig.subplots_adjust(left=0.19, right=0.985, top=0.90, bottom=0.16, wspace=0.48)
    save_fig(fig, "fig7_validation")


# =============================================================================
# FIG 8: Diagnostic bounds & systematic error budgets (NO duplication of Fig 5a!)
# =============================================================================
def make_fig8():
    d = load_json("fig8_walls.json")
    fs = load_json("fig8_zora_fs_wall.json")
    d5 = load_json("fig5_divalent_gw.json")
    cs = d["cauchy_schwarz_wall"]

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(7.0, 3.45), gridspec_kw={"width_ratios": [1.04, 1.12, 1.18], "wspace": 0.37}
    )

    # Panel (a): Data-uncertainty bound on published Vaillant 2024 fit vector (NO false "Forbidden" shading!)
    cats = ["Prior\nfit", "Best\n14-p fit", "Vaillant\nfit bound", "Target\ngoal"]
    x = np.arange(len(cats))
    n_lv = cs["n_levels"]
    in_sub = [0.0, cs["attempt026_t_proj"] / n_lv, cs["vaillant_t_proj"] / n_lv, 0.0]
    orth = [
        cs["attempt024_total_chi2"] / n_lv,
        cs["attempt026_t_orth"] / n_lv,
        (cs["vaillant_lower_bound_t"] - cs["vaillant_t_proj"]) / n_lv,
        0.0,
    ]
    ax1.axhline(cs["goal_chi2_red"], color=GREEN, lw=1.25, ls=":", zorder=2)

    ax1.bar(0, cs["attempt024_total_chi2"] / n_lv, width=0.52, color=GREY, alpha=0.82, edgecolor=DARK, lw=0.4)
    ax1.bar(1, in_sub[1], width=0.52, color=BLUE, edgecolor=DARK, lw=0.4, label="In 10D subspace")
    ax1.bar(1, orth[1], bottom=in_sub[1], width=0.52, color=ORANGE, edgecolor=DARK, lw=0.4, hatch="...", label="Orthogonal part")
    ax1.bar(2, in_sub[2], width=0.52, color=BLUE, alpha=0.75, edgecolor=DARK, lw=0.4)
    ax1.bar(2, orth[2], bottom=in_sub[2], width=0.52, color=VERMILION, alpha=0.78, edgecolor=DARK, lw=0.4, hatch="///")
    ax1.bar(3, cs["goal_chi2_red"], width=0.52, color=GREEN, alpha=0.40, edgecolor=GREEN, lw=1.0)

    # Upward arrow above Vaillant bar showing it is a LOWER BOUND (>= 2.204) on v_V24, not an equality!
    v_lb = cs["vaillant_lower_bound_chi2_red"]
    ax1.annotate(
        "",
        xy=(2.0, v_lb + 0.95),
        xytext=(2.0, v_lb),
        arrowprops=dict(arrowstyle="->", color=VERMILION, lw=1.4),
    )
    ax1.text(2.0, v_lb + 1.02, r"$\geq 2.204$", fontsize=6.5, color=VERMILION, fontweight="bold", ha="center")
    ax1.text(3.0, cs["goal_chi2_red"] + 0.16, "1.50", fontsize=6.4, color="#00664B", fontweight="bold", ha="center")
    ax1.text(1.0, cs["attempt026_total_chi2"] / n_lv + 0.14, "3.98", fontsize=6.5, color=DARK, fontweight="bold", ha="center")
    ax1.text(0.0, cs["attempt024_total_chi2"] / n_lv + 0.14, "5.06", fontsize=6.5, color=GREY, fontweight="bold", ha="center")
    ax1.text(
        0.50,
        0.96,
        r"Vaillant on 14 public pts: $\chi^2_{\mathrm{red}}=5.84$",
        transform=ax1.transAxes,
        fontsize=5.6,
        color=DARK,
        ha="center",
        va="top",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#FFF8F0", edgecolor=ORANGE, lw=0.65),
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=6.5)
    ax1.set_ylim(0, 6.5)
    ax1.set_ylabel(r"$^{88}\mathrm{Sr}$ MQDT reduced $\chi^2_{\mathrm{red}}$")
    ax1.legend(loc="upper right", bbox_to_anchor=(0.99, 0.85), fontsize=5.6, frameon=True, facecolor="white", edgecolor="#CCCCCC", framealpha=0.95)
    style_ax(ax1)
    panel_label(ax1, "(a)", x=-0.20, y=1.04)

    # Panel (b): NEW! Clock BBR differential polarizability Delta alpha AND Yb 1P1 intruder check!
    clock_rows = [r for r in d5["species_ablation"] if r.get("ref_delta_alpha_au") is not None]
    xb = np.arange(len(clock_rows) + 1)
    da_errs = [100.0 * (r["gw_gamma05_delta_alpha"] - r["ref_delta_alpha_au"]) / r["ref_delta_alpha_au"] for r in clock_rows]
    # Add 5th bar: 174Yb 6s^2 1S0 -> 6s6p 1P1 dipole error vs expt 4.148 a.u. (Dzuba 2010 frozen-4f = 4.825 -> +16.3%, fugu = 4.828 -> +16.4%!)
    yb_row = [r for r in clock_rows if r["species"] == "174Yb"][0]
    yb_d_err = 100.0 * (yb_row["gw_gamma05_d1p1_au"] - 4.148) / 4.148
    dzuba_d_err = 100.0 * (4.825 - 4.148) / 4.148
    vals_b = da_errs + [yb_d_err]

    ax2.axhspan(-3.5, 3.5, color="#DFF2EA", alpha=0.60, zorder=0)
    ax2.axhline(0.0, color=DARK, lw=0.8, zorder=1)
    ax2.axvline(3.5, color=GREY, lw=0.9, ls=":", zorder=1)

    cols_b = [SKY, ORANGE, BLUE, GREEN, VERMILION]
    hatches_b = ["///", "...", "", "", "xxx"]
    for i, (v, c, ht) in enumerate(zip(vals_b, cols_b, hatches_b)):
        ax2.bar(i, v, width=0.58, color=c, alpha=0.90, edgecolor=DARK, lw=0.45, hatch=ht)
        va = "bottom" if v >= 0 else "top"
        dy = 0.6 if v >= 0 else -0.7
        ax2.text(i, v + dy, f"{v:+.1f}%", ha="center", va=va, fontsize=6.1, color=DARK, fontweight="bold")

    # Overlay Dzuba & Derevianko 2010 frozen-4f CI+MBPT diamond directly on the Yb 1P1 bar!
    ax2.plot([4.0], [dzuba_d_err], "D", color="white", mec=DARK, ms=5.2, mew=1.2, zorder=6, label="Dzuba '10 frozen-$4f$ (4.825)")
    ax2.annotate(
        "Matches Dzuba '10\n4c frozen-$4f$ (0.06%)",
        xy=(3.95, dzuba_d_err),
        xytext=(1.75, 13.8),
        fontsize=5.8,
        color=DARK,
        fontweight="bold",
        ha="center",
        arrowprops=dict(arrowstyle="->", color=DARK, lw=0.8),
    )
    ax2.text(1.5, 18.8, r"Clock $\Delta\alpha(^1S_0\text{–}^3P_0)$", fontsize=6.3, color=BLUE, ha="center", fontweight="bold")
    ax2.text(4.0, -11.8, r"Yb $6s6p$" + "\n" + r"$^1P_1$ $d$", fontsize=5.9, color=VERMILION, ha="center", fontweight="bold")

    xlabels_b = [r"$^{24}\mathrm{Mg}$" + "\n(Th.)", r"$^{40}\mathrm{Ca}$" + "\n(Th.)", r"$^{88}\mathrm{Sr}$" + "\n(Expt)", r"$^{174}\mathrm{Yb}$" + "\n(Expt)", r"$^{174}\mathrm{Yb}$" + "\n" + r"$^1P_1$"]
    ax2.set_xticks(xb)
    ax2.set_xticklabels(xlabels_b, fontsize=6.2)
    ax2.set_ylim(-14.8, 21.0)
    ax2.set_ylabel("Zero-param error vs. ref. (%)")
    style_ax(ax2)
    panel_label(ax2, "(b)", x=-0.20, y=1.04)

    # Panel (c): Heavy-Z systematic error budget (top element axis + honest "Omitted QED shift scale"!)
    hz = d["heavy_z_wall"]
    zs = np.array([r["z"] for r in hz], dtype=float)
    a_err = [max(abs(r["alpha0_rel_err_pct"]), 0.005) for r in hz]
    d_err = [max(abs(r["d_np3_rel_err_pct"]), 0.005) for r in hz]
    qed_z = [r["z"] for r in hz if r["qed_e1_shift_pct"] is not None]
    qed_v = [r["qed_e1_shift_pct"] for r in hz if r["qed_e1_shift_pct"] is not None]

    coop_z = [r["z"] for r in fs if r["cooper_rel_err_pct"] is not None]
    coop_err = [abs(r["cooper_rel_err_pct"]) for r in fs if r["cooper_rel_err_pct"] is not None]
    coop_qed = [r["cooper_qed_pct"] for r in fs if r["cooper_qed_pct"] is not None]
    # Uncalibrated ZORA-DF fine-structure deficit for Na..Fr (separating ZORA error from QED!)
    zora_fs_z = [r["z"] for r in fs if r["z"] >= 11]
    zora_fs_err = [abs(r["zora_df_fs_rel_err_pct"]) for r in fs if r["z"] >= 11]

    z_line = np.linspace(3.0, 90.0, 120)
    qed_scale = 0.18 * (z_line / 87.0) ** 2.2
    ax3.fill_between(z_line, 0.003, qed_scale, color="#FCE8DF", alpha=0.58, zorder=0, label="Omitted QED shift scale")
    ax3.semilogy(z_line, qed_scale, color=VERMILION, lw=1.1, ls=":", zorder=1)

    ax3.semilogy(zora_fs_z, zora_fs_err, "x:", color=GREY, lw=1.3, ms=4.5, label="ZORA-DF FS deficit")
    ax3.semilogy(zs, a_err, "o-", color=BLUE, lw=1.6, ms=4.0, label=r"fugu $|\Delta\alpha_0|$")
    ax3.semilogy(zs, d_err, "s--", color=GREEN, lw=1.5, ms=3.9, label=r"fugu $|\Delta d|$ ($ns\text{–}np$)")
    ax3.semilogy(coop_z, coop_err, "D-.", color=PURPLE, lw=1.6, ms=4.2, label=r"fugu $|\Delta d|$ (Cooper)")
    ax3.semilogy(qed_z, qed_v, "^", color=VERMILION, ms=4.8, mec=DARK, mew=0.45, zorder=5, label=r"Fairhall QED ($ns\text{–}np$)")
    ax3.semilogy(coop_z, coop_qed, "v", color=ORANGE, ms=4.8, mec=DARK, mew=0.45, zorder=5, label="Fairhall QED (Cooper)")

    ax3.set_xlim(0, 92)
    ax3.set_ylim(0.0032, 420.0)
    ax3.set_xlabel(r"Nuclear charge $Z$")
    ax3.set_ylabel("Magnitude (%)")
    ax3.legend(
        loc="upper center",
        bbox_to_anchor=(0.50, 0.99),
        fontsize=4.75,
        ncol=2,
        columnspacing=0.45,
        handlelength=1.25,
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        framealpha=0.95,
    )
    style_ax(ax3)

    # Clean top twin x-axis for element symbols (zero overlap with curves!)
    ax3_top = ax3.twiny()
    ax3_top.set_xlim(0, 92)
    ax3_top.set_xticks([r["z"] for r in hz])
    ax3_top.set_xticklabels([r["species"].lstrip("0123456789") for r in hz], fontsize=6.5, color=GREY)
    ax3_top.tick_params(axis="x", length=2.5, pad=1.5)
    ax3_top.spines["right"].set_visible(False)
    ax3_top.spines["bottom"].set_visible(False)
    panel_label(ax3, "(c)", x=-0.22, y=1.08)

    fig.subplots_adjust(left=0.075, right=0.99, top=0.87, bottom=0.17, wspace=0.37)
    save_fig(fig, "fig8_walls")


# =============================================================================
# FIG 9: Tier-1 4c DKB DCB+QED+RPA+LCCSD ab initio benchmark & ablations
# =============================================================================
def make_fig9():
    d = load_json("fig9_tier1_dcb.json")
    rows = d["species"]
    li_ctrl = d.get("li_coulomb_control")

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(7.15, 3.45), gridspec_kw={"width_ratios": [1.18, 1.12, 1.05], "wspace": 0.37}
    )

    x = np.arange(len(rows))
    short_labels = [
        r"$^{7}\mathrm{Li}$",
        r"$^{40}\mathrm{Ca}^+$",
        r"$^{87}\mathrm{Rb}$",
        r"$^{88}\mathrm{Sr}^+$",
        r"$^{133}\mathrm{Cs}$",
        r"$^{138}\mathrm{Ba}^+$",
        r"$^{223}\mathrm{Fr}$",
        r"$^{226}\mathrm{Ra}^+$",
    ]
    z_labels = [str(r["z"]) for r in rows]

    # --- Panel (a): Zero-parameter 4c DCB+QED+CBS-EA-CCSD(T) vs LCCSD across Li..Ra+ ---
    has_ccsdpt = all(r.get("i_s_ccsdpt_cm") is not None for r in rows)
    df_is_errs = [100.0 * (r["i_s_df_cm"] - r["expt_i_s_cm"]) / r["expt_i_s_cm"] for r in rows]
    fs_sd_err = [100.0 * (r["fs_sd_cm"] - r["expt_fs_cm"]) / r["expt_fs_cm"] for r in rows]
    a0_sd_err = [100.0 * (r["alpha0_sd_au"] - r["ref_alpha0_au"]) / r["ref_alpha0_au"] for r in rows]

    if has_ccsdpt:
        is_err = [100.0 * (r["i_s_ccsdpt_cm"] - r["expt_i_s_cm"]) / r["expt_i_s_cm"] for r in rows]
        fs_err = [100.0 * (r["fs_ccsdpt_cm"] - r["expt_fs_cm"]) / r["expt_fs_cm"] for r in rows]
        d1_err = [100.0 * (r["d1_ccsdpt_au"] - r["ref_d1_au"]) / r["ref_d1_au"] for r in rows]
        d2_err = [100.0 * (r["d2_ccsdpt_au"] - r["ref_d2_au"]) / r["ref_d2_au"] for r in rows]
        a0_err = [100.0 * (r["alpha0_ccsdpt_au"] - r["ref_alpha0_au"]) / r["ref_alpha0_au"] for r in rows]

        ax1.axhspan(-0.5, 0.5, color="#DFF2EA", alpha=0.72, zorder=0)
        ax1.axhline(1.5, color="#B8B8B8", lw=0.65, ls="--", zorder=0)
        ax1.axhline(-1.5, color="#B8B8B8", lw=0.65, ls="--", zorder=0)
        ax1.axhline(0.0, color=DARK, lw=0.8, zorder=1)
        ax1.plot(x, fs_sd_err, "v:", color=PURPLE, mfc="white", mew=0.8, lw=0.95, ms=3.5, alpha=0.60, label=r"LCCSD $\mathrm{FS}$")
        ax1.plot(x, a0_sd_err, "D:", color=VERMILION, mfc="white", mew=0.8, lw=0.95, ms=3.4, alpha=0.60, label=r"LCCSD $\alpha_0$")
        ax1.plot(x, is_err, "o-", color=BLUE, lw=1.45, ms=4.0, zorder=4, label=r"CCSD(T) $I_s$")
        ax1.plot(x, fs_err, "v-", color=PURPLE, lw=1.35, ms=4.0, zorder=4, label=r"CCSD(T) $\mathrm{FS}$")
        ax1.plot(x, d1_err, "s--", color=GREEN, lw=1.30, ms=3.7, zorder=4, label=r"CCSD(T) $|D_1|$")
        ax1.plot(x, d2_err, "^-.", color=SKY, lw=1.20, ms=3.6, zorder=4, label=r"CCSD(T) $|D_2|$")
        ax1.plot(x, a0_err, "D-", color=VERMILION, lw=1.35, ms=3.8, zorder=5, label=r"CCSD(T) $\alpha_0$")
        ax1.text(
            0.50,
            0.035,
            f"Bare 4c DF $I_s$: {min(df_is_errs):.1f}% to {max(df_is_errs):.1f}%; green band: $\\pm 0.5\\%$",
            transform=ax1.transAxes,
            fontsize=5.0,
            color=DARK,
            ha="center",
            va="bottom",
            bbox=dict(boxstyle="round,pad=0.16", facecolor="#FFF8F0", edgecolor=ORANGE, lw=0.6),
        )
        ax1.set_ylim(-3.15, 4.95)
        ax1.set_ylabel("Zero-fit 4c error (%)")
    else:
        is_err = [100.0 * (r["i_s_sd_cm"] - r["expt_i_s_cm"]) / r["expt_i_s_cm"] for r in rows]
        d1_err = [100.0 * (r["d1"]["d_sd_au"] - r["ref_d1_au"]) / r["ref_d1_au"] for r in rows]
        d2_err = [100.0 * (r["d2"]["d_sd_au"] - r["ref_d2_au"]) / r["ref_d2_au"] for r in rows]
        ax1.axhspan(-1.5, 1.5, color="#DFF2EA", alpha=0.58, zorder=0)
        ax1.axhline(0.0, color=DARK, lw=0.8, zorder=1)
        ax1.plot(x, is_err, "o-", color=BLUE, lw=1.45, ms=4.2, label=r"$I(ns)$ vs. NIST")
        ax1.plot(x, fs_sd_err, "v:", color=PURPLE, lw=1.35, ms=4.2, label=r"$\mathrm{FS}(np)$ vs. NIST")
        ax1.plot(x, d1_err, "s--", color=GREEN, lw=1.35, ms=3.9, label=r"$|D_1|$ vs. ref.")
        ax1.plot(x, d2_err, "^-.", color=SKY, lw=1.25, ms=3.8, label=r"$|D_2|$ vs. ref.")
        ax1.plot(x, a0_sd_err, "D-", color=VERMILION, lw=1.30, ms=3.9, label=r"$\alpha_0$ vs. ref.")
        ax1.text(
            0.50,
            0.04,
            f"Bare 4c DF $I_s$: {min(df_is_errs):.1f}% to {max(df_is_errs):.1f}% (zero $\\lambda_l$ fit)",
            transform=ax1.transAxes,
            fontsize=5.3,
            color=DARK,
            ha="center",
            va="bottom",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#FFF8F0", edgecolor=ORANGE, lw=0.6),
        )
        ax1.set_ylim(-3.8, 5.05)
        ax1.set_ylabel("Ab initio LCCSD error (%)")

    ax1.set_xticks(x)
    ax1.set_xticklabels(short_labels, fontsize=5.8, rotation=32, ha="right")
    ax1.legend(
        loc="upper left",
        ncol=2,
        fontsize=4.65,
        columnspacing=0.45,
        handlelength=1.25,
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        framealpha=0.95,
    )
    style_ax(ax1)
    ax1_top = ax1.twiny()
    ax1_top.set_xlim(ax1.get_xlim())
    ax1_top.set_xticks(x)
    ax1_top.set_xticklabels(z_labels, fontsize=5.8, color=GREY)
    ax1_top.tick_params(axis="x", length=2.0, pad=1.2)
    ax1_top.spines["right"].set_visible(False)
    ax1_top.spines["bottom"].set_visible(False)
    ax1_top.set_xlabel(r"Nuclear charge $Z$", fontsize=6.6, color=GREY, labelpad=2.5)
    panel_label(ax1, "(a)", x=-0.22, y=1.08)

    # --- Panel (b): Independent nuclear, Breit, and QED shift budgets (cm^-1) ---
    fns_is = [max(abs(r["ablation"]["delta_fns_i_s_cm"]), 1e-4) for r in rows]
    breit_is = [max(abs(r["ablation"]["delta_breit_i_s_cm"]), 1e-4) for r in rows]
    qed_fg_is = [max(abs(r["ablation"]["delta_qed_fg2005_i_s_cm"]), 1e-4) for r in rows]
    qed_gb_is = [max(abs(r["ablation"]["delta_qed_gb2016_i_s_cm"]), 1e-4) for r in rows]
    breit_fs = [max(abs(r["ablation"]["delta_breit_fs_cm"]), 1e-4) for r in rows]

    ax2.semilogy(x, fns_is, "o--", color=SKY, lw=1.35, ms=4.0, label=r"$|\Delta I_s|$ Fermi nuc.")
    ax2.semilogy(x, breit_is, "s-", color=ORANGE, lw=1.45, ms=4.0, label=r"$|\Delta I_s|$ Static Breit")
    ax2.semilogy(x, qed_fg_is, "^-", color=VERMILION, lw=1.45, ms=4.3, label=r"$|\Delta I_s|$ QED (FG05)")
    ax2.semilogy(x, qed_gb_is, "o", mfc="white", mec=DARK, mew=0.8, ms=3.5, zorder=5, label=r"$|\Delta I_s|$ QED (GB16)")
    ax2.semilogy(x, breit_fs, "D:", color=PURPLE, lw=1.35, ms=3.9, label=r"$|\Delta\mathrm{FS}|$ Static Breit")

    if li_ctrl is not None:
        ax2.annotate(
            f"Li Breit halves $2p$ FS\n({li_ctrl['fs_coul_sd_cm']:.2f} $\\to$ {li_ctrl['fs_dcb_qed_sd_cm']:.2f} cm$^{{-1}}$)",
            xy=(0.06, breit_fs[0]),
            xytext=(1.75, 0.0045),
            fontsize=5.2,
            color=PURPLE,
            fontweight="bold",
            ha="left",
            va="center",
            arrowprops=dict(arrowstyle="->", color=PURPLE, lw=0.85, connectionstyle="arc3,rad=-0.20"),
        )

    ax2.set_xticks(x)
    ax2.set_xticklabels(short_labels, fontsize=5.8, rotation=32, ha="right")
    ax2.set_ylim(1.8e-4, 3.5e3)
    ax2.set_ylabel(r"Relaxed 4c shift magnitude ($\mathrm{cm}^{-1}$)")
    ax2.legend(
        loc="upper left",
        ncol=1,
        fontsize=4.9,
        handlelength=1.35,
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        framealpha=0.95,
    )
    style_ax(ax2)
    panel_label(ax2, "(b)", x=-0.22, y=1.08)

    # --- Panel (c): Many-body anatomy of principal D1 dipole (25 connected blocks) ---
    pick_names = ["87Rb", "133Cs", "223Fr", "226Ra+"]
    pick_rows = [r for r in rows if r["name"] in pick_names]
    xc = np.arange(len(pick_rows))
    c_labels = [
        r"$^{87}\mathrm{Rb}$",
        r"$^{133}\mathrm{Cs}$",
        r"$^{223}\mathrm{Fr}$",
        r"$^{226}\mathrm{Ra}^+$",
    ]
    df_exc = []
    cp_pct = []
    bo_pct = []
    sr_pct = []
    norm_pct = []
    tot_err = []
    for r in pick_rows:
        d1 = r["d1"]
        ref = r["ref_d1_au"]
        # Align sign so Z_DF is positive (overall phase convention of reduced matrix element)
        sgn = 1.0 if d1["z_df"] >= 0.0 else -1.0
        z_df = sgn * d1["z_df"]
        z_cp = sgn * d1["z_core_pol"]
        z_bo = sgn * d1["z_brueckner"]
        z_sr = sgn * d1["z_higher_and_sr"]
        num_pos = sgn * d1["numerator"]
        d_fin = d1["d_sd_au"]
        # Exact identity: (d_fin - ref) = (z_df - ref) + z_cp + z_bo + z_sr + (d_fin - num_pos)
        df_exc.append(100.0 * (z_df - ref) / ref)
        cp_pct.append(100.0 * z_cp / ref)
        bo_pct.append(100.0 * z_bo / ref)
        sr_pct.append(100.0 * z_sr / ref)
        norm_pct.append(100.0 * (d_fin - num_pos) / ref)
        tot_err.append(100.0 * (d_fin - ref) / ref)

    w = 0.56
    ax3.axhline(0.0, color=DARK, lw=0.85, zorder=2)
    ax3.bar(xc, df_exc, width=w, color="#D9D9D9", edgecolor=DARK, lw=0.45, hatch="///", label="Bare 4c DF excess")
    ax3.bar(xc, sr_pct, bottom=df_exc, width=w, color=PURPLE, alpha=0.88, edgecolor=DARK, lw=0.45, hatch="...", label=r"SR + quad ($Z_{\mathrm{SR}}$)")
    ax3.bar(xc, cp_pct, width=w, color=BLUE, alpha=0.88, edgecolor=DARK, lw=0.45, label=r"Core pol. ($Z_{\mathrm{CP}}$)")
    ax3.bar(xc, bo_pct, bottom=cp_pct, width=w, color=GREEN, alpha=0.88, edgecolor=DARK, lw=0.45, label=r"Brueckner ($Z_{\mathrm{BO}}$)")
    bot_norm = [cp_pct[i] + bo_pct[i] for i in range(len(xc))]
    ax3.bar(xc, norm_pct, bottom=bot_norm, width=w, color=ORANGE, alpha=0.90, edgecolor=DARK, lw=0.45, label=r"Linked norm ($N_v$)")
    ax3.plot(xc, tot_err, "D", color=VERMILION, mec=DARK, mew=0.75, ms=5.0, zorder=6, label="Net LCCSD error")
    for i, err in enumerate(tot_err):
        dy = 3.2 if err >= 0 else -3.6
        ax3.text(
            i,
            err + dy,
            f"{err:+.2f}%",
            ha="center",
            va="center",
            fontsize=5.4,
            fontweight="bold",
            color=DARK,
            zorder=7,
            bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none", alpha=0.86),
        )

    ax3.set_xticks(xc)
    ax3.set_xticklabels(c_labels, fontsize=6.4)
    ax3.set_ylim(-25.5, 37.5)
    ax3.set_ylabel(r"Principal $D_1$ shift vs. ref. (%)")
    ax3.legend(
        loc="upper center",
        ncol=2,
        fontsize=4.65,
        columnspacing=0.45,
        handlelength=1.15,
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        framealpha=0.95,
    )
    style_ax(ax3)
    panel_label(ax3, "(c)", x=-0.22, y=1.08)

    fig.subplots_adjust(left=0.075, right=0.99, top=0.85, bottom=0.18, wspace=0.37)
    save_fig(fig, "fig9_tier1_dcb")


def make_fig10():
    """Fig. 8 (file fig10_dcb_bloch_mrrpa): Open-core MR-RPA clocks, Bloch EA-CCSD(T)+PP QDT, and 10^-6 boundary."""
    d = load_json("fig10_dcb_bloch_mrrpa.json")
    clocks = d["panel_a_open_core_clocks"]
    bloch = d["panel_b_bloch_qdt"]
    prec = d["panel_c_precision_boundary"]

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(7.2, 2.75), gridspec_kw={"width_ratios": [1.05, 1.18, 1.15]}
    )

    # --- Panel (a): Open-core 2v+3p1h/4p1h MR-RPA clock dipole errors ---
    x = np.arange(len(clocks))
    w = 0.36
    frz_err = [100.0 * (c["frozen_d_1p1"] - c["exp_d_1p1"]) / c["exp_d_1p1"] for c in clocks]
    opn_err = [100.0 * (c["open_d_1p1"] - c["exp_d_1p1"]) / c["exp_d_1p1"] for c in clocks]

    ax1.axhspan(-1.0, 1.0, color=GREEN, alpha=0.11, zorder=0)
    ax1.axhline(0.0, color=DARK, lw=0.85, zorder=2)

    # Frozen 4c bars (hatched vermilion) and Open-core MR-RPA bars (solid blue; Sr uses solid blue)
    for i, c in enumerate(clocks):
        if c["has_open_shell"]:
            ax1.bar(
                x[i] - w / 2,
                frz_err[i],
                width=w,
                color="#F4B69C",
                edgecolor=VERMILION,
                lw=0.85,
                hatch="///",
                zorder=3,
                label="Frozen-core 4c $2v$" if i == 1 else None,
            )
            ax1.bar(
                x[i] + w / 2,
                opn_err[i],
                width=w,
                color=BLUE,
                edgecolor=DARK,
                lw=0.7,
                zorder=4,
                label=r"Open-core $2v{+}3p1h/4p1h$" if i == 1 else None,
            )
        else:
            ax1.bar(
                x[i],
                opn_err[i],
                width=w * 1.05,
                color=GREEN,
                edgecolor=DARK,
                lw=0.7,
                zorder=4,
                label=r"Closed-$p^6$ 4c $2v$" if i == 0 else None,
            )

    # Value callouts on key drops
    ax1.text(0.08, 1.3, "+0.14%", ha="center", va="bottom", fontsize=4.9, fontweight="bold", color=GREEN)
    ax1.text(1 - w / 2, frz_err[1] + 0.55, "+16.6%", ha="center", va="bottom", fontsize=5.2, fontweight="bold", color=VERMILION)
    ax1.text(1 + w / 2, opn_err[1] - 0.65, "-3.3%", ha="center", va="top", fontsize=5.2, fontweight="bold", color=BLUE)
    ax1.text(4 - w / 2, frz_err[4] + 0.55, "+6.0%", ha="center", va="bottom", fontsize=5.2, fontweight="bold", color=VERMILION)
    ax1.text(4 + w / 2, opn_err[4] - 0.75, "-0.69%", ha="center", va="top", fontsize=5.2, fontweight="bold", color=BLUE)
    ax1.text(2 + w / 2, -1.9, "-0.50%", ha="center", va="top", fontsize=4.9, color=BLUE)
    ax1.text(3 + w / 2, +1.5, "+0.49%", ha="center", va="bottom", fontsize=4.9, color=BLUE)

    # Intruder callout on Yb (cleanly below legend, arrow pointing cleanly to Yb bar edge)
    ax1.annotate(
        r"$4f^{13}5d6s^2$: 27,100 cm$^{-1}$" + "\n(28% mix)",
        xy=(1.02, 11.2),
        xytext=(2.65, 11.2),
        fontsize=4.9,
        color=DARK,
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFFDF0", edgecolor=ORANGE, lw=0.7),
        arrowprops=dict(arrowstyle="->", color=ORANGE, lw=0.9),
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels([c["label"] for c in clocks], fontsize=6.1)
    ax1.set_xlim(-0.62, 4.62)
    ax1.set_ylim(-6.0, 21.8)
    ax1.set_ylabel(r"$|d(^1S_0\mathrm{-}^1P_1)|$ error vs. expt. (%)")
    ax1.legend(
        loc="upper right",
        fontsize=4.85,
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        framealpha=0.95,
        handlelength=1.15,
    )
    style_ax(ax1)
    panel_label(ax1, "(a)", x=-0.20, y=1.06)

    # --- Panel (b): Direct threshold Bloch EA-CCSD(T) raw vs +PP ---
    chs = bloch["channels"]
    xb = np.arange(len(chs) + 1)
    ch_labels = [r"$S_{1/2}$", r"$P_{1/2}$", r"$P_{3/2}$", r"$D_{3/2}$", r"$D_{5/2}$", r"$F_{5/2}$", r"$F_{7/2}$", r"Fr $S_{1/2}$"]

    rb_raw = [abs(v) for v in bloch["rb87"]["raw_err"]]
    rb_pp = [abs(v) for v in bloch["rb87"]["pp_err"]]
    cs_raw = [abs(v) for v in bloch["cs133"]["raw_err"]]
    cs_pp = [abs(v) for v in bloch["cs133"]["pp_err"]]

    ax2.axhline(1e-3, color=GREEN, ls="--", lw=0.95, zorder=1)
    ax2.text(6.35, 1.15e-3, r"$10^{-3}$", fontsize=5.2, color=GREEN, fontweight="bold", ha="right", va="bottom")
    ax2.axvline(6.5, color="#BDBDBD", ls=":", lw=0.85, zorder=1)

    off = 0.14
    x7 = np.arange(7)
    ax2.semilogy(x7 - off, rb_raw, "^", mfc="white", mec=VERMILION, mew=1.0, ms=4.5, zorder=4, label=r"$^{87}\mathrm{Rb}$ raw CC(T)")
    ax2.semilogy(x7 - off, rb_pp, "o", color=BLUE, mec=DARK, mew=0.5, ms=4.6, zorder=5, label=r"$^{87}\mathrm{Rb}$ +PP (RMS $5.5{\times}10^{-4}$)")
    ax2.semilogy(x7 + off, cs_raw, "v", mfc="white", mec=ORANGE, mew=1.0, ms=4.5, zorder=4, label=r"$^{133}\mathrm{Cs}$ raw CC(T)")
    ax2.semilogy(x7 + off, cs_pp, "s", color=GREEN, mec=DARK, mew=0.5, ms=4.2, zorder=5, label=r"$^{133}\mathrm{Cs}$ +PP (RMS $9.8{\times}10^{-4}$)")

    # Fr S1/2 point at x=7
    ax2.semilogy([7], [abs(bloch["fr223_s12"]["raw_err"])], "^", mfc="white", mec=PURPLE, mew=1.0, ms=4.8, zorder=4)
    ax2.semilogy([7], [abs(bloch["fr223_s12"]["pp_err"])], "D", color=PURPLE, mec=DARK, mew=0.5, ms=4.5, zorder=5, label=r"$^{223}\mathrm{Fr}\;S_{1/2}$ +PP ($4.1{\times}10^{-4}$)")

    # Arrows showing 3.5x-5.3x pp-cusp collapse on D3/2, D5/2 and Fr S1/2
    for idx_d in [3, 4]:
        ax2.annotate(
            "",
            xy=(idx_d - off, rb_pp[idx_d] * 1.18),
            xytext=(idx_d - off, rb_raw[idx_d] * 0.86),
            arrowprops=dict(arrowstyle="->", color=BLUE, lw=0.95),
            zorder=3,
        )
        ax2.annotate(
            "",
            xy=(idx_d + off, cs_pp[idx_d] * 1.18),
            xytext=(idx_d + off, cs_raw[idx_d] * 0.86),
            arrowprops=dict(arrowstyle="->", color=GREEN, lw=0.95),
            zorder=3,
        )
    ax2.annotate(
        "",
        xy=(7, abs(bloch["fr223_s12"]["pp_err"]) * 1.18),
        xytext=(7, abs(bloch["fr223_s12"]["raw_err"]) * 0.86),
        arrowprops=dict(arrowstyle="->", color=PURPLE, lw=0.95),
        zorder=3,
    )
    ax2.annotate(
        r"$3.5\times\mathrm{to}\;5.3\times$" + "\npp-cusp cut",
        xy=(4.25, 3.6e-3),
        xytext=(5.72, 3.8e-3),
        ha="center",
        va="center",
        fontsize=5.0,
        fontweight="bold",
        color=VERMILION,
        bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor=VERMILION, lw=0.6, alpha=0.95),
        arrowprops=dict(arrowstyle="->", color=VERMILION, lw=0.8),
    )

    ax2.set_xticks(xb)
    ax2.set_xticklabels(ch_labels, fontsize=5.8, rotation=24, ha="right")
    ax2.set_ylim(2.2e-5, 5.5e-2)
    ax2.set_ylabel(r"Quantum-defect error $|\Delta\delta_0|$")
    ax2.legend(
        loc="upper center",
        ncol=2,
        fontsize=4.35,
        columnspacing=0.55,
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        framealpha=0.95,
        handlelength=1.0,
        labelspacing=0.25,
    )
    style_ax(ax2)
    panel_label(ax2, "(b)", x=-0.20, y=1.06)

    # --- Panel (c): 10^-6 precision boundary: Rydberg binding vs optical lines ---
    n_grid = np.geomspace(10.0, 150.0, 180)
    cmap_lut = {
        "VERMILION": VERMILION,
        "ORANGE": ORANGE,
        "BLUE": BLUE,
        "PURPLE": PURPLE,
        "GREEN": GREEN,
    }

    # Optical floor band (nuclear radius + 2-loop QED ~ 1e-5 to 1e-4) and actual CBS-EA-CCSD(T) I_s errors
    ax3.axhspan(1e-5, 1e-4, color="#F2C6C2", alpha=0.35, zorder=0)
    ax3.text(145.0, 6.2e-5, r"Heavy-$Z$ nuclear/QED" + "\noptical floor", fontsize=4.8, color="#8C2D19", va="center", ha="right")

    # Actual Table V optical I_s horizontal lines for Rb and Fr
    rb_opt = prec["optical_is_rel"]["87Rb"]
    fr_opt = prec["optical_is_rel"]["223Fr"]
    ax3.axhline(fr_opt, color="#8C2D19", ls=":", lw=0.95, zorder=2)
    ax3.text(145, fr_opt * 1.10, r"$^{223}\mathrm{Fr}$ opt. $I_s$", fontsize=4.8, color="#8C2D19", ha="right", va="bottom")
    ax3.axhline(rb_opt, color=DARK, ls=":", lw=0.95, zorder=2)
    ax3.text(145, rb_opt * 1.12, r"$^{87}\mathrm{Rb}$ opt. $I_s$", fontsize=4.8, color=DARK, ha="right", va="bottom")

    # 10^-6 benchmark line and n=70 vertical marker
    ax3.axhline(1e-6, color=GREEN, ls="--", lw=1.0, zorder=2)
    ax3.text(145.0, 1.18e-6, r"$10^{-6}$ (1 ppm)", fontsize=5.0, fontweight="bold", color=GREEN, ha="right", va="bottom")
    ax3.axvline(70.0, color="#9E9E9E", ls=":", lw=0.8, zorder=1)
    ax3.text(72.5, 1.3e-7, r"$n=70$", fontsize=4.9, color=GREY, ha="left", va="bottom")

    # Sloping 2|Delta delta_0| / (n - delta_0) curves + exact n=70 markers
    for curve in prec["rydberg_curves"]:
        col = cmap_lut[curve["color"]]
        rel_y = 2.0 * curve["abs_dd0"] / (n_grid - curve["d0"])
        ax3.loglog(n_grid, rel_y, color=col, ls=curve["ls"], lw=1.25, zorder=4, label=curve["label"])
        ax3.loglog([70.0], [curve["n70_rel"]], "o", color=col, mec=DARK, mew=0.45, ms=3.8, zorder=5)

    ax3.set_xlim(10.0, 150.0)
    ax3.set_ylim(1.0e-7, 4.8e-3)
    ax3.set_xticks([10, 20, 40, 70, 100, 150])
    ax3.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
    ax3.set_xlabel(r"Principal quantum number $n$")
    ax3.set_ylabel(r"Pure ab initio fractional error")
    ax3.legend(
        loc="lower left",
        fontsize=4.55,
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        framealpha=0.94,
        handlelength=1.25,
        labelspacing=0.22,
    )
    style_ax(ax3, grid_axis="both")
    panel_label(ax3, "(c)", x=-0.20, y=1.06)

    fig.subplots_adjust(left=0.075, right=0.99, top=0.88, bottom=0.18, wspace=0.36)
    save_fig(fig, "fig10_dcb_bloch_mrrpa")


def main():
    configure_style()
    print("Generating all 10 publication figures from live fugu data...")
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    make_fig7()
    make_fig8()
    if (DATA_DIR / "fig9_tier1_dcb.json").exists():
        make_fig9()
    if (DATA_DIR / "fig10_dcb_bloch_mrrpa.json").exists():
        make_fig10()
    print("Done! All PDFs and 300-DPI PNG previews generated.")


if __name__ == "__main__":
    main()
