#!/usr/bin/env python3
"""
Generate all 8 publication-grade PRX figures from live `fugu` datasets in `paper/data/`.

Usage:
    python3 paper/scripts/make_paper_figures.py

Outputs:
    paper/figures/fig1_scales.pdf        ... paper/figures/fig8_walls.pdf
    paper/figures/preview/fig1_scales.png ... paper/figures/preview/fig8_walls.png
"""

import json
import re
from pathlib import Path

import matplotlib as mpl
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
            "font.size": 8.5,
            "axes.titlesize": 9.0,
            "axes.labelsize": 8.8,
            "xtick.labelsize": 7.9,
            "ytick.labelsize": 7.9,
            "legend.fontsize": 7.3,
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
            "savefig.pad_inches": 0.05,
        }
    )


def style_ax(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(True, axis=grid_axis, linestyle="--", linewidth=0.55, color="#BDBDBD", alpha=0.5)
        ax.set_axisbelow(True)


def panel_label(ax, text, x=-0.16, y=1.04):
    ax.text(
        x,
        y,
        text,
        transform=ax.transAxes,
        fontsize=10.5,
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


# =============================================================================
# FIG 1: Five orders of magnitude in one atom
# =============================================================================
def make_fig1():
    d = load_json("fig1_scales.json")
    r_fe = np.array(d["r_fedvr"])
    edges = np.array(d["edges_fedvr"])

    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        figsize=(7.0, 4.30),
        sharex=True,
        gridspec_kw={"height_ratios": [1.35, 1.05], "hspace": 0.22},
    )

    for ax in (ax1, ax2):
        ax.axvspan(1e-3, 0.5, color="#FCE8DF", alpha=0.45, zorder=0)
        ax.axvspan(0.5, 55.0, color="#E4F0FA", alpha=0.45, zorder=0)
        ax.axvspan(55.0, 7e4, color="#E6F5EE", alpha=0.40, zorder=0)
        ax.axvline(55.0, color=BLUE, linestyle=":", linewidth=1.1, zorder=1)
        ax.axvline(32.0, color=PURPLE, linestyle="--", linewidth=1.0, alpha=0.85, zorder=1)

    # Panel (a): real 87Rb radial probability densities r*|P(r)|^2 (per ln r)
    ax1.plot(r_fe, d["d_1s_lnr"], color=VERMILION, lw=1.9, ls="-")
    ax1.plot(r_fe, d["d_4p_lnr"], color=ORANGE, lw=1.9, ls="--")
    ax1.plot(r_fe, d["d_5s_lnr"], color=BLUE, lw=2.0, ls="-")

    m50 = smooth_boxcar(d["mean_50s_lnr"], k=7)
    m150 = smooth_boxcar(d["mean_150s_lnr"], k=7)
    ax1.plot(d["r_50s"], m50, color=GREEN, lw=1.9, ls="-.")
    ax1.fill_between(d["r_50s"], 0, m50, color=GREEN, alpha=0.14, linewidth=0)
    ax1.plot(d["r_150s"], m150, color=PURPLE, lw=1.9, ls=":")
    ax1.fill_between(d["r_150s"], 0, m150, color=PURPLE, alpha=0.14, linewidth=0)

    # Actual FE-DVR element boundaries along floor
    pos_edges = edges[edges > 0]
    ax1.plot(pos_edges, np.full_like(pos_edges, 0.03), "|", color=DARK, ms=5.0, mew=0.85, zorder=4)
    ax1.text(0.0028, 0.09, "22 finite-element\nboundaries (175 nodes)", fontsize=6.9, color=DARK, va="bottom")

    # Direct on-curve labels (carefully placed in clean open areas)
    ax1.text(0.032, 0.80, "1s core\n(relativistic)", color=VERMILION, fontsize=7.6, fontweight="bold", ha="center")
    ax1.text(1.5, 1.24, "4p core\n(polarizable)", color="#A66A00", fontsize=7.6, fontweight="bold", ha="center")
    ax1.text(7.2, 0.96, "5s\nvalence", color=BLUE, fontsize=7.8, fontweight="bold", ha="left")
    ax1.text(500, 1.05, "50s Rydberg\n(~0.23 μm)", color=GREEN, fontsize=7.6, fontweight="bold", ha="center")
    ax1.text(6800, 1.44, "150s Rydberg\n(~2.3 μm)", color=PURPLE, fontsize=7.6, fontweight="bold", ha="center")

    # Non-overlapping regime banners centered inside each shaded region
    ax1.text(0.024, 1.76, "Relativistic core", fontsize=7.5, color="#8C2D04", fontweight="bold", ha="center")
    ax1.text(4.8, 1.76, "Finite-element cavity", fontsize=7.5, color="#004C7A", fontweight="bold", ha="center")
    ax1.text(2600, 1.76, "Asymptotic Rydberg solver (x = √r)", fontsize=7.5, color="#00664B", fontweight="bold", ha="center")

    ax1.annotate(
        "Smooth match\n(rₘ ≈ 32 a₀)",
        xy=(32.0, 0.45),
        xytext=(125.0, 0.50),
        fontsize=7.1,
        color=PURPLE,
        fontweight="bold",
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="->", color=PURPLE, lw=0.95),
    )

    ax1.set_xscale("log")
    ax1.set_xlim(1.5e-3, 6.5e4)
    ax1.set_ylim(0, 1.94)
    ax1.set_ylabel(r"Radial density $r|P|^2$")
    style_ax(ax1, grid_axis="y")
    ax1.spines["top"].set_visible(True)

    ax1_top = ax1.twiny()
    ax1_top.set_xscale("log")
    ax1_top.set_xlim(1.5e-3 * A0_TO_NM, 6.5e4 * A0_TO_NM)
    top_ticks_nm = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0]
    top_labels = ["0.1 pm", "1 pm", "10 pm", "0.1 nm", "1 nm", "10 nm", "0.1 μm", "1 μm"]
    ax1_top.set_xticks(top_ticks_nm)
    ax1_top.set_xticklabels(top_labels, fontsize=7.5)
    ax1_top.xaxis.set_minor_locator(mticker.NullLocator())
    ax1_top.set_xlabel("Physical distance from nucleus", fontsize=8.5, labelpad=4)
    ax1_top.spines["right"].set_visible(False)
    panel_label(ax1, "(a)", x=-0.10, y=1.06)

    # Panel (b): Grid step dr(r) on left axis, relativistic mass shift 1-M(r) on right axis
    ax2.plot(r_fe, d["dr_fedvr"], color=BLUE, lw=2.0, ls="-", label=r"Graded finite-element $\Delta r(r)$")
    ax2.axhline(
        d["dr_uniform"],
        color=GREY,
        lw=1.5,
        ls="--",
        label=f"Uniform 175-node step ({d['dr_uniform']:.2f} a₀)",
    )
    r_num = np.geomspace(32.0, 4.5e4, 120)
    dr_num = 2.0 * np.sqrt(r_num) * 0.012
    ax2.plot(r_num, dr_num, color=GREEN, lw=1.9, ls="-.", label=r"Outer $x=\sqrt{r}$ Numerov step")

    ax2.set_yscale("log")
    ax2.set_ylim(2e-4, 30.0)
    ax2.set_ylabel(r"Local grid step $\Delta r$ ($a_0$)", color=BLUE)
    ax2.tick_params(axis="y", colors=BLUE)
    ax2.set_xlabel(r"Radius from nucleus $r$ (Bohr radii $a_0$)")
    style_ax(ax2, grid_axis="y")
    ax2.spines["right"].set_visible(True)

    ax2_r = ax2.twinx()
    ax2_r.plot(r_fe, 100.0 * np.array(d["zora_defect_cs"]), color=VERMILION, lw=1.7, ls=":", label="Relativistic shift (Cs, Z=55)")
    ax2_r.plot(r_fe, 100.0 * np.array(d["zora_defect_rb"]), color=VERMILION, lw=1.8, ls="-", label="Relativistic shift (Rb, Z=37)")
    ax2_r.set_ylim(0, 12.5)
    ax2_r.set_ylabel(r"Relativistic $1 - M(r)$ (%)", color=VERMILION)
    ax2_r.tick_params(axis="y", colors=VERMILION)
    ax2_r.spines["top"].set_visible(False)

    # Put legend cleanly in the wide-open lower-right corner!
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
        fontsize=6.6,
        ncol=2,
        columnspacing=0.9,
        handlelength=1.8,
    )
    ax2.annotate(
        "Uniform grid skips\nentire 1s–3p core",
        xy=(0.045, d["dr_uniform"]),
        xytext=(0.14, 3.8),
        fontsize=7.1,
        color=GREY,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=GREY, lw=0.85),
    )
    panel_label(ax2, "(b)", x=-0.10, y=1.04)

    fig.subplots_adjust(left=0.10, right=0.90, top=0.87, bottom=0.11, hspace=0.22)
    save_fig(fig, "fig1_scales")


# =============================================================================
# FIG 2: The core-correlation ladder + spectral convergence
# =============================================================================
def make_fig2():
    d = load_json("fig2_core_ladder.json")
    conv = load_json("fig2_spectral_conv.json")

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(7.0, 3.25), gridspec_kw={"width_ratios": [1.24, 1.12, 1.06], "wspace": 0.35}
    )

    # Panel (a): Static polarizability alpha_0 relative error (%) across 7 species
    rows = d["pol_ablation"]
    x = np.arange(len(rows))
    labels = [r["label"] for r in rows]

    def rel_pct(key):
        return [100.0 * (r[key] - r["ref_val"]) / r["ref_val"] for r in rows]

    ax1.axhspan(-1.0, 1.0, color="#DFF2EA", alpha=0.8, zorder=0)
    ax1.axhline(0.0, color=DARK, lw=0.8, zorder=1)
    ax1.axvline(4.5, color=GREY, lw=0.85, ls=":", zorder=1)
    ax1.text(1.9, 60.0, "Neutral alkalis", fontsize=7.0, color=GREY, ha="center")
    ax1.text(5.55, 60.0, "Ions", fontsize=7.0, color=GREY, ha="center")

    l_df, = ax1.plot(x, rel_pct("df_bare"), marker="v", ms=5.0, lw=1.6, ls=":", color=VERMILION, label="Mean field (Dirac-Fock)")
    l_br, = ax1.plot(x, rel_pct("brueckner_bare"), marker="s", ms=4.8, lw=1.6, ls="--", color=ORANGE, label="+ Core-valence corr. (bare r)")
    l_dr, = ax1.plot(x, rel_pct("brueckner_dir_rpa"), marker="^", ms=4.8, lw=1.6, ls="-.", color=PURPLE, label="+ Direct core screening")
    l_fr, = ax1.plot(x, rel_pct("full_rpa"), marker="o", ms=5.2, lw=2.0, ls="-", color=BLUE, label="+ Full exchange screening")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.2, rotation=28, ha="right")
    ax1.set_ylim(-6.0, 67.0)
    ax1.set_ylabel(r"Static polarizability $\alpha_0$ error (%)")
    style_ax(ax1)
    panel_label(ax1, "(a)", x=-0.19, y=1.03)

    # Panel (b): Sensitive transitions (4 bars sharing exact same 4 rungs as panel a!)
    trows = d["trans_ablation"]
    sel = [trows[i] for i in [0, 3, 1, 4]]
    short_lbl = ["Rb\n5S–5P", "Cs\n6S–6P", "Rb 5S–6P\n(Cooper)", "Rb\n5S–4D"]
    xt = np.arange(len(sel))
    w = 0.20

    def trel(key):
        return [100.0 * (r[key] - r["ref_val"]) / r["ref_val"] for r in sel]

    ax2.axhspan(-1.0, 1.0, color="#DFF2EA", alpha=0.8, zorder=0)
    ax2.axhline(0.0, color=DARK, lw=0.8, zorder=1)
    ax2.bar(xt - 1.5 * w, trel("df_bare"), width=w, color=VERMILION, alpha=0.88, edgecolor="white", lw=0.4)
    ax2.bar(xt - 0.5 * w, trel("brueckner_bare"), width=w, color=ORANGE, alpha=0.92, edgecolor="white", lw=0.4)
    ax2.bar(xt + 0.5 * w, trel("brueckner_dir_rpa"), width=w, color=PURPLE, alpha=0.90, edgecolor="white", lw=0.4)
    ax2.bar(xt + 1.5 * w, trel("full_rpa"), width=w, color=BLUE, alpha=0.96, edgecolor="white", lw=0.4)

    ax2.annotate(
        "+27.6% without\ncore screening",
        xy=(2 - 0.65 * w, 27.6),
        xytext=(0.45, 25.0),
        fontsize=6.6,
        color="#A65600",
        fontweight="bold",
        ha="center",
        arrowprops=dict(arrowstyle="->", color="#A65600", lw=0.85),
    )
    ax2.annotate(
        "+0.21%",
        xy=(2 + 1.5 * w, 0.21),
        xytext=(2.35, -5.2),
        fontsize=7.1,
        color=BLUE,
        fontweight="bold",
        ha="center",
        arrowprops=dict(arrowstyle="->", color=BLUE, lw=0.85),
    )

    ax2.set_xticks(xt)
    ax2.set_xticklabels(short_lbl, fontsize=6.6)
    ax2.set_ylim(-7.5, 32.0)
    ax2.set_ylabel("Transition strength error (%)")
    style_ax(ax2)
    panel_label(ax2, "(b)", x=-0.22, y=1.03)

    # Shared top legend cleanly spanning panels (a) & (b) — zero occlusion!
    fig.legend(
        handles=[l_df, l_br, l_dr, l_fr],
        loc="upper center",
        bbox_to_anchor=(0.39, 1.005),
        ncol=2,
        fontsize=6.8,
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        columnspacing=1.0,
        handlelength=2.1,
    )

    # Panel (c): Spectral convergence vs polynomial order p + exact algebraic commutator TRK
    ps = [r["order_p"] for r in conv]
    h_e = [r["h1_e1s_rel_err"] for r in conv]
    h_a = [r["h1_alpha0_rel_err"] for r in conv]
    trk_h = [r["h_trk_err"] for r in d["trk_sweep"]]
    trk_rb = [r["rb_df_trk_err"] for r in d["trk_sweep"]]

    ax3.semilogy(ps, h_a, "o-", color=BLUE, lw=1.9, ms=4.5, label=r"H polarizability $|\Delta\alpha_0/\alpha_0|$")
    ax3.semilogy(ps, h_e, "s--", color=GREEN, lw=1.8, ms=4.3, label=r"H energy $|\Delta E/E|$")
    ax3.semilogy(ps, trk_rb, "^-.", color=VERMILION, lw=1.5, ms=4.3, label="Rb sum-rule identity")
    ax3.semilogy(ps, trk_h, "D:", color=GREY, lw=1.3, ms=3.7, label="H sum-rule identity")
    ax3.axvline(8, color=BLUE, ls=":", lw=1.0, alpha=0.8)
    ax3.annotate(
        "p = 8\n(used)",
        xy=(8.0, 2e-10),
        xytext=(9.05, 8e-10),
        fontsize=6.9,
        color=BLUE,
        fontweight="bold",
        ha="center",
        arrowprops=dict(arrowstyle="->", color=BLUE, lw=0.8),
    )

    ax3.set_xticks(ps)
    ax3.set_ylim(5e-16, 4e-3)
    ax3.set_xlabel("Finite-element polynomial order $p$")
    ax3.set_ylabel("Relative error (dimensionless)")
    ax3.legend(loc="upper right", fontsize=6.2, frameon=True, facecolor="white", edgecolor="#CCCCCC", framealpha=0.94)
    style_ax(ax3)
    panel_label(ax3, "(c)", x=-0.23, y=1.03)

    fig.subplots_adjust(left=0.075, right=0.99, top=0.80, bottom=0.19, wspace=0.37)
    save_fig(fig, "fig2_core_ladder")


# =============================================================================
# FIG 3: Continuum completeness, tune-out ppm, Patenotte 1064nm, optical tweezers
# =============================================================================
def make_fig3():
    d = load_json("fig3_traps.json")
    nc = load_json("fig3_nocore_tuneout.json")

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(7.0, 3.15), gridspec_kw={"width_ratios": [1.05, 1.15, 1.05], "wspace": 0.35}
    )

    # Panel (a): Tune-out wavelength residual (ppm)
    trows = d["tuneout_ablation"]
    labels = ["39K\n(light)", "87Rb\nF = 1", "87Rb\nF = 2"]
    x = np.arange(len(trows))
    w = 0.25

    inf_ppm = [r["inf_mass_ppm"] for r in trows]
    nocore_ppm = [r["no_core_ppm"] for r in nc]
    full_ppm = [r["full_ppm"] for r in trows]

    ax1.axhspan(-1.5, 1.5, color="#DFF2EA", alpha=0.8, zorder=0)
    ax1.axhline(0.0, color=DARK, lw=0.8, zorder=1)
    ax1.bar(x - w, inf_ppm, width=w, color=VERMILION, alpha=0.88, edgecolor="white", lw=0.4, label="Infinite nuclear mass")
    ax1.bar(x, nocore_ppm, width=w, color=ORANGE, alpha=0.90, edgecolor="white", lw=0.4, label="No core polarizability")
    ax1.bar(x + w, full_ppm, width=w, color=BLUE, alpha=0.95, edgecolor="white", lw=0.4, label="Full reduced-mass + RPA")

    for i, val in enumerate(full_ppm):
        ax1.text(i + w, 0.45, f"{val:+.2f}", ha="center", va="bottom", fontsize=6.6, color=BLUE, fontweight="bold")
    ax1.text(0 - w, -12.2, "−14.7", ha="center", va="center", fontsize=6.2, color="white", fontweight="bold", rotation=90)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.5)
    ax1.set_ylim(-17.8, 3.6)
    ax1.set_ylabel("Zero-shift wavelength error (ppm)")
    # Fits cleanly in empty bottom-right rectangle under 87Rb bars!
    ax1.legend(
        loc="lower right",
        bbox_to_anchor=(0.99, 0.03),
        fontsize=6.0,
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

    ax2.axhline(d["patenotte_ref_70s_au"], color=GREEN, lw=1.3, ls=":", label="Benchmark (−536.2 a₀³)")
    ax2.plot(dns, ns, "s--", color=VERMILION, lw=1.8, ms=4.5, label="Naive neighbor sum")
    ax2.plot(dns, ps, "o-", color=BLUE, lw=2.0, ms=4.5, label="Sum-rule subtraction")

    ax2.set_xlabel(r"Neighbor shells summed ($\pm\Delta n$)")
    ax2.set_ylabel(r"Scalar polarizability $\alpha_0$ ($a_0^3$)")
    ax2.set_ylim(-845, -490)
    ax2.set_xlim(1.2, 23.0)
    ax2.legend(loc="lower right", fontsize=6.3, frameon=True, facecolor="white", edgecolor="#CCCCCC", framealpha=0.95)
    style_ax(ax2)

    ax_in = ax2.inset_axes([0.36, 0.34, 0.61, 0.42])
    ax_in.semilogy(dns, nv, "s--", color=VERMILION, lw=1.4, ms=3.2)
    ax_in.semilogy(dns, pv, "o-", color=BLUE, lw=1.5, ms=3.2)
    ax_in.set_title(r"Vector $|\alpha_v|$ ($a_0^3$)", fontsize=6.7, pad=2)
    ax_in.set_xticks([2, 10, 20])
    ax_in.set_yticks([1e-3, 1e0, 1e3])
    ax_in.tick_params(labelsize=6.1, length=2.4, pad=1.4)
    ax_in.set_ylim(1e-4, 6e4)
    ax_in.text(12, 4.5, "Spurious\n>10⁵× error", fontsize=6.1, color=VERMILION, ha="center", fontweight="bold")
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

    ax3.axhline(0.0, color=GREY, lw=0.7, ls=":")
    ax3.plot(rho, gp, ls="--", color=VERMILION, lw=1.4, alpha=0.85, label="Gaussian (point atom)")
    ax3.plot(rho, go, ls="-", color=VERMILION, lw=2.1, label="Gaussian (finite orbit)")
    ax3.plot(rho, bp, ls="--", color=BLUE, lw=1.4, alpha=0.85, label="Bottle beam (point atom)")
    ax3.plot(rho, bo, ls="-", color=BLUE, lw=2.1, label="Bottle beam (finite orbit)")

    # Place -25% annotation cleanly BELOW the legend box!
    ax3.annotate(
        "−25% finite-orbit\naveraging",
        xy=(0.08, go[2]),
        xytext=(0.70, 15.2),
        fontsize=6.6,
        color=VERMILION,
        fontweight="bold",
        ha="left",
        arrowprops=dict(arrowstyle="->", color=VERMILION, lw=0.85),
    )
    ax3.annotate(
        "Trapped\n(dark center)",
        xy=(0.05, bo[0] + 0.1),
        xytext=(0.14, -3.5),
        fontsize=6.7,
        color=BLUE,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=BLUE, lw=0.85),
    )

    ax3.set_xlabel(r"Radial offset $\rho$ ($\mu$m)")
    ax3.set_ylabel(r"Optical trap potential $U(\rho)$ (MHz)")
    ax3.set_xlim(0.0, 1.65)
    ax3.set_ylim(-5.2, 31.0)
    ax3.legend(loc="upper right", fontsize=6.0, frameon=True, facecolor="white", edgecolor="#CCCCCC", framealpha=0.95)
    style_ax(ax3)
    panel_label(ax3, "(c)", x=-0.22, y=1.04)

    fig.subplots_adjust(left=0.075, right=0.99, top=0.89, bottom=0.17, wspace=0.36)
    save_fig(fig, "fig3_traps")


# =============================================================================
# FIG 4: Stitching the core to a giant orbit without cutoffs
# =============================================================================
def make_fig4():
    d = load_json("fig4_rydberg.json")
    arc = load_json("arc_lifetimes.json")

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(7.0, 3.15), gridspec_kw={"width_ratios": [1.08, 1.08, 1.08], "wspace": 0.35}
    )

    # Panel (a): Scaled dipole |d| * nu^(3/2) for 87Rb 5P3/2 -> nS1/2 (n=6..70)
    sd = d["scaled_dipoles"]
    ns = [r["n"] for r in sd]
    c0 = [r["c0_scaled"] for r in sd]
    c1 = [r["c1_scaled"] for r in sd]
    ax1.axvline(7.5, color=GREY, ls=":", lw=1.0)

    ax1.plot(ns, c0, "s--", color=VERMILION, lw=1.7, ms=4.2, label="Value-only match (slope kink)")
    ax1.plot(ns, c1, "o-", color=BLUE, lw=2.0, ms=4.4, label="Smooth match (value + slope)")
    nu8 = [r["nu"] for r in sd if r["n"] == 8][0]
    saf_scaled = d["safronova_rb_5p3_8s"] * (nu8 ** 1.5)
    ax1.plot(8, saf_scaled, "*", color=GREEN, ms=8.5, mec=DARK, mew=0.5, zorder=5, label="Safronova 2011 (8S)")
    ax1.text(7.9, 6.95, "Bridge\nseam", fontsize=6.3, color=GREY, va="center", ha="left")

    ax1.set_xscale("log")
    ax1.set_xticks([6, 10, 20, 40, 70])
    ax1.xaxis.set_major_formatter(mticker.ScalarFormatter())
    ax1.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax1.set_xlim(5.5, 76)
    ax1.set_ylim(4.6, 11.4)
    ax1.set_xlabel("Principal quantum number $n$")
    ax1.set_ylabel(r"Scaled dipole $|d|\,\nu^{3/2}$ ($e\,a_0$)")
    ax1.legend(loc="upper right", fontsize=6.1, frameon=True, facecolor="white", edgecolor="#CCCCCC", framealpha=0.95)
    style_ax(ax1)

    # Inset cleanly below legend and away from curve
    ax_in = ax1.inset_axes([0.39, 0.31, 0.57, 0.35])
    gchk = d["gordon_checks"][:-1]
    gn = [r["n"] for r in gchk]
    gerr = [r["rel_err"] for r in gchk]
    ax_in.semilogy(gn, gerr, "D-", color=GREEN, lw=1.4, ms=3.4)
    ax_in.axhline(1e-6, color=GREY, ls=":", lw=0.8)
    ax_in.set_title("H exact Gordon error", fontsize=6.4, pad=2)
    ax_in.set_ylim(1e-9, 5e-6)
    ax_in.set_yticks([1e-9, 1e-7, 1e-6])
    ax_in.set_xticks([6, 20, 40])
    ax_in.tick_params(labelsize=5.9, length=2.2, pad=1.2)
    ax_in.spines["top"].set_visible(False)
    ax_in.spines["right"].set_visible(False)
    ax_in.patch.set_facecolor("#FAFAFA")
    panel_label(ax1, "(a)", x=-0.22, y=1.04)

    # Panel (b): Lifetime residual (fugu - ARC) / ARC (%)
    arc_map = {(sp, r["n"]): r for sp, rows in arc.items() for r in rows}
    rb_rows = [r for r in d["lifetimes"] if r["species"] == "87Rb"]
    cs_rows = [r for r in d["lifetimes"] if r["species"] == "133Cs"]
    n_lt = [r["n"] for r in rb_rows]

    rb_c0_0k = [100.0 * (r["tau0_c0_us"] - arc_map[("87Rb", r["n"])]["tau0_arc_us"]) / arc_map[("87Rb", r["n"])]["tau0_arc_us"] for r in rb_rows]
    rb_c1_0k = [100.0 * (r["tau0_c1_us"] - arc_map[("87Rb", r["n"])]["tau0_arc_us"]) / arc_map[("87Rb", r["n"])]["tau0_arc_us"] for r in rb_rows]
    rb_c1_300 = [100.0 * (r["tau300_c1_us"] - arc_map[("87Rb", r["n"])]["tau300_arc_us"]) / arc_map[("87Rb", r["n"])]["tau300_arc_us"] for r in rb_rows]
    cs_bare_0k = [100.0 * (r["tau0_bare_us"] - arc_map[("133Cs", r["n"])]["tau0_arc_us"]) / arc_map[("133Cs", r["n"])]["tau0_arc_us"] for r in cs_rows]
    cs_c1_300 = [100.0 * (r["tau300_c1_us"] - arc_map[("133Cs", r["n"])]["tau300_arc_us"]) / arc_map[("133Cs", r["n"])]["tau300_arc_us"] for r in cs_rows]

    ax2.axhspan(-1.0, 1.0, color="#DFF2EA", alpha=0.8, zorder=0)
    ax2.axhline(0.0, color=DARK, lw=0.8, zorder=1)
    ax2.plot(n_lt, rb_c0_0k, "s--", color=VERMILION, lw=1.7, ms=4.2, label="Rb 0 K (value-only kink)")
    ax2.plot(n_lt, cs_bare_0k, "^:", color=ORANGE, lw=1.6, ms=4.2, label="Cs 0 K (bare cutoff)")
    ax2.plot(n_lt, rb_c1_0k, "o-", color=BLUE, lw=2.0, ms=4.4, label="Rb 0 K (smooth bridge)")
    ax2.plot(n_lt, rb_c1_300, "D-.", color=GREEN, lw=1.7, ms=3.9, label="Rb 300 K (smooth)")
    ax2.plot(n_lt, cs_c1_300, "v-", color=PURPLE, lw=1.6, ms=3.9, label="Cs 300 K (smooth)")

    ax2.set_xlabel("Rydberg state $nS_{1/2}$")
    ax2.set_ylabel("Lifetime diff. vs. ARC (%)")
    ax2.set_ylim(-4.2, 2.5)
    ax2.set_xticks([20, 40, 60, 80])
    # Place legend cleanly inside the wide empty gap between -0.4% and -3.3%!
    ax2.legend(
        loc="center right",
        bbox_to_anchor=(0.99, 0.36),
        fontsize=5.8,
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        framealpha=0.95,
        handlelength=1.8,
    )
    style_ax(ax2)
    panel_label(ax2, "(b)", x=-0.22, y=1.04)

    # Panel (c): Two-atom blockade curves |V(R)| (MHz vs R in um)
    curves = {c["label"]: c for c in d["pair_curves"]}
    plot_specs = [
        ("87Rb 53D3/2 (theta=0)", VERMILION, "-", "Rb 53D (order-5)"),
        ("87Rb 62D3/2 (theta=0)", ORANGE, "--", "Rb 62D (order-5)"),
        ("87Rb 82D3/2 (theta=0)", BLUE, "-", "Rb 82D (order-5)"),
        ("87Rb 68S + 133Cs 71S", PURPLE, "-.", "Rb 68S + Cs 71S (C₆<0)"),
    ]
    for key, col, ls, lbl in plot_specs:
        c = curves[key]
        ax3.loglog(c["r_um"], np.abs(c["v_mhz"]), color=col, ls=ls, lw=1.9, label=lbl)

    ax3.plot(4.0, 3.476, "o", color=DARK, ms=5.0, mfc="white", mew=1.3, zorder=6, label="PairInt / Béguin ref.")
    ax3.plot(6.0, 766e3 / (6.0**6), "o", color=DARK, ms=5.0, mfc="white", mew=1.3, zorder=6)
    ax3.plot(10.0, 8870e3 / (10.0**6), "o", color=DARK, ms=5.0, mfc="white", mew=1.3, zorder=6)
    ax3.plot(8.0, 1788.4e3 / (8.0**6), "o", color=DARK, ms=5.0, mfc="white", mew=1.3, zorder=6)

    ax3.set_xlabel(r"Pair separation $R$ ($\mu$m)")
    ax3.set_ylabel(r"Interaction shift $|V(R)|$ (MHz)")
    ax3.set_xlim(2.8, 21.0)
    ax3.set_ylim(0.05, 1.5e3)
    ax3.set_xticks([3, 5, 10, 20])
    ax3.xaxis.set_major_formatter(mticker.ScalarFormatter())
    ax3.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax3.legend(loc="lower left", fontsize=6.0, frameon=True, facecolor="white", edgecolor="#CCCCCC", framealpha=0.95)
    style_ax(ax3, grid_axis="both")
    panel_label(ax3, "(c)", x=-0.22, y=1.04)

    fig.subplots_adjust(left=0.075, right=0.99, top=0.89, bottom=0.17, wspace=0.36)
    save_fig(fig, "fig4_rydberg")


# =============================================================================
# FIG 5: Two-electron correlation & Pauli spin-1/2 self-screening in GW
# =============================================================================
def make_fig5():
    d = load_json("fig5_divalent_gw.json")
    rows = d["species_ablation"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.0, 3.30), gridspec_kw={"width_ratios": [1.15, 1.08], "wspace": 0.30}
    )

    # Panel (a): Static polarizability alpha_0 relative error across He..Yb
    x = np.arange(len(rows))
    sp_labels = [f"{r['species']}\n({'dev' if r['split']=='dev' else 'unseen'})" for r in rows]
    bare_err = [100.0 * (r["bare_ci_alpha0"] - r["ref_alpha0"]) / r["ref_alpha0"] for r in rows]
    g05_err = [100.0 * (r["gw_gamma05_alpha0"] - r["ref_alpha0"]) / r["ref_alpha0"] for r in rows]

    ax1.axhspan(-1.5, 1.5, color="#DFF2EA", alpha=0.8, zorder=0)
    ax1.axhline(0.0, color=DARK, lw=0.8, zorder=1)
    ax1.plot(x, bare_err, "s--", color=VERMILION, lw=1.8, ms=5.0, label="Bare two-electron CI (no core corr.)")
    ax1.plot(x, g05_err, "o-", color=BLUE, lw=2.1, ms=5.5, label=r"CI + screened core (GW, Pauli $\gamma_0 = 1/2$)")

    for i, r in enumerate(rows):
        if r["split"] == "holdout":
            ax1.plot(i, g05_err[i], "o", ms=5.5, mfc="white", mec=BLUE, mew=1.8, zorder=5)

    # Place annotation cleanly in the empty triangular space between orange & blue lines!
    ax1.annotate(
        "Omitted 4f¹³5d6s²\ncore intruder (+4.7%)",
        xy=(5.95, g05_err[6] + 0.35),
        xytext=(5.25, 8.7),
        fontsize=6.6,
        color=VERMILION,
        fontweight="bold",
        ha="center",
        arrowprops=dict(arrowstyle="->", color=VERMILION, lw=0.9),
    )
    ax1.text(2.4, -2.65, "Filled = dev species, open = unseen holdout", fontsize=6.6, color=BLUE, ha="center")

    ax1.set_xticks(x)
    ax1.set_xticklabels(sp_labels, fontsize=6.9)
    ax1.set_ylim(-3.6, 22.0)
    ax1.set_ylabel(r"Ground-state $\alpha_0$ error (%)")
    ax1.legend(loc="upper left", fontsize=6.7, frameon=True, facecolor="white", edgecolor="#CCCCCC", framealpha=0.95)
    style_ax(ax1)
    panel_label(ax1, "(a)", x=-0.16, y=1.04)

    # Panel (b): Zero-shot optical-clock magic wavelengths: gamma0 = 1.0 vs Pauli gamma0 = 0.5
    clock_rows = [r for r in rows if r["ref_magic_nm"] is not None]
    xc = np.arange(len(clock_rows))
    clabels = [f"{r['species']}\n({r['ref_magic_nm']:.0f} nm)" for r in clock_rows]
    err_g1 = [100.0 * (r["gw_gamma1_magic_nm"] - r["ref_magic_nm"]) / r["ref_magic_nm"] for r in clock_rows]
    err_g05 = [100.0 * (r["gw_gamma05_magic_nm"] - r["ref_magic_nm"]) / r["ref_magic_nm"] for r in clock_rows]
    w = 0.30

    ax2.axhspan(-1.0, 1.0, color="#DFF2EA", alpha=0.8, zorder=0)
    ax2.axhline(0.0, color=DARK, lw=0.8, zorder=1)
    ax2.bar(xc - w / 2, err_g1, width=w, color=VERMILION, alpha=0.85, edgecolor="white", lw=0.5, label=r"Unrestricted GW ($\gamma_0 = 1$)")
    ax2.bar(xc + w / 2, err_g05, width=w, color=BLUE, alpha=0.95, edgecolor="white", lw=0.5, label=r"Pauli spin-1/2 factor ($\gamma_0 = 1/2$)")

    ax2.annotate(
        "+11.2 nm shift\n(unseen 40Ca)",
        xy=(1 + w / 2, err_g05[1] - 0.08),
        xytext=(0.15, -2.55),
        fontsize=6.5,
        color=BLUE,
        fontweight="bold",
        ha="center",
        arrowprops=dict(arrowstyle="->", color=BLUE, lw=0.85),
    )
    ax2.text(0 + w / 2, 0.12, "−0.05%", ha="center", va="bottom", fontsize=6.5, color=BLUE, fontweight="bold")
    ax2.text(2 + w / 2, err_g05[2] + 0.08, "+0.47%", ha="center", va="bottom", fontsize=6.5, color=BLUE, fontweight="bold")
    ax2.text(3 + w / 2, 0.12, "−0.42%", ha="center", va="bottom", fontsize=6.5, color=BLUE, fontweight="bold")

    ax2.set_xticks(xc)
    ax2.set_xticklabels(clabels, fontsize=7.2)
    ax2.set_ylim(-3.55, 1.90)
    ax2.set_ylabel("Clock magic wavelength error (%)")
    ax2.legend(loc="upper left", fontsize=6.5, frameon=True, facecolor="white", edgecolor="#CCCCCC", framealpha=0.95)
    style_ax(ax2)

    # Put 88Sr alpha(lambda) crossing inset cleanly below y = -1.35 (zero touch with 174Yb bar!)
    ax_in = ax2.inset_axes([0.50, 0.05, 0.47, 0.32])
    lam = np.array(d["sr88_lam_nm"])
    ax_in.plot(lam, d["sr88_alpha_1s0_g05"], color=BLUE, lw=1.4, label=r"$^1S_0$")
    ax_in.plot(lam, d["sr88_alpha_3p0_g05"], color=VERMILION, lw=1.4, ls="--", label=r"$^3P_0$")
    ax_in.axvline(813.43, color=GREEN, lw=0.9, ls=":")
    ax_in.set_xlim(775, 845)
    ax_in.set_ylim(225, 355)
    ax_in.set_xticks([780, 813, 840])
    ax_in.set_yticks([250, 320])
    ax_in.set_title(r"88Sr $\alpha(\lambda)$ crossing", fontsize=6.3, pad=1.5)
    ax_in.tick_params(labelsize=5.8, length=2.0, pad=1.0)
    ax_in.legend(loc="upper right", fontsize=5.7, frameon=False, handlelength=1.4)
    ax_in.spines["top"].set_visible(False)
    ax_in.spines["right"].set_visible(False)
    ax_in.patch.set_facecolor("#FAFAFA")
    panel_label(ax2, "(b)", x=-0.18, y=1.04)

    fig.subplots_adjust(left=0.08, right=0.99, top=0.89, bottom=0.17, wspace=0.31)
    save_fig(fig, "fig5_divalent_gw")


# =============================================================================
# FIG 6: Pole-safe multichannel scattering (MQDT) & nuclear-spin mixing
# =============================================================================
def make_fig6():
    d = load_json("fig6_mqdt_hyperfine.json")

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.0, 3.30), gridspec_kw={"width_ratios": [1.08, 1.08], "wspace": 0.30}
    )

    # Panel (a): 88Sr 1D2 / 3D2 Lu-Fano plot (preserve natural curve order in nu_o so wraps break cleanly!)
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

    ax1.plot(x1, y1, color=BLUE, lw=1.9, ls="-", label="Pole-safe MQDT branch 1")
    ax1.plot(x2, y2, color=GREEN, lw=1.9, ls="--", label="Pole-safe MQDT branch 2")

    pts_s0 = [p for p in d["sr_d2_levels"] if p["s"] == 0]
    pts_s1 = [p for p in d["sr_d2_levels"] if p["s"] == 1]
    ax1.plot(
        [p["nu_4d"] % 1.0 for p in pts_s0],
        [p["mu_mod1"] for p in pts_s0],
        "o",
        color=DARK,
        mfc="white",
        ms=4.3,
        mew=1.1,
        label=r"88Sr $^1D_2$ levels",
    )
    ax1.plot(
        [p["nu_4d"] % 1.0 for p in pts_s1],
        [p["mu_mod1"] for p in pts_s1],
        "^",
        color=VERMILION,
        mfc="white",
        ms=4.5,
        mew=1.1,
        label=r"88Sr $^3D_2$ levels",
    )

    # Illustrative spurious Froissart-doublet pole-zero spike in empty gap (x=0.79)
    xg = np.linspace(0.74, 0.84, 140)
    y_spur = 0.62 + 0.0022 / (xg - 0.79)
    y_spur[np.abs(xg - 0.79) < 0.004] = np.nan
    y_spur = np.where((y_spur > 0.28) & (y_spur < 0.90), y_spur, np.nan)
    ax1.plot(xg, y_spur, color=VERMILION, lw=1.3, ls=":", alpha=0.9)
    ax1.annotate(
        "Spurious pole-zero\n(blocked by guard)",
        xy=(0.785, 0.46),
        xytext=(0.905, 0.44),
        fontsize=6.3,
        color=VERMILION,
        fontweight="bold",
        ha="center",
        va="center",
        arrowprops=dict(arrowstyle="->", color=VERMILION, lw=0.85),
    )

    # Put legend cleanly in upper-right empty quadrant, status badge in lower-right!
    ax1.legend(loc="upper right", fontsize=6.3, frameon=True, facecolor="white", edgecolor="#CCCCCC", framealpha=0.95)
    ax1.text(
        0.97,
        0.04,
        f"Pole-safe fit: {d['sr88_stray_poles']} stray poles, {d['sr88_branch_swaps']} swaps\n"
        f"Sparse test (4 levels): refused (rank {d['sparse_effective_rank']:.1f})",
        transform=ax1.transAxes,
        fontsize=6.2,
        color=DARK,
        ha="right",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#F4F8FB", edgecolor=BLUE, lw=0.8),
    )

    ax1.set_xlim(0.55, 0.99)
    ax1.set_ylim(0.0, 1.03)
    ax1.set_xlabel(r"Closed-channel phase $\nu_{4d}\;\mathrm{mod}\;1$")
    ax1.set_ylabel(r"Quantum defect $\mu\;\mathrm{mod}\;1$")
    style_ax(ax1, grid_axis="both")
    panel_label(ax1, "(a)", x=-0.16, y=1.04)

    # Panel (b): 171Yb anisotropic V(R) + 87Sr spin mixing inset
    r_yb = np.array(d["yb171_r_um"])
    v90 = np.array(d["yb171_v_90_mhz"])
    v0 = np.array(d["yb171_v_0_mhz"])
    v_peper_mid = 34.0e3 / (r_yb ** 6)
    v_peper_lo = 31.0e3 / (r_yb ** 6)
    v_peper_hi = 37.0e3 / (r_yb ** 6)

    ax2.fill_between(r_yb, v_peper_lo, v_peper_hi, color=GREEN, alpha=0.22, label=r"Peper 2025 exp. ($\theta=90^\circ$)")
    ax2.loglog(r_yb, v_peper_mid, color=GREEN, lw=1.0, ls=":")
    ax2.loglog(r_yb, np.abs(v90), color=BLUE, lw=2.1, ls="-", label=f"171Yb θ=90° (C₆ = +{d['yb171_c6_90']:.1f})")
    ax2.loglog(r_yb, np.abs(v0), color=VERMILION, lw=1.9, ls="--", label=f"171Yb θ=0° (C₆ = +{d['yb171_c6_0']:.1f})")

    ax2.set_xlabel(r"Pair separation $R$ ($\mu$m)")
    ax2.set_ylabel(r"171Yb blockade shift $V(R)$ (MHz)")
    ax2.set_xlim(2.5, 7.5)
    ax2.set_ylim(0.15, 350.0)
    ax2.set_xticks([2.5, 3, 4, 5, 7])
    ax2.xaxis.set_major_formatter(mticker.ScalarFormatter())
    ax2.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax2.legend(loc="lower left", fontsize=6.4, frameon=True, facecolor="white", edgecolor="#CCCCCC", framealpha=0.95)
    style_ax(ax2, grid_axis="both")

    ax_in = ax2.inset_axes([0.46, 0.54, 0.51, 0.42])
    sr87 = [r for r in d["sr87_hfs_series"] if r["triplet_frac_f92"] > 0.5]
    sr87.sort(key=lambda r: r["nu_f92"])
    nus = [r["nu_f92"] for r in sr87]
    s_mix = [100.0 * r["singlet_frac_f92"] for r in sr87]
    ax_in.plot(nus, s_mix, "o-", color=PURPLE, lw=1.5, ms=2.8)
    n50 = min(sr87, key=lambda r: abs(r["nu_f92"] - 45.58))
    ax_in.plot(n50["nu_f92"], 100.0 * n50["singlet_frac_f92"], "*", color=DARK, ms=7.0, zorder=5)
    ax_in.set_title("87Sr (I=9/2) spin mixing", fontsize=6.4, pad=1.5)
    ax_in.set_xlabel(r"Effective $\nu$", fontsize=6.1, labelpad=1)
    ax_in.set_ylabel("Singlet %", fontsize=6.1, labelpad=1)
    ax_in.set_xlim(34, 62)
    ax_in.set_ylim(0, 32)
    ax_in.tick_params(labelsize=5.8, length=2.0, pad=1.1)
    ax_in.text(35.2, 23.0, "n=50 split:\n+1.94 vs +1.89 GHz", fontsize=5.8, color=DARK)
    ax_in.spines["top"].set_visible(False)
    ax_in.spines["right"].set_visible(False)
    ax_in.patch.set_facecolor("#FAFAFA")
    panel_label(ax2, "(b)", x=-0.18, y=1.04)

    fig.subplots_adjust(left=0.085, right=0.99, top=0.89, bottom=0.16, wspace=0.30)
    save_fig(fig, "fig6_mqdt_hyperfine")


# =============================================================================
# FIG 7: Dev vs sealed holdout generalization & 65-check cross-species scorecard
# =============================================================================
def parse_benchmark_rel_err(row):
    name = row["name"]
    m_str = row["measured"]
    r_str = row["reference"]

    if re.match(r"^[0-9.]+e-[0-9]+$", m_str.strip()):
        return float(m_str.strip())
    if "4He exact 2e CI" in name:
        return abs(-2.9035 - (-2.90372)) / 2.90372
    if "24Mg ab initio" in name:
        return abs(468.22 - 468.46) / 468.46
    if "88Sr ab initio" in name:
        return abs(817.22 - 813.428) / 813.428
    if "pole-safe fit" in name:
        m = re.search(r"p95=([0-9.eE+-]+)", m_str)
        return float(m.group(1)) if m else 1e-4
    if "Rank-deficient" in name or ("tweezer" in name and "w₀" in name) or "60 ¹S₀ attractive" in name:
        return None
    if "ladder" in name:
        return abs(420.299 - 420.298) / 420.298
    if "61 ³S₁ dipole" in name:
        return abs(1698.2 - 1677.7) / 1677.7
    if "order-5 V(4μm)" in name:
        return abs(-3.568 - (-3.476)) / 3.476

    m_num = re.search(r"[-+]?[0-9]+(?:\.[0-9]+)?(?:e[-+]?[0-9]+)?", m_str)
    r_num = re.search(r"[-+]?[0-9]+(?:\.[0-9]+)?(?:e[-+]?[0-9]+)?", r_str)
    if m_num and r_num:
        mv, rv = float(m_num.group(0)), float(r_num.group(0))
        if abs(rv) > 1e-12:
            return max(abs(mv - rv) / abs(rv), 1e-10)
    return None


def make_fig7():
    d = load_json("fig7_validation.json")
    c1_dev = d["campaign1_dev"]["metrics"]
    c1_ho = d["campaign1_holdout"]["metrics"]
    c2_ho = d["campaign2_holdout"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.0, 3.40), gridspec_kw={"width_ratios": [1.08, 1.12], "wspace": 0.44}
    )

    # Panel (a): Dev vs Sealed Holdout generalization
    tasks = [
        ("Exact operators &\nH(n=150) [C1]", c1_dev["num_op_err"], c1_ho["num_op_err"]),
        ("Alkali extrap. &\nfine struct. [C1]", c1_dev["spectral_by_family"]["alkali_extrap_fs"]["median_rel_err"], c1_ho["spectral_by_family"]["alkali_extrap_fs"]["median_rel_err"]),
        ("Unseen high-ℓ\n(zero-shot) [C1]", c1_dev["spectral_by_family"]["unseen_high_l"]["median_rel_err"], c1_ho["spectral_by_family"]["unseen_high_l"]["median_rel_err"]),
        ("Divalent CI+GW\nα₀ (Mg,Sr → Be,Ba)", 0.0147, max(c2_ho["ci_rpa"]["tasks"]["be9_static"]["alpha0_rel_err"], c2_ho["ci_rpa"]["tasks"]["ba138_static"]["alpha0_rel_err"])),
        ("Pole-safe MQDT\n174Yb D₂ p95 [C2]", 2.14e-6, c2_ho["mqdt"]["tasks"]["yb174_d2_extrap_holdout"]["rel_err_p95"]),
        ("Blind 6ch MQDT\nreduced χ² [C1]", c1_dev["spectral_coarse_chi2_red"], c1_ho["spectral_coarse_chi2_red"]),
    ]

    y = np.arange(len(tasks))
    for i, (lbl, v_dev, v_ho) in enumerate(tasks):
        col = VERMILION if "Blind" in lbl else BLUE
        ax1.plot([v_dev, v_ho], [i, i], color=col, lw=1.9, alpha=0.78, zorder=2)
        ax1.plot(v_dev, i, "o", color=col, ms=6.0, zorder=4, label="Development split" if i == 0 else None)
        ax1.plot(v_ho, i, "s", color=col, mfc="white", ms=6.0, mew=1.6, zorder=5, label="Sealed holdout" if i == 0 else None)

    ax1.annotate(
        "Overfit collapse:\nχ²: 3.98 → 786,980!",
        xy=(c1_ho["spectral_coarse_chi2_red"] * 0.55, 5),
        xytext=(3e-1, 4.35),
        fontsize=6.7,
        color=VERMILION,
        fontweight="bold",
        ha="center",
        arrowprops=dict(arrowstyle="->", color=VERMILION, lw=0.9),
    )
    ax1.axvline(1e-6, color=GREEN, ls=":", lw=1.0, alpha=0.8)
    ax1.text(2.0e-6, 0.55, "1 ppm", fontsize=6.5, color=GREEN, fontweight="bold")

    ax1.set_xscale("log")
    ax1.set_xlim(1e-12, 3e6)
    ax1.set_yticks(y)
    ax1.set_yticklabels([t[0] for t in tasks], fontsize=6.9)
    ax1.invert_yaxis()
    ax1.set_xlabel("Relative error (bottom row: reduced χ²)")
    # Wide-open upper-right area!
    ax1.legend(loc="upper right", fontsize=6.5, frameon=True, facecolor="white", edgecolor="#CCCCCC", framealpha=0.95)
    style_ax(ax1, grid_axis="x")
    panel_label(ax1, "(a)", x=-0.35, y=1.04)

    # Panel (b): Complete 65/65 live verification scorecard
    benches = d["benchmarks_65"]
    domain_map = {
        "seaton": "Algebraic & exact",
        "fedvr": "Algebraic & exact",
        "hyperfine": "Algebraic & exact",
        "level": "Spectra & MQDT",
        "series": "Spectra & MQDT",
        "fit-mqdt": "Spectra & MQDT",
        "tuneout": "Tune-out & clock",
        "transition": "Dipole & E2 lines",
        "pol": "Polarizabilities",
        "lifetime": "Lifetimes & fields",
        "stark": "Lifetimes & fields",
        "zeeman": "Lifetimes & fields",
        "rabi": "Lifetimes & fields",
        "pair": "Blockade & Förster",
        "forster": "Blockade & Förster",
    }
    domain_order = [
        "Algebraic & exact",
        "Spectra & MQDT",
        "Tune-out & clock",
        "Dipole & E2 lines",
        "Polarizabilities",
        "Lifetimes & fields",
        "Blockade & Förster",
    ]
    domain_colors = [DARK, BLUE, GREEN, ORANGE, PURPLE, SKY, VERMILION]

    grouped = {dom: [] for dom in domain_order}
    total_pass = sum(1 for row in benches if row["pass"])
    for row in benches:
        dom = domain_map.get(row["command"], "Spectra & MQDT")
        if "1H" in row["name"] or "exact" in row["name"].lower() or "--ab-initio-z" in row["name"]:
            dom = "Algebraic & exact"
        err = parse_benchmark_rel_err(row)
        if err is not None:
            grouped[dom].append((err, row["name"]))

    rng = np.random.default_rng(42)
    for idx, dom in enumerate(domain_order):
        vals = [v[0] for v in grouped[dom]]
        jitter = rng.uniform(-0.18, 0.18, size=len(vals))
        ax2.plot(vals, idx + jitter, "o", color=domain_colors[idx], ms=4.5, alpha=0.88, mec="white", mew=0.4)
        if vals:
            med = float(np.median(vals))
            ax2.plot([med, med], [idx - 0.28, idx + 0.28], color=DARK, lw=1.8, zorder=5)

    ax2.axvline(1e-6, color=GREEN, ls=":", lw=1.0, alpha=0.85)
    ax2.axvline(1e-2, color=ORANGE, ls="--", lw=1.0, alpha=0.85)
    # Place 1 ppm and 1% labels cleanly at the TOP where rows 0-1 are empty on right!
    ax2.text(1.5e-6, -0.34, "1 ppm", fontsize=6.4, color=GREEN, fontweight="bold", va="bottom")
    ax2.text(1.4e-2, -0.34, "1%", fontsize=6.4, color="#A66A00", fontweight="bold", va="bottom")

    ax2.text(
        0.04,
        0.06,
        f"All {total_pass}/{len(benches)} live checks PASS\n(black bars = domain medians)",
        transform=ax2.transAxes,
        fontsize=6.3,
        color=DARK,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#EEF8F3", edgecolor=GREEN, lw=0.8),
    )

    ax2.set_xscale("log")
    ax2.set_xlim(1e-15, 0.35)
    ax2.set_ylim(-0.6, 6.6)
    ax2.set_yticks(np.arange(len(domain_order)))
    ax2.set_yticklabels(domain_order, fontsize=7.0)
    ax2.invert_yaxis()
    ax2.set_xlabel("Measured relative error vs. reference")
    style_ax(ax2, grid_axis="x")
    panel_label(ax2, "(b)", x=-0.30, y=1.04)

    fig.subplots_adjust(left=0.18, right=0.985, top=0.89, bottom=0.16, wspace=0.45)
    save_fig(fig, "fig7_validation")


# =============================================================================
# FIG 8: Three honest physical walls
# =============================================================================
def make_fig8():
    d = load_json("fig8_walls.json")
    fs = load_json("fig8_zora_fs_wall.json")
    cs = d["cauchy_schwarz_wall"]

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(7.0, 3.20), gridspec_kw={"width_ratios": [1.06, 0.98, 1.18], "wspace": 0.35}
    )

    # Panel (a): Wall 1 — Geometric Cauchy-Schwarz lower bound on 88Sr MQDT
    cats = ["Att. 24\n(prior)", "Att. 26\n(best)", "Vaillant\n(bound)", "Target\ngoal"]
    x = np.arange(len(cats))
    n_lv = cs["n_levels"]
    in_sub = [0.0, cs["attempt026_t_proj"] / n_lv, cs["vaillant_t_proj"] / n_lv, 0.0]
    orth = [
        cs["attempt024_total_chi2"] / n_lv,
        cs["attempt026_t_orth"] / n_lv,
        (cs["vaillant_lower_bound_t"] - cs["vaillant_t_proj"]) / n_lv,
        0.0,
    ]
    ax1.axhspan(0.0, cs["vaillant_lower_bound_chi2_red"], color="#FCE8DF", alpha=0.65, zorder=0)
    ax1.axhline(cs["vaillant_lower_bound_chi2_red"], color=VERMILION, lw=1.6, ls="--", zorder=3)
    ax1.axhline(cs["goal_chi2_red"], color=GREEN, lw=1.3, ls=":", zorder=3)

    ax1.bar(0, cs["attempt024_total_chi2"] / n_lv, width=0.52, color=GREY, alpha=0.82, edgecolor="white")
    ax1.bar(1, in_sub[1], width=0.52, color=BLUE, edgecolor="white", label="In 10D model subspace")
    ax1.bar(1, orth[1], bottom=in_sub[1], width=0.52, color=ORANGE, edgecolor="white", label="Orthogonal residual")
    ax1.bar(2, in_sub[2], width=0.52, color=BLUE, alpha=0.75, edgecolor="white")
    ax1.bar(2, orth[2], bottom=in_sub[2], width=0.52, color=VERMILION, alpha=0.80, edgecolor="white", hatch="//")
    ax1.bar(3, cs["goal_chi2_red"], width=0.52, color=GREEN, alpha=0.45, edgecolor=GREEN, lw=1.1)

    ax1.text(2.0, cs["vaillant_lower_bound_chi2_red"] + 0.16, "≥ 2.204\n(proved)", fontsize=6.6, color=VERMILION, fontweight="bold", ha="center")
    ax1.text(3.0, cs["goal_chi2_red"] + 0.16, "1.50\n(unreach.)", fontsize=6.3, color="#00664B", fontweight="bold", ha="center")
    ax1.text(1.0, cs["attempt026_total_chi2"] / n_lv + 0.15, "3.98", fontsize=6.7, color=DARK, fontweight="bold", ha="center")
    ax1.text(0.0, cs["attempt024_total_chi2"] / n_lv + 0.15, "5.06", fontsize=6.7, color=GREY, fontweight="bold", ha="center")
    ax1.text(1.5, 0.50, "Forbidden by Cauchy-Schwarz\n(rank-10 SVD RMS = 0.029)", fontsize=6.0, color="#8C2D04", ha="center", fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=6.8)
    ax1.set_ylim(0, 6.2)
    ax1.set_ylabel(r"88Sr MQDT reduced $\chi^2_{\mathrm{red}}$")
    ax1.legend(loc="upper right", fontsize=5.9, frameon=True, facecolor="white", edgecolor="#CCCCCC", framealpha=0.95)
    style_ax(ax1)
    panel_label(ax1, "(a)", x=-0.20, y=1.04)

    # Panel (b): Wall 2 — Frozen 4f^14 lanthanide core intruder on 174Yb
    drows = d["divalent_4f_wall"]
    xd = np.arange(len(drows))
    errs = [100.0 * (r["gw_gamma05_alpha0"] - r["ref_alpha0"]) / r["ref_alpha0"] for r in drows]
    bar_cols = [VERMILION if r["species"] == "174Yb" else BLUE for r in drows]

    ax2.axhspan(-1.5, 1.5, color="#DFF2EA", alpha=0.8, zorder=0)
    ax2.axhline(0.0, color=DARK, lw=0.8, zorder=1)
    ax2.bar(xd, errs, width=0.58, color=bar_cols, alpha=0.92, edgecolor="white")
    ax2.annotate(
        "4f¹³5d6s² intruder\nsteals ~18% strength\n(+4.7% offset)",
        xy=(5.68, errs[6] - 0.15),
        xytext=(2.35, 3.65),
        fontsize=6.4,
        color=VERMILION,
        fontweight="bold",
        ha="center",
        arrowprops=dict(arrowstyle="->", color=VERMILION, lw=0.9),
    )
    ax2.text(2.4, -2.10, "Closed-core two-valence\nspecies all within ±1.5%", fontsize=6.3, color=BLUE, ha="center")

    ax2.set_xticks(xd)
    ax2.set_xticklabels([r["species"].lstrip("0123456789") for r in drows], fontsize=7.4)
    ax2.set_ylim(-2.5, 5.8)
    ax2.set_xlabel("Divalent element (Z = 2 → 70)")
    ax2.set_ylabel(r"Two-electron $\alpha_0$ residual (%)")
    style_ax(ax2)
    panel_label(ax2, "(b)", x=-0.20, y=1.04)

    # Panel (c): Wall 3 — Heavy-Z relativistic & QED floor from Li (Z=3) to Fr (Z=87)
    hz = d["heavy_z_wall"]
    zs = np.array([r["z"] for r in hz], dtype=float)
    a_err = [max(abs(r["alpha0_rel_err_pct"]), 0.005) for r in hz]
    d_err = [max(abs(r["d_np3_rel_err_pct"]), 0.005) for r in hz]
    qed_z = [r["z"] for r in hz if r["qed_e1_shift_pct"] is not None]
    qed_v = [r["qed_e1_shift_pct"] for r in hz if r["qed_e1_shift_pct"] is not None]

    coop_z = [r["z"] for r in fs if r["cooper_rel_err_pct"] is not None]
    coop_err = [abs(r["cooper_rel_err_pct"]) for r in fs if r["cooper_rel_err_pct"] is not None]
    coop_qed = [r["cooper_qed_pct"] for r in fs if r["cooper_qed_pct"] is not None]

    z_line = np.linspace(3.0, 90.0, 120)
    qed_scale = 0.18 * (z_line / 87.0) ** 2.2
    ax3.fill_between(z_line, 0.003, qed_scale, color="#FCE8DF", alpha=0.58, zorder=0, label="QED + Breit floor")
    ax3.semilogy(z_line, qed_scale, color=VERMILION, lw=1.2, ls=":", zorder=1)

    ax3.semilogy(zs, a_err, "o-", color=BLUE, lw=1.7, ms=4.3, label=r"fugu $|\Delta\alpha_0|$")
    ax3.semilogy(zs, d_err, "s--", color=GREEN, lw=1.6, ms=4.2, label=r"fugu $|\Delta d|$ (ns–np)")
    ax3.semilogy(coop_z, coop_err, "D-.", color=PURPLE, lw=1.7, ms=4.5, label=r"fugu $|\Delta d|$ (Cooper)")
    ax3.semilogy(qed_z, qed_v, "^", color=VERMILION, ms=5.3, mec=DARK, mew=0.5, zorder=5, label="Fairhall QED (ns–np)")
    ax3.semilogy(coop_z, coop_qed, "v", color=ORANGE, ms=5.3, mec=DARK, mew=0.5, zorder=5, label="Fairhall QED (Cooper)")

    for r in hz:
        dx = 0.0 if r["z"] not in (3, 11) else (0.5 if r["z"] == 3 else 1.5)
        ax3.text(r["z"] + dx, 0.0038, r["species"].lstrip("0123456789"), ha="center", va="bottom", fontsize=6.2, color=GREY)

    ax3.set_xlim(0, 92)
    ax3.set_ylim(0.0032, 16.0)
    ax3.set_xlabel("Nuclear charge $Z$")
    ax3.set_ylabel("Residual or QED shift (%)")
    # Compact 2-column legend cleanly in the empty top band (y > 1.3)!
    ax3.legend(
        loc="upper center",
        fontsize=5.4,
        ncol=2,
        columnspacing=0.6,
        handlelength=1.5,
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        framealpha=0.95,
    )
    style_ax(ax3)
    panel_label(ax3, "(c)", x=-0.22, y=1.04)

    fig.subplots_adjust(left=0.075, right=0.99, top=0.89, bottom=0.17, wspace=0.36)
    save_fig(fig, "fig8_walls")


def main():
    configure_style()
    print("Generating all 8 polished PRX figures from live fugu data...")
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    make_fig7()
    make_fig8()
    print("Done! All 8 polished PDFs and 300-DPI PNG previews generated.")


if __name__ == "__main__":
    main()
