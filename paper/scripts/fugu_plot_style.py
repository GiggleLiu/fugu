"""
Unified publication plotting theme library for `fugu-paper`.

Provides a single Okabe-Ito semantic color palette, typography scale,
axes styling, precision-target and physical-limit bands, callout boxes,
legends, and vector-PDF + 300-DPI PNG export across all paper figures.
"""

from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Semantic Okabe-Ito color system (colorblind-safe & greyscale-distinguishable)
# ---------------------------------------------------------------------------
BLUE = "#0072B2"          # Primary / improved / final method
VERMILION = "#D55E00"     # Baseline / naive failure / hard wall
GREEN = "#009E73"         # Precision target / verified benchmark
ORANGE = "#E69F00"        # Intermediate rung / perturber / secondary
PURPLE = "#CC79A7"        # Special regime / heavy-Z / overlap metric
SKY = "#56B4E9"           # Auxiliary / light-species series

INK = "#1A1F24"           # Primary dark ink for text and spines
DARK = INK                # Backwards-compatible alias
MUTED = "#5C646C"         # Secondary annotations and subtle dividers
GREY = MUTED              # Backwards-compatible alias
GRID = "#CFD6DE"          # Crisp subtle background grid
BORDER = "#C4CCD4"        # Uniform legend and inset border

# Semantic area fills and tints
BAND_TARGET = "#DFF2EA"   # Precision target zone (e.g. +-1%, +-1.5 ppm)
BAND_LIMIT = "#F7D4CF"    # Physical floor / exclusion zone
CALLOUT_BG = "#FFFBF0"    # Warm cream callout box fill
BASELINE_TINT = "#F5C2AA" # Light fill for hatched baseline bars
ZONE_CORE = "#FCEAE2"     # Radial core zone
ZONE_VALENCE = "#E6F1FA"  # Radial valence / cavity zone
ZONE_RYDBERG = "#E6F5EE"  # Radial outer Rydberg zone

PALETTE = {
    "blue": BLUE,
    "vermilion": VERMILION,
    "green": GREEN,
    "orange": ORANGE,
    "purple": PURPLE,
    "sky": SKY,
    "ink": INK,
    "muted": MUTED,
    "grid": GRID,
    "border": BORDER,
    "band_target": BAND_TARGET,
    "band_limit": BAND_LIMIT,
    "callout_bg": CALLOUT_BG,
    "baseline_tint": BASELINE_TINT,
}

LEGEND_SIZES = {
    "md": 6.2,
    "sm": 5.4,
    "xs": 4.7,
}


def apply_theme():
    """Apply unified PRX-grade typography, stroke weights, and legend defaults."""
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
            "mathtext.fontset": "stixsans",
            "font.size": 8.4,
            "axes.titlesize": 8.8,
            "axes.labelsize": 8.5,
            "axes.edgecolor": INK,
            "axes.labelcolor": INK,
            "axes.linewidth": 0.85,
            "xtick.color": INK,
            "ytick.color": INK,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "xtick.minor.width": 0.55,
            "ytick.minor.width": 0.55,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "text.color": INK,
            "legend.fontsize": 6.0,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": BORDER,
            "legend.framealpha": 0.95,
            "legend.fancybox": True,
            "legend.borderpad": 0.34,
            "legend.handlelength": 1.4,
            "grid.color": GRID,
            "grid.linestyle": "--",
            "grid.linewidth": 0.55,
            "grid.alpha": 0.60,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.06,
        }
    )


def style_ax(ax, grid_axis="y", zero_line=False, zero_axis="y"):
    """Apply clean PRX axes styling (no top/right spines, unified dashed grid)."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(INK)
    ax.spines["bottom"].set_color(INK)
    if grid_axis:
        ax.grid(True, axis=grid_axis, linestyle="--", linewidth=0.55, color=GRID, alpha=0.62)
        ax.set_axisbelow(True)
    if zero_line:
        if zero_axis == "y":
            ax.axhline(0.0, color=INK, lw=0.85, zorder=2)
        else:
            ax.axvline(0.0, color=INK, lw=0.85, zorder=2)
    return ax


def panel_label(ax, text, x=-0.16, y=1.04):
    """Place a consistent bold panel identifier such as '(a)' above the axes."""
    return ax.text(
        x,
        y,
        text,
        transform=ax.transAxes,
        fontsize=10.2,
        fontweight="bold",
        va="bottom",
        ha="left",
        color=INK,
    )


def target_band(ax, lo, hi, axis="y", alpha=0.82, zorder=0, label=None):
    """Shade a unified precision-target tolerance band (e.g. +-1% or +-1.5 ppm)."""
    kw = dict(color=BAND_TARGET, alpha=alpha, zorder=zorder, label=label)
    if axis == "y":
        return ax.axhspan(lo, hi, **kw)
    return ax.axvspan(lo, hi, **kw)


def limit_band(ax, lo, hi, axis="y", alpha=0.45, hatch=None, edgecolor=VERMILION, zorder=0, label=None):
    """Shade a unified physical-limit or exclusion zone."""
    kw = dict(facecolor=BAND_LIMIT, alpha=alpha, zorder=zorder, label=label)
    if hatch:
        kw["hatch"] = hatch
        kw["edgecolor"] = edgecolor
        kw["linewidth"] = 0.45
    if axis == "y":
        return ax.axhspan(lo, hi, **kw)
    return ax.axvspan(lo, hi, **kw)


def styled_legend(ax, loc="best", ncol=1, size="sm", **kwargs):
    """Create a legend with unified border, alpha, padding, and preset font size."""
    fs = LEGEND_SIZES.get(size, size)
    defaults = dict(
        loc=loc,
        ncol=ncol,
        fontsize=fs,
        frameon=True,
        facecolor="white",
        edgecolor=BORDER,
        framealpha=0.95,
    )
    defaults.update(kwargs)
    return ax.legend(**defaults)


def callout_box(
    ax,
    text,
    xy,
    xytext=None,
    color=ORANGE,
    bg=CALLOUT_BG,
    fontsize=5.0,
    ha="center",
    va="center",
    bold=False,
    rad=0.0,
    zorder=7,
):
    """Add a unified rounded annotation callout box with optional pointer arrow."""
    bbox = dict(boxstyle="round,pad=0.20", facecolor=bg, edgecolor=color, lw=0.7, alpha=0.96)
    weight = "bold" if bold else "normal"
    txt_color = color if bold and bg == "white" else INK
    if xytext is None:
        return ax.text(
            xy[0],
            xy[1],
            text,
            ha=ha,
            va=va,
            fontsize=fontsize,
            fontweight=weight,
            color=txt_color,
            bbox=bbox,
            zorder=zorder,
        )
    arrowprops = dict(arrowstyle="->", color=color, lw=0.85)
    if rad != 0.0:
        arrowprops["connectionstyle"] = f"arc3,rad={rad}"
    return ax.annotate(
        text,
        xy=xy,
        xytext=xytext,
        ha=ha,
        va=va,
        fontsize=fontsize,
        fontweight=weight,
        color=txt_color,
        bbox=bbox,
        arrowprops=arrowprops,
        zorder=zorder,
    )


def precision_arrow(ax, x, y_from, y_to, color=BLUE, lw=0.95, zorder=3):
    """Draw a vertical before->after precision-improvement arrow."""
    return ax.annotate(
        "",
        xy=(x, y_to),
        xytext=(x, y_from),
        arrowprops=dict(arrowstyle="->", color=color, lw=lw),
        zorder=zorder,
    )


def save_figure(fig, stem, fig_dir: Path, prev_dir: Path, root: Path | None = None, dpi: int = 300):
    """Export both vector PDF and high-DPI PNG preview cleanly."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    prev_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = fig_dir / f"{stem}.pdf"
    png_path = prev_dir / f"{stem}.png"
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=dpi)
    plt.close(fig)
    if root is not None:
        print(f"  saved {pdf_path.relative_to(root)} and {png_path.relative_to(root)}")
    else:
        print(f"  saved {pdf_path} and {png_path}")
