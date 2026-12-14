"""Grotrian (term) diagrams as publication-grade SVG.

Input is plain data: levels with energy, term and J; transitions between them; an ionization limit;
optional Rydberg series. The library decides layout: centered term columns, a linear (or broken)
energy axis, fine-structure fans, collision-free horizontal wavelength pills, spread attachment
points, and a clean micro-legend. No knowledge of any particular element.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from html import escape

L_LETTERS = "SPDFGHIKLMNOQ"
SUPERSCRIPT = str.maketrans("0123456789+-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻")
SUBSCRIPT = str.maketrans("0123456789/", "₀₁₂₃₄₅₆₇₈₉⸝")


def term_symbol(mult: int, L: int, J: str | None = None) -> str:
    """Term symbol as SVG markup: superscript multiplicity, letter, subscript J."""
    s = f'<tspan dy="-0.36em" font-size="72%">{mult}</tspan><tspan dy="0.36em">{L_LETTERS[L]}</tspan>'
    if J is not None:
        s += f'<tspan dy="0.28em" font-size="72%">{J}</tspan><tspan dy="-0.28em"></tspan>'
    return s


def _cfg(c: str) -> str:
    """Configuration with superscript occupation numbers written as ^2 or ²."""
    c = escape(c)
    return re.sub(
        r"\^(\d+)",
        lambda m: f'<tspan dy="-0.36em" font-size="72%">{m.group(1)}</tspan><tspan dy="0.36em"></tspan>',
        c,
    )


def _plain_len(svg_markup: str) -> int:
    return len(re.sub(r"<[^>]+>", "", svg_markup))


@dataclass
class Level:
    key: str
    energy: float  # cm^-1 above the ground state
    mult: int
    L: int
    J: str  # "0", "1", "3/2", ...
    config: str = ""  # e.g. "5s5p"


@dataclass
class Transition:
    lower: str
    upper: str
    wavelength_nm: float
    label: str | None = None
    style: str = "solid"  # "solid", "dashed" (weak or forbidden)


@dataclass
class Series:
    mult: int
    L: int
    energies: list[float]  # energies of series members, cm^-1
    label: str = ""


@dataclass
class Options:
    width: float = 460
    height: float = 324
    axis: bool = True
    axis_unit: str = "cm⁻¹"
    font: str = '-apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif'
    mono_font: str = 'ui-monospace, "SF Mono", SFMono-Regular, Menlo, monospace'
    font_size: float = 9.5
    min_label_gap: float = 13.0
    fan_min_gap: float = 10.8
    level_color: str = "#1b2421"
    muted: str = "#64726d"
    ion_label: str = "ionization limit"


def wavelength_color(nm: float) -> str:
    """High-contrast spectral colour for a vacuum wavelength; legible on light and dark cards."""
    if nm < 380:
        return "#6d28d9"
    if nm > 780:
        return "#9f1239" if nm < 1500 else "#7c5840"
    stops = [
        (380, (109, 40, 217)),
        (430, (37, 99, 235)),
        (470, (2, 132, 199)),
        (505, (13, 148, 136)),
        (545, (21, 128, 61)),
        (580, (180, 83, 9)),
        (615, (217, 70, 15)),
        (660, (205, 36, 36)),
        (715, (175, 24, 34)),
        (780, (148, 20, 42)),
    ]
    for (a, ca), (b, cb) in zip(stops, stops[1:]):
        if a <= nm <= b:
            t = (nm - a) / (b - a)
            return "#%02x%02x%02x" % tuple(round(ca[i] + t * (cb[i] - ca[i])) for i in range(3))
    return "#64726d"


def _spread(items: list[tuple[float, object]], gap: float, lo: float, hi: float) -> list[tuple[float, object]]:
    """1D label placement: keep order, move items apart to at least `gap`, stay within [lo, hi]."""
    if not items:
        return []
    items = sorted(items, key=lambda t: t[0])
    pos = [p for p, _ in items]
    for _ in range(250):
        moved = False
        for i in range(1, len(pos)):
            d = pos[i] - pos[i - 1]
            if d < gap:
                push = (gap - d) / 2
                pos[i - 1] -= push
                pos[i] += push
                moved = True
        pos = [min(max(p, lo), hi) for p in pos]
        if not moved:
            break
    return list(zip(pos, [o for _, o in items]))


def _fmt_nm(nm: float, decimals: int = 0) -> str:
    if nm >= 1000:
        return f"{nm / 1000:.3g} µm"
    return f"{nm:.{decimals}f}"


def _segs_intersect(
    ax: float, ay: float, bx: float, by: float, cx: float, cy: float, dx: float, dy: float
) -> bool:
    def ccw(px: float, py: float, qx: float, qy: float, rx: float, ry: float) -> float:
        return (rx - px) * (qy - py) - (ry - py) * (qx - px)

    d1, d2 = ccw(ax, ay, bx, by, cx, cy), ccw(ax, ay, bx, by, dx, dy)
    d3, d4 = ccw(cx, cy, dx, dy, ax, ay), ccw(cx, cy, dx, dy, bx, by)
    return (d1 * d2 < 0) and (d3 * d4 < 0)


def _box_overlap_area(a: tuple[float, float, float, float], b: tuple[float, float, float, float], pad: float = 0.0) -> float:
    ax0, ay0, ax1, ay1 = a[0] - pad, a[1] - pad, a[2] + pad, a[3] + pad
    bx0, by0, bx1, by1 = b
    ox = min(ax1, bx1) - max(ax0, bx0)
    oy = min(ay1, by1) - max(ay0, by0)
    return ox * oy if ox > 0 and oy > 0 else 0.0


def _pt_seg_dist(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
    dx, dy = x2 - x1, y2 - y1
    l2 = dx * dx + dy * dy
    if l2 <= 1e-9:
        return math.hypot(px - x1, py - y1)
    t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / l2))
    return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))


def render(
    levels: list[Level],
    transitions: list[Transition],
    limit: float | None = None,
    series: list[Series] = (),
    opts: Options = Options(),
    title: str = "",
) -> str:
    o = opts
    W, H = o.width, o.height
    ax_w = 38.0 if o.axis else 8.0
    right = 14.0
    top, bottom = 36.0, 24.0
    emax = max([lv.energy for lv in levels] + [limit or 0.0]) or 1.0
    elow = max(lv.energy for lv in levels) if levels else emax
    span = H - top - bottom
    broken = bool(limit) and elow < 0.7 * limit
    if broken:
        e_cut = elow * 1.12
        y_cut = H - bottom - 0.82 * span

        def y_of(e: float) -> float:
            if e <= e_cut:
                return H - bottom - e / e_cut * 0.82 * span
            return y_cut - 6.0 - (min(e, limit) - e_cut) / (limit - e_cut) * (0.18 * span - 6.0)
    else:
        e_cut = emax

        def y_of(e: float) -> float:
            return H - bottom - e / emax * span

    # Columns: one per (multiplicity, L); clamp width so 2-column alkali diagrams stay well-proportioned.
    terms = sorted({(lv.mult, lv.L) for lv in levels} | {(s.mult, s.L) for s in series})
    ncol = max(len(terms), 1)
    plot_w = W - ax_w - right
    cw = min(plot_w / ncol, 146.0 if ncol == 2 else 112.0)
    used_w = cw * ncol
    left_pad = ax_w + (plot_w - used_w) / 2.0
    col_x = {t: left_pad + i * cw for i, t in enumerate(terms)}
    seg = min(cw * 0.56, 68.0)
    seg_x = {t: col_x[t] + (cw - seg) / 2.0 - cw * 0.07 for t in terms}

    out: list[str] = []
    css = (
        f"text{{font-family:{o.font};font-size:{o.font_size}px;fill:var(--diag-ink,{o.level_color})}}"
        f".mu{{fill:var(--diag-muted,{o.muted})}}"
        f".ax-lbl{{font-family:{o.mono_font};font-size:{o.font_size - 1.1:.1f}px;fill:var(--diag-muted,{o.muted})}}"
        f".j-lbl{{font-family:{o.mono_font};font-size:{o.font_size - 1.5:.1f}px;fill:var(--diag-muted,{o.muted})}}"
        f".lv-lbl{{font-size:{o.font_size - 0.3:.1f}px;font-weight:550}}"
        f".lv-halo{{font-size:{o.font_size - 0.3:.1f}px;font-weight:550;fill:none;stroke:var(--diag-bg,#fff);stroke-width:3.8px;stroke-linejoin:round}}"
        f".halo{{paint-order:stroke;stroke:var(--diag-bg,#fff);stroke-width:2.4px;stroke-linejoin:round}}"
        f".lv{{stroke:var(--diag-ink,{o.level_color});stroke-width:2.0;stroke-linecap:round}}"
        f".lv-sub{{stroke:var(--diag-ink,{o.level_color});stroke-width:1.65;stroke-linecap:round}}"
        f".fan{{stroke:var(--diag-muted,{o.muted});stroke-width:.65;stroke-linecap:round}}"
        f".ax{{stroke:var(--diag-muted,{o.muted});stroke-width:.75;opacity:.7}}"
        f".grid{{stroke:var(--diag-grid,#e6eaee);stroke-width:.6}}"
        f".ryd{{stroke:var(--diag-ryd,#9aa5b0);stroke-width:.7;opacity:.75}}"
        f".lim{{stroke:var(--diag-muted,{o.muted});stroke-width:.9;stroke-dasharray:3.5 2.5}}"
        ".tr{fill:none;stroke-width:1.55;stroke-linecap:round}"
        ".dash{stroke-width:1.35;stroke-dasharray:4.2 2.8}"
        f".hd{{font-weight:650;font-size:{o.font_size + 2.2:.1f}px;text-anchor:middle;fill:var(--diag-ink,{o.level_color});opacity:.82}}"
        f".cap{{font-size:{o.font_size - 1.6:.1f}px;fill:var(--diag-muted,{o.muted});opacity:.88}}"
        f".tr-pill{{fill:var(--diag-bg,#fff);stroke-width:.85;stroke-opacity:.48}}"
        f".tr-lbl{{font-family:{o.mono_font};font-size:{o.font_size - 1.2:.1f}px;font-weight:650;text-anchor:middle}}"
        ".mid{text-anchor:middle}.end{text-anchor:end}"
    )
    uid = f"g{abs(hash((title, len(levels), len(transitions)))) % 100000}"
    out.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W:.0f} {H:.0f}" role="img"'
        f' aria-label="{escape(title or "Energy level diagram")}"><style>{css}</style>'
    )
    out.append(
        f'<defs>'
        f'<marker id="ah-{uid}" viewBox="0 0 7 6" refX="6.0" refY="3" markerWidth="6.0" markerHeight="5.2"'
        f' orient="auto-start-reverse"><path d="M0,0.6 L6.5,3 L0,5.4 L1.5,3 Z" fill="context-stroke"/></marker>'
        f'<linearGradient id="cont-{uid}" x1="0" y1="1" x2="0" y2="0">'
        f'<stop offset="0%" stop-color="var(--diag-ryd,#9aa5b0)" stop-opacity="0.16"/>'
        f'<stop offset="100%" stop-color="var(--diag-ryd,#9aa5b0)" stop-opacity="0"/>'
        f'</linearGradient>'
        f'</defs>'
    )

    # Energy axis & subtle horizontal grid
    if o.axis:
        step = _nice_step(e_cut / 4.0)
        e = 0.0
        while e <= e_cut * 1.0001:
            yy = y_of(e)
            out.append(f'<line x1="{ax_w:.1f}" y1="{yy:.1f}" x2="{W - right:.1f}" y2="{yy:.1f}" class="grid"/>')
            out.append(f'<line x1="{ax_w - 3.0:.1f}" y1="{yy:.1f}" x2="{ax_w:.1f}" y2="{yy:.1f}" class="ax"/>')
            out.append(f'<text x="{ax_w - 5.5:.1f}" y="{yy + 3.0:.1f}" class="ax-lbl end">{_axis_label(e)}</text>')
            e += step
        out.append(f'<line x1="{ax_w:.1f}" y1="{top - 6.0:.1f}" x2="{ax_w:.1f}" y2="{H - bottom:.1f}" class="ax"/>')
        if broken:
            yb = y_cut - 3.0
            out.append(f'<rect x="{ax_w - 4.0:.1f}" y="{yb - 3.2:.1f}" width="8" height="6.4" fill="var(--diag-bg,#fff)"/>')
            for dy in (-2.2, 2.2):
                out.append(f'<line x1="{ax_w - 4.2:.1f}" y1="{yb + dy + 1.8:.1f}" x2="{ax_w + 4.2:.1f}" y2="{yb + dy - 1.8:.1f}" class="ax"/>')
            out.append(
                f'<text x="{ax_w - 5.5:.1f}" y="{y_of(limit) + 3.0:.1f}" class="ax-lbl end">{_axis_label(round(limit, -2))}</text>'
            )
        out.append(f'<text x="{ax_w - 5.5:.1f}" y="20" class="ax-lbl end">{o.axis_unit}</text>')

    # Ionization limit and subtle continuum fade
    if limit:
        yl = y_of(limit)
        band_h = min(14.0, max(6.0, yl - 20.0))
        out.append(
            f'<rect x="{ax_w:.1f}" y="{yl - band_h:.1f}" width="{W - right - ax_w:.1f}" height="{band_h:.1f}" fill="url(#cont-{uid})"/>'
        )
        out.append(f'<line x1="{ax_w:.1f}" y1="{yl:.1f}" x2="{W - right:.1f}" y2="{yl:.1f}" class="lim"/>')
        out.append(
            f'<text x="{W - right:.1f}" y="{yl - 3.5:.1f}" class="cap end halo">{escape(o.ion_label)}</text>'
        )

    # Term column headers
    for t in terms:
        out.append(f'<text x="{seg_x[t] + seg / 2.0:.1f}" y="19" class="hd">{term_symbol(*t)}</text>')

    # Rydberg series ticks converging to limit
    for s in series:
        x0 = seg_x[(s.mult, s.L)]
        for e in s.energies:
            out.append(f'<line x1="{x0:.1f}" y1="{y_of(e):.2f}" x2="{x0 + seg:.1f}" y2="{y_of(e):.2f}" class="ryd"/>')

    # Group levels into multiplets: same (multiplicity, L, config)
    groups: dict[tuple, list[Level]] = {}
    for lv in levels:
        groups.setdefault((lv.mult, lv.L, lv.config), []).append(lv)

    anchor: dict[str, tuple[float, float, float]] = {}
    fanned: set[str] = set()
    labels_by_col: dict[tuple, list[tuple[float, str]]] = {t: [] for t in terms}
    bar_boxes: list[tuple[float, float, float, float]] = []
    text_boxes: list[tuple[float, float, float, float]] = []

    for (mult, L, cfg), members in groups.items():
        members.sort(key=lambda lv: lv.energy)
        t = (mult, L)
        x0 = seg_x[t]
        ys = [y_of(lv.energy) for lv in members]
        if len(members) > 1 and min(abs(a - b) for a, b in zip(ys, ys[1:])) < o.fan_min_gap:
            yc = sum(ys) / len(ys)
            fan_h = o.fan_min_gap * (len(members) - 1)
            fan_y = [yc + fan_h / 2.0 - i * o.fan_min_gap for i in range(len(members))]
            xa, xb = x0, x0 + seg * 0.56
            xf0, xf1 = x0 + seg * 0.70, x0 + seg
            out.append(f'<line x1="{xa:.1f}" y1="{yc:.1f}" x2="{xb:.1f}" y2="{yc:.1f}" class="lv"/>')
            bar_boxes.append((xa, yc - 2.2, xb, yc + 2.2))
            for lv, fy in zip(members, fan_y):
                out.append(f'<line x1="{xb:.1f}" y1="{yc:.1f}" x2="{xf0:.1f}" y2="{fy:.1f}" class="fan"/>')
                out.append(f'<line x1="{xf0:.1f}" y1="{fy:.1f}" x2="{xf1:.1f}" y2="{fy:.1f}" class="lv-sub"/>')
                jx = xf1 + 3.2
                out.append(f'<text x="{jx:.1f}" y="{fy + 2.8:.1f}" class="j-lbl">{escape(lv.J)}</text>')
                jw = max(8.0, len(lv.J) * 5.2 + 2.0)
                text_boxes.append((jx - 1.0, fy - 4.5, jx + jw, fy + 4.5))
                bar_boxes.append((xf0, fy - 2.0, xf1, fy + 2.0))
                anchor[lv.key] = (xf0, xf1, fy)
                fanned.add(lv.key)
            labels_by_col[t].append((min(yc, min(fan_y)) - 6.0, f"{_cfg(cfg)} {term_symbol(mult, L)}".strip()))
        else:
            for lv, yy in zip(members, ys):
                out.append(f'<line x1="{x0:.1f}" y1="{yy:.1f}" x2="{x0 + seg:.1f}" y2="{yy:.1f}" class="lv"/>')
                bar_boxes.append((x0, yy - 2.0, x0 + seg, yy + 2.0))
                anchor[lv.key] = (x0, x0 + seg, yy)
                labels_by_col[t].append((yy - 5.0, f"{_cfg(lv.config)} {term_symbol(mult, L, lv.J)}".strip()))

    # Transition attachment ports: spread along each bar, ordered by far-end x to minimize crossings.
    ports: dict[str, list[tuple[float, float, int]]] = {}
    for i, tr in enumerate(transitions):
        if tr.lower not in anchor or tr.upper not in anchor:
            continue
        for me, other in ((tr.lower, tr.upper), (tr.upper, tr.lower)):
            ox = (anchor[other][0] + anchor[other][1]) / 2.0
            oy = anchor[other][2]
            ports.setdefault(me, []).append((ox, oy, i))
    port_x: dict[tuple[str, int], float] = {}
    for key, lst in ports.items():
        lst.sort()
        xa, xb, _ = anchor[key]
        if key not in fanned:
            lo_x, hi_x = xa + 0.24 * (xb - xa), xb - 0.10 * (xb - xa)
        else:
            lo_x, hi_x = xa + 0.12 * (xb - xa), xb - 0.12 * (xb - xa)
        n = len(lst)
        for j, (_, _, i) in enumerate(lst):
            port_x[(key, i)] = lo_x + (hi_x - lo_x) * (j + 1) / (n + 1)

    # Disambiguate integer-nm wavelength labels that collide (e.g. Sr 496.9 & 497.3 nm)
    raw_lbls = [tr.label or _fmt_nm(tr.wavelength_nm) for tr in transitions]
    lbl_counts: dict[str, int] = {}
    for lb in raw_lbls:
        lbl_counts[lb] = lbl_counts.get(lb, 0) + 1

    tr_geom: list[tuple[float, float, float, float, str, str, str]] = []
    for i, tr in enumerate(transitions):
        if (tr.lower, i) not in port_x:
            continue
        x1, y1 = port_x[(tr.lower, i)], anchor[tr.lower][2]
        x2, y2 = port_x[(tr.upper, i)], anchor[tr.upper][2]
        dx, dy = x2 - x1, y2 - y1
        length = math.hypot(dx, dy) or 1.0
        ux, uy = dx / length, dy / length
        trim_s = min(2.4, length * 0.12)
        trim_e = min(3.8, length * 0.18)
        sx1, sy1 = x1 + ux * trim_s, y1 + uy * trim_s
        sx2, sy2 = x2 - ux * trim_e, y2 - uy * trim_e
        col = wavelength_color(tr.wavelength_nm)
        cls = "tr dash" if tr.style == "dashed" else "tr"
        out.append(
            f'<line x1="{sx1:.1f}" y1="{sy1:.1f}" x2="{sx2:.1f}" y2="{sy2:.1f}" stroke="{col}"'
            f' class="{cls}" marker-end="url(#ah-{uid})"/>'
        )
        base_lbl = tr.label or _fmt_nm(tr.wavelength_nm)
        if not tr.label and lbl_counts.get(base_lbl, 0) > 1 and tr.wavelength_nm < 1000:
            base_lbl = _fmt_nm(tr.wavelength_nm, decimals=1)
        tr_geom.append((sx1, sy1, sx2, sy2, col, base_lbl, tr.style))

    # Collision-free level labels per column (drawn above arrows with halo)
    for t, items in labels_by_col.items():
        placed = _spread(items, o.min_label_gap, top + 2.0, H - bottom - 3.0)
        for yy, text in placed:
            lx = seg_x[t]
            out.append(f'<text x="{lx:.1f}" y="{yy:.1f}" class="lv-halo" aria-hidden="true">{text}</text>')
            out.append(f'<text x="{lx:.1f}" y="{yy:.1f}" class="lv-lbl">{text}</text>')
            lw = max(24.0, _plain_len(text) * 5.2)
            text_boxes.append((lx - 1.5, yy - 9.0, lx + lw, yy + 2.5))

    # 2D collision-free horizontal pill placement for transition wavelengths.
    # Place shortest transitions first (fewest open slots) so crowded multiplets pack cleanly.
    placed_pills: list[tuple[float, float, float, float]] = []
    indexed_geom = sorted(
        enumerate(tr_geom),
        key=lambda item: math.hypot(item[1][2] - item[1][0], item[1][3] - item[1][1]),
    )
    pill_renders: list[tuple[int, str]] = []
    min_x, max_x = ax_w + 6.0, W - right - 2.0
    min_y, max_y = top + 4.0, H - bottom - 4.0

    for idx, (x1, y1, x2, y2, col, text, _style) in indexed_geom:
        pw = max(24.0, len(text) * 5.2 + 8.5)
        ph = 12.6
        dx, dy = x2 - x1, y2 - y1
        length = math.hypot(dx, dy) or 1.0
        nx, ny = -dy / length, dx / length  # unit normal to arrow

        best_score = float("inf")
        best_pos = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

        fracs = (0.50, 0.42, 0.58, 0.34, 0.66, 0.27, 0.73, 0.21, 0.79, 0.16, 0.84)
        perps = (0.0, 9.0, -9.0, 15.0, -15.0)
        for frac in fracs:
            bx = x1 + frac * dx
            by = y1 + frac * dy
            for perp in perps:
                cx = bx + nx * perp
                cy = by + ny * perp
                box = (cx - pw / 2.0, cy - ph / 2.0, cx + pw / 2.0, cy + ph / 2.0)
                if box[0] < min_x or box[2] > max_x or box[1] < min_y or box[3] > max_y:
                    continue
                # Strongly prefer keeping every pill directly on its own arrow so labels never jump across siblings.
                score = abs(perp) * 185.0 + abs(frac - 0.50) * 55.0
                for pb in placed_pills:
                    ov = _box_overlap_area(box, pb, pad=2.4)
                    if ov > 0:
                        score += 14000.0 + ov * 45.0
                for tb in text_boxes:
                    ov = _box_overlap_area(box, tb, pad=2.0)
                    if ov > 0:
                        score += 6000.0 + ov * 25.0
                for bb in bar_boxes:
                    ov = _box_overlap_area(box, bb, pad=1.8)
                    if ov > 0:
                        score += 2200.0 + ov * 12.0
                for oidx, (ox1, oy1, ox2, oy2, _, _, _) in enumerate(tr_geom):
                    if oidx == idx:
                        continue
                    if perp != 0.0 and _segs_intersect(bx, by, cx, cy, ox1, oy1, ox2, oy2):
                        score += 9000.0  # never hop across a sibling arrow!
                    d = _pt_seg_dist(cx, cy, ox1, oy1, ox2, oy2)
                    if d < 9.5:
                        score += (9.5 - d) * 32.0
                if score < best_score:
                    best_score = score
                    best_pos = (cx, cy)

        cx, cy = best_pos
        placed_pills.append((cx - pw / 2.0, cy - ph / 2.0, cx + pw / 2.0, cy + ph / 2.0))
        rx0, ry0 = cx - pw / 2.0, cy - ph / 2.0
        svg_pill = (
            f'<g class="tr-pill-grp">'
            f'<rect x="{rx0:.1f}" y="{ry0:.1f}" width="{pw:.1f}" height="{ph:.1f}" rx="3.4"'
            f' class="tr-pill" stroke="{col}"/>'
            f'<text x="{cx:.1f}" y="{cy + 2.8:.1f}" class="tr-lbl" style="fill:{col}">{escape(text)}</text>'
            f'</g>'
        )
        pill_renders.append((idx, svg_pill))

    for _, svg_pill in sorted(pill_renders):
        out.append(svg_pill)

    # Clean micro-legend at bottom-right
    has_dashed = any(style == "dashed" for *_, style in tr_geom)
    if tr_geom:
        legend_txt = "Wavelengths in nm · solid: E1 · dashed: forbidden / clock" if has_dashed else "Wavelengths in nm"
        out.append(f'<text x="{W - right:.1f}" y="{H - 6.0:.1f}" class="cap end">{legend_txt}</text>')

    out.append("</svg>")
    return "".join(out)


def _nice_step(x: float) -> float:
    if x <= 0:
        return 1.0
    p = 10 ** math.floor(math.log10(x))
    for m in (1, 2, 2.5, 5, 10):
        if m * p >= x:
            return m * p
    return 10 * p


def _axis_label(e: float) -> str:
    if e == 0:
        return "0"
    if e >= 1000:
        return f"{e / 1000:g}k"
    return f"{e:g}"
