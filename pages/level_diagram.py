"""Grotrian (term) diagrams as SVG.

Input is plain data: levels with energy, term and J; transitions between them; an ionization limit;
optional Rydberg series. The library decides layout: term columns, a linear energy axis, fine-structure
fans, collision-free labels, spread attachment points and labels set along each line.
No knowledge of any particular element.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from html import escape

L_LETTERS = "SPDFGHIKLMNOQ"
SUPERSCRIPT = str.maketrans("0123456789+-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻")
SUBSCRIPT = str.maketrans("0123456789/", "₀₁₂₃₄₅₆₇₈₉⸝")


def term_symbol(mult: int, L: int, J: str | None = None) -> str:
    """Term symbol as SVG markup: superscript multiplicity, letter, subscript J."""
    s = f'<tspan dy="-0.38em" font-size="72%">{mult}</tspan><tspan dy="0.38em">{L_LETTERS[L]}</tspan>'
    if J is not None:
        s += f'<tspan dy="0.3em" font-size="72%">{J}</tspan><tspan dy="-0.3em"></tspan>'
    return s


def _cfg(c: str) -> str:
    """Configuration with superscript occupation numbers written as ^2 or ²."""
    import re
    c = escape(c)
    c = re.sub(r"\^(\d+)", lambda m: f'<tspan dy="-0.38em" font-size="72%">{m.group(1)}</tspan><tspan dy="0.38em"></tspan>', c)
    return c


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
    width: float = 300
    height: float = 230
    axis: bool = True
    axis_unit: str = "cm⁻¹"
    font: str = "'Avenir Next Condensed', 'Barlow Semi Condensed', 'Arial Narrow', sans-serif"
    font_size: float = 6.8
    min_label_gap: float = 7.6
    fan_min_gap: float = 5.2
    level_color: str = "#1d2733"
    muted: str = "#66717d"
    ion_label: str = "ionization limit"


def wavelength_color(nm: float) -> str:
    """Perceptual colour for a vacuum wavelength; UV and IR get dark stand-ins that print well."""
    if nm < 380:
        return "#5b3f99"
    if nm > 780:
        return "#7d2a2a" if nm < 1500 else "#5a4a42"
    stops = [(380, (97, 0, 155)), (430, (35, 30, 220)), (470, (0, 110, 230)), (500, (0, 160, 170)),
             (530, (20, 150, 60)), (575, (190, 160, 0)), (610, (230, 110, 0)), (650, (220, 40, 20)),
             (700, (185, 15, 25)), (780, (130, 10, 20))]
    for (a, ca), (b, cb) in zip(stops, stops[1:]):
        if a <= nm <= b:
            t = (nm - a) / (b - a)
            return "#%02x%02x%02x" % tuple(round(ca[i] + t * (cb[i] - ca[i])) for i in range(3))
    return "#888888"


def _spread(items: list[tuple[float, object]], gap: float, lo: float, hi: float) -> list[tuple[float, object]]:
    """1D label placement: keep order, move items apart to at least `gap`, stay within [lo, hi]."""
    if not items:
        return []
    items = sorted(items, key=lambda t: t[0])
    pos = [p for p, _ in items]
    for _ in range(200):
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


def _fmt_nm(nm: float) -> str:
    return f"{nm:.0f}" if nm < 1000 else f"{nm / 1000:.3g} µm"


def render(levels: list[Level], transitions: list[Transition], limit: float | None = None,
           series: list[Series] = (), opts: Options = Options(), title: str = "") -> str:
    o = opts
    W, H = o.width, o.height
    ax_w = 22 if o.axis else 4
    top, bottom = 26, 6
    emax = max([lv.energy for lv in levels] + [limit or 0])
    elow = max(lv.energy for lv in levels)
    span = H - top - bottom
    broken = bool(limit) and elow < 0.7 * limit
    if broken:
        # lower 84 % of the height: 0 .. e_cut, linear. Upper band: e_cut .. limit, linear, holds the series.
        e_cut = elow * 1.1
        y_cut = H - bottom - 0.84 * span

        def y_of(e):
            if e <= e_cut:
                return H - bottom - e / e_cut * 0.84 * span
            return y_cut - 4 - (min(e, limit) - e_cut) / (limit - e_cut) * (0.16 * span - 4)
    else:
        e_cut = emax

        def y_of(e):
            return H - bottom - e / emax * span

    # columns: one per (multiplicity, L); multiplicities ascending, L ascending
    terms = sorted({(lv.mult, lv.L) for lv in levels} | {(s.mult, s.L) for s in series})
    ncol = len(terms)
    gutter = 4
    cw = (W - ax_w - 4) / ncol
    col_x = {t: ax_w + i * cw for i, t in enumerate(terms)}
    seg = cw * 0.56  # level line length
    seg_x = {t: col_x[t] + (cw - seg) / 2 - cw * 0.08 for t in terms}  # leave room for J labels on the right

    out: list[str] = []
    css = (f"text{{font-family:{o.font};font-size:{o.font_size}px;fill:{o.level_color}}}"
           f".mu{{fill:{o.muted}}}.halo{{paint-order:stroke;stroke:#fff;stroke-width:2.2px;stroke-linejoin:round}}"
           f".lv{{stroke:{o.level_color};stroke-width:1.15}}.fan{{stroke:{o.muted};stroke-width:.4}}"
           f".ax{{stroke:{o.muted};stroke-width:.5}}.grid{{stroke:#e6eaee;stroke-width:.4}}"
           f".ryd{{stroke:#9aa5b0;stroke-width:.45}}.lim{{stroke:{o.muted};stroke-width:.6;stroke-dasharray:2.4 1.6}}"
           ".tr{fill:none;stroke-width:1.35;stroke-linecap:round}.dash{stroke-dasharray:2.6 1.6}"
           ".hd{font-weight:600;font-size:1.05em;text-anchor:middle;fill:#66717d}.mid{text-anchor:middle}.end{text-anchor:end}")
    out.append(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W:.0f} {H:.0f}" role="img"'
               f' aria-label="{escape(title or "Energy level diagram")}"><style>{css}</style>')
    out.append('<defs><marker id="ah" viewBox="0 0 6 6" refX="5" refY="3" markerWidth="4.2" markerHeight="4.2"'
               ' orient="auto-start-reverse"><path d="M0,0.4 L6,3 L0,5.6 z" fill="context-stroke"/></marker></defs>')

    # axis
    if o.axis:
        step = _nice_step(e_cut / 4)
        e = 0.0
        while e <= e_cut * 1.0001:
            yy = y_of(e)
            out.append(f'<line x1="{ax_w-2:.1f}" y1="{yy:.1f}" x2="{W-2:.1f}" y2="{yy:.1f}" class="grid"/>')
            out.append(f'<text x="{ax_w-4:.1f}" y="{yy+2.2:.1f}" class="mu end">{_axis_label(e)}</text>')
            e += step
        out.append(f'<line x1="{ax_w-2:.1f}" y1="{top-4:.1f}" x2="{ax_w-2:.1f}" y2="{H-bottom:.1f}" class="ax"/>')
        if broken:
            yb = y_cut - 2
            out.append(f'<rect x="{ax_w-5:.1f}" y="{yb-2.2:.1f}" width="6" height="4.4" fill="#fff"/>')
            for dy in (-1.6, 1.6):
                out.append(f'<line x1="{ax_w-5:.1f}" y1="{yb+dy+1.2:.1f}" x2="{ax_w+1:.1f}" y2="{yb+dy-1.2:.1f}" class="ax"/>')
            out.append(f'<text x="{ax_w-4:.1f}" y="{y_of(limit)+2.2:.1f}" class="mu end">{_axis_label(round(limit, -2))}</text>')
        out.append(f'<text x="{4:.1f}" y="14" class="mu">{o.axis_unit}</text>')

    if limit:
        yl = y_of(limit)
        out.append(f'<line x1="{ax_w-2:.1f}" y1="{yl:.1f}" x2="{W-2:.1f}" y2="{yl:.1f}" class="lim"/>')
        out.append(f'<text x="{W-3:.1f}" y="{yl-2.4:.1f}" class="mu end halo">{escape(o.ion_label)}</text>')

    # column heads
    for t in terms:
        out.append(f'<text x="{seg_x[t]+seg/2:.1f}" y="14" class="hd">{term_symbol(*t)}</text>')

    # Rydberg series: thin ticks converging on the limit
    for s in series:
        x0 = seg_x[(s.mult, s.L)]
        for e in s.energies:
            out.append(f'<line x1="{x0:.1f}" y1="{y_of(e):.2f}" x2="{x0+seg:.1f}" y2="{y_of(e):.2f}" class="ryd"/>')

    # group levels into multiplets: same column and configuration
    groups: dict[tuple, list[Level]] = {}
    for lv in levels:
        groups.setdefault((lv.mult, lv.L, lv.config), []).append(lv)

    anchor: dict[str, tuple[float, float, float]] = {}  # key -> (x_left, x_right, y) of the drawn level line
    fanned: set[str] = set()
    labels_by_col: dict[tuple, list[tuple[float, str]]] = {t: [] for t in terms}
    for (mult, L, cfg), members in groups.items():
        members.sort(key=lambda lv: lv.energy)
        t = (mult, L)
        x0 = seg_x[t]
        ys = [y_of(lv.energy) for lv in members]
        spread_px = max(ys) - min(ys)
        if len(members) > 1 and min(abs(a - b) for a, b in zip(ys, ys[1:])) < o.fan_min_gap:
            # fine-structure fan: the multiplet drawn at its true centre, sublevels fanned out on the right
            yc = sum(ys) / len(ys)
            fan_h = o.fan_min_gap * (len(members) - 1)
            fan_y = [yc + fan_h / 2 - i * o.fan_min_gap for i in range(len(members))]
            xa, xb = x0, x0 + seg * 0.62
            xf0, xf1 = x0 + seg * 0.74, x0 + seg
            for lv, yy, fy in zip(members, ys, fan_y):
                out.append(f'<line x1="{xa:.1f}" y1="{yy:.1f}" x2="{xb:.1f}" y2="{yy:.1f}" class="lv"/>')
                out.append(f'<line x1="{xb:.1f}" y1="{yy:.1f}" x2="{xf0:.1f}" y2="{fy:.1f}" class="fan"/>')
                out.append(f'<line x1="{xf0:.1f}" y1="{fy:.1f}" x2="{xf1:.1f}" y2="{fy:.1f}" class="lv"/>')
                out.append(f'<text x="{xf1+1.6:.1f}" y="{fy+2.2:.1f}" class="mu">{lv.J.translate(SUBSCRIPT) if False else lv.J}</text>')
                anchor[lv.key] = (xf0, xf1, fy)  # transitions attach to the fanned sublevel
                fanned.add(lv.key)
            labels_by_col[t].append((min(ys) - 3.2, f"{_cfg(cfg)} {term_symbol(mult, L)}".strip()))
        else:
            for lv, yy in zip(members, ys):
                out.append(f'<line x1="{x0:.1f}" y1="{yy:.1f}" x2="{x0+seg:.1f}" y2="{yy:.1f}" class="lv"/>')
                anchor[lv.key] = (x0, x0 + seg, yy)
                labels_by_col[t].append((yy - 3.2, f"{_cfg(lv.config)} {term_symbol(mult, L, lv.J)}".strip()))

    # transitions: attachment points spread along each level, ordered by the far end's x
    ports: dict[str, list[tuple[float, int]]] = {}
    for i, tr in enumerate(transitions):
        if tr.lower not in anchor or tr.upper not in anchor:
            continue
        for me, other in ((tr.lower, tr.upper), (tr.upper, tr.lower)):
            ox = (anchor[other][0] + anchor[other][1]) / 2
            ports.setdefault(me, []).append((ox, i))
    port_x: dict[tuple[str, int], float] = {}
    for key, lst in ports.items():
        lst.sort()
        xa, xb, _ = anchor[key]
        xa = xa + 0.4 * (xb - xa) if key not in fanned else xa
        n = len(lst)
        for j, (_, i) in enumerate(lst):
            port_x[(key, i)] = xa + (xb - xa) * (j + 1) / (n + 1)

    tr_labels = []
    for i, tr in enumerate(transitions):
        if (tr.lower, i) not in port_x:
            continue
        x1, y1 = port_x[(tr.lower, i)], anchor[tr.lower][2]
        x2, y2 = port_x[(tr.upper, i)], anchor[tr.upper][2]
        col = wavelength_color(tr.wavelength_nm)
        cls = "tr dash" if tr.style == "dashed" else "tr"
        out.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2+1.2:.1f}" stroke="{col}" class="{cls}"'
                   ' marker-end="url(#ah)"/>')
        tr_labels.append((x1, y1, x2, y2, col, tr.label or _fmt_nm(tr.wavelength_nm)))

    # level labels per column, collision-free
    for t, items in labels_by_col.items():
        placed = _spread(items, o.min_label_gap, top, H - bottom - 2)
        for yy, text in placed:
            out.append(f'<text x="{seg_x[t]:.1f}" y="{yy:.1f}" class="halo">{text}</text>')

    # wavelength labels along their lines, with a white halo, nudged apart when two collide
    placed_boxes: list[tuple[float, float]] = []
    for x1, y1, x2, y2, col, text in tr_labels:
        ang = math.degrees(math.atan2(y2 - y1, x2 - x1))
        if ang < -90 or ang > 90:
            ang += 180
        best = None
        for frac in (0.5, 0.66, 0.36, 0.78, 0.25):
            mx, my = x1 + frac * (x2 - x1), y1 + frac * (y2 - y1)
            if all(math.hypot(mx - a, my - b) > 15 for a, b in placed_boxes):
                best = (mx, my)
                break
        mx, my = best or (x1 + 0.5 * (x2 - x1), y1 + 0.5 * (y2 - y1))
        placed_boxes.append((mx, my))
        out.append(f'<text transform="translate({mx:.1f},{my:.1f}) rotate({ang:.1f})" y="-1.8" class="mid halo"'
                   f' style="fill:{col};font-weight:600">{escape(text)}</text>')

    out.append("</svg>")
    return "".join(out)


def _nice_step(x: float) -> float:
    p = 10 ** math.floor(math.log10(x))
    for m in (1, 2, 2.5, 5, 10):
        if m * p >= x:
            return m * p
    return 10 * p


def _axis_label(e: float) -> str:
    if e == 0:
        return "0"
    if e >= 1000:
        return f"{e/1000:g}k"
    return f"{e:g}"
