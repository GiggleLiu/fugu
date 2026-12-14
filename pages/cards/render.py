#!/usr/bin/env python3
"""Render one A4 card per species from <El>.card.json (data layer) with the level-diagram library.

Usage: python3 pages/cards/render.py <card-json-dir> <out-dir> [El ...]
Every rule here is the same for every species; nothing refers to a particular element.
"""
from __future__ import annotations

import html
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(HERE.parent))
from level_diagram import Level, Options, Series, Transition, render as render_levels  # noqa: E402

L_INDEX = {c: i for i, c in enumerate("SPDFGHIKLMNOQ")}
L_LETTERS_HTML = "SPDFGHIKLMNOQ"
esc = html.escape
SUP = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")

TITLES = {
    "optical_lines_levels": "Optical lines and levels",
    "lifetimes_decays": "Lifetimes and decays",
    "hyperfine": "Hyperfine structure",
    "isotope_shifts": "Isotope shifts",
    "trapping": "Trapping",
    "interactions": "Interactions",
    "zeeman_stark": "Zeeman and Stark",
    "rydberg": "Rydberg series",
}
QUANTITY_NAMES = {
    "transition_frequency": "line frequency", "level_energy": "level energy", "ionization_energy": "ionization energy",
    "lifetime": "lifetime", "decay_rate": "decay rate", "branching_ratio": "branching ratio",
    "reduced_e1": "E1 matrix element", "reduced_e2": "E2 matrix element",
    "hyperfine_constant": "hyperfine constant", "hyperfine_splitting": "hyperfine splitting",
    "polarizability": "polarizability", "magic_wavelength": "magic wavelength", "tuneout_wavelength": "tune-out wavelength",
    "c3": "C₃", "c6": "C₆", "scattering_length": "scattering length", "forster_defect": "Förster defect",
    "g_factor": "g-factor", "stark_polarizability": "Stark polarizability", "isotope_shift": "isotope shift",
    "quantum_defect": "quantum defect",
}


# ---------- typesetting -----------------------------------------------------------------------
def group_digits(t: str) -> str:
    m = re.match(r"^(-?)(\d+)(\.(\d+))?$", t)
    if not m:
        return t
    sign, i, _, f = m.groups()
    i = re.sub(r"(?<=\d)(?=(\d{3})+$)", "\u2009", i)
    if f:
        f = re.sub(r"(\d{3})(?=\d)", "\\1\u2009", f)
    return ("−" if sign else "") + i + ("." + f if f else "")


def sci_split(v: float) -> tuple[float, int]:
    if v == 0:
        return 0.0, 0
    e = math.floor(math.log10(abs(v)))
    return v / 10 ** e, e


def fmt_value(v: float | None, s: float | None) -> str:
    """value(uncertainty), two significant digits of the uncertainty; powers of ten outside 1e-3..1e7."""
    if v is None:
        return ""
    big = v != 0 and (abs(v) >= 1e7 or abs(v) < 1e-3) and not (s and s >= 1 and abs(v) < 1e10)
    scale = 0
    if big:
        _, scale = sci_split(v)
        v, s = v / 10 ** scale, (s / 10 ** scale if s else s)
    if s and s > 0:
        e = math.floor(math.log10(s)) - 1
        if e >= 0:
            body = group_digits(f"{round(v / 10**e) * 10**e:.0f}")
            unc = f"{round(s / 10**e) * 10**e:.0f}"
        else:
            body = group_digits(f"{v:.{-e}f}")
            unc = f"{round(s * 10**-e):.0f}"
        out = f"{body}({unc})"
    else:
        out = group_digits(f"{v:.6g}") if "e" not in f"{v:.6g}" else f"{v:.6g}"
    if scale:
        out += f"×10{str(scale).translate(SUP)}"
    return out


def fmt_to_resolution(v: float, s_ref: float | None) -> str:
    """No uncertainty from fugu: at most six significant digits, never finer than the measurement."""
    if v == 0:
        return "0"
    sig = 6
    if s_ref and s_ref > 0:
        sig = max(1, min(6, math.floor(math.log10(abs(v))) - math.floor(math.log10(s_ref)) + 1))
    x = float(f"{v:.{sig}g}")
    e = math.floor(math.log10(abs(x)))
    if abs(x) >= 1e7 or abs(x) < 1e-3:
        return f"{x / 10**e:.{max(sig-1,0)}f}×10{str(e).translate(SUP)}"
    dec = max(0, sig - 1 - e)
    return group_digits(f"{x:.{dec}f}")


def fmt_range(lo: float, hi: float) -> str:
    sig = 3
    while sig < 10 and lo != hi and f"{lo:.{sig}e}" == f"{hi:.{sig}e}":
        sig += 1

    def one(x):
        if x == 0:
            return "0"
        if 1e-3 <= abs(x) < 1e6:
            return group_digits(f"{float(f'{x:.{sig}g}'):g}") if abs(x) >= 1 else f"{x:.{sig}g}"
        m, e = sci_split(x)
        return f"{m:.{sig}g}×10{str(e).translate(SUP)}"
    return one(lo) if lo == hi else f"{one(lo)} – {one(hi)}"


FREQ = {"Hz": 1.0, "kHz": 1e3, "MHz": 1e6, "GHz": 1e9, "THz": 1e12}


def rescale(v, s, u):
    """Frequencies move to the SI prefix that puts |v| in [1, 1000); other units stay as given."""
    if u not in FREQ or v in (None, 0):
        return v, s, u
    hz = abs(v) * FREQ[u]
    best = max((p for p in FREQ.items() if hz >= p[1]), key=lambda p: p[1], default=("Hz", 1.0))
    f = FREQ[u] / best[1]
    return v * f, (s * f if s else s), best[0]


UNIT_WORDS = [  # token rewrites, applied to every unit string
    (r"\bdimensionless\b", ""), (r"\b4 ?pi eps0\b", "4πε₀"), (r"\beps0\b", "ε₀"), (r"\b2 ?pi\b", "2π"), (r"\bpi\b", "π"),
    (r"\bAngstrom\b", "Å"), (r"\bA\^", "Å^"), (r"\bEh\b", "E<sub>h</sub>"), (r"\bau\b", "a.u."),
    (r"\ba0\b", "a₀"), (r"\bu(m|s|T|Hz)\b", r"µ\1"), (r"\bcm-1\b", "cm^-1"),
    (r"\balpha0\b", "α₀"), (r"\balpha\b", "α"), (r"\bnu", "ν"),
]


def unit(u: str | None) -> str:
    """Typeset a database unit string by general token rules; nothing is dropped."""
    s = esc(u or "")
    for pat, rep in UNIT_WORDS:
        s = re.sub(pat, rep, s)
    s = re.sub(r"(^|\s)x\s*10\^", r"\1×10^", s)
    s = re.sub(r"\s+x\s+", " × ", s)
    s = re.sub(r"\^(?:\((-?\d+)\)|(-?\d+))", lambda m: (m.group(1) or m.group(2)).translate(SUP), s)
    s = s.replace("·", " ").replace("*", " ")
    return s.strip()


def term_html(mult, L, J=None) -> str:
    s = f"<sup>{mult}</sup>{L}" if mult else (L or "")
    if J:
        s += f"<sub>{J}</sub>"
    return s


def config_html(cfg) -> str:
    parts = []
    for o in cfg or []:
        occ = o.get("occupation") or 1
        parts.append(f"{o['n']}{o['orbital']}" + (f"<sup>{occ}</sup>" if occ > 1 else ""))
    return "".join(parts)


def state_html(st: dict) -> str:
    if not st or not st.get("L"):
        return esc((st or {}).get("label", ""))
    cfg = config_html(st.get("configuration"))
    s = (cfg + " " if cfg else "") + term_html(st.get("multiplicity"), st.get("L"), st.get("J"))
    if st.get("F"):
        s += f" <span class='fq'>F={st['F']}</span>"
    if st.get("core"):
        s = f"<span class='fq'>{esc(st['core'])}</span> " + s
    return s


def row_label(row: dict) -> str:
    sts = row.get("states") or []
    if len(sts) == 2:
        return f"{state_html(sts[0])} – {state_html(sts[1])}"
    if len(sts) == 1:
        return state_html(sts[0])
    return typeset_label(row.get("display_label", ""))


GT = REPO / "benchmarks"
REGISTRY = json.loads((GT / "methods.json").read_text()) if (GT / "methods.json").exists() else {}
METHOD_NAMES = {k: v["display_name"] for k, v in REGISTRY.items()}


def method_of(fugu: dict) -> str:
    ids = fugu.get("method") or []
    main = [i for i in ids if REGISTRY.get(i, {}).get("role", "method") == "method"] or ids
    return ", ".join(METHOD_NAMES.get(i, i.replace("_", " ")) for i in main)


def fmt_web_value(v: float | None, s: float | None) -> tuple[str, str | None]:
    """Clean card display number (no thin-space breaks; caps ultra-precise values at 7 sig figs).

    Returns `(display, exact_tooltip_or_none)` where `exact_tooltip_or_none` is populated only
    when display was rounded so hovering reveals the full exact digits and uncertainty.
    """
    if v is None:
        return "", None
    exact = fmt_value(v, s).replace("\u2009", "")
    digit_count = sum(ch.isdigit() for ch in exact)
    if digit_count <= 9:
        return exact, None
    # Ultra-high precision (e.g. 15-digit optical clock frequency): display 7 clean sig figs.
    if v == 0:
        return "0", exact
    if abs(v) >= 1e7 or abs(v) < 1e-3:
        m, e = sci_split(v)
        disp = f"{m:.6f}".rstrip("0").rstrip(".") + f"×10{str(e).translate(SUP)}"
    else:
        e = math.floor(math.log10(abs(v)))
        dec = max(0, 6 - e)
        disp = f"{v:.{dec}f}"
        if "." in disp:
            disp = disp.rstrip("0").rstrip(".")
        if v < 0 and disp.startswith("-"):
            disp = "−" + disp[1:]
    return disp, exact


def tip_span(inner_html: str, tip: str, cls: str = "") -> str:
    """Wrap inline content with an accessible hover/focus tooltip (no inline clutter)."""
    if not tip:
        return f'<span class="{cls}">{inner_html}</span>' if cls else inner_html
    t = esc(tip)
    c = f"{cls} has-tip".strip()
    return f'<span class="{c}" data-tip="{t}" title="{t}" tabindex="0">{inner_html}</span>'


def fugu_cell(fugu: dict | None, s_ref) -> tuple[str, str]:
    """(html, method) for the fugu column (A4 print / standalone)."""
    if not fugu or fugu.get("flag") == "not computed" or fugu.get("value") is None:
        return '<span class="na">not computed</span>', ""
    m = method_of(fugu)
    if fugu.get("flag") == "takes this value":
        return '<span class="na">takes this value</span>', m
    v, s = fugu["value"], fugu.get("uncertainty")
    if s:
        return f'<span class="num">{fmt_value(v, s)}</span>', m
    return f'<span class="num">{fmt_to_resolution(v, s_ref)}</span><span class="dag">†</span>', m


def fugu_web_cell(fugu: dict | None, s_ref) -> str:
    """Compact web fugu cell with method and exact provenance moved strictly to hover tooltip."""
    if not fugu or fugu.get("flag") == "not computed" or fugu.get("value") is None:
        return tip_span("—", "Not computed by fugu", "na")
    m = method_of(fugu)
    if fugu.get("flag") == "takes this value":
        tip = f"Calibrated from this measurement ({m})" if m else "Calibrated from this measurement"
        return tip_span("cal.", tip, "cal-tag")
    v, s = fugu["value"], fugu.get("uncertainty")
    if s:
        disp, exact = fmt_web_value(v, s)
        parts = []
        if exact:
            parts.append(f"Exact: {exact}")
        if m:
            parts.append(f"Method: {m}")
        return tip_span(disp, " · ".join(parts), "num")
    disp = fmt_to_resolution(v, s_ref).replace("\u2009", "")
    parts = [f"Method: {m}" if m else "Computed by fugu", "no uncertainty model"]
    return tip_span(disp, " · ".join(parts), "num")


# ---------- diagram ---------------------------------------------------------------------------
def diagram_svg(card: dict) -> str | None:
    d = card.get("diagram") or {}
    levels = d.get("levels") or []
    if len(levels) < 3:
        return None
    ground_n = (card["header"].get("ground_state") or {}).get("n") or 0
    by_key: dict[tuple, dict] = {}
    key_of: dict[int, tuple] = {}
    # one level per term, J and energy (within 0.5 %); the configuration comes from any row that states it
    clusters: list[dict] = []
    for lv in sorted(levels, key=lambda x: x["energy_cm-1"]):
        st = lv["state"]
        if not st.get("L") or st.get("multiplicity") is None or st.get("J") in (None, "None"):
            continue
        e = lv["energy_cm-1"]
        c = next((c for c in clusters if c["t"] == (st["multiplicity"], st["L"], st.get("J"))
                  and abs(c["e"] - e) <= 0.005 * max(e, 1.0)), None)
        if c is None:
            c = {"t": (st["multiplicity"], st["L"], st.get("J")), "e": e, "ids": [], "best": lv, "cfg": ""}
            clusters.append(c)
        c["ids"].append(lv["id"])
        c["cfg"] = c["cfg"] or config_html(st.get("configuration"))
        if (lv.get("uncertainty_cm-1") or 1e9) < (c["best"].get("uncertainty_cm-1") or 1e9):
            c["best"] = lv
    for c in clusters:
        if not c["cfg"]:
            sib = [s for s in clusters if s["cfg"] and s["t"][:2] == c["t"][:2] and abs(s["e"] - c["e"]) <= 0.05 * max(c["e"], 1.0)]
            if sib:
                c["cfg"] = min(sib, key=lambda s: abs(s["e"] - c["e"]))["cfg"]
    for c in clusters:
        k = c["t"] + (c["cfg"],)
        by_key[k] = c["best"]
        for i in c["ids"]:
            key_of[i] = k
    lim0 = (d.get("ionization_limit") or {}).get("energy_cm-1")
    if lim0:  # low-lying region only; the Rydberg region is drawn as series converging on the limit
        by_key = {k: lv for k, lv in by_key.items() if lv["energy_cm-1"] <= 0.8 * lim0}
    parity = {}
    for lv in levels:
        if lv["id"] in key_of:
            parity[key_of[lv["id"]]] = lv["state"].get("parity")
    # keep, per term column, the two lowest configurations
    cols: dict[tuple, list] = {}
    for k, lv in by_key.items():
        cols.setdefault((k[0], k[1]), []).append((lv["energy_cm-1"], k))
    keep = set()
    for col, lst in cols.items():
        cfgs = sorted({(e, k[3]) for e, k in lst})
        allowed = []
        for e, c in cfgs:
            if c not in allowed:
                allowed.append(c)
        allowed = allowed[:2]
        keep |= {k for e, k in lst if k[3] in allowed}
    lvls, idmap = [], {}
    for k in keep:
        lv = by_key[k]
        key = "|".join(map(str, k))
        idmap[k] = key
        cfg_plain = re.sub(r"<sup>(\d+)</sup>", r"^\1", k[3])
        lvls.append(Level(key, lv["energy_cm-1"], int(k[0]), L_INDEX[k[1]], str(k[2]), cfg_plain))
    if len(lvls) < 3:
        return None
    trs, seen = [], set()
    for t in d.get("transitions") or []:
        a, b = key_of.get(t["lower_level"]), key_of.get(t["upper_level"])
        if a not in idmap or b not in idmap or a == b or t["wavelength_nm"] > 20000:
            continue
        pair = (idmap[a], idmap[b])
        if pair in seen:
            continue
        seen.add(pair)
        lo, hi = sorted(pair, key=lambda x: next(l.energy for l in lvls if l.key == x))
        style = "dashed" if not e1_allowed(a, b, parity) else "solid"
        trs.append(Transition(lo, hi, t["wavelength_nm"], style=style))
    lim = (d.get("ionization_limit") or {}).get("energy_cm-1")
    series = []
    for s in d.get("rydberg_series") or []:
        mem = [m for m in s.get("members", []) if m.get("energy_cm-1")]
        st = (mem[0]["state"] if mem else None) or {}
        if mem and st.get("L") and st.get("multiplicity") and (st["multiplicity"], st["L"]) in cols:
            series.append(Series(int(st["multiplicity"]), L_INDEX[st["L"]], [m["energy_cm-1"] for m in mem]))
    return render_levels(lvls, trs, lim, series, Options(width=460, height=324), card["header"]["name"])


def jval(j) -> float:
    j = str(j)
    return float(j.split("/")[0]) / 2 if "/" in j else float(j)


def e1_allowed(a: tuple, b: tuple, parity: dict) -> bool:
    """Electric-dipole selection rules: parity changes, |dJ| <= 1, not J=0 to J=0."""
    pa, pb = parity.get(a), parity.get(b)
    if pa and pb and pa == pb:
        return False
    ja, jb = jval(a[2]), jval(b[2])
    return abs(ja - jb) <= 1 and not (ja == 0 and jb == 0)


# ---------- web curation (finite vs infinite rule) -------------------------------------------
# Infinite parameterized sets (Rydberg series, pair interactions) are left to the live calculator
# below the card; on the card itself we show finite sets and experiment-calibrated / lowest-lying
# landmarks cleanly with hover-only provenance.
WEB_OMIT_SECTIONS = {"rydberg", "interactions"}
WEB_SECTION_CAPS = {
    "optical_lines_levels": 5,
    "lifetimes_decays": 4,
    "hyperfine": 3,
    "trapping": 4,
    "isotope_shifts": 3,
    "zeeman_stark": 2,
}


def _row_shell_rank(row: dict) -> tuple[int, int]:
    """Madelung (n + l, l) shell rank so 5s < 5p < 4d < 6s (true low-lying energy ordering)."""
    sts = row.get("states") or []
    ranks = []
    for s in sts:
        n = s.get("n")
        L = s.get("L")
        if isinstance(n, int):
            li = L_INDEX.get(L, 0) if isinstance(L, str) else 0
            ranks.append((n + li, li))
    return max(ranks) if ranks else (99, 9)


def _row_has_f(row: dict) -> bool:
    return any(s.get("F") for s in (row.get("states") or []))


def _fine_state_sig(row: dict) -> tuple:
    if row.get("quantity") == "ionization_energy":
        return ("ionization_energy",)
    sts = row.get("states") or []
    if not sts:
        return (row["quantity"], row.get("display_label") or row["id"])
    return (
        row["quantity"],
        tuple((s.get("n"), s.get("multiplicity"), s.get("L"), s.get("J")) for s in sts),
    )


def _select_web_rows(sid: str, rows: list[dict], cap: int) -> list[dict]:
    """Choose the clearest lowest-lying / experiment-calibrated rows for the web element card."""
    merged = merge_duplicates(rows)
    if sid == "zeeman_stark":
        merged = [r for r in merged if r.get("quantity") == "g_factor"]
    elif sid == "trapping":
        # Keep finite landmark wavelengths and static polarizability; dynamic alpha(lambda) lives in calculator.
        finite = [
            r for r in merged
            if r.get("quantity") in ("magic_wavelength", "tuneout_wavelength", "polarizability")
            and "wavelength" not in str(r.get("conditions") or "").lower()
        ]
        if finite:
            merged = finite

    if not merged:
        return []

    def rank_key(r: dict) -> tuple:
        fg = r.get("fugu") or {}
        is_cal = fg.get("flag") == "takes this value"
        has_fg = fg.get("value") is not None
        has_f = _row_has_f(r)
        srank = _row_shell_rank(r)
        pr = r.get("priority_rank", 1e9)
        if sid == "optical_lines_levels":
            is_ip = r.get("quantity") == "ionization_energy"
            return (0 if is_cal else 1, 0 if is_ip else 1, 1 if has_f else 0, srank, 0 if has_fg else 1, pr)
        if sid == "trapping":
            q_ord = {"magic_wavelength": 0, "tuneout_wavelength": 1, "polarizability": 2}.get(r.get("quantity"), 3)
            return (q_ord, 0 if has_fg else 1, srank, pr)
        return (0 if is_cal else 1, srank, 0 if has_fg else 1, 1 if (sid != "hyperfine" and has_f) else 0, pr)

    ordered = sorted(merged, key=rank_key)
    picked: list[dict] = []
    seen_fine: set[tuple] = set()
    for r in ordered:
        if sid in ("optical_lines_levels", "lifetimes_decays"):
            sig = _fine_state_sig(r)
            if sig in seen_fine:
                continue
            seen_fine.add(sig)
        picked.append(r)
        if len(picked) >= cap:
            break
    qorder = list(dict.fromkeys(r["quantity"] for r in merged))
    return sorted(picked, key=lambda r: (qorder.index(r["quantity"]), _row_shell_rank(r), r.get("priority_rank", 1e9)))


def render_web_section(sec: dict, cap: int, card: dict) -> tuple[str, int]:
    """Render one uncluttered web card section with clean numbers and hover-only provenance."""
    sid = sec["id"]
    if sid in WEB_OMIT_SECTIONS:
        return "", 0
    rows = sec.get("rows") or []
    if sid == "isotope_shifts" and sec.get("grid"):
        return render_isotope_grid(sec, cap, card, interactive=True)
    shown = _select_web_rows(sid, rows, cap)
    if not shown:
        return "", 0

    total = len(rows)
    rest = max(0, total - len(shown))
    expand_hdr = ""
    if rest > 0:
        expand_hdr = (
            f'<button type="button" class="expand-link" data-expand-section="{esc(sid)}"'
            f' data-total="{total}">All {total} &#x25BE;</button>'
        )
    out = [
        f'<section class="blk" data-section="{esc(sid)}">',
        f'<div class="blk-head"><h2>{TITLES.get(sid, sid)}</h2>{expand_hdr}</div>',
        '<table><colgroup><col class="c-l"><col class="c-m"><col class="c-f"></colgroup>',
        '<tr class="ih"><th></th><th>measured</th><th>fugu</th></tr>',
    ]
    last_q = None
    labels = [row_label(r) for r in shown]
    for r in shown:
        if r["quantity"] != last_q:
            out.append(f'<tr class="qh"><td colspan="3">{qname(r["quantity"])}</td></tr>')
            last_q = r["quantity"]
        v, s, u = rescale(r["value"], r.get("uncertainty"), r.get("unit"))
        fg = dict(r.get("fugu") or {})
        if fg.get("value") is not None and r.get("unit") in FREQ:
            k = FREQ.get(fg.get("unit") or r.get("unit"), FREQ[r["unit"]]) / FREQ[u]
            fg["value"] = fg["value"] * k
            fg["uncertainty"] = fg["uncertainty"] * k if fg.get("uncertainty") else fg.get("uncertainty")

        disp_v, exact_v = fmt_web_value(v, s)
        u_html = unit(u)
        meas_tips = []
        if exact_v:
            meas_tips.append(f"Exact: {exact_v} {u or ''}".strip())
        if r.get("alternates"):
            meas_tips.append(f"+{len(r['alternates'])} other measurement(s) in database")
        cond = cond_text(r)
        if cond:
            meas_tips.append(cond)
        meas_num = tip_span(disp_v, " · ".join(meas_tips), "num")

        fhtml = fugu_web_cell(fg, s)
        if (
            fg.get("value") is not None
            and fg.get("flag") != "takes this value"
            and fg.get("unit")
            and fg["unit"] != r.get("unit")
            and not (fg["unit"] in FREQ and r.get("unit") in FREQ)
        ):
            fhtml += f' <span class="u">{unit(fg["unit"])}</span>'

        lab = row_label(r)
        if labels.count(lab) > 1:
            lab = f'{species_html(r.get("species"))} {lab}'
        if cond and not exact_v:
            lab = tip_span(lab, cond)
        out.append(
            f'<tr><th scope="row">{lab}</th>'
            f'<td class="meas">{meas_num} <span class="u">{u_html}</span>'
            f'<sup class="ref">{r["source_number"]}</sup></td>'
            f'<td class="fugu">{fhtml}</td></tr>'
        )
    out.append("</table></section>")
    return "".join(out), len(shown)


# ---------- sections --------------------------------------------------------------------------
def render_section(sec: dict, cap: int, card: dict, *, interactive: bool = False) -> tuple[str, int]:
    if interactive:
        return render_web_section(sec, cap, card)
    sid = sec["id"]
    rows = sec.get("rows") or []
    groups = sec.get("groups") or []
    if sid == "isotope_shifts" and sec.get("grid"):
        return render_isotope_grid(sec, cap, card, interactive=interactive)
    rows = merge_duplicates(rows)
    shown = sorted(rows, key=lambda r: r.get("priority_rank", 1e9))[:cap] if sid != "rydberg" else []
    shown_ids = {r["id"] for r in shown}
    qorder = list(dict.fromkeys(r["quantity"] for r in rows))
    shown = sorted((r for r in rows if r["id"] in shown_ids), key=lambda r: qorder.index(r["quantity"]))  # stable: energy order within a quantity
    hidden = [r for r in rows if r["id"] not in shown_ids]
    hidden_ids = {r["id"] for r in hidden}
    gshow = []
    if sid == "rydberg":
        gshow = sorted(groups, key=lambda g: g.get("priority_rank", 1e9))[:cap]
    else:
        for g in sorted(groups, key=lambda g: g.get("priority_rank", 1e9)):
            mem = set(g.get("member_ids") or [])
            if mem and mem <= hidden_ids and len(gshow) < max(1, cap // 3):
                gshow.append(g)
                hidden_ids -= mem
    methods = {fugu_cell(r.get("fugu"), r.get("uncertainty"))[1] for r in shown}
    methods |= {"" for _ in gshow}
    methods.discard("")
    one = len(methods) == 1 and not gshow
    head_method = f'<span class="hm">({esc(next(iter(methods)))})</span>' if one else ""
    out = [f'<section class="blk" data-section="{esc(sid)}"><h2>{TITLES.get(sid, sid)}</h2><table><colgroup><col class="c-l"><col class="c-m"><col class="c-f"></colgroup>',
           f'<tr class="ih"><th></th><th>measured</th><th>fugu{(" " + head_method) if head_method else ""}</th></tr>']
    lines = 1
    last_q = None
    mixed = True
    labels = [row_label(r) for r in shown]
    for r in shown:
        if mixed and r["quantity"] != last_q:
            out.append(f'<tr class="qh"><td colspan="3">{qname(r["quantity"])}</td></tr>')
            last_q = r["quantity"]
            lines += 1
        v, s, u = rescale(r["value"], r.get("uncertainty"), r.get("unit"))
        fg = dict(r.get("fugu") or {})
        if fg.get("value") is not None and r.get("unit") in FREQ:
            k = FREQ.get(fg.get("unit") or r.get("unit"), FREQ[r["unit"]]) / FREQ[u]
            fg["value"] = fg["value"] * k
            fg["uncertainty"] = fg["uncertainty"] * k if fg.get("uncertainty") else fg.get("uncertainty")
        fhtml, m = fugu_cell(fg, s)
        if fg.get("value") is not None and fg.get("flag") != "takes this value" and fg.get("unit") and fg["unit"] != r.get("unit") \
                and not (fg["unit"] in FREQ and r.get("unit") in FREQ):
            fhtml += f' <span class="u">{unit(fg["unit"])}</span>'  # fugu reports in another unit: say so
        mt = "" if one or not m else f'<span class="m">fugu ({esc(m)})</span>'
        alt = f'<span class="alt">+{len(r["alternates"])}</span>' if r.get("alternates") else ""
        lab = row_label(r)
        if labels.count(lab) > 1:
            lab = f'{species_html(r.get("species"))} {lab}' + (f' <span class="fq">{esc(cond_text(r))}</span>' if cond_text(r) else "")
        out.append(f'<tr><th scope="row">{lab}</th>'
                   f'<td class="meas"><span class="num">{fmt_value(v, s)}</span> '
                   f'<span class="u">{unit(u)}</span><sup class="ref">{r["source_number"]}</sup>{alt}</td>'
                   f'<td class="fugu">{fhtml}{mt}</td></tr>')
        lines += 1
    for g in gshow:
        vr, fr = list(g.get("value_range") or []), list(g.get("fugu_range") or [])
        gu, gfu = g.get("unit"), g.get("fugu_unit") or g.get("unit")
        if vr and gu in FREQ:
            _, _, nu = rescale(max(abs(x) for x in vr), None, gu)
            vr = [x * FREQ[gu] / FREQ[nu] for x in vr]
            if fr and gfu in FREQ:
                fr = [x * FREQ[gfu] / FREQ[nu] for x in fr]
                gfu = nu
            gu = nu
        g = dict(g, unit=gu, fugu_unit=gfu)
        nr = g.get("n_range") or []
        fmt_n = lambda x: f"{x:.2f}" if isinstance(x, float) and not float(x).is_integer() else f"{int(x)}"
        sym = "ν" if any(isinstance(x, float) and not float(x).is_integer() for x in nr) else "n"
        ntxt = f"{sym} = {fmt_n(nr[0])}–{fmt_n(nr[1])}" if len(nr) == 2 and nr[0] != nr[1] else (f"{sym} = {fmt_n(nr[0])}" if nr else "")
        refs = ",".join(map(str, g.get("source_numbers") or []))
        meas = f'{g["count"]} value{"s" if g["count"] != 1 else ""}, {fmt_range(*vr)} <span class="u">{unit(g.get("unit"))}</span><sup class="ref">{refs}</sup>' if vr else ""
        fu = (f'{g["fugu_count"]} value{"s" if g["fugu_count"] != 1 else ""}, {fmt_range(*fr)} <span class="u">{unit(g.get("fugu_unit"))}</span>'
              if g.get("fugu_count") and fr else '<span class="na">not computed</span>')
        q = qname(g["quantity"])
        out.append(f'<tr class="grp"><th scope="row">{series_label(g)} <span class="fq">{ntxt}</span><span class="m">{q}</span></th>'
                   f'<td class="meas">{meas}</td><td class="fugu">{fu}</td></tr>')
        lines += 1
    rest = len(hidden_ids) if sid != "rydberg" else max(0, len(groups) - len(gshow))
    if rest:
        what = "series" if sid == "rydberg" else "values"
        total = len(groups) if sid == "rydberg" else len(rows)
        if interactive:
            out.append(
                f'<tr class="more"><td colspan="3"><button type="button" class="expand-btn" '
                f'data-expand-section="{esc(sid)}" data-total="{total}">Show all {total} {what} ({rest} more) &#x25BE;</button></td></tr>'
            )
        else:
            out.append(f'<tr class="more"><td colspan="3">{rest} more {what} in the database</td></tr>')
    out.append("</table></section>")
    return "".join(out), lines


def typeset_label(s: str) -> str:
    """Plain database label to HTML: 5s^2 / 5s2 occupation, 3P2 term, 2S1/2 term; same rule everywhere."""
    m = re.match(r"^\|\s*nu(?:_([A-Za-z]+)=?([\d/]+))?\s*=?\s*([^,>]*?),\s*L\s*=\s*(\d+)(?:,\s*F\s*=\s*([\d/]+))?\s*>$", s or "")
    if m:  # |nu_Fc=1=value, L=2, F=3/2>: series with an effective quantum number
        core, cval, _, L, F = m.groups()
        lab = f"<i>ν</i>{L_LETTERS_HTML[int(L)]}"
        if core:
            lab += f" <span class='fq'>{core[0]}<sub>{core[1:]}</sub>={cval}</span>"
        if F:
            lab += f" <span class='fq'>F={F}</span>"
        return lab
    s = esc(s or "")
    s = re.sub(r"(\d)\^(\d)([SPDFGH])(\d+/2|\d)?", lambda m: f"{m.group(1)}<sup>{m.group(2)}</sup>{m.group(3)}" + (f"<sub>{m.group(4)}</sub>" if m.group(4) else ""), s)
    s = re.sub(r"\^(\d+)", r"<sup>\1</sup>", s)
    s = re.sub(r"(\d[spdfgh])(\d+)(?=\s|$)", r"\1<sup>\2</sup>", s)
    def term(m):
        d, L, J = m.group(1), m.group(2), m.group(3)
        sub = f"<sub>{J}</sub>" if J else ""
        if J and "/" in J and int(d) % 2 == 1:  # half-integer J needs even multiplicity: d is n
            return f"{d}{L}{sub}"
        return f"<sup>{d}</sup>{L}{sub}"
    s = re.sub(r"(?<![\w/])([1-9])([SPDFGH])(\d+/2|\d)?(?![a-z])", term, s)
    return s.replace("-&gt;", "→")


def qname(q: str) -> str:
    q = q.split(":", 1)[-1]
    return QUANTITY_NAMES.get(q, q.replace("_", " "))


def species_html(sp: str | None) -> str:
    if sp and re.search(r"\+\d", sp):
        return "+".join(species_html(x) for x in re.split(r"\+(?=\d)", sp))
    m = re.match(r"^(\d+)([A-Z][a-z]?)(\+*)$", sp or "")
    if not m:
        return esc(sp or "")
    return f"<sup>{m.group(1)}</sup>{m.group(2)}" + (f"<sup>{m.group(3)}</sup>" if m.group(3) else "")


def cond_text(r: dict) -> str:
    c = r.get("conditions")
    if isinstance(c, dict):
        return ", ".join(f"{k} {v}" for k, v in list(c.items())[:2])
    s = str(c or r.get("convention") or "")
    return s if len(s) <= 44 else s[:44].rsplit(" ", 1)[0] + "…"


def series_label(g: dict) -> str:
    return typeset_label(g.get("series_label") or "")


def state_key(st: dict) -> tuple:
    return (st.get("multiplicity"), st.get("L"), st.get("J"), st.get("F"), st.get("label") if not st.get("L") else None)


def merge_duplicates(rows: list[dict]) -> list[dict]:
    """Rows of one species, quantity and convention whose states agree are one entry. A state without n
    joins the entry with the same L, J, F when exactly one such entry exists. Free-text conditions differ
    between laboratories and do not split entries."""
    def base(r):
        return (r["quantity"], r.get("convention"), tuple(state_key(s) for s in r.get("states") or []))

    def has_mass(r):
        return bool(re.match(r"^\d", r.get("species") or ""))
    full, partial = {}, []
    for r in rows:
        sts = r.get("states") or []
        if sts and all(s.get("n") is not None for s in sts) and has_mass(r):
            full.setdefault(base(r) + (r["species"], tuple(s["n"] for s in sts)), []).append(r)
        else:
            partial.append(r)
    for r in partial:
        sts = r.get("states") or []
        ns = tuple(s.get("n") for s in sts)
        hits = [k for k in full if len(k) == 5 and k[:3] == base(r)
                and (not has_mass(r) or k[3] == r["species"])
                and all(a is None or a == b for a, b in zip(ns, k[4]))]
        if len(hits) == 1:
            full[hits[0]].append(r)
        else:
            full.setdefault(base(r) + (r["id"],), []).append(r)
    # entries that differ only by isotope join when their values agree to 1e-4 of the value
    keys = list(full)
    for i, a in enumerate(keys):
        if a not in full or len(a) != 5:
            continue
        for b in keys[i + 1:]:
            if b in full and len(b) == 5 and a[:3] == b[:3] and a[4] == b[4] and a[3] != b[3]:
                va, vb = full[a][0].get("value"), full[b][0].get("value")
                if va and vb and abs(va - vb) <= 1e-4 * abs(va):
                    full[a].extend(full.pop(b))
    out = []
    for grp in full.values():
        grp.sort(key=lambda r: (r.get("uncertainty") or 1e300) / max(abs(r.get("value") or 1), 1e-300))
        best = dict(grp[0])
        best["alternates"] = list(best.get("alternates") or []) + [{"id": r["id"]} for r in grp[1:]]
        if best.get("fugu") is None or best["fugu"].get("value") is None:
            best["fugu"] = next((r["fugu"] for r in grp if r.get("fugu") and r["fugu"].get("value") is not None), best.get("fugu"))
        best["priority_rank"] = min(r.get("priority_rank", 1e9) for r in grp)
        out.append(best)
    order = {r["id"]: i for i, r in enumerate(rows)}
    return sorted(out, key=lambda r: order[r["id"]])


def render_isotope_grid(sec, cap, card, *, interactive: bool = False) -> tuple[str, int]:
    grid = sec["grid"]
    rows = {r["id"]: r for r in sec.get("rows") or []}
    lines_shown = grid["lines"][:cap]
    used = [i for i in range(len(grid["isotopes"])) if any(any(c in rows for c in ln["cells"][i]) for ln in lines_shown)]
    cols_ = used[:3]
    isos = [grid["isotopes"][i] for i in cols_]
    out = [f'<section class="blk iso-b" data-section="isotope_shifts"><h2>{TITLES["isotope_shifts"]}</h2><table>',
           '<tr class="ih"><th></th>' + "".join(f"<th>{esc(i)}</th>" for i in isos) + "</tr>"]
    n = 0
    for line in lines_shown:
        cells = []
        members = [rows[i] for c in line["cells"] for i in c if i in rows]
        big = max((abs(r["value"]) for r in members), default=0)
        u0 = members[0].get("unit") if members else ""
        _, _, lu = rescale(big, None, u0)
        lf = FREQ[u0] / FREQ[lu] if u0 in FREQ else 1.0
        for cell in [line["cells"][i] for i in cols_]:
            rs = [dict(rows[i], value=rows[i]["value"] * lf, uncertainty=(rows[i].get("uncertainty") or 0) * lf or None,
                       fugu=(dict(rows[i]["fugu"], value=rows[i]["fugu"]["value"] * lf,
                                  uncertainty=(rows[i]["fugu"].get("uncertainty") or 0) * lf or None)
                             if rows[i].get("fugu") and rows[i]["fugu"].get("value") is not None else rows[i].get("fugu")))
                  for i in cell if i in rows]
            if not rs:
                cells.append('<td class="iso"><span class="na">—</span></td>')
                continue
            r = min(rs, key=lambda x: x.get("uncertainty") or 1e99)
            if interactive:
                disp_v, exact_v = fmt_web_value(r["value"], r.get("uncertainty"))
                mhtml = tip_span(disp_v, f"Exact: {exact_v}" if exact_v else "", "num")
                fhtml = fugu_web_cell(r.get("fugu"), r.get("uncertainty"))
            else:
                mhtml = f'<span class="num">{fmt_value(r["value"], r.get("uncertainty"))}</span>'
                fhtml, _ = fugu_cell(r.get("fugu"), r.get("uncertainty"))
            cells.append(f'<td class="iso">{mhtml}<sup class="ref">{r["source_number"]}</sup><span class="fv">{fhtml}</span></td>')
        lab = typeset_label(line["display_label"]) + (f' <span class="u">{unit(lu)}</span>' if u0 in FREQ else "")
        out.append(f"<tr><th scope='row'>{lab}</th>{''.join(cells)}</tr>")
        n += 1
    more_lines = len(grid["lines"]) - n
    expand_hdr = ""
    if interactive and more_lines > 0:
        expand_hdr = (
            f'<button type="button" class="expand-link" data-expand-section="isotope_shifts"'
            f' data-total="{len(grid["lines"])}">All {len(grid["lines"])} &#x25BE;</button>'
        )
    if interactive:
        out[0] = (
            '<section class="blk iso-b" data-section="isotope_shifts">'
            f'<div class="blk-head"><h2>{TITLES["isotope_shifts"]}</h2>{expand_hdr}</div><table>'
        )
    if interactive:
        out.append(
            f'<tr class="more"><td colspan="{len(isos)+1}">Top: measured · bottom: fugu fit.</td></tr>'
        )
    else:
        out.append(
            f'<tr class="more"><td colspan="{len(isos)+1}">Upper line measured, lower line fugu (isotope-shift fit).'
            + (f" {more_lines} more lines in the database." if more_lines > 0 else "") + "</td></tr>"
        )
    out.append("</table></section>")
    return "".join(out), n + 2


# ---------- page ------------------------------------------------------------------------------
def isotopes_html(h, *, compact: bool = False) -> str:
    isos = h.get("isotopes") or []
    if not isos:
        return ""
    if compact and len(isos) > 4:
        chips = []
        for i in isos:
            ab = (i.get("abundance_percent") or {}).get("value")
            sp = (i.get("spin") or {}).get("value") or ""
            ab_txt = f"{ab:.1f}%" if ab is not None else ""
            sp_txt = f"I={sp}" if sp else ""
            meta = " · ".join(p for p in (ab_txt, sp_txt) if p)
            chips.append(
                f'<span class="iso-chip"><strong><sup>{i["A"]}</sup>{esc(h["symbol"])}</strong>'
                f'<span>{esc(meta)}</span></span>'
            )
        return '<div class="iso-chips" aria-label="Natural isotopes">' + "".join(chips) + "</div>"
    rows = []
    for i in isos:
        ab = (i.get("abundance_percent") or {}).get("value")
        sp = (i.get("spin") or {}).get("value") or ""
        rows.append(f"<tr><th scope='row'><sup>{i['A']}</sup>{esc(h['symbol'])}</th><td>{'' if ab is None else f'{ab:.2f} %'}</td><td>{esc(str(sp))}</td></tr>")
    return "<table class='iso-t'><tr><th></th><th>abundance</th><th>I</th></tr>" + "".join(rows) + "</table>"


def _card_article(card: dict, caps: dict, *, interactive: bool = False) -> str:
    h = card["header"]
    sym = h["symbol"] + ("<sup>+</sup>" * h.get("charge", 0) if h.get("charge") else "")
    name = h["name"] + (" ion" if h.get("charge") else "")
    gs = h.get("ground_state") or {}
    weight = h.get("standard_atomic_weight")
    desc = (
        (f"Ground state {state_html(gs)}" if gs else "")
        if interactive
        else (f"Ground state {state_html(gs)}. " if gs else "")
        + f"{h.get('value_count', 0)} measured values from {h.get('paper_count', 0)} papers."
    )
    diag = diagram_svg(card)
    secs = {s["id"]: s for s in card["sections"]}
    html_secs = {}
    for sid, s in secs.items():
        rendered, _ = render_section(s, caps[sid], card, interactive=interactive)
        if rendered:
            html_secs[sid] = rendered
    hero_sec = html_secs.pop("optical_lines_levels", "")
    order: list[int] = []
    for m in re.finditer(r'<sup class="ref">([\d,]+)</sup>', "".join(html_secs.values()) + hero_sec):
        for n in m.group(1).split(","):
            if int(n) not in order:
                order.append(int(n))
    renum = {old: i + 1 for i, old in enumerate(order)}
    fix = lambda s: re.sub(r'<sup class="ref">([\d,]+)</sup>',
                           lambda m: '<sup class="ref">' + ",".join(str(renum[int(n)]) for n in m.group(1).split(",")) + "</sup>", s)
    hero_sec = fix(hero_sec)
    html_secs = {k: fix(v) for k, v in html_secs.items()}
    cite = {s["number"]: s for s in card["sources"]}
    sources = "".join(f"<li>{esc(cite[o]['citation'])}</li>" for o in order if o in cite)
    n_all = len(card["sources"])
    if diag:
        hero = f'<div class="hero"><figure>{diag}</figure>{hero_sec}</div>'
    else:
        hero = f'<div class="hero nodiag">{hero_sec}</div>'
    web_order = ("lifetimes_decays", "hyperfine", "trapping", "zeeman_stark", "isotope_shifts")
    body = "".join(
        html_secs[k] for k in (web_order if interactive else TITLES) if k in html_secs
    )
    iso_block = isotopes_html(h, compact=interactive)
    legend_text = (
        '<p class="legend"><b>Hover any value</b> for full precision, fugu method, or notes. '
        '<b>cal.</b> marks an experimental anchor used by fugu; arbitrary states, wavelengths, '
        'Rydberg series, and pair interactions are computed live below.</p>'
        if interactive
        else '<p class="legend"><b>Reading a row.</b> Measured values carry their uncertainty in the last digits and the number of their source; "+k" counts other measurements of the same quantity. '
        'fugu values carry fugu\'s own uncertainty where fugu gives one, and the method that produced them; † marks a value without an uncertainty. '
        '"Takes this value" means fugu uses the measurement as an input.</p>'
    )
    if interactive:
        footer_html = (
            f'<footer><details class="refs-fold">'
            f'<summary><span>References ({len(order)})</span>'
            f'<span class="refs-hint">Hover any value for exact digits &amp; method &middot; <b>cal.</b> = anchor</span></summary>'
            f'<ol class="src">{sources}</ol>'
            f'<p class="meta">{len(order)} of {n_all} papers cited &middot; Freeze {esc(str(card.get("freeze_id")))}</p>'
            f'</details></footer>'
        )
    else:
        footer_html = (
            f'<footer>{legend_text}<ol class="src">{sources}</ol>'
            f'<p class="meta">{len(order)} of {n_all} papers cited &middot; Database freeze {esc(str(card.get("freeze_id")))}</p>'
            f'</footer>'
        )
    return f"""<article class="card">
<header class="top">
  <div class="tile"><span class="z">{h['Z']}</span><span class="sym">{sym}</span><span class="w">{'' if not weight else f'{weight:.3f}'}</span></div>
  <div class="title"><h1>{esc(name)}</h1><p>{desc}</p></div>
  {iso_block}
</header>
{hero}
<div class="flow">{body}</div>
{footer_html}</article>"""


def _pick_primary_isotope(card: dict, catalog_species: list[str]) -> str | None:
    if not catalog_species:
        return None
    abund = {}
    for iso in card.get("header", {}).get("isotopes") or []:
        a = iso.get("A")
        val = (iso.get("abundance_percent") or {}).get("value")
        if a is not None:
            abund[str(a)] = float(val) if val is not None else -1.0

    def rank(sp: str) -> tuple[float, int]:
        m = re.match(r"^(\d+)", sp)
        mass = m.group(1) if m else ""
        return (abund.get(mass, -2.0), int(mass) if mass.isdigit() else 0)

    return max(catalog_species, key=rank)


WEB_CARD_STYLES = """
    .card-toolbar {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 8px 12px;
      margin-bottom: 14px;
    }
    .card-toolbar-group {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 6px;
    }
    .card-btn {
      appearance: none;
      display: inline-flex;
      align-items: center;
      gap: 5px;
      padding: 5px 11px;
      border-radius: 7px;
      border: 1px solid var(--rule);
      background: var(--surface);
      color: var(--ink-2);
      font: inherit;
      font-size: 12.5px;
      font-weight: 550;
      text-decoration: none;
      cursor: pointer;
      transition: border-color 140ms ease, color 140ms ease, background 140ms ease;
    }
    .card-btn:hover {
      border-color: var(--accent-border);
      color: var(--ink);
      background: var(--accent-soft);
      text-decoration: none;
    }
    .card-btn.is-accent {
      color: var(--accent);
      font-weight: 600;
    }
    .card-sheet .card {
      background: var(--surface);
      border: 1px solid var(--rule);
      border-radius: 14px;
      box-shadow: var(--shadow-card);
      padding: 24px 26px 20px;
      color: var(--ink);
      --diag-ink: var(--ink);
      --diag-muted: var(--ink-3);
      --diag-bg: var(--surface);
      --diag-grid: var(--rule-soft);
      --diag-ryd: var(--ink-3);
    }
    :root[data-theme="dark"] .card-sheet .card .tr,
    :root[data-theme="dark"] .card-sheet .card .tr-lbl,
    :root[data-theme="dark"] .card-sheet .card .tr-pill {
      filter: brightness(1.38) saturate(1.15);
    }
    @media (prefers-color-scheme: dark) {
      :root:not([data-theme="light"]) .card-sheet .card .tr,
      :root:not([data-theme="light"]) .card-sheet .card .tr-lbl,
      :root:not([data-theme="light"]) .card-sheet .card .tr-pill {
        filter: brightness(1.38) saturate(1.15);
      }
    }
    .card-sheet .top {
      display: grid;
      grid-template-columns: 72px 1fr auto;
      gap: 16px;
      align-items: center;
      border-bottom: 1.5px solid var(--accent-border);
      padding-bottom: 16px;
      margin-bottom: 0;
    }
    .card-sheet .tile {
      border: 1.5px solid var(--accent);
      border-radius: 10px;
      background: var(--accent-soft);
      height: 72px;
      display: grid;
      grid-template-rows: auto 1fr auto;
      padding: 5px 6px;
      color: var(--accent);
      line-height: 1;
    }
    .card-sheet .tile .z { font: 600 10.5px var(--mono); }
    .card-sheet .tile .sym { font: 650 28px/1 var(--serif); text-align: center; align-self: center; }
    .card-sheet .tile .sym sup { font-size: 0.5em; }
    .card-sheet .tile .w { font: 500 9.5px var(--mono); text-align: right; opacity: 0.85; }
    .card-sheet .title h1 {
      margin: 0 0 4px;
      font-family: var(--serif);
      font-size: 26px;
      font-weight: 650;
      line-height: 1.1;
      color: var(--ink);
    }
    .card-sheet .title p { margin: 0; font-size: 13.5px; color: var(--ink-2); }
    .card-sheet .iso-t {
      width: auto;
      border-collapse: collapse;
      font-size: 12px;
      font-family: var(--mono);
    }
    .card-sheet .iso-t th,
    .card-sheet .iso-t td { padding: 1.5px 7px; text-align: right; border: none; }
    .card-sheet .iso-t tr:first-child th {
      color: var(--ink-3);
      font-weight: 500;
      font-family: var(--sans);
      font-size: 10.5px;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      border-bottom: 1px solid var(--rule);
    }
    .card-sheet .iso-t th[scope] { text-align: left; font-family: var(--serif); font-size: 12.5px; color: var(--ink); }
    .card-sheet .iso-chips {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, auto));
      gap: 4px 10px;
      font-family: var(--mono);
      font-size: 11px;
    }
    .card-sheet .iso-chip {
      display: inline-flex;
      align-items: baseline;
      gap: 5px;
      color: var(--ink-3);
      white-space: nowrap;
    }
    .card-sheet .iso-chip strong {
      font-family: var(--serif);
      font-size: 12px;
      font-weight: 600;
      color: var(--ink);
    }
    .card-sheet .hero {
      display: grid;
      grid-template-columns: minmax(0, 1.16fr) minmax(0, 0.84fr);
      gap: 22px;
      padding: 18px 0;
      border-bottom: 1px solid var(--rule);
      align-items: start;
    }
    .card-sheet .hero.nodiag { grid-template-columns: 1fr; }
    .card-sheet .hero figure {
      margin: 0;
      padding: 10px 8px 6px;
      border-radius: 10px;
      border: 1px solid var(--rule-soft);
      background: var(--surface);
      min-width: 0;
    }
    .card-sheet .hero figure svg { width: 100%; height: auto; display: block; }
    .card-sheet .flow {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 22px 28px;
      padding-top: 18px;
      align-items: start;
    }
    .card-sheet .flow > .blk:last-child:nth-child(odd),
    .card-sheet .flow > .blk.iso-b {
      grid-column: 1 / -1;
    }
    .card-sheet .blk {
      margin: 0;
      padding: 0;
      min-width: 0;
    }
    .card-sheet .blk-head {
      display: flex;
      align-items: baseline;
      justify-content: space-between;
      gap: 8px;
      margin: 0 0 6px;
      padding-bottom: 5px;
      border-bottom: 1.5px solid var(--accent-border);
    }
    .card-sheet .blk h2 {
      font-family: var(--serif);
      font-size: 15px;
      font-weight: 650;
      color: var(--accent);
      margin: 0;
    }
    .card-sheet .expand-link {
      appearance: none;
      border: none;
      background: transparent;
      padding: 1px 6px;
      border-radius: 5px;
      color: var(--ink-3);
      font: inherit;
      font-size: 11.5px;
      font-weight: 550;
      cursor: pointer;
      white-space: nowrap;
      transition: color 140ms ease, background 140ms ease;
    }
    .card-sheet .expand-link:hover {
      color: var(--accent);
      background: var(--accent-soft);
    }
    .card-sheet .blk table { border-collapse: collapse; width: 100%; table-layout: fixed; font-size: 12.8px; }
    .card-sheet .blk td,
    .card-sheet .blk th {
      padding: 6px 4px;
      vertical-align: baseline;
      border-bottom: 1px solid var(--rule-soft);
      overflow-wrap: break-word;
    }
    .card-sheet .blk tbody tr:hover td,
    .card-sheet .blk tbody tr:hover th {
      background: var(--surface-subtle);
    }
    .card-sheet .blk tr.ih:hover th,
    .card-sheet .blk tr.qh:hover td,
    .card-sheet .blk tr.more:hover td {
      background: transparent;
    }
    .card-sheet .blk th[scope] { text-align: left; font-weight: 500; color: var(--ink); padding-right: 8px; }
    .card-sheet col.c-l { width: 41%; }
    .card-sheet col.c-m { width: 36%; }
    .card-sheet col.c-f { width: 23%; }
    .card-sheet .ih th {
      font-size: 10.5px;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--ink-3);
      text-align: left;
      border-bottom: 1px solid var(--rule);
      padding-bottom: 4px;
    }
    .card-sheet .qh td {
      font-size: 10.8px;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--ink-3);
      padding: 9px 4px 3px;
      border-bottom: none;
    }
    .card-sheet .num {
      font-family: var(--mono);
      font-size: 12.2px;
      font-variant-numeric: tabular-nums;
      color: var(--ink);
      white-space: nowrap;
    }
    .card-sheet .u { color: var(--ink-3); font-size: 11.2px; white-space: nowrap; }
    .card-sheet sup.ref { font-family: var(--mono); font-size: 9.5px; color: var(--accent); margin-left: 2px; }
    .card-sheet .fugu { color: var(--ink-2); }
    .card-sheet .na { font-size: 12px; color: var(--ink-3); opacity: 0.7; }
    .card-sheet .cal-tag {
      display: inline-block;
      padding: 1px 6px;
      border-radius: 4px;
      background: var(--accent-soft);
      color: var(--accent);
      font-family: var(--mono);
      font-size: 10.8px;
      font-weight: 600;
    }
    .card-sheet .fq { font-size: 11px; color: var(--ink-3); }
    .card-sheet .more td { font-size: 11.5px; color: var(--ink-3); border-bottom: none; padding-top: 6px; }
    .card-sheet .iso-b table { table-layout: auto; }
    .card-sheet .iso-b .ih th { text-align: right; padding-left: 12px; }
    .card-sheet .iso { text-align: right; font-size: 12px; padding-left: 12px; white-space: nowrap; }
    .card-sheet .iso .fv { display: block; font-size: 11px; color: var(--ink-3); margin-top: 1px; }
    .card-sheet .has-tip {
      position: relative;
      cursor: help;
      text-decoration: underline dotted var(--rule);
      text-underline-offset: 3px;
    }
    .card-sheet .cal-tag.has-tip,
    .card-sheet .na.has-tip { text-decoration: none; }
    .card-sheet .has-tip:hover::after,
    .card-sheet .has-tip:focus-visible::after {
      content: attr(data-tip);
      position: absolute;
      left: 50%;
      bottom: calc(100% + 7px);
      transform: translateX(-50%);
      z-index: 30;
      width: max-content;
      max-width: 260px;
      padding: 6px 9px;
      border-radius: 7px;
      background: var(--term-bg);
      color: var(--term-fg);
      border: 1px solid var(--term-border);
      box-shadow: 0 8px 20px rgba(0, 0, 0, 0.22);
      font-family: var(--sans);
      font-size: 11.5px;
      font-style: normal;
      font-weight: 450;
      line-height: 1.4;
      white-space: normal;
      text-align: left;
      pointer-events: none;
    }
    .expanded-panel {
      margin-top: 10px;
      padding-top: 10px;
      border-top: 1px dashed var(--rule);
    }
    .expanded-head {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      margin-bottom: 8px;
      font-size: 12px;
      color: var(--ink-3);
    }
    .expanded-filter {
      border: 1px solid var(--rule);
      background: var(--surface);
      color: var(--ink);
      font: inherit;
      font-size: 12px;
      padding: 4px 9px;
      border-radius: 6px;
      width: 210px;
      max-width: 100%;
    }
    .expanded-scroll {
      max-height: 320px;
      overflow: auto;
      border: 1px solid var(--rule-soft);
      border-radius: 8px;
      background: var(--surface);
    }
    .expanded-scroll table { font-size: 12px; }
    .expanded-scroll th, .expanded-scroll td { padding: 5px 8px; }
    .expanded-scroll .m { display: block; font-size: 10.5px; color: var(--ink-3); }
    .expanded-cites {
      margin: 8px 0 0;
      padding-left: 18px;
      font-size: 11px;
      color: var(--ink-3);
      line-height: 1.45;
      max-height: 110px;
      overflow: auto;
    }
    .card-sheet .card footer {
      display: block;
      margin-top: 18px;
      padding-top: 12px;
      border-top: 1px solid var(--rule);
      font-size: 11.8px;
      color: var(--ink-3);
    }
    .card-sheet .refs-fold summary {
      display: flex;
      flex-wrap: wrap;
      align-items: baseline;
      justify-content: space-between;
      gap: 6px 14px;
      cursor: pointer;
      list-style: none;
      font-weight: 600;
      color: var(--ink-2);
    }
    .card-sheet .refs-fold summary::-webkit-details-marker { display: none; }
    .card-sheet .refs-fold summary > span:first-child::after { content: " \\25be"; font-size: 10px; color: var(--ink-3); }
    .card-sheet .refs-fold[open] summary > span:first-child::after { content: " \\25b4"; }
    .card-sheet .refs-hint { font-weight: 400; font-size: 11.5px; color: var(--ink-3); }
    .card-sheet .refs-hint b { color: var(--accent); font-family: var(--mono); font-weight: 600; }
    .card-sheet .refs-fold[open] .src { margin-top: 10px; }
    .card-sheet .src {
      columns: 2;
      column-gap: 24px;
      margin: 0;
      padding-left: 20px;
      font-size: 11px;
      line-height: 1.42;
    }
    .card-sheet .src li { break-inside: avoid; margin-bottom: 3px; }
    .card-sheet .src li::marker { font-family: var(--mono); color: var(--accent); }
    .card-sheet .meta { margin: 10px 0 0; font-family: var(--mono); font-size: 10.8px; color: var(--ink-3); }
    .card-details-bar {
      margin-top: 18px;
      padding: 14px 18px;
      border-radius: 11px;
      border: 1px solid var(--rule);
      background: var(--surface-subtle);
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 10px 16px;
      font-size: 13px;
      color: var(--ink-2);
    }
    .card-details-bar strong { color: var(--ink); }
    .card-details-links {
      display: flex;
      flex-wrap: wrap;
      gap: 7px;
      align-items: center;
    }
    .card-details-links a {
      display: inline-flex;
      align-items: center;
      gap: 4px;
      padding: 5px 10px;
      border-radius: 7px;
      border: 1px solid var(--rule);
      background: var(--surface);
      color: var(--accent);
      font-size: 12.5px;
      font-weight: 600;
      text-decoration: none;
      transition: border-color 140ms ease, background 140ms ease;
    }
    .card-details-links a:hover {
      border-color: var(--accent-border);
      background: var(--accent-soft);
      text-decoration: none;
    }
    @media (max-width: 780px) {
      .card-sheet .card { padding: 16px; }
      .card-sheet .top { grid-template-columns: 68px 1fr; }
      .card-sheet .iso-t, .card-sheet .iso-chips { grid-column: 1 / -1; justify-self: start; }
      .card-sheet .hero,
      .card-sheet .flow { grid-template-columns: 1fr; }
      .card-sheet .src { columns: 1; }
    }
    @media print {
      @page { size: A4; margin: 0; }
      body { background: #fff !important; color: #1b2421 !important; border-top: none !important; font: 7.4pt/1.25 Charter, "Iowan Old Style", Georgia, serif !important; -webkit-print-color-adjust: exact; print-color-adjust: exact; }
      main { max-width: none !important; padding: 0 !important; margin: 0 !important; }
      body > main > header,
      body > main > footer,
      .card-toolbar,
      .card-details-bar,
      .embed-calc,
      .expand-link,
      .expanded-panel { display: none !important; }
      .card-sheet .card {
        width: 246mm; min-height: 347mm; zoom: 0.85;
        display: flex; flex-direction: column;
        padding: 10mm 10mm 8mm; border: none; border-radius: 0; box-shadow: none; background: #fff;
        --diag-ink: #1d2733; --diag-muted: #66717d; --diag-bg: #fff; --diag-grid: #e6eaee; --diag-ryd: #9aa5b0;
      }
      .card-sheet .card .tr, .card-sheet .card .tr-lbl, .card-sheet .card .tr-pill { filter: none !important; }
      .card-sheet .top { grid-template-columns: 22mm 1fr auto; gap: 5mm; padding-bottom: 3mm; border-bottom: 1.2pt solid #277765; }
      .card-sheet .tile { height: 22mm; border-radius: 0; background: transparent; border: 1pt solid #277765; color: #277765; padding: 1.2mm 1.6mm; }
      .card-sheet .tile .sym { font-size: 25pt; }
      .card-sheet .title h1 { font-size: 21pt; }
      .card-sheet .title p { font-size: 8pt; }
      .card-sheet .hero { grid-template-columns: 104mm 1fr; gap: 5mm; padding: 3mm 0 2mm; }
      .card-sheet .hero figure { padding: 0; border: none; background: transparent; }
      .card-sheet .flow { display: block; columns: 2; column-gap: 6mm; padding-top: 2.4mm; }
      .card-sheet .blk { break-inside: avoid; margin: 0 0 2.6mm; }
      .card-sheet .blk-head { margin: 0 0 .8mm; padding-bottom: .5mm; border-bottom: .8pt solid #277765; }
      .card-sheet .blk h2 { font-size: 8.6pt; }
      .card-sheet .blk table { font-size: 7.4pt; }
      .card-sheet .blk td, .card-sheet .blk th { padding: .32mm 0; }
      .card-sheet .num { font-size: 7.4pt; }
      .card-sheet .has-tip { text-decoration: none; }
      .card-sheet .src { columns: 3; column-gap: 4mm; font-size: 5.6pt; line-height: 1.18; }
      .card-sheet .refs-fold summary { display: none; }
      .card-sheet .card footer { margin-top: auto; padding-top: 1.6mm; font-size: 6.2pt; }
    }
"""


def _card_expand_script(species: str) -> str:
    file_js = json.dumps(f"{species}.card.json")
    return f"""  <script>
    (function () {{
      var cardFile = {file_js};
      var cardPromise = null;
      var esc = function (s) {{
        return String(s == null ? '' : s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
      }};
      function loadCard() {{
        if (!cardPromise) {{
          cardPromise = fetch(cardFile).then(function (r) {{
            if (!r.ok) throw new Error('HTTP ' + r.status);
            return r.json();
          }});
        }}
        return cardPromise;
      }}
      function fmtVal(v, s) {{
        if (v == null || !isFinite(v)) return '';
        if (s != null && isFinite(s) && s > 0) return Number(v).toPrecision(6) + ' ± ' + Number(s).toPrecision(2);
        return Number(v).toPrecision(6);
      }}
      function fmtState(st) {{
        if (!st) return '';
        if (!st.L) return st.label || '';
        var cfg = (st.configuration || []).map(function (o) {{
          return o.n + o.orbital + (o.occupation > 1 ? '^' + o.occupation : '');
        }}).join('');
        var term = (st.multiplicity ? '^' + st.multiplicity : '') + st.L + (st.J ? '_' + st.J : '');
        return (cfg ? cfg + ' ' : '') + term + (st.F ? ' F=' + st.F : '');
      }}
      function rowLabel(r) {{
        var sts = r.states || [];
        if (sts.length === 2) return fmtState(sts[0]) + ' - ' + fmtState(sts[1]);
        if (sts.length === 1) return fmtState(sts[0]);
        return r.display_label || r.id || '';
      }}
      function renderFullSection(sec, sourcesByNum) {{
        var usedRefs = {{}};
        var items = [];
        if (sec.id === 'rydberg') {{
          (sec.groups || []).forEach(function (g) {{
            (g.source_numbers || []).forEach(function (n) {{ usedRefs[n] = true; }});
            var nr = g.n_range || [];
            var nTxt = nr.length === 2 ? ('n=' + nr[0] + '..' + nr[1]) : (nr.length === 1 ? ('n=' + nr[0]) : '');
            var vr = g.value_range || [];
            var fr = g.fugu_range || [];
            var meas = g.count + ' vals' + (vr.length === 2 ? ', ' + fmtVal(vr[0]) + ' .. ' + fmtVal(vr[1]) : '') + (g.unit ? ' ' + g.unit : '');
            var fg = g.fugu_count && fr.length === 2 ? (g.fugu_count + ' vals, ' + fmtVal(fr[0]) + ' .. ' + fmtVal(fr[1]) + (g.fugu_unit ? ' ' + g.fugu_unit : '')) : 'not computed';
            items.push({{
              search: ((g.series_label || '') + ' ' + (g.quantity || '') + ' ' + nTxt).toLowerCase(),
              html: '<tr><th scope="row">' + esc(g.series_label || '') + ' <span class="fq">' + esc(nTxt) + '</span><span class="m">' + esc((g.quantity || '').replace(/_/g, ' ')) + '</span></th>'
                  + '<td class="meas"><span class="num">' + esc(meas) + '</span></td>'
                  + '<td class="fugu"><span class="num">' + esc(fg) + '</span></td></tr>'
            }});
          }});
        }} else {{
          (sec.rows || []).forEach(function (r) {{
            if (r.source_number != null) usedRefs[r.source_number] = true;
            var lab = ((r.species ? r.species + ' ' : '') + rowLabel(r)).trim();
            var fg = r.fugu || {{}};
            var fgTxt = fg.flag === 'takes this value' ? 'takes this value'
              : (fg.value == null ? 'not computed' : fmtVal(fg.value, fg.uncertainty) + (fg.unit && fg.unit !== r.unit ? ' ' + fg.unit : ''));
            var q = (r.quantity || '').split(':').pop().replace(/_/g, ' ');
            items.push({{
              search: (lab + ' ' + q + ' ' + (r.unit || '')).toLowerCase(),
              html: '<tr><th scope="row">' + esc(lab) + '<span class="m">' + esc(q) + '</span></th>'
                  + '<td class="meas"><span class="num">' + esc(fmtVal(r.value, r.uncertainty)) + '</span> <span class="u">' + esc(r.unit || '') + '</span>'
                  + (r.source_number != null ? '<sup class="ref">[' + esc(r.source_number) + ']</sup>' : '') + '</td>'
                  + '<td class="fugu"><span class="num">' + esc(fgTxt) + '</span></td></tr>'
            }});
          }});
        }}
        var panel = document.createElement('div');
        panel.className = 'expanded-panel';
        var needFilter = items.length > 15;
        var head = '<div class="expanded-head"><span>All ' + items.length + ' entries in ' + esc(cardFile) + '</span>'
          + (needFilter ? '<input type="search" class="expanded-filter" placeholder="Filter rows (state, isotope, quantity)...">' : '')
          + '</div>';
        var tbl = '<div class="expanded-scroll"><table><colgroup><col class="c-l"><col class="c-m"><col class="c-f"></colgroup>'
          + '<thead><tr class="ih"><th>State / Series</th><th>Measured</th><th>fugu</th></tr></thead><tbody>'
          + items.map(function (it) {{ return it.html; }}).join('') + '</tbody></table></div>';
        var refNums = Object.keys(usedRefs).map(Number).sort(function (a, b) {{ return a - b; }});
        var cites = refNums.length ? '<ol class="expanded-cites">' + refNums.map(function (n) {{
          return '<li value="' + n + '">' + esc((sourcesByNum[n] || {{}}).citation || '') + '</li>';
        }}).join('') + '</ol>' : '';
        panel.innerHTML = head + tbl + cites;
        if (needFilter) {{
          var input = panel.querySelector('.expanded-filter');
          var rows = Array.prototype.slice.call(panel.querySelectorAll('tbody tr'));
          input.addEventListener('input', function () {{
            var q = input.value.trim().toLowerCase();
            rows.forEach(function (tr, idx) {{ tr.hidden = q && items[idx].search.indexOf(q) === -1; }});
          }});
        }}
        return panel;
      }}

      document.querySelectorAll('[data-expand-section]').forEach(function (btn) {{
        var sid = btn.getAttribute('data-expand-section');
        var origText = btn.textContent;
        var panel = null;
        btn.addEventListener('click', function () {{
          var blk = btn.closest('.blk');
          if (!blk) return;
          if (panel) {{
            panel.hidden = !panel.hidden;
            btn.textContent = panel.hidden ? origText : 'Hide full table \u25b4';
            return;
          }}
          btn.disabled = true;
          btn.textContent = 'Loading ' + cardFile + '...';
          loadCard().then(function (card) {{
            var sec = (card.sections || []).find(function (s) {{ return s.id === sid; }});
            if (!sec) {{ btn.textContent = 'No additional rows'; return; }}
            var byNum = {{}};
            (card.sources || []).forEach(function (s) {{ byNum[s.number] = s; }});
            panel = renderFullSection(sec, byNum);
            blk.appendChild(panel);
            btn.disabled = false;
            btn.textContent = 'Hide full table \u25b4';
          }}).catch(function (err) {{
            btn.disabled = false;
            btn.textContent = 'Failed to load (' + err.message + ')';
          }});
        }});
      }});
      var printRestores = [];
      window.addEventListener('beforeprint', function () {{
        printRestores = [];
        document.querySelectorAll('.refs-fold').forEach(function (el) {{
          if (!el.open) {{
            el.open = true;
            printRestores.push(el);
          }}
        }});
      }});
      window.addEventListener('afterprint', function () {{
        printRestores.forEach(function (el) {{ el.open = false; }});
        printRestores = [];
      }});
    }})();
  </script>"""


def web_fragment(
    card: dict,
    *,
    catalog_species: list[str] = (),
    prev_species: str | None = None,
    next_species: str | None = None,
    calculator_html: str = "",
) -> tuple[str, str, str]:
    """Return `(styles, content, scripts)` for rendering an element card inside `pages/template.html`."""
    species = card["header"]["species"]
    sp_esc = esc(species)
    nav_links = ['<a class="card-btn" href="index.html">&larr; All elements</a>']
    if prev_species:
        nav_links.append(f'<a class="card-btn" href="{esc(prev_species)}.html">&larr; {esc(prev_species)}</a>')
    if next_species:
        nav_links.append(f'<a class="card-btn" href="{esc(next_species)}.html">{esc(next_species)} &rarr;</a>')
    actions = []
    if calculator_html:
        actions.append('<a class="card-btn is-accent" href="#calculator">Calculator &darr;</a>')
    actions.extend(
        [
            '<button type="button" class="card-btn" onclick="window.print()">Print A4</button>',
            f'<a class="card-btn" href="{sp_esc}.card.json" download>{sp_esc} JSON</a>',
        ]
    )
    toolbar = (
        '<div class="card-toolbar">'
        f'<div class="card-toolbar-group">{"".join(nav_links)}</div>'
        f'<div class="card-toolbar-group">{"".join(actions)}</div>'
        '</div>'
    )
    caps = {s["id"]: WEB_SECTION_CAPS.get(s["id"], 3) for s in card["sections"]}
    article = _card_article(card, caps, interactive=True)

    cat_list = list(catalog_species)
    detail_links = [
        f'<a href="../catalog/#{esc(sp)}">{esc(sp)} datasheet &rarr;</a>'
        for sp in cat_list
    ]
    details_bar = ""
    if detail_links:
        details_bar = (
            '<section class="card-details-bar" aria-label="Precomputed datasheets and CSV downloads">'
            '<span>Precomputed datasheets &amp; CSVs</span>'
            f'<div class="card-details-links">{"".join(detail_links)}</div>'
            '</section>'
        )
    content = f'<div class="card-sheet">{toolbar}{article}{calculator_html}{details_bar}</div>'
    return WEB_CARD_STYLES, content, _card_expand_script(species)


def web_page(card: dict) -> str:
    """Standalone HTML fallback for direct card preview (the site uses `web_fragment`)."""
    species = esc(card["header"]["species"])
    nav = (f'<nav><a href="index.html">← Element cards</a>'
           f'<a href="{species}.card.json" download>Download {species} JSON</a></nav>')
    return page(card, {s["id"]: 3 for s in card["sections"]}, nav=nav)


def page(card: dict, caps: dict, *, nav: str = "") -> str:
    h = card["header"]
    name = h["name"] + (" ion" if h.get("charge") else "")
    css = (HERE / "cards.css").read_text()  # pages/cards/cards.css
    article = _card_article(card, caps, interactive=False)
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>{esc(name)} data card</title>
<style>{css}</style></head><body>{nav}{article}</body></html>"""


def pages_of(html_text: str) -> int:
    chrome = os.environ.get("CHROME") or shutil.which("google-chrome") or shutil.which("chromium")
    if not chrome:
        raise RuntimeError("Set CHROME to a Chrome or Chromium executable for A4 print fitting")
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "c.html"
        p.write_text(html_text)
        pdf = Path(td) / "c.pdf"
        for attempt in range(3):  # headless Chrome occasionally hangs; retry
            try:
                subprocess.run([chrome, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                                f"--print-to-pdf={pdf}", p.as_uri()], capture_output=True, timeout=40)
                break
            except subprocess.TimeoutExpired:
                subprocess.run(["pkill", "-f", f"print-to-pdf={pdf}"])
        return len(re.findall(rb"/Type\s*/Page[^s]", pdf.read_bytes()))


def build(card: dict) -> tuple[str, dict]:
    """Every section starts with one entry; sections then take one more entry in turn, in fixed order,
    while the card still prints on one page. A section that no longer fits stops growing."""
    order = [k for k in TITLES if any(s["id"] == k for s in card["sections"])]
    caps = {k: 1 for k in order}
    size = {k: section_size(card, k) + (1 if k == "isotope_shifts" else 0) for k in order}
    growing = [k for k in order if size[k] > 1]
    while growing:
        for k in list(growing):
            trial = dict(caps, **{k: caps[k] + 1})
            if pages_of(page(card, trial)) <= 1:
                caps = trial
                if caps[k] >= size[k]:
                    growing.remove(k)
            else:
                growing.remove(k)
    return page(card, caps), caps


def section_size(card, sid):
    s = next(x for x in card["sections"] if x["id"] == sid)
    if sid == "rydberg":
        return len(s.get("groups") or [])
    if sid == "isotope_shifts" and s.get("grid"):
        return len(s["grid"]["lines"])
    return len(s.get("rows") or [])


if __name__ == "__main__":
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    names = sys.argv[3:] or sorted(p.name[:-10] for p in src.glob("*.card.json"))
    for el in names:
        card = json.loads((src / f"{el}.card.json").read_text())
        text, caps = build(card)
        (out / f"{el}.html").write_text(text)
        print(el, caps)
