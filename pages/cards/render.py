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
        return tip_span("—", "Not in benchmark score snapshot", "na")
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


# ---------- web layout (native web, full experimental reference, linked citations) ------------
# Infinite parameterized series (Rydberg series) live in the interactive WASM calculator.
# All measured literature / experiment-calibrated rows are shown directly with zero hidden tables.
WEB_OMIT_SECTIONS = {"rydberg"}

CLASS_LABELS = {
    "alkali": "Alkali metal",
    "divalent": "Alkaline-earth",
    "ion": "Trapped ion",
}


def source_link(src: dict) -> tuple[str, str] | None:
    """Extract a clickable `(label, url)` from a source's identifier or citation."""
    for field in (src.get("identifier") or "", src.get("citation") or ""):
        if not field:
            continue
        m_doi = re.search(r"(?:doi:\s*|https?://(?:dx\.)?doi\.org/)(10\.\d{4,9}/[^\s,;)\"<>]+)", field, re.I)
        if m_doi:
            doi = m_doi.group(1).rstrip(".)];,")
            return f"doi:{doi}", f"https://doi.org/{doi}"
        m_arxiv = re.search(r"arXiv:\s*([a-z\-]+/\d{7}(?:v\d+)?|\d{4}\.\d{4,5}(?:v\d+)?)", field, re.I)
        if m_arxiv:
            aid = m_arxiv.group(1).rstrip(".)];,")
            return f"arXiv:{aid}", f"https://arxiv.org/abs/{aid}"
        m_url = re.search(r"(https?://[^\s,;)<>\"']+)", field)
        if m_url:
            url = m_url.group(1).rstrip(".)];,")
            return "source", url
    return None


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


def _core_html(core: str | None) -> str:
    """Typeset core strings like `[Xe]4f14.6s+` -> `[Xe] 4f<sup>14</sup> 6s<sup>+</sup>`."""
    if not core:
        return ""
    s = esc(str(core))
    s = re.sub(r"\](\d)", r"] \1", s)
    s = s.replace(".", " ")
    s = re.sub(r"(\d[spdfgh])(\d+)", r"\1<sup>\2</sup>", s)
    s = re.sub(r"\+", "<sup>+</sup>", s)
    return s


def _iso_col_html(label: str) -> str:
    if "/" in label:
        return " / ".join(species_html(part.strip()) for part in label.split("/"))
    return species_html(label)


def _fmt_abundance(ab: float | None) -> str:
    if ab is None:
        return ""
    if 0 < ab < 0.01:
        return f"{ab:.3f}%"
    return f"{ab:.2f}%"


def _row_has_fugu(row: dict) -> bool:
    fg = row.get("fugu") or {}
    return fg.get("flag") == "takes this value" or (
        fg.get("value") is not None and fg.get("flag") != "not computed"
    )


def _row_disambig_tag(row: dict) -> str:
    """Short physics tag (A/B/C, scalar/tensor, wavelength, g_J) so identical states stay distinct."""
    q = (row.get("quantity") or "").split(":", 1)[-1]
    conv = str(row.get("convention") or "")
    cond = row.get("conditions")
    cond_s = ", ".join(f"{k} {v}" for k, v in cond.items()) if isinstance(cond, dict) else str(cond or "")
    blob = f"{conv} {cond_s}".lower()
    tags: list[str] = []
    if q == "hyperfine_constant":
        if "dipole" in blob or re.search(r"\bconstant\s+a\b|\ba/h\b", blob):
            tags.append("A")
        elif "quadrupole" in blob or re.search(r"\bconstant\s+b\b|\bb/h\b", blob):
            tags.append("B")
        elif "octupole" in blob or re.search(r"\bconstant\s+c\b|\bc/h\b", blob):
            tags.append("C")
    elif q == "hyperfine_constant_C":
        tags.append("C")
    elif q in ("polarizability", "stark_polarizability", "scalar_polarizability", "tensor_polarizability", "vector_polarizability"):
        for tok in ("differential", "static", "dynamic", "scalar", "tensor", "vector"):
            if tok in blob and tok not in tags:
                tags.append(tok)
        m_wl = re.search(r"(\d{3,4}(?:\.\d+)?\s*nm)", f"{conv} {cond_s}", re.I)
        if m_wl:
            tags.append(m_wl.group(1))
    elif q == "g_factor":
        if "nuclear" in blob or "g_i" in blob:
            tags.append("g_I")
        elif "g_f" in blob:
            tags.append("g_F")
        elif "g_j" in blob or "lande" in blob or "landé" in blob:
            tags.append("g_J")
    elif q in ("magic_wavelength", "tuneout_wavelength"):
        lbl = str(row.get("display_label") or "")
        m_mf = re.search(r"\bm_?[FJ]\s*=\s*[±+-]?\d+(?:/\d+)?", f"{lbl} {cond_s}", re.I)
        if m_mf:
            tags.append(m_mf.group(0).replace(" ", ""))
    return " · ".join(tags[:3])


def _web_row_sort_key(row: dict, qorder: list[str]) -> tuple:
    q = row["quantity"]
    is_ip = 0 if q == "ionization_energy" else 1
    is_cal = 0 if (row.get("fugu") or {}).get("flag") == "takes this value" else 1
    return (
        qorder.index(q),
        is_ip,
        _row_shell_rank(row),
        1 if _row_has_f(row) else 0,
        is_cal,
        0 if _row_has_fugu(row) else 1,
        row.get("priority_rank", 1e9),
    )


def _render_web_isotope_grid(sec: dict) -> tuple[str, int, int]:
    """Full native-web isotope-shift table: all lines and isotopes, no empty fugu sub-lines."""
    grid = sec["grid"]
    rows = {r["id"]: r for r in sec.get("rows") or []}
    lines_shown = grid["lines"]
    used = [i for i in range(len(grid["isotopes"])) if any(any(c in rows for c in ln["cells"][i]) for ln in lines_shown)]
    isos = [grid["isotopes"][i] for i in used]
    if not lines_shown or not isos:
        return "", 0, 0

    has_fugu = any(
        _row_has_fugu(rows[rid])
        for ln in lines_shown
        for i in used
        for rid in ln["cells"][i]
        if rid in rows
    )
    n_fugu = sum(
        1
        for ln in lines_shown
        for i in used
        if any(rid in rows and _row_has_fugu(rows[rid]) for rid in ln["cells"][i])
    )
    badge = '<span class="sec-note">Measured literature</span>' if not has_fugu else ""
    out = [
        f'<section class="data-sec iso-sec" id="sec-isotope_shifts" data-section="isotope_shifts">',
        f'<div class="sec-head"><h2>{TITLES["isotope_shifts"]}<span class="sec-cnt">{len(lines_shown)}</span></h2>{badge}</div>',
        '<div class="tbl-wrap"><table class="data-tbl iso-tbl">',
        '<thead><tr><th class="iso-line-col">Transition</th>'
        + "".join(f'<th class="iso-col">{_iso_col_html(i)}</th>' for i in isos)
        + "</tr></thead><tbody>",
    ]
    for line in lines_shown:
        cells = []
        members = [rows[i] for c in line["cells"] for i in c if i in rows]
        big = max((abs(r["value"]) for r in members), default=0)
        u0 = members[0].get("unit") if members else ""
        _, _, lu = rescale(big, None, u0)
        lf = FREQ[u0] / FREQ[lu] if u0 in FREQ else 1.0
        row_has_fg = False
        for cell in [line["cells"][i] for i in used]:
            rs = [
                dict(
                    rows[i],
                    value=rows[i]["value"] * lf,
                    uncertainty=(rows[i].get("uncertainty") or 0) * lf or None,
                    fugu=(
                        dict(
                            rows[i]["fugu"],
                            value=rows[i]["fugu"]["value"] * lf,
                            uncertainty=(rows[i]["fugu"].get("uncertainty") or 0) * lf or None,
                        )
                        if rows[i].get("fugu") and rows[i]["fugu"].get("value") is not None
                        else rows[i].get("fugu")
                    ),
                )
                for i in cell
                if i in rows
            ]
            if not rs:
                cells.append('<td class="iso"><span class="na">—</span></td>')
                continue
            r = min(rs, key=lambda x: x.get("uncertainty") or 1e99)
            disp_v, exact_v = fmt_web_value(r["value"], r.get("uncertainty"))
            mhtml = tip_span(disp_v, f"Exact: {exact_v} {lu or u0}".strip() if exact_v else "", "num")
            if has_fugu and _row_has_fugu(r):
                row_has_fg = True
                fhtml = fugu_web_cell(r.get("fugu"), r.get("uncertainty"))
                sub = f'<span class="fv">{fhtml}</span>'
            else:
                sub = ""
            cells.append(f'<td class="iso">{mhtml}<sup class="ref">{r["source_number"]}</sup>{sub}</td>')
        lab = typeset_label(line["display_label"]) + (f' <span class="u">{unit(lu)}</span>' if u0 in FREQ else "")
        search_txt = f"{line['display_label']} {' '.join(isos)} isotope shift".lower()
        out.append(
            f'<tr data-row="1" data-bench="{"1" if row_has_fg else "0"}" data-search="{esc(search_txt)}">'
            f'<th scope="row" class="iso-line-col">{lab}</th>{"".join(cells)}</tr>'
        )
    out.append("</tbody></table></div>")
    if has_fugu:
        out.append('<p class="tbl-foot">Top: measured shift · bottom: fugu King-plot fit.</p>')
    out.append("</section>")
    return "".join(out), len(lines_shown), n_fugu


def render_web_section(sec: dict, card: dict) -> tuple[str, int, int]:
    """Render one full-width native web data section with ALL measured rows and zero empty fugu columns."""
    sid = sec["id"]
    if sid in WEB_OMIT_SECTIONS:
        return "", 0, 0
    rows = sec.get("rows") or []
    if not rows:
        return "", 0, 0
    if sid == "isotope_shifts" and sec.get("grid"):
        return _render_web_isotope_grid(sec)

    merged = merge_duplicates(rows)
    if not merged:
        return "", 0, 0

    qorder = list(dict.fromkeys(r["quantity"] for r in merged))
    shown = sorted(merged, key=lambda r: _web_row_sort_key(r, qorder))
    n_fugu = sum(1 for r in shown if _row_has_fugu(r))
    has_fugu = n_fugu > 0
    ncols = 3 if has_fugu else 2
    col_head = (
        '<thead><tr><th class="col-state">State / Transition</th>'
        '<th class="col-meas">Measured</th>'
        + ('<th class="col-fugu">fugu</th>' if has_fugu else "")
        + "</tr></thead>"
    )
    sec_note = "" if has_fugu else '<span class="sec-note">Measured literature</span>'
    out = [
        f'<section class="data-sec" id="sec-{esc(sid)}" data-section="{esc(sid)}">',
        f'<div class="sec-head"><h2>{TITLES.get(sid, sid)}<span class="sec-cnt">{len(shown)}</span></h2>{sec_note}</div>',
        f'<div class="tbl-wrap"><table class="data-tbl{" is-2col" if not has_fugu else ""}">{col_head}<tbody>',
    ]
    base_labels = [row_label(r) for r in shown]
    multi_species = len({r.get("species") for r in shown if r.get("species")}) > 1
    last_q = None
    for r in shown:
        if r["quantity"] != last_q:
            out.append(f'<tr class="qh" data-qh="1"><td colspan="{ncols}">{qname(r["quantity"])}</td></tr>')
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

        lab = row_label(r)
        sp = r.get("species") or ""
        if sp and (multi_species or base_labels.count(lab) > 1):
            lab = f'<span class="sp-tag">{species_html(sp)}</span> {lab}'
        dtag = _row_disambig_tag(r)
        if dtag:
            lab += f' <span class="row-tag">{esc(dtag)}</span>'
        if cond and not exact_v:
            lab = tip_span(lab, cond)

        fugu_td = ""
        row_bench = "1" if _row_has_fugu(r) else "0"
        if has_fugu:
            fhtml = fugu_web_cell(fg, s)
            if (
                fg.get("value") is not None
                and fg.get("flag") != "takes this value"
                and fg.get("unit")
                and fg["unit"] != r.get("unit")
                and not (fg["unit"] in FREQ and r.get("unit") in FREQ)
            ):
                fhtml += f' <span class="u">{unit(fg["unit"])}</span>'
            fugu_td = f'<td class="fugu">{fhtml}</td>'

        search_txt = " ".join(
            p for p in (sp, r.get("display_label") or "", qname(r["quantity"]), dtag, u or "") if p
        ).lower()
        out.append(
            f'<tr data-row="1" data-bench="{row_bench}" data-search="{esc(search_txt)}">'
            f'<th scope="row">{lab}</th>'
            f'<td class="meas">{meas_num} <span class="u">{u_html}</span>'
            f'<sup class="ref">{r["source_number"]}</sup></td>'
            f'{fugu_td}</tr>'
        )
    out.append("</tbody></table></div></section>")
    return "".join(out), len(shown), n_fugu


def _find_ground_ip_row(card: dict) -> dict | None:
    """Best ground-state ionization energy row from the card (for linked citation in hero card)."""
    cands = []
    for sec in card.get("sections") or []:
        if sec.get("id") != "optical_lines_levels":
            continue
        for r in sec.get("rows") or []:
            if r.get("quantity") != "ionization_energy":
                continue
            has_f = _row_has_f(r)
            unc = r.get("uncertainty")
            cands.append((1 if has_f else 0, 0 if (r.get("unit") == "cm^-1") else 1, unc if unc else 1e99, r))
    if not cands:
        return None
    cands.sort(key=lambda x: x[:3])
    return cands[0][3]


def _render_element_hero_card(card: dict, atom_meta: list[dict], catalog_species: list[str]) -> str:
    """Compact web summary card for the element + its fixed finite properties + level diagram."""
    h = card["header"]
    sym = h["symbol"] + ("<sup>+</sup>" * h.get("charge", 0) if h.get("charge") else "")
    name = h["name"] + (" ion" if h.get("charge") else "")
    gs = h.get("ground_state") or {}
    weight = h.get("standard_atomic_weight")

    cls = atom_meta[0].get("class") if atom_meta else ("ion" if h.get("charge") else "")
    if h["Z"] == 1:
        cls_label = "Hydrogen"
    elif cls == "divalent" and h["symbol"] == "Yb":
        cls_label = "Two-valence"
    else:
        cls_label = CLASS_LABELS.get(cls, "")
    core = atom_meta[0].get("core") if atom_meta else ""
    sub_parts = []
    if gs:
        sub_parts.append(f"Ground state {state_html(gs)}")
    if core:
        sub_parts.append(f"Core {_core_html(core)}")

    facts: list[str] = []
    ip_row = _find_ground_ip_row(card)
    if ip_row is not None:
        v, s, u = rescale(ip_row["value"], ip_row.get("uncertainty"), ip_row.get("unit"))
        disp_v, exact_v = fmt_web_value(v, s)
        ip_val = tip_span(disp_v, f"Exact: {exact_v} {u or ''}".strip() if exact_v else "", "num")
        facts.append(
            f'<div><dt>Ionization energy</dt><dd>{ip_val} <span class="u">{unit(u)}</span>'
            f'<sup class="ref">{ip_row["source_number"]}</sup></dd></div>'
        )
    elif atom_meta and atom_meta[0].get("ip_cm") is not None:
        ip_cm = float(atom_meta[0]["ip_cm"])
        ip_ev = ip_cm / 8065.543937
        facts.append(
            f'<div><dt>Ionization energy</dt><dd><span class="num">{ip_cm:.2f}</span> '
            f'<span class="u">cm⁻¹</span> <span class="fact-sub">({ip_ev:.4f} eV)</span></dd></div>'
        )
    if weight:
        facts.append(
            f'<div><dt>Atomic weight</dt><dd><span class="num">{weight:.4f}</span> <span class="u">u</span></dd></div>'
        )
    hfs_items = [
        (m["species"], m["ground_hfs_ghz"])
        for m in atom_meta
        if m.get("ground_hfs_ghz") is not None
    ]
    if hfs_items:
        hfs_html = " · ".join(
            f'{species_html(sp)} <span class="num">{val:.5g}</span> <span class="u">GHz</span>'
            for sp, val in hfs_items[:3]
        )
        facts.append(f"<div><dt>Ground HFS</dt><dd>{hfs_html}</dd></div>")

    isos = h.get("isotopes") or []
    if isos:
        iso_rows = []
        for i in isos:
            ab = (i.get("abundance_percent") or {}).get("value")
            sp = (i.get("spin") or {}).get("value") or "0"
            iso_rows.append(
                f"<tr><th scope='row'><sup>{i['A']}</sup>{esc(h['symbol'])}</th>"
                f"<td>{_fmt_abundance(ab)}</td>"
                f"<td>{esc(str(sp))}</td></tr>"
            )
        iso_html = (
            '<div class="el-isos-block">'
            '<div class="el-subhead">Natural isotopes</div>'
            '<table class="iso-t"><thead><tr><th>Isotope</th><th>Abundance</th><th>Spin I</th></tr></thead>'
            f'<tbody>{"".join(iso_rows)}</tbody></table></div>'
        )
    elif catalog_species:
        sp_list = ", ".join(species_html(sp) for sp in catalog_species)
        iso_html = (
            '<div class="el-isos-block">'
            '<div class="el-subhead">Isotopes in fugu</div>'
            f'<p class="el-iso-note">No stable isotopes · built-in: {sp_list}</p></div>'
        )
    else:
        iso_html = ""

    diag = diagram_svg(card)
    diag_html = f'<figure class="el-diag">{diag}</figure>' if diag else ""
    cls_pill = f'<span class="el-cls-pill">{esc(cls_label)}</span>' if cls_label else ""
    facts_html = f'<dl class="el-facts">{"".join(facts)}</dl>' if facts else ""

    return (
        f'<section class="el-hero-card" aria-label="{esc(name)} summary">'
        '<div class="el-hero-top">'
        f'<div class="tile"><span class="z">{h["Z"]}</span><span class="sym">{sym}</span>'
        f'<span class="w">{"" if not weight else f"{weight:.3f}"}</span></div>'
        '<div class="el-title-wrap">'
        f'<div class="el-title-row"><h1>{esc(name)}</h1>{cls_pill}</div>'
        f'<p class="el-sub">{" &middot; ".join(sub_parts)}</p>'
        '</div>'
        '</div>'
        f'<div class="el-hero-grid{"" if diag else " is-single"}">'
        f'<div class="el-fixed-col">{facts_html}{iso_html}</div>'
        f'{diag_html}'
        '</div>'
        '</section>'
    )


def _linkify_citations(fragments: list[str], card: dict) -> tuple[list[str], list[dict]]:
    """Renumber `<sup class="ref">N</sup>` across fragments in order of appearance and link to `#ref-k`."""
    order: list[int] = []
    combined = "".join(fragments)
    for m in re.finditer(r'<sup class="ref">([\d,]+)</sup>', combined):
        for n in m.group(1).split(","):
            num = int(n)
            if num not in order:
                order.append(num)
    renum = {old: i + 1 for i, old in enumerate(order)}
    cite_by_num = {s["number"]: s for s in card.get("sources") or []}

    def repl(m: re.Match) -> str:
        links = []
        for n in m.group(1).split(","):
            old = int(n)
            new = renum[old]
            tip = esc((cite_by_num.get(old) or {}).get("citation") or f"Reference {new}")
            links.append(f'<a href="#ref-{new}" title="{tip}">{new}</a>')
        return '<sup class="ref">' + ",".join(links) + "</sup>"

    pat = re.compile(r'<sup class="ref">([\d,]+)</sup>')
    linked = [pat.sub(repl, frag) for frag in fragments]
    ordered_sources = [cite_by_num[o] for o in order if o in cite_by_num]
    return linked, ordered_sources


def _render_references_section(ordered_sources: list[dict], card: dict) -> str:
    """Always-visible web bibliography with `#ref-k` anchors and clickable DOI/arXiv/URL links."""
    if not ordered_sources:
        return ""
    items = []
    for idx, src in enumerate(ordered_sources, start=1):
        cite_html = esc(src.get("citation") or "")
        link = source_link(src)
        ext = ""
        if link:
            lbl, url = link
            ext = (
                f' <a class="ref-ext" href="{esc(url)}" target="_blank" rel="noopener noreferrer">'
                f'{esc(lbl)} &#x2197;</a>'
            )
        items.append(f'<li id="ref-{idx}"><span class="ref-txt">{cite_html}{ext}</span></li>')
    freeze_id = esc(str(card.get("freeze_id") or ""))
    meta = f'<p class="ref-meta">{len(ordered_sources)} cited paper{"s" if len(ordered_sources) != 1 else ""}' + (
        f" &middot; Database freeze {freeze_id}" if freeze_id else ""
    ) + "</p>"
    return (
        '<section class="ref-section" id="references" aria-labelledby="refs-heading">'
        f'<div class="sec-head"><h2 id="refs-heading">References<span class="sec-cnt">{len(ordered_sources)}</span></h2></div>'
        f'<ol class="ref-list">{"".join(items)}</ol>'
        f'{meta}</section>'
    )


# ---------- sections --------------------------------------------------------------------------
def render_section(sec: dict, cap: int, card: dict, *, interactive: bool = False) -> tuple[str, int]:
    if interactive:
        rendered, count, _ = render_web_section(sec, card)
        return rendered, count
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


WEB_SECTION_ORDER = (
    "optical_lines_levels",
    "lifetimes_decays",
    "hyperfine",
    "trapping",
    "zeeman_stark",
    "isotope_shifts",
    "interactions",
)

WEB_SHORT_TITLES = {
    "optical_lines_levels": "Optical lines",
    "lifetimes_decays": "Lifetimes",
    "hyperfine": "Hyperfine",
    "trapping": "Trapping",
    "zeeman_stark": "Zeeman & Stark",
    "isotope_shifts": "Isotope shifts",
    "interactions": "Interactions",
}

WEB_CARD_STYLES = """
    .el-page {
      --diag-ink: var(--ink);
      --diag-muted: var(--ink-3);
      --diag-bg: var(--surface);
      --diag-grid: var(--rule-soft);
      --diag-ryd: var(--ink-3);
      --diag-tr: var(--accent);
      --diag-tr-weak: var(--ink-3);
    }
    .card-toolbar {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 8px 12px;
      margin-bottom: 16px;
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
      border-radius: var(--radius-sm);
      border: 1px solid var(--rule);
      background: var(--surface);
      color: var(--ink-2);
      font: inherit;
      font-size: var(--text-sm);
      font-weight: 500;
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
    .el-hero-card {
      background: var(--surface);
      border: 1px solid var(--rule);
      border-radius: var(--radius-lg);
      box-shadow: var(--shadow-card);
      padding: 20px 24px 22px;
      margin-bottom: 16px;
    }
    .el-hero-top {
      display: flex;
      align-items: center;
      gap: 15px;
      padding-bottom: 16px;
      margin-bottom: 16px;
      border-bottom: 1px solid var(--rule);
    }
    .el-hero-card .tile {
      flex: none;
      width: 62px;
      height: 62px;
      border: 1.5px solid var(--accent);
      border-radius: var(--radius-md);
      background: var(--accent-soft);
      display: grid;
      grid-template-rows: auto 1fr auto;
      padding: 4px 6px;
      color: var(--accent);
      line-height: 1;
    }
    .el-hero-card .tile .z { font: 600 10px var(--mono); }
    .el-hero-card .tile .sym { font: 700 var(--text-xl)/1 var(--sans); letter-spacing: -0.03em; text-align: center; align-self: center; }
    .el-hero-card .tile .sym sup { font-size: 0.52em; }
    .el-hero-card .tile .w { font: 500 9px var(--mono); text-align: right; opacity: 0.85; }
    .el-title-wrap { min-width: 0; flex: 1; }
    .el-title-row {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px 10px;
      margin-bottom: 3px;
    }
    .el-title-wrap h1 {
      margin: 0;
      font-family: var(--sans);
      font-size: var(--text-xl);
      font-weight: 700;
      letter-spacing: -0.025em;
      line-height: 1.15;
      color: var(--ink);
    }
    .el-cls-pill {
      display: inline-flex;
      align-items: center;
      padding: 2px 9px;
      border-radius: 999px;
      background: var(--surface-sunken);
      border: 1px solid var(--rule);
      font-size: var(--text-2xs);
      font-weight: 600;
      color: var(--ink-2);
    }
    .el-sub {
      margin: 0;
      font-size: var(--text-sm);
      color: var(--ink-2);
    }
    .el-hero-grid {
      display: grid;
      grid-template-columns: minmax(0, 0.86fr) minmax(0, 1.14fr);
      gap: 20px 24px;
      align-items: start;
    }
    .el-hero-grid.is-single { grid-template-columns: 1fr; }
    .el-fixed-col {
      display: flex;
      flex-direction: column;
      gap: 16px;
      min-width: 0;
    }
    .el-facts {
      margin: 0;
      display: grid;
      grid-template-columns: 1fr;
      gap: 9px;
    }
    .el-facts > div {
      display: flex;
      flex-direction: column;
      gap: 2px;
      padding-bottom: 8px;
      border-bottom: 1px solid var(--rule-soft);
    }
    .el-facts > div:last-child { padding-bottom: 0; border-bottom: none; }
    .el-facts dt {
      font-size: var(--text-2xs);
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--ink-3);
    }
    .el-facts dd {
      margin: 0;
      font-size: var(--text-sm);
      color: var(--ink);
    }
    .el-facts .fact-sub {
      font-size: var(--text-xs);
      color: var(--ink-3);
    }
    .el-subhead {
      font-size: var(--text-2xs);
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--ink-3);
      margin-bottom: 6px;
    }
    .el-iso-note {
      margin: 0;
      font-size: var(--text-sm);
      color: var(--ink-2);
    }
    .el-isos-block .iso-t {
      width: 100%;
      border-collapse: collapse;
      font-size: var(--text-xs);
      font-family: var(--mono);
    }
    .el-isos-block .iso-t th,
    .el-isos-block .iso-t td {
      padding: 4px 6px;
      text-align: right;
      border-bottom: 1px solid var(--rule-soft);
    }
    .el-isos-block .iso-t tbody tr:last-child th,
    .el-isos-block .iso-t tbody tr:last-child td { border-bottom: none; }
    .el-isos-block .iso-t thead th {
      font-family: var(--sans);
      font-size: var(--text-2xs);
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: var(--ink-3);
      border-bottom: 1px solid var(--rule);
      padding-bottom: 4px;
    }
    .el-isos-block .iso-t thead th:first-child,
    .el-isos-block .iso-t tbody th {
      text-align: left;
      padding-left: 0;
    }
    .el-isos-block .iso-t tbody th {
      font-family: var(--sans);
      font-size: var(--text-sm);
      font-weight: 600;
      color: var(--ink);
    }
    .el-isos-block .iso-t td:last-child,
    .el-isos-block .iso-t thead th:last-child { padding-right: 0; }
    .el-diag {
      margin: 0;
      padding: 10px 8px 6px;
      border-radius: var(--radius-md);
      border: 1px solid var(--rule-soft);
      background: var(--surface);
      min-width: 0;
    }
    .el-diag svg { width: 100%; height: auto; display: block; }
    .jump-nav {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 6px;
      margin: 0 0 22px;
    }
    .jump-nav a {
      display: inline-flex;
      align-items: center;
      gap: 5px;
      padding: 5px 11px;
      border-radius: 999px;
      border: 1px solid var(--rule);
      background: var(--surface);
      color: var(--ink-2);
      font-size: var(--text-xs);
      font-weight: 500;
      text-decoration: none;
      transition: border-color 140ms ease, color 140ms ease, background 140ms ease;
    }
    .jump-nav a:hover {
      border-color: var(--accent-border);
      background: var(--accent-soft);
      color: var(--accent);
      text-decoration: none;
    }
    .jump-nav a.is-primary {
      border-color: var(--accent-border);
      background: var(--accent-soft);
      color: var(--accent);
      font-weight: 600;
    }
    .jump-nav .j-cnt {
      font-family: var(--mono);
      font-size: var(--text-2xs);
      color: var(--ink-3);
    }
    .el-page .embed-calc {
      margin-top: 0;
      margin-bottom: 34px;
    }
    .data-header {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 10px 14px;
      margin: 0 0 18px;
      padding-bottom: 12px;
      border-bottom: 1px solid var(--rule);
    }
    .data-header-title h2 {
      margin: 0;
      font-family: var(--sans);
      font-size: var(--text-lg);
      font-weight: 650;
      letter-spacing: -0.02em;
      color: var(--ink);
    }
    .data-header-title p {
      margin: 3px 0 0;
      font-size: var(--text-xs);
      color: var(--ink-3);
    }
    .data-controls {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px 12px;
    }
    .ref-filter-input {
      border: 1px solid var(--rule);
      background: var(--surface);
      color: var(--ink);
      font: inherit;
      font-size: var(--text-sm);
      padding: 6px 11px;
      border-radius: var(--radius-sm);
      width: 230px;
      max-width: 100%;
      transition: border-color 140ms ease;
    }
    .ref-filter-input:hover,
    .ref-filter-input:focus { border-color: var(--accent-border); }
    .bench-toggle {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      font-size: var(--text-xs);
      color: var(--ink-2);
      cursor: pointer;
      user-select: none;
    }
    .bench-toggle input {
      accent-color: var(--accent);
      margin: 0;
      cursor: pointer;
    }
    .filter-status {
      margin: -8px 0 16px;
      font-size: var(--text-xs);
      color: var(--ink-3);
      font-family: var(--mono);
    }
    .data-sec {
      margin: 0 0 28px;
      scroll-margin-top: 20px;
    }
    .sec-head {
      display: flex;
      align-items: baseline;
      justify-content: space-between;
      gap: 10px;
      margin-bottom: 10px;
    }
    .sec-head h2 {
      margin: 0;
      font-family: var(--sans);
      font-size: var(--text-md);
      font-weight: 650;
      letter-spacing: -0.015em;
      color: var(--ink);
      display: inline-flex;
      align-items: baseline;
      gap: 8px;
    }
    .sec-cnt {
      font-family: var(--mono);
      font-size: var(--text-xs);
      font-weight: 500;
      color: var(--ink-3);
    }
    .sec-note {
      font-size: var(--text-xs);
      color: var(--ink-3);
    }
    .tbl-wrap {
      border: 1px solid var(--rule);
      border-radius: var(--radius-md);
      background: var(--surface);
      box-shadow: var(--shadow-card);
    }
    .iso-sec .tbl-wrap {
      overflow-x: auto;
    }
    .data-tbl {
      width: 100%;
      border-collapse: collapse;
      font-size: var(--text-sm);
    }
    .data-tbl thead th {
      background: var(--surface-subtle);
      color: var(--ink-3);
      font-size: var(--text-2xs);
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      text-align: left;
      padding: 8px 14px;
      border-bottom: 1px solid var(--rule);
    }
    .data-tbl thead th:first-child { border-top-left-radius: calc(var(--radius-md) - 1px); }
    .data-tbl thead th:last-child { border-top-right-radius: calc(var(--radius-md) - 1px); }
    .data-tbl .col-state { width: 47%; }
    .data-tbl .col-meas { width: 31%; }
    .data-tbl .col-fugu { width: 22%; }
    .data-tbl.is-2col .col-state { width: 58%; }
    .data-tbl.is-2col .col-meas { width: 42%; }
    .data-tbl tbody th,
    .data-tbl tbody td {
      padding: 7px 14px;
      vertical-align: baseline;
      border-bottom: 1px solid var(--rule-soft);
    }
    .data-tbl tbody tr:last-child th,
    .data-tbl tbody tr:last-child td { border-bottom: none; }
    .data-tbl tbody th[scope="row"] {
      text-align: left;
      font-weight: 500;
      color: var(--ink);
    }
    .data-tbl tbody tr[data-row]:hover th,
    .data-tbl tbody tr[data-row]:hover td {
      background: var(--surface-subtle);
    }
    .data-tbl tr.qh td {
      font-size: var(--text-2xs);
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--accent);
      background: var(--surface-subtle);
      padding: 6px 14px;
      border-bottom: 1px solid var(--rule-soft);
    }
    .sp-tag {
      display: inline-block;
      min-width: 3.1em;
      font-family: var(--sans);
      font-weight: 600;
      color: var(--ink-2);
      margin-right: 4px;
    }
    .row-tag {
      display: inline-block;
      margin-left: 6px;
      padding: 1px 6px;
      border-radius: var(--radius-xs);
      background: var(--surface-sunken);
      color: var(--ink-3);
      font-family: var(--mono);
      font-size: var(--text-2xs);
      font-weight: 500;
      vertical-align: baseline;
    }
    .el-page .num {
      font-family: var(--mono);
      font-size: var(--text-xs);
      font-variant-numeric: tabular-nums;
      color: var(--ink);
      white-space: nowrap;
    }
    .el-page .u {
      color: var(--ink-3);
      font-size: var(--text-xs);
      white-space: nowrap;
    }
    .el-page sup.ref {
      font-family: var(--mono);
      font-size: var(--text-2xs);
      margin-left: 3px;
      line-height: 0;
    }
    .el-page sup.ref a {
      color: var(--accent);
      padding: 1px 2px;
      border-radius: var(--radius-xs);
      text-decoration: none;
    }
    .el-page sup.ref a:hover {
      background: var(--accent-soft);
      color: var(--accent-hover);
      text-decoration: underline;
    }
    .el-page .fugu { color: var(--ink-2); }
    .el-page .na { font-size: var(--text-xs); color: var(--ink-3); opacity: 0.65; }
    .el-page .cal-tag {
      display: inline-block;
      padding: 1px 7px;
      border-radius: var(--radius-xs);
      background: var(--accent-soft);
      color: var(--accent);
      font-family: var(--mono);
      font-size: var(--text-2xs);
      font-weight: 600;
    }
    .el-page .fq { font-size: var(--text-xs); color: var(--ink-3); }
    .iso-tbl th.iso-col,
    .iso-tbl td.iso {
      text-align: right;
      white-space: nowrap;
      padding-left: 12px;
      padding-right: 12px;
    }
    .iso-tbl thead th.iso-col {
      text-transform: none;
      letter-spacing: 0;
      font-family: var(--sans);
      font-size: var(--text-xs);
      font-weight: 600;
      color: var(--ink-2);
    }
    .iso-tbl .iso-line-col {
      min-width: 170px;
      white-space: nowrap;
    }
    .iso-tbl .fv {
      display: block;
      font-size: var(--text-2xs);
      color: var(--ink-3);
      margin-top: 2px;
    }
    .tbl-foot {
      margin: 7px 2px 0;
      font-size: var(--text-xs);
      color: var(--ink-3);
    }
    .el-page .has-tip {
      position: relative;
      cursor: help;
    }
    .el-page .has-tip:hover,
    .el-page .has-tip:focus-visible {
      text-decoration: underline dotted var(--accent-border);
      text-underline-offset: 3px;
    }
    .el-page .cal-tag.has-tip,
    .el-page .na.has-tip { text-decoration: none; }
    .el-page .has-tip:hover::after,
    .el-page .has-tip:focus-visible::after {
      content: attr(data-tip);
      position: absolute;
      left: 50%;
      bottom: calc(100% + 7px);
      transform: translateX(-50%);
      z-index: 30;
      width: max-content;
      max-width: 270px;
      padding: 6px 9px;
      border-radius: var(--radius-sm);
      background: var(--term-bg);
      color: var(--term-fg);
      border: 1px solid var(--term-border);
      box-shadow: var(--shadow-tip);
      font-family: var(--sans);
      font-size: var(--text-xs);
      font-style: normal;
      font-weight: 450;
      line-height: 1.4;
      white-space: normal;
      text-align: left;
      pointer-events: none;
    }
    .el-page td.fugu .has-tip:hover::after,
    .el-page td.fugu .has-tip:focus-visible::after {
      left: auto;
      right: 0;
      transform: none;
    }
    .ref-section {
      margin: 34px 0 20px;
      padding-top: 22px;
      border-top: 1px solid var(--rule);
      scroll-margin-top: 20px;
    }
    .ref-section .sec-head h2 {
      font-size: var(--text-lg);
      letter-spacing: -0.02em;
    }
    .ref-list {
      margin: 10px 0 0;
      padding-left: 26px;
      font-size: var(--text-sm);
      line-height: 1.55;
      color: var(--ink-2);
    }
    .ref-list li {
      padding: 4px 8px;
      margin-bottom: 3px;
      border-radius: var(--radius-sm);
      scroll-margin-top: 24px;
      transition: background 220ms ease, box-shadow 220ms ease;
    }
    .ref-list li::marker {
      font-family: var(--mono);
      font-size: var(--text-xs);
      color: var(--accent);
      font-weight: 600;
    }
    .ref-list li:target {
      background: var(--accent-soft);
      box-shadow: inset 3px 0 0 var(--accent);
      color: var(--ink);
    }
    .ref-ext {
      display: inline-flex;
      align-items: center;
      margin-left: 6px;
      padding: 1px 6px;
      border-radius: var(--radius-xs);
      border: 1px solid var(--rule);
      background: var(--surface);
      font-family: var(--mono);
      font-size: var(--text-2xs);
      color: var(--accent);
      text-decoration: none;
      white-space: nowrap;
    }
    .ref-ext:hover {
      border-color: var(--accent-border);
      background: var(--accent-soft);
      text-decoration: none;
    }
    .ref-meta {
      margin: 12px 0 0;
      font-family: var(--mono);
      font-size: var(--text-xs);
      color: var(--ink-3);
    }
    .card-details-bar {
      margin-top: 22px;
      padding: 14px 18px;
      border-radius: var(--radius-md);
      border: 1px solid var(--rule);
      background: var(--surface-subtle);
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 10px 16px;
      font-size: var(--text-sm);
      color: var(--ink-2);
    }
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
      border-radius: var(--radius-sm);
      border: 1px solid var(--rule);
      background: var(--surface);
      color: var(--accent);
      font-size: var(--text-sm);
      font-weight: 600;
      text-decoration: none;
      transition: border-color 140ms ease, background 140ms ease;
    }
    .card-details-links a:hover {
      border-color: var(--accent-border);
      background: var(--accent-soft);
      text-decoration: none;
    }
    @media (max-width: 720px) {
      .el-hero-card { padding: 16px; }
      .el-hero-grid { grid-template-columns: 1fr; }
      .tbl-wrap { overflow-x: auto; }
      .data-tbl thead th,
      .data-tbl tbody th,
      .data-tbl tbody td { padding: 6px 10px; }
    }
"""


def _web_filter_script() -> str:
    return """  <script>
    (function () {
      var input = document.getElementById('ref-filter');
      var benchOnly = document.getElementById('ref-bench-only');
      var status = document.getElementById('filter-status');
      if (!input && !benchOnly) return;
      var sections = Array.prototype.slice.call(document.querySelectorAll('.data-sec'));

      function applyFilter() {
        var q = input ? input.value.trim().toLowerCase() : '';
        var onlyB = !!(benchOnly && benchOnly.checked);
        var active = !!q || onlyB;
        var shownTotal = 0;
        var allTotal = 0;
        sections.forEach(function (sec) {
          var rows = Array.prototype.slice.call(sec.querySelectorAll('tr[data-row]'));
          var secShown = 0;
          rows.forEach(function (tr) {
            allTotal += 1;
            var hay = tr.getAttribute('data-search') || '';
            var isBench = tr.getAttribute('data-bench') === '1';
            var ok = (!q || hay.indexOf(q) !== -1) && (!onlyB || isBench);
            tr.hidden = !ok;
            if (ok) {
              secShown += 1;
              shownTotal += 1;
            }
          });
          var tbody = sec.querySelector('tbody');
          if (tbody) {
            var qh = null;
            var qhHasVisible = false;
            Array.prototype.forEach.call(tbody.children, function (tr) {
              if (tr.getAttribute('data-qh') === '1') {
                if (qh) qh.hidden = !qhHasVisible;
                qh = tr;
                qhHasVisible = false;
              } else if (tr.getAttribute('data-row') === '1' && !tr.hidden) {
                qhHasVisible = true;
              }
            });
            if (qh) qh.hidden = !qhHasVisible;
          }
          sec.hidden = active && secShown === 0;
        });
        if (status) {
          status.hidden = !active;
          if (active) {
            status.textContent = 'Showing ' + shownTotal + ' of ' + allTotal + ' rows';
          }
        }
      }

      if (input) input.addEventListener('input', applyFilter);
      if (benchOnly) benchOnly.addEventListener('change', applyFilter);
    })();
  </script>"""


def web_fragment(
    card: dict,
    *,
    catalog_species: list[str] = (),
    prev_species: str | None = None,
    next_species: str | None = None,
    calculator_html: str = "",
    atom_meta: list[dict] = (),
) -> tuple[str, str, str]:
    """Return `(styles, content, scripts)` for a native-web element page inside `pages/template.html`."""
    species = card["header"]["species"]
    sp_esc = esc(species)
    nav_links = ['<a class="card-btn" href="index.html">&larr; All elements</a>']
    if prev_species:
        nav_links.append(f'<a class="card-btn" href="{esc(prev_species)}.html">&larr; {esc(prev_species)}</a>')
    if next_species:
        nav_links.append(f'<a class="card-btn" href="{esc(next_species)}.html">{esc(next_species)} &rarr;</a>')
    actions = [f'<a class="card-btn" href="{sp_esc}.card.json" download>{sp_esc} JSON</a>']
    toolbar = (
        '<div class="card-toolbar">'
        f'<div class="card-toolbar-group">{"".join(nav_links)}</div>'
        f'<div class="card-toolbar-group">{"".join(actions)}</div>'
        '</div>'
    )

    cat_list = list(catalog_species)
    meta_list = list(atom_meta)
    hero_card = _render_element_hero_card(card, meta_list, cat_list)

    secs_by_id = {s["id"]: s for s in card.get("sections") or []}
    sec_order = [sid for sid in WEB_SECTION_ORDER if sid in secs_by_id] + [
        s["id"] for s in card.get("sections") or [] if s["id"] not in WEB_SECTION_ORDER and s["id"] not in WEB_OMIT_SECTIONS
    ]
    sec_blocks: list[tuple[str, str, int, int]] = []
    for sid in sec_order:
        rendered, cnt, n_fg = render_web_section(secs_by_id[sid], card)
        if rendered:
            sec_blocks.append((sid, rendered, cnt, n_fg))

    # Renumber and linkify citations across the hero card AND all visible data sections.
    raw_frags = [hero_card] + [b[1] for b in sec_blocks]
    linked_frags, ordered_sources = _linkify_citations(raw_frags, card)
    hero_card = linked_frags[0]
    linked_secs = [
        (sid, linked_frags[i + 1], cnt, n_fg)
        for i, (sid, _, cnt, n_fg) in enumerate(sec_blocks)
    ]

    jump_items: list[str] = []
    if calculator_html:
        jump_items.append('<a class="is-primary" href="#calculator">Calculator</a>')
    for sid, _, cnt, _ in linked_secs:
        short = WEB_SHORT_TITLES.get(sid, TITLES.get(sid, sid))
        jump_items.append(f'<a href="#sec-{esc(sid)}">{esc(short)} <span class="j-cnt">{cnt}</span></a>')
    if ordered_sources:
        jump_items.append(f'<a href="#references">References <span class="j-cnt">{len(ordered_sources)}</span></a>')
    jump_nav = f'<nav class="jump-nav" aria-label="On this page">{"".join(jump_items)}</nav>' if jump_items else ""

    total_rows = sum(b[2] for b in linked_secs)
    total_fugu = sum(b[3] for b in linked_secs)
    data_area = ""
    if linked_secs:
        bench_ctrl = (
            '<label class="bench-toggle"><input type="checkbox" id="ref-bench-only">'
            '<span>fugu benchmarked only</span></label>'
            if total_fugu > 0 and total_fugu < total_rows
            else ""
        )
        data_area = (
            '<div id="measured-data">'
            '<div class="data-header">'
            '<div class="data-header-title"><h2>Experimental reference data</h2>'
            '<p>Hover any value for full precision, fugu method, or conditions. '
            'Click any citation to jump to the paper.</p></div>'
            '<div class="data-controls">'
            '<input id="ref-filter" class="ref-filter-input" type="search" '
            'placeholder="Filter state, isotope, quantity..." aria-label="Filter reference rows">'
            f'{bench_ctrl}</div></div>'
            '<p id="filter-status" class="filter-status" hidden></p>'
            f'{"".join(b[1] for b in linked_secs)}'
            '</div>'
        )

    refs_html = _render_references_section(ordered_sources, card)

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
    content = (
        f'<div class="el-page">{toolbar}{hero_card}{jump_nav}'
        f'{calculator_html}{data_area}{refs_html}{details_bar}</div>'
    )
    return WEB_CARD_STYLES, content, _web_filter_script() if linked_secs else ""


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
