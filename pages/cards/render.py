#!/usr/bin/env python3
"""Render one A4 card per species from <El>.card.json (data layer) with the level-diagram library.

Usage: python3 pages/cards/render.py <card-json-dir> <out-dir> [El ...]
Every rule here is the same for every species; nothing refers to a particular element.
"""
from __future__ import annotations

import html
import json
import math
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(HERE.parent))
from level_diagram import Level, Options, Series, Transition, render as render_levels  # noqa: E402

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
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
# Provisional until fugu reports its method per value (design, "Update pipeline", item 1).
METHOD_BY_CLASS = {
    "catalog_input": "stored catalog", "ionization_energy": "stored catalog",
    "low_lifetime": "two-electron MQDT, CI dipoles", "radiative_lifetime": "model potential",
    "rydberg_lifetime": "two-electron MQDT", "effective_lifetime": "model potential",
    "decay_rate": "two-electron MQDT", "low_decay": "two-electron MQDT, CI dipoles",
    "transition_frequency": "MQDT / model potential", "level_energy": "multichannel hyperfine MQDT",
    "level_separation": "multichannel hyperfine MQDT", "rydberg_level": "two-electron MQDT",
    "isotope_shift": "isotope-shift fit", "magic_wavelength": "four-component CI",
    "clock_polarizability": "four-component CI", "scalar_polarizability": "model potential",
    "tensor_polarizability": "model potential", "c6": "pair perturbation theory",
    "hyperfine_constant": "four-component calculation", "hyperfine_splitting": "four-component calculation",
    "lande_g_factor": "MQDT / model potential", "stark_polarizability": "multichannel hyperfine MQDT",
    "branching_ratio": "model potential", "reduced_e1": "CI dipoles", "forster_defect": "MQDT",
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
ROW_METHODS: dict[str, list[str]] = {}


def load_methods(el: str) -> None:
    """Method identifiers per row as fugu reported them, from the score snapshot."""
    ROW_METHODS.clear()
    f = GT / "ground_truth" / f"{el}.scores.json"
    if f.exists():
        for r in json.loads(f.read_text())["scores"]:
            ROW_METHODS[r["row"]] = r.get("method") or []


def method_of(fugu: dict) -> str:
    ids = fugu.get("method") or ROW_METHODS.get(fugu.get("row_id"), [])
    main = [i for i in ids if REGISTRY.get(i, {}).get("role", "method") == "method"] or ids
    return ", ".join(METHOD_NAMES.get(i, i.replace("_", " ")) for i in main)


def fugu_cell(fugu: dict | None, s_ref) -> tuple[str, str]:
    """(html, method) for the fugu column."""
    if not fugu or fugu.get("flag") == "not computed" or fugu.get("value") is None:
        return '<span class="na">not computed</span>', ""
    m = method_of(fugu)
    if fugu.get("flag") == "takes this value":
        return '<span class="na">takes this value</span>', m
    v, s = fugu["value"], fugu.get("uncertainty")
    if s:
        return f'<span class="num">{fmt_value(v, s)}</span>', m
    return f'<span class="num">{fmt_to_resolution(v, s_ref)}</span><span class="dag">†</span>', m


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
    return render_levels(lvls, trs, lim, series, Options(width=300, height=232), card["header"]["name"])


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


# ---------- sections --------------------------------------------------------------------------
def render_section(sec: dict, cap: int, card: dict) -> tuple[str, int]:
    sid = sec["id"]
    rows = sec.get("rows") or []
    groups = sec.get("groups") or []
    if sid == "isotope_shifts" and sec.get("grid"):
        return render_isotope_grid(sec, cap, card)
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
    methods = {fugu_cell(dict(r.get("fugu") or {}, row_id=r["id"]), r.get("uncertainty"))[1] for r in shown}
    methods |= {"" for _ in gshow}
    methods.discard("")
    one = len(methods) == 1 and not gshow
    head_method = f'<span class="hm">({esc(next(iter(methods)))})</span>' if one else ""
    out = [f'<section class="blk"><h2>{TITLES.get(sid, sid)}</h2><table><colgroup><col class="c-l"><col class="c-m"><col class="c-f"></colgroup>',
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
        fg = dict(r.get("fugu") or {}, row_id=r["id"])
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


def render_isotope_grid(sec, cap, card) -> tuple[str, int]:
    grid = sec["grid"]
    rows = {r["id"]: r for r in sec.get("rows") or []}
    lines_shown = grid["lines"][:cap]
    used = [i for i in range(len(grid["isotopes"])) if any(any(c in rows for c in ln["cells"][i]) for ln in lines_shown)]
    cols_ = used[:3]
    isos = [grid["isotopes"][i] for i in cols_]
    out = [f'<section class="blk iso-b"><h2>{TITLES["isotope_shifts"]}</h2><table>',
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
            fhtml, m = fugu_cell(dict(r.get("fugu") or {}, row_id=r["id"]), r.get("uncertainty"))
            cells.append(f'<td class="iso"><span class="num">{fmt_value(r["value"], r.get("uncertainty"))}</span>'
                         f'<sup class="ref">{r["source_number"]}</sup><span class="fv">{fhtml}</span></td>')
        lab = typeset_label(line["display_label"]) + (f' <span class="u">{unit(lu)}</span>' if u0 in FREQ else "")
        out.append(f"<tr><th scope='row'>{lab}</th>{''.join(cells)}</tr>")
        n += 1
    out.append(f'<tr class="more"><td colspan="{len(isos)+1}">Upper line measured, lower line fugu (isotope-shift fit).'
               + (f" {len(grid['lines']) - n} more lines in the database." if len(grid["lines"]) > n else "") + "</td></tr>")
    out.append("</table></section>")
    return "".join(out), n + 2


# ---------- page ------------------------------------------------------------------------------
def isotopes_html(h) -> str:
    rows = []
    for i in h.get("isotopes") or []:
        ab = (i.get("abundance_percent") or {}).get("value")
        sp = (i.get("spin") or {}).get("value") or ""
        rows.append(f"<tr><th scope='row'><sup>{i['A']}</sup>{esc(h['symbol'])}</th><td>{'' if ab is None else f'{ab:.2f} %'}</td><td>{esc(str(sp))}</td></tr>")
    if not rows:
        return ""
    return "<table class='iso-t'><tr><th></th><th>abundance</th><th>I</th></tr>" + "".join(rows) + "</table>"


def page(card: dict, caps: dict) -> str:
    h = card["header"]
    sym = h["symbol"] + ("<sup>+</sup>" * h.get("charge", 0) if h.get("charge") else "")
    name = h["name"] + (" ion" if h.get("charge") else "")
    gs = h.get("ground_state") or {}
    weight = h.get("standard_atomic_weight")
    desc = (f"Ground state {state_html(gs)}. " if gs else "") + \
           f"{h.get('value_count', 0)} measured values from {h.get('paper_count', 0)} papers."
    diag = diagram_svg(card)
    secs = {s["id"]: s for s in card["sections"]}
    html_secs = {}
    for sid, s in secs.items():
        html_secs[sid], _ = render_section(s, caps[sid], card)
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
    body = "".join(html_secs[k] for k in TITLES if k in html_secs)
    css = (HERE / "cards.css").read_text()  # pages/cards/cards.css
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>{esc(name)} data card</title>
<style>{css}</style></head><body><article class="card">
<header class="top">
  <div class="tile"><span class="z">{h['Z']}</span><span class="sym">{sym}</span><span class="w">{'' if not weight else f'{weight:.3f}'}</span></div>
  <div class="title"><h1>{esc(name)}</h1><p>{desc}</p></div>
  {isotopes_html(h)}
</header>
{hero}
<div class="flow">{body}</div>
<footer>
  <p class="legend"><b>Reading a row.</b> Measured values carry their uncertainty in the last digits and the number of their source; "+k" counts other measurements of the same quantity.
  fugu values carry fugu's own uncertainty where fugu gives one, and the method that produced them; † marks a value without an uncertainty.
  "Takes this value" means fugu uses the measurement as an input.</p>
  <ol class="src">{sources}</ol>
  <p class="meta">{len(order)} of {n_all} papers cited on this card; the rest are in the database. Database freeze {esc(str(card.get('freeze_id')))}. fugu methods as fugu reports them for each value.</p>
</footer></article></body></html>"""


def pages_of(html_text: str) -> int:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "c.html"
        p.write_text(html_text)
        pdf = Path(td) / "c.pdf"
        for attempt in range(3):  # headless Chrome occasionally hangs; retry
            try:
                subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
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
        load_methods(el)
        text, caps = build(card)
        (out / f"{el}.html").write_text(text)
        print(el, caps)
