"""Precision comparison rows: fugu vs ARC vs PairInteraction, scored against experiment."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

REF_TYPES = ("experiment", "theory", "exact")
DEV_UNITS = ("ppm", "%", "abs")
CIRCULAR_MARKERS = ("ARC", "PAIRINT")


@dataclass(frozen=True)
class FuguSpec:
    args: list[str]
    json_path: str
    scale: float = 1.0
    abs: bool = False


@dataclass(frozen=True)
class HoldoutSpec:
    species: str
    series: str
    n_split: int
    level_ids: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Row:
    id: str
    group: str
    quantity: str
    ref_value: float | None
    ref_unc: float | None
    unit: str
    ref_type: Literal["experiment", "theory", "exact"]
    citation: str
    conditions: dict
    dev_unit: Literal["ppm", "%", "abs"]
    fugu: FuguSpec
    holdout: HoldoutSpec | None = None
    note: str = ""


_REQUIRED = ("id", "group", "quantity", "unit", "ref_type", "citation", "dev_unit", "fugu")


def _parse_row(raw: dict) -> Row:
    rid = raw.get("id", "<missing id>")
    for key in _REQUIRED:
        if key not in raw:
            raise ValueError(f"row {rid}: missing field '{key}'")
    if raw["ref_type"] not in REF_TYPES:
        raise ValueError(f"row {rid}: unknown ref_type '{raw['ref_type']}'")
    if raw["dev_unit"] not in DEV_UNITS:
        raise ValueError(f"row {rid}: unknown dev_unit '{raw['dev_unit']}'")
    cite = raw["citation"].upper().replace(" ", "")
    if any(m in cite for m in CIRCULAR_MARKERS):
        raise ValueError(f"row {rid}: citation '{raw['citation']}' is ARC/PairInteraction-derived (circular)")
    f = raw["fugu"]
    if "args" not in f or "json_path" not in f:
        raise ValueError(f"row {rid}: fugu needs 'args' and 'json_path'")
    holdout = None
    if raw.get("holdout") is not None:
        h = raw["holdout"]
        holdout = HoldoutSpec(h["species"], h["series"], int(h["n_split"]), list(h.get("level_ids", [])))
        if raw.get("ref_value") is not None:
            raise ValueError(f"row {rid}: holdout rows take no scalar ref_value")
    elif raw.get("ref_value") is None:
        raise ValueError(f"row {rid}: missing ref_value")
    return Row(
        id=rid,
        group=raw["group"],
        quantity=raw["quantity"],
        ref_value=raw.get("ref_value"),
        ref_unc=raw.get("ref_unc"),
        unit=raw["unit"],
        ref_type=raw["ref_type"],
        citation=raw["citation"],
        conditions=dict(raw.get("conditions", {})),
        dev_unit=raw["dev_unit"],
        fugu=FuguSpec(list(f["args"]), f["json_path"], float(f.get("scale", 1.0)), bool(f.get("abs", False))),
        holdout=holdout,
        note=raw.get("note", ""),
    )


def load_rows(path: Path) -> list[Row]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    rows: list[Row] = []
    seen: set[str] = set()
    for raw in data["rows"]:
        row = _parse_row(raw)
        if row.id in seen:
            raise ValueError(f"row {row.id}: duplicate id")
        seen.add(row.id)
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# fugu values, scoring, and rendering
# ---------------------------------------------------------------------------

import html as _html  # noqa: E402
import subprocess  # noqa: E402

TOOLS = (("fugu", "fugu"), ("arc", "ARC"), ("pairinteraction", "PairInteraction"))


@dataclass(frozen=True)
class Score:
    dev: float
    label: str
    n: int | None = None


ROOT = Path(__file__).resolve().parent.parent


def holdout_reference(row: Row) -> dict[str, float]:
    """Measured held-out levels (n > n_split) from the catalog's anchors: the
    single source of truth used to score every tool."""
    h = row.holdout
    cd = json.loads((ROOT / "atoms" / f"{h.species}.json").read_text(encoding="utf-8"))["mqdt"]["coupled_d2"]
    ref = {}
    for term, key in (("1D2", "anchors_1d2"), ("3D2", "anchors_3d2")):
        for n, e in cd[key]:
            lid = f"{int(round(n))}_{term}"
            if int(round(n)) > h.n_split and (not h.level_ids or lid in h.level_ids):
                ref[lid] = float(e)
    return ref


def precision_warnings(rows, fugu_cells, snapshot) -> list[str]:
    out = []
    ids = {r.id for r in rows}
    if snapshot is not None:
        snap_rows = snapshot.get("rows", {})
        out += [f"row {r.id}: not in snapshot (baselines show n/a)" for r in rows if r.id not in snap_rows]
        out += [f"snapshot row {sid}: stale (no such row in precision_rows.json)" for sid in snap_rows if sid not in ids]
    for rid, cell in (fugu_cells or {}).items():
        reason = (cell or {}).get("reason") or ""
        if reason.startswith("fugu"):
            out.append(f"row {rid}: {reason}")
    return out


def _extract(obj, path: str):
    for seg in path.split("."):
        obj = obj[int(seg)] if isinstance(obj, list) else obj[seg]
    return obj


def fugu_value(row: Row, fugu_bin: Path) -> dict:
    """Run `fugu --json <args>` and return a Cell for this row."""
    try:
        out = subprocess.run(
            [str(fugu_bin), "--json", *row.fugu.args],
            check=True, capture_output=True, text=True, timeout=1800,
        ).stdout
        data = json.loads(out)
        if row.holdout is not None:
            wanted = set(row.holdout.level_ids)
            held = [h for h in data.get("holdout", []) if not wanted or h["id"] in wanted]
            levels = {h["id"]: h["pred_cm"] for h in held if h.get("pred_cm") is not None}
            if not levels:
                return {"value": None,
                        "reason": f"fugu predicted 0 held-out levels (fit status: {data.get('status', '?')})"}
            return {"value": None, "levels": levels}
        v = float(_extract(data, row.fugu.json_path)) * row.fugu.scale
        return {"value": abs(v) if row.fugu.abs else v}
    except Exception as exc:  # a broken row must not break the site
        return {"value": None, "reason": f"fugu failed: {exc}"[:200]}


def _fmt_sig(x: float, digits: int = 3) -> str:
    return f"{x:+.{digits}g}" if abs(x) >= 1e-3 else f"{x:+.2e}"


def score(row: Row, cell: dict | None, exp_levels: dict | None) -> Score | None:
    if not cell:
        return None
    if row.holdout is not None:
        levels = cell.get("levels") or {}
        common = [k for k in levels if exp_levels and k in exp_levels]
        if not common:
            return None
        rms = (sum((levels[k] - exp_levels[k]) ** 2 for k in common) / len(common)) ** 0.5
        k, total = len(common), len(exp_levels)
        count = f"n={k}" if k == total else f"{k} of {total} levels"
        return Score(rms, f"RMS {rms:.3g} {row.unit} ({count})", k)
    v = cell.get("value")
    if v is None or row.ref_value is None:
        return None
    if row.dev_unit == "abs":
        dev = v - row.ref_value
        return Score(dev, f"{_fmt_sig(dev)} {row.unit}")
    rel = (v - row.ref_value) / abs(row.ref_value)
    if row.dev_unit == "ppm":
        dev = rel * 1e6
        if abs(dev) >= 1000.0:
            return Score(dev, f"{dev:+.0f} ppm ({rel * 100:+.2f} %)")
        return Score(dev, f"{dev:+.2f} ppm" if abs(dev) >= 0.1 else f"{dev:+.2g} ppm")
    dev = rel * 100
    return Score(dev, f"{dev:+.2f} %" if abs(dev) >= 0.1 else f"{dev:+.2g} %")


def _fmt_value(v: float) -> str:
    a = abs(v)
    if a >= 100:
        return f"{v:.4f}".rstrip("0").rstrip(".") if a < 1e4 else f"{v:.6g}"
    return f"{v:.5g}"


def _fmt_ratio(ratio: float) -> str:
    return f"{ratio:.0f}" if ratio >= 10.0 else f"{ratio:.1f}"


def _is_fair_calc(cell: dict | None) -> bool:
    return (
        bool(cell)
        and not cell.get("lookup")
        and not cell.get("overlap_unverified")
        and not cell.get("in_sample")
    )


def _short_na_tag(reason: str) -> str | None:
    r = reason.lower()
    if "no hyperfine" in r:
        return "no hyperfine"
    if "ground-state polarizability" in r or "ground state polarizability" in r:
        return "no ground α₀"
    if "alkali atoms only" in r:
        return "alkali only"
    if "clock magic" in r:
        return "no clock API"
    if "m-resolved" in r:
        return "no m-resolved C₃"
    if "förster-resonance field" in r or "forster-resonance field" in r:
        return "no Förster field API"
    if "förster" in r or "forster" in r:
        return "no Förster API"
    return None


def _within_unc(row: Row, cell: dict | None) -> bool:
    return (row.holdout is None and row.ref_unc is not None and cell is not None
            and cell.get("value") is not None and abs(cell["value"] - row.ref_value) <= row.ref_unc)


def _cell_html(
    tool: str,
    row: Row,
    cell: dict | None,
    sc: Score | None,
    best: bool,
    missing: str,
    *,
    exclusive: bool = False,
    win_ratio: float | None = None,
) -> str:
    if best:
        cls = "tool is-best"
    elif exclusive:
        cls = "tool is-exclusive"
    else:
        cls = "tool"
    if sc is not None and _within_unc(row, cell):
        sc = Score(sc.dev, f"{sc.label} · within 1σ", sc.n)
    if cell is None:
        return f'<td class="tool na" title="{_html.escape(missing)}">n/a</td>'
    if sc is None:
        reason = cell.get("reason") or "not computed"
        short = _short_na_tag(reason)
        short_html = f'<span class="na-reason">{_html.escape(short)}</span>' if short else ""
        return f'<td class="tool na" title="{_html.escape(reason)}">n/a{short_html}</td>'
    pills = []
    if cell.get("lookup"):
        pills.append('<span class="tool-pill is-lookup">table lookup</span>')
    elif cell.get("overlap_unverified"):
        pills.append('<span class="tool-pill is-insample">overlap unverified</span>')
    elif cell.get("in_sample"):
        pills.append('<span class="tool-pill is-insample">in-sample fit</span>')
    elif exclusive:
        label = "out-of-sample" if row.holdout is not None else "fugu only"
        pills.append(f'<span class="tool-pill is-exclusive">{label}</span>')
    elif best and win_ratio is not None and win_ratio >= 1.5:
        pills.append(f'<span class="tool-pill is-win">{_fmt_ratio(win_ratio)}× closer</span>')
    pill_html = "".join(pills)
    note = cell.get("reason")
    note_html = f'<span class="tool-note">{_html.escape(note)}</span>' if note else ""
    if row.holdout is not None:
        return f'<td class="{cls}"><span class="dev">{_html.escape(sc.label)}</span>{pill_html}{note_html}</td>'
    return (
        f'<td class="{cls}"><span class="val">{_html.escape(_fmt_value(cell["value"]))}</span>'
        f'<span class="dev">{_html.escape(sc.label)}</span>{pill_html}{note_html}</td>'
    )


def _render_kpi_strip(
    n_rows: int,
    *,
    fugu_built: bool,
    fugu_ok: int,
    arc_fair: int,
    pi_fair: int,
    fugu_wins: int,
    h2h_decided: int,
    fugu_excl: int,
    fugu_1s: int,
    top_wins: list[tuple[float, str]],
    gt: dict | None,
) -> str:
    e = _html.escape
    cards = []
    if fugu_built:
        cards.append(
            f'<div class="kpi-card"><span class="kpi-label">Fixed-row coverage</span>'
            f'<span class="kpi-val">{fugu_ok} / {n_rows}</span>'
            f'<span class="kpi-sub">ARC {arc_fair}/{n_rows} · PairInteraction {pi_fair}/{n_rows} fair</span></div>'
        )
        cards.append(
            f'<div class="kpi-card"><span class="kpi-label">Fair comparisons</span>'
            f'<span class="kpi-val">{fugu_wins} / {h2h_decided} wins</span>'
            f'<span class="kpi-sub">+ {fugu_excl} exclusive · {fugu_1s} inside 1σ</span></div>'
        )
        if top_wins:
            best_ratio = top_wins[0][0]
            names = " · ".join(name for _, name in top_wins[:2])
            cards.append(
                f'<div class="kpi-card"><span class="kpi-label">Peak accuracy gain</span>'
                f'<span class="kpi-val">up to {_fmt_ratio(best_ratio)}×</span>'
                f'<span class="kpi-sub">closer on {e(names)}</span></div>'
            )
    else:
        cards.append(
            f'<div class="kpi-card"><span class="kpi-label">Fixed benchmark</span>'
            f'<span class="kpi-val">{n_rows} rows</span>'
            f'<span class="kpi-sub">ARC {arc_fair}/{n_rows} · PairInteraction {pi_fair}/{n_rows} fair</span></div>'
        )
        cards.append(
            '<div class="kpi-card"><span class="kpi-label">Preview mode</span>'
            '<span class="kpi-val">Baseline snapshot</span>'
            '<span class="kpi-sub">Run with fugu binary to populate live scores</span></div>'
        )
    if gt:
        cards.append(
            f'<div class="kpi-card"><span class="kpi-label">Ground-truth checks</span>'
            f'<span class="kpi-val">{gt["passed"]:,} / {gt["total"]:,}</span>'
            f'<span class="kpi-sub">within 3σ · {gt["n_elements"]} species · {gt["n_groups"]} groups</span></div>'
        )
    return f'<div class="precision-kpis">{"".join(cards)}</div>'


def _render_capability_matrix() -> str:
    rows = [
        ("Alkaline-earth &amp; Yb optical clocks (magic λ, CI+RPA)", "✓", "—", "—"),
        ("Hyperfine (<i>F</i>-resolved) dynamic tune-out wavelengths", "✓", "—", "—"),
        ("Trapped ions (Be<sup>+</sup>, Mg<sup>+</sup>, Ca<sup>+</sup>, Sr<sup>+</sup>, Ba<sup>+</sup>, Yb<sup>+</sup>)", "✓", "—", "—"),
        ("First-principles relativistic solver (zero catalog)", "✓", "—", "—"),
        ("Single static binary + browser WebAssembly calculator", "✓", "Python", "Python + DB"),
    ]
    trs = []
    for label, f_val, a_val, p_val in rows:
        def td(v: str, is_fugu: bool = False) -> str:
            if v == "✓":
                cls = "cap-yes is-fugu" if is_fugu else "cap-yes"
                return f'<td class="{cls}" aria-label="supported">✓</td>'
            if v == "—":
                return '<td class="cap-no" aria-label="not supported">—</td>'
            return f'<td class="cap-alt">{v}</td>'
        trs.append(f"<tr><th scope=\"row\">{label}</th>{td(f_val, True)}{td(a_val)}{td(p_val)}</tr>")
    return (
        '<div class="cap-matrix-wrap">'
        '<table class="cap-matrix">'
        '<thead><tr><th scope="col">Capability</th><th scope="col">fugu</th><th scope="col">ARC</th><th scope="col">PairInteraction</th></tr></thead>'
        f'<tbody>{"".join(trs)}</tbody>'
        '</table></div>'
    )


def _render_coverage_card(gt: dict) -> str:
    qty = gt.get("quantities") or {}
    bullets = [
        f'<li><b>{gt["passed"]:,} / {gt["total"]:,}</b> measured checks within 3σ across <b>{gt["n_elements"]} atoms and ions</b> and <b>{gt["n_groups"]} property groups</b>.</li>'
    ]
    highlights = []
    for key, label in (("lifetime", "lifetimes"), ("stark_polarizability", "Stark polarizabilities"), ("g_factor", "g-factors")):
        if key in qty and qty[key][1] > 0:
            p, t = qty[key]
            highlights.append(f"<b>{p}/{t}</b> {label}")
    if highlights:
        bullets.append(f'<li>Includes {", ".join(highlights)}.</li>')
    if gt.get("ab_initio_rows"):
        med = gt.get("ab_initio_median_rel_pct")
        med_str = f" (median error {med:.1f}%)" if med is not None else ""
        bullets.append(
            f'<li>Separate pure first-principles benchmark: <b>{gt["ab_initio_pass"]}/{gt["ab_initio_rows"]}</b> within 3σ across {gt["ab_initio_elements"]} species{med_str} with zero catalog inputs.</li>'
        )
    return (
        '<div class="coverage-card">'
        '<a class="coverage-img" href="https://github.com/GiggleLiu/fugu/blob/main/benchmarks/ground_truth/SUMMARY.md">'
        f'<img src="benchmarks.svg" alt="Experimental agreement across {gt["n_elements"]} atoms and ions and {gt["n_groups"]} property groups" loading="lazy">'
        '</a>'
        '<div class="coverage-body">'
        '<h3>Broad experimental validation</h3>'
        f'<ul>{"".join(bullets)}</ul>'
        '<div class="coverage-links">'
        '<a href="cards/">Browse element cards &rarr;</a>'
        '<a href="https://github.com/GiggleLiu/fugu/blob/main/benchmarks/ground_truth/SUMMARY.md">Full scorecard ↗</a>'
        '<a href="https://github.com/GiggleLiu/fugu/blob/main/benchmarks/ground_truth/ab_initio/SUMMARY.md">First-principles summary ↗</a>'
        '</div></div></div>'
    )


def render_precision_table(
    rows,
    fugu_cells,
    snapshot,
    *,
    fugu_version: str,
    commit: str,
    ground_truth_stats: dict | None = None,
) -> str:
    e = _html.escape
    snap_rows = (snapshot or {}).get("rows", {})
    groups: dict[str, list[Row]] = {}
    for r in rows:
        groups.setdefault(r.group, []).append(r)

    fugu_ok = 0
    arc_fair = 0
    pi_fair = 0
    fugu_wins = 0
    h2h_decided = 0
    fugu_excl = 0
    fugu_1s = 0
    top_wins: list[tuple[float, str]] = []

    body = []
    for group, grows in groups.items():
        grows = sorted(grows, key=lambda r: r.ref_type == "theory")
        body.append(f'<tr class="group"><th colspan="5" scope="rowgroup">{e(group)}</th></tr>')
        for r in grows:
            fcell = None if fugu_cells is None else fugu_cells.get(r.id)
            exp_levels = holdout_reference(r) if r.holdout is not None else None
            cells = {"fugu": fcell}
            for tool in ("arc", "pairinteraction"):
                cells[tool] = None if snapshot is None else snap_rows.get(r.id, {}).get(tool)
            scores = {t: score(r, cells[t], exp_levels) for t in cells}
            # table lookups and in-sample fits are not fair out-of-sample computations: never "best"
            scored = {t: s for t, s in scores.items() if s is not None and _is_fair_calc(cells[t])}
            if "fugu" in scored:
                fugu_ok += 1
            if "arc" in scored:
                arc_fair += 1
            if "pairinteraction" in scored:
                pi_fair += 1
            if _within_unc(r, fcell) and "fugu" in scored:
                fugu_1s += 1
            all_within = bool(scored) and all(_within_unc(r, cells[t]) for t in scored)
            best_dev = min((abs(s.dev) for s in scored.values()), default=None)
            best = set() if all_within else {
                t for t, s in scored.items() if len(scored) >= 2 and abs(s.dev) == best_dev}
            is_fugu_exclusive = snapshot is not None and list(scored) == ["fugu"]
            if is_fugu_exclusive:
                fugu_excl += 1
            win_ratios: dict[str, float] = {}
            if "fugu" in scored and len(scored) >= 2 and not all_within:
                h2h_decided += 1
            if len(scored) >= 2 and len(best) == 1 and not all_within and best_dev is not None:
                winner = next(iter(best))
                others = [abs(s.dev) for t, s in scored.items() if t != winner]
                if others and best_dev > 0.0:
                    win_ratios[winner] = min(others) / best_dev
                if winner == "fugu":
                    fugu_wins += 1
                    if winner in win_ratios and win_ratios[winner] >= 1.5:
                        top_wins.append((win_ratios[winner], r.quantity))
            if r.holdout is not None:
                ref_html = f'<span class="val">held-out levels n &gt; {r.holdout.n_split}</span>'
            else:
                unc = f" ± {r.ref_unc:g}" if r.ref_unc is not None else ""
                ref_html = f'<span class="val">{e(_fmt_value(r.ref_value))}{e(unc)} {e(r.unit)}</span>'
            badge = '<span class="ref-theory">vs. theory</span>' if r.ref_type == "theory" else ""
            ref_html += f'<span class="cite">{e(r.citation)}</span>{badge}'
            tds = []
            for tool, _label in TOOLS:
                if tool == "fugu" and fugu_cells is None:
                    tds.append('<td class="tool na" title="fugu binary not available in this build">not built</td>')
                    continue
                missing = "no baseline snapshot" if snapshot is None else "not in snapshot"
                tds.append(_cell_html(
                    tool,
                    r,
                    cells[tool],
                    scores[tool],
                    tool in best,
                    missing,
                    exclusive=(tool == "fugu" and is_fugu_exclusive),
                    win_ratio=win_ratios.get(tool),
                ))
            note = f'<span class="note">{e(r.note)}</span>' if r.note else ""
            body.append(
                f'<tr><th scope="row">{e(r.quantity)}{note}</th><td class="ref">{ref_html}</td>{"".join(tds)}</tr>'
            )
    top_wins.sort(key=lambda item: item[0], reverse=True)
    kpi_html = _render_kpi_strip(
        len(rows),
        fugu_built=fugu_cells is not None,
        fugu_ok=fugu_ok,
        arc_fair=arc_fair,
        pi_fair=pi_fair,
        fugu_wins=fugu_wins,
        h2h_decided=h2h_decided,
        fugu_excl=fugu_excl,
        fugu_1s=fugu_1s,
        top_wins=top_wins,
        gt=ground_truth_stats,
    )
    cap_html = _render_capability_matrix()
    cov_html = (
        _render_coverage_card(ground_truth_stats)
        if ground_truth_stats and ground_truth_stats.get("has_mosaic")
        else ""
    )
    tools = (snapshot or {}).get("tools", {})
    arc_v = tools.get("arc", {}).get("version", "?")
    pi_v = tools.get("pairinteraction", {}).get("version", "?")
    run_date = (snapshot or {}).get("run_date", "never")
    protocol = (snapshot or {}).get("protocol", {})
    proto_items = "".join(f"<li><b>{e(str(k))}</b>: {e(str(v))}</li>" for k, v in protocol.items())
    basis_items = "".join(
        f"<li>{e(rid)} · {e(tool)}: {e(str(c['basis']))}</li>"
        for rid, tc in snap_rows.items() for tool, c in tc.items()
        if isinstance(c, dict) and c.get("basis")
    )
    head = "".join(f'<th scope="col">{e(label)}</th>' for _t, label in TOOLS)
    return f"""<section aria-labelledby="precision-heading">
      <div class="section-head">
        <h2 id="precision-heading">How precise?</h2>
      </div>
      <p class="precision-intro">Every row is fixed in advance and kept whatever the outcome. Each cell shows the computed value and its signed deviation from the reference; the closest fair calculation (excluding table lookups and in-sample fits) is highlighted.</p>
      {kpi_html}
      <div class="precision-scroll">
        <table class="precision">
          <thead><tr><th scope="col">Quantity</th><th scope="col">Reference</th>{head}</tr></thead>
          <tbody>
            {"".join(body)}
          </tbody>
        </table>
      </div>
      {cap_html}
      <p class="precision-foot">ARC {e(arc_v)} / PairInteraction {e(pi_v)}, run {e(run_date)} by <code>tools/compare_baselines.py</code> · fugu {e(fugu_version)}@{e(commit)} · rows: <code>benchmarks/precision_rows.json</code></p>
      <details class="precision-how"><summary>How we ran the baselines</summary>
        <ul>{proto_items}</ul>
        <ul class="basis">{basis_items}</ul>
      </details>
      {cov_html}
    </section>"""
