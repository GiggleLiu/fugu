#!/usr/bin/env python3
"""Assemble the GitHub Pages release site into _site/."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import html
import json
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAGES_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from pages.card_data import write_cards  # noqa: E402
from pages.cards.render import _pick_primary_isotope, state_html, web_fragment  # noqa: E402
from pages.catalog_csv import unpack_frozen_catalog  # noqa: E402
from pages.precision import fugu_value, load_rows, precision_warnings, render_precision_table  # noqa: E402

DEFAULT_BASE_URL = "https://giggleliu.github.io/fugu"
OBSOLETE_METHODS = frozenset({"dcb_hyperfine"})


def load_valid_method_ids(method_rs: Path = ROOT / "crates" / "fugu-core" / "src" / "method.rs") -> set[str]:
    """Parse canonical `Method` snake_case identifiers from `crates/fugu-core/src/method.rs`."""
    text = method_rs.read_text(encoding="utf-8")
    ids = set(re.findall(r'=>\s*\(\s*"([a-z0-9_]+)"\s*,', text))
    if not ids:
        raise ValueError(f"could not parse Method enum variants from {method_rs}")
    return ids


def check_ground_truth_method_freshness(
    scores_dir: Path = ROOT / "benchmarks" / "ground_truth",
    method_rs: Path = ROOT / "crates" / "fugu-core" / "src" / "method.rs",
) -> list[str]:
    """Verify every `*.scores.json` numeric calculation has non-empty live `Method` tags."""
    valid = load_valid_method_ids(method_rs)
    errors: list[str] = []
    for path in sorted(scores_dir.glob("*.scores.json")):
        doc = json.loads(path.read_text(encoding="utf-8"))
        for entry in doc.get("scores", []):
            row_id = entry.get("id", "<unknown>")
            methods = entry.get("method")
            calc = entry.get("calc")
            has_numeric_calc = isinstance(calc, (int, float)) and not isinstance(calc, bool)
            if has_numeric_calc and (not isinstance(methods, list) or not methods):
                errors.append(f"{path.name}: {row_id} has numeric calc without method attribution")
                continue
            if methods is not None and not isinstance(methods, list):
                errors.append(f"{path.name}: {row_id} has non-list method field")
                continue
            for tag in methods or []:
                if tag in OBSOLETE_METHODS:
                    errors.append(
                        f"{path.name}: {row_id} references obsolete method {tag!r}"
                    )
                elif tag not in valid:
                    errors.append(
                        f"{path.name}: {row_id} references unknown method {tag!r}"
                    )
    return errors

TARGETS = [
    ("macos", "aarch64-apple-darwin", "tar.gz", "Apple Silicon (arm64)"),
    ("macos", "x86_64-apple-darwin", "tar.gz", "Intel (x86_64)"),
    ("linux", "x86_64-unknown-linux-musl", "tar.gz", "Linux x86_64 (static musl)"),
    ("windows", "x86_64-pc-windows-msvc", "zip", "Windows x86_64"),
]

DOCS = [
    (
        "fugu-manual.pdf",
        "Reference",
        "Command-line manual",
        "Every command, flag, unit and JSON output, the Rust library API, and the live conformance scorecard.",
    ),
    (
        "fugu-tutorial.pdf",
        "Tutorial",
        "fugu by example",
        "Worked lab workflows: optical tweezers and magic wavelengths, Rydberg blockade gates, alkaline-earth and Yb Rydberg series, and trapped-ion qubits.",
    ),
    (
        "fugu-note.pdf",
        "Physics note",
        "Algorithms and validation",
        "How fugu computes each quantity, the methods behind it, and how every result is validated against experiment.",
    ),
]

DL_ICON = (
    '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" '
    'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M8 2.5v8M4.75 7.75L8 11l3.25-3.25M3 13.5h10"/></svg>'
)

OPEN_ICON = (
    '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" '
    'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M5.5 3.5h7v7M12.5 3.5L3.5 12.5"/></svg>'
)


TASK_CARDS = [
    ("Optical trap: tune-out wavelength", ["tuneout", "87Rb", "--state", "5S1/2_F2"]),
    ("Blockade: Rydberg pair C\u2086", ["pair", "87Rb", "70S1/2"]),
    ("Rydberg lifetime at 300 K", ["lifetime", "87Rb", "70S1/2"]),
    ("Clock magic wavelength", ["tuneout", "88Sr"]),
]

TASK_OUTPUT_LINES = 12


COPY_ICON = (
    '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" '
    'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<rect x="5.5" y="5.5" width="8" height="8" rx="1.5"/>'
    '<path d="M10.5 5.5V3.75A1.25 1.25 0 0 0 9.25 2.5h-5.5A1.25 1.25 0 0 0 2.5 3.75v5.5a1.25 1.25 0 0 0 1.25 1.25H5.5"/></svg>'
)


def compute_ground_truth_stats(
    scores_dir: Path,
    ab_initio_dir: Path | None = None,
) -> dict | None:
    """Aggregate live experimental scorecard stats for the homepage summary."""
    paths = sorted(scores_dir.glob("*.scores.json"))
    if not paths:
        return None
    passed = 0
    total = 0
    quantities: dict[str, list[int]] = {}
    groups_seen: set[str] = set()
    for path in paths:
        doc = json.loads(path.read_text(encoding="utf-8"))
        for entry in doc.get("scores", []):
            if not entry.get("judge"):
                continue
            total += 1
            is_pass = entry.get("status") == "pass"
            if is_pass:
                passed += 1
            q = entry.get("quantity")
            if isinstance(q, str) and q:
                groups_seen.add(q)
                slot = quantities.setdefault(q, [0, 0])
                slot[1] += 1
                if is_pass:
                    slot[0] += 1
    tools_dir = str(ROOT / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    from benchmark_mosaic import COLUMNS as MOSAIC_COLUMNS

    col_map = {q: col for col, qs in MOSAIC_COLUMNS.items() for q in qs.split()}
    n_groups = len({col_map[q] for q in groups_seen if q in col_map}) or len(groups_seen)
    out: dict = {
        "passed": passed,
        "total": total,
        "n_elements": len(paths),
        "n_groups": n_groups,
        "quantities": {k: (v[0], v[1]) for k, v in quantities.items()},
    }
    if ab_initio_dir is not None and ab_initio_dir.is_dir():
        ai_paths = sorted(ab_initio_dir.glob("*.scores.json"))
        if ai_paths:
            ai_rows = 0
            ai_pass = 0
            rel_errs: list[float] = []
            for path in ai_paths:
                doc = json.loads(path.read_text(encoding="utf-8"))
                for entry in doc.get("scores", []):
                    if not entry.get("judge"):
                        continue
                    ai_rows += 1
                    if entry.get("status") == "pass":
                        ai_pass += 1
                    ref = entry.get("reference")
                    calc = entry.get("calc")
                    if (
                        isinstance(ref, (int, float))
                        and not isinstance(ref, bool)
                        and isinstance(calc, (int, float))
                        and not isinstance(calc, bool)
                        and ref != 0
                    ):
                        rel_errs.append(abs(calc - ref) / abs(ref) * 100.0)
            out["ab_initio_rows"] = ai_rows
            out["ab_initio_pass"] = ai_pass
            out["ab_initio_elements"] = len(ai_paths)
            out["ab_initio_median_rel_pct"] = (
                statistics.median(rel_errs) if rel_errs else None
            )
    return out


def render_task_cards(fugu_bin: Path | None) -> str:
    cards = []
    for idx, (title, args) in enumerate(TASK_CARDS):
        cmd = "fugu " + " ".join(args)
        out_html = '<p class="task-empty">Output captured at release build.</p>'
        if fugu_bin is not None:
            try:
                out = subprocess.run(
                    [str(fugu_bin), *args], cwd=ROOT, check=True, capture_output=True, text=True, timeout=900
                ).stdout
                lines = [ln.rstrip() for ln in out.splitlines() if ln.strip()][:TASK_OUTPUT_LINES]
                out_html = f'<pre class="task-out">{html.escape(chr(10).join(lines))}</pre>'
            except Exception as exc:  # keep the site buildable
                print(f"warning: task card '{cmd}' failed: {exc}", file=sys.stderr)
        cmd_id = f"task-cmd-{idx}"
        cards.append(
            f'<article class="task-card"><h3>{html.escape(title)}</h3>'
            f'<div class="terminal"><span class="prompt" aria-hidden="true">$</span>'
            f'<pre id="{cmd_id}">{html.escape(cmd)}</pre>'
            f'<button class="copy-btn" type="button" data-copy="{cmd_id}" aria-label="Copy {html.escape(title)} command">'
            f'{COPY_ICON}<span>Copy</span></button></div>'
            f'{out_html}</article>'
        )
    return (
        '<section aria-labelledby="tasks-heading">\n'
        '      <div class="section-head"><h2 id="tasks-heading">What you can compute</h2></div>\n'
        f'      <div class="task-grid">{"".join(cards)}</div>\n'
        "    </section>"
    )


def load_snapshot(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        print(f"warning: baseline snapshot {path} not found; ARC/PairInteraction columns show n/a", file=sys.stderr)
    except json.JSONDecodeError as exc:
        print(f"warning: baseline snapshot {path} unreadable ({exc}); columns show n/a", file=sys.stderr)
    return None


def read_version() -> str:
    cargo = (ROOT / "Cargo.toml").read_text(encoding="utf-8")
    m = re.search(r'(?m)^version\s*=\s*"([^"]+)"', cargo)
    if not m:
        raise RuntimeError("could not find workspace version in Cargo.toml")
    return m.group(1)


def read_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return out.strip()
    except Exception:
        return "unknown"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pdf_pages(path: Path) -> int | None:
    data = path.read_bytes()
    counts = [int(m.group(1)) for m in re.finditer(rb"/Type\s*/Pages\b[^>]*?/Count\s+(\d+)", data, re.S)]
    if counts:
        return max(counts)
    counts = [int(m.group(1)) for m in re.finditer(rb"/Count\s+(\d+)\b[^>]*?/Type\s*/Pages\b", data, re.S)]
    if counts:
        return max(counts)
    return None


def fmt_size(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.0f} KB"
    return f"{num_bytes / (1024 * 1024):.1f} MB"


def render_download_items(items: list[dict]) -> str:
    rows = []
    for item in items:
        label = html.escape(item["label"])
        fname = html.escape(item["filename"])
        if item["present"]:
            size = html.escape(fmt_size(item["bytes"]))
            rows.append(
                f'<a class="archive-row" href="releases/{fname}" download>\n'
                f'                <span class="archive-left">\n'
                f'                  <span class="archive-name">{label}</span>\n'
                f'                  <span class="archive-file">{fname}</span>\n'
                f'                </span>\n'
                f'                <span class="archive-right">\n'
                f'                  <span class="archive-size">{size}</span>\n'
                f'                  <span class="archive-dl">{DL_ICON}<span>Download</span></span>\n'
                f'                </span>\n'
                f'              </a>'
            )
        else:
            rows.append(
                f'<div class="archive-row is-missing">\n'
                f'                <span class="archive-left">\n'
                f'                  <span class="archive-name">{label}</span>\n'
                f'                  <span class="archive-file">{fname}</span>\n'
                f'                </span>\n'
                f'                <span class="archive-right">\n'
                f'                  <span class="archive-size">local preview</span>\n'
                f'                </span>\n'
                f'              </div>'
            )
    return "\n              ".join(rows)


def render_doc_cards(docs_info: list[dict]) -> str:
    cards = []
    for doc in docs_info:
        kicker = html.escape(doc["kicker"])
        title = html.escape(doc["title"])
        desc = html.escape(doc["description"])
        fname = html.escape(doc["filename"])
        size = html.escape(fmt_size(doc["bytes"]))
        pages = f"{doc['pages']} pp" if doc["pages"] else ""
        cards.append(
            f'<article class="doc-card">\n'
            f'          <div>\n'
            f'            <div class="doc-meta">\n'
            f'              <span class="doc-kicker">{kicker}</span>\n'
            f'              <span>{html.escape(pages)}</span>\n'
            f'            </div>\n'
            f'            <h3 class="doc-title">{title}</h3>\n'
            f'            <p class="doc-desc">{desc}</p>\n'
            f'          </div>\n'
            f'          <div class="doc-actions">\n'
            f'            <a class="doc-read" href="docs/{fname}"><span>Read PDF</span>{OPEN_ICON}</a>\n'
            f'            <a class="doc-dl" href="docs/{fname}" download>{DL_ICON}<span>Download</span><span class="doc-size">{size}</span></a>\n'
            f'          </div>\n'
            f'        </article>'
        )
    return "\n        ".join(cards)


def parse_fragment(path: Path) -> tuple[str, str, str]:
    """Split a page fragment marked with <!--__STYLES__-->, <!--__CONTENT__-->, <!--__SCRIPTS__-->."""
    raw = path.read_text(encoding="utf-8")
    styles = ""
    content = raw
    scripts = ""
    if "<!--__STYLES__-->" in raw:
        _, rest = raw.split("<!--__STYLES__-->", 1)
        styles, rest = rest.split("<!--__CONTENT__-->", 1)
        if "<!--__SCRIPTS__-->" in rest:
            content, scripts = rest.split("<!--__SCRIPTS__-->", 1)
        else:
            content = rest
    elif "<!--__CONTENT__-->" in raw:
        _, rest = raw.split("<!--__CONTENT__-->", 1)
        if "<!--__SCRIPTS__-->" in rest:
            content, scripts = rest.split("<!--__SCRIPTS__-->", 1)
        else:
            content = rest
    return styles.rstrip(), content.strip("\n"), scripts.rstrip()


def render_page(
    base_tpl: str,
    *,
    title: str,
    description: str,
    lead_html: str,
    asset_prefix: str,
    home_href: str,
    cards_href: str,
    active_nav: str,
    main_class: str,
    styles: str,
    content: str,
    scripts: str,
    version: str,
    commit: str,
    built_date: str,
) -> str:
    return (
        base_tpl.replace("__PAGE_TITLE__", html.escape(title))
        .replace("__PAGE_DESC__", html.escape(description))
        .replace("__ASSET_PREFIX__", asset_prefix)
        .replace("__HOME_HREF__", home_href)
        .replace("__CARDS_HREF__", cards_href)
        .replace("__NAV_HOME_CLASS__", "is-active" if active_nav == "home" else "")
        .replace("__NAV_CARDS_CLASS__", "is-active" if active_nav == "cards" else "")
        .replace("__HEADER_CLASS__", "" if lead_html.strip() else "is-compact")
        .replace("__MAIN_CLASS__", main_class)
        .replace("__PAGE_LEAD__", lead_html)
        .replace("__PAGE_STYLES__", styles)
        .replace("__PAGE_CONTENT__", content)
        .replace("__PAGE_SCRIPTS__", scripts)
        .replace("__VERSION__", html.escape(version))
        .replace("__COMMIT__", html.escape(commit))
        .replace("__BUILT_DATE__", html.escape(built_date))
    )


def load_atom_catalog_meta(core_files: dict[str, str | None] | None = None) -> list[dict]:
    """Load species metadata from atoms/index.json and per-species atom JSONs."""
    index = json.loads((ROOT / "atoms" / "index.json").read_text(encoding="utf-8"))
    out: list[dict] = []
    for entry in index.get("species", []):
        sp = entry["species"]
        atom_json = json.loads((ROOT / "atoms" / f"{sp}.json").read_text(encoding="utf-8"))
        z = int(entry["Z"])
        z_net = int(entry.get("z_net", 1))
        cls = entry["class"]
        # Derive lowest s/p principal quantum numbers from Z and charge.
        n_elec = z - (z_net - 1)
        if n_elec <= 2:
            n_s, n_p = 1, 2
        elif n_elec <= 10:
            n_s, n_p = 2, 2
        elif n_elec <= 18:
            n_s, n_p = 3, 3
        elif n_elec <= 36:
            n_s, n_p = 4, 4
        elif n_elec <= 54:
            n_s, n_p = 5, 5
        elif n_elec <= 86:
            n_s, n_p = 6, 6
        else:
            n_s, n_p = 7, 7
        default_core = None
        if cls != "divalent":
            default_core = (
                f"cores/core_v2_z{z}_n175_r55.json"
                if z_net <= 1
                else f"cores/core_v2_z{z}_zn{z_net}_n175_r55.json"
            )
        core_file = (core_files or {}).get(sp, default_core)
        out.append(
            {
                "species": sp,
                "element": sp.lstrip("0123456789"),
                "class": cls,
                "core": atom_json.get("core"),
                "ip_cm": (atom_json.get("Ip_cm") or {}).get("value"),
                "ground_hfs_ghz": (atom_json.get("ground_hfs_GHz") or {}).get("value"),
                "atomic_number": z,
                "z_net": z_net,
                "nuclear_spin_i": float(entry.get("nuclear_spin_I", 0.0)),
                "n_s": n_s,
                "n_p": n_p,
                "has_hfs": bool(atom_json.get("ground_hfs_GHz")),
                "has_clock_pol": bool((atom_json.get("mqdt") or {}).get("clock_polarizability")),
                "core_file": core_file,
            }
        )
    return out


def prepare_wasm_assets(
    wasm_out: Path,
    *,
    wasm_src: Path,
    fugu_bin: Path | None,
    require_releases: bool,
) -> bool:
    """Copy shared fugu_wasm.wasm and export deduplicated one-valence cores into `_site/wasm/`."""
    has_wasm = False
    if wasm_src.is_file():
        wasm_out.mkdir(parents=True, exist_ok=True)
        shutil.copy2(wasm_src, wasm_out / "fugu_wasm.wasm")
        has_wasm = True
    elif require_releases:
        raise FileNotFoundError(f"missing compiled fugu_wasm.wasm at {wasm_src}")

    if has_wasm and fugu_bin is not None and not (wasm_out / "cores").is_dir():
        subprocess.run(
            [str(fugu_bin), "catalog-export", "--cores-only", "--out-dir", str(wasm_out)],
            cwd=ROOT,
            check=True,
        )
    return has_wasm


CLASS_ORDER = {"alkali": 0, "divalent": 1, "ion": 2}


def build_element_cards(
    out: Path,
    template: str,
    version: str,
    commit: str,
    built_date: str,
    atom_meta: list[dict],
    *,
    has_wasm: bool,
    scores_dir: Path | None = None,
) -> int:
    cards = write_cards(out, scores_dir=scores_dir)
    by_el: dict[str, list[dict]] = {}
    for m in atom_meta:
        by_el.setdefault(m["element"], []).append(m)

    def card_class(c: dict) -> str:
        h = c["header"]
        isos = by_el.get(h["species"], [])
        return isos[0]["class"] if isos else ("ion" if h.get("charge") else "alkali")

    ordered = sorted(
        cards.values(),
        key=lambda c: (CLASS_ORDER.get(card_class(c), 9), c["header"]["Z"], c["header"]["charge"]),
    )

    calc_styles, calc_content, calc_scripts_tpl = parse_fragment(PAGES_DIR / "calculator.html")
    all_meta_json = json.dumps(atom_meta, separators=(",", ":"))

    groups: dict[str, list[str]] = {"alkali": [], "divalent": [], "ion": []}
    for idx, card in enumerate(ordered):
        h = card["header"]
        species = h["species"]
        prev_sp = ordered[idx - 1]["header"]["species"] if idx > 0 else None
        next_sp = ordered[idx + 1]["header"]["species"] if idx + 1 < len(ordered) else None
        isos_meta = by_el.get(species, [])
        cat_species = [m["species"] for m in isos_meta]
        cls = card_class(card)
        name = h["name"] + (" ion" if h["charge"] else "")
        primary_iso = _pick_primary_isotope(card, cat_species) or (cat_species[0] if cat_species else "87Rb")

        card_styles, card_content, card_scripts = web_fragment(
            card,
            catalog_species=cat_species,
            prev_species=prev_sp,
            next_species=next_sp,
            calculator_html=calc_content,
            atom_meta=isos_meta,
        )
        el_calc_scripts = (
            calc_scripts_tpl.replace("__HAS_WASM__", "true" if has_wasm else "false")
            .replace("__WASM_URL__", json.dumps("../wasm/fugu_wasm.wasm"))
            .replace("__CORES_BASE__", json.dumps("../wasm/"))
            .replace("__SPECIES_META__", all_meta_json)
            .replace("__ELEMENT_SPECIES__", json.dumps(cat_species, separators=(",", ":")))
            .replace("__DEFAULT_SPECIES__", json.dumps(primary_iso))
        )
        card_html = render_page(
            template,
            title=f"fugu v{version} · {name} ({species})",
            description=f"{name} atomic reference card and live WebAssembly calculator: key optical lines, lifetimes, hyperfine structure, polarizability, Rydberg states, and pair potentials.",
            lead_html="",
            asset_prefix="../",
            home_href="../",
            cards_href="index.html",
            active_nav="cards",
            main_class="",
            styles=card_styles + "\n" + calc_styles,
            content=card_content,
            scripts=card_scripts + "\n" + el_calc_scripts,
            version=version,
            commit=commit,
            built_date=built_date,
        )
        (out / f"{species}.html").write_text(card_html, encoding="utf-8")

        sym = html.escape(h["symbol"]) + ("<sup>+</sup>" * h.get("charge", 0) if h.get("charge") else "")
        wt = f'{h["standard_atomic_weight"]:.2f}' if h.get("standard_atomic_weight") else ""
        gs_html = state_html(h.get("ground_state") or {})
        iso_text = ", ".join(cat_species) if cat_species else species
        search_blob = " ".join([species, h["symbol"], name, *cat_species, cls])
        tile = (
            f'<a class="el-card" href="{html.escape(species)}.html" data-search="{html.escape(search_blob)}">'
            f'<span class="el-badge"><span class="z">{h["Z"]}</span><span class="sym">{sym}</span>'
            f'<span class="wt">{html.escape(wt)}</span></span>'
            f'<span class="el-info">'
            f'<span class="el-name"><strong>{html.escape(name)}</strong>'
            f'<span class="el-term">{gs_html}</span></span>'
            f'<span class="el-isos">{html.escape(iso_text)}</span>'
            f'</span></a>'
        )
        groups.setdefault(cls, []).append(tile)

    styles, content, scripts = parse_fragment(PAGES_DIR / "cards" / "index.html")
    index_desc = "Compact element cards and interactive WebAssembly calculators for all 28 built-in atoms and ions."
    index_content = (
        content.replace("__ALKALI_CARDS__", "\n          ".join(groups["alkali"]))
        .replace("__DIVALENT_CARDS__", "\n          ".join(groups["divalent"]))
        .replace("__ION_CARDS__", "\n          ".join(groups["ion"]))
    )
    index = render_page(
        template,
        title=f"fugu v{version} · Elements",
        description=index_desc,
        lead_html="",
        asset_prefix="../",
        home_href="../",
        cards_href="./",
        active_nav="cards",
        main_class="",
        styles=styles,
        content=index_content,
        scripts=scripts,
        version=version,
        commit=commit,
        built_date=built_date,
    )
    (out / "index.html").write_text(index, encoding="utf-8")
    return len(cards)


CATALOG_CSV_KINDS = ("levels", "transitions", "polarizability", "rydberg")


def missing_catalog_csvs(cat_out: Path) -> list[str]:
    """Data-sheet CSVs named by catalog.json that catalog-export did not write into `cat_out`."""
    try:
        species = json.loads((cat_out / "catalog.json").read_text(encoding="utf-8")).get("species", [])
    except (OSError, json.JSONDecodeError):
        return ["catalog.json"]
    missing = []
    for sp in species:
        stem = Path(sp.get("file", "")).stem
        for name in [f"{stem}.json"] + [f"{stem}-{k}.csv" for k in CATALOG_CSV_KINDS]:
            if not (cat_out / name).is_file():
                missing.append(name)
    return missing


def resolve_fugu_bin(
    explicit_bin: Path | None, releases_dir: Path | None
) -> tuple[Path | None, tempfile.TemporaryDirectory[str] | None]:
    """Locate a runnable `fugu` binary locally or inside a host-matching release tarball."""
    if explicit_bin is not None and explicit_bin.is_file():
        return explicit_bin, None
    local_bin = ROOT / "target" / "release" / "fugu"
    if local_bin.is_file():
        return local_bin, None
    if releases_dir is None or not releases_dir.is_dir():
        return None, None

    machine = platform.machine().lower()
    if sys.platform.startswith("linux") and machine in ("x86_64", "amd64"):
        pattern = "fugu-v*-x86_64-unknown-linux-musl.tar.gz"
    elif sys.platform == "darwin" and machine in ("arm64", "aarch64"):
        pattern = "fugu-v*-aarch64-apple-darwin.tar.gz"
    elif sys.platform == "darwin" and machine in ("x86_64", "amd64"):
        pattern = "fugu-v*-x86_64-apple-darwin.tar.gz"
    else:
        return None, None

    matches = sorted(releases_dir.glob(pattern))
    if not matches:
        return None, None

    tmp = tempfile.TemporaryDirectory(prefix="fugu-catalog-bin-")
    with tarfile.open(matches[0], "r:gz") as tf:
        tf.extractall(tmp.name)
    for candidate in Path(tmp.name).rglob("fugu"):
        if candidate.is_file():
            candidate.chmod(0o755)
            return candidate, tmp
    tmp.cleanup()
    return None, None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs-dir", type=Path, required=True, help="Directory with compiled PDFs")
    parser.add_argument("--releases-dir", type=Path, default=None, help="Directory with built release archives")
    parser.add_argument("--fugu-bin", type=Path, default=None, help="Path to fugu binary for catalog-export")
    parser.add_argument("--wasm-file", type=Path, default=None, help="Path to compiled fugu_wasm.wasm for browser calculator")
    parser.add_argument("--require-releases", action="store_true", help="Fail if any target archive is missing")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="Public base URL of the GitHub Pages site")
    parser.add_argument("--out", type=Path, default=ROOT / "_site", help="Output directory")
    parser.add_argument("--baselines", type=Path, default=ROOT / "benchmarks" / "baselines.json", help="ARC/PairInteraction snapshot")
    parser.add_argument("--rows", type=Path, default=ROOT / "benchmarks" / "precision_rows.json", help="Precision comparison rows")
    parser.add_argument(
        "--catalog-freeze",
        type=Path,
        default=ROOT / "benchmarks" / "catalog_freeze.tar.gz",
        help="Frozen compact catalog archive unpacked into _site/catalog/",
    )
    parser.add_argument("--live-catalog", action="store_true", help="Run live fugu catalog-export instead of unpacking the frozen catalog")
    parser.add_argument("--no-fugu", action="store_true", help="Skip running fugu (fast local preview)")
    parser.add_argument(
        "--scores-dir",
        type=Path,
        default=ROOT / "benchmarks" / "ground_truth",
        help="Ground-truth snapshot directory validated for method freshness and used to build element cards",
    )
    args = parser.parse_args()

    method_errors = check_ground_truth_method_freshness(args.scores_dir)
    if method_errors:
        for err in method_errors[:20]:
            print(f"error: {err}", file=sys.stderr)
        if len(method_errors) > 20:
            print(f"error: ... and {len(method_errors) - 20} more stale method tags", file=sys.stderr)
        return 1

    base_url = args.base_url.rstrip("/")
    version = read_version()
    commit = read_commit()
    built_date = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")

    out_dir: Path = args.out
    if out_dir.exists():
        shutil.rmtree(out_dir)
    docs_out = out_dir / "docs"
    rel_out = out_dir / "releases"
    docs_out.mkdir(parents=True)
    rel_out.mkdir(parents=True)

    docs_info: list[dict] = []
    missing_docs: list[str] = []
    for fname, kicker, title, desc in DOCS:
        src = args.docs_dir / fname
        if not src.is_file():
            missing_docs.append(str(src))
            continue
        dst = docs_out / fname
        shutil.copy2(src, dst)
        docs_info.append(
            {
                "filename": fname,
                "kicker": kicker,
                "title": title,
                "description": desc,
                "pages": pdf_pages(dst),
                "bytes": dst.stat().st_size,
                "sha256": sha256_file(dst),
            }
        )
    if missing_docs:
        print("error: missing documentation PDFs:\n  " + "\n  ".join(missing_docs), file=sys.stderr)
        return 1

    by_os: dict[str, list[dict]] = {"macos": [], "linux": [], "windows": []}
    sums_lines: list[str] = []
    manifest_targets: list[dict] = []
    missing_releases: list[str] = []

    for os_key, target, ext, label in TARGETS:
        fname = f"fugu-v{version}-{target}.{ext}"
        src = (args.releases_dir / fname) if args.releases_dir else None
        if src is not None and src.is_file():
            dst = rel_out / fname
            shutil.copy2(src, dst)
            digest = sha256_file(dst)
            size = dst.stat().st_size
            sums_lines.append(f"{digest}  {fname}")
            entry = {
                "os": os_key,
                "target": target,
                "label": label,
                "filename": fname,
                "bytes": size,
                "sha256": digest,
                "present": True,
            }
            by_os[os_key].append(entry)
            manifest_targets.append({k: v for k, v in entry.items() if k != "present"})
        else:
            missing_releases.append(fname)
            by_os[os_key].append(
                {
                    "os": os_key,
                    "target": target,
                    "label": label,
                    "filename": fname,
                    "bytes": 0,
                    "sha256": "",
                    "present": False,
                }
            )

    if args.require_releases and missing_releases:
        print("error: missing release archives:\n  " + "\n  ".join(missing_releases), file=sys.stderr)
        return 1

    (rel_out / "SHA256SUMS.txt").write_text(
        ("\n".join(sums_lines) + "\n") if sums_lines else "# No release archives in local preview build.\n",
        encoding="utf-8",
    )
    (rel_out / "latest.json").write_text(
        json.dumps(
            {
                "version": version,
                "commit": commit,
                "built_date": built_date,
                "base_url": base_url,
                "targets": manifest_targets,
                "docs": [
                    {
                        "filename": d["filename"],
                        "pages": d["pages"],
                        "bytes": d["bytes"],
                        "sha256": d["sha256"],
                    }
                    for d in docs_info
                ],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    for script_name in ("install.sh", "install.ps1"):
        raw = (PAGES_DIR / script_name).read_text(encoding="utf-8")
        rendered = raw.replace("__BASE_URL__", base_url).replace("__VERSION__", version)
        dst = out_dir / script_name
        dst.write_text(rendered, encoding="utf-8", newline="\n")

    assets_dir = ROOT / "assets"
    for asset_name in ("fugu-logo.png", "fugu-logo.svg"):
        shutil.copy2(assets_dir / asset_name, out_dir / asset_name)
    mosaic_src = assets_dir / "benchmarks.svg"
    has_mosaic = mosaic_src.is_file()
    if has_mosaic:
        shutil.copy2(mosaic_src, out_dir / "benchmarks.svg")

    base_tpl = (PAGES_DIR / "template.html").read_text(encoding="utf-8")

    fugu_bin, tmp_dir = (None, None) if args.no_fugu else resolve_fugu_bin(args.fugu_bin, args.releases_dir)
    if fugu_bin is None and args.require_releases:
        print("error: could not locate runnable fugu binary", file=sys.stderr)
        return 1
    rows = load_rows(args.rows)
    fugu_cells = None if fugu_bin is None else {r.id: fugu_value(r, fugu_bin) for r in rows}
    snapshot = load_snapshot(args.baselines)
    warnings_list = precision_warnings(rows, fugu_cells, snapshot)
    for w in warnings_list:
        print(f"warning: precision table: {w}", file=sys.stderr)
    if args.require_releases and any(": fugu" in w for w in warnings_list):
        print("error: fugu failed on precision rows in a release build", file=sys.stderr)
        return 1
    gt_stats = compute_ground_truth_stats(args.scores_dir, args.scores_dir / "ab_initio")
    if gt_stats is not None:
        gt_stats["has_mosaic"] = has_mosaic
    precision_html = render_precision_table(
        rows,
        fugu_cells,
        snapshot,
        fugu_version=version,
        commit=commit,
        ground_truth_stats=gt_stats,
    )
    task_cards_html = render_task_cards(fugu_bin)

    home_styles, home_content, home_scripts = parse_fragment(PAGES_DIR / "home.html")
    home_content = (
        home_content.replace("__BASE_URL__", html.escape(base_url))
        .replace("__MACOS_DOWNLOADS__", render_download_items(by_os["macos"]))
        .replace("__LINUX_DOWNLOADS__", render_download_items(by_os["linux"]))
        .replace("__WINDOWS_DOWNLOADS__", render_download_items(by_os["windows"]))
        .replace("__DOC_CARDS__", render_doc_cards(docs_info))
        .replace("__PRECISION_TABLE__", precision_html)
        .replace("__TASK_CARDS__", task_cards_html)
    )
    home_lead = (
        "Atomic structure for 28 neutral atoms and ions, in one binary: trap and magic "
        "wavelengths, polarizabilities, linewidths, lifetimes, and Rydberg interactions, "
        "benchmarked against experiment."
        '<span class="hero-ctas"><a class="primary" href="#install-heading">Install</a>'
        '<a href="cards/">Browse elements</a></span>'
        '<span class="hero-elements"><span>Elements:</span>'
        '<a href="cards/Rb.html">Rb</a>'
        '<a href="cards/Sr.html">Sr</a>'
        '<a href="cards/Yb.html">Yb</a>'
        '<a href="cards/Cs.html">Cs</a>'
        '<a href="cards/Ca+.html">Ca<sup>+</sup></a>'
        '<a href="cards/Ba+.html">Ba<sup>+</sup></a>'
        '<a class="hero-el-all" href="cards/">All 18 &rarr;</a></span>'
    )
    page = render_page(
        base_tpl,
        title=f"fugu v{version}",
        description="Install fugu on macOS, Linux, or Windows, browse compact atomic element cards with embedded WebAssembly calculators, and read the PDF manuals.",
        lead_html=home_lead,
        asset_prefix="",
        home_href="./",
        cards_href="cards/",
        active_nav="home",
        main_class="",
        styles=home_styles,
        content=home_content,
        scripts=home_scripts,
        version=version,
        commit=commit,
        built_date=built_date,
    )
    (out_dir / "index.html").write_text(page, encoding="utf-8")
    (out_dir / ".nojekyll").write_text("", encoding="utf-8")

    wasm_src = args.wasm_file or (
        ROOT / "target" / "wasm32-unknown-unknown" / "release" / "fugu_wasm.wasm"
    )
    core_files: dict[str, str | None] = {}

    try:
        # Assemble detailed precomputed catalog at _site/catalog/ (linked from element cards)
        cat_frag = PAGES_DIR / "catalog.html"
        if cat_frag.is_file():
            cat_out = out_dir / "catalog"
            cat_out.mkdir(parents=True, exist_ok=True)
            cat_styles, cat_content, cat_scripts = parse_fragment(cat_frag)
            cat_lead = (
                "Full precomputed atomic-property data sheets for all 28 built-in atoms and ions: "
                "levels, transitions, polarizabilities, magic and tune-out wavelengths, and Rydberg "
                "series. Every number is fugu's own result with its 1&sigma; uncertainty where fugu "
                "gives one and an <em>ab initio</em> or <em>semi-empirical</em> tag; a cited "
                "measurement appears in brackets only where it is more accurate."
            )
            cat_page = render_page(
                base_tpl,
                title=f"fugu v{version} · Computed atomic-property data sheets",
                description="Precomputed atomic-property data sheets for 28 atoms and ions with 1-sigma uncertainties, method tags, cited references, and CSV/JSON downloads.",
                lead_html=cat_lead,
                asset_prefix="../",
                home_href="../",
                cards_href="../cards/",
                active_nav="cards",
                main_class="",
                styles=cat_styles,
                content=cat_content,
                scripts=cat_scripts,
                version=version,
                commit=commit,
                built_date=built_date,
            )
            (cat_out / "index.html").write_text(cat_page, encoding="utf-8")

            if args.live_catalog and fugu_bin is not None:
                subprocess.run(
                    [str(fugu_bin), "catalog-export", "--out-dir", str(cat_out)],
                    cwd=ROOT,
                    check=True,
                )
            elif args.catalog_freeze.is_file():
                unpack_frozen_catalog(args.catalog_freeze, cat_out)
            elif fugu_bin is not None:
                subprocess.run(
                    [str(fugu_bin), "catalog-export", "--n-step", "5", "--out-dir", str(cat_out)],
                    cwd=ROOT,
                    check=True,
                )

            if (cat_out / "catalog.json").is_file():
                missing_csv = missing_catalog_csvs(cat_out)
                for name in missing_csv:
                    print(f"warning: catalog data sheet missing {name}", file=sys.stderr)
                if missing_csv and args.require_releases:
                    print("error: catalog data sheets incomplete", file=sys.stderr)
                    return 1
                cat_bundle = json.loads((cat_out / "catalog.json").read_text(encoding="utf-8"))
                for sp in cat_bundle.get("species", []):
                    core_files[sp["species"]] = sp.get("core_file")
            elif args.require_releases:
                print(
                    f"error: missing frozen catalog archive at {args.catalog_freeze}",
                    file=sys.stderr,
                )
                return 1

        atom_meta = load_atom_catalog_meta(core_files)
        try:
            has_wasm = prepare_wasm_assets(
                out_dir / "wasm",
                wasm_src=wasm_src,
                fugu_bin=fugu_bin,
                require_releases=args.require_releases,
            )
        except FileNotFoundError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        old_calc = out_dir / "calculator"
        if old_calc.is_dir():
            shutil.rmtree(old_calc)
        try:
            card_count = build_element_cards(
                out_dir / "cards",
                base_tpl,
                version,
                commit,
                built_date,
                atom_meta,
                has_wasm=has_wasm,
                scores_dir=args.scores_dir,
            )
        except FileNotFoundError as exc:
            print(f"error: missing score snapshot in {args.scores_dir}: {exc}", file=sys.stderr)
            return 1
    finally:
        if tmp_dir is not None:
            tmp_dir.cleanup()

    print(
        f"Built {out_dir}: v{version} ({commit}), "
        f"{len(manifest_targets)} release archives, {len(docs_info)} PDFs, "
        f"{card_count} element cards, wasm={'yes' if has_wasm else 'no'}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
