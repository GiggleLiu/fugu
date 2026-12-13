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
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAGES_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from pages.card_data import write_cards  # noqa: E402
from pages.cards.render import web_page  # noqa: E402
from pages.precision import fugu_value, load_rows, precision_warnings, render_precision_table  # noqa: E402

DEFAULT_BASE_URL = "https://giggleliu.github.io/fugu"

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


def render_task_cards(fugu_bin: Path | None) -> str:
    cards = []
    for title, args in TASK_CARDS:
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
        cards.append(
            f'<article class="task-card"><h3>{html.escape(title)}</h3>'
            f'<pre class="task-cmd">$ {html.escape(cmd)}</pre>{out_html}</article>'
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
    catalog_href: str,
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
        .replace("__CATALOG_HREF__", catalog_href)
        .replace("__NAV_HOME_CLASS__", "is-active" if active_nav == "home" else "")
        .replace("__NAV_CATALOG_CLASS__", "is-active" if active_nav == "catalog" else "")
        .replace("__NAV_CARDS_CLASS__", "is-active" if active_nav == "cards" else "")
        .replace("__MAIN_CLASS__", main_class)
        .replace("__PAGE_LEAD__", lead_html)
        .replace("__PAGE_STYLES__", styles)
        .replace("__PAGE_CONTENT__", content)
        .replace("__PAGE_SCRIPTS__", scripts)
        .replace("__VERSION__", html.escape(version))
        .replace("__COMMIT__", html.escape(commit))
        .replace("__BUILT_DATE__", html.escape(built_date))
    )


def build_element_cards(out: Path, template: str, version: str, commit: str, built_date: str) -> int:
    cards = write_cards(out)
    links = []
    for card in sorted(cards.values(), key=lambda c: (c["header"]["Z"], c["header"]["charge"])):
        h = card["header"]
        species = h["species"]
        (out / f"{species}.html").write_text(web_page(card), encoding="utf-8")
        name = h["name"] + (" ion" if h["charge"] else "")
        links.append(
            f'<a href="{html.escape(species)}.html"><strong>{html.escape(species)}</strong>'
            f'<span>{html.escape(name)}</span>'
            f'<small>{h["value_count"]} values · {h["paper_count"]} papers</small></a>'
        )
    styles, content, scripts = parse_fragment(PAGES_DIR / "cards" / "index.html")
    lead = ("Compare selected measurements with fugu calculations. Each card includes sources "
            "and a JSON download with the full card data.")
    index = render_page(
        template, title=f"fugu v{version} · Element cards", description=lead, lead_html=lead,
        asset_prefix="../", home_href="../", catalog_href="../catalog/", active_nav="cards",
        main_class="", styles=styles, content=content.replace("__ELEMENTS__", "\n".join(links)),
        scripts=scripts, version=version, commit=commit, built_date=built_date,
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
    parser.add_argument("--no-fugu", action="store_true", help="Skip running fugu (fast local preview)")
    args = parser.parse_args()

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
    for asset_name in ("fugu-logo.png", "fugu-favicon.svg"):
        src_asset = assets_dir / asset_name
        if src_asset.is_file():
            shutil.copy2(src_asset, out_dir / asset_name)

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
    precision_html = render_precision_table(rows, fugu_cells, snapshot, fugu_version=version, commit=commit)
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
        "Precision atomic structure for 28 atoms and ions, in one binary: trap and magic "
        "wavelengths, polarizabilities, linewidths, Rydberg interactions and lifetimes, benchmarked "
        "against experiment side by side with ARC and PairInteraction."
        '<span class="hero-ctas"><a class="primary" href="#install-heading">Install</a>'
        '<a href="catalog/">Browse the catalog</a></span>'
    )
    page = render_page(
        base_tpl,
        title=f"fugu v{version}",
        description="Install fugu on macOS, Linux, or Windows, explore the 28-isotope AMO catalog and live WASM calculator, and read the manual, tutorial, and physics note PDFs.",
        lead_html=home_lead,
        asset_prefix="",
        home_href="./",
        catalog_href="catalog/",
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

    card_count = build_element_cards(out_dir / "cards", base_tpl, version, commit, built_date)

    # Assemble static AMO Atomic Properties Catalog at _site/catalog/ using the same template
    cat_frag = PAGES_DIR / "catalog.html"
    if cat_frag.is_file():
        cat_out = out_dir / "catalog"
        cat_out.mkdir(parents=True, exist_ok=True)
        cat_styles, cat_content, cat_scripts = parse_fragment(cat_frag)
        cat_lead = (
            "Atomic-property data sheets for all 28 built-in atoms and ions: levels, transitions, "
            "polarizabilities, magic and tune-out wavelengths, and Rydberg series. Every number is "
            "fugu's own result, with its 1&sigma; uncertainty where fugu has one and an <em>ab initio</em> or "
            "<em>semi-empirical</em> tag; a cited measurement appears in brackets only where it is "
            "more accurate. Download each sheet as CSV or JSON with the <code>fugu</code> command "
            "behind every row, or run the in-browser WebAssembly calculator."
        )
        cat_page = render_page(
            base_tpl,
            title=f"fugu v{version} · AMO atomic-property data sheets",
            description="Atomic-property data sheets for 28 atoms and ions with 1-sigma uncertainties, method tags, cited references, CSV/JSON downloads, and a live WebAssembly calculator.",
            lead_html=cat_lead,
            asset_prefix="../",
            home_href="../",
            catalog_href="./",
            active_nav="catalog",
            main_class="is-wide",
            styles=cat_styles,
            content=cat_content,
            scripts=cat_scripts,
            version=version,
            commit=commit,
            built_date=built_date,
        )
        (cat_out / "index.html").write_text(cat_page, encoding="utf-8")
        wasm_src = args.wasm_file or (
            ROOT / "target" / "wasm32-unknown-unknown" / "release" / "fugu_wasm.wasm"
        )
        if wasm_src.is_file():
            shutil.copy2(wasm_src, cat_out / "fugu_wasm.wasm")
        elif args.require_releases:
            print(
                f"error: missing compiled fugu_wasm.wasm at {wasm_src}",
                file=sys.stderr,
            )
            return 1
        try:
            if fugu_bin is not None:
                subprocess.run(
                    [str(fugu_bin), "catalog-export", "--out-dir", str(cat_out)],
                    cwd=ROOT,
                    check=True,
                )
                missing_csv = missing_catalog_csvs(cat_out)
                for name in missing_csv:
                    print(f"warning: catalog-export did not write {name}", file=sys.stderr)
                if missing_csv and args.require_releases:
                    print("error: catalog data sheets incomplete", file=sys.stderr)
                    return 1
        finally:
            if tmp_dir is not None:
                tmp_dir.cleanup()

    print(
        f"Built {out_dir}: v{version} ({commit}), "
        f"{len(manifest_targets)} release archives, {len(docs_info)} PDFs, {card_count} element cards"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
