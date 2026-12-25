import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "pages" / "build.py"
PDF = b"%PDF-1.4\n1 0 obj << /Type /Pages /Count 1 >> endobj\n%%EOF\n"


def build(*extra):
    directory = tempfile.TemporaryDirectory(prefix="fugu-site-test-")
    unittest.addModuleCleanup(directory.cleanup)
    tmp = Path(directory.name)
    docs = tmp / "docs"
    docs.mkdir()
    for name in ("fugu-manual.pdf", "fugu-tutorial.pdf", "fugu-note.pdf"):
        (docs / name).write_bytes(PDF)
    out = tmp / "_site"
    proc = subprocess.run(
        [sys.executable, str(BUILD), "--docs-dir", str(docs), "--out", str(out), *extra],
        cwd=ROOT, capture_output=True, text=True,
    )
    html = (out / "index.html").read_text(encoding="utf-8") if (out / "index.html").exists() else ""
    return proc, html, out


class HomeBuildTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.proc, cls.html, cls.out = build("--no-fugu", "--wasm-file", "/nonexistent/fugu_wasm.wasm")

    def test_builds_without_fugu_binary(self):
        self.assertEqual(self.proc.returncode, 0, self.proc.stderr)
        self.assertIn("not built", self.html)

    def test_shared_header_links_to_github_and_uses_published_logo(self):
        logo = self.out / "fugu-logo.svg"
        self.assertEqual(logo.read_bytes(), (ROOT / "assets" / logo.name).read_bytes())
        for page in self.out.rglob("*.html"):
            with self.subTest(page=page):
                header = page.read_text(encoding="utf-8").split("</header>", 1)[0]
                self.assertIn('href="https://github.com/GiggleLiu/fugu"', header)
                src = re.search(r'<img class="mark" src="([^"]+)"', header).group(1)
                self.assertEqual((page.parent / src).resolve(), logo.resolve())

    def test_top_nav_has_two_tabs_without_catalog_or_standalone_calculator(self):
        nav = re.search(r'<nav class="site-nav"[^>]*>(.*?)</nav>', self.html, re.S).group(1)
        self.assertIn("Releases &amp; Docs", nav)
        self.assertIn("Elements", nav)
        self.assertNotIn("Calculator", nav)
        self.assertNotIn("AMO Atom Catalog", nav)
        self.assertNotIn('href="catalog/"', nav)
        self.assertFalse((self.out / "calculator").exists())

    def test_element_cards_use_unified_template_embed_calculator_and_link_to_details(self):
        self.assertIn('href="cards/"', self.html)
        cards = self.out / "cards"
        index = (cards / "index.html").read_text(encoding="utf-8")
        species = {p.stem.lstrip("0123456789") for p in (ROOT / "atoms").glob("[0-9]*.json")}
        self.assertEqual({p.stem for p in cards.glob("*.html")}, species | {"index"})
        self.assertEqual({p.name for p in cards.glob("*.json")}, {f"{el}.card.json" for el in species})
        for group_label in ("Alkali metals", "Alkaline-earth", "Trapped ions"):
            self.assertIn(group_label, index)
        for el in species:
            with self.subTest(species=el):
                self.assertIn(f'href="{el}.html"', index)
                page = (cards / f"{el}.html").read_text(encoding="utf-8")
                self.assertIn('class="site-nav"', page)
                self.assertIn('id="theme-toggle"', page)
                self.assertIn('href="index.html"', page)
                self.assertIn(f'href="{el}.card.json"', page)
                self.assertIn('href="../catalog/#', page)
                self.assertIn('id="calculator"', page)
                self.assertIn("const HAS_WASM = false;", page)
                self.assertNotIn('data-section="rydberg"', page)
                self.assertNotIn("data-expand-section", page)
                self.assertNotIn("Print A4", page)
                self.assertIn('href="#ref-1"', page)
                self.assertIn('<li id="ref-1">', page)
                data = json.loads((cards / f"{el}.card.json").read_text(encoding="utf-8"))
                self.assertEqual(data["header"]["species"], el)
                self.assertIn(data["header"]["name"], page)
                self.assertIn(data["freeze_id"], page)
        # Rb prev/next follows class-grouped order: K <-> Rb <-> Cs
        rb = (cards / "Rb.html").read_text(encoding="utf-8")
        self.assertIn('href="K.html"', rb)
        self.assertIn('href="Cs.html"', rb)
        self.assertIn('["85Rb","87Rb"]', rb)
        # Ca+ preserves '+' in detail hash links and embeds its own isotope
        ca_plus = (cards / "Ca+.html").read_text(encoding="utf-8")
        self.assertIn('href="../catalog/#40Ca+"', ca_plus)
        self.assertIn('["40Ca+"]', ca_plus)

    def test_frozen_catalog_populates_even_under_no_fugu(self):
        from pages.build import missing_catalog_csvs

        cat_dir = self.out / "catalog"
        self.assertTrue((cat_dir / "catalog.json").is_file())
        self.assertEqual(missing_catalog_csvs(cat_dir), [])
        cat_html = (cat_dir / "index.html").read_text(encoding="utf-8")
        self.assertIn('href="../cards/"', cat_html)
        self.assertIn("#calculator", cat_html)

    def test_home_has_no_jargon_section(self):
        self.assertNotIn("Four-Component Ab Initio", self.html)
        self.assertNotIn("CBS-EA-CCSD(T)", self.html)
        self.assertNotIn("fugu dcb", self.html)

    def test_home_has_precision_table_before_install(self):
        self.assertLess(self.html.index('id="precision-heading"'), self.html.index('id="install-heading"'))

    def test_home_copies_benchmarks_svg_and_renders_coverage_card_without_hype_kpis(self):
        self.assertTrue((self.out / "benchmarks.svg").is_file())
        self.assertNotIn('class="precision-kpis"', self.html)
        self.assertNotIn('class="cap-matrix"', self.html)
        self.assertNotIn("Fixed-row coverage", self.html)
        self.assertNotIn("Fair comparisons", self.html)
        self.assertIn('class="coverage-card"', self.html)
        self.assertIn('src="benchmarks.svg"', self.html)

    def test_task_cards_after_install_with_copy_buttons(self):
        self.assertLess(self.html.index('id="install-heading"'), self.html.index('id="tasks-heading"'))
        self.assertIn('data-copy="task-cmd-0"', self.html)

    def test_hero_has_ctas_and_quick_element_pills(self):
        self.assertIn('href="#install-heading"', self.html)
        self.assertIn('href="cards/"', self.html)
        for href in ('href="cards/Rb.html"', 'href="cards/Sr.html"', 'href="cards/Yb.html"', 'href="cards/Ca+.html"'):
            self.assertIn(href, self.html)

    def test_hero_has_no_hardcoded_ppm(self):
        lead = self.html.split('<p class="lead">', 1)[1].split("</p>", 1)[0]
        self.assertNotIn("ppm", lead)

    def test_missing_snapshot_warns_not_fails(self):
        proc, html, _ = build("--no-fugu", "--baselines", "/nonexistent/baselines.json")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("warning", proc.stderr.lower())
        self.assertIn('title="no baseline snapshot"', html)


class CalculatorWasmBuildTest(unittest.TestCase):
    def test_embedded_calculator_sets_has_wasm_true_when_wasm_file_provided(self):
        td = tempfile.TemporaryDirectory(prefix="fugu-wasm-dummy-")
        self.addCleanup(td.cleanup)
        dummy_wasm = Path(td.name) / "fugu_wasm.wasm"
        dummy_wasm.write_bytes(b"\x00asm\x01\x00\x00\x00")
        proc, _, out = build("--no-fugu", "--wasm-file", str(dummy_wasm))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertTrue((out / "wasm" / "fugu_wasm.wasm").is_file())
        rb_html = (out / "cards" / "Rb.html").read_text(encoding="utf-8")
        self.assertIn("const HAS_WASM = true;", rb_html)
        self.assertIn('"../wasm/fugu_wasm.wasm"', rb_html)


class SnapshotMismatchTest(unittest.TestCase):
    def test_missing_and_stale_snapshot_rows_warn(self):
        snap = Path(tempfile.mkdtemp()) / "b.json"
        snap.write_text(json.dumps({"tools": {}, "run_date": "x", "protocol": {},
                                    "rows": {"k39_tuneout": {}, "zombie_row": {}}}))
        proc, html, _ = build("--no-fugu", "--baselines", str(snap))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("rb87_alpha0: not in snapshot", proc.stderr)
        self.assertIn("zombie_row: stale", proc.stderr)


class WorkflowCacheTest(unittest.TestCase):
    def test_site_job_caches_fugu_cores(self):
        text = (ROOT / ".github" / "workflows" / "pages.yml").read_text()
        site = text.split("\n  site:\n", 1)[1].split("\n  deploy:\n", 1)[0]
        self.assertIn("actions/cache@v4", site)
        self.assertIn("~/.cache/fugu", site)
        self.assertLess(site.index("actions/cache@v4"), site.index("pages/build.py"))

    def test_cache_key_covers_all_solver_sources(self):
        text = (ROOT / ".github" / "workflows" / "pages.yml").read_text()
        key = [l for l in text.splitlines() if "fugu-cache-" in l][0]
        self.assertIn("crates/fugu-core/src/**", key)
        self.assertIn("crates/fugu-dcb/src/**", key)
        self.assertIn("crates/fugu/src/**", key)
        self.assertIn("atoms/**", key)


class GroundTruthMethodFreshnessTest(unittest.TestCase):
    def test_rejects_obsolete_and_unknown_methods(self):
        from pages import build as site_build

        with tempfile.TemporaryDirectory() as tmp:
            scores_dir = Path(tmp)
            (scores_dir / "Rb.scores.json").write_text(json.dumps({
                "element": "Rb",
                "scores": [
                    {"id": "row.obsolete", "calc": 1.0, "method": ["dcb_hyperfine"]},
                    {"id": "row.unknown", "calc": 1.0, "method": ["not_a_real_method"]},
                    {"id": "row.empty_method", "calc": 1.0, "method": []},
                    {"id": "row.missing_method", "calc": 1.0},
                    {"id": "row.no_answer", "calc": None, "method": []},
                    {"id": "row.valid", "calc": 1.0, "method": ["ea_eom_ccsd"]},
                ],
            }), encoding="utf-8")
            errors = site_build.check_ground_truth_method_freshness(scores_dir)
            self.assertEqual(len(errors), 4)
            self.assertTrue(any("obsolete method 'dcb_hyperfine'" in e for e in errors))
            self.assertTrue(any("unknown method 'not_a_real_method'" in e for e in errors))
            self.assertTrue(any("row.empty_method has numeric calc without method attribution" in e for e in errors))
            self.assertTrue(any("row.missing_method has numeric calc without method attribution" in e for e in errors))
            proc, _, _ = build("--no-fugu", "--scores-dir", str(scores_dir))
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("dcb_hyperfine", proc.stderr)

    def test_committed_scores_use_only_live_method_variants(self):
        from pages import build as site_build

        self.assertEqual(site_build.check_ground_truth_method_freshness(), [])

    def test_empty_scores_dir_fails_instead_of_publishing_unvalidated_committed_cards(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc, _, _ = build("--no-fugu", "--scores-dir", tmp)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("missing score snapshot", proc.stderr)

    def test_compute_ground_truth_stats_reads_ab_initio_reference_key(self):
        from pages import build as site_build

        with tempfile.TemporaryDirectory() as tmp:
            gt_dir = Path(tmp) / "gt"
            ai_dir = Path(tmp) / "ai"
            gt_dir.mkdir()
            ai_dir.mkdir()
            (gt_dir / "Li.scores.json").write_text(json.dumps({
                "element": "Li",
                "scores": [{"id": "r1", "judge": True, "status": "pass", "quantity": "lifetime"}],
            }), encoding="utf-8")
            (ai_dir / "Li.scores.json").write_text(json.dumps({
                "element": "Li",
                "scores": [{"id": "r1", "judge": True, "status": "fail", "reference": 100.0, "calc": 105.0}],
            }), encoding="utf-8")
            stats = site_build.compute_ground_truth_stats(gt_dir, ai_dir)
            self.assertAlmostEqual(stats["ab_initio_median_rel_pct"], 5.0)
            self.assertEqual(stats["n_groups"], 1)
            real_stats = site_build.compute_ground_truth_stats(
                ROOT / "benchmarks" / "ground_truth",
                ROOT / "benchmarks" / "ground_truth" / "ab_initio",
            )
            self.assertEqual(real_stats["n_groups"], 17)
            self.assertGreater(real_stats["ab_initio_median_rel_pct"], 4.0)
            self.assertLess(real_stats["ab_initio_median_rel_pct"], 4.3)


if __name__ == "__main__":
    unittest.main()
