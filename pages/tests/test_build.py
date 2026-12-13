import json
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
        cls.proc, cls.html, cls.out = build("--no-fugu")

    def test_builds_without_fugu_binary(self):
        self.assertEqual(self.proc.returncode, 0, self.proc.stderr)
        self.assertIn("not built", self.html)

    def test_element_cards_cover_the_catalog_and_link_to_their_data(self):
        self.assertIn('href="cards/"', self.html)
        self.assertIn('href="../cards/"', (self.out / "catalog/index.html").read_text())
        cards = self.out / "cards"
        index = (cards / "index.html").read_text()
        species = {p.stem.lstrip("0123456789") for p in (ROOT / "atoms").glob("[0-9]*.json")}
        self.assertEqual({p.stem for p in cards.glob("*.html")}, species | {"index"})
        self.assertEqual({p.name for p in cards.glob("*.json")}, {f"{el}.card.json" for el in species})
        for el in species:
            with self.subTest(species=el):
                self.assertIn(f'href="{el}.html"', index)
                page = (cards / f"{el}.html").read_text()
                self.assertIn('href="index.html"', page)
                self.assertIn(f'href="{el}.card.json"', page)
                data = json.loads((cards / f"{el}.card.json").read_text())
                self.assertEqual(data["header"]["species"], el)
                self.assertIn(data["header"]["name"], page)
                self.assertIn(data["freeze_id"], page)

    def test_home_has_no_jargon_section(self):
        self.assertNotIn("Four-Component Ab Initio", self.html)
        self.assertNotIn("CBS-EA-CCSD(T)", self.html)
        self.assertNotIn("fugu dcb", self.html)

    def test_home_has_precision_table_before_install(self):
        self.assertLess(self.html.index('id="precision-heading"'), self.html.index('id="install-heading"'))

    def test_task_cards_after_install(self):
        self.assertLess(self.html.index('id="install-heading"'), self.html.index('id="tasks-heading"'))

    def test_hero_has_ctas(self):
        self.assertIn('href="#install-heading"', self.html)
        self.assertIn('href="catalog/"', self.html)

    def test_hero_has_no_hardcoded_ppm(self):
        lead = self.html.split('<p class="lead">', 1)[1].split("</p>", 1)[0]
        self.assertNotIn("ppm", lead)

    def test_missing_snapshot_warns_not_fails(self):
        proc, html, _ = build("--no-fugu", "--baselines", "/nonexistent/baselines.json")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("warning", proc.stderr.lower())
        self.assertIn('title="no baseline snapshot"', html)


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
        self.assertIn("crates/fugu/src/**", key)
        self.assertIn("atoms/**", key)


if __name__ == "__main__":
    unittest.main()
