"""Catalog page: datasheet-v1 rendering (renderCell / renderSpecies / renderCompare) and built page."""

import json
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CATALOG = (ROOT / "pages" / "catalog.html").read_text(encoding="utf-8")
FIX = Path(__file__).resolve().parent / "fixtures"


def render_block() -> str:
    m = re.search(r"// BEGIN datasheet-render\n(.*?)// END datasheet-render\n", CATALOG, re.S)
    assert m, "datasheet-render block not found in catalog.html"
    return m.group(1)


def fixture(name):
    return json.loads((FIX / name).read_text(encoding="utf-8"))


def run_js(expr: str, **data) -> str:
    """Evaluate `expr` (a JS expression returning a string) with `data` bound as JS constants."""
    consts = "".join(f"const {k} = {json.dumps(v)};\n" for k, v in data.items())
    js = render_block() + "\n" + consts + f"process.stdout.write(String({expr}));"
    return subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout


LUDLOW = {
    "key": "clock.1S0-3P0.magic_wavelength_nm", "value": 817.2225, "unc": 0.40, "unit": "nm",
    "method": "ab_initio", "cmd": "fugu tuneout 88Sr --ab-initio-ci --zero-shot --json",
    "json_path": "magic_wavelength_zero_shot_nm",
    "reference": {"value": 813.428, "unc": 0.0005, "citation": "Ludlow et al., Science 319, 1805 (2008)"},
    "bracket": True,
}


@unittest.skipUnless(shutil.which("node"), "node not installed")
class RenderCellTest(unittest.TestCase):
    def test_bracketed_reference(self):
        out = run_js("renderCell(cell)", cell=LUDLOW)
        self.assertIn("817.2(4)", out)
        self.assertIn("ab initio", out)
        self.assertIn('class="tag ab"', out)
        self.assertIn("[813.4280(5); Ludlow", out)

    def test_no_sigma_means_sigma_na_and_no_bracket(self):
        cell = dict(LUDLOW, unc=None, bracket=False)
        out = run_js("renderCell(cell)", cell=cell)
        self.assertIn("σ n/a", out)
        self.assertNotIn("[", out)

    def test_reference_without_bracket_not_inline(self):
        cell = dict(LUDLOW, bracket=False, method="semi_empirical")
        out = run_js("renderCell(cell)", cell=cell)
        self.assertNotIn("Ludlow", out)
        self.assertIn('class="tag se"', out)
        self.assertIn("semi-empirical", out)

    def test_parenthesis_notation(self):
        cases = [
            (319.67676, 1.28077, "319.7(1.3)"),
            (862.6033, 12.939, "863(13)"),
            (34001.58, 340.016, "34000(300)"),
            (36267680.3, 217606.1, "3.63(2)×10⁷"),
            (-0.0076091, 0.00060873, "-0.0076(6)"),
            (790.0263458, 0.002, "790.026(2)"),
        ]
        for v, u, want in cases:
            with self.subTest(v=v):
                self.assertEqual(run_js("fmtValueUnc(v, u)", v=v, u=u), want)

    def test_hover_title_distinguishes_printed_and_derived_values(self):
        printed = run_js("renderCell(cell)", cell=LUDLOW)
        self.assertIn('title="fugu tuneout 88Sr --ab-initio-ci --zero-shot --json"', printed)
        derived = run_js("renderCell(cell)", cell=dict(LUDLOW, json_path=""))
        self.assertIn("derived from the output of: fugu tuneout 88Sr", derived)

    def test_downloads_card_does_not_overclaim_reproducibility(self):
        out = run_js("renderDownloads(sp)", sp=fixture("87Rb.json"))
        self.assertIn("json_path", out)
        self.assertIn("derived", out)
        self.assertNotIn("Every CSV row has a <code>cmd</code> column", out)

    def test_omitted_quantity_is_dash_with_reason_title(self):
        out = run_js("renderOmitted('no MQDT channel')")
        self.assertIn("—", out)
        self.assertIn('title="no MQDT channel"', out)


@unittest.skipUnless(shutil.which("node"), "node not installed")
class RenderSpeciesTest(unittest.TestCase):
    def test_ion_has_no_rydberg_series_table(self):
        out = run_js("renderSpecies(sp)", sp=fixture("40Cap.json"))
        self.assertNotIn("Rydberg series", out)
        self.assertIn("Levels", out)
        self.assertIn("40Cap-levels.csv", out)

    def test_alkali_sections(self):
        out = run_js("renderSpecies(sp)", sp=fixture("87Rb.json"))
        for s in ("Rydberg series", 'class="plot-marker"', "tune-out", "87Rb-levels.csv",
                  "87Rb-transitions.csv", "87Rb-polarizability.csv", "87Rb-rydberg.csv", "87Rb.json",
                  "cmd", "fugu level 87Rb 5S1/2 --ab-initio --json", "[33690.80484(1); Mack"):
            self.assertIn(s, out)
        for s in ("Raman", "Breit", "MOT", "Coherence", "Förster", "Overlap"):
            self.assertNotIn(s, out)
        # the omitted 780 nm polarizability point keeps its reason
        self.assertIn("within 2 nm of the 780.24 nm E1 resonance", out)

    def test_empty_rows_and_column_omissions_show_reasons(self):
        out = run_js("renderSpecies(sp)", sp=fixture("88Sr.json"))
        self.assertIn("no MQDT channel for 88Sr (n=83, l=2, s=0, j=2)", out)
        self.assertIn("fugu pol supports two-electron CI+RPA only for 1S0 and 3P0", out)

    def test_section_level_omission_shows_reason(self):
        out = run_js("renderSpecies(sp)", sp=fixture("138Ba.json"))
        self.assertIn("zero-shot CI+RPA unavailable: no clock magic crossing bracketed", out)

    def test_hyperfine_series_shows_index_and_nu_not_defect(self):
        out = run_js("renderRydberg(sp)", sp=fixture("171Yb.json"))
        self.assertIn("<th>index</th>", out)
        self.assertIn("ν", out)
        self.assertIn("30.519", out)
        self.assertNotIn("δ", out)
        self.assertNotIn("<th>n</th>", out)

    def test_even_series_keeps_n_and_defect(self):
        out = run_js("renderRydberg(sp)", sp=fixture("88Sr.json"))
        self.assertIn("<th>n</th>", out)
        self.assertIn("δ", out)

    def test_empty_sections_show_their_recorded_reason(self):
        sp = dict(fixture("87Rb.json"), levels=[], transitions=[], rydberg=[], section_omitted={
            "levels": "no low-lying level set: species has no quantum-defect data",
            "transitions": "no transitions: the low-lying level set is empty",
            "rydberg": "no Rydberg series: they are built on the low-lying level set, which is empty",
        })
        out = run_js("renderSpecies(sp)", sp=sp)
        for why in sp["section_omitted"].values():
            self.assertIn(why, out)

    def test_ion_rydberg_message_unchanged_without_reason(self):
        out = run_js("renderSpecies(sp)", sp=fixture("40Cap.json"))
        self.assertIn("Ions get levels", out)

    def test_old_schema_renders_empty_state(self):
        empty = run_js("EMPTY_STATE")
        self.assertTrue(empty)
        self.assertEqual(run_js("catalogError(c)", c=fixture("old_catalog.json")), empty)
        self.assertEqual(run_js("String(catalogError(c))", c=fixture("catalog.json")), "null")
        self.assertIn(empty, run_js("renderSpecies(sp)", sp=fixture("old_87Rb.json")))

    def test_catalog_hash_resolution_handles_ions(self):
        species = [{"species": "40Ca"}, {"species": "40Ca+"}, {"species": "87Rb"}]
        self.assertEqual(run_js("resolveCatalogHash('#40Ca+', sp)", sp=species), "40Ca+")
        self.assertEqual(run_js("resolveCatalogHash('#40Ca%2B', sp)", sp=species), "40Ca+")
        self.assertEqual(run_js("resolveCatalogHash('#Ca+', sp)", sp=species), "40Ca+")
        self.assertEqual(run_js("resolveCatalogHash('#Rb', sp)", sp=species), "87Rb")
        self.assertEqual(run_js("elementCardOf('40Ca+')"), "Ca+")
        self.assertEqual(run_js("elementCardOf('87Rb')"), "Rb")


@unittest.skipUnless(shutil.which("node"), "node not installed")
class RenderCompareTest(unittest.TestCase):
    def test_columns_and_values(self):
        cat = fixture("catalog.json")
        out = run_js("renderCompare(rows)", rows=cat["species"])
        for s in ("Ground α₀(0)", "Tune-out / magic λ", "Principal-line", "Lowest-P lifetime", "C₆",
                  "790.026(2)", "87Rb", "40Ca+"):
            self.assertIn(s, out)
        self.assertEqual(out.count("<tr"), len(cat["species"]) + 1)

    def test_null_field_renders_dash(self):
        cat = fixture("catalog.json")
        ba = [s for s in cat["species"] if s["species"] == "138Ba"]
        out = run_js("renderCompare(rows)", rows=ba)
        self.assertIn("—", out)


class MissingCsvTest(unittest.TestCase):
    def test_reports_missing_data_sheet_files(self):
        sys.path.insert(0, str(ROOT))
        from pages.build import missing_catalog_csvs

        d = Path(tempfile.mkdtemp(prefix="fugu-cat-csv-"))
        (d / "catalog.json").write_text(json.dumps({"schema": "datasheet-v1", "species": [{"file": "40Cap.json"}]}))
        for name in ("40Cap.json", "40Cap-levels.csv", "40Cap-transitions.csv", "40Cap-polarizability.csv"):
            (d / name).write_text("x")
        self.assertEqual(missing_catalog_csvs(d), ["40Cap-rydberg.csv"])
        (d / "40Cap-rydberg.csv").write_text("x")
        self.assertEqual(missing_catalog_csvs(d), [])


class BuiltCatalogPageTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = Path(tempfile.mkdtemp(prefix="fugu-cat-test-"))
        docs = tmp / "docs"
        docs.mkdir()
        for name in ("fugu-manual.pdf", "fugu-tutorial.pdf", "fugu-note.pdf"):
            (docs / name).write_bytes(b"%PDF-1.4\n%%EOF\n")
        out = tmp / "_site"
        cls.proc = subprocess.run(
            [sys.executable, str(ROOT / "pages" / "build.py"), "--docs-dir", str(docs), "--out", str(out), "--no-fugu"],
            cwd=ROOT, capture_output=True, text=True,
        )
        page = out / "catalog" / "index.html"
        cls.html = page.read_text(encoding="utf-8") if page.exists() else ""

    def test_built(self):
        self.assertEqual(self.proc.returncode, 0, self.proc.stderr)
        self.assertTrue(self.html)

    def test_no_qubit_design_words(self):
        for s in ("Raman", "Breit", "MOT", "Coherence", "two_photon", "breit_rabi", "raman_gate", "F&ouml;rster"):
            self.assertNotIn(s, self.html)

    def test_tabs(self):
        for s in ("Levels", "Transitions", "Polarizability", "Rydberg series", "Downloads &amp; CLI"):
            self.assertIn(s, self.html)
        self.assertNotIn('data-tab="wasm"', self.html)
        self.assertIn('href="../cards/"', self.html)
        self.assertIn('href="../cards/"', self.html)
        self.assertIn("#calculator", self.html)


if __name__ == "__main__":
    unittest.main()
