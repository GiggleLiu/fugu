"""Rules of the card renderer and the level-diagram library, checked on small inputs."""
import importlib.util
import sys
import unittest
from pathlib import Path

PAGES = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PAGES))
spec = importlib.util.spec_from_file_location("card_render", PAGES / "cards" / "render.py")
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)
import level_diagram as LD  # noqa: E402



def _row(id_, species, mult, L, J, n, value, unc):
    return {"id": id_, "species": species, "quantity": "lifetime", "convention": None, "value": value,
            "uncertainty": unc, "priority_rank": 1, "states": [{"multiplicity": mult, "L": L, "J": J, "F": None, "n": n}],
            "fugu": {"value": value, "uncertainty": None}}


class CardRenderRules(unittest.TestCase):

    def test_value_with_uncertainty_two_digits(self):
        assert R.fmt_value(5.2340, 0.0080) == "5.234 0(80)"
        assert R.fmt_value(1932.0, 35.0) == "1 932(35)"

    def test_fugu_without_uncertainty_never_finer_than_measurement(self):
        assert R.fmt_to_resolution(21.7623456, 0.04) == "21.76"
        assert R.fmt_to_resolution(3459.2894245454081, 1e-10) == "3 459.29"  # six significant digits at most

    def test_frequency_prefix_keeps_number_between_1_and_1000(self):
        v, s, u = R.rescale(3.46000234867e11, 9.6e-1, "kHz")
        assert u == "THz" and 1 <= v < 1000
        assert R.rescale(12.0, 1.0, "ns") == (12.0, 1.0, "ns")

    def test_units_typeset_by_token_rules(self):
        assert R.unit("cm-1") == "cm⁻¹"
        assert R.unit("a0^3") == "a₀³"
        assert R.unit("h mHz/(V/cm)^2 (alpha0/nu6s^7)") == "h mHz/(V/cm)² (α₀/ν6s⁷)"
        assert R.unit("4 pi eps0 x Angstrom^3") == "4πε₀ × Å³"

    def test_labels_terms_and_principal_numbers(self):
        assert R.typeset_label("5s5p 3P1") == "5s5p <sup>3</sup>P<sub>1</sub>"
        assert R.typeset_label("5P3/2") == "5P<sub>3/2</sub>"  # odd digit with half-integer J is n
        assert R.typeset_label("2P3/2") == "<sup>2</sup>P<sub>3/2</sub>"
        assert R.typeset_label("5s2 1S0") == "5s<sup>2</sup> <sup>1</sup>S<sub>0</sub>"
        assert R.typeset_label("|nu_Fc=1=ν, L=2, F=3/2>").startswith("<i>ν</i>D")

    def test_e1_selection_rules(self):
        par = {("1", "S", "0", ""): "even", ("3", "P", "0", ""): "odd", ("3", "P", "1", ""): "odd", ("3", "P", "2", ""): "odd"}
        g = ("1", "S", "0", "")
        assert not R.e1_allowed(g, ("3", "P", "0", ""), par)  # J 0 -> 0
        assert R.e1_allowed(g, ("3", "P", "1", ""), par)
        assert not R.e1_allowed(g, ("3", "P", "2", ""), par)  # dJ = 2


    def test_merge_keeps_multiplicities_apart(self):
        rows = [_row("a", "88Sr", 1, "P", "1", 5, 5.234, 0.008), _row("b", "88Sr", 3, "P", "1", 5, 21.28, 0.04)]
        assert len(R.merge_duplicates(rows)) == 2

    def test_merge_same_state_keeps_most_precise(self):
        rows = [_row("a", "88Sr", 1, "P", "1", 5, 5.22, 0.03), _row("b", "88Sr", 1, "P", "1", 5, 5.234, 0.008)]
        out = R.merge_duplicates(rows)
        assert len(out) == 1 and out[0]["id"] == "b" and len(out[0]["alternates"]) == 1

    def test_isotopes_merge_only_when_values_agree(self):
        a = _row("a", "171Yb", 3, "P", "0", 6, 518.2958, 1e-6)
        b = _row("b", "174Yb", 3, "P", "0", 6, 518.2940, 1e-6)
        c = _row("c", "173Yb", 3, "P", "0", 6, 900.0, 1e-6)
        out = R.merge_duplicates([a, b, c])
        assert sorted(r["id"] for r in out) == ["a", "c"]

    def test_diagram_fans_fine_structure_and_attaches_lines_to_sublevels(self):
        lv = [LD.Level("g", 0.0, 1, 0, "0", "5s^2"), LD.Level("p0", 14317.5, 3, 1, "0", "5s5p"),
              LD.Level("p1", 14504.3, 3, 1, "1", "5s5p"), LD.Level("p2", 14898.5, 3, 1, "2", "5s5p"),
              LD.Level("s", 29038.8, 3, 0, "1", "5s6s")]
        tr = [LD.Transition("g", "p1", 689.4), LD.Transition("p0", "s", 679.3)]
        svg = LD.render(lv, tr, 45932.2)
        assert svg.startswith("<svg") and svg.count('class="fan"') == 3
        assert "689" in svg and "679" in svg and "ionization limit" in svg

    def test_diagram_breaks_axis_when_levels_sit_low(self):
        lv = [LD.Level("g", 0.0, 2, 0, "1/2", "4s"), LD.Level("p", 25191.5, 2, 1, "1/2", "4p"),
              LD.Level("d", 13650.2, 2, 2, "3/2", "3d")]
        svg = LD.render(lv, [], 95751.9)
        assert "95.8k" in svg  # limit labelled above the break

    def test_diagram_uses_css_variables_with_print_fallbacks(self):
        lv = [LD.Level("g", 0.0, 2, 0, "1/2", "5s"), LD.Level("p", 12816.5, 2, 1, "3/2", "5p"),
              LD.Level("s", 20132.5, 2, 0, "1/2", "6s")]
        svg = LD.render(lv, [LD.Transition("g", "p", 780.2)], 33690.8)
        self.assertIn("var(--diag-ink,", svg)
        self.assertIn("var(--diag-bg,", svg)
        self.assertIn("var(--diag-grid,", svg)

    def test_web_fragment_shows_all_rows_links_citations_and_drops_a4_print(self):
        card = {
            "freeze_id": "test-freeze",
            "header": {
                "species": "Rb", "symbol": "Rb", "name": "Rubidium", "Z": 37, "charge": 0,
                "standard_atomic_weight": 85.468, "value_count": 10, "paper_count": 2,
                "ground_state": {"multiplicity": 2, "L": "S", "J": "1/2", "configuration": [{"n": 5, "orbital": "s", "occupation": 1}]},
                "isotopes": [{"A": 87, "abundance_percent": {"value": 27.83}, "spin": {"value": "3/2"}}],
            },
            "diagram": {"levels": [], "transitions": []},
            "sources": [
                {"number": 1, "citation": "Steck 2025", "identifier": "arXiv:0807.1438v1"},
                {"number": 2, "citation": "Doe 2020", "identifier": "doi:10.1103/PhysRevA.100.052507"},
            ],
            "sections": [
                {
                    "id": "hyperfine",
                    "rows": [
                        {"id": f"r{i}", "species": "87Rb", "quantity": "hyperfine_constant", "value": float(i + 1),
                         "uncertainty": 0.01, "unit": "MHz", "priority_rank": i, "source_number": 1,
                         "convention": "magnetic dipole constant A",
                         "states": [{"multiplicity": 2, "L": "S", "J": "1/2", "n": 5 + i}],
                         "fugu": {"value": float(i + 1), "uncertainty": 0.1, "unit": "MHz", "method": ["hyperfine_rpa"]}}
                        for i in range(5)
                    ],
                    "groups": [],
                },
                {
                    "id": "trapping",
                    "rows": [
                        {"id": "t1", "species": "87Rb", "quantity": "tuneout_wavelength", "value": 790.032,
                         "uncertainty": 0.001, "unit": "nm", "priority_rank": 1, "source_number": 2,
                         "states": [{"multiplicity": 2, "L": "S", "J": "1/2", "n": 5}],
                         "fugu": {"value": None, "uncertainty": None, "unit": None, "flag": "not computed", "method": []}},
                    ],
                    "groups": [],
                },
            ],
        }
        styles, content, scripts = R.web_fragment(
            card,
            catalog_species=["85Rb", "87Rb"],
            prev_species="K",
            next_species="Cs",
            calculator_html='<section id="calculator"></section>',
            atom_meta=[{"species": "87Rb", "class": "alkali", "core": "[Kr]", "ip_cm": 33690.80, "ground_hfs_ghz": 6.83468}],
        )
        self.assertNotIn("@media print", styles)
        self.assertNotIn("Print A4", content)
        self.assertNotIn("data-expand-section", content)
        self.assertNotIn("refs-fold", content)
        self.assertIn('href="index.html"', content)
        self.assertIn('href="K.html"', content)
        self.assertIn('href="Cs.html"', content)
        self.assertIn('href="Rb.card.json"', content)
        self.assertIn('href="../catalog/#85Rb"', content)
        self.assertIn('href="../catalog/#87Rb"', content)
        self.assertIn('href="#calculator"', content)
        self.assertIn('id="calculator"', content)
        # All 5 hyperfine rows shown directly (no hidden table truncation)
        self.assertEqual(content.count('data-row="1"'), 6)
        # Citations link directly to numbered #ref-k items with clickable external links
        self.assertIn('href="#ref-1"', content)
        self.assertIn('href="#ref-2"', content)
        self.assertIn('<li id="ref-1">', content)
        self.assertIn('<li id="ref-2">', content)
        self.assertIn('href="https://arxiv.org/abs/0807.1438v1"', content)
        self.assertIn('href="https://doi.org/10.1103/PhysRevA.100.052507"', content)
        # Trapping section has no fugu values, so it renders a clean 2-column table without an empty fugu column
        trapping_html = content.split('id="sec-trapping"', 1)[1].split("</section>", 1)[0]
        self.assertIn("is-2col", trapping_html)
        self.assertNotIn('<th class="col-fugu">', trapping_html)
        # Calculator appears before the long experimental reference tables
        self.assertLess(content.index('id="calculator"'), content.index('id="measured-data"'))
        # Filter script present without lazy .card.json expand fetch
        self.assertIn("ref-filter", scripts)
        self.assertNotIn("Rb.card.json", scripts)

    def test_fmt_web_value_rounds_ultra_precise_numbers_and_keeps_exact_hover(self):
        disp, exact = R.fmt_web_value(446.78959610940, 8.0e-10)
        self.assertEqual(disp, "446.7896")
        self.assertIsNotNone(exact)
        self.assertNotIn("\u2009", disp)
        self.assertNotIn("\u2009", exact)
        self.assertIn("(80)", exact)
        short_disp, short_exact = R.fmt_web_value(5.2340, 0.0080)
        self.assertEqual(short_disp, "5.2340(80)")
        self.assertIsNone(short_exact)

    def test_web_fragment_moves_fugu_methods_to_hover_tooltips_and_omits_rydberg_section(self):
        card = {
            "freeze_id": "test-freeze",
            "header": {
                "species": "Rb", "symbol": "Rb", "name": "Rubidium", "Z": 37, "charge": 0,
                "standard_atomic_weight": 85.468, "value_count": 10, "paper_count": 2,
                "ground_state": {"multiplicity": 2, "L": "S", "J": "1/2", "configuration": [{"n": 5, "orbital": "s", "occupation": 1}]},
                "isotopes": [],
            },
            "diagram": {"levels": [], "transitions": []},
            "sources": [{"number": 1, "citation": "Steck 2025"}],
            "sections": [
                {
                    "id": "hyperfine",
                    "rows": [{
                        "id": "r1", "species": "87Rb", "quantity": "hyperfine_constant",
                        "value": 3417.3413054521546, "uncertainty": 1.5e-10, "unit": "MHz",
                        "priority_rank": 1, "source_number": 1,
                        "states": [{"multiplicity": 2, "L": "S", "J": "1/2", "n": 5}],
                        "fugu": {"value": 3459.29, "uncertainty": None, "unit": "MHz", "method": ["hyperfine_rpa"]},
                    }],
                    "groups": [],
                },
                {"id": "rydberg", "rows": [], "groups": [{"series_label": "nS", "count": 50, "quantity": "level_energy"}]},
            ],
        }
        _, content, _ = R.web_fragment(card, catalog_species=["87Rb"])
        self.assertNotIn('data-section="rydberg"', content)
        self.assertNotIn('<span class="m">fugu (', content)
        self.assertIn("data-tip=", content)
        self.assertIn("3.417341", content)

    def test_source_link_extracts_doi_arxiv_and_url(self):
        self.assertEqual(
            R.source_link({"identifier": "arXiv:1103.6221v2"}),
            ("arXiv:1103.6221v2", "https://arxiv.org/abs/1103.6221v2"),
        )
        self.assertEqual(
            R.source_link({"identifier": "doi:10.1103/PhysRevA.53.604 (author copy)"}),
            ("doi:10.1103/PhysRevA.53.604", "https://doi.org/10.1103/PhysRevA.53.604"),
        )
        self.assertEqual(
            R.source_link({"identifier": "BIPM preprint: https://bipm.org/doc.pdf)"}),
            ("source", "https://bipm.org/doc.pdf"),
        )
        self.assertIsNone(R.source_link({"identifier": "Local scan", "citation": "Smith 1999"}))

    def test_typesetting_helpers_and_restrained_diagram_palette(self):
        self.assertEqual(R._core_html("[Xe]4f14.6s+"), "[Xe] 4f<sup>14</sup> 6s<sup>+</sup>")
        self.assertEqual(R._iso_col_html("87Rb / 85Rb"), "<sup>87</sup>Rb / <sup>85</sup>Rb")
        self.assertEqual(R._fmt_abundance(0.004), "0.004%")
        self.assertEqual(R._fmt_abundance(27.83), "27.83%")
        self.assertEqual(LD.wavelength_color(461.0, style="solid"), "var(--diag-tr,#1f6f5e)")
        self.assertEqual(LD.wavelength_color(698.0, style="dashed"), "var(--diag-tr-weak,#6c7a75)")


if __name__ == "__main__":
    unittest.main()
