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


if __name__ == "__main__":
    unittest.main()
