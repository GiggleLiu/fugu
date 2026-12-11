"""Hand-transcribed state expectations from the frozen database."""
import json
from collections import Counter
from pathlib import Path
import unittest

from tools.state_labels import parse_state, coverage

GT = Path(__file__).resolve().parents[2] / "benchmarks/ground_truth"
DATABASES = sorted(json.loads((GT / "MANIFEST.json").read_text())["files"])

# Cases are shared by files. Columns are source label, core, configuration, n, ν,
# outer l, multiplicity, L, J and F. A dash denotes an absent field.
CASES = """\
5s5p 3P1;-;5s5p;5;-;1;3;P;1;-
5s2 1S0;-;5s2;5;-;0;1;S;0;-
4 2P3/2;-;4p;4;-;1;2;P;3/2;-
5^2P3/2;-;5p;5;-;1;2;P;3/2;-
36d5/2;-;36d;36;-;2;2;D;5/2;-
37p3/2;-;37p;37;-;1;2;P;3/2;-
(3s3p) 3P2;-;3s3p;3;-;1;3;P;2;-
6S1/2 F=3;-;6s;6;-;0;2;S;1/2;3
2P1/2 F'=3/2;-;-;-;-;-;2;P;1/2;3/2
5s60d 3D1 F=7/2;-;5s60d;60;-;2;3;D;1;7/2
|nu_Fc=1=61.6834680, L=0, F=1/2>;-;-;-;61.683468;0;-;S;-;1/2
171Yb 6s13p P F=3/2;-;6s13p;13;-;1;-;P;-;3/2
Ba+ 6s 2S1/2;Ba+;6s;6;-;0;2;S;1/2;-
2D5/2;-;-;-;-;-;2;D;5/2;-
1D[3/2]3/2 |F=2>;-;-;-;-;-;1;D;3/2;2
nS1/2;-;ns;-;-;0;2;S;1/2;-
nD5/2;-;nd;-;-;2;2;D;5/2;-
6P1/2;-;6p;6;-;1;2;P;1/2;-
5D3/2;-;5d;5;-;2;2;D;3/2;-
6S1/2;-;6s;6;-;0;2;S;1/2;-
6 2P1/2;-;6p;6;-;1;2;P;1/2;-
6 2S1/2;-;6s;6;-;0;2;S;1/2;-
5 2D3/2;-;5d;5;-;2;2;D;3/2;-
6s 2S1/2;-;6s;6;-;0;2;S;1/2;-
5d 2D5/2;-;5d;5;-;2;2;D;5/2;-
4F5/2;-;4f;4;-;3;2;F;5/2;-
6s6p 1P1;-;6s6p;6;-;1;1;P;1;-
6s5d 1D2;-;6s5d;5;-;2;1;D;2;-
6s2 1S0;-;6s2;6;-;0;1;S;0;-
6s7s 3S1;-;6s7s;7;-;0;3;S;1;-
5d6p 3D1;-;5d6p;6;-;1;3;D;1;-
6s6p 1P1 F=3/2;-;6s6p;6;-;1;1;P;1;3/2
5d6p 3Do1;-;5d6p;6;-;1;3;D;1;-
5d6p 3D1o;-;5d6p;6;-;1;3;D;1;-
5d2 3F2;-;5d2;5;-;2;3;F;2;-
5d6p 1P1;-;5d6p;6;-;1;1;P;1;-
2p 2P1/2;-;2p;2;-;1;2;P;1/2;-
2p 2P3/2;-;2p;2;-;1;2;P;3/2;-
2s 2S1/2;-;2s;2;-;0;2;S;1/2;-
1s2 2s 2S1/2;-;1s2 2s;2;-;0;2;S;1/2;-
2S1/2;-;-;-;-;-;2;S;1/2;-
2p1/2;-;2p;2;-;1;2;P;1/2;-
2s1/2;-;2s;2;-;0;2;S;1/2;-
4S1/2;-;4s;4;-;0;2;S;1/2;-
3d 2D5/2;-;3d;3;-;2;2;D;5/2;-
4P3/2;-;4p;4;-;1;2;P;3/2;-
4s 2S1/2;-;4s;4;-;0;2;S;1/2;-
3D3/2;-;3d;3;-;2;2;D;3/2;-
4p 2P1/2;-;4p;4;-;1;2;P;1/2;-
4^2S1/2;-;4s;4;-;0;2;S;1/2;-
3^2D3/2;-;3d;3;-;2;2;D;3/2;-
4^2P1/2;-;4p;4;-;1;2;P;1/2;-
Ca2+ limit;Ca2+;-;-;-;-;-;-;-;-
4s4p 3P1;-;4s4p;4;-;1;3;P;1;-
4s2 1S0;-;4s2;4;-;0;1;S;0;-
4s5s 3S1;-;4s5s;5;-;0;3;S;1;-
3d4s 3D1;-;3d4s;4;-;0;3;D;1;-
4sns 1S0;-;4sns;-;-;0;1;S;0;-
4snp 1P1;-;4snp;-;-;1;1;P;1;-
4s2 1S0 (m=0);-;4s2;4;-;0;1;S;0;-
4s4p 3P1 (m=0);-;4s4p;4;-;1;3;P;1;-
4s4p 3P;-;4s4p;4;-;1;3;P;-;-
4s4d 1D2;-;4s4d;4;-;2;1;D;2;-
6p 2P1/2;-;6p;6;-;1;2;P;1/2;-
7s 2S1/2;-;7s;7;-;0;2;S;1/2;-
5d 2D3/2;-;5d;5;-;2;2;D;3/2;-
27p1/2;-;27p;27;-;1;2;P;1/2;-
6s1/2;-;6s;6;-;0;2;S;1/2;-
6s1/2 (center of gravity);-;6s;6;-;0;2;S;1/2;-
21D5/2 (center of gravity);-;21d;21;-;2;2;D;5/2;-
47D5/2;-;47d;47;-;2;2;D;5/2;-
nd5/2 series (delta_0);-;nd;-;-;2;2;D;5/2;-
7P1/2;-;7p;7;-;1;2;P;1/2;-
8d 2D3/2;-;8d;8;-;2;2;D;3/2;-
7S1/2;-;7s;7;-;0;2;S;1/2;-
7p 2P1/2;-;7p;7;-;1;2;P;1/2;-
7p 2P°3/2;-;7p;7;-;1;2;P;3/2;-
22d 2D3/2,5/2;-;22d;22;-;2;2;D;3/2,5/2;-
7D5/2;-;7d;7;-;2;2;D;5/2;-
Fr II 1S0;Fr+;-;-;-;-;1;S;0;-
1S1/2;-;1s;1;-;0;2;S;1/2;-
4D5/2;-;4d;4;-;2;2;D;5/2;-
4P1/2;-;4p;4;-;1;2;P;1/2;-
2P1/2 F=1;-;-;-;-;-;2;P;1/2;1
1S1/2 F=1;-;1s;1;-;0;2;S;1/2;1
4P;-;4p;4;-;1;2;P;-;-
2S1/2 F=0 mF=0;-;-;-;-;-;2;S;1/2;0
6P1/2 F=1 mF=0;-;6p;6;-;1;2;P;1/2;1
3S1/2;-;3s;3;-;0;2;S;1/2;-
22p1/2;-;22p;22;-;1;2;P;1/2;-
4 2S1/2;-;4s;4;-;0;2;S;1/2;-
28S1/2;-;28s;28;-;0;2;S;1/2;-
28S;-;28s;28;-;0;2;S;-;-
30fj;-;30f;30;-;3;2;F;j;-
3 2D3/2;-;3d;3;-;2;2;D;3/2;-
4s1/2;-;4s;4;-;0;2;S;1/2;-
48D3/2;-;48d;48;-;2;2;D;3/2;-
2 2P1/2;-;2p;2;-;1;2;P;1/2;-
2 2S1/2;-;2s;2;-;0;2;S;1/2;-
2p;-;2p;2;-;1;2;P;-;-
2P3/2;-;-;-;-;-;2;P;3/2;-
2S1/2 F=3/2;-;-;-;-;-;2;S;1/2;3/2
2S1/2 F=2;-;-;-;-;-;2;S;1/2;2
2p 2P;-;2p;2;-;1;2;P;-;-
(2p) 2P1/2;-;2p;2;-;1;2;P;1/2;-
3p1/2;-;3p;3;-;1;2;P;1/2;-
3s1/2;-;3s;3;-;0;2;S;1/2;-
3P1/2;-;3p;3;-;1;2;P;1/2;-
3D5/2;-;3d;3;-;2;2;D;5/2;-
3s1/2 (F=3);-;3s;3;-;0;2;S;1/2;3
3p3/2 (F=4);-;3p;3;-;1;2;P;3/2;4
3P3/2;-;3p;3;-;1;2;P;3/2;-
3p3/2;-;3p;3;-;1;2;P;3/2;-
(3s3p) 3P1;-;3s3p;3;-;1;3;P;1;-
3s3p 3P2;-;3s3p;3;-;1;3;P;2;-
3s4s 3S1;-;3s4s;4;-;0;3;S;1;-
(3s4s) 3S1;-;3s4s;4;-;0;3;S;1;-
3s3d 3D3;-;3s3d;3;-;2;3;D;3;-
(3s2) 1S0;-;3s2;3;-;0;1;S;0;-
3s3d 3D;-;3s3d;3;-;2;3;D;-;-
3s2 1S0;-;3s2;3;-;0;1;S;0;-
3P0;-;-;-;-;-;3;P;0;-
3^2P3/2;-;3p;3;-;1;2;P;3/2;-
24P1/2;-;24p;24;-;1;2;P;1/2;-
40S1/2;-;40s;40;-;0;2;S;1/2;-
3p 2P1/2;-;3p;3;-;1;2;P;1/2;-
3^2S1/2;-;3s;3;-;0;2;S;1/2;-
28D;-;28d;28;-;2;2;D;-;-
3s 2S1/2;-;3s;3;-;0;2;S;1/2;-
4f 2F5/2,7/2;-;4f;4;-;3;2;F;5/2,7/2;-
5g 2G7/2,9/2;-;5g;5;-;4;2;G;7/2,9/2;-
nP1/2;-;np;-;-;1;2;P;1/2;-
4^2D3/2;-;4d;4;-;2;2;D;3/2;-
5^2S1/2;-;5s;5;-;0;2;S;1/2;-
5P1/2;-;5p;5;-;1;2;P;1/2;-
5P3/2 (F=3);-;5p;5;-;1;2;P;3/2;3
5S1/2;-;5s;5;-;0;2;S;1/2;-
4d3/2;-;4d;4;-;2;2;D;3/2;-
5S1/2 F=2;-;5s;5;-;0;2;S;1/2;2
19S1/2 (F=2);-;19s;19;-;0;2;S;1/2;2
5P3/2 (F'=3);-;5p;5;-;1;2;P;3/2;3
4d 2D5/2;-;4d;4;-;2;2;D;5/2;-
5p 2P1/2;-;5p;5;-;1;2;P;1/2;-
5s 2S1/2;-;5s;5;-;0;2;S;1/2;-
5 2S1/2;-;5s;5;-;0;2;S;1/2;-
4 2D5/2;-;4d;4;-;2;2;D;5/2;-
5s5p 1P1;-;5s5p;5;-;1;1;P;1;-
5s4d 1D2;-;5s4d;4;-;2;1;D;2;-
5s62f 1F3;-;5s62f;62;-;3;1;F;3;-
5s6s 3S1;-;5s6s;6;-;0;3;S;1;-
5s40s 1S0 F=9/2;-;5s40s;40;-;0;1;S;0;9/2
5s1/2 122g7/2;-;5s122g;122;-;4;-;-;7/2;-
5snd 3D1;-;5snd;-;-;2;3;D;1;-
5s121h;-;5s121h;121;-;5;-;-;-;-
5sns 3S1;-;5sns;-;-;0;3;S;1;-
2D3/2;-;-;-;-;-;2;D;3/2;-
1[1/2]1/2;-;-;-;-;-;1;-;1/2;-
2S1/2 (F=0);-;-;-;-;-;2;S;1/2;0
2F7/2;-;-;-;-;-;2;F;7/2;-
2F7/2 (F=3);-;-;-;-;-;2;F;7/2;3
2D5/2 |F=3>;-;-;-;-;-;2;D;5/2;3
2D3/2 (F=2);-;-;-;-;-;2;D;3/2;2
2D5/2 (F=3, mF=0);-;-;-;-;-;2;D;5/2;3
6s6p 3P1;-;6s6p;6;-;1;3;P;1;-
6s6d 3D1;-;6s6d;6;-;2;3;D;1;-
|nu_Fc=1=26.7220724, L=0, F=1/2>;-;-;-;26.7220724;0;-;S;-;1/2
|nu_Fc=1=39.2817828, l=2, F=5/2>;-;-;-;39.2817828;2;-;-;-;5/2
|nu_Fc=1=37.9288214, l=odd (1 or 3), F=3/2>;-;-;-;37.9288214;-;-;-;-;3/2
6s6p 1P1 F'=5/2;-;6s6p;6;-;1;1;P;1;5/2
6s29f 1F3;-;6s29f;29;-;3;1;F;3;-
5d6s 3D1;-;5d6s;6;-;0;3;D;1;-
4f13 5d6s2 (J = 2);-;4f13 5d6s2;6;-;0;-;-;2;-
6snd 1D2;-;6snd;-;-;2;1;D;2;-
"""


class StateLabelsTest(unittest.TestCase):
    def test_expected_fields(self):
        for line in CASES.splitlines():
            raw, core, conf, n, nu, l, mult, term, j, f = line.split(";")
            def optional(value, convert=str):
                return None if value == "-" else convert(value)
            with self.subTest(label=raw):
                state = parse_state(raw)
                self.assertIsNotNone(state)
                configuration = "".join(
                    f"{shell.n if shell.n is not None else 'n'}{shell.orbital}"
                    + (str(shell.occupation) if shell.occupation != 1 else "")
                    for shell in state.configuration
                ) or None
                self.assertEqual(
                    (state.core, configuration, state.n, state.nu, state.l,
                     state.multiplicity, state.L, state.J, state.F),
                    (optional(core), optional(conf.replace(" ", "")), optional(n, int), optional(nu, float),
                     optional(l, int), optional(mult, int), optional(term), optional(j),
                     optional(f)),
                )

    def test_frozen_case_provenance_and_per_file_sample_size(self):
        cases = {line.split(";")[0] for line in CASES.splitlines()}
        seen = set()
        for filename in DATABASES:
            counts = Counter(label for row in json.loads((GT / filename).read_text())["rows"]
                             for label in row["states"])
            samples = cases & counts.keys()
            with self.subTest(file=filename):
                # Be+ has only seven distinct spellings. Repeated occurrences are real fixtures.
                self.assertGreaterEqual(sum(counts[label] for label in samples), 10)
                self.assertGreaterEqual(len(samples), min(10, len(counts)))
            seen.update(samples)
        self.assertEqual(cases - seen, set())

    def test_no_recurring_frozen_label_pattern_is_unparsed(self):
        patterns = Counter()
        for filename in DATABASES:
            rows = json.loads((GT / filename).read_text())["rows"]
            _, total, missed = coverage(rows, ground_n=1 if filename == "H.json" else None)
            self.assertEqual(total, len(rows))
            patterns.update(missed)
        self.assertFalse({label: count for label, count in patterns.items() if count > 5})

    def test_extended_database_notation(self):
        self.assertEqual(parse_state("28D").n, 28)
        self.assertEqual(parse_state("delta0").qualifier, "delta0")
        self.assertEqual(parse_state("6s 2S1/2 limit (Yb+ ground state)").core, "Yb+")
        self.assertEqual(parse_state("5sng7/2").J, "7/2")
        core = parse_state("Cs+ ion core ground state, effective dipole (adiabatic)")
        self.assertEqual((core.core, core.qualifier), ("Cs+", "ion core ground state, effective dipole (adiabatic)"))
        self.assertEqual(parse_state("Rb+ core (dipole)").core, "Rb+")
        self.assertEqual(parse_state("52C (n=52, l=|m|=51)").l, 51)
        self.assertEqual(parse_state("3d2 D5/2").configuration[0].occupation, 1)
        self.assertEqual(parse_state("3d2 D5/2").multiplicity, 2)
        self.assertEqual(parse_state("5s5p 3P1 |0_B>").J, "1")

    def test_context_and_composite_states(self):
        self.assertEqual(parse_state("2S1/2", ground_n=1).n, 2)
        self.assertIsNone(parse_state("2D5/2", ground_n=5).n)
        state = parse_state("59D3/2 mJ=3/2 + 59D3/2 mJ=3/2")
        self.assertEqual([part.n for part in state.components], [59, 59])
        self.assertEqual(state.relation, "pair")
        self.assertEqual(state.components[0].qualifier, "mJ=3/2")
        self.assertEqual(parse_state("25s1/2 + 26s1/2").components[1].n, 26)
        self.assertEqual(parse_state("5s 2S1/2-5p 2P1/2").relation, "transition")
        self.assertIsNone(parse_state("unidentified emission"))

    def test_occupation_parity_and_jk(self):
        self.assertEqual(parse_state("5s2 1S0").configuration[0].occupation, 2)
        self.assertEqual(parse_state("5s2 1S0").parity, "even")
        self.assertEqual(parse_state("5s5p 3P1").parity, "odd")
        self.assertEqual(parse_state("1D[3/2]3/2 |F=2>").K, "3/2")
        self.assertEqual(parse_state("1[1/2]1/2").K, "1/2")
        self.assertEqual(parse_state("171Yb 6s13p P F=3/2").isotope, "171Yb")
        self.assertEqual(parse_state("|nu_Fc=1=37.9288214, l=odd (1 or 3), F=3/2>").parity, "odd")
        self.assertIsNone(parse_state("2D5/2").parity)

    def test_coverage_counts_rows_and_distinct_missed_patterns(self):
        rows = [
            {"kind": "measured", "states": ["4s 2S1/2", "unknown state"]},
            {"kind": "derived", "states": ["unknown state", "unknown state"]},
            {"kind": "derived", "states": ["5^2P3/2"]},
            {"kind": "theory", "states": ["invalid"]},
        ]
        self.assertEqual(coverage(rows), (1, 4, {"unknown state": 2, "invalid": 1}))
