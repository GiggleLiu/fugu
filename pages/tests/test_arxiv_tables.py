"""Text-only arXiv table extraction and comparison."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools import arxiv_tables


REPO = Path(__file__).resolve().parents[2]


class ArxivTablesTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "paper"
        self.root.mkdir()

    def write(self, name, text):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def extract(self, text):
        self.write("main.tex", text)
        return arxiv_tables.extract(self.root)

    def test_exact_numeric_strings(self):
        examples = [
            ("35 009.813 971 0(22)", "35 009.813 971 0(22)", "35009.8139710", "0.0000022"),
            (r"$1.713\,926~26(9)$", "1.713 926 26(9)", "1.71392626", "0.00000009"),
            (r"$-1.026\ 91(24)$", "-1.026 91(24)", "-1.02691", "0.00024"),
            ("56(4)", "56(4)", "56", "4"),
            ("3.37065", "3.37065", "3.37065", None),
            (r"$1.2 \times 10^{-3}$", "1.2 × 10^-3", "0.0012", None),
            (r"6.10 $\pm$ 0.09", "6.10 ± 0.09", "6.10", "0.09"),
            (r"\num{-295.60+-0.07}", "-295.60+-0.07", "-295.60", "0.07"),
            (r"\num{-109(2)e1}", "-109(2)e1", "-1090", "20"),
            (r"$(1.20 \pm 0.03) \times 10^{-2}$", "(1.20 ± 0.03) × 10^-2", "0.0120", "0.0003"),
            ("1.23456789012345678901234567890123(7)",
             "1.23456789012345678901234567890123(7)",
             "1.23456789012345678901234567890123", "0.00000000000000000000000000000007"),
        ]
        rows = r" \\".join(source for source, *_ in examples)
        table, = self.extract(r"\begin{table}\caption{Numbers}\begin{tabular}{S}"
                              + rows + r"\end{tabular}\end{table}")
        self.assertEqual(len(table["rows"]), len(examples))
        for (raw, printed, value, sigma), (cell,) in zip(examples, table["rows"]):
            with self.subTest(raw=raw):
                self.assertEqual((cell["printed"], cell["value"], cell["uncertainty"]),
                                 (printed, value, sigma))

    def test_structure_spans_rules_and_math_ampersands(self):
        table, = self.extract(r"""
\begin{table*}
\caption[Short]{Full \textit{caption} \label{t:one}}
\begin{ruledtabular}
\begin{tabular}{l S[table-format=2.4]c}
\toprule
\multirow{2}{*}{Level} & \multicolumn{2}{c}{Measurements} \\
 & First & Second \\ \midrule
$A&B$ & 12.0(3) & \(C\&D\) \\
$\begin{matrix}a&b\\c&d\end{matrix}$ & 4(1) & \\
\bottomrule
\end{tabular}
\end{ruledtabular}
\end{table*}
""")
        self.assertEqual((table["label"], table["caption"]), ("t:one", "Full caption"))
        headers = table["header_rows"]
        self.assertEqual([[cell["printed"] for cell in row] for row in headers],
                         [["Level", "Measurements"], ["", "First", "Second"]])
        self.assertEqual(headers[0][0]["rowspan"], 2)
        self.assertEqual(headers[0][1]["colspan"], 2)
        self.assertEqual([cell["column"] for cell in headers[1]], [1, 2, 3])
        self.assertEqual([[cell["printed"] for cell in row] for row in table["rows"]],
                         [["A&B", "12.0(3)", "C&D"], ["a&b c&d", "4(1)", ""]])

    def test_numeric_references_preserve_footnote_markers(self):
        table, = self.extract(r"""
\begin{table}\caption{Shift}\begin{tabular}{SS}
64.0916080 & 12.9(6)$^a$ \\
65.6785389 & -4.7(6)\textsuperscript{b}
\end{tabular}\end{table}
""")
        cells = [row[1] for row in table["rows"]]
        self.assertEqual([c["printed"] for c in cells], ["12.9(6)^a", "-4.7(6)^b"])
        self.assertEqual([(c["value"], c["uncertainty"]) for c in cells],
                         [("12.9", "0.6"), ("-4.7", "0.6")])

    def test_revtex_colrule_marks_numbered_columns(self):
        table, = self.extract(r"""
\begin{table}\caption{Channels}\begin{ruledtabular}\begin{tabular}{lcc}
Channel & 1 & 2 \\ \colrule
Threshold & 23.46 & 25.70 \\ \colrule
Rotation & 0.32 & 0.67
\end{tabular}\end{ruledtabular}\end{table}
""")
        self.assertEqual([[c["printed"] for c in row] for row in table["header_rows"]],
                         [["Channel", "1", "2"]])
        self.assertEqual([[c["printed"] for c in row] for row in table["rows"]],
                         [["Threshold", "23.46", "25.70"], ["Rotation", "0.32", "0.67"]])

    def test_unruled_grid_infers_text_header_before_numbers(self):
        table, = self.extract(r"""
\begin{table}\caption{Shifts}\begin{tabular}{lS}
State & Shift \\
Ground & 0.7(1) \\
Excited & 3.1(4)
\end{tabular}\end{table}
""")
        self.assertEqual([[c["printed"] for c in row] for row in table["header_rows"]],
                         [["State", "Shift"]])
        self.assertEqual([row[1]["value"] for row in table["rows"]], ["0.7", "3.1"])

    def test_systematic_and_statistical_digits_are_kept_separately(self):
        table, = self.extract(r"""
\begin{table}\caption{Energy}\begin{tabular}{S}
\num{35009.8139710(22)}$_\mathrm{sys}$(3)$_\mathrm{stat}$\,\si{\per\cm}
\end{tabular}\end{table}
""")
        (cell,), = table["rows"]
        self.assertEqual(cell["value"], "35009.8139710")
        self.assertEqual(cell["uncertainty_components"],
                         [{"value": "0.0000022", "label": "sys"},
                          {"value": "0.0000003", "label": "stat"}])

    def test_longtable_headers_and_numbering(self):
        tables = self.extract(r"""
\documentclass{revtex4-2}
\begin{document}
\begin{table}\caption{Main}\begin{tabular}{c}1\end{tabular}\end{table}
\appendix
\begin{table}\caption{Appendix}\begin{tabular}{c}2\end{tabular}\end{table}
\setcounter{table}{9}
\renewcommand\thetable{S\arabic{table}}
\begin{longtable*}[c]{l S[table-format=3.2]}
\caption{Supplement}\label{tab:s10} \\
\hline\\ [-5pt] Heading & Value \\ \hline
\endfirsthead
Heading & Value continued \\
\endhead
\multicolumn{2}{c}{Continued} \\ \endfoot
\hline \endlastfoot
label & 12.34(5) \\
\end{longtable*}
\begin{longtable}{c} \caption{Next} \\ \toprule
Value \\ \midrule 1(1) \\ \end{longtable}
\end{document}
""")
        self.assertEqual([table["number"] for table in tables], ["I", "II", "S10", "S11"])
        self.assertEqual(tables[2]["label"], "tab:s10")
        self.assertEqual([[c["printed"] for c in row] for row in tables[2]["header_rows"]],
                         [["Heading", "Value"]])
        self.assertEqual([c["printed"] for c in tables[2]["rows"][0]], ["label", "12.34(5)"])
        self.assertEqual(len(tables[2]["rows"]), 1)
        self.assertEqual(tables[3]["rows"][0][0]["value"], "1")

    def test_bottom_caption_and_single_token_math_accents(self):
        table, = self.extract(r"""
\begin{longtable}{lS}
Channel & Threshold \\ \hline
$\bar\alpha$ & 42.5(3) \\
\caption{Threshold for $\tilde\nu$}\label{t:threshold} \\
\end{longtable}
""")
        self.assertEqual((table["number"], table["label"], table["caption"]),
                         ("I", "t:threshold", "Threshold for ν̃"))
        self.assertEqual([[cell["printed"] for cell in row] for row in table["rows"]],
                         [["ᾱ", "42.5(3)"]])

    def test_includes_stay_inside_root_and_follow_document_order(self):
        template = r"\begin{table}\caption{%s}\begin{tabular}{c}1\end{tabular}\end{table}"
        outside = self.root.parent / "outside.tex"
        outside.write_text(template % "outside", encoding="utf-8")
        (self.root / "alias.tex").symlink_to(outside)
        self.write("chapter/part.tex", template % "part" + r"\input{nested}")
        self.write("chapter/nested.tex", template % "nested" + r"\input{part}")
        self.write("tail.tex", template % "tail")
        tables = self.extract(r"""
\documentclass{article}
\begin{document}
% \input{tail}
\input{../outside}
\input{alias}
\include{chapter/part}
\input tail.tex
\end{document}
""" + template % "after end")
        self.assertEqual([table["caption"] for table in tables], ["part", "nested", "tail"])
        self.assertEqual([table["number"] for table in tables], ["1", "2", "3"])

    def test_compare_uses_printed_digits_and_reports_coverage(self):
        tables = self.extract(r"""
\begin{table}\caption{Measured}\begin{tabular}{cc}
label & result \\ \hline
a & 1.234567890123456789001(2) \\
b & 8.2(1)
\end{tabular}\end{table}
\begin{table}\caption{Other}\begin{tabular}{c} 9(2) \end{tabular}\end{table}
""")
        def row(row_id, printed, locator, identifier="arXiv:1234.56789v2"):
            return {"id": row_id, "printed": printed, "sigma_printed": None,
                    "value": 0, "sigma": 0,
                    "source": {"identifier": identifier, "locator": locator}}

        rows = [
            row("match", "1.234 567 890 123 456 789 001(2) MHz", "Table I"),
            row("different", "1.234567890123456789002(2) MHz", "Table I"),
            row("mislocated", "9(2) MHz", "Table I"),
            row("text", "9(2) MHz", "Sec. II text"),
            row("figure", "9(2) MHz", "Fig. 2"),
            row("equation", "9(2) MHz", "Equation 3"),
            row("other paper", "8.2(1)", "Table I", "arXiv:1234.567890"),
        ]
        result = arxiv_tables.compare(tables, rows, "1234.56789")
        self.assertEqual((result["in_scope"], result["matched"], result["out_of_scope"]), (3, 1, 3))
        self.assertEqual([miss["id"] for miss in result["unmatched"]], ["different", "mislocated"])
        self.assertEqual(result["unmatched"][0]["nearest"][0]["printed"], "1.234567890123456789001(2)")
        self.assertEqual(result["unmatched"][1]["elsewhere"][0]["table"], "II")
        self.assertEqual([table["count"] for table in result["uncovered"]], [1, 1])
        self.assertEqual(result["uncovered"][0]["examples"][0]["printed"], "8.2(1)")

    def test_coverage_uses_locator_to_distinguish_repeated_numbers(self):
        tables = self.extract(r"""
\begin{table}\caption{Factors}\begin{tabular}{SS}
Level & Factor \\ \hline
72.8677352 & 2.05(2) \\
93.9743364 & 2.05(2)
\end{tabular}\end{table}
""")
        rows = [{"id": "one-reading", "printed": "2.05(2)", "sigma_printed": None,
                 "source": {"identifier": "arXiv:1234.56789",
                            "locator": "Table I, row nu_Fc=1 = 72.8677352, column Factor"}}]
        result = arxiv_tables.compare(tables, rows, "1234.56789")
        self.assertEqual(result["matched"], 1)
        uncovered, = result["uncovered"]
        self.assertEqual(uncovered["count"], 1)
        self.assertEqual(uncovered["examples"][0]["context"], ["93.9743364"])

    def test_cli_writes_json_and_markdown(self):
        self.write("main.tex", r"\begin{table}\caption{Example}\begin{tabular}{c}"
                   r"12.3(4)\end{tabular}\end{table}")
        database = self.write("db.json", '{"rows": []}')
        dump, report = self.root / "tables.json", self.root / "compare.md"
        subprocess.run([sys.executable, str(REPO / "tools/arxiv_tables.py"), str(self.root),
                        "--arxiv", "1234.56789", "--compare", str(database),
                        "--output", str(dump), "--report", str(report)], check=True)
        self.assertEqual(json.loads(dump.read_text())["tables"][0]["rows"][0][0]["value"], "12.3")
        self.assertIn("12.3(4)", report.read_text())


class PaperTest(unittest.TestCase):
    def check_paper(self, element, arxiv_id, expected):
        root = os.environ.get("FUGU_ARXIV_SOURCE_DIR")
        if root is None:
            self.skipTest("set FUGU_ARXIV_SOURCE_DIR to the unpacked papers")
        tables = arxiv_tables.extract(Path(root) / arxiv_id)
        database = json.loads((REPO / f"benchmarks/ground_truth/{element}.json").read_text())
        result = arxiv_tables.compare(tables, database["rows"], arxiv_id)
        self.assertEqual((result["in_scope"], result["matched"]), expected)

    def test_potassium(self):
        self.check_paper("K", "1907.02776", (110, 110))

    def test_strontium(self):
        self.check_paper("Sr", "1808.05987", (136, 136))

    def test_ytterbium(self):
        self.check_paper("Yb", "2406.01482", (381, 381))
