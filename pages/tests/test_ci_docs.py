"""The release PDFs must build without solver captures or benchmarks."""

import json
import re
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from tools import make_tutorial

ROOT = Path(__file__).resolve().parents[2]


class TestCiDocs(unittest.TestCase):
    def test_tutorial_command_list_covers_every_example_without_a_solver(self):
        with patch.object(sys, "argv", ["make_tutorial.py", "--commands-only"]), \
                patch("subprocess.run", side_effect=AssertionError("unexpected solver run")), \
                patch("builtins.print") as output:
            make_tutorial.main()
        output.assert_called_once()
        commands = json.loads(output.call_args.args[0])
        tutorial = (ROOT / "docs/tutorial.typ").read_text()
        self.assertEqual(set(commands), set(re.findall(r'#out\("([^"]+)"', tutorial)))
        self.assertEqual(len(commands), len(make_tutorial.COMMANDS))
        self.assertTrue(all(command.startswith("fugu ") for command in commands.values()))

    def test_release_docs_only_query_cli_metadata(self):
        commands = subprocess.check_output(["make", "-n", "docs-ci"], cwd=ROOT, text=True)
        cli = [line.split(">")[0].strip() for line in commands.splitlines() if "target/release/fugu " in line]
        self.assertEqual(cli, ["./target/release/fugu reference"])
        self.assertIn("tools/make_tutorial.py --commands-only", commands)
        for pdf in ("manual", "tutorial", "note"):
            self.assertIn(f"fugu-{pdf}.pdf", commands)
