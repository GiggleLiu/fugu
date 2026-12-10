import json
from copy import deepcopy
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from tools import build_atoms_db


class BuildAtomsDbTests(unittest.TestCase):
    def test_make_check_runs_catalog_check(self):
        result = subprocess.run(
            ["make", "-n", "check"], cwd=build_atoms_db.ROOT,
            capture_output=True, text=True, check=True,
        )
        self.assertIn("tools/build_atoms_db.py --check", result.stdout)

    def test_series_schema_allows_variable_lengths_but_rejects_empty(self):
        canonical = json.loads(build_atoms_db.CANONICAL_DB.read_text())
        record = deepcopy(next(a for a in canonical["species"] if a.get("quantum_defects")))
        series = record["quantum_defects"]["series"]
        key = next(iter(series))
        for terms in ([1.0], [1.0] * 7):
            series[key] = terms
            build_atoms_db.validate_record(record)
        series[key] = []
        with self.assertRaisesRegex(ValueError, "nonempty"):
            build_atoms_db.validate_record(record)

    def test_check_rejects_one_changed_digit(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            shutil.copytree(build_atoms_db.ATOMS_DIR, root / "atoms")
            script = root / "tools" / "build_atoms_db.py"
            script.parent.mkdir()
            shutil.copyfile(build_atoms_db.__file__, script)
            args = [sys.executable, str(script), "--check"]
            subprocess.run(args, capture_output=True, check=True)

            atom = next(p for p in sorted((root / "atoms").glob("*.json"))
                        if p.name not in {"index.json", "nuclear.json"})
            atom.write_text(atom.read_text().replace('"schema_version": 2', '"schema_version": 3', 1))
            result = subprocess.run(args, capture_output=True, text=True)
            self.assertEqual(result.returncode, 1)
            self.assertIn(atom.name, result.stderr)
