import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GENERATOR = ROOT / "tools" / "ground_truth_map.py"


def row(id, **fields):
    return {
        "id": id, "species": "88Sr+", "quantity": "level_energy", "states": ["4D5/2"],
        "unit": "MHz", "kind": "measured", "theory_input": None, "sigma": 1,
        "value": 2000, "conditions": None, "convention": "positive binding energy from the ionization limit",
        "note": None, **fields,
    }


ROWS = [
    row("level"),
    row("ambiguous", states=["4D"]),
    row("theory", kind="theory"),
    row("defined", kind="defined"),
    row("no-sigma", sigma=None),
    row("with-theory", kind="derived", theory_input=True),
    row("derived", kind="derived", theory_input=False, unit="cm^-1"),
    row("unavailable", quantity="hyperfine_constant"),
    row("unknown-zero", convention=None),
    row("bare-isotope", species="Sr+"),
]


class GroundTruthMapTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory(prefix="fugu-ground-truth-map-")
        self.addCleanup(scratch.cleanup)
        root = Path(scratch.name)
        (root / "tools").mkdir()
        self.generator = root / "tools" / GENERATOR.name
        shutil.copyfile(GENERATOR, self.generator)
        (root / "atoms").mkdir()
        for name in ["index.json", "88Sr+.json"]:
            shutil.copyfile(ROOT / "atoms" / name, root / "atoms" / name)
        self.database = root / "benchmarks" / "ground_truth"
        self.database.mkdir(parents=True)
        self.mapping_path = self.database / "Sr+.fugu.json"
        (self.database / "Sr+.json").write_text(
            json.dumps({"element": "Sr+", "rows": ROWS}), encoding="utf-8",
        )

    def generate(self):
        result = subprocess.run(
            [sys.executable, str(self.generator), "Sr+"], capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(self.mapping_path.read_bytes())

    def test_rule_matches_level_state_energy_zero_and_units(self):
        mapping = self.generate()
        self.assertEqual([entry["row"] for entry in mapping["mappings"]], ["derived", "level"])
        entry = mapping["mappings"][1]
        self.assertEqual(entry["cmd"], ["level", "88Sr+", "4D5/2"])
        self.assertEqual(entry["value"], "binding_energy_cm")
        self.assertEqual(entry["sigma"], "uncertainty.binding_energy_cm_unc")
        self.assertEqual(entry["scale"], 29979.2458)
        self.assertTrue(entry["judge"])
        self.assertTrue(entry["require_sigma"])

    def test_unreviewed_and_unavailable_account_for_eligible_rows(self):
        mapping = self.generate()
        self.assertEqual(set(mapping["unreviewed"]), {"ambiguous", "unknown-zero", "bare-isotope"})
        self.assertIn("state", mapping["unreviewed"]["ambiguous"].lower())
        self.assertIn("zero", mapping["unreviewed"]["unknown-zero"])
        self.assertIn("isotope", mapping["unreviewed"]["bare-isotope"].lower())
        self.assertIn("hyperfine_constant", mapping["not_available"])
        self.assertIn("hyperfine", mapping["not_available"]["hyperfine_constant"])

    def test_stable_bytes_and_handwritten_mapping(self):
        manual = {
            "id": "manual", "row": "level", "cmd": ["level", "88Sr+", "4D5/2"],
            "scale": 29979.2458, "sigma": "uncertainty.binding_energy_cm_unc",
            "value": "binding_energy_cm", "class": "level_energy", "basis": "model", "judge": True,
        }
        self.mapping_path.write_text(json.dumps({"mappings": [manual], "skip": {},
                                                "not_available": {}, "unreviewed": {}}))
        mapping = self.generate()
        self.assertEqual([entry for entry in mapping["mappings"] if entry["row"] == "level"], [manual])
        first = self.mapping_path.read_bytes()
        self.generate()
        self.assertEqual(self.mapping_path.read_bytes(), first)

    def test_a_conversion_does_not_judge_a_flagged_source_frequency(self):
        states = ["5S1/2", "5P1/2"]
        first = row("frequency", quantity="transition_frequency", states=states, unit="MHz",
                    note="Do not use this row as a judge until the source is clarified.",
                    source={"identifier": "test-source", "locator": "Table 1, row 'Frequency'"})
        converted = row("converted", quantity="other:transition_energy", states=states, unit="eV",
                        kind="derived", theory_input=False, note="photon energy h nu from the frequency of Table 1",
                        source={"identifier": "test-source", "locator": "Table 1, row 'Transition Energy'"})
        (self.database / "Sr+.json").write_text(
            json.dumps({"element": "Sr+", "rows": [first, converted, *ROWS[2:]]}), encoding="utf-8",
        )
        mapping = self.generate()
        self.assertNotIn("converted", {entry["row"] for entry in mapping["mappings"]})
        self.assertIn("frequency", mapping["unreviewed"]["converted"])
