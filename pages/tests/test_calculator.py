"""Unit tests for the pure JS helpers in pages/calculator.html."""

import json
import re
import shutil
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CALC_PATH = ROOT / "pages" / "calculator.html"
SPECIES = [
    {"species": "87Rb", "class": "alkali", "z_net": 1, "n_s": 5, "n_p": 5, "has_hfs": True, "has_clock_pol": False, "core_file": "cores/core_v2_z37_n175_r55.json"},
    {"species": "88Sr", "class": "divalent", "z_net": 1, "n_s": 5, "n_p": 5, "has_hfs": False, "has_clock_pol": True, "core_file": None},
    {"species": "40Ca", "class": "divalent", "z_net": 1, "n_s": 4, "n_p": 4, "has_hfs": False, "has_clock_pol": False, "core_file": None},
    {"species": "40Ca+", "class": "ion", "z_net": 2, "n_s": 4, "n_p": 4, "has_hfs": False, "has_clock_pol": False, "core_file": "cores/core_v2_z20_zn2_n175_r55.json"},
]


def run_calc_js(expr: str, **data) -> str:
    raw = CALC_PATH.read_text(encoding="utf-8")
    m = re.search(r"// BEGIN calc-helpers\n(.*?)// END calc-helpers\n", raw, re.S)
    assert m, "calc-helpers block not found"
    consts = "".join(f"const {k} = {json.dumps(v)};\n" for k, v in data.items())
    js = m.group(1) + "\n" + consts + f"process.stdout.write(String({expr}));"
    return subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout


@unittest.skipUnless(shutil.which("node"), "node not installed")
class CalculatorHelpersTest(unittest.TestCase):
    def test_hash_resolution_preserves_ion_plus_sign(self):
        self.assertEqual(run_calc_js("resolveHashSpecies('#40Ca+', list)", list=SPECIES), "40Ca+")
        self.assertEqual(run_calc_js("resolveHashSpecies('#40Ca%2B', list)", list=SPECIES), "40Ca+")
        self.assertEqual(run_calc_js("resolveHashSpecies('#Ca+', list)", list=SPECIES), "40Ca+")
        self.assertEqual(run_calc_js("resolveHashSpecies('#40Ca', list)", list=SPECIES), "40Ca")
        self.assertEqual(run_calc_js("resolveHashSpecies('#Rb', list)", list=SPECIES), "87Rb")
        self.assertEqual(run_calc_js("elementCardOf('40Ca+')"), "Ca+")
        self.assertEqual(run_calc_js("elementCardOf('87Rb')"), "Rb")

    def test_builds_rpc_and_cli_for_all_five_functions(self):
        tr = json.loads(
            run_calc_js(
                "JSON.stringify(buildRpcRequest('transition', {species:'87Rb', state1:'5S1/2', state2:'5P3/2', intensity_w_cm2:5}))"
            )
        )
        self.assertEqual(
            tr,
            {"op": "transition", "species": "87Rb", "state1": "5S1/2", "state2": "5P3/2", "intensity_w_cm2": 5},
        )
        self.assertEqual(
            run_calc_js("buildCliCommand('transition', {species:'87Rb', state1:'5S1/2', state2:'5P3/2'})"),
            "fugu transition 87Rb 5S1/2 5P3/2",
        )
        pol = json.loads(
            run_calc_js(
                "JSON.stringify(buildRpcRequest('pol', {species:'87Rb', mode:'freq', frequency_thz:281.76, state:'5S1/2'}))"
            )
        )
        self.assertEqual(pol["op"], "pol")
        self.assertIn("frequency_thz", pol)
        self.assertNotIn("wavelength_nm", pol)

        ryd = json.loads(
            run_calc_js("JSON.stringify(buildRpcRequest('rydberg_state', {species:'88Sr', n:60, l:0, s:1, j:1, temp_k:300}))")
        )
        self.assertEqual(ryd["s"], 1)

        pair = json.loads(
            run_calc_js("JSON.stringify(buildRpcRequest('pair', {species:'87Rb', n:70, l:0, j:0.5, r_min:3.5, r_max:11.5, omega_mhz:2}))")
        )
        self.assertEqual(pair["op"], "pair")

        br = json.loads(
            run_calc_js("JSON.stringify(buildRpcRequest('breit_rabi', {species:'87Rb', b_min:0, b_max:100, steps:25}))")
        )
        self.assertEqual(br["op"], "breit_rabi")
        self.assertEqual(
            run_calc_js("buildCliCommand('breit_rabi', {species:'87Rb', b_min:0, b_max:100, steps:25})"),
            "fugu breit-rabi 87Rb --b-min 0 --b-max 100 --steps 25",
        )

    def test_pair_cli_resolves_state2_defaults_without_nan_and_handles_heteronuclear(self):
        # n2 set while l2/j2 left blank must inherit l/j instead of emitting NaN
        cmd_n2 = run_calc_js(
            "buildCliCommand('pair', {species:'87Rb', isDivalent:false, n:70, l:0, s:0, j:0.5, n2:72, r_min:3.5, r_max:11.5, omega_mhz:2})"
        )
        self.assertIn("--state2 72S1/2", cmd_n2)
        self.assertNotIn("NaN", cmd_n2)

        # Changing species2 to divalent while n2/l2/j2 blank must still emit valid divalent --state2
        cmd_het = run_calc_js(
            "buildCliCommand('pair', {species:'87Rb', isDivalent:false, n:70, l:0, s:0, j:0.5, species2:'88Sr', isDivalent2:true, r_min:3.5, r_max:11.5, omega_mhz:2})"
        )
        self.assertIn("--species2 88Sr", cmd_het)
        self.assertIn("--state2 70_1S0", cmd_het)

        # Changing only j2 must still emit --state2
        cmd_j2 = run_calc_js(
            "buildCliCommand('pair', {species:'87Rb', isDivalent:false, n:70, l:1, s:0, j:0.5, j2:1.5, r_min:3.5, r_max:11.5, omega_mhz:2})"
        )
        self.assertIn("--state2 70P3/2", cmd_j2)

    def test_pol_rpc_forwards_invalid_tweezer_inputs_and_freq_cli_never_falls_back(self):
        req_zero_w = json.loads(
            run_calc_js(
                "JSON.stringify(buildRpcRequest('pol', {species:'87Rb', mode:'wl', wavelength_nm:1064, state:'5S1/2', power_mw:20, waist_um:0}))"
            )
        )
        self.assertEqual(req_zero_w.get("power_mw"), 20)
        self.assertEqual(req_zero_w.get("waist_um"), 0)

        req_partial = json.loads(
            run_calc_js(
                "JSON.stringify(buildRpcRequest('pol', {species:'87Rb', mode:'wl', wavelength_nm:1064, state:'5S1/2', power_mw:20}))"
            )
        )
        self.assertEqual(req_partial.get("power_mw"), 20)

        cli_bad_freq = run_calc_js(
            "buildCliCommand('pol', {species:'87Rb', mode:'freq', frequency_thz:0, wavelength_nm:1064, state:'5S1/2'})"
        )
        self.assertNotIn("--wavelength 1064", cli_bad_freq)

    def test_multi_line_svg_plot_renders_breit_rabi_curves(self):
        svg = run_calc_js(
            "renderMultiLinePlot([{name:'a', points:[{x:0,y:-1},{x:10,y:-2}]}, {name:'b', points:[{x:0,y:1},{x:10,y:2.5}]}], 'B (G)', 'E (GHz)')"
        )
        self.assertIn("<svg", svg)
        self.assertEqual(svg.count("<path"), 2)

    def test_pulse_rpc_cli_and_presets(self):
        req = json.loads(
            run_calc_js(
                "JSON.stringify(buildRpcRequest('pulse', {species:'87Rb', lower:'5S1/2', upper:'70S1/2', n_atoms:2, r_um:5, omega_mhz:2, duration_us:0.3536, sequence:'single', envelope:'blackman', include_decay:true, temp_k:300, samples:101}))"
            )
        )
        self.assertEqual(req["op"], "pulse")
        self.assertEqual(req["n_atoms"], 2)
        self.assertEqual(req["envelope"], {"kind": "blackman"})
        self.assertEqual(req["r_um"], 5)

        cmd = run_calc_js(
            "buildCliCommand('pulse', {species:'87Rb', lower:'5S1/2', upper:'70S1/2', n_atoms:2, r_um:5, omega_mhz:2, duration_us:0.3536, sequence:'single', envelope:'blackman', include_decay:true, temp_k:300})"
        )
        self.assertEqual(
            cmd,
            "fugu pulse 87Rb 5S1/2 70S1/2 --atoms 2 --r 5 --omega 2 --envelope blackman --duration 0.3536 --decay --temp 300",
        )

        rb_presets = json.loads(run_calc_js("JSON.stringify(pulsePresetsFor({species:'87Rb', class:'alkali', z_net:1, n_s:5, n_p:5}))"))
        self.assertTrue(any(p["id"] == "rb_rabi" for p in rb_presets))
        self.assertTrue(any(p["id"] == "rb_blockade" for p in rb_presets))
        sr_presets = json.loads(run_calc_js("JSON.stringify(pulsePresetsFor({species:'87Sr', class:'divalent', z_net:1, n_s:5, n_p:5}))"))
        self.assertTrue(any(p["id"] == "sr_clock" for p in sr_presets))

        svg = run_calc_js(
            "renderMultiLinePlot([{name:'|g>', points:[{x:0,y:1},{x:0.5,y:0}]}, {name:'|e>', points:[{x:0,y:0},{x:0.5,y:1}]}], 't (µs)', 'Population')"
        )
        self.assertIn("<svg", svg)
        self.assertEqual(svg.count("<path"), 2)


if __name__ == "__main__":
    unittest.main()
