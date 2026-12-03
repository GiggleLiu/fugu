#!/usr/bin/env python3
"""Run every tutorial CLI command against target/release/fugu and capture live output + numbers."""
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "target" / "release" / "fugu"
OUT = ROOT / "target" / "manual" / "tutorial"
OUT.mkdir(parents=True, exist_ok=True)

COMMANDS = [
    ("atom_list", ["atom", "list"]),
    ("atom_show_rb87", ["atom", "show", "87Rb"]),
    ("verify", ["verify"]),
    ("level_rb70s", ["level", "87Rb", "70S1/2"]),
    ("level_cs45f", ["level", "133Cs", "45F7/2"]),
    ("series_cs_g", ["series", "133Cs", "--l", "4", "--j", "4.5", "--n-min", "10", "--n-max", "16"]),
    ("pol_rb_static", ["pol", "87Rb", "5S1/2", "--wavelength", "0", "--density", "1e18"]),
    ("pol_rb70s_1064", ["pol", "87Rb", "70S1/2", "--wavelength", "1064"]),
    ("pol_rb70s_bottle", ["pol", "87Rb", "70S1/2", "--wavelength", "1064", "--waist-um", "0.8", "--beam", "bottle", "--power-mw", "5.0"]),
    ("tuneout_rb87", ["tuneout", "87Rb", "--state", "5S1/2_F2"]),
    ("tuneout_sr88", ["tuneout", "88Sr"]),
    ("lifetime_rb70s_300k", ["lifetime", "87Rb", "70S1/2", "--temp", "300"]),
    ("lifetime_rb70s_4k", ["lifetime", "87Rb", "70S1/2", "--temp", "4"]),
    ("trans_rb_e2", ["transition", "87Rb", "5S1/2", "4D5/2", "--multipole", "e2"]),
    ("trans_rb_mw", ["transition", "87Rb", "70S1/2", "70P3/2", "--e-field-v-m", "1.0"]),
    ("rabi_rb70s", [
        "rabi", "87Rb", "--ground", "5S1/2", "--inter", "6P3/2", "--rydberg", "70S1/2",
        "--detuning-mhz", "500", "--p1-mw", "5", "--w1-um", "20", "--p2-mw", "50", "--w2-um", "20",
    ]),
    ("stark_rb70s", ["stark", "87Rb", "70S1/2", "--e-min", "0", "--e-max", "0.6", "--steps", "13"]),
    ("zeeman_rb70s", ["zeeman", "87Rb", "70S1/2", "--b-min", "0", "--b-max", "100", "--steps", "11"]),
    ("forster_rb59d", ["forster", "87Rb", "59D3/2", "--max-defect-mhz", "150"]),
    ("pair_rb70s", ["pair", "87Rb", "70S1/2", "--r-min", "4.0", "--r-max", "12.0", "--steps", "17", "--omega-mhz", "2.0"]),
    ("pair_rb53d_0", ["pair", "87Rb", "53D3/2", "--r-min", "3.0", "--r-max", "9.0", "--steps", "13", "--theta", "0", "--omega-mhz", "2.0"]),
    ("pair_rb53d_90", ["pair", "87Rb", "53D3/2", "--r-min", "3.0", "--r-max", "9.0", "--steps", "13", "--theta", "90", "--omega-mhz", "2.0"]),
    ("pair_rbcs_68_71", ["pair", "87Rb", "68S1/2", "--species2", "133Cs", "--state2", "71S1/2", "--r-min", "5.0", "--r-max", "10.0", "--steps", "6"]),
    ("pair_rb53d_m5", ["pair", "87Rb", "53D3/2", "--multipole-order", "5", "--r-min", "2.5", "--r-max", "5.0", "--steps", "6"]),
    ("series_sr_1d2", ["series", "88Sr", "--l", "2", "--s", "0", "--j", "2", "--n-min", "10", "--n-max", "22"]),
    ("series_sr_3d2", ["series", "88Sr", "--l", "2", "--s", "1", "--j", "2", "--n-min", "10", "--n-max", "22"]),
    ("lifetime_sr61", ["lifetime", "88Sr", "61_3S1", "--temp", "300"]),
    ("zeeman_sr16_1d2", ["zeeman", "88Sr", "16_1D2", "--b-min", "0", "--b-max", "50", "--steps", "6"]),
    ("pair_sr60s", ["pair", "88Sr", "60_1S0", "--r-min", "3.5", "--r-max", "10.0", "--steps", "6", "--omega-mhz", "2.0"]),
    ("pair_yb171_54f12", ["pair", "171Yb", "54_F1/2", "--mj", "-0.5", "--b-field", "4.88", "--theta", "90", "--r-min", "3.5", "--r-max", "9.0", "--steps", "6"]),
    ("forster_yb171_54f32", ["forster", "171Yb", "54_F3/2", "--max-defect-mhz", "50"]),
    ("series_sr87_f92", ["series", "87Sr", "--l", "0", "--f", "4.5", "--n-min", "48", "--n-max", "52"]),
    ("pol_h1_static", ["pol", "1H", "1S1/2", "--wavelength", "0"]),
    ("pol_ca40p_static", ["pol", "40Ca+", "4S1/2", "--wavelength", "0"]),
    ("pol_sr88p_static", ["pol", "88Sr+", "5S1/2", "--wavelength", "0"]),
    ("level_ab_initio_z37", ["level", "--ab-initio-z", "37", "--mass", "86.90918", "15G9/2"]),
    ("fit_mqdt_sr88", ["fit-mqdt", "--species", "88Sr", "--series", "1D2,3D2"]),
    ("tuneout_mg24_ci", ["tuneout", "24Mg", "--ab-initio-ci"]),
    ("tuneout_sr88_ci", ["tuneout", "88Sr", "--ab-initio-ci"]),
    ("pol_mg24_static", ["pol", "24Mg", "3_1S0", "--wavelength", "0"]),
    ("coherence_rb87_852", [
        "coherence", "87Rb", "--wavelength", "852", "--trap-depth-mk", "1.0",
        "--temp-uk", "20", "--b-field-g", "3.0", "--delta-b-mg", "1.0",
    ]),
    ("coherence_rb87_1064", [
        "coherence", "87Rb", "--wavelength", "1064", "--trap-depth-mk", "1.0",
        "--temp-uk", "20", "--b-field-g", "3.0", "--delta-b-mg", "1.0",
    ]),
    ("coherence_cs133_1064", [
        "coherence", "133Cs", "--wavelength", "1064", "--trap-depth-mk", "1.0",
        "--temp-uk", "20", "--b-field-g", "3.0", "--delta-b-mg", "1.0",
    ]),
]

def capture_one(item: tuple[str, list[str]]) -> tuple[str, object]:
    name, args = item
    cmd_str = "fugu " + " ".join(args)
    res_txt = subprocess.run([str(BIN), *args], capture_output=True, text=True, check=True)
    (OUT / f"{name}.txt").write_text(f"$ {cmd_str}\n{res_txt.stdout}")

    res_json = subprocess.run([str(BIN), "--json", *args], capture_output=True, text=True, check=True)
    parsed = json.loads(res_json.stdout)
    (OUT / f"{name}.json").write_text(json.dumps(parsed, indent=2) + "\n")
    print(f"captured {name}", flush=True)
    return name, parsed


max_workers = max(1, min(4, os.cpu_count() or 2))
with ThreadPoolExecutor(max_workers=max_workers) as pool:
    captured = dict(pool.map(capture_one, COMMANDS))

numbers = {name: captured[name] for name, _ in COMMANDS}
(OUT / "numbers.json").write_text(json.dumps(numbers, indent=2) + "\n")
print(f"Wrote {len(COMMANDS)} live tutorial captures to {OUT}")
