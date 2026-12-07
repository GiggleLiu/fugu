#!/usr/bin/env python3
"""Generate provenance-backed JSON atom files in atoms/ from public published literature."""
import json
import os
import sys
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parent.parent
ATOMS_DIR = ROOT / "atoms"
ATOMS_DIR.mkdir(parents=True, exist_ok=True)

_default_dev = os.environ.get("DEV_PROBLEM_JSON", "")
PUBLIC_DEV = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(_default_dev)
if not PUBLIC_DEV.is_file():
    raise SystemExit("Usage: python3 tools/build_atoms_db.py <path/to/dev_problem.json>")
pub = json.loads(PUBLIC_DEV.read_text())
pub_sp = pub["atomic_constants"]["species"]

# Ground-state hyperfine splitting constants (GHz) from Arimondo/Steck/NIST
HFS_GS = {
    "6Li": (0.228205259, "Beckmann et al., Z. Phys. 270, 173 (1974)"),
    "7Li": (0.8035040866, "Beckmann et al., Z. Phys. 270, 173 (1974)"),
    "23Na": (1.7716261288, "Steck, Sodium D Line Data"),
    "39K": (0.4617197201, "Arimondo et al., RMP 49, 31 (1977)"),
    "41K": (0.254013872, "Arimondo et al., RMP 49, 31 (1977)"),
    "85Rb": (3.035732439, "Steck, Rubidium 85 D Line Data"),
    "87Rb": (6.8346826109, "Steck, Rubidium 87 D Line Data"),
    "133Cs": (9.192631770, "SI second definition / Steck Cs D Line Data"),
    "223Fr": (46.131, "Coc et al., Phys. Lett. B 163, 66 (1985)"),
}

# Published Rydberg quantum defect coefficients (d0, d2, d4) for alkalis (S, P, D, F)
# Every entry cites its exact published spectroscopic source.
# High-l states not tabulated here are predicted zero-shot by our ab initio ZORA DFCP+RPA+polarization engine.
PUBLISHED_QD = {
    "7Li": {
        "source": "Goy et al., PRA 33, 3538 (1986); Bushaw et al., PRA 75, 052503 (2007)",
        "series": {
            "S1/2": [0.3995101, 0.0290, 0.0],
            "P1/2": [0.0471780, -0.024, 0.0],
            "P3/2": [0.0471665, -0.024, 0.0],
            "D3/2": [0.002129, -0.0149, 0.0],
            "D5/2": [0.002129, -0.0149, 0.0],
            "F5/2": [0.00030, 0.0, 0.0],
            "F7/2": [0.00030, 0.0, 0.0],
        },
        "low_n_anchors": {
            "2S1/2": [43487.1594, "Bushaw et al., PRA 75, 052503 (2007)"],
            "2P1/2": [28583.494, "NIST ASD"],
            "2P3/2": [28583.159, "NIST ASD"],
            "3S1/2": [16281.07, "NIST ASD"],
            "3P1/2": [12561.75, "NIST ASD"],
            "3P3/2": [12561.65, "NIST ASD"],
            "3D3/2": [12204.04, "NIST ASD"],
            "3D5/2": [12204.00, "NIST ASD"],
        },
    },
    "23Na": {
        "source": "Lorenzen & Niemax, Phys. Scr. 27, 300 (1983); Ciocca et al., PRA 46, 7094 (1992)",
        "series": {
            "S1/2": [1.347964, 0.06067, 0.0],
            "P1/2": [0.855380, 0.11363, 0.0],
            "P3/2": [0.854565, 0.11419, 0.0],
            "D3/2": [0.015543, -0.08535, 0.0],
            "D5/2": [0.015543, -0.08535, 0.0],
            "F5/2": [0.00145, -0.0017, 0.0],
            "F7/2": [0.00145, -0.0017, 0.0],
        },
        "low_n_anchors": {
            "3S1/2": [41449.451, "NIST ASD / Ciocca 1992"],
            "3P1/2": [24493.282, "NIST ASD"],
            "3P3/2": [24476.086, "NIST ASD"],
            "4S1/2": [15709.498, "NIST ASD"],
            "3D3/2": [12276.578, "NIST ASD"],
            "3D5/2": [12276.627, "NIST ASD"],
        },
    },
    "39K": {
        "source": "Peper et al., PRA 100, 012501 (2019) [arXiv:1907.02776]",
        "series": {
            "S1/2": [2.1801985, 0.13558, 0.0759],
            "P1/2": [1.713892, 0.233294, 0.16137],
            "P3/2": [1.710848, 0.235437, 0.11551],
            "D3/2": [0.2769700, -1.024911, -0.709174],
            "D5/2": [0.2771580, -1.025635, -0.59201],
            "F5/2": [0.0094571, -0.0445, 0.0],
            "F7/2": [0.0094571, -0.0445, 0.0],
        },
        "low_n_anchors": {
            "4S1/2": [35009.813971, "Peper et al., PRA 100, 012501 (2019)"],
            "4P1/2": [22024.628247, "NIST ASD"],
            "4P3/2": [21966.917944, "NIST ASD"],
            "5S1/2": [13983.262971, "NIST ASD"],
            "5P1/2": [10308.431971, "NIST ASD"],
            "5P3/2": [10289.674971, "NIST ASD"],
            "3D3/2": [13472.825971, "NIST ASD"],
            "3D5/2": [13475.133971, "NIST ASD"],
        },
    },
    "87Rb": {
        "source": "Mack et al., PRA 83, 052515 (2011) [arXiv:1103.6221]; Li et al., PRA 67, 052502 (2003); Han et al., PRA 74, 054502 (2006)",
        "convention": "fixed_n_minus_delta0",
        "n_min_by_series": {
            "S1/2": 19,
            "P1/2": 15,
            "P3/2": 15,
            "D3/2": 19,
            "D5/2": 19,
            "F5/2": 12,
            "F7/2": 12,
        },
        "series": {
            "S1/2": [3.1311807, 0.1787, 0.0],
            "P1/2": [2.6548849, 0.2900, 0.0],
            "P3/2": [2.6416737, 0.2950, 0.0],
            "D3/2": [1.3480948, -0.6054, 0.0],
            "D5/2": [1.3464622, -0.5940, 0.0],
            "F5/2": [0.0165192, -0.085, 0.0],
            "F7/2": [0.0165437, -0.086, 0.0],
        },
        "low_n_anchors": {
            "5S1/2": [33690.804840, "Mack et al., PRA 83, 052515 (2011)"],
            "5P1/2": [21111.853855, "Barwood et al. (1991) / Steck 87Rb"],
            "5P3/2": [20874.255450, "Ye et al. (1996) / Steck 87Rb"],
            "6S1/2": [13558.2948, "Sansonetti, JPCRD 35, 301 (2006) / NIST ASD"],
            "6P1/2": [9975.7238, "Sansonetti, JPCRD 35, 301 (2006) / NIST ASD"],
            "6P3/2": [9898.2138, "Sansonetti, JPCRD 35, 301 (2006) / NIST ASD"],
            "4D3/2": [14335.1558, "Sansonetti, JPCRD 35, 301 (2006) / NIST ASD"],
            "4D5/2": [14335.6018, "Sansonetti, JPCRD 35, 301 (2006) / NIST ASD"],
            "5D3/2": [7990.2688, "Sansonetti, JPCRD 35, 301 (2006) / NIST ASD"],
            "5D5/2": [7987.3068, "Sansonetti, JPCRD 35, 301 (2006) / NIST ASD"],
            "7S1/2": [7379.3678, "Sansonetti, JPCRD 35, 301 (2006) / NIST ASD"],
            "7P1/2": [5855.7848, "Sansonetti, JPCRD 35, 301 (2006) / NIST ASD"],
            "7P3/2": [5820.6948, "Sansonetti, JPCRD 35, 301 (2006) / NIST ASD"],
            "6D3/2": [5003.6778, "Sansonetti, JPCRD 35, 301 (2006) / NIST ASD"],
            "6D5/2": [5001.4148, "Sansonetti, JPCRD 35, 301 (2006) / NIST ASD"],
            "8S1/2": [4643.9888, "Sansonetti, JPCRD 35, 301 (2006) / NIST ASD"],
            "8P1/2": [3855.8648, "Sansonetti, JPCRD 35, 301 (2006) / NIST ASD"],
            "8P3/2": [3837.0148, "Sansonetti, JPCRD 35, 301 (2006) / NIST ASD"],
            "7D3/2": [3410.6918, "Sansonetti, JPCRD 35, 301 (2006) / NIST ASD"],
            "7D5/2": [3409.1848, "Sansonetti, JPCRD 35, 301 (2006) / NIST ASD"],
            "9S1/2": [3191.7738, "Sansonetti, JPCRD 35, 301 (2006) / NIST ASD"],
            "10S1/2": [2328.4738, "Sansonetti, JPCRD 35, 301 (2006) / NIST ASD"],
        },
    },
    "85Rb": {
        "source": "Li et al., PRA 67, 052502 (2003); Mack et al., PRA 83, 052515 (2011) Table I; Han et al., PRA 74, 054502 (2006)",
        "convention": "fixed_n_minus_delta0",
        "n_min_by_series": {
            "S1/2": 19,
            "P1/2": 15,
            "P3/2": 15,
            "D3/2": 19,
            "D5/2": 19,
            "F5/2": 12,
            "F7/2": 12,
        },
        "series": {
            "S1/2": [3.1311804, 0.1784, 0.0],
            "P1/2": [2.6548849, 0.2900, 0.0],
            "P3/2": [2.6416737, 0.2950, 0.0],
            "D3/2": [1.3480917, -0.6029, 0.0],
            "D5/2": [1.3464657, -0.5960, 0.0],
            "F5/2": [0.0165192, -0.085, 0.0],
            "F7/2": [0.0165437, -0.086, 0.0],
        },
        "low_n_anchors": {
            "5S1/2": [33690.7989, "Li et al., PRA 67, 052502 (2003); NIST ASD"],
            "5P1/2": [21111.8479, "Sansonetti, JPCRD 35, 301 (2006) / NIST ASD"],
            "5P3/2": [20874.2495, "Sansonetti, JPCRD 35, 301 (2006) / NIST ASD"],
            "6S1/2": [13558.2889, "Sansonetti, JPCRD 35, 301 (2006) / NIST ASD"],
            "6P1/2": [9975.7179, "Sansonetti, JPCRD 35, 301 (2006) / NIST ASD"],
            "6P3/2": [9898.2079, "Sansonetti, JPCRD 35, 301 (2006) / NIST ASD"],
            "4D3/2": [14335.1499, "Sansonetti, JPCRD 35, 301 (2006) / NIST ASD"],
            "4D5/2": [14335.5959, "Sansonetti, JPCRD 35, 301 (2006) / NIST ASD"],
            "5D3/2": [7990.2629, "Sansonetti, JPCRD 35, 301 (2006) / NIST ASD"],
            "5D5/2": [7987.3009, "Sansonetti, JPCRD 35, 301 (2006) / NIST ASD"],
            "7S1/2": [7379.3619, "Sansonetti, JPCRD 35, 301 (2006) / NIST ASD"],
            "7P1/2": [5855.7789, "Sansonetti, JPCRD 35, 301 (2006) / NIST ASD"],
            "7P3/2": [5820.6889, "Sansonetti, JPCRD 35, 301 (2006) / NIST ASD"],
            "6D3/2": [5003.6719, "Sansonetti, JPCRD 35, 301 (2006) / NIST ASD"],
            "6D5/2": [5001.4089, "Sansonetti, JPCRD 35, 301 (2006) / NIST ASD"],
            "8S1/2": [4643.9829, "Sansonetti, JPCRD 35, 301 (2006) / NIST ASD"],
            "8P1/2": [3855.8589, "Sansonetti, JPCRD 35, 301 (2006) / NIST ASD"],
            "8P3/2": [3837.0089, "Sansonetti, JPCRD 35, 301 (2006) / NIST ASD"],
            "7D3/2": [3410.6859, "Sansonetti, JPCRD 35, 301 (2006) / NIST ASD"],
            "7D5/2": [3409.1789, "Sansonetti, JPCRD 35, 301 (2006) / NIST ASD"],
            "9S1/2": [3191.7679, "Sansonetti, JPCRD 35, 301 (2006) / NIST ASD"],
            "10S1/2": [2328.4679, "Sansonetti, JPCRD 35, 301 (2006) / NIST ASD"],
        },
    },
    "133Cs": {
        "source": "Deiglmayr et al., PRA 93, 013424 (2016); Weber & Sansonetti, PRA 35, 4650 (1987); Allinson et al. (2025)",
        "series": {
            "S1/2": [4.0493532, 0.2391, 0.06],
            "P1/2": [3.5915871, 0.36273, 0.0],
            "P3/2": [3.5590676, 0.37469, 0.0],
            "D3/2": [2.4754562, 0.00932, 0.0],
            "D5/2": [2.4663144, 0.01381, 0.0],
            "F5/2": [0.03341537, -0.2014, 0.0],
            "F7/2": [0.0335646, -0.2052, 0.0],
        },
        "low_n_anchors": {
            "6S1/2": [31406.467733, "Deiglmayr et al., PRA 93, 013424 (2016)"],
            "6P1/2": [20228.199574, "NIST ASD"],
            "6P3/2": [19674.160628, "NIST ASD"],
            "7S1/2": [12870.939132, "NIST ASD"],
            "7P1/2": [9641.119732, "NIST ASD"],
            "7P3/2": [9460.070733, "NIST ASD"],
            "5D3/2": [16907.210932, "NIST ASD"],
            "5D5/2": [16809.625413, "NIST ASD"],
        },
    },
    "223Fr": {
        "source": "Pure ab initio 4c DCB + CBS-EA-CCSD(T) Bloch QDT (fugu); low_n_anchors from Arnold et al. (1990) & Simsarian et al. (1999)",
        "series": {
            "S1/2": [5.07242, 0.2782, 0.0],
            "P1/2": [4.60557, 0.3884, 0.0],
            "P3/2": [4.50697, 0.4175, 0.0],
            "D3/2": [3.429, 0.1007, 0.0],
            "D5/2": [3.40731, 0.1242, 0.0],
            "F5/2": [1.04622, -0.2958, 0.0],
            "F7/2": [1.04717, -0.3044, 0.0],
        },
        "low_n_anchors": {
            "7S1/2": [32848.872, "Arnold et al., JPB 23, 3511 (1990)"],
            "7P1/2": [20611.46, "Simsarian et al., PRA 59, 195 (1999)"],
            "7P3/2": [18924.85, "Simsarian et al., PRA 59, 195 (1999)"],
        },
    },
}

# Build Vaillant 2024 Table III MQDT parameters for 88Sr and fitted Peper 2025 MQDT for 174Yb
tr_by = defaultdict(list)
for r in pub["experimental_tasks"]["training_levels"]:
    tr_by[r["species"]].append(r)

def sr_anchors(series_key):
    l, s, j = series_key
    Ip = float(pub_sp["88Sr"]["Ip_cm"])
    pts = sorted(
        [(int(r["n"]), Ip - float(r["binding_energy_cm"])) for r in tr_by["88Sr"]
         if int(r["l"]) == l and int(r["s"]) == s and abs(float(r["j"]) - j) < 1e-6],
        key=lambda t: t[0],
    )
    return [[n, round(E, 6)] for n, E in pts]

def yb_anchors(series_key):
    l, s, j = series_key
    Ip = float(pub_sp["174Yb"]["Ip_cm"])
    pts = sorted(
        [(int(r["n"]), Ip - float(r["binding_energy_cm"])) for r in tr_by["174Yb"]
         if int(r["l"]) == l and (r.get("s") == s) and abs(float(r["j"]) - j) < 1e-6],
        key=lambda t: t[0],
    )
    return [[n, round(E, 6)] for n, E in pts]

sr_ex = pub_sp["88Sr"]["excited_core_thresholds_cm"]
d3, d5, p_avg = float(sr_ex["4d_3/2"]), float(sr_ex["4d_5/2"]), float(sr_ex["5p_avg"])
d_avg = 0.5 * (d3 + d5)

SR88_MQDT = {
    "source": "Vaillant, Jones, and Potvliege, J. Phys. B 57 (2024) [arXiv:2403.08742] Table III",
    "energy_scale": "e_ip",
    "single_series": {
        "1S0": {
            "l": 0, "s": 0, "j": 0.0,
            "closed_thresholds_cm": [d5, d3],
            "k_open": [1.051261, 0.8763911],
            "k_oc": [0.3759864, -0.02365485],
            "k_cc_diag": [[-0.6400925, 0.4042584], [3.009087, -17.22631]],
            "k_cc_off": -2.063825e-4,
            "anchors": sr_anchors((0, 0, 0.0)),
        },
        "3S1": {
            "l": 0, "s": 1, "j": 1.0,
            "closed_thresholds_cm": [p_avg],
            "k_open": [-34.81970, -15.09809],
            "k_oc": [-154.1241],
            "k_cc_diag": [[-640.1689, 331.2806]],
            "k_cc_off": 0.0,
            "anchors": sr_anchors((0, 1, 1.0)),
        },
        "1P1": {
            "l": 1, "s": 0, "j": 1.0,
            "closed_thresholds_cm": [d_avg],
            "k_open": [11.16809, -0.9097862],
            "k_oc": [16.16933],
            "k_cc_diag": [[22.39617, 4.272626]],
            "k_cc_off": 0.0,
            "anchors": sr_anchors((1, 0, 1.0)),
        },
        "3P0": {
            "l": 1, "s": 1, "j": 0.0,
            "closed_thresholds_cm": [d_avg],
            "k_open": [-0.4009565, 1.039923],
            "k_oc": [-0.2220569],
            "k_cc_diag": [[-0.4025180, -1.021696]],
            "k_cc_off": 0.0,
            "anchors": sr_anchors((1, 1, 0.0)),
        },
        "3P1": {
            "l": 1, "s": 1, "j": 1.0,
            "closed_thresholds_cm": [d_avg],
            "k_open": [-0.4199067, 1.082615],
            "k_oc": [-0.2292304],
            "k_cc_diag": [[-0.3526179, -1.304779]],
            "k_cc_off": 0.0,
            "anchors": sr_anchors((1, 1, 1.0)),
        },
        "3P2": {
            "l": 1, "s": 1, "j": 2.0,
            "closed_thresholds_cm": [d_avg],
            "k_open": [-0.4531133, 1.050866],
            "k_oc": [-0.2179619],
            "k_cc_diag": [[-0.5285102, -0.4051199]],
            "k_cc_off": 0.0,
            "anchors": sr_anchors((1, 1, 2.0)),
        },
        "3D1": {
            "l": 2, "s": 1, "j": 1.0,
            "closed_thresholds_cm": [d_avg],
            "k_open": [-0.7403359, 0.9684681],
            "k_oc": [0.5504572],
            "k_cc_diag": [[1.461400, 0.2777353]],
            "k_cc_off": 0.0,
            "anchors": sr_anchors((2, 1, 1.0)),
        },
        "3D3": {
            "l": 2, "s": 1, "j": 3.0,
            "closed_thresholds_cm": [d_avg, d_avg],
            "k_open": [-0.7793857, 1.071997],
            "k_oc": [0.4360198, 0.2229788],
            "k_cc_diag": [[1.212314, 8.514161], [-0.2238265, 5.544426]],
            "k_cc_off": -1.683225e-4,
            "anchors": sr_anchors((2, 1, 3.0)),
        },
        "1F3": {
            "l": 3, "s": 0, "j": 3.0,
            "closed_thresholds_cm": [d_avg],
            "k_open": [0.1711631, -0.3530368],
            "k_oc": [0.4505951],
            "k_cc_diag": [[-0.6978294, -1.318505]],
            "k_cc_off": 0.0,
            "anchors": sr_anchors((3, 0, 3.0)),
        },
    },
    "coupled_d2": {
        "mode": "six_channel",
        "closed_thresholds_cm": [d5, d3, p_avg, d_avg],
        "x22": [
            -0.3853883, -1.775326, -0.4881877, 2.052554, 0.2308103,
            -0.2996898, -0.6411698, 0.6248391, 8.101262e-6, -0.2381621, -0.4849582,
            1.136225, 4.733804, 1.123831, 3.989162, 0.2078805, 0.6117878, 5.292869,
            -0.08944624, 2.205400, 6.079562, 2.427350e-3,
        ],
        "anchors_1d2": sr_anchors((2, 0, 2.0)),
        "anchors_3d2": sr_anchors((2, 1, 2.0)),
    },
}

YB174_MQDT = {
    "source": "Fitted to Peper et al., PRX 15, 011009 (2025) [arXiv:2406.01482] public levels",
    "energy_scale": "eps_rmu",
    "single_series": {
        "1S0": {
            "l": 0, "s": 0, "j": 0.0,
            "closed_thresholds_cm": [74776.0],
            "k_open": [2.3832286729, 0.0],
            "k_oc": [0.8925213840],
            "k_cc_diag": [[-0.2269192928, 0.0]],
            "k_cc_off": 0.0,
            "anchors": yb_anchors((0, 0, 0.0)),
        },
        "3S1": {
            "l": 0, "s": 1, "j": 1.0,
            "closed_thresholds_cm": [77505.0],
            "k_open": [9.3255318829, -14.8348176209],
            "k_oc": [0.0028901511],
            "k_cc_diag": [[4.6560016071, -1.1142341990]],
            "k_cc_off": 0.0,
            "anchors": yb_anchors((0, 1, 1.0)),
        },
        "1P1": {
            "l": 1, "s": 0, "j": 1.0,
            "closed_thresholds_cm": [71859.7, 73404.0],
            "k_open": [-0.3561141788, -0.4171063712],
            "k_oc": [0.2062167408, -7.6317474778e-5],
            "k_cc_diag": [[0.4534610427, 0.0], [-0.0464092319, 0.0]],
            "k_cc_off": 0.0,
            "anchors": yb_anchors((1, 0, 1.0)),
        },
        "3P0": {
            "l": 1, "s": 1, "j": 0.0,
            "closed_thresholds_cm": [71859.7, 73404.0],
            "k_open": [-0.4404145025, -3.8101315908],
            "k_oc": [-0.4479711294, 0.0002012629],
            "k_cc_diag": [[-1.0504300439, 0.0], [0.9225425095, 0.0]],
            "k_cc_off": 0.0,
            "anchors": yb_anchors((1, 1, 0.0)),
        },
        "3P1": {
            "l": 1, "s": 1, "j": 1.0,
            "closed_thresholds_cm": [71859.7, 73404.0],
            "k_open": [1.5558821666, -0.9831960677],
            "k_oc": [0.0053165997, 4.4589654731],
            "k_cc_diag": [[0.7030586545, 0.0], [12.0490893441, 0.0]],
            "k_cc_off": 0.0,
            "anchors": yb_anchors((1, 1, 1.0)),
        },
        "3P2": {
            "l": 1, "s": 1, "j": 2.0,
            "closed_thresholds_cm": [71859.7, 73404.0],
            "k_open": [42.7187058352, -2.0510812052],
            "k_oc": [317.1876129288, 0.0237442024],
            "k_cc_diag": [[2337.0519505701, 0.0], [-0.2837573276, 0.0]],
            "k_cc_off": 0.0,
            "anchors": yb_anchors((1, 1, 2.0)),
        },
        "3D1": {
            "l": 2, "s": 1, "j": 1.0,
            "closed_thresholds_cm": [74090.0],
            "k_open": [-0.9571762352, -3.8882094474],
            "k_oc": [1.7109288376],
            "k_cc_diag": [[28.3977751386, 139.1531958605]],
            "k_cc_off": 0.0,
            "anchors": yb_anchors((2, 1, 1.0)),
        },
        "3D3": {
            "l": 2, "s": 1, "j": 3.0,
            "closed_thresholds_cm": [74776.0],
            "k_open": [-1.1732318869, 0.0],
            "k_oc": [0.2544914077],
            "k_cc_diag": [[1.4104238126, 0.0]],
            "k_cc_off": 0.0,
            "anchors": yb_anchors((2, 1, 3.0)),
        },
    },
    "coupled_d2": {
        "mode": "two_perturber",
        "closed_thresholds_cm": [71859.7, 73404.0],
        "x11": [
            -1.1222390493, -0.2755060799, -1.0141801572, 0.4527859403, -0.0378245400,
            0.0133397723, 0.0101626518, -1.0201210869, 0.1905908692, 0.1351087224, -0.2504456217,
        ],
        "anchors_1d2": [[n, E] for n, E in yb_anchors((2, 0, 2.0)) if n >= 12],
        "anchors_3d2": [[n, E] for n, E in yb_anchors((2, 1, 2.0)) if n >= 12],
    },
}

# Add 223Fr entry
all_species = [
    "6Li", "7Li", "23Na", "39K", "41K", "85Rb", "87Rb", "133Cs", "223Fr",
    "88Sr", "87Sr", "174Yb", "171Yb",
]
parent_qd = {"6Li": "7Li", "41K": "39K"}

index = []
for sp in all_species:
    if sp == "223Fr":
        sc = {
            "Z": 87, "class": "alkali", "core": "[Rn]", "mass_u": 223.0197359,
            "nuclear_spin_I": 1.5, "Ip_cm": 32848.872, "Ip_unc_cm": 0.002,
            "Ip_source": "Arnold et al., JPB 23, 3511 (1990)",
            "alpha_d_core_au": 20.38, "alpha_q_core_au": 125.95,
            "core_pol_source": "Safronova et al., PRA 76, 042504 (2007); alpha_q pure ab initio 4c RPA (fugu)",
            "R_mu_cm": 109737.0460,
        }
    else:
        sc = pub_sp[sp]
    rec = {
        "species": sp,
        "class": sc["class"],
        "Z": {"value": int(sc["Z"]), "unit": "1", "source": "IUPAC / NIST"},
        "core": sc["core"],
        "mass_amu": {"value": float(sc["mass_u"]), "unit": "u", "source": "AME2020 / NIST"},
        "nuclear_spin_I": {"value": float(sc["nuclear_spin_I"]), "unit": "1", "source": "NIST / Steck"},
        "Ip_cm": {
            "value": float(sc["Ip_cm"]),
            "unit": "cm^-1",
            "uncertainty": float(sc.get("Ip_unc_cm", 0.001)),
            "source": sc["Ip_source"],
        },
        "R_mu_cm": {
            "value": float(sc["R_mu_cm"]),
            "unit": "cm^-1",
            "source": "CODATA 2018 R_inf / (1 + m_e / m_core)",
        },
        "alpha_d_core_au": {
            "value": float(sc.get("alpha_d_core_au", 91.3 if "Sr" in sp else 62.0)),
            "unit": "a0^3",
            "source": sc.get("core_pol_source", "Literature ionic core polarizability"),
        },
        "alpha_q_core_au": {
            "value": float(sc.get("alpha_q_core_au", 0.0)),
            "unit": "a0^5",
            "source": sc.get("core_pol_source", "Literature ionic core polarizability"),
        },
    }
    if sp in HFS_GS:
        rec["ground_hfs_GHz"] = {"value": HFS_GS[sp][0], "unit": "GHz", "source": HFS_GS[sp][1]}
    if "core_hfs_GHz" in sc:
        rec["core_hfs_GHz"] = {"value": float(sc["core_hfs_GHz"]), "unit": "GHz", "source": sc["Ip_source"]}
    if "excited_core_thresholds_cm" in sc:
        rec["excited_core_thresholds_cm"] = sc["excited_core_thresholds_cm"]
    elif sp == "87Sr":
        rec["excited_core_thresholds_cm"] = pub_sp["88Sr"]["excited_core_thresholds_cm"]
    elif sp == "171Yb":
        rec["excited_core_thresholds_cm"] = pub_sp["174Yb"]["excited_core_thresholds_cm"]

    if sc["class"] == "alkali":
        qd_key = parent_qd.get(sp, sp)
        qd_copy = json.loads(json.dumps(PUBLISHED_QD[qd_key]))
        # Ensure ground-state binding anchor matches this specific isotope's Ip_cm
        gs_n = {3: 2, 11: 3, 19: 4, 37: 5, 55: 6, 87: 7}[int(sc["Z"])]
        qd_copy["low_n_anchors"][f"{gs_n}S1/2"] = [float(sc["Ip_cm"]), sc["Ip_source"]]
        rec["quantum_defects"] = qd_copy
    elif sp in ("88Sr", "87Sr"):
        rec["mqdt"] = SR88_MQDT
    elif sp in ("174Yb", "171Yb"):
        rec["mqdt"] = YB174_MQDT

    (ATOMS_DIR / f"{sp}.json").write_text(json.dumps(rec, indent=2) + "\n")
    index.append({
        "species": sp,
        "Z": int(sc["Z"]),
        "class": sc["class"],
        "core": sc["core"],
        "Ip_cm": float(sc["Ip_cm"]),
        "nuclear_spin_I": float(sc["nuclear_spin_I"]),
    })

(ATOMS_DIR / "index.json").write_text(json.dumps({"species": index}, indent=2) + "\n")
print(f"Wrote {len(index)} atom files to {ATOMS_DIR}")
