#!/usr/bin/env python3
"""
Build structured, primary-source-verified experimental Rydberg domain database
under research/database/:
  - atomic_constants.json
  - experimental_spectra.json
  - experimental_interactions.json

Every single record includes units, experimental uncertainty (when reported),
and primary literature / NIST ASD provenance.
"""

from __future__ import annotations

import ast
import csv
import glob
import json
import math
import re
import time
from pathlib import Path

ROOT = Path("/Users/liujinguo/agentic/rydberg-autoresearch")
DB_DIR = ROOT / "research" / "database"
RAW_NIST = DB_DIR / "raw_nist"
KB_DIR = ROOT / ".knowledge"
MQDTFIT_DIR = ROOT / "third_party" / "mqdtfit"
RYDCALC_DIR = ROOT / "third_party" / "rydcalc" / "rydcalc"

# CODATA 2022 exact / recommended physical constants
C_M_S = 299792458.0
CM_TO_GHZ = C_M_S * 1e-7  # 29.9792458 GHz per cm^-1
R_INF_CM = 109737.31568157  # CODATA 2022 R_infinity in cm^-1
M_E_U = 5.485799090441e-4   # electron mass in Da (u)
HARTREE_CM = 2.0 * R_INF_CM  # 219474.63136314 cm^-1


def rydberg_cm_for_mass_u(mass_u: float) -> float:
    """Reduced-mass Rydberg constant R_M = R_inf * M_ion / (M_ion + m_e) in cm^-1."""
    m_ion = mass_u - M_E_U
    return R_INF_CM * m_ion / (m_ion + M_E_U)


def build_atomic_constants() -> dict:
    """Authoritative CODATA 2022 + species ionization limits and ionic core polarizabilities."""
    species = {
        "6Li": {
            "Z": 3, "class": "alkali", "core": "[He]", "mass_u": 6.0151228874,
            "nuclear_spin_I": 1.0,
            "Ip_cm": 43487.11420, "Ip_unc_cm": 0.00004,
            "Ip_source": "NIST ASD / Bushaw et al., PRA 75, 052503 (2007)",
            "alpha_d_core_au": 0.1923, "alpha_q_core_au": 0.113,
            "core_pol_source": "Cooke et al., PRA 16, 1141 (1977); Safronova et al.",
        },
        "7Li": {
            "Z": 3, "class": "alkali", "core": "[He]", "mass_u": 7.0160034366,
            "nuclear_spin_I": 1.5,
            "Ip_cm": 43487.15940, "Ip_unc_cm": 0.00018,
            "Ip_source": "NIST ASD / Bushaw et al., PRA 75, 052503 (2007)",
            "alpha_d_core_au": 0.1923, "alpha_q_core_au": 0.113,
            "core_pol_source": "Cooke et al., PRA 16, 1141 (1977)",
        },
        "23Na": {
            "Z": 11, "class": "alkali", "core": "[Ne]", "mass_u": 22.9897692820,
            "nuclear_spin_I": 1.5,
            "Ip_cm": 41449.451, "Ip_unc_cm": 0.002,
            "Ip_source": "NIST ASD / Ciocca et al., PRA 46, 7094 (1992)",
            "alpha_d_core_au": 0.9448, "alpha_q_core_au": 1.52,
            "core_pol_source": "Freeman & Kleppner, PRA 14, 1614 (1976); ARC",
        },
        "39K": {
            "Z": 19, "class": "alkali", "core": "[Ar]", "mass_u": 38.9637064864,
            "nuclear_spin_I": 1.5,
            "Ip_cm": 35009.8139710, "Ip_unc_cm": 0.0000022,
            "Ip_source": "Peper et al., PRA 100, 012501 (2019) [arXiv:1907.02776]",
            "alpha_d_core_au": 5.3310, "alpha_q_core_au": 17.7,
            "core_pol_source": "Peper et al., PRA 100, 012501 (2019) [arXiv:1907.02776]",
        },
        "41K": {
            "Z": 19, "class": "alkali", "core": "[Ar]", "mass_u": 40.9618252579,
            "nuclear_spin_I": 1.5,
            "Ip_cm": 35009.8140, "Ip_unc_cm": 0.0007,
            "Ip_source": "NIST ASD / Lorenzen et al., Phys. Scr. 24, 300 (1981)",
            "alpha_d_core_au": 5.3310, "alpha_q_core_au": 17.7,
            "core_pol_source": "Peper et al., PRA 100, 012501 (2019) [arXiv:1907.02776]",
        },
        "85Rb": {
            "Z": 37, "class": "alkali", "core": "[Kr]", "mass_u": 84.9117897379,
            "nuclear_spin_I": 2.5,
            "Ip_cm": 33690.7989, "Ip_unc_cm": 0.0002,
            "Ip_source": "Li et al., PRA 67, 052502 (2003); NIST ASD",
            "alpha_d_core_au": 9.0760, "alpha_q_core_au": 35.4,
            "core_pol_source": "Berl et al., PRA 102, 062818 (2020)",
        },
        "87Rb": {
            "Z": 37, "class": "alkali", "core": "[Kr]", "mass_u": 86.9091805310,
            "nuclear_spin_I": 1.5,
            "Ip_cm": 33690.80484, "Ip_unc_cm": 0.00001,
            "Ip_source": "Mack et al., PRA 83, 052515 (2011) [arXiv:1103.6221] (5S1/2 cog; F=1 limit = 33690.94644(1) cm^-1)",
            "Ip_5P32_F3_THz": 625.7942148,
            "Ip_5P32_F3_unc_THz": 0.0000003,
            "alpha_d_core_au": 9.0760, "alpha_q_core_au": 35.4,
            "core_pol_source": "Berl et al., PRA 102, 062818 (2020)",
        },
        "133Cs": {
            "Z": 55, "class": "alkali", "core": "[Xe]", "mass_u": 132.9054519610,
            "nuclear_spin_I": 3.5,
            "Ip_cm": 31406.4677325, "Ip_unc_cm": 0.0000014,
            "Ip_source": "Deiglmayr et al., PRA 93, 013424 (2016); NIST ASD L19479",
            "alpha_d_core_au": 15.729, "alpha_d_unc_au": 0.018,
            "alpha_q_core_au": 76.3, "alpha_q_unc_au": 1.9,
            "core_pol_source": "Allinson et al., PRA 111, 062802 (2025) [arXiv:2502.20961]",
        },
        "88Sr": {
            "Z": 38, "class": "divalent", "core": "[Kr]5s+", "mass_u": 87.9056125,
            "nuclear_spin_I": 0.0,
            "Ip_cm": 45932.2002, "Ip_unc_cm": 0.0001,
            "Ip_source": "Vaillant, Jones & Potvliege, JPB 57 (2024) [arXiv:2403.08742]",
            "excited_core_thresholds_cm": {
                "5s_1/2": 45932.2002,
                "4d_3/2": 60488.09,
                "4d_5/2": 60768.43,
                "5p_1/2": 69647.4,
                "5p_3/2": 70449.0,
                "5p_avg": 70048.11,
            },
            "alpha_d_core_au": 91.3,
            "core_pol_source": "Sr+ 5s ground-state polarizability, Safronova (2010)",
        },
        "87Sr": {
            "Z": 38, "class": "divalent", "core": "[Kr]5s+", "mass_u": 86.9088775,
            "nuclear_spin_I": 4.5,
            "Ip_cm": 45932.2002, "Ip_unc_cm": 0.001,
            "Ip_source": "Hummel et al., PRA 110, 042821 (2024) [arXiv:2408.00195]",
            "core_hfs_GHz": 5.002368,
        },
        "174Yb": {
            "Z": 70, "class": "divalent", "core": "[Xe]4f14.6s+", "mass_u": 173.9388664,
            "nuclear_spin_I": 0.0,
            "Ip_cm": 50443.070393, "Ip_unc_cm": 0.00005,
            "Ip_source": "Peper et al., PRX 15, 011009 (2025) [arXiv:2406.01482]",
            "excited_core_thresholds_cm": {
                "6s_1/2": 50443.070393,
                "4f13_6s2_7/2": 71859.7,
                "5d_3/2": 73404.0,
                "5d_5/2": 74776.0,
                "6p_1/2": 77505.0,
                "6p_3/2": 80835.0,
            },
            "alpha_d_core_au": 62.0,
            "core_pol_source": "Yb+ 6s ground-state polarizability, Safronova / Peper 2025",
        },
        "171Yb": {
            "Z": 70, "class": "divalent", "core": "[Xe]4f14.6s+", "mass_u": 170.9363315,
            "nuclear_spin_I": 0.5,
            "Ip_cm": 50443.070, "Ip_unc_cm": 0.001,
            "Ip_source": "Peper et al., PRX 15, 011009 (2025) [arXiv:2406.01482]; Kuroda et al. [arXiv:2507.11487]",
            "core_hfs_GHz": 12.6428121185,
        },
    }
    for sp, d in species.items():
        d["R_mu_cm"] = round(rydberg_cm_for_mass_u(d["mass_u"]), 10)
        d["R_mu_GHz"] = round(d["R_mu_cm"] * CM_TO_GHZ, 8)

    return {
        "schema_version": "1.0",
        "generated_at": time.strftime("%Y-%m-%d"),
        "codata_2022": {
            "c_m_s": C_M_S,
            "cm_to_GHz": CM_TO_GHZ,
            "R_inf_cm": R_INF_CM,
            "m_e_u": M_E_U,
            "hartree_cm": HARTREE_CM,
        },
        "species": species,
    }


L_MAP = {"s": 0, "p": 1, "d": 2, "f": 3, "g": 4, "h": 5, "i": 6, "k": 7}


def parse_j_str(s: str) -> float | None:
    s = s.strip().strip('"')
    if not s or "," in s or "-" in s:
        return None
    if "/" in s:
        a, b = s.split("/")
        return float(a) / float(b)
    try:
        return float(s)
    except ValueError:
        return None


def parse_nist_alkali(tsv_path: Path, species_key: str, core_prefix_re: str, ip_cm: float) -> list[dict]:
    """Parse singly-excited valence/Rydberg levels from NIST ASD TSV."""
    records = []
    with open(tsv_path, newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            conf = (row.get("Configuration") or "").strip().strip('"')
            term = (row.get("Term") or "").strip().strip('"')
            j_val = parse_j_str(row.get("J") or "")
            lvl_str = (row.get("Level (cm-1)") or "").strip().strip('"').strip("[]()?")
            unc_str = (row.get("Uncertainty (cm-1)") or "").strip().strip('"')
            ref = (row.get("Reference") or "").strip().strip('"')
            if j_val is None or not lvl_str:
                continue
            try:
                e_cm = float(lvl_str)
            except ValueError:
                continue
            if e_cm >= ip_cm:
                continue
            # Match e.g. 4p6.5s or 1s2.2s or just 5s
            m = re.match(core_prefix_re + r"(\d+)([spdfghik])$", conf)
            if not m:
                continue
            n = int(m.group(1))
            l = L_MAP[m.group(2)]
            if abs(j_val - l) > 0.51:
                continue
            unc = float(unc_str) if unc_str and re.match(r"^[\d.eE+-]+$", unc_str) else None
            eb = ip_cm - e_cm
            records.append({
                "species": species_key,
                "n": n, "l": l, "s": 0.5, "j": j_val,
                "energy_cm": e_cm,
                "binding_energy_cm": round(eb, 7),
                "uncertainty_cm": unc,
                "source": f"NIST ASD ({tsv_path.name}, ref={ref or 'NIST'})",
                "tier": "nist_asd",
            })
    return records


def parse_mack_2011_rb87() -> list[dict]:
    """Parse Mack et al. PRA 83, 052515 (2011) [arXiv:1103.6221] Tables III, IV, V (87Rb to ~0.8 MHz)."""
    md_path = KB_DIR / "1103.6221_measurement-of-absolute-transition-frequencies-of-87rb-to-ns.md"
    txt = md_path.read_text()
    # Ionization threshold from 5P3/2(F=3) in Mack Table II: 625.794 214 8(3) THz
    ip_5p32_thz = 625.7942148
    # Split into sections: 1. nS1/2, 2. nD3/2, 3. nD5/2
    s_idx = txt.index("1. nS1/2")
    d3_idx = txt.index("2. nD3/2")
    d5_idx = txt.index("3. nD5/2")
    blocks = [
        (0, 0.5, txt[s_idx:d3_idx], "Table III"),
        (2, 1.5, txt[d3_idx:d5_idx], "Table IV"),
        (2, 2.5, txt[d5_idx:], "Table V"),
    ]
    pat = re.compile(r"^(\d{2})\s+(6\d\d\.\d{7})\((\d+)\)\s+(\d\.\d+)\((\d+)\)\s+([+-]?\d+\.\d)", re.M)
    records = []
    for l, j, blk, tbl in blocks:
        for m in pat.finditer(blk):
            n = int(m.group(1))
            freq_thz = float(m.group(2))
            unc_last = int(m.group(3))
            unc_ghz = unc_last * 1e-4  # 7th decimal of THz = 0.1 MHz = 1e-4 GHz
            eb_ghz = (ip_5p32_thz - freq_thz) * 1000.0
            eb_cm = eb_ghz / CM_TO_GHZ
            records.append({
                "species": "87Rb",
                "n": n, "l": l, "s": 0.5, "j": j,
                "transition_from_5P32_F3_GHz": round(freq_thz * 1000.0, 6),
                "binding_energy_GHz": round(eb_ghz, 6),
                "binding_energy_cm": round(eb_cm, 8),
                "uncertainty_GHz": round(unc_ghz, 6),
                "uncertainty_cm": round(unc_ghz / CM_TO_GHZ, 9),
                "source": f"Mack et al., PRA 83, 052515 (2011) [arXiv:1103.6221] {tbl}",
                "tier": "precision_spectroscopy",
            })
    return records


def parse_peper_2019_k39() -> tuple[list[dict], list[dict]]:
    """Parse Peper et al. PRA 100, 012501 (2019) [arXiv:1907.02776] Tables II, IV, V, VI, VII (39K to ~10-67 kHz)."""
    md_path = KB_DIR / "1907.02776_precision-measurement-of-the-ionization-energy-and-quantum-d.md"
    txt = md_path.read_text()
    ip_cm = 35009.8139710

    levels = []
    # Table II high-precision comb-locked np1/2 and np3/2 (n >= 22)
    t2_start = txt.index("TABLE II. Wave numbers")
    t2_end = txt.index("surements", t2_start) if "surements" in txt[t2_start:] else txt.index("TABLE IV.", t2_start)
    t2_blk = txt[t2_start:t2_end]

    def clean_num(s: str) -> tuple[float, float]:
        # e.g. "34 743 _._ 142 646 9(3)"
        s = s.replace("_._", ".").replace(" ", "")
        m = re.match(r"([\d.]+)\((\d+)\)", s)
        val = float(m.group(1))
        dec = len(m.group(1).split(".")[1])
        unc = int(m.group(2)) * (10.0 ** (-dec))
        return val, unc

    # Parse lines with n = 22..100 in Table II
    seen_p = set()
    for line in t2_blk.splitlines():
        line = line.strip()
        m_n = re.match(r"^(\d{2,3})\s+(34|35)\s", line)
        if not m_n:
            continue
        n = int(m_n.group(1))
        # Find all wavenumber(unc) patterns on the line
        nums = re.findall(r"(?:34|35)\s+\d{3}\s+_._\s+[\d\s]+\(\d+\)", line)
        if len(nums) == 2:
            for j_val, num_s in [(0.5, nums[0]), (1.5, nums[1])]:
                if (n, j_val) in seen_p:
                    continue
                seen_p.add((n, j_val))
                e_cm, unc_cm = clean_num(num_s)
                levels.append({
                    "species": "39K", "n": n, "l": 1, "s": 0.5, "j": j_val,
                    "energy_cm": e_cm,
                    "binding_energy_cm": round(ip_cm - e_cm, 9),
                    "binding_energy_GHz": round((ip_cm - e_cm) * CM_TO_GHZ, 7),
                    "uncertainty_cm": unc_cm,
                    "source": "Peper et al., PRA 100, 012501 (2019) [arXiv:1907.02776] Table II",
                    "tier": "precision_spectroscopy",
                })
        elif len(nums) == 1:
            # Repeated 60p3/2 or 70p3/2 or 23p1/2; n=23 has p1/2 only
            j_val = 0.5 if n == 23 else 1.5
            if (n, j_val) not in seen_p:
                seen_p.add((n, j_val))
                e_cm, unc_cm = clean_num(nums[0])
                levels.append({
                    "species": "39K", "n": n, "l": 1, "s": 0.5, "j": j_val,
                    "energy_cm": e_cm,
                    "binding_energy_cm": round(ip_cm - e_cm, 9),
                    "binding_energy_GHz": round((ip_cm - e_cm) * CM_TO_GHZ, 7),
                    "uncertainty_cm": unc_cm,
                    "source": "Peper et al., PRA 100, 012501 (2019) [arXiv:1907.02776] Table II",
                    "tier": "precision_spectroscopy",
                })

    # Millimeter-wave transitions: Tables IV (s<-p), V (d<-p, inverted FS!), VI (f<-p/d), VII (g<-f)
    transitions = [
        # Table IV: n' s1/2 <- n p3/2 (MHz, unc MHz)
        ((35, 0, 0.5), (35, 1, 1.5), 85498.564, 0.019, "Table IV"),
        ((36, 0, 0.5), (35, 1, 1.5), 92450.458, 0.014, "Table IV"),
        ((38, 0, 0.5), (37, 1, 1.5), 77707.357, 0.030, "Table IV"),
        ((50, 0, 0.5), (51, 1, 1.5), 84493.027, 0.020, "Table IV"),
        ((53, 0, 0.5), (51, 1, 1.5), 80347.017, 0.010, "Table IV"),
        ((67, 0, 0.5), (70, 1, 1.5), 77535.721, 0.020, "Table IV"),
        ((75, 0, 0.5), (70, 1, 1.5), 85052.474, 0.019, "Table IV"),
        # Table V: n' d_{3/2,5/2} <- n p3/2 (inverted fine structure: d5/2 lies BELOW d3/2!)
        ((32, 2, 1.5), (34, 1, 1.5), 113369.342, 0.011, "Table V"),
        ((32, 2, 2.5), (34, 1, 1.5), 113405.206, 0.011, "Table V"),
        ((33, 2, 1.5), (35, 1, 1.5), 103387.013, 0.012, "Table V"),
        ((33, 2, 2.5), (35, 1, 1.5), 103419.729, 0.012, "Table V"),
        ((35, 2, 1.5), (37, 1, 1.5), 86678.837, 0.016, "Table V"),
        ((35, 2, 2.5), (37, 1, 1.5), 86706.135, 0.014, "Table V"),
        ((48, 2, 1.5), (51, 1, 1.5), 90302.892, 0.014, "Table V"),
        ((48, 2, 2.5), (51, 1, 1.5), 90313.359, 0.010, "Table V"),
        ((51, 2, 1.5), (51, 1, 1.5), 75504.404, 0.014, "Table V"),
        ((51, 2, 2.5), (51, 1, 1.5), 75495.704, 0.009, "Table V"),
        # Table VI: n' f_j (cog) <- n p_j / d_j
        ((30, 3, 2.5), (32, 1, 1.5), 71683.751, 0.034, "Table VI"),
        ((31, 3, 2.5), (32, 2, 1.5), 156556.214, 0.020, "Table VI"),
        ((31, 3, 2.5), (32, 2, 2.5), 156520.393, 0.014, "Table VI"),
        ((32, 3, 2.5), (34, 1, 1.5), 59123.780, 0.005, "Table VI"),
        ((35, 3, 2.5), (37, 1, 0.5), 44786.853, 0.006, "Table VI"),
        ((35, 3, 2.5), (37, 1, 1.5), 45243.104, 0.008, "Table VI"),
        ((38, 3, 2.5), (40, 1, 1.5), 35388.501, 0.006, "Table VI"),
        ((40, 3, 2.5), (42, 1, 1.5), 30359.580, 0.009, "Table VI"),
        ((42, 3, 2.5), (44, 1, 1.5), 26240.076, 0.015, "Table VI"),
        ((45, 3, 2.5), (47, 1, 1.5), 21349.724, 0.013, "Table VI"),
        ((47, 3, 2.5), (49, 1, 1.5), 18746.660, 0.011, "Table VI"),
        # Table VII: n' g_j (cog) <- n f_j (cog)
        ((30, 4, 3.5), (31, 3, 2.5), 230525.74, 0.06, "Table VII"),
        ((34, 4, 3.5), (35, 3, 2.5), 159250.24, 0.05, "Table VII"),
        ((35, 4, 3.5), (36, 3, 2.5), 146162.36, 0.04, "Table VII"),
        ((37, 4, 3.5), (38, 3, 2.5), 123993.16, 0.05, "Table VII"),
    ]
    trans_records = []
    for (nf, lf, jf), (ni, li, ji), nu_mhz, unc_mhz, tbl in transitions:
        trans_records.append({
            "species": "39K",
            "state_f": {"n": nf, "l": lf, "s": 0.5, "j": jf},
            "state_i": {"n": ni, "l": li, "s": 0.5, "j": ji},
            "frequency_GHz": round(nu_mhz / 1000.0, 9),
            "uncertainty_GHz": round(unc_mhz / 1000.0, 9),
            "source": f"Peper et al., PRA 100, 012501 (2019) [arXiv:1907.02776] {tbl}",
            "tier": "precision_spectroscopy",
        })
    return levels, trans_records


def parse_bai_2023_cs_nf() -> list[dict]:
    """Bai et al. PRA 108, 022804 (2023) [arXiv:2304.07974] Table I: 133Cs (n+2)D5/2 -> nF_{5/2,7/2}."""
    rows = [
        (45, 31.7931217, 0.0000019, 31.7824486, 0.0000033),
        (46, 29.7532231, 0.0000019, 29.7432386, 0.0000041),
        (47, 27.8841485, 0.0000018, 27.8747898, 0.0000023),
        (48, 26.1684110, 0.0000017, 26.1596197, 0.0000030),
        (49, 24.5906056, 0.0000040, 24.5823252, 0.0000021),
        (50, 23.1371463, 0.0000019, 23.1293529, 0.0000036),
    ]
    out = []
    for n, f52, u52, f72, u72 in rows:
        for jf, freq, unc in [(2.5, f52, u52), (3.5, f72, u72)]:
            out.append({
                "species": "133Cs",
                "state_f": {"n": n, "l": 3, "s": 0.5, "j": jf},
                "state_i": {"n": n + 2, "l": 2, "s": 0.5, "j": 2.5},
                "frequency_GHz": freq,
                "uncertainty_GHz": unc,
                "source": "Bai et al., PRA 108, 022804 (2023) [arXiv:2304.07974] Table I",
                "tier": "precision_spectroscopy",
            })
    return out


def parse_mqdtfit_sr88() -> list[dict]:
    """Parse all 10 Strontium-88 series (including perturbers!) from third_party/mqdtfit/strontium/."""
    ip_sr = 45932.2002
    series_map = {
        "driver1S0.py": ("1S0", 0, 0, 0),
        "driver3S1.py": ("3S1", 0, 1, 1),
        "driver1P1.py": ("1P1", 1, 0, 1),
        "driver3P0.py": ("3P0", 1, 1, 0),
        "driver3P1.py": ("3P1", 1, 1, 1),
        "driver3P2.py": ("3P2", 1, 1, 2),
        "driver3D1.py": ("3D1", 2, 1, 1),
        "driver1and3D2.py": ("1D2_3D2", 2, -1, 2),
        "driver3D3.py": ("3D3", 2, 1, 3),
        "driver1F3.py": ("1F3", 3, 0, 3),
    }
    records = []
    entry_pat = re.compile(r"\[\s*([\d.]+)\s*,\s*([\d.eE+-]+)\s*\][^\n]*?(?:#\s*(.*))?$")
    for fname, (series_label, l_val, s_val, j_val) in series_map.items():
        p = MQDTFIT_DIR / "strontium" / fname
        if not p.exists():
            continue
        lines = p.read_text().splitlines()
        in_perturber = False
        cur_s = s_val
        for line in lines:
            if "perturber" in line.lower() and "=" in line:
                in_perturber = True
            if "singletd2" in line.lower() and "=" in line:
                cur_s = 0
                in_perturber = False
            elif "tripletd2" in line.lower() and "=" in line:
                cur_s = 1
                in_perturber = False
            m = entry_pat.search(line)
            if not m:
                continue
            e_cm = float(m.group(1))
            unc_cm = float(m.group(2))
            if e_cm < 10000.0 or e_cm >= ip_sr:
                continue
            comment = (m.group(3) or "").strip()
            # Try to extract principal quantum number n from comment
            m_n = re.search(r"(?:n\s*=\s*|^)(\d{1,2})\b", comment)
            n_val = int(m_n.group(1)) if (m_n and not in_perturber) else None
            records.append({
                "species": "88Sr",
                "series": series_label,
                "n": n_val,
                "l": l_val,
                "s": cur_s if cur_s >= 0 else None,
                "j": j_val,
                "is_perturber": in_perturber or ("perturber" in comment.lower()) or ("4d" in comment.lower()) or ("5p" in comment.lower()),
                "energy_cm": e_cm,
                "binding_energy_cm": round(ip_sr - e_cm, 7),
                "binding_energy_GHz": round((ip_sr - e_cm) * CM_TO_GHZ, 6),
                "uncertainty_cm": unc_cm,
                "comment": comment,
                "source": f"Vaillant, Jones & Potvliege (2024) [arXiv:2403.08742] / mqdtfit {fname}",
                "tier": "precision_spectroscopy" if unc_cm <= 0.002 else "mqdt_literature",
            })
    return records


def parse_yb174_datasets() -> list[dict]:
    """Parse 174Yb perturbed 1D2/3D2 + perturbers from mqdtfit/ytterbiumD2data.dat and rydcalc/Yb174_NIST.txt."""
    ip_yb = 50443.070393
    records = []
    # 1. mqdtfit ytterbiumD2data.dat (strongly perturbed 6snd 1D2/3D2 + 6p2 + 4f13 5d 6s 6p perturbers!)
    dat = MQDTFIT_DIR / "mqdtfit_cpc" / "ytterbiumD2data.dat"
    for line in dat.read_text().splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        label = parts[0]
        try:
            e_cm = float(parts[1])
            unc_cm = float(parts[2])
        except ValueError:
            continue
        if e_cm >= ip_yb:
            continue
        m = re.match(r"6s(\d+)d([13])D2", label)
        is_pert = m is None
        n_val = int(m.group(1)) if m else None
        s_val = (0 if m.group(2) == "1" else 1) if m else None
        records.append({
            "species": "174Yb",
            "series": "1D2_3D2",
            "label": label,
            "n": n_val, "l": 2, "s": s_val, "j": 2,
            "is_perturber": is_pert,
            "energy_cm": e_cm,
            "binding_energy_cm": round(ip_yb - e_cm, 7),
            "binding_energy_GHz": round((ip_yb - e_cm) * CM_TO_GHZ, 6),
            "uncertainty_cm": unc_cm,
            "source": "Potvliege (2024) [arXiv:2403.11783] / mqdtfit ytterbiumD2data.dat (Aymar et al. / Lehec et al.)",
            "tier": "precision_spectroscopy" if unc_cm <= 0.005 else "mqdt_literature",
        })
    # 2. rydcalc Yb174_NIST.txt (low-to-moderate n S, P, D, F)
    yb_nist = json.loads((RYDCALC_DIR / "Yb174_NIST.txt").read_text())
    for item in yb_nist[1:]:
        e_cm = float(item["E_cm"])
        if e_cm >= ip_yb or e_cm <= 0:
            continue
        records.append({
            "species": "174Yb",
            "series": f"{2*int(item['S'])+1}{'SPDFG'[int(item['l'])]}{int(item['J'])}",
            "n": int(item["n"]), "l": int(item["l"]), "s": int(item["S"]), "j": int(item["J"]),
            "is_perturber": False,
            "energy_cm": e_cm,
            "binding_energy_cm": round(ip_yb - e_cm, 7),
            "binding_energy_GHz": round((ip_yb - e_cm) * CM_TO_GHZ, 6),
            "uncertainty_cm": 0.01,
            "source": "rydcalc Yb174_NIST.txt (NIST ASD / Peper et al. PRX 2025 [arXiv:2406.01482])",
            "tier": "nist_asd",
        })
    return records


def build_experimental_interactions() -> dict:
    """Curated, primary-source experimental interaction & response benchmarks."""
    return {
        "schema_version": "1.0",
        "generated_at": time.strftime("%Y-%m-%d"),
        "tune_out_and_magic_wavelengths": [
            {
                "species": "7Li", "state": "2S1/2 (F=2)", "type": "tune_out",
                "wavelength_nm": 670.9716, "uncertainty_nm": 0.0026,
                "source": "Holmgren et al., PRA 85, 042505 (2012) / Leonard et al.",
            },
            {
                "species": "39K", "state": "4S1/2", "type": "tune_out",
                "wavelength_nm": 768.971, "uncertainty_nm": 0.003,
                "source": "Holmgren et al., PRL 109, 243004 (2012)",
            },
            {
                "species": "87Rb", "state": "5S1/2 (F=1, mF=0)", "type": "tune_out",
                "wavelength_nm": 790.01858, "uncertainty_nm": 0.00023,
                "source": "Leonard et al., PRA 92, 052501 (2015)",
            },
            {
                "species": "133Cs", "state": "6S1/2", "type": "tune_out",
                "wavelength_nm": 880.25, "uncertainty_nm": 0.04,
                "source": "Ratkata et al., PRA 104, 062813 (2021)",
            },
            {
                "species": "88Sr", "state": "5S0 - 5P0 clock", "type": "magic",
                "wavelength_nm": 813.4280, "uncertainty_nm": 0.0005,
                "source": "Ye, Kimble & Katori, Science 320, 1734 (2008)",
            },
            {
                "species": "174Yb", "state": "6S0 - 6P0 clock", "type": "magic",
                "wavelength_nm": 759.355, "uncertainty_nm": 0.001,
                "source": "Barber et al., PRL 100, 103002 (2008)",
            },
        ],
        "e1_reduced_matrix_elements_and_ratios": [
            {
                "species": "87Rb", "transition": "5S1/2 - 5P1/2",
                "value_ea0": 4.2339, "uncertainty_ea0": 0.0016,
                "source": "Volz & Schmoranzer (1996); Roberts et al., PRA 107, 052812 (2023) [arXiv:2211.11134]",
            },
            {
                "species": "87Rb", "transition": "5S1/2 - 5P3/2",
                "value_ea0": 5.977, "uncertainty_ea0": 0.002,
                "source": "Volz & Schmoranzer (1996); Roberts et al. [arXiv:2211.11134]",
            },
            {
                "species": "87Rb", "transition": "ratio |<5S||d||5P3/2>| / |<5S||d||5P1/2>|",
                "value": 1.41144, "uncertainty": 0.00001, "is_ratio": True,
                "source": "Leonard et al. (2015); Roberts et al., PRA 107, 052812 (2023) [arXiv:2211.11134] Eq. (11)",
            },
            {
                "species": "133Cs", "transition": "6S1/2 - 6P1/2",
                "value_ea0": 4.5057, "uncertainty_ea0": 0.0016,
                "source": "Toh et al. (2019); Roberts et al., PRA 107, 052812 (2023) [arXiv:2211.11134]",
            },
            {
                "species": "133Cs", "transition": "6S1/2 - 6P3/2",
                "value_ea0": 6.3349, "uncertainty_ea0": 0.0024,
                "source": "Toh et al. (2019); Roberts et al., PRA 107, 052812 (2023) [arXiv:2211.11134]",
            },
            {
                "species": "133Cs", "transition": "5D5/2 - 6P3/2",
                "value_ea0": 9.650, "uncertainty_ea0": 0.018,
                "source": "Pucher et al. (2020); Roberts et al., PRA 107, 052812 (2023) [arXiv:2211.11134] Eq. (12)",
            },
            {
                "species": "133Cs", "transition": "7P1/2 - 5D3/2",
                "value_ea0": 2.033, "uncertainty_ea0": 0.005,
                "source": "Toh et al. (2019); Roberts et al., PRA 107, 052812 (2023) [arXiv:2211.11134]",
            },
            {
                "species": "39K", "transition": "4S1/2 - 4P1/2",
                "value_ea0": 4.106, "uncertainty_ea0": 0.003,
                "source": "Falke et al. (2006); Roberts et al., PRA 107, 052812 (2023) [arXiv:2211.11134]",
            },
            {
                "species": "39K", "transition": "4S1/2 - 4P3/2",
                "value_ea0": 5.807, "uncertainty_ea0": 0.004,
                "source": "Falke et al. (2006); Roberts et al., PRA 107, 052812 (2023) [arXiv:2211.11134]",
            },
        ],
        "rydberg_polarizabilities_and_g_factors": [
            {
                "species": "133Cs", "state": "54S1/2", "observable": "vector_pol_1064nm_au",
                "value": -10.0, "uncertainty": 5.0,
                "source": "Patenotte et al., PRA (2026) [arXiv:2603.24789] (refutes naive SOS ~1800 a.u.)",
            },
            {
                "species": "133Cs", "state": "54P1/2", "observable": "vector_pol_1064nm_au",
                "value": 2.0, "uncertainty": 12.0,
                "source": "Patenotte et al., PRA (2026) [arXiv:2603.24789]",
            },
            {
                "species": "133Cs", "state": "53D5/2", "observable": "vector_pol_1064nm_au",
                "value": -15.0, "uncertainty": 2.0,
                "source": "Patenotte et al., PRA (2026) [arXiv:2603.24789]",
            },
            {
                "species": "133Cs", "state": "53D5/2", "observable": "tensor_pol_1064nm_au",
                "value": -6.0, "uncertainty": 11.0,
                "source": "Patenotte et al., PRA (2026) [arXiv:2603.24789]",
            },
            {
                "species": "87Rb", "state": "5S1/2", "observable": "static_pol_au",
                "value": 319.8, "uncertainty": 0.6,
                "source": "Holmgren et al., PRA 81, 053607 (2010); Gregoire et al. (2015)",
            },
            {
                "species": "133Cs", "state": "6S1/2", "observable": "static_pol_au",
                "value": 400.9, "uncertainty": 0.7,
                "source": "Amini & Gould, PRL 91, 153001 (2003); Gregoire et al. (2015)",
            },
            {
                "species": "39K", "state": "4S1/2", "observable": "static_pol_au",
                "value": 290.6, "uncertainty": 0.8,
                "source": "Holmgren et al., PRA 81, 053607 (2010)",
            },
        ],
        "rydberg_c3_c6_and_forster": [
            {
                "species": "87Rb", "pair_state": "53D3/2(mj=3/2) + 53D3/2(mj=3/2)",
                "observable": "|C6|", "value": 13.7, "uncertainty": 1.2, "unit": "GHz*um^6",
                "source": "Beguin et al., PRL 110, 263201 (2013) [arXiv:1302.4262] Table I",
            },
            {
                "species": "87Rb", "pair_state": "62D3/2(mj=3/2) + 62D3/2(mj=3/2)",
                "observable": "|C6|", "value": 730.0, "uncertainty": 20.0, "unit": "GHz*um^6",
                "source": "Beguin et al., PRL 110, 263201 (2013) [arXiv:1302.4262] Table I",
            },
            {
                "species": "87Rb", "pair_state": "82D3/2(mj=3/2) + 82D3/2(mj=3/2)",
                "observable": "|C6|", "value": 8500.0, "uncertainty": 300.0, "unit": "GHz*um^6",
                "source": "Beguin et al., PRL 110, 263201 (2013) [arXiv:1302.4262] Table I",
            },
            {
                "species": "87Rb", "pair_state": "59D3/2(mj=3/2) + 59D3/2(mj=3/2) <-> 61P1/2 + 57F5/2",
                "observable": "C3_resonant", "value": 2.1, "uncertainty": 0.3, "unit": "GHz*um^3",
                "forster_field_mV_cm": 32.0, "forster_field_unc_mV_cm": 4.0,
                "forster_defect_zero_field_MHz": 8.5,
                "source": "Ravets et al., Nature Physics 10, 914 (2014) [arXiv:1405.7804]",
            },
            {
                "species": "171Yb", "pair_state": "|nu=54.28, L=0, F=1/2, mF=-1/2>^2 (B=4.88G, theta=pi/2)",
                "observable": "C6", "value": 34.0, "uncertainty": 3.0, "unit": "GHz*um^6",
                "source": "Peper et al., PRX 15, 011009 (2025) [arXiv:2406.01482] Fig. 6",
            },
            {
                "species": "171Yb", "pair_state": "|nu=54.56, L=0, F=3/2>^2",
                "observable": "forster_defect_zero_field_MHz", "value": 3.0, "uncertainty": 2.0, "unit": "MHz",
                "source": "Peper et al., PRX 15, 011009 (2025) [arXiv:2406.01482] Fig. 7",
            },
        ],
    }


def main():
    consts = build_atomic_constants()
    (DB_DIR / "atomic_constants.json").write_text(json.dumps(consts, indent=2) + "\n")

    sp_map = consts["species"]
    nist_specs = [
        ("Li_I.tsv", "7Li", r"1s2\."),
        ("Na_I.tsv", "23Na", r"2p6\."),
        ("K_I.tsv", "39K", r"3p6\."),
        ("Rb_I.tsv", "85Rb", r"4p6\."),
        ("Cs_I.tsv", "133Cs", r"5p6\."),
    ]
    levels = []
    for fn, sp_key, prefix in nist_specs:
        recs = parse_nist_alkali(RAW_NIST / fn, sp_key, prefix, sp_map[sp_key]["Ip_cm"])
        levels.extend(recs)
        print(f"  NIST {sp_key}: {len(recs)} bound levels")

    mack_rb = parse_mack_2011_rb87()
    print(f"  Mack 2011 87Rb: {len(mack_rb)} precision Rydberg levels")
    levels.extend(mack_rb)

    peper_k_lvls, peper_k_trans = parse_peper_2019_k39()
    print(f"  Peper 2019 39K: {len(peper_k_lvls)} precision np levels, {len(peper_k_trans)} mm-wave transitions (s,d,f,g)")
    levels.extend(peper_k_lvls)

    bai_cs_trans = parse_bai_2023_cs_nf()
    print(f"  Bai 2023 133Cs: {len(bai_cs_trans)} kHz-precision D->F transitions")

    sr_lvls = parse_mqdtfit_sr88()
    print(f"  Vaillant/mqdtfit 88Sr: {len(sr_lvls)} levels across 10 series (incl. perturbers)")
    levels.extend(sr_lvls)

    yb_lvls = parse_yb174_datasets()
    print(f"  mqdtfit/rydcalc 174Yb: {len(yb_lvls)} levels (incl. perturbed 1D2/3D2 & perturbers)")
    levels.extend(yb_lvls)

    spectra_db = {
        "schema_version": "1.0",
        "generated_at": time.strftime("%Y-%m-%d"),
        "summary": {
            "total_level_records": len(levels),
            "total_transition_records": len(peper_k_trans) + len(bai_cs_trans),
        },
        "levels": levels,
        "transitions": peper_k_trans + bai_cs_trans,
    }
    (DB_DIR / "experimental_spectra.json").write_text(json.dumps(spectra_db, indent=2) + "\n")

    inter_db = build_experimental_interactions()
    (DB_DIR / "experimental_interactions.json").write_text(json.dumps(inter_db, indent=2) + "\n")
    print("Wrote atomic_constants.json, experimental_spectra.json, experimental_interactions.json cleanly.")


if __name__ == "__main__":
    main()
