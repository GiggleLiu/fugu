#!/usr/bin/env python3
"""Generate ground-truth mappings from explicit state and convention rules."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
ELEMENT = re.compile(r"[A-Z][a-z]?\+?")
ORBITALS = "SPDFGHIK"
HYPERFINE_QUANTITIES = {"hyperfine_constant", "hyperfine_splitting", "other:hyperfine_constant_C"}
UNCHANGED = 1.0
HZ_PER_KHZ = 1_000
HZ_PER_MHZ = 1_000_000
HZ_PER_GHZ = 1_000_000_000
HZ_PER_THZ = 1_000_000_000_000
CM_PER_M = 100
NM_PER_M = 1_000_000_000
V_PER_KV = 1_000
NS_PER_US = 1_000
US_PER_S = 1_000_000
ANGSTROM_M = 1e-10
SPEED_OF_LIGHT_M_S = 299_792_458
PLANCK_J_S = 6.626_070_15e-34
ELEMENTARY_CHARGE_C = 1.602_176_634e-19
A0_M = 5.291_772_105_44e-11
POLARIZABILITY_AU_SI = 1.648_777_272_12e-41
HZ_PER_WAVENUMBER = SPEED_OF_LIGHT_M_S * CM_PER_M
FREQUENCY_HZ = {"Hz": 1, "kHz": HZ_PER_KHZ, "MHz": HZ_PER_MHZ,
                "GHz": HZ_PER_GHZ, "THz": HZ_PER_THZ, "cm^-1": HZ_PER_WAVENUMBER}
TIME_FROM_US = {
    "ns": NS_PER_US, "us": UNCHANGED, "µs": UNCHANGED, "μs": UNCHANGED,
    "ms": 1 / NS_PER_US, "s": 1 / US_PER_S,
}
POL_FROM_AU = {
    "a.u.": UNCHANGED, "au": UNCHANGED, "a0^3": UNCHANGED,
    "a.u. (e^2 a0^2/Eh)": UNCHANGED,
    "x10^3 a0^3": 1e-3,
    "4 pi eps0 Angstrom^3": (A0_M / ANGSTROM_M) ** 3,
    "4 pi eps0 x Angstrom^3": (A0_M / ANGSTROM_M) ** 3,
    "Angstrom^3 (alpha/4 pi eps0)": (A0_M / ANGSTROM_M) ** 3,
    "x10^-24 cm^3": (A0_M / ANGSTROM_M) ** 3,
    "x10^-30 m^3": (A0_M / ANGSTROM_M) ** 3,
    "h Hz/(V/cm)^2": POLARIZABILITY_AU_SI * CM_PER_M**2 / PLANCK_J_S,
    "Hz/(V/cm)^2": POLARIZABILITY_AU_SI * CM_PER_M**2 / PLANCK_J_S,
    "kHz (kV/cm)^-2": POLARIZABILITY_AU_SI * (CM_PER_M * V_PER_KV)**2 / (PLANCK_J_S * HZ_PER_KHZ),
    "kHz/(kV/cm)^2": POLARIZABILITY_AU_SI * (CM_PER_M * V_PER_KV)**2 / (PLANCK_J_S * HZ_PER_KHZ),
    "kHz (cm/kV)^2": POLARIZABILITY_AU_SI * (CM_PER_M * V_PER_KV)**2 / (PLANCK_J_S * HZ_PER_KHZ),
    "x10^-6 Hz/(V/m)^2": POLARIZABILITY_AU_SI / (PLANCK_J_S * 1e-6),
    "10^-39 C m^2/V": POLARIZABILITY_AU_SI / 1e-39,
    "x10^-40 J m^2/V^2": POLARIZABILITY_AU_SI / 1e-40,
}
STARK_FROM_MHZ = {
    "h MHz/(V/cm)^2": UNCHANGED, "MHz/(V/cm)^2": UNCHANGED, "MHz cm^2 V^-2": UNCHANGED,
    "h Hz/(V/cm)^2": HZ_PER_MHZ, "Hz/(V/cm)^2": HZ_PER_MHZ,
    "MHz/(kV/cm)^2": V_PER_KV**2,
}

# CODATA 2022. Keep these values in sync with the score expression constants.
CODATA_2022 = {
    "c_m_s": SPEED_OF_LIGHT_M_S,
    "h_j_s": PLANCK_J_S,
    "hartree_j": 4.359_744_722_206_0e-18,
    "bohr_m": 5.291_772_105_44e-11,
}
M_PER_UM = 1e-6
C6_AU_TO_GHZ_UM6 = CODATA_2022["hartree_j"] / PLANCK_J_S / HZ_PER_GHZ * (
    CODATA_2022["bohr_m"] / M_PER_UM
)**6
C6_WAVENUMBER_TO_GHZ_UM6 = HZ_PER_WAVENUMBER / HZ_PER_GHZ * (ANGSTROM_M / M_PER_UM)**6

# Factors multiply the source number to give the output unit. Expressions
# divide by them to carry fugu's answer back to the printed measurement unit.
UNIT_FACTORS = {
    "GHz um^6": {
        "GHz um^6": 1,  # Same unit.
        "GHz·µm^6": 1,  # Same unit.
        "THz um^6": HZ_PER_THZ / HZ_PER_GHZ,  # 1 THz = 1000 GHz.
        "a.u.": C6_AU_TO_GHZ_UM6,  # (E_h/h) in GHz times a0^6 in um^6.
        "a.u. (C6 n^-11)": C6_AU_TO_GHZ_UM6,  # Same units, with n^11 handled separately.
        "10^-58 J m^6": 1e-58 / PLANCK_J_S / HZ_PER_GHZ / M_PER_UM**6,  # E/h and m^6 to um^6.
        "cm^-1 A^6": C6_WAVENUMBER_TO_GHZ_UM6,  # 100 c Hz per cm^-1 times (A/um)^6.
        "10^7 cm^-1 A^6": 1e7 * C6_WAVENUMBER_TO_GHZ_UM6,  # Printed units of 10^7 cm^-1 A^6.
    },
    **json.loads(Path(__file__).with_name("ground_truth_units.json").read_text(encoding="utf-8")),
}
UNIT_FACTORS["fraction"][None] = UNIT_FACTORS["fraction"][""]
ISOTOPE_SHIFT_UNITS = {
    *FREQUENCY_HZ, "mHz", "2π THz", "eV", "meV", "J", "mJ", "hartree",
}
WAVELENGTH_UNITS = {"nm", "pm", "µm", "μm", "um", "Å"}

FINE_STRUCTURE = re.compile(r"(\d+)\s*(?:\^?2)?([spdfghik])(\d+)/2", re.I)
DOUBLE_LABEL = re.compile(r"(\d+)([spdfghik])\s+2\2(\d+)/2", re.I)
LS_STATE = re.compile(r"(\d+)\s*[sS](2|\d+[spdfghik])?\s+([13])([SPDFGHIK])(\d+)", re.I)
FJ_STATE = re.compile(
    r"\|nu_Fc=(\d+(?:/2)?)=(\d+\.\d+), [Ll]=([0-7]|odd \(1 or 3\)), F=(\d+/2)>"
)
SIGNED_G4_STATE = re.compile(r"(\d+)s(\d+)g ([+-]) G4")
F_SUFFIX = re.compile(r"(.+?)\s*(?:\(F'*\s*=\s*(\d+(?:/2)?)\)|F'*\s*=\s*(\d+(?:/2)?))")
CENTROID = re.compile(
    r"cent(?:ers?|res?) of (?:gravity|mass)|\bcentroids?\b|hyperfine-free|hyperfine-averaged"
    r"|unresolved hyperfine|hyperfine (?:structure )?(?:is )?unresolved", re.I
)
LEVEL_SIGMA = "uncertainty.binding_energy_cm_unc"
FREQUENCY_SIGMA = "uncertainty.frequency_ghz_unc"
POL_SIGMA = "uncertainty.alpha_scalar_au_unc"

# Sources that omit n from low-lying ion term symbols. The leading 2 is the
# multiplicity. Identify n from the configurations in the experiment.
ION_TERM_N = {
    ("40Ca+", "arXiv:1309.7033v2"): {"S": 4, "P": 4},  # Wan, cooling transition
    ("40Ca+", "arXiv:1504.03139v1"): {"D": 3, "P": 4},  # Gebert, Fig. 1 repumper
    ("40Ca+", "arXiv:1608.07572v1"): {"S": 4, "P": 4},  # Shi, Fig. 1 cooling scheme
    ("40Ca+", "arXiv:1909.10516v2"): {"S": 4, "P": 4, "D": 3},  # Meir, Fig. 1
    ("40Ca+", "arXiv:2602.05626v1"): {"S": 4, "D": 3},  # Sokolik, Ca+ clock
    ("88Sr+", "arXiv:2212.08687v1"): {"S": 5, "D": 4},  # Steinel, 674 nm Sr+ clock
    ("88Sr+", "arXiv:2507.02603v1"): {"S": 5, "D": 4},  # Lindvall, Sr+ clock
    ("25Mg+", "arXiv:1903.04661v2"): {"S": 3},  # Brewer, 25Mg+ ground-state hyperfine clock
}
ION_GROUND = {"Be": "2S1/2", "Mg": "3S1/2", "Ca": "4S1/2",
              "Sr": "5S1/2", "Ba": "6S1/2", "Yb": "6S1/2"}


class Unreviewed(Exception):
    """The row and the CLI output need a convention or state check."""


class AmbiguousConvention(Unreviewed):
    """The row requires a source-convention check rather than being unavailable."""


class NotAvailable(Exception):
    """The row asks for a physical quantity or model component fugu does not compute."""


DIVALENT_PI_NOT_AVAILABLE = (
    "Divalent lifetime excludes direct blackbody photoionization at T > 0"
)


def metadata(row):
    return " ".join(row.get(field) or "" for field in ("convention", "conditions", "note")).lower()


def catalog_energy_value(entry):
    if isinstance(entry, dict):
        return entry["value"]
    return entry[0] if isinstance(entry, (list, tuple)) else entry


def hyperfine_label(row):
    if len(row["states"]) == 1:
        return re.fullmatch(r"(.+?) \(([ABC])\)", row["states"][0], re.I)
    return None


def hyperfine_component(row):
    text = " ".join((row.get("convention") or "").lower().replace("−", "-").split())
    if row["quantity"] == "other:hyperfine_constant_C":
        component = "c"
    elif "scaled by" in text or "uncorrected a'" in text or "a'_hfs" in text:
        raise Unreviewed("scaled or effective hyperfine constant")
    else:
        match = re.search(r"\bthis row ([abc])\b", text) or re.match(r"([abc])\b", text)
        if match:
            component = match[1]
        else:
            names = {component for component, pattern in (
                ("a", r"\ba0\b|magnetic[- ]dipole"), ("b", "electric quadrupole"), ("c", "magnetic octupole"),
            ) if re.search(pattern, text)}
            if label := hyperfine_label(row):
                names.add(label[2].lower())
            if len(names) != 1:
                raise Unreviewed("hyperfine constant A, B or C unspecified")
            component = names.pop()
    if (label := hyperfine_label(row)) and component != label[2].lower():
        raise Unreviewed("hyperfine constant labels conflict")
    treatment = ""
    if "before second-order" in text:
        treatment = "first-order"
    elif "fit with a and b only" in text:
        treatment = "AB fit"
    elif "fit including octupole" in text:
        treatment = "ABC fit"
    return component, treatment


def checked_scale(unit, scales):
    if unit not in scales:
        raise Unreviewed(f"Unit {unit!r} has no verified conversion for this output")
    return scales[unit]


def unit_factor(output_unit, source_unit):
    if source_unit is not None:
        source_unit = re.sub(r" \((?:branching ratio )?printed as .*\)$", "", source_unit)
        if source_unit.startswith("x10^"):
            source_unit = source_unit[1:]
    return checked_scale(source_unit, UNIT_FACTORS[output_unit])


def resolve_isotope(row, atoms, nuclear=None):
    species = row["species"]
    if species in atoms:
        return species
    missing = f"Isotope/species {species!r} is unspecified or absent from the fugu catalog"
    if not ELEMENT.fullmatch(species):
        raise Unreviewed(missing)
    if row["quantity"] == "quantum_defect":
        raise Unreviewed("Needs isotope-specific quantum defects")
    unit = (row["unit"] or "").partition(",")[0]
    if unit in ISOTOPE_SHIFT_UNITS | WAVELENGTH_UNITS:
        raise Unreviewed("needs the isotope-shift model")

    nuclear = nuclear or {}
    candidates = [isotope for isotope in atoms if isotope.lstrip("0123456789") == species]
    if not candidates:
        raise Unreviewed(missing)
    abundances = []
    for isotope in candidates:
        record = nuclear.get(isotope.removesuffix("+"), {})
        datum = record.get("abundance_percent")
        if datum is not None:
            abundances.append((float(datum["value"]), isotope))
    if not abundances:
        raise Unreviewed(f"No evaluated natural abundance for a catalog isotope of {species}")
    abundances.sort(reverse=True)
    abundance, isotope = abundances[0]
    if abundance == 0 or len(abundances) > 1 and abundances[1][0] == abundance:
        raise Unreviewed(f"The nuclear table does not identify a unique natural-abundance maximum for {species}")
    return isotope


def expression_mapping(calc_class, cmd, expr):
    return {"class": calc_class, "basis": "model", "cmds": {"a": " ".join(cmd)}, "expr": expr}


def exact_state(label, family, nuclear_spin=0.0):
    """Translate a fully specified fine-structure, LSJ, or upper-threshold FJ label."""
    label = re.sub(r" \((?:hyperfine )?cent(?:er|re) of (?:gravity|mass)\)$", "", label)
    if family != "divalent":
        match = FINE_STRUCTURE.fullmatch(label) or DOUBLE_LABEL.fullmatch(label)
        if match:
            n, orbital, twice_j = match.groups()
            l = ORBITALS.index(orbital.upper())
            if int(n) > l and abs(int(twice_j) - 2 * l) == 1:
                return f"{n}{orbital.upper()}{twice_j}/2"
        raise Unreviewed(f"State {label!r} needs an unambiguous fine-structure J and no resolved F")
    match = FJ_STATE.fullmatch(label)
    if match:
        fc, nu, l, f = match.groups()
        numerator, _, denominator = fc.partition("/")
        if not nuclear_spin or int(numerator) / int(denominator or 1) != nuclear_spin + 0.5:
            raise Unreviewed("The effective quantum number must use fugu's upper ionic hyperfine threshold")
        # Integer-looking targets select the CLI's triplet branch rather than the nearest nu.
        if abs(float(nu) - int(float(nu))) > 1e-6:
            orbital = "ODD" if l == "odd (1 or 3)" else ORBITALS[int(l)]
            return f"{nu}_{orbital}_F{f}"
    # The divalent solver uses the singlet/triplet slots to select the two
    # jj-coupled G4 branches (Kuroda et al., Table S8).
    match = SIGNED_G4_STATE.fullmatch(label)
    if match:
        _, n, sign = match.groups()
        return f"{n}_1G4" if sign == "+" else f"{n}_3G4"
    label = re.sub(r"^\((\d+s(?:2|\d+[spdfghik]))\) ", r"\1 ", label, flags=re.I)
    label = re.sub(r"^(\d+[pdfghik])(\d+s)(?=\s)", r"\2\1", label, flags=re.I)
    match = LS_STATE.fullmatch(label)
    if match:
        core, valence, multiplicity, term, j = match.groups()
        term = term.upper()
        if valence == "2" and (multiplicity, term, j) == ("1", "S", "0"):
            return f"{core}_1S0"
        if valence and valence[-1].upper() == term:
            n = valence[:-1]
            spin = (int(multiplicity) - 1) // 2
            l = ORBITALS.index(term)
            if abs(l - spin) <= int(j) <= l + spin:
                return f"{n}_{multiplicity}{term}{j}"
    raise Unreviewed(f"State {label!r} needs a unique supported LSJ or upper-threshold (nu, L, F) label")


def hyperfine_state_label(label, atom):
    """Translate an explicit F at a fully identified fine-structure or LSJ level."""
    match = F_SUFFIX.fullmatch(label)
    if match is None:
        return exact_state(label, atom["class"], atom["nuclear_spin_I"])
    parent = match[1].rstrip(" ,")
    if atom["class"] != "divalent" and re.fullmatch(r"\d+S", parent, re.I):
        parent += "1/2"  # S has only one possible J for a single valence electron.
    state = exact_state(parent, atom["class"], atom["nuclear_spin_I"])
    if atom["class"] == "divalent":
        j = float(state.split("_")[1][2:])
    else:
        j = int(FINE_STRUCTURE.fullmatch(state)[3]) / 2
    i = atom["nuclear_spin_I"]
    f = match[2] or match[3]
    numerator, _, denominator = f.partition("/")
    steps = int(numerator) / int(denominator or "1") - abs(i - j)
    if i <= 0 or not steps.is_integer() or not 0 <= steps <= 2 * min(i, j):
        raise Unreviewed(f"F={f} is incompatible with nuclear spin {i:g} and electronic J={j:g}")
    return f"{state}_F{f}"


def states(row, atom, count, *, resolved_f=False):
    if len(row["states"]) != count:
        raise Unreviewed(f"Need {count} explicitly identified state(s) for this output")
    labels = row["states"]
    if atom["class"] == "ion" and row["species"] != "9Be+":
        source = row.get("source", {}).get("identifier")
        principal = ION_TERM_N.get((row["species"], source), {})
        labels = []
        for label in row["states"]:
            term = re.fullmatch(r"2?([SPDFGHIK])(\d+/2)", label)
            if term:
                n = principal.get(term[1])
                if n is None:
                    raise Unreviewed(f"Which principal quantum number does the ion term {label!r} denote in this source?")
                label = f"{n}{term[1]}{term[2]}"
            labels.append(label)
    if resolved_f:
        return [hyperfine_state_label(label, atom) for label in labels]
    return [exact_state(label, atom["class"], atom["nuclear_spin_I"]) for label in labels]


def output(cmd, value, sigma=None):
    result = {"cmd": cmd, "value": value}
    if sigma is not None:
        result["sigma"] = sigma
    return result


def mapping(cls, out, scale=UNCHANGED, **fields):
    return {"class": cls, "basis": "fugu CLI model", **out, "scale": scale, **fields}


def level_output(species, state, family, value=None, sigma=LEVEL_SIGMA):
    return output(["level", species, state],
                  value or ("energy_cm" if family == "divalent" else "binding_energy_cm"), sigma)


def level_energy(row, atom):
    """Compare ground-referenced divalent term values or positive one-valence binding energies.

    Both CLI fields are in cm^-1; multiply by c in cm/s and divide by the target Hz prefix.
    At fixed threshold the energy and binding-energy uncertainties have the same magnitude.
    """
    family = atom["class"]
    state, = states(row, atom, 1, resolved_f=True)
    meta = metadata(row)
    scale = HZ_PER_WAVENUMBER / checked_scale(row["unit"], FREQUENCY_HZ)
    if family == "divalent":
        if not re.search(r"(?:above|relative to|referenced to) (?:the )?.*ground state|referenced to \d+s2 1s0", meta):
            raise Unreviewed("Does the term value use the isotope's 1S0 ground state as its energy zero?")
        if atom["nuclear_spin_I"] and "_F" not in state and "center of gravity" not in meta:
            raise Unreviewed("Does the odd-isotope LSJ level denote a hyperfine centroid or a resolved F level?")
    elif not all(word in meta for word in ("binding energy", "ionization limit", "positive")):
        ground = ground_level_zero(row, atom)
        if ground is None or ground == state:
            raise Unreviewed("Does this level use the ground hyperfine centroid or the ionization limit as zero, and with which sign?")
        return mapping("level_energy", level_output(row["species"], ground, family), scale,
                       minus=level_output(row["species"], state, family))
    return mapping("level_energy", level_output(row["species"], state, family), scale)


def ground_level_zero(row, atom):
    """Ground-referenced terms are B_ground − B_level on fugu's positive binding axis."""
    meta = metadata(row)
    if re.search(r"ground(?:[- ]state)? hyperfine cent(?:er|re) of gravity"
                 r"|ground[- ]state cent(?:er|re) of gravity", meta):
        anchors = (atom.get("quantum_defects") or {}).get("low_n_anchors", {})
        if anchors:
            return max(anchors, key=lambda label: catalog_energy_value(anchors[label]))
    if atom["class"] == "ion" and not atom["nuclear_spin_I"]:
        match = re.search(r"from the (\d+s1/2) ground state|centroid frequency above (\d+s1/2)\b", meta)
        if match:
            return (match[1] or match[2]).upper()
        source = row.get("source", {})
        # Mokhberi, Sec. III and Table II: transition wavenumber plus
        # the lower 3D term energy, both 3D term energies relative to 4S.
        if (row["species"] == "40Ca+" and source.get("identifier") == "arXiv:1902.04391v3"
                and source.get("locator", "").startswith("Table II row ")):
            return "4S1/2"
    elif row["species"] == "23Na" and "energy above 3s 2s1/2" in meta:
        return "3S1/2"  # Sansonetti, Table 2 lists fine-structure terms.
    elif row["species"] == "39K" and re.search(
        r"(?:from|relative to) the 4s1/2 hyperfine cent(?:er|re) of gravity", meta
    ):
        return "4S1/2"  # Peper/Lorenzen Table II corrects to the ground-term centroid.
    return None


BOUND_QED_NL = frozenset({
    (1, 0), (2, 0), (3, 0), (4, 0), (6, 0), (8, 0),
    (2, 1), (4, 1),
    (4, 2), (6, 2), (8, 2), (12, 2),
})


def _state_nl(state):
    base = state.partition("_F")[0]
    match = FINE_STRUCTURE.fullmatch(base)
    if not match:
        return None
    return int(match[1]), ORBITALS.index(match[2].upper())


def _is_bound_qed_species(species, atom):
    """True when `species` is a light one-electron atom/ion covered by `fugu --bound-qed`."""
    if atom.get("class") == "divalent":
        return False
    z_datum = atom.get("Z")
    if z_datum is not None:
        z = int(z_datum["value"] if isinstance(z_datum, dict) else z_datum)
        z_net = int(atom.get("z_net", 2 if atom.get("class") == "ion" else 1))
        return z == z_net and z <= 13
    return bool(re.fullmatch(r"\d+H", species))


def supports_bound_qed(species, atom, state_labels):
    """True when `fugu transition --bound-qed` covers every `(n, l)` of a light one-electron species."""
    if not _is_bound_qed_species(species, atom):
        return False
    return all(_state_nl(label) in BOUND_QED_NL for label in state_labels)


def hydrogen_codata_centroid(row):
    """CODATA Tables XI and XVII identify ordinary H intervals between hyperfine centroids."""
    source = row.get("source", {})
    if row["species"] != "1H" or source.get("identifier") != "arXiv:2409.03787v1":
        return False
    item = re.fullmatch(r"Table XI, item A(\d+)", source.get("locator", ""))
    return bool(item and int(item[1]) in (6, 7, *range(9, 20), 22, 23, *range(26, 30)))


HYPERFINE_CAVITY_L_MAX = 3
HYPERFINE_CAVITY_N_VIRT = 20
HYPERFINE_CAVITY_R_MAX = 230.0


def _supports_f_resolved_transition_state(atom, fine_state):
    """Mirror `alkali.rs::apply_hyperfine_shift` and `hyperfine_a.rs::cavity_for_state` limits."""
    fm = FINE_STRUCTURE.fullmatch(fine_state)
    if not fm:
        return True
    n_s, l_s = int(fm[1]), ORBITALS.index(fm[2].upper())
    if l_s > HYPERFINE_CAVITY_L_MAX:
        return False
    z_raw = atom.get("Z")
    z = int(z_raw["value"] if isinstance(z_raw, dict) else z_raw) if z_raw is not None else None
    z_net = 2 if atom.get("class") == "ion" else 1
    if z is not None and z == z_net:
        # Bare-nucleus hydrogenic atoms (e.g. 1H) scale diffuse states analytically in apply_hyperfine_shift.
        return True
    n0 = _alkali_n_base(atom, l_s)
    if n0 is None:
        return True
    ordinal = n_s - n0
    if ordinal < 0 or ordinal >= HYPERFINE_CAVITY_N_VIRT:
        return False
    if ordinal == 0:
        return True
    nu_est = (l_s + 1 + ordinal) + 1.0
    r_needed = (2.0 * nu_est * nu_est + 12.0 * nu_est) / z_net
    return r_needed <= HYPERFINE_CAVITY_R_MAX


def transition_frequency(row, atom):
    """Compare the full ordinary frequency interval, or the ordered final-minus-initial interval.

    transition gives |nu| in GHz. Signed intervals use level differences in cm^-1 with the
    same quadrature of level sigmas used by fugu transition. Binding energies reverse the
    subtraction order. A table in 2π THz is already in THz when it explicitly gives omega/2π.
    """
    family = atom["class"]
    first, second = states(row, atom, 2, resolved_f=True)
    meta = metadata(row)
    if first == second:
        raise Unreviewed("The row lists the same state twice for a nonzero interval. Which endpoint is intended?")
    if "initial state printed as" in meta and "caption" in meta:
        raise Unreviewed("The initial state in the table conflicts with the caption. Which state is intended?")
    unit = row["unit"]
    offset = re.fullmatch(r"MHz, offset from the I2 P\(52\)\(0-15\) a1 line at ([\d.]+)\(\d+\) cm\^-1", unit or "")
    if family == "divalent" and offset:
        # Both numbers use the same published iodine fiducial as their zero.
        return mapping("transition_frequency",
                       output(["transition", row["species"], first, second], "frequency_ghz",
                              FREQUENCY_SIGMA), HZ_PER_GHZ / HZ_PER_MHZ,
                       offset=float(offset[1]) * HZ_PER_WAVENUMBER / HZ_PER_MHZ)
    if unit == "2π THz" and "the number is the transition frequency omega/2π" in meta:
        unit = "THz"
    half_interval = "printed value is half the frequency interval between the two states" in meta
    if not half_interval and ("half the frequency" in meta or "each of the two photons" in meta):
        raise Unreviewed("Reference records a laser or microwave photon frequency, rather than the full interval")
    if ("j = l+1/2 assumed" in meta or "fine structure beyond f not resolved" in meta) and any(
        re.search(r"[GHIK][0-9]+/2$", x) for x in (first, second)
    ):
        raise Unreviewed("The printed J is assigned to unresolved high-L fine structure")
    signed = ("states listed [i, f]" in meta or "final state lies below initial state" in meta
              or "negative sign: final state lower" in meta)
    initial_minus_final = row["species"] == "24Mg" and "nu(1s0->3p0) - nu(1s0->3p1)" in meta
    resolved = ["_F" in state for state in (first, second)]
    centroid = CENTROID.search(" ".join(row["states"]) + " " + meta) or hydrogen_codata_centroid(row)
    if any(resolved):
        if re.search(r"\bb\s*=\s*\d|finite[- ]field|clock point", row.get("conditions") or "", re.I):
            raise Unreviewed("The source resolves magnetic sublevels at finite field")
        if not all(resolved) and not centroid:
            raise Unreviewed("Is the other endpoint a hyperfine centroid or unresolved, or does it have a specific F?")
        if family != "divalent":
            for state in (first, second):
                if "_F" in state and not _supports_f_resolved_transition_state(
                    atom, state.split("_F", 1)[0]
                ):
                    raise Unreviewed(
                        "F-resolved Rydberg hyperfine shift exceeds the Dirac-Fock radial box"
                    )
    elif atom["nuclear_spin_I"] and not centroid:
        if family != "divalent":
            raise Unreviewed("Does the frequency join the hyperfine centres of gravity or specific F components?")
        if not both_terms_have_j_zero(first, second):
            raise Unreviewed("Does the odd-isotope transition join LSJ centroids or resolved F levels?")
    scale_hz = checked_scale(unit, FREQUENCY_HZ)
    factor = 0.5 if half_interval else 1.0
    if signed or initial_minus_final:
        lhs, rhs = (second, first) if family == "divalent" else (first, second)
        if initial_minus_final:
            lhs, rhs = rhs, lhs
        return mapping("transition_frequency", level_output(row["species"], lhs, family),
                       factor * HZ_PER_WAVENUMBER / scale_hz,
                       minus=level_output(row["species"], rhs, family))
    if supports_bound_qed(row["species"], atom, (first, second)):
        cmd = ["transition", row["species"], first, second, "--bound-qed"]
        return mapping("transition_frequency", output(cmd, "frequency_ghz"),
                       factor * HZ_PER_GHZ / scale_hz)
    return mapping("transition_frequency",
                   output(["transition", row["species"], first, second], "frequency_ghz",
                          FREQUENCY_SIGMA), factor * HZ_PER_GHZ / scale_hz)


def fine_structure_interval(row, atom):
    """Compare a fine-structure doublet interval E(nL_{j_hi}) - E(nL_{j_lo}) on one-valence atoms."""
    first, second = states(row, atom, 2)
    m1, m2 = FINE_STRUCTURE.fullmatch(first), FINE_STRUCTURE.fullmatch(second)
    if not (m1 and m2) or (m1[1], m1[2]) != (m2[1], m2[2]) or int(m1[3]) >= int(m2[3]):
        raise Unreviewed("Need an ordered fine-structure doublet [lower J, upper J]")
    conv = (row.get("convention") or "").lower()
    if not re.search(r"e\([^)]*3/2\)\s*-\s*e\([^)]*1/2\)|e\([^)]*5/2\)\s*-\s*e\([^)]*3/2\)", conv):
        raise Unreviewed("Need the full interval between hyperfine centres of gravity")
    n = int(m1[1])
    if atom["nuclear_spin_I"] and n < 10 and not CENTROID.search(metadata(row)):
        raise Unreviewed("Need the full interval between hyperfine centres of gravity")
    scale_hz = checked_scale(row["unit"], FREQUENCY_HZ)
    # On fugu's positive binding-energy axis, E(upper) - E(lower) = B(lower) - B(upper).
    return mapping(
        "fine_structure_interval",
        level_output(row["species"], first, atom["class"]),
        HZ_PER_WAVENUMBER / scale_hz,
        minus=level_output(row["species"], second, atom["class"]),
    )


def level_separation(row, atom):
    """Use the source's explicit reference-state subtraction for signed FJ intervals."""
    first, second = states(row, atom, 2, resolved_f=True)
    convention = row.get("convention") or ""
    reference = re.match(r"deltae = e\(state\) - e\(([^)]+)\)", convention, re.I)
    if atom["class"] != "divalent" or not all("_F" in state for state in (first, second)) or not reference:
        raise Unreviewed("Need both F-resolved levels and the signed reference-state subtraction")
    reference_label = reference[1]
    if "of the same n" in convention:
        first_n = first.split("_")[0]
        reference_label = re.sub(r"(?<=s)n(?=[spdfghik])", first_n, reference_label)
    if hyperfine_state_label(reference_label, atom) != first:
        raise Unreviewed("Which endpoint is the energy reference in the printed separation?")
    scale = HZ_PER_WAVENUMBER / checked_scale(row["unit"], FREQUENCY_HZ)
    return mapping("level_separation", level_output(row["species"], second, "divalent"),
                   scale, minus=level_output(row["species"], first, "divalent"))


def both_terms_have_j_zero(first, second):
    return all(re.fullmatch(r"\d+_[13][SPDFGHIK]0", s) for s in (first, second))


def reduced_e1(row, atom):
    """Compare magnitudes of Wigner–Eckart reduced E1 elements in e a0 (1 dipole a.u.).

    The accepted lifetime normalization divides |D|² by 2J_upper+1. A signed element
    needs a shared phase convention. Steck's alternative normalization is distinct.
    """
    first, second = states(row, atom, 2)
    convention = (row.get("convention") or "").lower()
    if re.search(r"steck normali[sz]ation", convention):
        raise Unreviewed("Steck's reduced element has an extra 1/sqrt(2J+1) relative to the CLI convention")
    if "sign as printed" in convention:
        raise Unreviewed("The experiment and fugu do not specify a shared wavefunction phase")
    ion_convention = atom["class"] == "ion" and any(x in convention for x in (
        "wigner-3j convention", "(2j'+1) normalisation", "a = 2.0261e18 |r|^2/(g_k lambda^3)",
        "absolute value of reduced matrix element <a||r||b>",
    ))
    if not ion_convention and not any(x in convention for x in (
        "(2j+1)", "safronova convention", "|<lj||r||l'j'>|", "reduced matrix element, atomic units",
    )):
        raise Unreviewed("Does the reduced radial element include the full Wigner–Eckart angular factor?")
    scale = checked_scale(row["unit"], {"a.u.": UNCHANGED, "e a0": UNCHANGED, "a0": UNCHANGED})
    return mapping("reduced_e1", output(["transition", row["species"], first, second],
                   "reduced_e1_ea0", "uncertainty.reduced_e1_ea0_unc"), scale, abs=True)


def reduced_e2(row, atom):
    """Compare |<J||r² C^(2)||J'>| in e a0², with A proportional to |Q|²/(g_upper λ⁵)."""
    first, second = states(row, atom, 2)
    if "1.11995e18 |s^e2|^2/(lambda^5 g_k)" not in metadata(row):
        raise Unreviewed("Does the reported quadrupole element use the electronic Wigner–Eckart convention and the same E2 rate normalization?")
    scale = checked_scale(row["unit"], {"e a0^2": UNCHANGED})
    return mapping("reduced_e2", output(
        ["transition", row["species"], first, second, "--multipole", "e2"],
        "reduced_e2_ea02", "uncertainty.reduced_e2_ea02_unc"), scale, abs=True)


def lifetime(row, atom):
    """Compare population lifetimes, converting µs to the reference time unit.

    Radiative lifetime excludes BBR. Effective Rydberg depopulation includes bound–bound
    transfer and direct BBR ionization, so select the total-with-PI output without a sigma.
    """
    state, = states(row, atom, 1)
    meta = metadata(row)
    conditions = (row.get("conditions") or "").lower()
    if any(x in meta for x in ("solid neon", "photoionization from the trap", "ionizing collisions")):
        raise Unreviewed("Does the measured decay include medium, trap or collisional loss absent in fugu?")
    if "swap the" in meta and "labels" in meta:
        raise Unreviewed("Did the source assign this lifetime to the J level in the row or to the swapped label?")
    low_levels = (atom.get("mqdt") or {}).get("low_n_levels_cm", {})
    is_catalog_low = atom["class"] == "divalent" and state in low_levels
    if is_catalog_low and re.search(r"\blifetime[^.;]*\b(?:lower|upper) limit\b", meta):
        raise Unreviewed("The source describes a bound on the lifetime")
    printed_unit = row["unit"]
    scaled_unit = re.fullmatch(r"x?10\^(-?\d+) (.+)", printed_unit or "")
    base_unit = scaled_unit[2] if scaled_unit else printed_unit
    scale = checked_scale(base_unit, TIME_FROM_US)
    if scaled_unit:
        scale /= 10 ** int(scaled_unit[1])
    if "natural lifetime" in meta or "hyperfine-quenched lifetime" in meta:
        if "hyperfine-quenched" in meta:
            raise Unreviewed("The lifetime requires the odd-isotope hyperfine-induced clock decay channel")
        temp = "0"
    elif any(x in meta for x in ("cryostat", "cryogenic")):
        raise Unreviewed("What blackbody temperature and spectral distribution did the atoms experience?")
    elif "300 k" in meta and ("trap" not in conditions or "extrapolated to zero trap" in conditions):
        temp = "300"
    elif (is_catalog_low or (base_unit == "ns" and int(re.match(r"\d+", state)[0]) < 10)) and (
        not conditions or any(x in conditions for x in ("vapor cell", "mot", "atomic beam", "beam-gas-laser"))
        or is_catalog_low and "ultracold ensemble" in conditions
    ):
        temp = "0"
    else:
        raise Unreviewed("Is this a spontaneous lifetime or BBR-inclusive population loss at a specified temperature, with trap loss removed?")
    if temp != "0" and atom["class"] == "divalent":
        raise NotAvailable(DIVALENT_PI_NOT_AVAILABLE)
    value = "tau_radiative_us" if temp == "0" else "tau_total_with_pi_us"
    sigma = "uncertainty.tau_radiative_us_unc" if temp == "0" else None
    return mapping("radiative_lifetime" if temp == "0" else "effective_lifetime",
                   output(["lifetime", row["species"], state, "--temp", temp], value, sigma), scale)


def ionization_energy(row, atom):
    """Compare the catalog's first ionization threshold, from the ground-term centroid.

    Ip_cm is in cm^-1. E = hc times wavenumber converts to eV; E/h converts to frequency.
    The comparison audits a catalog input, with its published catalog uncertainty.
    """
    family = atom["class"]
    symbol = re.fullmatch(r"\d+([A-Z][a-z]?)\+", row["species"]) if family == "ion" else None
    explicitly_ground_to_limit = symbol and ION_GROUND.get(symbol[1]) and row["states"] == [
        ION_GROUND[symbol[1]], f"{symbol[1]}2+ limit",
    ]
    if len(row["states"]) != 1 and not explicitly_ground_to_limit:
        raise Unreviewed("Need a single identified initial ground state or first ionization limit")
    label = row["states"][0]
    first_limit = re.fullmatch(r"\d+s 2S1/2 limit \([A-Z][a-z]?\+ ground state\)", label)
    if not first_limit:
        state = exact_state(label, family)
        if not re.fullmatch(r"\d+(?:S1/2|_1S0)", state):
            raise Unreviewed("Ip_cm is relative to the ground term, which this row does not identify")
    meta = f"{label.lower()} {metadata(row)}"
    if atom["nuclear_spin_I"] and not re.search(r"cent(?:er|re)[ -]of[ -](?:gravity|mass)|centroid", meta):
        raise Unreviewed("Does the ionization limit start from the ground hyperfine centre of gravity?")
    if not first_limit and not explicitly_ground_to_limit and not re.search(r"ground|cent(?:er|re)|ionization limit", meta):
        raise Unreviewed("Does this threshold start from the ground state and terminate at the first ionic limit?")
    scale = (HZ_PER_WAVENUMBER * PLANCK_J_S / ELEMENTARY_CHARGE_C if row["unit"] == "eV"
             else HZ_PER_WAVENUMBER / checked_scale(row["unit"], FREQUENCY_HZ))
    sigma = "Ip_cm.uncertainty" if "uncertainty" in atom["Ip_cm"] else None
    return mapping("ionization_energy", output(["atom", "show", row["species"]], "Ip_cm.value", sigma),
                   scale, basis="embedded catalog input")


def quantum_defect(row, atom):
    """Compare an explicitly identified dimensionless Ritz coefficient in the same expansion.

    atom show prints the catalog coefficients in increasing even order. Its sigma_mu
    describes the defect used by level propagation, without a coefficient-by-coefficient sigma.
    """
    if len(row["states"]) != 1:
        raise Unreviewed("Need one specified series and Ritz coefficient")
    label, = row["states"]
    match = re.fullmatch(r"n([spdfghik]\d+/2) series \(delta_(\d+)\)", label, re.I)
    if not match or int(match[2]) % 2:
        raise Unreviewed("Does the reference name a definite fine-structure series and Ritz coefficient?")
    series = match[1].upper()
    order = int(match[2]) // 2
    table = atom.get("quantum_defects") or {}
    coeffs = table.get("series", {}).get(series, [])
    if order >= len(coeffs):
        raise Unreviewed("Does the catalog supply this Ritz coefficient for the stated fine-structure series?")
    formula = re.sub(r"\s+", "", row.get("convention") or "").lower()
    if "n-delta(n)" in formula:
        convention = "iterative_n_star"
    elif "n-delta0" in formula or "n-delta_0" in formula:
        convention = "fixed_n_minus_delta0"
    else:
        raise Unreviewed("Does the Ritz denominator use the full defect or only delta0?")
    catalog_convention = table.get("series_meta", {}).get(series, {}).get("convention", table["convention"])
    if catalog_convention != convention:
        raise Unreviewed("The reference and catalog use different denominators for the Ritz expansion")
    scale = checked_scale(row["unit"], {"dimensionless": UNCHANGED, "": UNCHANGED})
    out = output(["atom", "show", row["species"]], f"quantum_defects.series.{series}.{order}")
    return mapping("ritz_coefficient", out, scale, basis="embedded catalog input")


def polarizability(row, atom):
    """Compare static scalar/tensor alpha in dipole atomic units or explicit SI/CGS forms.

    1 a.u. = 4π epsilon_0 a0³. Alpha/h uses h and the electric-field unit squared.
    For a differential alpha, subtract upper minus lower. CLI has no direct
    differential sigma. For the tensor component it prints no sigma either.
    """
    family = atom["class"]
    meta = metadata(row)
    is_static = (
        "static" in meta
        or "alpha0(2pj) - alpha0(2s)" in meta
        or ("unit conversion of the measured" in meta and row.get("unit") in POL_FROM_AU)
    )
    if not is_static or any(x in meta for x in ("effective (adiabatic)", "dynamic", "1064", "467nm", "at_tuneout")):
        raise Unreviewed("Need a static dipole component with a verified frequency and response convention")
    scale = checked_scale(row["unit"], POL_FROM_AU)
    species = row["species"]
    is_diff = any(x in meta for x in (
        "differential static polarizability",
        "differential static scalar polarizability",
        "difference of static scalar polarizabilities",
        "alpha0(2pj) - alpha0(2s)",
    ))
    if len(row["states"]) == 2 and is_diff:
        first, second = states(row, atom, 2)
        if family == "divalent":
            if not (first.endswith("_1S0") and second.endswith("_3P0")):
                raise Unreviewed("pol only supports the ground and clock levels for divalent atoms")
            return mapping("clock_polarizability", output(["pol", species, second], "alpha_scalar_au"),
                           scale, minus=output(["pol", species, first], "alpha_scalar_au"))
        return mapping("differential_polarizability", output(["pol", species, second], "alpha_scalar_au"),
                       scale, minus=output(["pol", species, first], "alpha_scalar_au"))
    raw_states = row["states"]
    if family == "alkali" and len(raw_states) == 1 and raw_states[0].strip().lower() == "ground state":
        n0 = _alkali_n_base(atom, 0)
        if n0 is None:
            raise Unreviewed("Need an explicit ground state label")
        state = f"{n0}S1/2"
    else:
        state, = states(row, atom, 1)
    if family == "divalent" and not state.endswith(("_1S0", "_3P0")):
        raise Unreviewed("pol only supports the ground and clock levels for divalent atoms")
    if "static tensor polarizability" in meta:
        return mapping("tensor_polarizability", output(["pol", species, state], "alpha_tensor_au"),
                       scale)
    j_le_half = state.endswith(("S1/2", "P1/2", "_1S0", "_3P0"))
    scalar_ok = (
        "static scalar" in meta
        or "scalar polarizability" in meta
        or (j_le_half and "tensor" not in meta and "vector" not in meta and "difference" not in meta and "differential" not in meta)
    )
    if not scalar_ok:
        raise Unreviewed("Does this reference describe the scalar, tensor, or a differential response?")
    return mapping("scalar_polarizability", output(["pol", species, state], "alpha_scalar_au",
                   POL_SIGMA), scale)


def stark_polarizability(row, atom):
    """Compare the E² coefficient alpha/h in Δnu = -alpha E²/(2h) for the named |m|.

    Convert the output from MHz/(V/cm)² by frequency prefix and the squared field-unit
    ratio. For J or F <= 1/2 the response is independent of |m| for a static field.
    """
    state, = states(row, atom, 1)
    meta = metadata(row)
    unit = row["unit"]
    if not any(x in meta for x in ("= -(1/2) alpha0 f^2", "= -1/2 alpha e^2", "k(s1/2) = -alpha0")):
        raise Unreviewed("Is the reference alpha the coefficient in ΔE = -alpha E²/2, including its sign?")
    projection = re.search(r"\bm_([jf]) = (?:\+-)?(\d+(?:/2)?)\b", row.get("conditions") or "", re.I)
    if projection:
        numerator, _, denominator = projection[2].partition("/")
        mj = str(float(numerator) / float(denominator)) if denominator else numerator
    elif state.endswith(("_F1/2", "_1S0", "_3P0", "S1/2")):
        mj = None
    else:
        raise Unreviewed("Does alpha denote a scalar average or the response of a specified |m| sublevel?")
    cmd = ["stark", row["species"], state]
    if mj is not None:
        cmd += ["--mj", mj]
    if unit == "h mHz/(V/cm)^2 (alpha0/nu_Fc=1^7)":
        m_nu = re.match(r"^(\d+\.\d+)_", state)
        if not m_nu:
            raise Unreviewed("Expected an explicit nu_Fc=1 state for nu^7 Stark scaling")
        nu_val = float(m_nu[1])
        scale = 1.0e9 / (nu_val ** 7)
        return mapping("stark_polarizability", output(cmd, "alpha_dc_mhz_per_vcm2",
                       "uncertainty.alpha_dc_mhz_per_vcm2_unc"), scale)
    if unit == "h mHz/(V/cm)^2 (alpha0/nu6s^7)":
        nu7 = " * ".join(["b.nu"] * 7)
        return {
            "class": "stark_polarizability",
            "basis": "model",
            "cmds": {"a": " ".join(cmd), "b": f"level {row['species']} {state}"},
            "expr": f"a.alpha_dc_mhz_per_vcm2 * 1e9 / ({nu7})",
        }
    scale = checked_scale(unit, STARK_FROM_MHZ)
    return mapping("stark_polarizability", output(cmd, "alpha_dc_mhz_per_vcm2",
                   "uncertainty.alpha_dc_mhz_per_vcm2_unc"), scale)


def g_factor(row, atom):
    """Compare the dimensionless gJ/gF multiplying m mu_B B. Neither output has a g sigma."""
    family = atom["class"]
    state, = states(row, atom, 1)
    meta = metadata(row)
    if "g_i" in meta or row["unit"] not in (None, "", "dimensionless"):
        raise Unreviewed("Does this row give electronic gJ or hyperfine gF, as opposed to nuclear gI or a frequency slope?")
    if family == "divalent":
        if "_F" in state and ("g_f" in meta or "m = m_f" in meta):
            out = level_output(row["species"], state, family, "lande_gf", None)
        elif "_F" not in state and ("g_j" in meta or "lande g factor" in meta):
            out = level_output(row["species"], state, family, "lande_gj", None)
        else:
            raise Unreviewed("Which angular momentum, J or F, defines the measured g factor?")
    elif "g_j" in meta:
        out = output(["zeeman", row["species"], state], "lande_gj")
    else:
        raise Unreviewed("Does the reference use the same electronic gJ convention as zeeman?")
    return mapping("lande_g_factor", out)


def magic_wavelength(row, atom):
    """Compare the E1 clock magic crossing. Frequency references use c/λ and any printed offset."""
    first, second = states(row, atom, 2)
    if not (first.endswith("_1S0") and second.endswith("_3P0")):
        raise Unreviewed("Does this involve the 1S0–3P0 clock pair supported by tuneout?")
    meta = metadata(row)
    if "e1 magic frequency" not in meta and "vacuum wavelength" not in meta:
        raise Unreviewed("Does the reference identify the same E1 clock crossing, with multipolar shifts separated and vacuum wavelength or optical frequency?")
    if "not the pure e1" in meta:
        raise Unreviewed("The measured linear light-shift zero includes multipolar terms")
    cmd = ["tuneout", row["species"]]
    out = output(cmd, "magic_wavelength_nm", "uncertainty.wavelength_nm_unc")
    unit = row["unit"]
    if unit == "nm":
        return mapping("magic_wavelength", out)
    offset = re.fullmatch(r"MHz, offset from ([\d ]+) MHz", unit or "")
    hz = checked_scale("MHz" if offset else unit, FREQUENCY_HZ)
    return mapping("magic_wavelength", out, SPEED_OF_LIGHT_M_S * NM_PER_M / hz,
                   reciprocal=True, offset=int(offset[1].replace(" ", "")) if offset else 0)


def _nuclear_spin(atom):
    raw = atom.get("nuclear_spin_I")
    if isinstance(raw, dict):
        raw = raw.get("value")
    return float(raw) if raw is not None else None


def tuneout_wavelength(row, atom):
    """Compare the vacuum scalar ground-state zero between D1 and D2 (centroid or stated F)."""
    if len(row["states"]) != 1:
        raise Unreviewed("Need one ground hyperfine state for the scalar tune-out")
    meta = metadata(row)
    if "vacuum wavelength" not in meta or "not stated" in meta:
        raise Unreviewed("Need both a state label with F and a wavelength explicitly in vacuum")
    if "scalar polarizability" not in meta or "between d1 and d2" not in meta:
        raise Unreviewed("Is this the scalar D1–D2 zero with tensor, vector and applied-field shifts removed?")
    match = re.fullmatch(r"(.+?) \(?F=(\d+(?:/2)?)\)?", row["states"][0])
    scale = checked_scale(row["unit"], {"nm": UNCHANGED})
    meta_f = set(re.findall(r"\bf\s*=\s*(\d+(?:/2)?)\b", meta))
    if match:
        if meta_f and meta_f != {match[2]}:
            raise Unreviewed("State label F disagrees with F stated in conditions or convention")
        state = exact_state(match[1], atom["class"])
        return mapping("tuneout_wavelength", output(["tuneout", row["species"], "--state",
                       f"{state}_F{match[2]}"], "wavelength_nm", "uncertainty.wavelength_nm_unc"), scale)
    state = exact_state(row["states"][0], atom["class"])
    n0 = _alkali_n_base(atom, 0)
    if n0 is None or state != f"{n0}S1/2":
        raise Unreviewed("Need both a state label with F and a wavelength explicitly in vacuum")
    if meta_f or re.search(r"\bm_?f\s*=", meta):
        raise Unreviewed("State label omits F while conditions or convention specify a hyperfine sublevel")
    spin = _nuclear_spin(atom)
    has_centroid = any(
        term in meta
        for term in ("centroid", "center of gravity", "hyperfine-averaged", "hyperfine averaged")
    )
    if (spin is None or spin > 0.0) and not has_centroid:
        raise Unreviewed("Need either an explicit F state label or an explicit hyperfine-centroid convention")
    return mapping("tuneout_wavelength", output(["tuneout", row["species"]], "wavelength_nm",
                   "uncertainty.wavelength_nm_unc"), scale)


def decay_rate(row, atom):
    """Compare a spontaneous Einstein A or sum of A's in s^-1, with no printed rate sigma."""
    meta = metadata(row)
    rate_unit = re.fullmatch(r"(?:(?:x)?10\^(-?\d+) )?s\^-1", row["unit"] or "")
    if not rate_unit:
        raise Unreviewed("Need an inverse-time unit and a spontaneous rate, not Γ/2π or a linewidth")
    scale = 10.0 ** -int(rate_unit[1] or 0)
    if len(row["states"]) == 1 and "total" in meta and ("spontaneous" in meta or "natural" in meta):
        state, = states(row, atom, 1)
        out = output(["lifetime", row["species"], state, "--temp", "0"], "rate_radiative_s_inv")
    elif len(row["states"]) == 2 and ("einstein a" in meta or "a_{e->g_i}" in meta) and "m2" not in meta:
        first, second = states(row, atom, 2)
        out = output(["transition", row["species"], first, second], "einstein_a_s_inv")
    else:
        raise Unreviewed("Need a free-atom total spontaneous rate or an identified partial Einstein A multipole")
    return mapping("decay_rate", out, scale)


def forster_defect(row, atom):
    """Compare |sum(E_final) - sum(E_initial)|/h at zero field, with fugu's defect sigma."""
    if len(row["states"]) != 2 or "absolute value" not in metadata(row) or "zero applied field" not in metadata(row):
        raise Unreviewed("Need both pair states and the absolute energy defect at zero applied field")
    start, end = [[exact_state(x, atom["class"]) for x in s.split(" + ")] for s in row["states"]]
    if len(start) != 2 or len(end) != 2 or start[0] != start[1]:
        raise Unreviewed("Need an identical entrance pair and one specified exit channel")
    # A zero-field term defect is independent of magnetic projections. The scanner visits
    # exits in (L, J, n) order and keeps the first assignment of each homonuclear pair.
    def channel_order(state):
        n, orbital, twice_j = FINE_STRUCTURE.fullmatch(state).groups()
        return ORBITALS.index(orbital), int(twice_j), int(n)

    a, b = sorted(end, key=channel_order)
    path = f"candidates[state_a={a}&state_b={b}].defect_zero_field_mhz"
    out = output(["forster", row["species"], start[0]], path, "uncertainty.defect_mhz_unc")
    scale = HZ_PER_MHZ / checked_scale(row["unit"], FREQUENCY_HZ)
    return mapping("forster_defect", out, scale, abs=True)


def c6(row, atom):
    """Propose a C6 expression when the source gives the sign and pair geometry."""
    meta = metadata(row)
    labels = row["states"]
    if len(labels) == 1:
        labels = labels[0].split(" + ")
    if len(labels) != 2:
        raise Unreviewed("Need two explicitly identified pair states")

    if "|c6|" in meta:
        value = "abs(a.c6_ghz_um6)"
    elif re.search(r"-\s*(?:f6\(r\)\s*)?c6(?:\(r\))?\s*/", meta):
        value = "-a.c6_ghz_um6"
    elif re.search(r"v(?:\(r\))?\s*=\s*\+?c6\s*/", meta):
        value = "a.c6_ghz_um6"
    else:
        raise Unreviewed("Need the source's C6 sign convention or an explicit magnitude")

    projections = [re.fullmatch(r"(.+) m[Jj]=([+-]?[\d/]+)", label) for label in labels]
    if all(projections):
        if "theta = 0" not in meta or "zero applied field" not in meta:
            raise Unreviewed("Need the source's interatomic angle and applied fields")
        states_and_projections = [(exact_state(match[1], atom["class"]), match[2])
                                  for match in projections]
        ((first, m1), (second, m2)) = states_and_projections

        def projection(text):
            numerator, sep, denominator = text.partition("/")
            return str(int(numerator) / int(denominator)) if sep else numerator

        projection_args = ["--theta", "0", "--mj", projection(m1), "--mj2", projection(m2)]
    else:
        first, second = [exact_state(label, atom["class"]) for label in labels]
        if not (all(state.endswith("_1S0") for state in (first, second))
                and ("ground" in meta or "x1sigma_g+" in meta)):
            raise Unreviewed("Need the pair magnetic projections and interatomic angle")
        projection_args = []  # The scalar J=0 ground-state pair has no axis dependence.

    unit = row["unit"]
    factor = unit_factor("GHz um^6", unit)
    if unit == "a.u. (C6 n^-11)":
        raise Unreviewed("Need the source's principal quantum number in the C6 scaling")
    cmd = ["pair", row["species"], first, "--state2", second, *projection_args]
    return expression_mapping("c6", cmd, f"{value} / {factor}" if factor != 1 else value)


def branching_ratio(row, atom):
    """Propose a fraction or odds when the source identifies the upper state."""
    meta = metadata(row)
    odds = re.search(r"\b([a-z])\s*/\s*\(\s*1\s*-\s*\1\s*\)", meta)
    fraction = re.search(r"branching fraction\b|probability of decay|normalized to unity", meta)
    if len(row["states"]) != 2 or not (fraction or odds):
        raise Unreviewed("Need the upper and lower states and a fraction, odds or channel ratio convention")
    labels = row["states"]
    upper = [i for i, label in enumerate(labels)
             if re.search(r"(?:decay from|decay of|fraction of) " + re.escape(label.lower()) + r"\b", meta)]
    if len(upper) != 1:
        raise Unreviewed("Need an explicit upper state for the branching fraction")
    initial = exact_state(labels[upper[0]], atom["class"])
    final = exact_state(labels[1 - upper[0]], atom["class"])
    factor = unit_factor("fraction", row["unit"])
    rate = f"a.top_channels[final_state={final}].rate_s_inv"
    total = "a.rate_radiative_s_inv"
    denominator = f"({total} - {rate})" if odds else total
    expr = f"{rate} / {denominator}"
    if factor != 1:
        expr += f" / {factor}"
    cmd = ["lifetime", row["species"], initial, "--temp", "0"]
    return expression_mapping("branching_ratio", cmd, expr)


def wavelength_vacuum(row, atom):
    """Compare the vacuum wavelength of the same full interval, in nm on both sides."""
    frequency = transition_frequency({**row, "unit": "Hz"}, atom)
    if frequency["cmd"][0] != "transition":
        raise Unreviewed("Need a vacuum wavelength for a full ordinary transition interval")
    sigma = "uncertainty.wavelength_nm_unc" if frequency.get("sigma") is not None else None
    return mapping("wavelength_vacuum", output(frequency["cmd"], "wavelength_nm", sigma),
                   checked_scale(row["unit"], {"nm": UNCHANGED}))


def transition_energy(row, atom):
    """Convert the full ordinary transition frequency to photon energy E = hν in eV."""
    if "photon energy h nu" not in metadata(row):
        raise Unreviewed("Does the reference energy correspond to a photon carrying the full level interval?")
    checked_scale(row["unit"], {"eV": UNCHANGED})
    entry = transition_frequency({**row, "unit": "Hz"}, atom)
    entry["scale"] *= PLANCK_J_S / ELEMENTARY_CHARGE_C
    return entry


def vacuum_wavenumber(row, atom):
    """Compare vacuum wavenumber ν/c in cm^-1 for the full ordinary transition frequency."""
    if "nu/c" not in metadata(row):
        raise Unreviewed("Does the reference wavenumber use ν/c rather than angular wave number or an air wavelength?")
    checked_scale(row["unit"], {"cm^-1": UNCHANGED})
    return transition_frequency(row, atom)


COMMON = {rule.__name__: rule for rule in (
    level_energy, transition_frequency, reduced_e1, lifetime, ionization_energy, polarizability,
    stark_polarizability, g_factor, decay_rate, wavelength_vacuum, branching_ratio,
)}
COMMON.update({"other:transition_energy": transition_energy, "other:wavenumber_vacuum": vacuum_wavenumber})
ONE_VALENCE_RULES = {**COMMON, "tuneout_wavelength": tuneout_wavelength, "quantum_defect": quantum_defect,
                    "forster_defect": forster_defect, "c6": c6,
                    "other:fine_structure_interval": fine_structure_interval}
RULES = {
    "alkali": ONE_VALENCE_RULES,
    "ion": {**ONE_VALENCE_RULES, "reduced_e2": reduced_e2},
    "divalent": {**COMMON, "magic_wavelength": magic_wavelength,
                 "other:magic_frequency": magic_wavelength, "c6": c6,
                 "other:level_separation": level_separation},
}

NOT_AVAILABLE = {
    "isotope_shift": "No isotope-shift output with resolved hyperfine components and isotope sign",
    "scattering_length": "No scattering calculation for the ground-state molecular potential",
    "quantum_defect": "No calculated Ritz coefficients in level/series; the per-level defect is a different quantity",
    "wavelength_air": "transition prints vacuum wavelength; no air-index model for the specified atmosphere",
    "other:hyperfine_anomaly": "No hyperfine anomaly output",
    "other:hyperfine_scaling_coefficient": "No fitted hyperfine scaling coefficient output",
    "other:hyperpolarizability": "No lattice hyperpolarizability output",
    "other:hyperpolarizability_fit_coefficient": "No thermally averaged lattice hyperpolarizability output",
    "other:hyperpolarizability_shift_coefficient": "No two-photon lattice hyperpolarizability output",
    "other:ice_light_shift_per_intensity": "No isolated-core excitation spectroscopy output",
    "other:ice_resonance_offset": "No isolated-core autoionization frequency output",
    "other:lattice_quenching_rate": "No lattice-induced quenching rate output",
    "other:m1e2_light_shift_coefficient": "No M1/E2 differential lattice coefficient output",
    "other:e2m1_polarizability": "No E2/M1 differential lattice polarizability output",
    "other:m1e2_shift_coefficient": "No M1/E2 clock shift coefficient output",
    "other:rydberg_collision_cross_section": "No Rydberg collisional cross section output",
    "other:photoionization_rate": "lifetime prints BBR photoionization, no trap-laser photoionization rate",
    "other:pair_resonance_detuning": "No photoassociation detuning for an optical macrodimer transition",
    "other:fine_structure_expansion": "No fit of the pair of fine-structure Rydberg ladders to the source's interval expansion",
    "other:light_shift_slope": "No lattice-recoil-normalized derivative of the differential light shift",
    "other:operational_magic_offset": "No finite-depth operational magic frequency for the thermal lattice ensemble",
    "other:magic_frequency_isotope_difference": "No isotope-resolved clock magic frequency difference",
    "other:differential_light_shift_per_trap_depth": "No differential response for the specified sublevels and tweezer depth",
    "other:vector_lightshift_coefficient": "No vector lattice-shift coefficient per recoil depth for the specified clock transition",
    "other:tensor_lightshift_coefficient": "No tensor lattice-shift coefficient per recoil depth for the specified clock transition",
    "other:core_transition_shift_vs_free_ion": "No core-embedded versus free-ion transition shift output",
    "other:bbr_static_coefficient": "No differential blackbody clock shift coefficient",
    "other:magic_angle": "No magic lattice polarization angle output",
    "other:magic_polarization_angle": "No magic tweezer polarization angle output",
    "other:magic_polarization_ellipticity": "No magic ellipticity output",
    "other:reduced_m2": "transition supports electric E1 and E2; no magnetic M2 reduced element",
}

PENDING = {
    "c3": "Need to match exchange versus ordered-pair coupling, symmetrization, and the electric and magnetic fields",
    "other:forster_field": "Need to match an isolated-channel zero of the Stark defect to the finite-R resonant pair measurement",
    "other:blockade_radius": "Need the same finite-distance blockade criterion, angle and asymptotic C6 branch",
    "other:stark_shift": "Need an exact CLI field grid point, resolved magnetic sublevel and its pointwise uncertainty",
    "linewidth": "Need a free-atom natural linewidth with the stated FWHM and Γ versus Γ/2π normalization",
    "other:level_separation": "Need a unique CLI label for both states, including hyperfine branch and signed interval convention",
    "other:polarizability_ratio": "Need the same scalar/tensor convention, isotope and wavelength for both terms",
    "other:tensor_polarizability": "Need the isotope and tensor response convention for a supported CLI state",
    "other:line_strength_ratio": "Need the same reduced-element convention for both transitions and an uncertainty for their ratio",
    "other:matrix_element_ratio": "Need the ordered transitions, common reduced-element phase convention and an uncertainty for the ratio",
    "quantum_defect": "Need to match a state-specific defect or a named Ritz coefficient, its expansion denominator and its coefficient uncertainty",
    "magic_wavelength": "Need the same pair of states, differential Stark zero and optical polarization; one-valence tuneout gives a single-state zero",
    "other:magic_wavelength_frequency": "Need to establish the E1 clock crossing, isotope and branch rather than a sublevel-specific or multipolar crossing",
    "other:tuneout_wavelength_frequency": "Need an isotope-specific single-state tune-out; divalent tuneout gives clock magic",
    "other:fine_structure_interval": "Need the full interval between hyperfine centres of gravity",
    "other:fine_structure_splitting": "Need the isotope and the full interval between hyperfine centres of gravity",
    "other:diamagnetic_shift": "Need a differential quadratic coefficient for the named spin projections in the hyperfine Paschen–Back regime",
    "other:linear_zeeman_coefficient": "Need the differential slope for the resolved magnetic sublevels and field regime",
    "other:second_order_zeeman_coefficient": "Need the signed quadratic clock coefficient with hyperfine mixing and stated field units",
    "other:dipolar_exchange_coupling": "Need the signed exchange Hamiltonian coefficient, pair geometry, and field conditions",
    "other:dipolar_oscillation_frequency": "Need the same exchange oscillation definition, separation and field conditions",
    "other:population_decay_time": "Need to distinguish initial-state depletion from decay of the entire interacting Rydberg population",
    "other:hyperfine_shift": "Need the resolved component, centroid zero and signed shift convention",
    "other:branching_ratio_lower_bound": "Need a measured branching fraction rather than a lower bound",
    "other:rabi_frequency": "Need the same multipole, sublevel transition, beam geometry, and Ω versus Ω/2π definition",
    "other:transition_dipole_moment": "Need a polarization-resolved isolated-core Rabi matrix element, with the same angular normalization",
}


def unavailable(quantity, atoms):
    if quantity == "tuneout_wavelength" and atoms and all(a["class"] == "divalent" for a in atoms):
        return "Divalent tuneout gives clock magic, with no single-state tune-out output"
    if quantity == "quantum_defect" and any(a["class"] != "divalent" for a in atoms):
        return None  # atom show has input Ritz coefficients, with conventions and sigmas still to verify
    return NOT_AVAILABLE.get(quantity)


def can_judge(row):
    return (row["sigma"] or 0) > 0 and (
        row["kind"] == "measured" or row["kind"] == "derived" and row["theory_input"] is False
    )


def frequency_table_key(row):
    source = row.get("source", {})
    table = source.get("locator", "").partition(",")[0]
    if table.startswith("Table ") and source.get("identifier"):
        return source["identifier"], table, row["species"], tuple(row["states"])
    return None


def source_needs_clarification(row):
    return "do not use this row as a judge until the source is clarified" in metadata(row)


def hyperfine_state(row, atom):
    labels = row["states"]
    if label := hyperfine_label(row):
        labels = [label[1]]
    normalized = []
    for label in labels:
        label = re.sub(r"\s*\(?\bF'?\s*=.*$", "", label, flags=re.I).strip()
        label = re.sub(r"^(?:\d+[spdfghik]\d+\s+)+", "", label, flags=re.I)
        # A bare ionic term symbol specifies multiplicity and J. An
        # unambiguous corresponding catalog term supplies n.
        if atom["class"] == "ion" and re.fullmatch(r"2[SPDFGHIK]\d+/2", label):
            qd = atom.get("quantum_defects") or {}
            matches = [state for state in qd.get("low_n_anchors", {})
                       if state.lstrip("0123456789") == label[1:]]
            if len(matches) == 1:
                label = matches[0]
        normalized.append(label)
    resolved = states({**row, "states": normalized}, atom, len(normalized))
    if len(set(resolved)) != 1:
        raise Unreviewed("Need one fine-structure state for a hyperfine constant or interval")
    return resolved[0]


# Outer turning-point ceiling (Bohr) for direct alkali hyperfine benchmarks.
# Above it, use the highest lower-n Ritz anchor within the ceiling in the same
# (l, j) channel. The solver still checks the actual orbital edge weight.
# Mirrors HYPERFINE_R_PLUS_LOCALIZED_MAX in crates/fugu/src/hyperfine_a.rs.
HYPERFINE_R_PLUS_LOCALIZED_MAX = 45.0
_NOBLE_CORE_SHELLS = (
    (2, 10, 18, 36, 54, 86),  # l = 0 (S)
    (10, 18, 36, 54, 86),     # l = 1 (P)
    (36, 54, 86),             # l = 2 (D)
    (86,),                    # l = 3 (F)
)


def _alkali_n_base(atom, l):
    z_datum = atom.get("Z")
    if z_datum is None or l >= len(_NOBLE_CORE_SHELLS):
        return None
    z = int(z_datum["value"] if isinstance(z_datum, dict) else z_datum)
    z_core = z - 1
    occupied = sum(1 for threshold in _NOBLE_CORE_SHELLS[l] if z_core >= threshold)
    return l + 1 + occupied


def _ritz_nu(n, coefs, convention):
    d0 = coefs[0]
    x0 = n - d0
    if x0 <= 0.0:
        return None
    if convention == "fixed":
        mu = sum(c / (x0 ** (2 * k)) for k, c in enumerate(coefs))
        nu = n - mu
        return nu if nu > 0.0 else None
    nu = x0
    for _ in range(64):
        if nu <= 0.0:
            return None
        mu = sum(c / (nu ** (2 * k)) for k, c in enumerate(coefs))
        dmu = sum(-2 * k * c / (nu ** (2 * k + 1)) for k, c in enumerate(coefs) if k > 0)
        f = nu + mu - n
        if abs(f) <= 1e-14 * max(nu, 1.0):
            return nu
        fp = 1.0 + dmu
        if fp <= 0.0:
            return None
        nxt = nu - f / fp
        if abs(nxt - nu) <= 1e-14 * max(nu, 1.0):
            return nxt if nxt > 0.0 else None
        nu = nxt
    return None


def _outer_turning_point(nu, l):
    disc = max(0.0, 1.0 - (l * (l + 1)) / (nu * nu))
    return nu * nu * (1.0 + math.sqrt(disc))


def qdt_hyperfine_args(atom, state):
    """Explicit QDT scaling flags from the stored Ritz table when `state` exceeds cavity localization."""
    if atom.get("class") != "alkali":
        return []
    match = FINE_STRUCTURE.fullmatch(state)
    if not match:
        return []
    n_str, orbital, twice_j = match.groups()
    n = int(n_str)
    orbital = orbital.upper()
    l = ORBITALS.index(orbital)
    n_base = _alkali_n_base(atom, l)
    if n_base is None or n <= n_base:
        return []
    qd = atom.get("quantum_defects") or {}
    channel = f"{orbital}{twice_j}/2"
    raw_coefs = (qd.get("series") or {}).get(channel)
    if not raw_coefs:
        return []
    coefs = [float(c["value"] if isinstance(c, dict) else c) for c in raw_coefs]
    meta = (qd.get("series_meta") or {}).get(channel) or {}
    raw_conv = meta.get("convention") or qd.get("convention") or "iterative_n_star"
    conv = "fixed" if raw_conv == "fixed_n_minus_delta0" else "iterative"
    target_nu = _ritz_nu(n, coefs, conv)
    if target_nu is None or _outer_turning_point(target_nu, l) <= HYPERFINE_R_PLUS_LOCALIZED_MAX:
        return []
    anchor_n = None
    for cand_n in range(n - 1, n_base - 1, -1):
        cand_nu = _ritz_nu(cand_n, coefs, conv)
        if cand_nu is not None and _outer_turning_point(cand_nu, l) <= HYPERFINE_R_PLUS_LOCALIZED_MAX:
            anchor_n = cand_n
            break
    if anchor_n is None:
        return []
    mu_csv = ",".join(f"{c:.12g}" for c in coefs)
    return [
        "--qdt-anchor", f"{anchor_n}{channel}",
        "--ritz-mu", mu_csv,
        "--ritz-convention", conv,
    ]


def nuclear_spin(record):
    numerator, _, denominator = str(record["spin"]["value"]).partition("/")
    return float(numerator) / float(denominator or "1")


def _divalent_principal_hyperfine_state(atom, state):
    """True when `state` is a principal two-valence state supported by `fugu hyperfine`."""
    match = re.fullmatch(r"(\d+)_([13])([SPDFGHIK])(\d+)", state)
    if not match:
        return False
    n, mult, orbital, j_str = match.groups()
    n, s, l, j = int(n), (int(mult) - 1) // 2, ORBITALS.index(orbital), int(j_str)
    if l > 2 or j == 0:
        return False
    z_datum = atom.get("Z")
    if z_datum is None:
        return False
    z = int(z_datum["value"] if isinstance(z_datum, dict) else z_datum)
    z_core = z - 2
    if z_core < 2:
        return False
    n_s0 = 1 + sum(1 for t in _NOBLE_CORE_SHELLS[0] if z_core >= t)
    if l == 0:
        return s == 1 and j == 1 and n == n_s0 + 1
    n_l0 = l + 1 + sum(1 for t in _NOBLE_CORE_SHELLS[l] if z_core >= t)
    return n == n_l0 and (
        (l == 1 and ((s == 0 and j == 1) or (s == 1 and j in (1, 2))))
        or (l == 2 and ((s == 0 and j == 2) or (s == 1 and j in (1, 2, 3))))
    )


def _parse_half_int(text):
    num, _, den = text.partition("/")
    return float(num) / float(den or "1")


def _casimir_coeffs(i, j, f):
    k = f * (f + 1.0) - i * (i + 1.0) - j * (j + 1.0)
    ca = 0.5 * k
    if i >= 1.0 and j >= 1.0:
        cb = (1.5 * k * (k + 1.0) - 2.0 * i * (i + 1.0) * j * (j + 1.0)) / (
            4.0 * i * (2.0 * i - 1.0) * j * (2.0 * j - 1.0)
        )
    else:
        cb = 0.0
    return ca, cb


def _hyperfine_interval_spec(row, i, j):
    """Return (f_from, f_to, unsigned) for a hyperfine interval in a manifold with electronic J.

    The returned expression evaluates |E(f_to) - E(f_from)| when unsigned is True,
    or signed E(f_to) - E(f_from) when unsigned is False. For J > 1/2, intervals whose
    sign or subtraction order is not stated by the source convention stay Unreviewed.
    """
    state_text = " ".join(row["states"])
    conv_text = row.get("convention") or ""
    conv = conv_text.lower()
    loc = (row.get("source", {}).get("locator") or "").lower()
    conv_loc = f"{conv} {loc}"

    explicit = re.search(
        r"\be\s*\(\s*f'*\s*=\s*(\d+(?:/2)?)\s*\)\s*[-–]\s*e\s*\(\s*f'*\s*=\s*(\d+(?:/2)?)\s*\)",
        conv_loc,
    ) or re.search(
        r"\bdelta\s*(?:nu|f|e)\s*_?\s*(\d+(?:/2)?)\s*[-–]\s*(\d+(?:/2)?)\b",
        conv_loc,
    )

    def extract_fs(src):
        found = [_parse_half_int(m) for m in re.findall(r"\bF'*\s*=\s*(\d+(?:/2)?)", src)]
        if len(found) < 2:
            pair = re.search(r"\bF'*\s*=\s*(\d+(?:/2)?)\s*(?:<->|->|-|–)\s*(\d+(?:/2)?)\b", src)
            if pair:
                found = [_parse_half_int(pair[1]), _parse_half_int(pair[2])]
        return found

    state_fs = extract_fs(state_text)
    conv_fs = extract_fs(conv_text)
    if state_fs and conv_fs and set(state_fs) != set(conv_fs):
        raise Unreviewed("State F levels disagree with convention F levels")
    fs = state_fs or conv_fs
    if not fs and explicit:
        fs = [_parse_half_int(explicit[1]), _parse_half_int(explicit[2])]
    if len(fs) == 2 and fs[0] != fs[1]:
        f_a, f_b = fs
    elif len(fs) == 0 and (j == 0.5 or i == 0.5):
        f_a, f_b = abs(i - j), i + j
    else:
        raise Unreviewed("Need two explicit F levels for a hyperfine interval with J > 1/2")
    for f in (f_a, f_b):
        steps = f - abs(i - j)
        if not steps.is_integer() or not 0 <= steps <= 2 * min(i, j):
            raise Unreviewed(f"F={f:g} is incompatible with nuclear spin {i:g} and electronic J={j:g}")

    if explicit:
        f_to, f_from = _parse_half_int(explicit[1]), _parse_half_int(explicit[2])
        if {f_from, f_to} != {f_a, f_b}:
            raise Unreviewed("Explicit hyperfine interval formula disagrees with the state F levels")

    printed_mag = bool(re.match(r"\s*\|[^|]+\|", row.get("printed") or ""))
    explicit_mag = (
        printed_mag
        or "unsigned" in conv_loc
        or bool(re.search(r"\|[^|]*(?:e\s*\(|delta\s*(?:nu|f|e)|f'*\s*=)[^|]*\|", conv_loc))
    )
    if explicit_mag:
        f_lo, f_hi = sorted((f_a, f_b))
        return f_lo, f_hi, True

    if explicit:
        return f_from, f_to, False

    trans = re.search(r"\btransition\s+f'*\s*=\s*(\d+(?:/2)?)\s*->\s*f'*\s*=\s*(\d+(?:/2)?)\b", conv)
    if trans:
        f_init, f_final = _parse_half_int(trans[1]), _parse_half_int(trans[2])
        if {f_init, f_final} != {f_a, f_b}:
            raise Unreviewed("Transition F labels disagree with the interval F levels")
        if "-deltaw" in conv:
            return f_init, f_final, False
        if "deltaw" in conv:
            return f_final, f_init, False

    if "negative: inverted" in conv_loc or "positive: normal" in conv_loc:
        f_lo, f_hi = sorted((f_a, f_b))
        return f_lo, f_hi, False

    if any(
        phrase in conv_loc
        for phrase in ("zero-field splitting", "delta w/h", "split by", "separation of")
    ):
        f_lo, f_hi = sorted((f_a, f_b))
        return f_lo, f_hi, True

    if j == 0.5:
        f_lo, f_hi = sorted((f_a, f_b))
        return f_lo, f_hi, False

    raise AmbiguousConvention(
        "Hyperfine interval sign or subtraction order is not explicitly stated in source convention"
    )


def hyperfine_mapping(row, atoms, nuclear):
    species = row["species"]
    atom = atoms.get(species)
    record = nuclear.get(species.removesuffix("+"))
    if atom is None:
        if record is None:
            raise Unreviewed(f"Isotope {species!r} is outside the fugu catalog and has no evaluated nuclear data")
        element = species.lstrip("0123456789")
        atom = next((model for isotope, model in atoms.items()
                     if isotope.lstrip("0123456789") == element), None)
        if atom is None:
            raise Unreviewed("No electronic family for this isotope in the mapping catalog")
        if not record.get("spin") or nuclear_spin(record) == 0:
            raise Unreviewed("The isotope has no nonzero evaluated nuclear spin")
        if not record.get("mu_N") or float(record["mu_N"]["value"]) == 0:
            raise Unreviewed("The isotope has no nonzero evaluated nuclear magnetic moment")
        if row["quantity"] == "hyperfine_constant" and hyperfine_component(row)[0] == "b":
            if nuclear_spin(record) < 1.0 or not record.get("Q_barn"):
                raise Unreviewed("The isotope has no evaluated nuclear electric quadrupole moment Q")
        if not record.get("r_rms_fm"):
            raise Unreviewed("The isotope has no evaluated nuclear charge radius")
    if atom["class"] not in {"alkali", "ion", "divalent"}:
        raise Unreviewed("Unsupported electronic family for hyperfine calculation")
    quantity = row["quantity"]
    component = None
    if quantity != "hyperfine_splitting":
        component, _ = hyperfine_component(row)
        if component == "c":
            raise Unreviewed("The magnetic-octupole operator for C is unavailable")
        if "includes diamagnetic shift" in (row.get("conditions") or "").lower():
            raise Unreviewed("The reported A includes a finite-field diamagnetic shift")
    try:
        state = hyperfine_state(row, atom)
    except Unreviewed:
        if atom["class"] == "divalent":
            raise Unreviewed(
                "Divalent hyperfine currently supports principal valence states (ns np, ns (n-1)d/nd, ns (n+1)s)"
            ) from None
        raise
    if atom["class"] == "divalent":
        if not _divalent_principal_hyperfine_state(atom, state):
            raise Unreviewed(
                "Divalent hyperfine currently supports principal valence states (ns np, ns (n-1)d/nd, ns (n+1)s)"
            )
        j = float(state.split("_")[1][2:])
    else:
        _, _, twice_j = FINE_STRUCTURE.fullmatch(state).groups()
        j = int(twice_j) / 2.0
    factor = unit_factor("MHz", row["unit"])
    cmd = ["hyperfine", species, state, *qdt_hyperfine_args(atom, state)]
    if quantity != "hyperfine_splitting":
        if component == "b":
            if j < 1.0:
                raise Unreviewed("Electric-quadrupole constant B vanishes for J < 1")
            if record is not None and (nuclear_spin(record) < 1.0 or not record.get("Q_barn")):
                raise Unreviewed("Electric-quadrupole constant B requires nuclear spin I >= 1 and evaluated Q")
            field = "b_mhz"
        else:
            field = "a_mhz"
        entry = mapping(quantity, output(cmd, field), scale=1 / factor)
        printed_magnitude = re.match(r"\s*\|[^|]+\|", row.get("printed") or "")
        assigned_sign = re.search(
            r"\bsign (?:is )?(?:assigned|determined) by [^;]+ from (?:a )?scaling laws?\b",
            metadata(row),
        )
        if printed_magnitude or assigned_sign:
            entry["abs"] = True
            # Keep the sign convention of the stored reference. The resulting
            # distance is between magnitudes even when the survey assigned a sign.
            if row["value"] < 0:
                entry["scale"] = -entry["scale"]
        return entry
    if not record:
        raise Unreviewed("No evaluated nuclear spin for the interval")
    i = nuclear_spin(record)
    if i <= 0:
        raise Unreviewed("Nuclear spin zero has no hyperfine interval")
    f_from, f_to, unsigned = _hyperfine_interval_spec(row, i, j)
    if j == 0.5:
        sign_prefix = "-" if f_to < f_from else ""
        expr = f"{sign_prefix}({i:g} + 0.5) * a.a_mhz"
    else:
        ca1, cb1 = _casimir_coeffs(i, j, f_from)
        ca2, cb2 = _casimir_coeffs(i, j, f_to)
        ca, cb = ca2 - ca1, cb2 - cb1
        if abs(cb) > 1e-12:
            if not record.get("Q_barn"):
                raise Unreviewed("Hyperfine interval with J > 1/2 requires evaluated nuclear Q")
            sign = "+" if cb >= 0 else "-"
            expr = f"({ca:.16g} * a.a_mhz {sign} {abs(cb):.16g} * a.b_mhz)"
        else:
            expr = f"{ca:.16g} * a.a_mhz"
    if unsigned:
        expr = f"abs({expr})"
    if factor != 1:
        expr += f" / {factor:.16g}"
    return expression_mapping(quantity, cmd, expr)


def batch_levels(mappings, atoms):
    """Use one series call for a group of states; series calls the same level solver."""
    groups = defaultdict(list)
    for entry in mappings:
        for out in (entry, entry.get("minus")):
            if not out or not out.get("cmd") or out["cmd"][0] != "level":
                continue
            _, species, state = out["cmd"]
            match = re.fullmatch(r"(\d+)_([13])([SPDFGHIK])(\d+)", state)
            if not match:
                continue
            n, mult, orbital, j = match.groups()
            if atoms[species]["nuclear_spin_I"] and (mult, j) == ("1", "0"):
                continue  # CLI series would select its odd-isotope FJ mode.
            groups[species, str(ORBITALS.index(orbital)), str((int(mult) - 1) // 2), j].append((int(n), out))
    for (species, l, spin, j), requests in groups.items():
        ns = {n for n, _ in requests}
        if len(ns) < 2:
            continue
        cmd = ["series", species, "--l", l, "--s", spin, "--j", j,
               "--n-min", str(min(ns)), "--n-max", str(max(ns))]
        for n, out in requests:
            out["cmd"] = cmd
            out["value"] = f"[n={n}].{out['value']}"
            if out.get("sigma") is not None:
                out["sigma"] = f"[n={n}].{out['sigma']}"


def shift_group(row):
    return (row["species"], *sorted((row["lower"], row["upper"])),
            *sorted((row["iso_a"], row["iso_b"])))


def _species_catalog_atom(element, atoms):
    return next(
        (atom for species, atom in atoms.items() if species.lstrip("0123456789") == element),
        None,
    )


def _ab_initio_isotope_shift_mapping(row, selected, atoms, nuclear):
    """Ab initio isotope-shift mapping for 2-3 isotope one-valence species without King-plot holdout dof."""
    element = selected["species"]
    atom = _species_catalog_atom(element, atoms)
    if atom is None or atom.get("class") not in {"alkali", "ion"}:
        return None
    lower, upper = selected["lower"], selected["upper"]
    species_a = f"{selected['iso_a']}{element}"
    species_b = f"{selected['iso_b']}{element}"
    z_datum = atom.get("Z")
    z = int(z_datum["value"] if isinstance(z_datum, dict) else z_datum) if z_datum is not None else None
    z_net = int(atom.get("z_net", 2 if atom.get("class") == "ion" else 1))
    if z is not None and z == z_net:
        nl_lo, nl_hi = _state_nl(lower), _state_nl(upper)
        if not supports_bound_qed(species_b, atom, (lower, upper)) or nl_lo is None or nl_hi is None or nl_lo[0] >= nl_hi[0]:
            return None
        scale = FREQUENCY_HZ["GHz"] / FREQUENCY_HZ[row["unit"]]
        expr = "(a.frequency_ghz - b.frequency_ghz)"
        if scale != 1:
            expr += f" * {scale:.16g}"
        return {
            "class": "isotope_shift",
            "basis": "ab initio point-nucleus bound-state QED frequency difference",
            "cmds": {
                "a": f"transition {species_b} {lower} {upper} --bound-qed",
                "b": f"transition {species_a} {lower} {upper} --bound-qed",
            },
            "expr": expr,
        }
    if not (FINE_STRUCTURE.fullmatch(lower) and FINE_STRUCTURE.fullmatch(upper)):
        return None
    nl_lo, nl_hi = _state_nl(lower), _state_nl(upper)
    if nl_lo is None or nl_hi is None or nl_lo == nl_hi:
        return None
    if nuclear and not all(
        (nuclear.get(sp.removesuffix("+")) or {}).get("r_rms_fm")
        for sp in (species_a, species_b)
    ):
        return None
    cmd = ["transition", species_b, lower, upper,
           "--isotope-reference", str(selected["iso_a"]), "--cc-isotope-shift"]
    scale = FREQUENCY_HZ["MHz"] / FREQUENCY_HZ[row["unit"]]
    return mapping(
        "isotope_shift",
        output(cmd, "isotope_shift_mhz"),
        scale,
        basis="ab initio correlated EA-CCSD mass and field shift",
    )


def isotope_shift_mapping(row, selected, holdout):
    species = f"{selected['iso_b']}{selected['species']}"
    cmd = ["transition", species, selected["lower"], selected["upper"],
           "--isotope-reference", str(selected["iso_a"]), "--isotope-shift-only",
           "--holdout", ",".join(holdout)]
    scale = FREQUENCY_HZ["MHz"] / FREQUENCY_HZ[row["unit"]]
    return mapping("isotope_shift", output(cmd, "isotope_shift_mhz", "isotope_shift_sigma_mhz"),
                   scale, basis="fitted, leave one measurement group out")


def isotope_named_by_source(row, nuclear):
    element = row["species"]
    meta = " ".join(row.get(field) or "" for field in ("conditions", "convention"))
    if re.search(r"abundance.weighted|terrestrial isotopic abundances|natural isotopic mixture", meta, re.I):
        raise Unreviewed("The source gives an isotope-mixture observable; fugu's fit gives individual isotope shifts")
    symbol = element.removesuffix("+")
    names = set(re.findall(rf"(?<![\w])([0-9]+{re.escape(symbol)})\b", meta))
    names &= nuclear.keys()
    if len(names) != 1:
        raise Unreviewed("Which isotope or isotopic mixture did the source measure?")
    return names.pop() + ("+" if element.endswith("+") else "")


def derived_isotope_transition(row, atoms, nuclear, isotope_fits, references):
    """Use transition's fitted centroid correction only where both levels are constrained."""
    species = row["species"]
    element = species.lstrip("0123456789")
    record = nuclear.get(species.removesuffix("+"))
    candidates = {
        isotope: atom for isotope, atom in atoms.items()
        if isotope.lstrip("0123456789") == element
    }
    if not candidates:
        raise Unreviewed(f"No catalog electronic reference for {species}")
    if not record:
        raise Unreviewed(f"No evaluated nuclear mass and spin for {species}")
    if row["quantity"] != "transition_frequency":
        raise Unreviewed(f"No isotope-specific {row['quantity']} output for {species}; the shift fit models centroid transition intervals")
    if re.search(r"\bF'*\s*=|\bmF\s*=", " ".join(row["states"])):
        raise Unreviewed("The isotope-shift fit cannot correct a resolved hyperfine component")
    fit = (isotope_fits or {}).get("fit")
    can_bound_qed = any(_is_bound_qed_species(species, a) for a in candidates.values())
    if not fit and not can_bound_qed:
        raise Unreviewed(f"No fitted centroid transition contrasts for {species}")

    groups = {shift_group(item) for item in (isotope_fits or {}).get("rows", [])}
    reference = max(candidates, key=lambda label: (
        sum(nuclear[label.removesuffix("+")]["A"] in group[-2:] for group in groups),
        nuclear[label.removesuffix("+")]["A"],
    ))
    mass = record["A"]
    reference_mass = nuclear[reference.removesuffix("+")]["A"]
    atom = {**candidates[reference], "nuclear_spin_I": nuclear_spin(record)}
    labels = []
    for label in row["states"]:
        if atom["class"] == "ion" and (bare := re.fullmatch(r"2([SPDFGHIK]\d+/2)", label)):
            anchors = (atom.get("quantum_defects") or {}).get("low_n_anchors", {})
            matching = [anchor for anchor in anchors if anchor.lstrip("0123456789") == bare[1]]
            if len(matching) == 1:
                label = matching[0]
        labels.append(label)
    entry = transition_frequency({**row, "states": labels}, atom)
    if entry["cmd"][0] != "transition":
        raise Unreviewed("The signed interval needs isotope-specific level energies")
    if "--bound-qed" in entry["cmd"][4:]:
        entry["basis"] = "ab initio point-nucleus bound-state QED frequency"
        return entry, None
    if not fit:
        raise Unreviewed(f"No fitted centroid transition contrasts for {species}")
    if len(entry["cmd"]) != 4:
        raise Unreviewed("Derived isotope transitions do not support extra transition flags")
    _, _, lower, upper = entry["cmd"]
    levels = fit["levels"].get(element, {})
    if any(level not in levels for level in (lower, upper)):
        raise Unreviewed("The fitted isotope shifts do not connect both transition levels to ground")
    if any(str(a) not in fit["lambda"] for a in (mass, reference_mass)):
        raise Unreviewed("The isotope-shift fit does not determine both nuclear radii")
    group = (element, *sorted((lower, upper)), *sorted((mass, reference_mass)))
    if fit["information_only"] and group not in groups:
        raise Unreviewed("The one-pair fit can only reconstruct retained transition groups")

    entry["basis"] += f", centroid isotope shift from {reference}"
    paper = row["source"]["identifier"]
    reused = any(
        {lower, upper}.intersection((item["lower"], item["upper"]))
        and mass in (item["iso_a"], item["iso_b"])
        and references[item["id"]]["source"]["identifier"] == paper
        for item in isotope_fits["rows"]
        if item["id"] in references
    )
    info = (
        "The absolute frequency and a fitted isotope shift share a source" if reused else
        "Only one isotope pair in the species fit" if fit["information_only"] else None
    )
    return entry, info


def source_paper(row):
    source = row.get("source", {})
    if row.get("origin"):
        return ("citation", row["origin"])
    identifier = source.get("identifier")
    if identifier:
        return ("identifier", re.sub(r"v\d+$", "", identifier))
    return ("citation", source.get("citation", ""))


def mqdt_fit_input(row, sources):
    """Identify the spectroscopy tables used to fit the model for this isotope."""
    if row["quantity"] not in {"level_energy", "transition_frequency", "other:level_separation"}:
        return False
    source = row.get("source", {})
    _, paper = source_paper(row)
    table = re.match(r"Table (S\d+|[IVXLCDM]+|\d+)\b", source.get("locator", ""))
    return bool(table and not row.get("origin")
                and table[1] in sources.get(paper, {}).get(row["species"], ()))


def fitted_series_input(row, atom, series):
    if row["quantity"] not in {"level_energy", "transition_frequency"}:
        return False
    try:
        labels = states(row, atom, len(row["states"]), resolved_f=True)
    except Unreviewed:
        return False
    anchors = (atom.get("quantum_defects") or {}).get("low_n_anchors", {})
    if atom["class"] == "divalent":
        levels = (atom.get("mqdt") or {}).get("low_n_levels_cm", {})
        ground = min(levels, key=lambda label: catalog_energy_value(levels[label]), default=None)
    else:
        ground = max(anchors, key=lambda label: catalog_energy_value(anchors[label]), default=None)
    for label in labels:
        term = label.partition("_F")[0]
        name = term.lstrip("0123456789").removeprefix("_")
        if term != ground and name in series:
            return True
    return False


def _citation_identities(citation):
    """Extract {(first_author_surname, volume, page, year), ...} from one citation segment."""
    if not citation:
        return set()
    first_author = citation.split(",")[0].strip()
    first_author = re.sub(r"\s+et\s+al\.?$", "", first_author, flags=re.I)
    first_author = re.split(r"\s+and\s+|\s*&\s*", first_author, maxsplit=1, flags=re.I)[0].strip()
    words = re.findall(r"[A-Za-z][A-Za-z'-]*", first_author)
    if not words:
        return set()
    surname = words[-1].lower()
    return {
        (surname, match[1], match[2].lower(), match[3])
        for match in re.finditer(
            r"\b(\d+)\s*,\s*([A-Za-z]?\d+)\s*(?:\([A-Za-z]\)\s*)?\(((?:19|20)\d{2})\)",
            citation,
        )
    }


def _anchor_table_and_ground(atom):
    """Return (anchor_table, ground_state_key) for one-valence or divalent catalog atoms."""
    if atom.get("class") == "divalent":
        table = (atom.get("mqdt") or {}).get("low_n_levels_cm") or {}
        ground = next((label for label, val in table.items() if catalog_energy_value(val) == 0.0), None)
        return table, ground
    table = (atom.get("quantum_defects") or {}).get("low_n_anchors") or {}
    ip = atom.get("Ip_cm")
    ip_val = ip.get("value") if isinstance(ip, dict) else (ip[0] if isinstance(ip, list) and ip else ip)
    ground = (
        next((label for label, val in table.items() if abs(catalog_energy_value(val) - ip_val) < 1e-3), None)
        if isinstance(ip_val, (int, float))
        else None
    )
    return table, ground


def _anchor_source_text(entry):
    if isinstance(entry, dict):
        return entry.get("source", "")
    if isinstance(entry, list) and len(entry) > 1:
        return entry[1]
    return ""


def _base_anchor_matches_citation(source_text, citation):
    if not source_text or not citation:
        return False
    row_idents = {
        ident
        for segment in re.split(r"\s*;\s*", citation)
        for ident in _citation_identities(segment)
    }
    if not row_idents:
        return False
    source_idents = {
        ident
        for segment in re.split(r"\s*;\s*", source_text)
        for ident in _citation_identities(segment)
    }
    return bool(row_idents & source_idents)


def _anchor_matches_row_paper(species, state, row, atom, anchor_papers):
    """True when the catalog anchor for (species, state) comes from the row's paper or origin."""
    table, _ = _anchor_table_and_ground(atom)
    if state not in table:
        return False
    ported = anchor_papers.get((species, state))
    if ported and source_paper(row) in ported:
        return True
    if ported and not row.get("origin"):
        return False
    citation = row.get("origin") or (row.get("source") or {}).get("citation", "")
    return _base_anchor_matches_citation(_anchor_source_text(table[state]), citation)


def _energy_mapping_endpoints(entry):
    """Return (species, endpoints) for a single-level or two-level catalog energy mapping."""
    cmd1 = entry.get("cmd") or []
    minus = entry.get("minus") or {}
    cmd2 = minus.get("cmd") or []
    if (
        len(cmd1) == 3 and len(cmd2) == 3
        and cmd1[0] == "level" and cmd2[0] == "level"
        and entry.get("value") in {"energy_cm", "binding_energy_cm"}
        and minus.get("value") in {"energy_cm", "binding_energy_cm"}
    ):
        if cmd1[1] != cmd2[1]:
            return None
        return cmd1[1], (cmd1[2], cmd2[2])
    if (
        len(cmd1) == 4 and not cmd2
        and cmd1[0] == "transition"
        and entry.get("value") in {"frequency_ghz", "wavelength_nm"}
    ):
        return cmd1[1], (cmd1[2], cmd1[3])
    if (
        len(cmd1) == 3 and not cmd2
        and cmd1[0] == "level"
        and entry.get("value") in {"energy_cm", "binding_energy_cm"}
    ):
        return cmd1[1], (cmd1[2],)
    return None


def catalog_anchor_input_reason(entry, row, atoms, anchor_papers, anchor_table_keys=None):
    """Return catalog_input reason when a mapping echoes a base anchor or derived two-anchor difference."""
    extracted = _energy_mapping_endpoints(entry)
    if not extracted:
        return None
    species, endpoints = extracted
    atom = atoms.get(species)
    if atom is None:
        return None
    table, ground = _anchor_table_and_ground(atom)
    if any(isinstance(v, dict) and v.get("row") == row["id"] for v in table.values()):
        return "this row is the source of a catalog number"
    if len(endpoints) == 1:
        excited = endpoints[0] if endpoints[0] != ground else None
    else:
        st1, st2 = endpoints
        excited = st2 if st1 == ground else (st1 if st2 == ground else None)
    if excited and excited != ground and excited in table:
        if (species, excited) in anchor_papers:
            # One paper can report independent experiments on the same line.
            # Direct inputs are tagged by row ID in build(). Require a quoted
            # origin or an explicit conversion of the same table's frequency.
            if row.get("origin") and source_paper(row) in anchor_papers[(species, excited)]:
                return "this row quotes the measurement used by the catalog"
            if (
                anchor_table_keys
                and row.get("kind") == "derived" and not row.get("origin")
                and row["quantity"] in {"other:transition_energy", "other:wavenumber_vacuum", "wavelength_vacuum"}
                and frequency_table_key(row) in anchor_table_keys.get((species, excited), ())
            ):
                return "this row converts the frequency used by the catalog"
        else:
            origin = row.get("origin")
            citation = origin or (row.get("source") or {}).get("citation", "")
            if _base_anchor_matches_citation(_anchor_source_text(table[excited]), citation):
                return (
                    "this row quotes the measurement used by the catalog"
                    if origin
                    else "this row is the source of a catalog number"
                )
    if len(endpoints) == 2 and row.get("kind") == "derived":
        st1, st2 = endpoints
        if (
            _anchor_matches_row_paper(species, st1, row, atom, anchor_papers)
            and _anchor_matches_row_paper(species, st2, row, atom, anchor_papers)
        ):
            return "this derived interval is the difference of catalog anchor inputs"
    return None


def catalog_input_mapping(port, datum, atom):
    species, item = port["species"], port["item"]
    category, _, key = item.partition("/")
    cmd = ["atom", "show", species]
    if category == "Ip_cm" or datum.get("role") == "fit threshold":
        path = "Ip_cm" if category == "Ip_cm" else f"quantum_defects.series_meta.{key}.threshold_cm"
        if category == "Ip_cm":
            return mapping("catalog_input", output(cmd, f"{path}.value", f"{path}.uncertainty"),
                           datum["scale"], offset=datum.get("offset", 0))
        return mapping("catalog_input", output(cmd, path), datum["scale"])
    if category == "series":
        return mapping("catalog_input", output(cmd, f"quantum_defects.series.{key}.{datum['order'] // 2}"),
                       datum["scale"])
    if atom["class"] == "divalent":
        return mapping("catalog_input", output(cmd, f"mqdt.low_n_levels_cm.{key}"), datum["scale"])
    return mapping("catalog_input", output(cmd, "Ip_cm.value"), datum["scale"],
                   minus=output(cmd, f"quantum_defects.low_n_anchors.{key}.0"))


def build(database, existing, atoms, cannot_judge, nuclear=None, partial=None, isotope_fits=None,
          mqdt_sources=None, energy_provenance=None):
    generated = []
    # Older mappings used require_sigma to identify generated entries.
    handwritten = [dict(entry.get("catalog_input_original", entry))
                   for entry in existing.get("mappings", [])
                   if not entry.get("generated", entry.get("require_sigma", False))]
    skip = dict(existing.get("skip", {}))
    not_available = dict(existing.get("not_available", {}))
    unreviewed = {row_id: reason for row_id, reason in existing.get("unreviewed", {}).items()
                  if isinstance(reason, dict) and not any(
                      text in reason["reason"] for text in (
                          "needs the isotope-shift model", "absent from the fugu catalog",
                      )
                  )}
    nuclear = nuclear or {}
    partial = partial or {}
    hyperfine_ids = {row["id"] for row in database["rows"] if row["quantity"] in HYPERFINE_QUANTITIES}
    for key in HYPERFINE_QUANTITIES | hyperfine_ids:
        not_available.pop(key, None)
    for key, reason in list(not_available.items()):
        if reason == DIVALENT_PI_NOT_AVAILABLE:
            not_available.pop(key, None)
    if isotope_fits is not None:
        shift_ids = {row["id"] for row in database["rows"] if row["quantity"] == "isotope_shift"}
        for key in shift_ids | {"isotope_shift"}:
            not_available.pop(key, None)
            unreviewed.pop(key, None)
    reviewed_quantities = {row["quantity"] for row in database["rows"] if row["id"] in unreviewed}
    covered = {e["row"] for e in handwritten} | skip.keys() | not_available.keys() | unreviewed.keys()
    pending = defaultdict(list)
    references = {row["id"]: row for row in database["rows"]}
    direct_inputs = {}
    quoted_inputs = set()
    fitted_series = defaultdict(set)
    anchor_papers = defaultdict(set)
    anchor_table_keys = defaultdict(set)
    for port in (energy_provenance or {}).get("ports", []):
        if port["species"] not in atoms:
            continue
        series = port["item"].removeprefix("series/") if port["item"].startswith("series/") else None
        anchor_state = port["item"].removeprefix("anchor/") if port["item"].startswith("anchor/") else None
        if port["item"] != "Ip_cm":
            quoted_inputs.update(port.get("aliases", []))
        for datum in port["data"]:
            if datum["row"] in references:
                direct_inputs.setdefault(datum["row"], (port, datum))
            if series and "order" in datum:
                fitted_series[port["species"], tuple(datum["paper"])].add(series)
            if anchor_state:
                anchor_papers[port["species"], anchor_state].add(tuple(datum["paper"]))
                ref_row = references.get(datum["row"])
                if (ref_row is not None and ref_row["quantity"] == "transition_frequency"
                        and (fkey := frequency_table_key(ref_row)) is not None):
                    anchor_table_keys[port["species"], anchor_state].add(fkey)
    flagged_frequencies = {}
    reference_isotope_rows = set()
    for row in database["rows"]:
        uses_shift_fit = isotope_fits is not None and row["quantity"] == "isotope_shift"
        if (uses_shift_fit or can_judge(row)) and row["id"] not in covered:
            pending[row["quantity"]].append(row)
        if row["quantity"] == "transition_frequency" and source_needs_clarification(row):
            key = frequency_table_key(row)
            if key is not None:
                flagged_frequencies[key] = row["id"]

    def add_mapping(row, entry, partial_reason=None):
        row_id = row["id"]
        judge = row_id not in cannot_judge and partial_reason is None
        result = {"id": row_id, "row": row_id, **entry, "judge": judge, "generated": True}
        if not judge:
            result["why_not_judge"] = partial_reason or "disputed measurement, see known_disagreements.json"
        generated.append(result)

    for quantity, rows in sorted(pending.items()):
        if quantity == "isotope_shift" and isotope_fits is not None:
            training = {row["id"]: row for row in isotope_fits["rows"]}
            groups = defaultdict(list)
            for row in training.values():
                groups[shift_group(row)].append(row["id"])
            omissions = {entry["id"]: (rule, entry["reason"])
                         for rule, entries in isotope_fits["excluded"].items() for entry in entries}
            fit = isotope_fits["fit"]
            info = "Only one isotope pair in the species fit" if fit and fit["information_only"] else None
            species_isotopes = {
                a for item in training.values() for a in (item["iso_a"], item["iso_b"])
            }
            underdetermined_species = bool(fit and fit["information_only"]) or len(species_isotopes) <= 3
            for row in rows:
                row_id = row["id"]
                if row_id in training:
                    selected = training[row_id]
                    ab_initio = (
                        _ab_initio_isotope_shift_mapping(row, selected, atoms, nuclear)
                        if underdetermined_species
                        else None
                    )
                    if ab_initio is not None:
                        add_mapping(row, ab_initio, partial.get(row_id))
                    else:
                        holdout = sorted(groups[shift_group(selected)])
                        add_mapping(row, isotope_shift_mapping(row, selected, holdout), info or partial.get(row_id))
                else:
                    rule, reason = omissions[row_id]
                    (unreviewed if rule == "sign" else not_available)[row_id] = reason
            continue
        if quantity in HYPERFINE_QUANTITIES:
            for row in sorted(rows, key=lambda row: row["id"]):
                row_id = row["id"]
                if ELEMENT.fullmatch(row["species"]):
                    unreviewed[row_id] = "Hyperfine structure requires an explicit isotope"
                    continue
                try:
                    entry = hyperfine_mapping(row, atoms, nuclear)
                except AmbiguousConvention as exc:
                    unreviewed[row_id] = str(exc)
                except Unreviewed as exc:
                    not_available[row_id] = str(exc)
                else:
                    add_mapping(row, entry, partial.get(row_id))
            continue
        supported = [atoms[r["species"]] for r in rows if r["species"] in atoms]
        reason = not_available.get(quantity) or unavailable(quantity, supported)
        if reason and len(supported) == len(rows) and quantity not in reviewed_quantities:
            not_available[quantity] = reason
            continue
        # A quantity-wide entry would overlap the explicit isotope reasons.
        # Preserve both reasons per row when a quantity spans supported and
        # unsupported isotopes.
        not_available.pop(quantity, None)
        for row in sorted(rows, key=lambda r: r["id"]):
            try:
                reference_isotope = False
                try:
                    isotope = resolve_isotope(row, atoms, nuclear)
                    reference_isotope = isotope != row["species"]
                except Unreviewed as exc:
                    if not row.get("source") or not (
                        str(exc) == "needs the isotope-shift model"
                        or "absent from the fugu catalog" in str(exc)
                    ):
                        raise
                    if reason:
                        raise Unreviewed(reason) from None
                    isotope = row["species"]
                    if ELEMENT.fullmatch(isotope):
                        isotope = isotope_named_by_source(row, nuclear)
                if reason:
                    raise Unreviewed(reason)
                if source_needs_clarification(row):
                    raise Unreviewed("The reference note asks which source value is correct before judging")
                if quantity in ("other:transition_energy", "other:wavenumber_vacuum"):
                    frequency = flagged_frequencies.get(frequency_table_key(row))
                    if frequency:
                        raise Unreviewed(f"The conversion uses flagged frequency {frequency}; which source value is correct?")
                resolved_row = {**row, "species": isotope}
                info = None
                if isotope not in atoms:
                    entry, info = derived_isotope_transition(
                        resolved_row, atoms, nuclear, isotope_fits, references,
                    )
                else:
                    atom = atoms[isotope]
                    rule = RULES[atom["class"]].get(quantity)
                    if rule is None:
                        raise Unreviewed(PENDING.get(quantity, f"Need to identify the fugu output and verify its {quantity} convention"))
                    entry = rule(resolved_row, atom)
                if isotope != row["species"]:
                    reference_isotope_rows.add(row["id"])
                    basis = "highest catalog natural abundance" if reference_isotope else "identified by source"
                    entry["basis"] += f", reference isotope {isotope} ({basis})"
            except NotAvailable as exc:
                not_available[row["id"]] = str(exc)
            except Unreviewed as exc:
                unreviewed[row["id"]] = str(exc)
            else:
                add_mapping(row, entry, info)

    # Identify base-anchor echoes and derived two-anchor intervals before `batch_levels` rewrites `level` to `series`.
    anchor_reasons = {}
    for entry in (*handwritten, *generated):
        row = references.get(entry["row"])
        if row is not None:
            reason = catalog_anchor_input_reason(entry, row, atoms, anchor_papers, anchor_table_keys)
            if reason is not None:
                anchor_reasons[entry["row"]] = reason
    batch_levels([e for e in generated if e['row'] not in reference_isotope_rows], atoms)
    entries = handwritten + sorted(generated, key=lambda e: e["id"])
    reasons = {}
    if direct_inputs or quoted_inputs or fitted_series or mqdt_sources:
        mapped = {entry["row"] for entry in entries}
        for row_id, row in references.items():
            atom = atoms.get(row["species"])
            series = fitted_series.get((row["species"], source_paper(row)))
            if row_id in direct_inputs:
                reasons[row_id] = "this row is the source of a catalog number"
                if row_id not in mapped:
                    port, datum = direct_inputs[row_id]
                    entry = catalog_input_mapping(port, datum, atoms[port["species"]])
                    entries.append({"id": row_id, "row": row_id, "generated": True, **entry})
                    skip.pop(row_id, None)
                    unreviewed.pop(row_id, None)
                    not_available.pop(row_id, None)
            elif row_id in quoted_inputs:
                reasons[row_id] = "this row quotes the measurement used by the catalog"
            elif series and atom and fitted_series_input(row, atom, series):
                reasons[row_id] = "the catalog's series parameters were fitted to this paper's levels"
            elif mqdt_sources and mqdt_fit_input(row, mqdt_sources):
                reasons[row_id] = "the model's parameters come from this paper"
    # Exclude quoted rows whose wrapper paper or origin matches fitted catalog series.
    for row_id, row in references.items():
        origin = row.get("origin")
        if not origin or row["quantity"] not in {"level_energy", "transition_frequency"}:
            continue
        atom = atoms.get(row["species"])
        if not atom or atom.get("class") == "divalent":
            continue
        identifier = (row.get("source") or {}).get("identifier")
        wrapper_paper = ("identifier", re.sub(r"v\d+$", "", identifier)) if identifier else None
        wrapper_series = fitted_series.get((row["species"], wrapper_paper)) if wrapper_paper else None
        used_in_fit = bool(re.search(r"\bused in their (?:global )?fit\b", row.get("note") or "", re.I))
        if used_in_fit and wrapper_series and fitted_series_input(row, atom, wrapper_series):
            reasons.setdefault(
                row_id,
                "the catalog's series parameters were fitted to this paper's levels",
            )
            continue
        series_meta = (atom.get("quantum_defects") or {}).get("series_meta") or {}
        matched_series = {
            s
            for s, meta in series_meta.items()
            if _base_anchor_matches_citation(meta.get("citation", ""), origin)
        }
        if matched_series and fitted_series_input(row, atom, matched_series):
            reasons.setdefault(
                row_id,
                "the catalog's series parameters were fitted to this paper's levels",
            )
    for entry in entries:
        reason = reasons.get(entry["row"]) or anchor_reasons.get(entry["row"])
        if reason:
            if not entry.get("generated", entry.get("require_sigma", False)):
                # Recover the handwritten mapping when its catalog port is reverted.
                entry["catalog_input_original"] = dict(entry)
            entry["class"] = "catalog_input"
            entry.update(basis=reason, judge=False, why_not_judge=reason)
    # Hold out same-paper isotope-shift rows on catalog-isotope transition mappings.
    iso_fit = (isotope_fits or {}).get("fit")
    iso_rows = (isotope_fits or {}).get("rows") or []
    fit_ref = iso_fit.get("reference") if iso_fit else None
    if fit_ref is not None and iso_rows:
        excluded_flags = {
            "--isotope-shift-only",
            "--cc-isotope-shift",
            "--df-isotope-shift",
            "--field-shift-only",
            "--normal-mass-shift-only",
            "--bound-qed",
            "--holdout",
        }
        for entry in entries:
            cmd = entry.get("cmd") or []
            if len(cmd) < 4 or cmd[0] != "transition" or any(fl in cmd for fl in excluded_flags):
                continue
            sp = cmd[1]
            if sp not in atoms:
                continue
            nuc = nuclear.get(sp.removesuffix("+"))
            row = references.get(entry["row"])
            if not nuc or row is None or row["quantity"] != "transition_frequency":
                continue
            mass = nuc["A"]
            e1, e2 = cmd[2].partition("_F")[0], cmd[3].partition("_F")[0]
            if mass == fit_ref or e1 == e2:
                continue
            row_paper = source_paper(row)
            shared_ids = sorted({
                item["id"]
                for item in iso_rows
                if item["id"] in references
                and {e1, e2} == {item["lower"], item["upper"]}
                and mass in (item["iso_a"], item["iso_b"])
                and row_paper == source_paper(references[item["id"]])
            })
            if shared_ids:
                entry["cmd"] = [*cmd, "--holdout", ",".join(shared_ids)]
    return {
        **existing,
        "schema_version": 1, "element": database["element"],
        "ground_truth": f"{database['element']}.json",
        "not_available": dict(sorted(not_available.items())),
        "skip": skip, "unreviewed": dict(sorted(unreviewed.items())),
        "mappings": entries,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("element", help="Element file stem, for example Rb or Sr+")
    element = parser.parse_args().element
    if not ELEMENT.fullmatch(element):
        parser.error(f"invalid element file stem: {element!r}")
    directory = ROOT / "benchmarks" / "ground_truth"
    database = json.loads((directory / f"{element}.json").read_text(encoding="utf-8"))
    if database["element"] != element:
        parser.error("database element differs from its filename")
    path = directory / f"{element}.fugu.json"
    existing = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    known = json.loads((directory / "known_disagreements.json").read_text(encoding="utf-8"))
    catalog = json.loads((ROOT / "atoms" / "index.json").read_text(encoding="utf-8"))["species"]
    species_in_database = {row["species"] for row in database["rows"]}
    atoms = {}
    for atom in catalog:
        species = atom["species"]
        if species in species_in_database or species.lstrip("0123456789") == element:
            details = json.loads((ROOT / "atoms" / f"{species}.json").read_text(encoding="utf-8"))
            atoms[species] = {**details, **atom, "Ip_cm": details["Ip_cm"]}
    nuclear = {r["isotope"]: r for r in json.loads((ROOT / "atoms/nuclear.json").read_text(encoding="utf-8"))}
    partial = json.loads((directory / "partial_uncertainty.json").read_text(encoding="utf-8"))
    fits_path = ROOT / "atoms" / "isotope_shifts" / f"{element}.json"
    isotope_fits = json.loads(fits_path.read_text(encoding="utf-8")) if fits_path.exists() else None
    mqdt_sources_path = ROOT / "atoms" / "refs" / "hyperfine_mqdt_fit_sources.json"
    mqdt_sources = json.loads(mqdt_sources_path.read_text(encoding="utf-8")) if mqdt_sources_path.exists() else None
    energy_path = ROOT / "atoms" / "sources" / "energy_provenance.json"
    energy = json.loads(energy_path.read_text(encoding="utf-8")) if energy_path.exists() else None
    result = build(database, existing, atoms, known["cannot_judge"], nuclear, partial,
                   isotope_fits, mqdt_sources, energy)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
