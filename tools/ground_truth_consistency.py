#!/usr/bin/env python3
"""Compare frozen measurements and check Ritz closure without running fugu."""
from __future__ import annotations

import argparse
from collections import defaultdict, deque
from dataclasses import dataclass
from decimal import Decimal
from itertools import combinations
import json
import math
import re

if __package__:
    from . import ground_truth_map as parsing
else:
    import ground_truth_map as parsing


DIRECTORY = parsing.ROOT / "benchmarks" / "ground_truth"
THRESHOLD = 5
NON_DISPUTES = {"sign convention", "not independent", "check artifact"}
SETTLED_REASON = "\n\nSettled "
# Reasons for capabilities that are now implemented in fugu; reject if they reappear
# in *.fugu.json `not_available` or `unreviewed` blocks.
OBSOLETE_NOT_AVAILABLE_PHRASES = (
    "electric-quadrupole operator for b is unavailable",
    "magnetic-dipole calculation requires one valence electron",
    "hyperfine intervals with j above 1/2 require the quadrupole operator",
    "f-resolved energy requires the unavailable electric-quadrupole constant b",
    "no level model for hyperfine intervals",
)
# Monotonic upper bound on total unreviewed rows across benchmarks/ground_truth/*.fugu.json.
# Lower this cap whenever more rows are mapped; never raise it to mask regressions.
UNREVIEWED_ROW_CAP = 1685
DIVALENT = {"Ba", "Ca", "Mg", "Sr", "Yb"}
GROUND_N = {"H": 1, "Li": 2, "Na": 3, "K": 4, "Rb": 5, "Cs": 6, "Fr": 7,
            "Mg": 3, "Ca": 4, "Sr": 5, "Ba": 6, "Yb": 6}
ODD_PROTON = {"H", "Li", "Na", "K", "Rb", "Cs", "Fr"}
ISOTOPE = re.compile(r"(\d+)([A-Z][a-z]?)(\+?)")
STATE = re.compile(
    r"(.+?)(?:\s*\(?\s*F'*\s*=\s*(\d+(?:/2)?)(?:\s*,?\s*m_?F\s*=\s*([+-]?\d+(?:/2)?))?\)?)",
    re.I,
)
CENTROID = re.compile(
    r"cent(?:ers?|res?)[ -]of[ -](?:gravity|mass)|line centroid|hyperfine centroid|"
    r"hyperfine[- ](?:free|averaged)|c\.o\.g\.", re.I,
)
HALF_INTERVAL = re.compile(r"half (?:the|of the) (?:frequency|.*level interval)|each of the two photons", re.I)
LISTED_DIRECTION = re.compile(r"states listed \[i, f\]|final state lies below|final state lower", re.I)
FREQUENCY = {**parsing.FREQUENCY_HZ, "cm-1": parsing.HZ_PER_WAVENUMBER,
             "mHz": Decimal("0.001"), "MHz (h x MHz)": parsing.HZ_PER_MHZ,
             "eV": Decimal(str(parsing.ELEMENTARY_CHARGE_C)) / Decimal(str(parsing.PLANCK_J_S))}
TIME = {unit: Decimal(1) / (Decimal(str(factor)) * parsing.US_PER_S)
        for unit, factor in parsing.TIME_FROM_US.items()}
TIME["ms"] = Decimal("0.001")
DIMENSIONLESS = {"": 1, None: 1, "dimensionless": 1}
LENGTH = {"nm": 1, "um": 1000, "µm": 1000, "Å": Decimal("0.1")}
C_NM_HZ = Decimal(parsing.SPEED_OF_LIGHT_M_S * parsing.NM_PER_M)
POLARIZABILITY = {unit: Decimal(1) / Decimal(str(scale)) for unit, scale in parsing.POL_FROM_AU.items()}
POLARIZABILITY.update({
    "au": 1, "a.u. (e^2 a0^2/Eh)": 1,
    "Hz/(V/cm)^2": POLARIZABILITY["h Hz/(V/cm)^2"],
    "kHz/(kV/cm)^2": POLARIZABILITY["kHz (kV/cm)^-2"],
    "kHz (cm/kV)^2": POLARIZABILITY["kHz (kV/cm)^-2"],
    "J m^2/V^2": Decimal(1) / Decimal(str(parsing.POLARIZABILITY_AU_SI)),
})
STARK = {unit: Decimal(parsing.HZ_PER_MHZ) / Decimal(str(scale))
         for unit, scale in parsing.STARK_FROM_MHZ.items()}

WAVELENGTH_QUANTITIES = {"wavelength", "wavelength_vacuum", "wavelength_air"}
INTERVAL_QUANTITIES = {"transition_frequency"} | WAVELENGTH_QUANTITIES
RITZ_QUANTITIES = {"level_energy", "ionization_energy"} | INTERVAL_QUANTITIES
SIMPLE_UNITS = {
    "other:hyperfine_constant_C": FREQUENCY, "hyperfine_splitting": FREQUENCY,
    "other:fine_structure_interval": FREQUENCY, "other:fine_structure_splitting": FREQUENCY,
    "other:level_separation": FREQUENCY, "other:transition_energy": {"eV": 1},
    "other:wavenumber_vacuum": {"cm^-1": 1, "cm-1": 1},
    "reduced_e1": {"a.u.": 1, "e a0": 1, "a0": 1}, "reduced_e2": {"e a0^2": 1},
    "linewidth": FREQUENCY, "oscillator_strength": DIMENSIONLESS,
    "branching_ratio": {**DIMENSIONLESS, "%": Decimal("0.01")},
}
FINE_INTERVALS = {"other:fine_structure_interval", "other:fine_structure_splitting"}


class Uncertain(Exception):
    """The frozen row does not establish one of the required labels."""


class UncertainState(Uncertain):
    """The isotope, state, or reference endpoint is unresolved."""


def compact(text):
    return " ".join((text or "").lower().replace("−", "-").split())


def isotope(row):
    match = ISOTOPE.fullmatch(row["species"])
    if not match:
        raise UncertainState("isotope unspecified or composite")
    mass, symbol, charge = match.groups()
    family = "ion" if charge else "divalent" if symbol in DIVALENT else "alkali"
    spinful = symbol in ODD_PROTON or int(mass) % 2 != 0
    return symbol, family, spinful


def ground(symbol, family):
    if family == "ion":
        return parsing.ION_GROUND.get(symbol, "")
    n = GROUND_N.get(symbol)
    if not n:
        return ""
    return f"{n}s2 1S0" if family == "divalent" else f"{n}S1/2"


def term(label, row, family):
    """Use the map grammar, retaining the divalent configuration in the key."""
    label = re.sub(r" \((?:hyperfine )?cent(?:er|re) of (?:gravity|mass)\)$", "", label, flags=re.I)
    label = label.strip()
    if family == "divalent":
        label = re.sub(r"^\(([^()]+)\) ", r"\1 ", label)
        match = re.fullmatch(r"\|nu_Fc=(\d+(?:/2)?)=(\d+\.\d+), [Ll]=([0-7]), F=(\d+(?:/2)?)>", label)
        if match:
            threshold, nu, orbital, f = match.groups()
            return f"|nu_Fc={threshold}={Decimal(nu).normalize()}, L={orbital}, F={f}>"
        match = re.fullmatch(r"(\d+[spdfghik](?:\d+[spdfghik]|2))\s+([13])([SPDFGHIK])(?:[o°])?(\d+)(?:[o°])?", label, re.I)
        if match:
            configuration, multiplicity, orbital, j = match.groups()
            spin = (int(multiplicity) - 1) // 2
            orbital = orbital.upper()
            l = parsing.ORBITALS.index(orbital)
            if abs(l - spin) <= int(j) <= l + spin:
                return f"{configuration.lower()} {multiplicity}{orbital}{j}"
        match = re.fullmatch(r"(4f13\s+5d6s2)\s+\(J\s*=\s*2\)", label, re.I)
        if match:
            return "4f13 5d6s2 J=2"
    else:
        label = label.replace("°", "")
        if row["species"].endswith("Be+"):
            label = re.sub(r"^1s2 ", "", label)
        if family == "ion":
            short = re.fullmatch(r"2?([SPDFGHIK])(\d+/2)", label)
            if short:
                source = row["source"]["identifier"]
                n = parsing.ION_TERM_N.get((row["species"], source), {}).get(short[1])
                if n is None:
                    raise UncertainState(f"principal quantum number missing in {label!r}")
                label = f"{n}{short[1]}{short[2]}"
        # Tables sometimes print a space between n and the complete doublet term.
        label = re.sub(r"^(\d+)\s+2([SPDFGHIK])", r"\1^2\2", label)
        try:
            return parsing.exact_state(label, family)
        except parsing.Unreviewed:
            pass
    raise UncertainState(f"unresolved state label {label!r}")


def state(label, row, family):
    """Return a canonical term and any explicitly resolved F or m projection."""
    label = label.replace("′", "'").replace("″", "''").replace("−", "-")
    match = re.fullmatch(r"(.+?)\s*\|F\s*=\s*(\d+(?:/2)?)(?:,\s*m_F?\s*=\s*([+-]?\d+(?:/2)?))?>", label, re.I)
    if match:
        label = f"{match[1]} F={match[2]}" + (f" mF={match[3]}" if match[3] else "")
    # A local qualifier can refer to an unresolved multiplet or an external zero.
    match = STATE.fullmatch(label)
    if match and not label.startswith("|nu_"):
        base, f, mf = match.groups()
        return term(base.strip(), row, family) + f" F={f}" + (f" mF={mf}" if mf else "")
    match = re.fullmatch(r"(.+?)\s*(?:\(m\s*=\s*([+-]?\d+(?:/2)?)\)|m_?J\s*=\s*([+-]?\d+(?:/2)?))", label)
    if match:
        base, m, mj = match.groups()
        return term(base, row, family) + f" {'mJ' if mj else 'm'}={mj or m}"
    return term(label, row, family)


def has_j_zero(label):
    return bool(re.search(r" [13][SPDFGHIK]0(?: |$)", label))


def is_resolved(label):
    return any(mark in label for mark in (" F=", " m=", " mJ=", " mF="))


def centroid_states(row, states, spinful, *, ritz):
    """Verify which hyperfine lines are represented and strip the trivial F of J=0."""
    meta = parsing.metadata(row)
    normalize = []
    for label in states:
        if label == "@ionization limit":
            normalize.append(label)
            continue
        if ritz and is_resolved(label):
            raise UncertainState("resolved hyperfine or magnetic component")
        if has_j_zero(label) and re.search(r" F=\d+(?:/2)?$", label):
            label = label.partition(" F=")[0]
        normalize.append(label)
    if not spinful or all(has_j_zero(s) or s == "@ionization limit" for s in normalize):
        return tuple(normalize)
    # A source can establish a centroid for the whole interval. A qualifier
    # on only one endpoint is insufficient to identify the other endpoint.
    known_centroid = (
        CENTROID.search(meta) or parsing.hydrogen_codata_centroid(row)
        or row["species"] == "23Na" and "energy above 3s 2s1/2" in meta
        or row["species"].endswith("Be+") and "fine-structure splitting nu(d2) - nu(d1)" in meta
    )
    for original, canonical in zip(states, normalize):
        if canonical == "@ionization limit" or has_j_zero(canonical) or is_resolved(original):
            continue
        if not known_centroid or re.search(r"cent(?:er|re) of gravity presumably|hyperfine reference level not explicit", meta):
            raise UncertainState("hyperfine centroid or component unspecified")
    if row["quantity"] == "ionization_energy" and ritz and spinful:
        if not CENTROID.search(meta + " ".join(row["states"])):
            raise UncertainState("hyperfine reference of ionization threshold unspecified")
    return tuple(normalize)


def read_state_pair(row, family, spinful, *, ritz=False):
    symbol = isotope(row)[0]
    q = row["quantity"]
    labels = row["states"]
    meta = parsing.metadata(row)
    origin = ground(symbol, family)
    if q == "level_energy":
        if len(labels) != 1:
            raise UncertainState("level energy needs one state and a specified zero")
        level = state(labels[0], row, family)
        map_zero = parsing.ground_level_zero(row, {"class": family, "nuclear_spin_I": spinful})
        if map_zero == origin or re.search(
            r"(?:above|relative to|referenced to|measured from|difference).*?(?:ground|\d+s2 1s0)"
            r"|ground.state (?:as|is) (?:the |)zero", meta,
        ):
            endpoints = (origin, level)
        elif all(word in meta for word in ("positive", "binding energy", "ionization limit")):
            endpoints = (level, "@ionization limit")
        else:
            raise UncertainState("energy zero unspecified")
        if re.search(r"relative to .*?\(f=|ground state f=", meta):
            raise UncertainState("energy zero is a resolved hyperfine component")
    elif q == "ionization_energy":
        if len(labels) == 1:
            ionic_ground = parsing.ION_GROUND.get(symbol) or ground(symbol, "alkali")
            ionic_term = re.fullmatch(r"(.+?) limit \(([A-Z][a-z]?\+) ground state\)", labels[0])
            if ionic_term and ionic_term[2] == symbol + "+" and term(ionic_term[1], row, "ion") == ionic_ground:
                endpoints = (origin, "@ionization limit")
            else:
                initial = state(labels[0], row, family)
                if initial != origin and not is_resolved(initial):
                    raise UncertainState("ionization threshold or initial state unspecified")
                endpoints = (initial, "@ionization limit")
        elif len(labels) == 2:
            initial = state(labels[0], row, family)
            target = labels[1]
            ionic_label = re.fullmatch(rf"{symbol}\+ (.+)", target)
            if family == "ion" and target == f"{symbol}2+ limit":
                endpoints = (initial, "@ionization limit")
            elif ionic_label and term(ionic_label[1], row, "ion") == parsing.ION_GROUND.get(symbol):
                endpoints = (initial, "@ionization limit")
            elif target == f"{symbol} II 1S0" and symbol == "Fr":
                endpoints = (initial, "@ionization limit")
            else:
                raise UncertainState("ionic threshold unspecified")
        else:
            raise UncertainState("ionization threshold or initial state unspecified")
    else:
        if len(labels) != 2:
            raise UncertainState("transition needs two identified endpoints")
        if re.search(r"initial state printed as.*caption|j = l\+1/2 assumed|fine structure beyond f not resolved", meta):
            raise UncertainState("source leaves a transition endpoint unresolved")
        endpoints = tuple(state(label, row, family) for label in labels)
    if not all(endpoints) or endpoints[0] == endpoints[1]:
        raise UncertainState("transition has a missing or repeated endpoint")
    return centroid_states(row, endpoints, spinful, ritz=ritz)


def converted(row, scales, unit=None):
    """Apply the printed power of ten to both digits and sigma."""
    unit = row["unit"] if unit is None else unit
    factor = Decimal(1)
    power = re.fullmatch(r"(?:x|×)?\s*10\^\(?([+-]?\d+)\)?(?:\s+(.*))?", unit or "")
    if power and unit not in scales:
        factor = Decimal(10) ** int(power[1])
        unit = power[2]
    try:
        factor *= Decimal(str(parsing.checked_scale(unit, scales)))
    except parsing.Unreviewed as exc:
        raise Uncertain(f"unverified unit {row['unit']!r}") from exc
    return Decimal(str(row["value"])) * factor, Decimal(str(row["sigma"])) * factor


def ordinary_frequency(row):
    unit = row["unit"]
    if unit == "2π THz" and "frequency omega/2π" in parsing.metadata(row):
        return converted(row, FREQUENCY, "THz")
    if unit in {"h MHz", "h·MHz"}:
        return converted(row, FREQUENCY, "MHz")
    return converted(row, FREQUENCY)


def as_interval(row):
    q, unit = row["quantity"], row["unit"]
    if q == "wavelength_air":
        raise Uncertain("air wavelength needs an exact conversion to vacuum")
    if q in WAVELENGTH_QUANTITIES or unit in LENGTH:
        if q != "wavelength_vacuum" and not re.search(r"\bvacuum\b", parsing.metadata(row)):
            raise Uncertain("wavelength medium unspecified")
        value, sigma = converted(row, LENGTH)
        if value <= 0:
            raise Uncertain("wavelength needs a positive value")
        return C_NM_HZ / value, C_NM_HZ * sigma / value**2
    return ordinary_frequency(row)


def conditions_key(row):
    """Keep conditions unless the text establishes a common unperturbed limit."""
    conditions = compact(row.get("conditions"))
    meta = parsing.metadata(row)
    if "isotope not stated" in meta or "original is isotope-resolved is not stated" in meta:
        raise UncertainState("source does not specify the isotope")
    if re.search(r"temperature (?:unknown|not stated)|field (?:unknown|not stated|not controlled)|"
                 r"wavelength (?:unknown|not stated)|no electric-field control", conditions):
        raise Uncertain("measurement conditions unspecified")
    if row["quantity"] in RITZ_QUANTITIES | FINE_INTERVALS | {"isotope_shift"}:
        # These describe the frequency after the stated correction or the
        # reported centroid rather than an apparatus setting to match.
        if re.search(r"\b(?:unperturbed|field.free|zero[- ]field value)\b|corrected for (?:all |systematic|zeeman and trap)", conditions) and not re.search(
            r"at (?:an? |the )?(?:applied|finite|nonzero) field|\bb\s*=", conditions,
        ):
            return ""
        conditions = re.sub(
            r"(?:rest-frame )?(?:hyperfine )?(?:cent(?:er|re) of (?:gravity|mass)|hyperfine-free)"
            r"(?: \(hyperfine-free for odd isotopes\))?", "", conditions,
        )
        if re.fullmatch(r"(?:cryogenic |5\.8 k )?atomic beam|cold atoms|atoms in a mot", conditions.strip()):
            return ""
    if row["quantity"] == "lifetime":
        if "natural lifetime" in meta or "zero-temperature" in meta:
            return "natural lifetime"
        if re.search(r"\b(?:blackbody|bbr|room.temperature|cryogenic|thermal radiation)\b", meta) and not conditions:
            raise Uncertain("effective lifetime needs a stated temperature")
    # Normalize simple stated settings. Other condition text must match as written.
    settings = {
        "t": {"k": Decimal(1), "mk": Decimal("0.001"), "uk": Decimal("0.000001")},
        "wavelength": {"nm": Decimal(1), "um": Decimal(1000)},
        "b": {"t": Decimal(1), "mt": Decimal("0.001"), "ut": Decimal("0.000001"),
              "g": Decimal("0.0001"), "mg": Decimal("0.0000001")},
        "e": {"v/m": Decimal(1), "v/cm": Decimal(100), "mv/cm": Decimal("0.1")},
    }
    match = re.fullmatch(r"(temperature|t|wavelength|[be])\s*=?\s*([+-]?\d+(?:\.\d+)?)\s*([a-z/]+)",
                         conditions.replace("µ", "u").replace("μ", "u"))
    if match:
        key = "t" if match[1] == "temperature" else match[1]
        scale = settings[key].get(match[3])
        if scale is not None:
            return f"{key}={(Decimal(match[2]) * scale).normalize():f}"
    return conditions.strip(" ;,")


hyperfine_label = parsing.hyperfine_label


def hyperfine_component(row):
    try:
        return parsing.hyperfine_component(row)
    except parsing.Unreviewed as exc:
        raise Uncertain(str(exc)) from exc


def g_component(row, states, family):
    text = compact(row.get("convention"))
    if is_nuclear_g(text):
        if "bohr magneton" not in text and "mu_b" not in text:
            raise Uncertain("nuclear g factor magneton unspecified")
        return "gI in Bohr magnetons", ("nucleus",)
    if re.search(r"\bg_?f\b|\bm = m_f\b", text):
        if len(states) == 1 and " F=" in states[0]:
            return "gF", states
    if len(states) == 1 and not is_resolved(states[0]):
        if (re.search(r"\bg_?j\b|lande g factor", text)
                or family == "ion" and re.search(r"\bg[spd]\d{2}\b", row["source"]["locator"], re.I)):
            return "gJ", states
    raise Uncertain("g factor does not identify a single gJ, gF or gI")


def is_nuclear_g(text):
    return bool(re.match(r"g_?i\b", text) or re.search(r"\bnuclear g(?:-factor)? g_?i\b", text))


def polar_component(row, states):
    text = compact(row.get("convention"))
    if row["quantity"] == "stark_polarizability":
        if any(x in text for x in ("prefactor convention", "printed value is alpha0/")):
            raise Uncertain("Stark coefficient normalization differs or is unspecified")
        if "delta nu / e^2" in text or "slope" in text:
            return "shift slope", text
        if not re.search(r"static|alpha0 f\^2|alpha e\^2|k\(s1/2\) = -alpha0", text):
            raise Uncertain("Stark coefficient normalization unspecified")
        if "given |m_" in text:
            return "static", "sublevel"
        if "tensor polarizability" in text:
            return "static", "tensor"
        if "scalar" in text or all(has_j_zero(s) or s.endswith(("S1/2", " F=1/2>")) for s in states):
            return "static", "scalar"
        raise Uncertain("Stark scalar, tensor or projection unspecified")
    if "static" in text:
        regime = "static"
    elif "dynamic" in text:
        wavelengths = set(re.findall(r"(\d+(?:\.\d+)?)\s*nm\b", text + " " + compact(row.get("conditions"))))
        if len(wavelengths) != 1:
            raise Uncertain("dynamic polarizability needs one stated wavelength")
        regime = ("dynamic", Decimal(wavelengths.pop()))
    else:
        raise Uncertain("polarizability frequency or static limit unspecified")
    scalar, tensor = "scalar" in text, "tensor" in text or row["quantity"] == "other:tensor_polarizability"
    if scalar != tensor:
        return regime, "scalar" if scalar else "tensor"
    if all(has_j_zero(s) for s in states):
        return regime, "scalar"
    raise Uncertain("scalar or tensor polarizability unspecified")


def isotope_reference(row, mass):
    convention = compact(row.get("convention"))
    match = re.search(r"(?:nu|f)\s*[_({]?\s*(a|isotope|\d+)(?:[a-z+]*[)}])?\s*-\s*(?:nu|f)\s*[_({]?\s*(a|isotope|\d+)", convention)
    if match and "not written" not in convention:
        endpoints = {mass if token in ("a", "isotope") else token for token in match.groups()}
        if len(endpoints) == 2 and mass in endpoints:
            return (endpoints - {mass}).pop()
    raise Uncertain("isotope-shift reference or convention unspecified")


def magnitude_convention(row):
    text = compact(row.get("convention"))
    if "sign as printed" in text:
        raise Uncertain("matrix-element phase convention unspecified")
    if re.search(r"steck normali[sz]ation", text):
        return "Steck normalization"
    if any(token in text for token in ("(2j+1)", "(2j'+1) normali", "safronova convention",
           "wigner-3j convention", "a = 2.0261e18", "absolute value of reduced matrix element",
           "|<lj||r||l'j'>|", "1.11995e18 |s^e2|^2")):
        return "Wigner–Eckart"
    raise Uncertain("reduced matrix element normalization unspecified")


def comparison(row):
    if row["quantity"] == "quantum_defect":
        raise Uncertain("quantum-defect fit coefficients are not comparable as measurements")
    _, family, spinful = isotope(row)
    q, text = row["quantity"], compact(row.get("convention"))
    conditions = conditions_key(row)
    component = ""
    if q in RITZ_QUANTITIES | FINE_INTERVALS | {"other:transition_energy", "other:wavenumber_vacuum", "isotope_shift", "other:level_separation"}:
        states = read_state_pair(row, family, spinful)
        listed_states = states
        if q in INTERVAL_QUANTITIES | FINE_INTERVALS | {"other:transition_energy", "other:wavenumber_vacuum", "isotope_shift"}:
            states = tuple(sorted(states))
        if q == "isotope_shift":
            component = isotope_reference(row, ISOTOPE.fullmatch(row["species"])[1])
        elif q in INTERVAL_QUANTITIES:
            if "offset" in (row["unit"] or "").lower() or HALF_INTERVAL.search(parsing.metadata(row)):
                raise Uncertain("external reference offset or partial photon frequency")
            if q == "wavelength_air" and not conditions:
                raise Uncertain("air wavelength needs specified medium conditions")
            value, sigma = as_interval(row) if q == "transition_frequency" else converted(row, LENGTH)
            if q == "transition_frequency" and LISTED_DIRECTION.search(parsing.metadata(row)):
                component = "signed final-minus-initial"
                if states != listed_states:
                    value = -value
            return (row["species"], q, states, component, conditions), value, sigma
        if q in {"level_energy", "ionization_energy"}:
            value, sigma = ordinary_frequency(row)
            return (row["species"], q, states, component, conditions), value, sigma
        scales = SIMPLE_UNITS.get(q, FREQUENCY)
    else:
        labels = row["states"]
        nuclear = q == "g_factor" and is_nuclear_g(text)
        if q in ("hyperfine_constant", "other:hyperfine_constant_C") and (label := hyperfine_label(row)):
            labels = [label[1]]
        states = () if nuclear else tuple(state(label, row, family) for label in labels)
        if not states and not nuclear:
            raise UncertainState("no identified state")
        if q in ("hyperfine_constant", "other:hyperfine_constant_C") and len(states) == 1:
            component, scales = hyperfine_component(row), FREQUENCY
        elif q == "g_factor":
            component, states = g_component(row, states, family)
            scales = DIMENSIONLESS
        elif q in ("polarizability", "stark_polarizability", "other:tensor_polarizability"):
            component = polar_component(row, states)
            scales = STARK if q == "stark_polarizability" else POLARIZABILITY
        elif q == "lifetime" and len(states) == 1:
            if not conditions and re.match(r"(?:\d+s)?(?:1[5-9]|[2-9]\d|\d{3,})[spdfghik_]", states[0], re.I):
                raise Uncertain("Rydberg lifetime needs a stated blackbody environment")
            scales = TIME
        elif q == "decay_rate":
            if len(states) == 1 and re.search(r"\btotal\b|gamma = 1/tau", text):
                component = "total"
            elif len(states) == 2 and re.search(r"einstein a|transition probability|\ba_ki\b|a_\{e->g_i\}", text):
                component = "partial"
                states = tuple(sorted(states))
            else:
                raise Uncertain("total spontaneous rate or partial Einstein A unspecified")
            scales = {"s^-1": 1}
        elif q in ("reduced_e1", "reduced_e2") and len(states) == 2:
            component = magnitude_convention(row)
            states = tuple(sorted(states))
            scales = SIMPLE_UNITS[q]
        elif q == "branching_ratio" and len(states) == 2:
            if not re.search(r"fraction|probability|normalized to unity", text):
                raise Uncertain("branching fraction or ratio of branches unspecified")
            if re.search(r"\([^()]+/|/\(1-|\)/sum|/a_", text) and "fraction" not in text.split(",")[0]:
                raise Uncertain("ratio of branches, with denominator unspecified in the states")
            component = "fraction"
            states = tuple(sorted(states))
            scales = SIMPLE_UNITS[q]
        elif q == "hyperfine_splitting" and len(states) in (1, 2):
            fs = re.findall(r"\bf\s*=\s*(\d+(?:/2)?)", text + " " + " ".join(states).lower())
            if len(states) == 1 and len(set(fs)) < 2 and not states[0].endswith("1/2"):
                raise Uncertain("hyperfine splitting needs two resolved F endpoints")
            component = tuple(sorted(set(fs))) if not states[0].endswith("1/2") else "J=1/2 doublet"
            scales = FREQUENCY
        elif q in ("magic_wavelength", "tuneout_wavelength"):
            if not text:
                raise Uncertain("wavelength crossing, optical convention or medium conditions unspecified")
            component, scales = text, LENGTH
        elif q in ("linewidth", "oscillator_strength") and text:
            component, scales = text, SIMPLE_UNITS[q]
        else:
            raise Uncertain(f"no verified labels for {q}")
    value, sigma = converted(row, scales)
    return (row["species"], q, states, component, conditions), value, sigma


@dataclass(frozen=True)
class Edge:
    row: dict
    start: str
    end: str
    value: Decimal
    uncertainty: Decimal

    @property
    def sigma(self):
        return float(self.uncertainty)


class Unoriented(UncertainState):
    """An absolute interval needs an independent level ordering."""

    def __init__(self, start, end):
        super().__init__("signed order of the two levels unspecified")
        self.start, self.end = start, end


def applied_field(conditions):
    settings = re.findall(r"\b(?:b|e)\s*(?:=|~|≈|about)\s*([+-]?\d+(?:\.\d+)?)", conditions)
    if any(Decimal(setting) for setting in settings):
        return True
    return bool(re.search(r"\b(?:static bias field|applied (?:magnetic|electric) field|stark shift at)\b", conditions))


def known_excitation_order(row, start, end):
    # The 88Sr Reference Data Tables 8–10 give absorption from 3P_J to 3S1.
    # Table 10's stored note gives the excitation direction and compares all three routes.
    source = row["source"]
    return (
        row["species"] == "88Sr" and source["identifier"] == "arXiv:2507.10487v2"
        and re.match(r"Table (?:8|9|10),", source["locator"])
        and re.fullmatch(r"5s5p 3P[012]", start) and end == "5s6s 3S1"
    )


def ritz_edge(row, order=None):
    symbol, family, spinful = isotope(row)
    q, meta = row["quantity"], parsing.metadata(row)
    if ("offset" in (row["unit"] or "").lower()
            or re.search(r"^\s*(?:frequency |measured )?offset (?:from|to|relative to)\b",
                         compact(row.get("convention")))):
        raise Uncertain("external reference offset")
    if HALF_INTERVAL.search(meta):
        raise Uncertain("partial photon frequency")
    conditions_key(row)
    conditions = compact(row.get("conditions"))
    if applied_field(conditions) and not re.search(
        r"(?:magnetic.field|electric.field|zeeman|dc.stark) (?:shift[s]? )?(?:corrected|subtracted|removed)"
        r"|corrected for (?:zeeman|(?:magnetic|electric).field)|extrapolat\w* to zero (?:stray )?(?:electric |magnetic )?field"
        r"|field.free|zero.field value", meta,
    ):
        raise Uncertain("interval at an applied field")
    start, end = read_state_pair(row, family, spinful, ritz=True)
    value, sigma = as_interval(row)
    if q in INTERVAL_QUANTITIES:
        if re.search(r"nu\(1s0->3p0\) - nu\(1s0->3p1\)|delta e_h\(2p1/2 - 2s1/2\)", meta):
            start, end = end, start
        elif (LISTED_DIRECTION.search(meta) or known_excitation_order(row, start, end)
                or re.search(r"states listed lower first|(?:nu\()?d2\)?\s*-\s*(?:nu\()?d1", meta)):
            pass
        elif value < 0:
            raise UncertainState("sign of the interval lacks an endpoint convention")
        elif ground(symbol, family) == end:
            start, end = end, start
        elif ground(symbol, family) != start:
            if order is None:
                raise Unoriented(start, end)
            start, end = order
    return Edge(row, start, end, value, sigma)


def neighbors(edges, indices):
    graph = defaultdict(list)
    for index in indices:
        edge = edges[index]
        graph[edge.start].append((edge.end, index, 1))
        graph[edge.end].append((edge.start, index, -1))
    return graph


def components(graph):
    unseen = set(graph)
    for root in sorted(graph):
        if root not in unseen:
            continue
        unseen.remove(root)
        queue, nodes, indices = deque([root]), {root}, set()
        while queue:
            for state, index, _ in graph[queue.popleft()]:
                indices.add(index)
                if state in unseen:
                    unseen.remove(state)
                    queue.append(state)
                    nodes.add(state)
        yield nodes, sorted(indices)


def tree_path(graph, start, end):
    """Return the oriented path in a tree."""
    queue = deque([start])
    parent = {start: None}
    while end not in parent:
        start_node = queue.popleft()
        for node, index, direction in graph[start_node]:
            if node not in parent:
                parent[node] = (index, direction, start_node)
                queue.append(node)
    path = []
    while end != start:
        index, direction, end = parent[end]
        path.append((index, direction))
    return path[::-1]


def min_variance_tree(edges, nodes, indices):
    """Pick low-uncertainty tree edges so each chord conditions its own cycle."""
    parent = dict(zip(nodes, nodes))

    def root(node):
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    tree, chords = [], []
    for i in sorted(indices, key=lambda i: (edges[i].sigma, edges[i].row["id"])):
        a, b = root(edges[i].start), root(edges[i].end)
        if a == b:
            chords.append(i)
        else:
            tree.append(i)
            parent[a] = b
    return tree, chords


def cycle_mismatch(edges, cycle):
    delta = sum((direction * edges[index].value for index, direction in cycle), Decimal(0))
    sigma = math.hypot(*(edges[index].sigma for index, _ in cycle))
    return delta, float(delta) / sigma


def cholesky_solve(matrix, rhs):
    """Solve a positive definite system; the lower triangle is stored in place."""
    for i, row in enumerate(matrix):
        for j in range(i + 1):
            value = row[j] - math.fsum(row[k] * matrix[j][k] for k in range(j))
            row[j] = math.sqrt(value) if i == j else value / matrix[j][j]
    forward = []
    for i, row in enumerate(matrix):
        forward.append((rhs[i] - math.fsum(row[j] * forward[j] for j in range(i))) / row[i])
    result = [0.0] * len(rhs)
    for i in reversed(range(len(rhs))):
        result[i] = (forward[i] - math.fsum(matrix[j][i] * result[j] for j in range(i + 1, len(rhs)))) / matrix[i][i]
    return result


@dataclass
class Fit:
    indices: list
    graph: dict
    levels: dict
    residuals: dict
    cycles: list


def fit_components(edges):
    """Minimize sum((observed - fitted)/sigma)^2 in each connected component.

    In standardized edge coordinates the residual vector is the projection
    onto the span of the sigma-weighted cycle vectors. This avoids subtracting
    fitted optical energies to compute Hz-scale residuals. The spanning tree
    integrates the corrected edge values to recover the fitted levels.
    """
    fits = []
    for nodes, indices in components(neighbors(edges, range(len(edges)))):
        tree, chords = min_variance_tree(edges, nodes, indices)
        graph = neighbors(edges, tree)
        cycles, vectors, pulls = [], [], []
        for index in chords:
            edge = edges[index]
            cycle = [(index, 1), *tree_path(graph, edge.end, edge.start)]
            cycles.append(cycle)
            sigma = math.hypot(*(edges[i].sigma for i, _ in cycle))
            vectors.append({i: sign * edges[i].sigma / sigma for i, sign in cycle})
            pulls.append(cycle_mismatch(edges, cycle)[1])
        gram = [
            [math.fsum(weight * other.get(k, 0.0) for k, weight in vector.items())
             for other in vectors[:i + 1]]
            for i, vector in enumerate(vectors)
        ]
        coefficients = cholesky_solve(gram, pulls)
        contributions = defaultdict(list)
        for coefficient, vector in zip(coefficients, vectors):
            for index, weight in vector.items():
                contributions[index].append(coefficient * weight)
        residuals = {i: math.fsum(contributions[i]) for i in indices}
        symbol, family, _ = isotope(edges[indices[0]].row)
        anchor = ground(symbol, family)
        root = anchor if anchor in nodes else min(nodes)
        levels = {root: Decimal(0)}
        queue = deque([root])
        while queue:
            node = queue.popleft()
            for other, index, direction in graph[node]:
                if other not in levels:
                    edge = edges[index]
                    correction = Decimal(str(residuals[index])) * edge.uncertainty
                    levels[other] = levels[node] + direction * (edge.value - correction)
                    queue.append(other)
        fits.append(Fit(indices, neighbors(edges, indices), levels, residuals, cycles))
    return fits


def shortest_witness(edges, graph, flagged, residual):
    """Find the shortest simple cycle containing the edge with a >5-sigma gap."""
    edge = edges[flagged]
    queue = deque([(edge.end, (), frozenset({edge.end}))])
    fallback = None
    while queue:
        node, path, seen = queue.popleft()
        for next_node, index, sign in graph[node]:
            if index == flagged or next_node in seen:
                continue
            next_path = (*path, (index, sign))
            if next_node == edge.start:
                cycle = ((flagged, 1), *next_path)
                delta, pull = cycle_mismatch(edges, cycle)
                if abs(pull) > THRESHOLD:
                    return cycle, delta, pull
                if fallback is None and float(delta) * residual > 0:
                    fallback = cycle, delta, pull
            else:
                queue.append((next_node, next_path, seen | {next_node}))
    # Multiple mutually consistent paths can jointly flag an edge even if
    # none of the paths has enough precision to flag it by itself.
    assert fallback is not None, "a nonzero fitted residual requires a nonzero cycle"
    return fallback


JOURNALS = {
    "pra": "physreva", "prl": "physrevlett", "pr": "physrev", "rmp": "revmodphys",
    "jpb": "jphysb", "josa": "joptsocam", "aip": "aip",
}
JOURNAL_CITATION = re.compile(
    r"\b((?:Phys\. Rev\.(?: Lett\.| [A-E])?)|Rev\. Mod\. Phys\.|[A-Z][A-Za-z.]+(?: [A-Z][A-Za-z.]+){0,5})"
    r"\s+(\d+\s*[A-Z]?),\s*([A-Z]?\d+)\s*\((\d{4})\)", re.I,
)
IDENTIFIER = re.compile(r"(?:arxiv:\s*([a-z.-]+/\d{7}|\d{4}\.\d{4,5})(?:v\d+)?\b|(?:doi:\s*|doi\.org/)(10\.\d{4,9}/[\w./()-]+))", re.I)


def citation_tokens(text):
    text = re.sub(r"^\s*\[\d+\]\s*", "", text)
    tokens = set()
    for match in JOURNAL_CITATION.finditer(text):
        journal, volume, page, year = match.groups()
        journal = re.sub(r"[^a-z]", "", journal.lower())
        # Short-form citations may omit punctuation or abbreviate the journal.
        journal = JOURNALS.get(journal, journal)
        tokens.add(("journal", journal, volume.replace(" ", "").lower(), page.lower(), year))
    for match in IDENTIFIER.finditer(text):
        tokens.add(("arxiv", match[1].lower()) if match[1] else ("doi", match[2].lower().rstrip(".")))
    tokens.add(("citation", re.sub(r"\W+", "", text.lower())))
    return tokens


def primary_origin(row):
    if row["origin"]:
        return row["origin"]
    quoted = re.search(r"the recommended value is the (.+?\(\d{4}\)) measurement", row.get("note") or "", re.I)
    return quoted[1] if quoted else None


def named_copy(row):
    return row["origin"] is None and primary_origin(row) is not None


def author_year(text):
    surname = re.match(r"(?:[A-Z]\.\s*)*([A-Z][A-Za-z'-]+)", text)
    year = re.search(r"\((\d{4})\)", text)
    return (surname[1].lower(), year[1]) if surname and year else None


def primary_tokens(row):
    origin = primary_origin(row)
    source = row["source"]
    stem, via, _ = row["id"].partition(".via_")
    token = {("row", stem.removesuffix(".primary"))}
    if origin:
        if re.search(r"\bnot specified\b|\bone of refs\b|\bnot resolved\b|\brefs?\s*\[\d+[,-]", origin, re.I):
            raise Uncertain("primary measurement unspecified")
        tokens = citation_tokens(origin)
        cited_papers = {token for token in tokens if token[0] == "journal"}
        if len(cited_papers) > 1 or ";" in origin and len(set(re.findall(r"\b(?:19|20)\d\d\b", origin))) > 1:
            raise Uncertain("multiple primary measurements are named")
        return tokens | token
    if via:
        if not re.search(r"\.[a-z][a-z0-9-]*(?:18|19|20)\d{2}[a-z]?$", stem):
            raise Uncertain("secondary row does not name its primary measurement")
        return token
    if re.search(r"combined from the listed references|weighted average with expanded error|"
                 r"weighted average computed by Allegrini",
                 row.get("note") or "", re.I):
        raise Uncertain("compiled result has no independent primary measurement")
    return token | citation_tokens(source["citation"]) | citation_tokens(source["identifier"])


def primary_groups(entries, not_comparable):
    """Join direct and secondary records linked by an identifier or citation."""
    citations = defaultdict(set)
    for row, _, _ in entries:
        text = primary_origin(row) or row["source"]["citation"]
        for token in citation_tokens(text):
            if token[0] in ("arxiv", "doi", "journal") and author_year(text):
                citations[author_year(text)].add(token)
    groups = []
    for row, value, sigma in entries:
        tokens = primary_tokens(row)
        origin = primary_origin(row)
        if origin and not any(token[0] in ("journal", "doi", "arxiv") for token in tokens):
            matches = citations.get(author_year(origin), set())
            matches = {token for token in matches if token[0] == "journal"} or matches
            if len(matches) == 1:
                tokens.update(matches)
            elif len(matches) > 1:
                not_comparable[row["id"]] = "author and year name more than one primary paper"
                continue
        measurement = [(row, value, sigma)]
        separate = []
        for other_tokens, other_entries in groups:
            if tokens & other_tokens:
                tokens.update(other_tokens)
                measurement.extend(other_entries)
            else:
                separate.append((other_tokens, other_entries))
        groups = [*separate, (tokens, measurement)]
    return [group for _, group in groups]


@dataclass(frozen=True)
class Flag:
    rows: tuple
    kind: str
    d: float
    delta: Decimal
    unit: str
    uncertainty: float
    cycle_pull: float | None = None
    residual: Decimal | None = None
    directions: tuple = ()

    @property
    def ids(self):
        return tuple(row["id"] for row in self.rows)

    def entry(self):
        return {"rows": list(self.ids), "kind": self.kind, "d": self.d}


@dataclass
class Audit:
    eligible: int
    compared: int
    not_comparable: dict
    state_uncertain: set
    agreement: int
    pairs_flagged: int
    graph_edges: int
    cycles: int
    closed: int
    edges_flagged: int
    ritz_excluded: dict
    flags: list
    same_source_groups: list


def comparison_unit(quantity):
    if quantity in RITZ_QUANTITIES - WAVELENGTH_QUANTITIES or quantity in (
        FINE_INTERVALS | {"hyperfine_constant", "other:hyperfine_constant_C", "hyperfine_splitting",
                          "linewidth", "isotope_shift", "other:level_separation"}
    ):
        return "Hz"
    return {
        "lifetime": "s", "decay_rate": "s⁻¹", "polarizability": "a.u.",
        "other:tensor_polarizability": "a.u.", "stark_polarizability": "Hz/(V/cm)²",
        "reduced_e1": "e a₀", "reduced_e2": "e a₀²",
        "wavelength": "nm", "wavelength_vacuum": "nm", "wavelength_air": "nm",
        "magic_wavelength": "nm", "tuneout_wavelength": "nm", "other:transition_energy": "eV",
        "other:wavenumber_vacuum": "cm⁻¹",
    }.get(quantity, "")


def pair_flag(first, second, unit, secondary=False):
    (a, x, sx), (b, y, sy) = sorted((first, second), key=lambda entry: entry[0]["id"])
    delta = x - y
    sigma = math.hypot(float(sx), float(sy))
    d = float(delta) / sigma
    if secondary:
        if delta or sx != sy:
            return Flag((a, b), "secondary copy differs", d, delta, unit, sigma)
    elif abs(d) > THRESHOLD:
        kind = "sign convention" if x * y < 0 and abs(float(x + y)) <= sigma else "sources disagree"
        return Flag((a, b), kind, d, delta, unit, sigma)
    return None


def representative(entries):
    return min(entries, key=lambda entry: (
        bool(primary_origin(entry[0])), named_copy(entry[0]), is_session(entry[0]), entry[2], entry[0]["id"],
    ))


def is_session(row):
    return bool(re.search(r"recording session|(?:May|June) 2011 frequency", row["source"]["locator"], re.I))


def check_pairs(groups):
    flags, compared, agreement = [], set(), 0
    for key, measurements in groups.items():
        unit = comparison_unit(key[1])
        for copies in measurements:
            for first, second in combinations(copies, 2):
                a, b = first[0], second[0]
                same_document = a["source"]["identifier"] == b["source"]["identifier"]
                if (same_document and not (named_copy(a) or named_copy(b))) or is_session(a) or is_session(b):
                    continue
                compared.update([first[0]["id"], second[0]["id"]])
                flag = pair_flag(first, second, unit, secondary=True)
                if flag:
                    flags.append(flag)
        for first, second in combinations(map(representative, measurements), 2):
            compared.update([first[0]["id"], second[0]["id"]])
            flag = pair_flag(first, second, unit)
            if flag:
                flags.append(flag)
            else:
                agreement += 1
    return len(compared), agreement, flags


def reported_interval_key(edge):
    source = edge.row["source"]
    table = re.match(r"Table \d+\b", source["locator"])
    if table:
        return source["identifier"], table[0], tuple(sorted((edge.start, edge.end)))
    return None


def redundant_conversions(edges, excluded):
    """One printed interval and its explicit conversion carry one weight."""
    by_table = defaultdict(list)
    for edge in edges:
        if key := reported_interval_key(edge):
            by_table[key].append(edge)
    omitted = set()
    for key, group in by_table.items():
        for edge, companion in combinations(group, 2):
            for output, original in ((edge, companion), (companion, edge)):
                row = output.row
                q = row["quantity"]
                oq = original.row["quantity"]
                note = compact(row["note"])
                conversion = (
                    q in WAVELENGTH_QUANTITIES and oq == "transition_frequency"
                    and re.search(r"from the (?:measured |recommended )?frequency|follows from the recommended frequency", note)
                    or q == "transition_frequency" and oq in WAVELENGTH_QUANTITIES
                    and "from the 1936 measured vacuum wavelength" in note
                    or q == oq == "ionization_energy" and row["unit"] == "eV"
                    and "same cell as the cm^-1 value" in note
                )
                if not conversion:
                    continue
                v = original.value if original.start == output.start else -original.value
                if abs(float(output.value - v)) <= THRESHOLD * math.hypot(output.sigma, original.sigma):
                    omitted.add(row["id"])
                    excluded[row["id"]] = f"unit conversion of {original.row['id']} in {key[1]}"
    return [edge for edge in edges if edge.row["id"] not in omitted]


def graph_edges(rows, excluded, state_uncertain):
    graphs = defaultdict(list)
    pending = defaultdict(list)
    for row in rows:
        if row["quantity"] not in RITZ_QUANTITIES:
            continue
        try:
            graphs[row["species"]].append(ritz_edge(row))
        except Unoriented as exc:
            pending[row["species"]].append((row, exc))
        except Uncertain as exc:
            excluded[row["id"]] = str(exc)
            if isinstance(exc, UncertainState):
                state_uncertain.add(row["id"])
    for species, records in pending.items():
        # Use independent signed edges to orient an unsigned interval. A fit
        # can place the endpoints relative to one another only within a component.
        edges = graphs[species]
        fits = {state: fit for fit in fit_components(edges) for state in fit.levels}
        for row, exc in records:
            fit = fits.get(exc.start)
            if fit is None or exc.end not in fit.levels or fit.levels[exc.start] == fit.levels[exc.end]:
                excluded[row["id"]] = str(exc)
                state_uncertain.add(row["id"])
                continue
            path = tree_path_for_order(edges, fit, exc.start, exc.end)
            delta, pull = cycle_mismatch(edges, path)
            if abs(pull) <= THRESHOLD:
                excluded[row["id"]] = str(exc)
                state_uncertain.add(row["id"])
                continue
            ordering = (exc.start, exc.end) if delta > 0 else (exc.end, exc.start)
            edges.append(ritz_edge(row, order=ordering))
    return {species: redundant_conversions(edges, excluded) for species, edges in graphs.items()}


def tree_path_for_order(edges, fit, start, end):
    tree, _ = min_variance_tree(edges, fit.levels, fit.indices)
    return tree_path(neighbors(edges, tree), start, end)


def check_ritz(graphs):
    flags = []
    cycles = closed = 0
    for edges in graphs.values():
        for fit in fit_components(edges):
            cycles += len(fit.cycles)
            closed += sum(abs(cycle_mismatch(edges, cycle)[1]) <= THRESHOLD for cycle in fit.cycles)
            for index, d in fit.residuals.items():
                if abs(d) <= THRESHOLD:
                    continue
                cycle, delta, pull = shortest_witness(edges, fit.graph, index, d)
                rows = tuple(edges[i].row for i, _ in cycle)
                uncertainty = math.hypot(*(edges[i].sigma for i, _ in cycle))
                residual = Decimal(str(d)) * edges[index].uncertainty
                route = tuple((edges[i].start, edges[i].end) if sign > 0 else (edges[i].end, edges[i].start)
                              for i, sign in cycle)
                flags.append(Flag(rows, "ritz closure", d, delta, "Hz", uncertainty,
                                  cycle_pull=pull, residual=residual, directions=route))
    return cycles, closed, flags


def same_source_key(row, key):
    # An extrapolation's fit range or choice of series is not a measurement
    # condition. Keep those labels in the independent pair check.
    if (row["quantity"] == "ionization_energy" and "rydberg-ritz fit" in compact(row["note"])
            and re.fullmatch(
                r"n[spdfghik]\d+/\d+ fit \(n=\d+-\d+ from nist plus this work\)|"
                r"correlated fit of both series|fit of this work's high-n [spdfghik] states only"
                r"(?:, with dmu/de and mu1 fixed to [a-z'-]+ \d{4})?", key[-1],
            )):
        return (*key[:-1], "")
    return key


def audit(rows):
    rows = sorted((r for r in rows if parsing.can_judge(r)), key=lambda r: r["id"])
    groups = defaultdict(list)
    source_groups = defaultdict(list)
    not_comparable, ritz_excluded = {}, {}
    state_uncertain = set()
    for row in rows:
        try:
            key, value, sigma = comparison(row)
            primary_tokens(row)
        except Uncertain as exc:
            not_comparable[row["id"]] = str(exc)
            if isinstance(exc, UncertainState):
                state_uncertain.add(row["id"])
        else:
            groups[key].append((row, value, sigma))
            source_groups[same_source_key(row, key)].append((row, value, sigma))
    measurements = {key: primary_groups(entries, not_comparable) for key, entries in groups.items()}
    compared, agreement, pair_flags = check_pairs(measurements)
    same_source_groups = [
        sorted(row["id"] for row, _, _ in group)
        for entries in source_groups.values() if len(entries) > 1
        for group in primary_groups(entries, {}) if len(group) > 1
    ]
    graphs = graph_edges(rows, ritz_excluded, state_uncertain)
    cycles, closed, ritz_flags = check_ritz(graphs)
    return Audit(len(rows), compared, not_comparable, state_uncertain, agreement, len(pair_flags),
                 sum(map(len, graphs.values())), cycles, closed, len(ritz_flags), ritz_excluded,
                 pair_flags + ritz_flags, same_source_groups)


def identity(entry):
    rows = entry["rows"]
    if entry["kind"] == "ritz closure":
        return entry["kind"], (rows[0], *sorted(rows[1:]))
    return entry["kind"], tuple(sorted(rows))


def guard(flags, baseline):
    actual = {identity(flag.entry()) for flag in flags}
    expected = {identity(entry) for entry in baseline}
    if len(expected) != len(baseline):
        raise ValueError("known_disagreements.json contains a duplicate flag")
    return actual - expected, expected - actual


def baseline_entries(flags, baseline, settled):
    reviews = {identity(entry): entry for entry in baseline}
    entries = []
    for flag in sorted(flags, key=lambda f: (f.kind, f.ids)):
        entry = flag.entry()
        review = reviews.get(identity(entry), {})
        entry["class"] = review.get("class", "not reviewed")
        reason = review.get("reason", "not reviewed").partition(SETTLED_REASON)[0]
        for row_id in flag.ids:
            if row_id in settled:
                reason += f"{SETTLED_REASON}{row_id}: {settled[row_id]}"
        entry["reason"] = reason
        entries.append(entry)
    return entries


def known_disagreements(results, baseline, settled, errata=None, all_row_ids=None):
    flags = [flag for result in results for flag in result.flags]
    orphaned = settled.keys() - {row_id for flag in flags for row_id in flag.ids}
    if orphaned:
        raise ValueError("settled_disagreements.json names rows in no flag: " + ", ".join(sorted(orphaned)))
    entries = baseline_entries(flags, baseline, settled)
    same_source = {row_id: group for result in results for group in result.same_source_groups for row_id in group}
    cannot_judge = {}
    disputed_with = defaultdict(set)
    shared_with = defaultdict(set)
    for entry in entries:
        if entry["class"] in NON_DISPUTES or (
            entry["kind"] == "secondary copy differs" and abs(entry["d"]) < THRESHOLD
        ):
            continue
        rows = set(entry["rows"])
        wrong = rows & settled.keys()
        if wrong:
            cannot_judge.update((row_id, f"settled: {settled[row_id]}") for row_id in wrong)
        else:
            for row_id in rows:
                disputed_with[row_id].update(rows - {row_id})
        for row_id in wrong or rows:
            for peer in same_source.get(row_id, ()):
                # A settled copy can disagree with its own primary source.
                # Keep the other participants eligible for this flag.
                if peer not in rows:
                    shared_with[peer].add(row_id)
    for row_id, others in disputed_with.items():
        cannot_judge.setdefault(row_id, "disputed with " + ", ".join(sorted(others)))
    for row_id, others in shared_with.items():
        cannot_judge.setdefault(row_id, f"same primary source and comparison key as {min(others)}")
    if errata is not None:
        if not isinstance(errata, dict) or not all(
            isinstance(k, str) and isinstance(v, str) and v.strip() for k, v in errata.items()
        ):
            raise ValueError("source_errata.json must map row IDs to non-empty reason strings")
        if all_row_ids is not None:
            unknown = errata.keys() - all_row_ids
            if unknown:
                raise ValueError("source_errata.json names unknown rows: " + ", ".join(sorted(unknown)))
        overlap = errata.keys() & settled.keys()
        if overlap:
            raise ValueError("source_errata.json overlaps settled_disagreements.json: " + ", ".join(sorted(overlap)))
        for row_id, reason in sorted(errata.items()):
            cannot_judge.setdefault(row_id, reason)
    return {"flags": entries, "cannot_judge": dict(sorted(cannot_judge.items()))}


def report(results):
    lines = [
        "# Ground-truth consistency", "",
        "Rows compared took part in a pair check. Rows with a complete key and no partner "
        "do not enter either comparison column. Copies of the same primary measurement "
        "can flag but do not count as independent agreement.", "",
        "A cycle counts as closed when its signed intervals sum to within five combined "
        "standard uncertainties. The cycle counts use a basis built from the lowest-uncertainty "
        "spanning tree of each component. An edge flags when its fitted residual exceeds "
        "five times its own standard uncertainty. Explicit alternate unit conversions of the "
        "same interval share one weight when they agree. The fit uses the listed uncertainties "
        "as weights because the rows contain no covariance matrix.", "",
        "| Element | Eligible | Rows compared | Not comparable | Pairs in agreement | Pairs flagged | "
        "Graph edges | Cycles tested | Cycles closed | Edges flagged |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for element, result in results.items():
        lines.append(f"| {element} | {result.eligible} | {result.compared} | {len(result.not_comparable)} | "
                     f"{result.agreement} | {result.pairs_flagged} | {result.graph_edges} | "
                     f"{result.cycles} | {result.closed} | {result.edges_flagged} |")
    for title, ritz in [("Same quantity", False), ("Ritz closure", True)]:
        lines.extend(("", f"## {title}", ""))
        flags = sorted(
            (flag for result in results.values() for flag in result.flags if (flag.kind == "ritz closure") == ritz),
            key=lambda flag: (-abs(flag.d), flag.ids),
        )
        if not flags:
            lines.append("No flags.")
        for flag in flags:
            lines.extend((f"### {flag.kind} · `{flag.ids[0]}`", ""))
            if ritz:
                lines.append(f"The first row differs from the fitted interval by {flag.residual:+.8g} Hz "
                             f"(d = {flag.d:+.8g}). Following these rows around the loop gives "
                             f"{flag.delta:+.8g} Hz with a combined uncertainty of {flag.uncertainty:.8g} Hz "
                             f"({flag.cycle_pull:+.8g} σ).")
                if abs(flag.cycle_pull) <= THRESHOLD:
                    lines.append("The fit combines several paths. This shortest supporting loop "
                                 "is within five standard uncertainties on its own.")
            else:
                unit = f" {flag.unit}" if flag.unit else ""
                lines.append(f"The first value minus the second is {flag.delta:+.8g}{unit} "
                             f"with a combined uncertainty of {flag.uncertainty:.8g}{unit} "
                             f"(d = {flag.d:+.8g}).")
                if flag.kind == "secondary copy differs" and not flag.delta:
                    lines.append("The quoted uncertainty differs.")
            lines.append("")
            for i, row in enumerate(flag.rows):
                source = row["source"]
                line = f"- `{row['id']}` printed **{row['printed']}**"
                if row.get("sigma_printed"):
                    line += f" with uncertainty **{row['sigma_printed']}**"
                line += f". {source['citation']} ({source['identifier']}), {source['locator']}."
                if origin := primary_origin(row):
                    line += f" Primary source as cited by this row is {origin}."
                if ritz:
                    start, end = flag.directions[i]
                    line += f" The loop goes from `{start}` to `{end}`."
                lines.append(line)
            lines.append("")
    lines.extend(("## Rows left out", "",
                  "Comparison and Ritz exclusions are listed where the row cannot supply a key or graph edge.", ""))
    for element, result in results.items():
        if not (result.not_comparable or result.ritz_excluded):
            continue
        lines.extend((f"### {element}", ""))
        for rid in sorted(result.not_comparable.keys() | result.ritz_excluded.keys()):
            parts = []
            if rid in result.not_comparable:
                parts.append(f"comparison omitted because {result.not_comparable[rid]}")
            if rid in result.ritz_excluded:
                parts.append(f"Ritz omitted because {result.ritz_excluded[rid]}")
            lines.append(f"- `{rid}` ({' and '.join(parts)}).")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def check_mapping_hygiene(directory=DIRECTORY, *, unreviewed_cap=UNREVIEWED_ROW_CAP):
    """Reject obsolete `not_available` reasons and enforce the monotonic `unreviewed` cap."""
    errors = []
    total_unreviewed = 0
    for path in sorted(directory.glob("*.fugu.json")):
        doc = json.loads(path.read_text(encoding="utf-8"))
        for section in ("not_available", "unreviewed"):
            for key, raw in doc.get(section, {}).items():
                reason = raw.get("reason", "") if isinstance(raw, dict) else str(raw)
                lower = reason.lower()
                for phrase in OBSOLETE_NOT_AVAILABLE_PHRASES:
                    if phrase in lower:
                        errors.append(
                            f"{path.name}: obsolete {section} reason on {key!r}: {reason!r}"
                        )
        total_unreviewed += len(doc.get("unreviewed", {}))
    if total_unreviewed > unreviewed_cap:
        errors.append(
            f"Total unreviewed rows across *.fugu.json is {total_unreviewed}, "
            f"exceeding monotonic cap {unreviewed_cap}"
        )
    return errors, total_unreviewed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regenerate", action="store_true", help="write the report and update the baseline")
    args = parser.parse_args()
    results = {}
    all_row_ids = set()
    partial = json.loads((DIRECTORY / "partial_uncertainty.json").read_text(encoding="utf-8"))
    for path in sorted(DIRECTORY.glob("*.json")):
        if parsing.ELEMENT.fullmatch(path.stem):
            rows = json.loads(path.read_text(encoding="utf-8"), parse_float=Decimal)["rows"]
            all_row_ids.update(row["id"] for row in rows)
            results[path.stem] = audit(row for row in rows if row["id"] not in partial)
    flags = [flag for result in results.values() for flag in result.flags]
    baseline_path = DIRECTORY / "known_disagreements.json"
    saved = json.loads(baseline_path.read_text(encoding="utf-8")) if baseline_path.exists() else {}
    if isinstance(saved, list):
        saved = {"flags": saved}
    baseline = saved.get("flags", [])
    settled = json.loads((DIRECTORY / "settled_disagreements.json").read_text(encoding="utf-8"))
    errata_path = DIRECTORY / "source_errata.json"
    if not errata_path.exists():
        print(f"Missing required errata file: {errata_path}")
        return 1
    errata = json.loads(errata_path.read_text(encoding="utf-8"))
    new, stale = guard(flags, baseline)
    try:
        known = known_disagreements(results.values(), baseline, settled, errata=errata, all_row_ids=all_row_ids)
    except ValueError as exc:
        print(exc)
        return 1
    if args.regenerate:
        (DIRECTORY / "consistency.md").write_text(report(results), encoding="utf-8")
        baseline_path.write_text(json.dumps(known, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                                 encoding="utf-8")
    else:
        for label, changes in (("New flag", new), ("No longer flags", stale)):
            for kind, rows in sorted(changes):
                print(f"{label} ({kind}): {', '.join(rows)}")
        if new or stale or not baseline_path.exists():
            print(f"Ground-truth consistency differs from known_disagreements.json ({len(new)} new, {len(stale)} stale).")
            return 1
        reviews = {identity(entry): (entry.get("class"), entry.get("reason")) for entry in baseline}
        if saved.get("cannot_judge") != known["cannot_judge"] or any(
            reviews[identity(entry)] != (entry["class"], entry["reason"]) for entry in known["flags"]
        ):
            print("Disputed rows or flag annotations are stale. Run make ground-truth-consistency.")
            return 1
        hygiene_errors, total_unreviewed = check_mapping_hygiene(DIRECTORY)
        if hygiene_errors:
            for err in hygiene_errors:
                print(err)
            return 1
    pair_count = sum(result.pairs_flagged for result in results.values())
    ritz_count = sum(result.edges_flagged for result in results.values())
    print(f"Ground-truth consistency: {len(results)} elements, {pair_count} pair flags, {ritz_count} Ritz edge flags.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
