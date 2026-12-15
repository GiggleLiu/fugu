"""Build renderer-independent species cards from the frozen database and scores."""
import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from decimal import Decimal
from fractions import Fraction
import heapq
import json
from math import hypot, inf, isfinite, tau
from pathlib import Path
import re
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.ground_truth_map import (
    ELEMENTARY_CHARGE_C, FREQUENCY_HZ, HZ_PER_WAVENUMBER, PLANCK_J_S,
    POL_FROM_AU, STARK_FROM_MHZ, Unreviewed, hyperfine_component,
)
from tools.state_labels import coverage, parse_state

ROOT = Path(__file__).resolve().parents[1]
DATABASE = ROOT / "benchmarks/ground_truth"
NUCLEAR = ROOT / "atoms/nuclear.json"

# Periodic-table entries for the elements represented in the freeze.
ELEMENTS = {
    "H": ("Hydrogen", 1, 1, 1), "Li": ("Lithium", 3, 2, 1),
    "Be": ("Beryllium", 4, 2, 2), "Na": ("Sodium", 11, 3, 1),
    "Mg": ("Magnesium", 12, 3, 2), "K": ("Potassium", 19, 4, 1),
    "Ca": ("Calcium", 20, 4, 2), "Rb": ("Rubidium", 37, 5, 1),
    "Sr": ("Strontium", 38, 5, 2), "Cs": ("Caesium", 55, 6, 1),
    "Ba": ("Barium", 56, 6, 2), "Yb": ("Ytterbium", 70, 6, 2),
    "Fr": ("Francium", 87, 7, 1),
}

SECTIONS = {
    "optical_lines_levels": {"transition_frequency", "level_energy", "ionization_energy"},
    "lifetimes_decays": {"lifetime", "decay_rate", "branching_ratio", "reduced_e1", "reduced_e2"},
    "hyperfine": {"hyperfine_constant", "hyperfine_constant_C", "hyperfine_splitting", "hyperfine_shift"},
    "isotope_shifts": {"isotope_shift"},
    "trapping": {"polarizability", "tensor_polarizability", "scalar_polarizability",
                 "vector_polarizability", "transition_polarizability_scalar",
                 "transition_polarizability_vector", "quadrupole_polarizability",
                 "magic_wavelength", "tuneout_wavelength"},
    "interactions": {"c3", "c6", "scattering_length", "forster_defect"},
    "zeeman_stark": {"g_factor", "stark_polarizability", "stark_shift", "dc_stark_shift_rate",
                     "ac_stark_coefficient", "diamagnetic_shift", "zeeman_coefficient",
                     "linear_zeeman_coefficient", "quadratic_zeeman_coefficient",
                     "second_order_zeeman_coefficient"},
    "rydberg": set(),
}

CENTROID = re.compile(r"cent(?:er|re)[ -]of[ -](?:gravity|mass)|centroid", re.I)
SPECIES = re.compile(r"(?P<A>\d*)(?P<symbol>[A-Z][a-z]?)(?:(?P<charge>\d*)\+)?$")
FREQUENCY = FREQUENCY_HZ | {"cm-1": HZ_PER_WAVENUMBER, "2π THz": FREQUENCY_HZ["THz"],
                            "MHz (h x MHz)": FREQUENCY_HZ["MHz"], "mHz": 1e-3}
TIME = {"s": 1, "ms": 1e-3, "us": 1e-6, "µs": 1e-6, "ns": 1e-9}
PHOTON_QUANTITIES = {"transition_frequency", "ionization_energy", "level_energy",
                     "wavelength_vacuum", "other:vacuum_wavelength",
                     "other:transition_energy", "other:wavenumber_vacuum"}
TRANSITION_QUANTITIES = PHOTON_QUANTITIES - {"ionization_energy", "level_energy"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def species_parts(text):
    match = SPECIES.fullmatch(text)
    if not match:
        return None, None, None
    return match["symbol"], int(match["charge"] or 1) if match["charge"] is not None else 0, match["A"]


def text_key(text):
    return " ".join((text or "").split()).casefold()


def state_key(state, *, series=False, rydberg_n=None):
    """Compare the quantum numbers common to alternate spellings of a state."""
    if state.components:
        return state.relation, tuple(state_key(s, series=series, rydberg_n=rydberg_n)
                                     for s in state.components)
    if rydberg_n is not None:
        series = series and is_rydberg(state, rydberg_n)
    shells = state.configuration
    # Catalog labels sometimes spell out the closed, lower s shell (for example Be+).
    if state.multiplicity == 2 and state.L == (shells[-1].orbital.upper() if shells else None):
        while len(shells) > 1 and shells[0].orbital == "s" and shells[0].occupation == 2:
            shells = shells[1:]
    config = tuple((None if series and i == len(shells) - 1 else sh.n, sh.orbital, sh.occupation)
                   for i, sh in enumerate(shells))
    if config and len(config) == 2 and config[0][0] is not None and config[1][0] is not None:
        # Two distinct occupied orbitals can be printed in either order.
        config = tuple(sorted(config))
    qualifier = text_key(state.qualifier)
    if CENTROID.search(qualifier):
        qualifier = ""
    return (state.core, state.isotope, config,
            None if series else state.nu, state.l if not config else None,
            state.multiplicity, state.L, state.J, state.F,
            state.K, state.parity, state.core_F, qualifier)


def as_state(state, label=None):
    if state is None:
        return {"label": label}
    return asdict(state) | {"configuration": [asdict(shell) for shell in state.configuration],
                            "components": [as_state(member) for member in state.components]}


def leaves(state):
    if state and state.components:
        for member in state.components:
            yield from leaves(member)
    elif state:
        yield state


def is_rydberg(state, ground_n):
    return any(s.nu is not None or s.n is not None and s.n >= ground_n + 4 for s in leaves(state))


def section_for(quantity, states, ground_n):
    if any(is_rydberg(s, ground_n) for s in states):
        return "rydberg"
    quantity = quantity.removeprefix("other:")
    return next((section for section, quantities in SECTIONS.items() if quantity in quantities), None)


def selected_reference(row):
    sigma = row.get("sigma")
    return (row["kind"] in {"measured", "derived"} and sigma is not None
            and isfinite(sigma) and sigma >= 0 and isfinite(row["value"]))


def photon_number(value, sigma, unit, convention=None):
    """Return (value, sigma) in cm^-1, for an energy or vacuum photon frequency."""
    if unit in FREQUENCY:
        factor = FREQUENCY[unit] / HZ_PER_WAVENUMBER
        if "half the frequency interval" in text_key(convention):
            factor *= 2
        return value * factor, sigma * factor
    if unit == "eV":
        factor = ELEMENTARY_CHARGE_C / (PLANCK_J_S * HZ_PER_WAVENUMBER)
        return value * factor, sigma * factor
    if unit == "nm" and value > 0:
        return 1e7 / value, 1e7 * sigma / value**2
    offset = re.fullmatch(r"MHz, offset from .+ at ([\d.]+)\((\d+)\) cm\^-1", unit or "")
    if offset:
        decimals = len(offset[1].partition(".")[2])
        factor = FREQUENCY["MHz"] / HZ_PER_WAVENUMBER
        return float(offset[1]) + value * factor, hypot(float(offset[2]) * 10**-decimals, sigma * factor)
    return None


def comparable_number(quantity, value, sigma, unit, convention=None):
    """Return a dimension and value/sigma in the matching comparison unit."""
    if quantity in PHOTON_QUANTITIES and (pair := photon_number(value, sigma, unit, convention)):
        return "cm^-1", *pair
    if quantity in {"magic_wavelength", "tuneout_wavelength"}:
        if pair := photon_number(value, sigma, unit):
            return "cm^-1", *pair
    if unit in FREQUENCY:
        scale = FREQUENCY[unit]
        return "Hz", value * scale, sigma * scale
    if quantity == "g_factor" and unit in {None, "", "dimensionless", "x10^-4"}:
        scale = 1e-4 if unit == "x10^-4" else 1
        return "", value * scale, sigma * scale
    if quantity == "branching_ratio" and unit in {None, "", "dimensionless", "%", "x10^-5"}:
        scale = {"%": 0.01, "x10^-5": 1e-5}.get(unit, 1)
        return "", value * scale, sigma * scale
    scaled = re.fullmatch(r"x?10\^(-?\d+)\s+(.+)", unit or "")
    base = scaled[2] if scaled else unit
    scale = 10 ** int(scaled[1]) if scaled else 1
    if quantity == "lifetime" and base in TIME:
        scale *= TIME[base]
        return "s", value * scale, sigma * scale
    if quantity == "decay_rate" and base == "s^-1":
        return "Hz", value * scale, sigma * scale
    if quantity == "decay_rate" and unit == "2pi x MHz":
        return "Hz", value * tau * 1e6, sigma * tau * 1e6
    if quantity == "reduced_e1" and unit in {"a.u.", "a0", "e a0", "a.u. (e a0)"}:
        return "e a0", value, sigma
    if quantity == "polarizability" and base in POL_FROM_AU:
        scale /= POL_FROM_AU[base]
        return "a0^3", value * scale, sigma * scale
    if quantity == "stark_polarizability" and base in STARK_FROM_MHZ:
        scale /= STARK_FROM_MHZ[base]
        return "MHz/(V/cm)^2", value * scale, sigma * scale
    return unit, value, sigma


def source_key(row):
    source = row["source"]
    return source.get("identifier") or source["citation"]


def isotope_pair(row):
    """Keep the stated pair and its sign, including cases with an unknown reference."""
    species = row["species"]
    symbol, charge, mass = species_parts(species)
    if not symbol and "/" in species:
        return " / ".join(part.strip() for part in species.split("/"))
    convention = row.get("convention") or ""
    bare_pair = re.search(r"\.(\d{1,3})[-_](\d{1,3})\.", row["id"])
    named = list(dict.fromkeys(re.findall(
        rf"\b(\d{{1,3}}){symbol}\b", convention))) if symbol else []
    if bare_pair:
        masses = list(bare_pair.groups())
    elif pair := re.search(r"\bpair\s*\(\s*(\d+),\s*(\d+)\s*\)", convention, re.I):
        masses = list(pair.groups())
    elif len(named) == 2:
        masses = named
    elif mass and (relative := re.search(r"\b(?:relative to|referenced to|minus|nu\()\s*(\d+)\b",
                                         convention, re.I)) and relative[1] != mass:
        masses = [mass, relative[1]]
    elif mass and len(named) == 1 and named[0] != mass:
        masses = [mass, named[0]]
    elif mass and (reference := re.search(r"\.(?:[a-z]{1,2})(\d{1,3})\.", row["id"])):
        masses = [mass, reference[1]]
    else:
        return None
    charge_suffix = "" if not charge else (str(charge) if charge != 1 else "") + "+"
    return " / ".join(f"{n}{symbol}{charge_suffix}" for n in masses) if symbol else species


def isotope_column(row):
    species = row["species"].split("/")[0].strip()
    _, _, mass = species_parts(species)
    return species if mass else isotope_pair(row) or species


def component(row):
    if row["quantity"] in {"hyperfine_constant", "other:hyperfine_constant_C"}:
        try:
            return hyperfine_component(row)
        except Unreviewed:
            return text_key(row.get("convention"))
    if row["quantity"].removeprefix("other:") in {"isotope_shift", "splitting_isotope_shift"}:
        # Convention carries the isotope reference and sign even when species is the same.
        return isotope_pair(row), text_key(row.get("convention"))
    if row["quantity"] in {"polarizability", "g_factor", "stark_polarizability"}:
        convention = row.get("convention") or ""
        return tuple(re.findall(r"\b(?:scalar|vector|tensor|differential|static|dynamic|"
                                r"electronic|nuclear|hyperfine|quadrupole|dipole)\b",
                                convention.casefold()))
    return None


def deduplicate(rows, parsed):
    buckets = defaultdict(list)
    for row in rows:
        if selected_reference(row):
            quantity = row["quantity"]
            domain, _, sigma = comparable_number(
                quantity, row["value"], row["sigma"], row["unit"], row.get("convention"))
            states = tuple(state_key(s) if s else text_key(label)
                           for s, label in zip(parsed[row["id"]], row["states"]))
            key = (row["species"], quantity, states, text_key(row.get("conditions")),
                   component(row), domain)
            buckets[key].append((sigma, row["kind"] != "measured", row["id"], row))
    result = []
    for entries in buckets.values():
        ordered = [entry[-1] for entry in sorted(entries, key=lambda e: e[:3])]
        result.append((ordered[0], ordered[1:]))
    return result


def fugu_block(score):
    if not score:
        return {"value": None, "uncertainty": None, "unit": None, "flag": "not computed",
                "class": None, "quantity": None, "method": []}
    value = score.get("calc")
    flag = None
    if score["class"] == "catalog_input" or (
        score["status"] == "info" and value is not None and value == score.get("reference")
    ):
        flag = "takes this value"
    elif value is None:
        flag = "not computed"
    return {"value": value, "uncertainty": score.get("s_calc"), "unit": score.get("unit"),
            "flag": flag, "class": score["class"], "quantity": score["quantity"],
            "method": score.get("method") or []}


def preferred_scores(scores):
    # The snapshot can include alternate invocations for one row. Prefer the default.
    result = {}
    for score in sorted(scores, key=lambda s: (not s.get("id", "").endswith(".default"),
                                                s.get("calc") is None, s.get("id", ""))):
        result.setdefault(score["row"], score)
    return result


def ground_state(rows, parsed, n, occupation, element):
    expected = (2, "1/2") if occupation == 1 else (1, "0")
    candidates = []
    for row in rows:
        symbol, charge, _ = species_parts(row["species"])
        if (symbol, charge) != species_parts(element)[:2]:
            continue
        for state in parsed[row["id"]]:
            if not (state and not state.core and state.L == "S"
                    and (state.multiplicity, state.J) == expected):
                continue
            explicit = (state.n == n and state.configuration[-1].orbital == "s" and
                        state.configuration[-1].occupation == occupation and
                        all(s.occupation > 1 for s in state.configuration[:-1]))
            if explicit or not state.configuration:
                priority = (not explicit, state.F is not None, bool(state.qualifier), state.isotope is not None,
                            row["quantity"] != "ionization_energy", -len(state.configuration),
                            len(state.label), row["id"])
                candidates.append((priority, state, row["id"]))
    if not candidates:
        raise ValueError(f"No ground-state label for {element}")
    _, state, identifier = min(candidates, key=lambda entry: entry[0])
    if not state.configuration:
        # Match the observed bare term to a spectroscopic anchor in the atom catalog.
        for path in sorted(NUCLEAR.parent.glob(f"*{element}.json")):
            atom = read_json(path)
            anchors = atom.get("quantum_defects", {}).get("low_n_anchors", {})
            if f"{n}S{state.J}" in anchors:
                state = parse_state(f"{n}s {state.multiplicity}S{state.J}", ground_n=n)
                break
        else:
            raise ValueError(f"No configuration anchor for {element}")
    return replace(state, F=None, qualifier=None), identifier


def isotope_facts(nuclear, z):
    isotopes = []
    total_mass = total_abundance = Decimal(0)
    for record in sorted(nuclear, key=lambda r: r["A"]):
        abundance = record["abundance_percent"]
        if record["Z"] != z or not abundance:
            continue
        mass, spin = record["mass_u"], record["spin"]
        fraction = Decimal(abundance["value"])
        total_abundance += fraction
        total_mass += fraction * Decimal(mass["value"])
        isotopes.append({
            "symbol": record["isotope"], "A": record["A"],
            "abundance_percent": {"value": float(fraction), "printed": abundance["printed"]},
            "spin": {"value": spin["value"], "printed": spin["printed"]},
            "mass_u": {"value": float(mass["value"]), "printed": mass["printed"]},
        })
    return isotopes, float(total_mass / total_abundance) if total_abundance else None


def diagram_key(state, ground, element):
    if not state or state.components or state.nu is not None or state.qualifier == "limit":
        return None
    if state.core and state.core != element:
        return None
    if not (state.configuration or state.L or state.K):
        return None
    if not state.configuration and state.L == ground.L and (
        state.multiplicity, state.J
    ) == (ground.multiplicity, ground.J):
        state = replace(state, configuration=ground.configuration, parity=ground.parity)
    qualifier = state.qualifier or ""
    if qualifier and not CENTROID.search(qualifier) and not re.fullmatch(r"m(?:[FJ])?=[-+\d/]+", qualifier):
        return None
    return state_key(replace(state, core=None, isotope=None, qualifier=None))


def diagram_species(row, element):
    return species_parts(row["species"])[:2] == species_parts(element)[:2]


def hyperfine_constants(rows, parsed, ground, element):
    constants = {}
    for row in rows:
        if row["quantity"] != "hyperfine_constant" or not diagram_species(row, element):
            continue
        states = parsed[row["id"]]
        comp = component(row)
        if not (isinstance(comp, tuple) and len(states) == 1 and states[0]
                and states[0].F is None and row["unit"] in FREQUENCY):
            continue
        state = replace(states[0], qualifier=None)
        key = row["species"], diagram_key(state, ground, element), comp[0]
        scale = FREQUENCY[row["unit"]] / HZ_PER_WAVENUMBER
        entry = (row["sigma"] * scale, row["id"], row["value"] * scale)
        if key not in constants or entry < constants[key]:
            constants[key] = entry
    return constants


def hyperfine_repump(ground, element, spins, edges, levels, constants):
    """Derive the lower-ground-F to next-to-highest-upper-F D2 repump."""

    result = []
    seen = set()
    for sigma, row_id, value, row, lower, upper, lower_key, upper_key in edges:
        species = row["species"]
        spin = spins.get(species)
        if not (spin and lower.F and upper.F and ground.multiplicity == 2 and
                (lower.L, lower.J, upper.L, upper.J) == ("S", "1/2", "P", "3/2")
                and diagram_key(replace(lower, F=None), ground, element) ==
                diagram_key(ground, ground, element)):
            continue
        I = Fraction(spin)
        if I < 1 or Fraction(lower.F) != I + Fraction(1, 2) or Fraction(upper.F) != I + Fraction(3, 2):
            continue
        base_l = diagram_key(replace(lower, F=None), ground, element)
        base_u = diagram_key(replace(upper, F=None), ground, element)
        needed = [(species, base_l, "a"), (species, base_u, "a"), (species, base_u, "b")]
        if any(key not in constants for key in needed) or (species, upper_key) not in levels:
            continue
        fl, fu = str(I - Fraction(1, 2)), str(I + Fraction(1, 2))
        lo = replace(lower, F=fl, label=f"{ground.label} F={fl}", qualifier=None)
        hi = replace(upper, F=fu, label=f"{upper.n}P{upper.J} F={fu}", qualifier=None)
        lk, uk = diagram_key(lo, ground, element), diagram_key(hi, ground, element)
        if (species, lk, uk) in seen or any(
            e[3]["species"] == species and {e[6], e[7]} == {lk, uk} for e in edges
        ):
            continue
        seen.add((species, lk, uk))
        (s_a, id_a, a), (s_au, id_au, au), (s_b, id_b, b) = [constants[k] for k in needed]

        def shift(J, F):
            K = F * (F + 1) - I * (I + 1) - J * (J + 1)
            return (3 * K * (K + 1) / 4 - I * (I + 1) * J * (J + 1)) / (
                2 * I * (2 * I - 1) * J * (2 * J - 1)
            )

        j = Fraction(3, 2)
        delta_b = float(shift(j, Fraction(fu)) - shift(j, Fraction(upper.F)))
        delta_a = float(Fraction(fu) + 1)
        upper_shift = -delta_a * au + delta_b * b
        lower_shift = -float(I + Fraction(1, 2)) * a
        ground_energy = levels[(species, lower_key)][2]
        upper_energy = levels[species, upper_key][2]
        low_energy = max(0, ground_energy + lower_shift)
        high_energy = upper_energy + upper_shift
        inputs = [row_id, id_a, id_au, id_b]
        levels.setdefault((species, lk), (s_a, id_a, low_energy, lo, inputs))
        upper_sigma = hypot(sigma, delta_a * s_au, delta_b * s_b)
        levels.setdefault((species, uk), (upper_sigma, row_id, high_energy, hi, inputs))
        result.append((species, lk, uk, value + upper_shift - lower_shift,
                       hypot(upper_sigma, float(I + Fraction(1, 2)) * s_a), inputs))
    return result


def build_diagram(element, rows, parsed, ground, ground_id, nuclear, ground_n):
    ground_key = diagram_key(ground, ground, element)
    species_set = {r["species"] for r in rows if diagram_species(r, element)}
    suffix = element[len(species_parts(element)[0]):]
    spins = {r["isotope"] + suffix: r["spin"]["value"]
             for r in nuclear if r.get("spin")}
    levels = {(species, ground_key): (0, ground_id, 0, ground, [ground_id]) for species in species_set}
    constants = hyperfine_constants(rows, parsed, ground, element)
    edges = []
    rydberg_links = []
    anchors = []
    limits = []
    series = defaultdict(list)
    for row in rows:
        if not diagram_species(row, element):
            continue
        quantity = row["quantity"]
        if quantity not in PHOTON_QUANTITIES:
            continue
        pair = photon_number(row["value"], row["sigma"], row["unit"], row.get("convention"))
        if not pair:
            continue
        value, sigma = pair
        identifier, species = row["id"], row["species"]
        states = parsed[identifier]
        keys = [diagram_key(s, ground, element) for s in states]
        if quantity == "ionization_energy":
            if value > 0 and (not states or keys[0] == ground_key or
                              states[0] and (states[0].qualifier == "limit" or
                              diagram_key(replace(states[0], F=None), ground, element) == ground_key)):
                limits.append((sigma, identifier, value, species))
        elif quantity == "level_energy" and len(states) == 1 and value >= 0:
            state = states[0]
            if is_rydberg(state, ground_n):
                series[species, state_key(state, series=True)].append(
                    (sigma, identifier, value, state, species))
            elif keys[0]:
                anchors.append((species, keys[0], (sigma, identifier, value, state, [identifier])))
        elif quantity in TRANSITION_QUANTITIES and len(states) == 2 and all(keys) and value != 0:
            if any(is_rydberg(s, ground_n) for s in states):
                if quantity == "transition_frequency" and value > 0:
                    if not is_rydberg(states[0], ground_n):
                        rydberg_links.append((species, keys[0], states[1], value, sigma, identifier))
                continue
            if keys[0] == keys[1]:
                continue
            lo, hi = states
            lk, uk = keys
            if value < 0 and "final state" in (row.get("convention") or "").lower():
                lo, hi, lk, uk, value = hi, lo, uk, lk, -value
            if value < 0:
                continue
            edges.append((sigma, identifier, value, row, lo, hi, lk, uk))
            low_centroid = diagram_key(replace(lo, F=None), ground, element)
            if low_centroid == ground_key and quantity == "transition_frequency":
                origin, origin_sigma = 0, 0
                origin_ids = []
                if lo.F is not None:
                    constant = constants.get((species, ground_key, "a"))
                    spin = spins.get(species)
                    if constant and spin and ground.J == "1/2":
                        I, F, J = Fraction(spin), Fraction(lo.F), Fraction(1, 2)
                        k = (F * (F + 1) - I * (I + 1) - J * (J + 1)) / 2
                        s_a, id_a, a = constant
                        baseline = -(I + 1) / 2 if a >= 0 else I / 2
                        origin = float(k - baseline) * a
                        origin_sigma = abs(float(k - baseline)) * s_a
                        origin_ids = [id_a]
                    anchors.append((species, lk, (origin_sigma, identifier, origin, lo,
                                                  [identifier, *origin_ids])))
                anchors.append((species, uk, (hypot(sigma, origin_sigma), identifier,
                                              origin + value, hi, [identifier, *origin_ids])))
    for species, key, entry in anchors:
        lookup = species, key
        if lookup not in levels or entry[:2] < levels[lookup][:2]:
            levels[lookup] = entry

    # Extend only to unanchored levels, following measured links within one isotope.
    adjacency = defaultdict(list)
    for sigma, identifier, value, row, lo, hi, lk, uk in edges:
        if row["quantity"] != "transition_frequency":
            continue
        species = row["species"]
        adjacency[species, lk].append((uk, hi, value, sigma, identifier))
        adjacency[species, uk].append((lk, lo, -value, sigma, identifier))
    queue = []
    order = 0

    def enqueue(species, key, entry):
        nonlocal order
        sigma, _, value, _, ids = entry
        for other, state, delta, edge_sigma, edge_id in adjacency[species, key]:
            if (species, other) not in levels and value + delta > 0:
                order += 1
                heapq.heappush(queue, (hypot(sigma, edge_sigma), edge_id, order, species, other,
                                       value + delta, state, ids + [edge_id]))

    for (species, key), entry in sorted(levels.items(), key=lambda item: (item[0][0], repr(item[0][1]))):
        enqueue(species, key, entry)
    while queue:
        sigma, identifier, _, species, key, value, state, ids = heapq.heappop(queue)
        if (species, key) not in levels:
            levels[species, key] = (sigma, identifier, value, state, ids)
            enqueue(species, key, levels[species, key])

    edges.sort(key=lambda edge: edge[:2])
    repumps = hyperfine_repump(ground, element, spins, edges, levels, constants)
    for species, key, state, delta, sigma, identifier in rydberg_links:
        if anchor := levels.get((species, key)):
            series[species, state_key(state, series=True)].append(
                (hypot(sigma, anchor[0]), identifier, anchor[2] + delta, state, species))

    def level_identity(species, key, state):
        return (species if state.F is not None else None), key

    best_levels = {}
    for (species, key), entry in sorted(levels.items(), key=lambda item: (item[1][:2], item[0][0])):
        best_levels.setdefault(level_identity(species, key, entry[3]), (*entry, species))
    if not best_levels:
        best_levels[None, ground_key] = (0, ground_id, 0, ground, [ground_id], element)
    level_ids = {key: i for i, key in enumerate(sorted(
        best_levels, key=lambda k: (best_levels[k][2], best_levels[k][3].label, repr(k))), start=1)}
    diagram_levels = [
        {"id": level_ids[key], "state": as_state(state), "energy_cm-1": value,
         "uncertainty_cm-1": sigma, "row_id": identifier, "row_ids": ids, "species": species}
        for key in level_ids for sigma, identifier, value, state, ids, species in [best_levels[key]]
    ]
    measured_edges = {}
    for sigma, identifier, value, row, lo, hi, lk, uk in edges:
        species = row["species"]
        if (species, lk) not in levels or (species, uk) not in levels:
            continue
        key = (level_ids[level_identity(species, lk, lo)], level_ids[level_identity(species, uk, hi)])
        key = tuple(sorted(key))
        measured_edges.setdefault(key, (value, sigma, identifier, species))
    transitions = [
        {"lower_level": lower, "upper_level": upper, "wavelength_nm": 1e7 / value,
         "uncertainty_nm": 1e7 * sigma / value**2, "row_id": identifier,
         "row_ids": [identifier], "species": species}
        for (lower, upper), (value, sigma, identifier, species) in measured_edges.items()
    ]
    for species, low, high, value, sigma, ids in repumps:
        transitions.append({"lower_level": level_ids[species, low], "upper_level": level_ids[species, high],
                            "wavelength_nm": 1e7 / value, "uncertainty_nm": 1e7 * sigma / value**2,
                            "row_id": ids[0], "row_ids": ids, "species": species, "kind": "derived"})
    transitions.sort(key=lambda t: (t["lower_level"], t["upper_level"], t["wavelength_nm"]))
    limit = None
    if limits:
        sigma, identifier, value, species = min(limits)
        limit = {"row_id": identifier, "energy_cm-1": value, "uncertainty_cm-1": sigma, "species": species}
    rydberg = []
    for members in series.values():
        best = {}
        for sigma, identifier, value, state, species in sorted(members, key=lambda member: member[:2]):
            best.setdefault((state.n, state.nu), {
                "state": as_state(state), "energy_cm-1": value, "uncertainty_cm-1": sigma,
                "row_id": identifier,
            })
        ordered = sorted(best.values(), key=lambda entry: entry["energy_cm-1"])
        rydberg.append({"species": members[0][-1], "series_label": series_label(members[0][-2]),
                        "members": ordered})
    rydberg.sort(key=lambda group: (group["species"], group["series_label"]))
    return {"levels": diagram_levels, "transitions": transitions, "ionization_limit": limit,
            "rydberg_series": rydberg}


def series_label(state, *, strip=True, rydberg_n=None):
    if state.components:
        joiner = {"pair": " + ", "transition": " → ", "alternatives": " / "}[state.relation]
        return joiner.join(series_label(member, strip=strip, rydberg_n=rydberg_n)
                           for member in state.components)
    if rydberg_n is not None:
        strip = strip and is_rydberg(state, rydberg_n)
    if not strip:
        return state.label
    if state.nu is not None:
        return re.sub(r"((?:nu|ν)(?:_Fc\s*=\s*[\d/]+)?\s*=\s*)[\d.]+", r"\1ν", state.label)
    if not state.configuration:
        return state.label
    shells = state.configuration
    config = "".join(
        (str(sh.n) if sh.n is not None and i != len(shells) - 1 else "n")
        + sh.orbital + (str(sh.occupation) if sh.occupation != 1 else "")
        for i, sh in enumerate(shells)
    )
    term = (str(state.multiplicity or "") + (state.L or "")
            + (f"[{state.K}]" if state.K else "") + (state.J or ""))
    f = f"F={state.F}" if state.F else ""
    prefix = state.isotope or state.core
    return " ".join(filter(None, (prefix, config, term, f, state.qualifier)))


def card_row(row, alternates, parsed, source_numbers, scores):
    number = source_numbers[source_key(row)]
    result = {
        "id": row["id"], "quantity": row["quantity"], "species": row["species"], "kind": row["kind"],
        "states": [as_state(s, label) for s, label in zip(parsed, row["states"])],
        "display_label": " → ".join(row["states"]),
        "value": row["value"], "uncertainty": row["sigma"], "unit": row["unit"],
        "printed": row["printed"], "uncertainty_printed": row.get("sigma_printed"),
        "conditions": row.get("conditions"), "convention": row.get("convention"), "source_number": number,
        "alternates": [
            {"id": other["id"], "value": other["value"], "uncertainty": other["sigma"],
             "unit": other["unit"], "convention": other.get("convention"),
             "source_number": source_numbers[source_key(other)]}
            for other in alternates
        ],
        "fugu": fugu_block(scores.get(row["id"])),
    }
    if row["quantity"].removeprefix("other:") in SECTIONS["isotope_shifts"]:
        result["isotope_pair"] = isotope_pair(row)
    return result


def groups_for(entries, parsed, ground_n, rydberg):
    groups = defaultdict(list)
    for row, original in entries:
        states = parsed[row["id"]]
        quantity = row["quantity"]
        threshold = ground_n if rydberg else None
        numbers = [s.nu if s.nu is not None else s.n for state in states for s in leaves(state)
                   if (not rydberg or is_rydberg(s, ground_n)) and (s.n is not None or s.nu is not None)]
        if not numbers and not rydberg:
            continue
        series = tuple(state_key(s, series=True, rydberg_n=threshold) if s else text_key(label)
                       for s, label in zip(states, original["states"]))
        dimension, value, _ = comparable_number(
            quantity, row["value"], row["uncertainty"], row["unit"], row["convention"])
        groups[row["species"], quantity, series, component(original), dimension].append(
            (row, value, numbers))
    result = []
    for (species, quantity, _, _, dimension), members in groups.items():
        n_values = {n for _, _, ns in members for n in ns}
        if not rydberg and (len(members) < 2 or len(n_values) < 2):
            continue
        members.sort(key=lambda item: (min(item[2], default=inf), item[0]["id"]))
        first = members[0][0]
        label = " → ".join(
            series_label(s, rydberg_n=ground_n if rydberg else None) if s else fallback["label"]
            for s, fallback in zip(parsed[first["id"]], first["states"])
        )
        common_unit = all(row["unit"] == first["unit"] for row, *_ in members)
        unit = first["unit"] if common_unit else dimension
        values = [row["value"] if common_unit else value for row, value, _ in members]
        calculated = [row["fugu"] for row, *_ in members if row["fugu"]["value"] is not None]
        fugu_units = {fugu["unit"] for fugu in calculated}
        fugu_unit = next(iter(fugu_units)) if len(fugu_units) == 1 else dimension
        fugu_values = []
        for fugu in calculated:
            if len(fugu_units) == 1:
                fugu_values.append(fugu["value"])
            else:
                domain, value, _ = comparable_number(quantity, fugu["value"], 0, fugu["unit"])
                if domain == dimension:
                    fugu_values.append(value)
        result.append({
            "species": species, "quantity": quantity, "series_label": label,
            "n_range": [min(n_values), max(n_values)] if n_values else None,
            "count": len(members), "value_range": [min(values), max(values)], "unit": unit,
            "source_numbers": sorted({number for row, *_ in members for number in (
                row["source_number"], *(a["source_number"] for a in row["alternates"]))}),
            "member_ids": [row["id"] for row, *_ in members],
            "fugu_count": len(calculated),
            "fugu_range": [min(fugu_values), max(fugu_values)] if fugu_values else None,
            "fugu_unit": fugu_unit if fugu_values else None,
            "priority_rank": min(row["priority_rank"] for row, *_ in members),
        })
    return sorted(result, key=lambda group: (group["series_label"], group["species"],
                                              group["quantity"], group["member_ids"]))


def isotope_grid(entries, parsed):
    columns = Counter()
    lines = {}
    for row, original in entries:
        column = isotope_column(original)
        columns[column] += 1
        key = tuple(state_key(s) if s else text_key(label)
                    for s, label in zip(parsed[row["id"]], original["states"]))
        line = lines.setdefault(key, {"display_label": row["display_label"], "cells": defaultdict(list)})
        line["cells"][column].append(row["id"])
    isotopes = sorted(columns, key=lambda column: (-columns[column], column))
    rows = []
    for line in lines.values():
        cells = line["cells"]
        count = sum(map(len, cells.values()))
        rows.append({"display_label": line["display_label"], "count": count,
                     "cells": [cells.get(isotope, []) for isotope in isotopes]})
    rows.sort(key=lambda row: (-row["count"], row["display_label"]))
    return {"isotopes": isotopes, "lines": rows}


def rank_rows(entries):
    def precision(entry):
        row, _ = entry
        _, value, sigma = comparable_number(
            row["quantity"], row["value"], row["uncertainty"], row["unit"], row["convention"])
        return (sigma / abs(value) if value else (0 if sigma == 0 else inf), row["id"])

    for rank, (row, _) in enumerate(sorted(entries, key=precision), start=1):
        row["priority_rank"] = rank


def build_card(element, rows, scores, nuclear, freeze, file_hash=None):
    symbol, charge, _ = species_parts(element)
    name, z, n, valence = ELEMENTS[symbol]
    parsed = {row["id"]: tuple(parse_state(label, ground_n=n) for label in row["states"]) for row in rows}
    ground, ground_id = ground_state(rows, parsed, n, valence - charge, element)
    isotopes, atomic_weight = isotope_facts(nuclear, z)
    deduped = deduplicate(rows, parsed)
    eligible = [row for row in rows if selected_reference(row)]
    sources = {}
    for row in sorted(eligible, key=lambda r: (source_key(r), r["source"]["citation"])):
        sources.setdefault(source_key(row), row["source"])
    source_numbers = {key: number for number, key in enumerate(sources, start=1)}
    diagram = build_diagram(element, eligible, parsed, ground, ground_id, nuclear, n)
    energies = {diagram_key(parse_state(entry["state"]["label"], ground_n=n), ground, element):
                entry["energy_cm-1"] for entry in diagram["levels"]}
    energies.update({
        diagram_key(parse_state(member["state"]["label"], ground_n=n), ground, element):
        member["energy_cm-1"]
        for group in diagram["rydberg_series"] for member in group["members"] if member["state"]["n"]
    })
    energies.pop(None, None)

    def energy_order(entry):
        row, _ = entry
        states = [s for state in parsed[row["id"]] for s in leaves(state)]
        known = [energies[key] for s in states if (key := diagram_key(s, ground, element)) in energies]
        return max(known, default=inf), row["display_label"], row["species"], row["id"]

    by_section = defaultdict(list)
    score_by_id = preferred_scores(scores)
    for row, alternatives in deduped:
        states = parsed[row["id"]]
        section = section_for(row["quantity"], states, n)
        by_section[section].append(
            (card_row(row, alternatives, states, source_numbers, score_by_id), row))

    sections = []
    for section in SECTIONS:
        if not (entries := by_section.get(section)):
            continue
        rank_rows(entries)
        entries.sort(key=energy_order)
        groups = groups_for(entries, parsed, n, section == "rydberg")
        data = {"id": section, "groups": groups}
        if section != "rydberg":
            data["rows"] = [row for row, _ in entries]
        if section == "isotope_shifts":
            data["grid"] = isotope_grid(entries, parsed)
        sections.append(data)
    other = by_section.get(None, [])
    rank_rows(other)
    parsed_count, total_count, unparsed = coverage(rows, ground_n=n)
    return {
        "schema_version": 1, "freeze_id": freeze, "database_sha256": file_hash,
        "header": {"symbol": symbol, "name": name, "Z": z, "charge": charge, "species": element,
                   "isotopes": isotopes, "standard_atomic_weight": atomic_weight,
                   "ground_state": as_state(ground), "ground_row_id": ground_id,
                   "value_count": len(deduped), "paper_count": len(sources)},
        "sections": sections,
        "other_rows": [row for row, _ in sorted(other, key=energy_order)],
        "diagram": diagram,
        "sources": [{"number": source_numbers[key], "citation": src["citation"],
                     "identifier": src.get("identifier")} for key, src in sources.items()],
        "label_coverage": {"parsed_rows": parsed_count, "total_rows": total_count,
                           "unparsed_patterns": unparsed},
    }


def build_cards(database=DATABASE, nuclear_path=NUCLEAR, scores_dir=None):
    manifest = read_json(database / "MANIFEST.json")
    nuclear = read_json(nuclear_path)
    score_root = Path(scores_dir) if scores_dir is not None else database
    cards = {}
    for filename, metadata in sorted(manifest["files"].items()):
        data = read_json(database / filename)
        element = data["element"]
        scores = read_json(score_root / f"{element}.scores.json")["scores"]
        cards[element] = build_card(element, data["rows"], scores, nuclear, manifest["frozen"],
                                    metadata["sha256"])
    return cards


def write_cards(output: Path, scores_dir: Path | None = None):
    cards = build_cards(scores_dir=scores_dir)
    output.mkdir(parents=True, exist_ok=True)
    for element, card in cards.items():
        (output / f"{element}.card.json").write_text(
            json.dumps(card, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    return cards


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    write_cards(parser.parse_args().output)
