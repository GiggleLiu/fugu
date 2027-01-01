#!/usr/bin/env python3
"""Overlay measured energies on the catalog using the frozen database rows."""

from __future__ import annotations

import argparse
from collections import defaultdict
from copy import deepcopy
from functools import cache
from math import hypot, isfinite
from pathlib import Path
import json
import re
from tempfile import NamedTemporaryFile

if __package__:
    from .ground_truth_map import (
        CENTROID, ION_TERM_N, ORBITALS, Unreviewed, catalog_energy_value, exact_state, metadata, source_paper,
    )
else:
    from ground_truth_map import (
        CENTROID, ION_TERM_N, ORBITALS, Unreviewed, catalog_energy_value, exact_state, metadata, source_paper,
    )


ROOT = Path(__file__).resolve().parents[1]
ANCHOR_QUANTITIES = {"level_energy", "transition_frequency"}
QUANTITIES = ANCHOR_QUANTITIES | {"ionization_energy", "quantum_defect"}
NOT_STATED = "refused: not stated"
FIXED = "fixed_n_minus_delta0"
ITERATIVE = "iterative_n_star"
SPECIES = re.compile(r"(\d+)?([A-Z][a-z]?\+?)")
HYPERFINE = re.compile(r"\bF\s*'?\s*=\s*(\d+(?:/2)?)", re.I)
NUMBER = r"[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?"
COEFFICIENT = r"(?:delta|mu|d)_?\^?\(?([0-9]+)\)?"


class Refusal(ValueError):
    def __init__(self, reason, detail="", **audit):
        self.reason = reason
        self.detail = detail
        self.audit = audit


@cache
def constant(name):
    source = (ROOT / "crates/fugu-core/src/constants.rs").read_text()
    return float(re.search(rf"^pub const {name}: f64 = ([\d.eE_+-]+);", source, re.M)[1])


def cm_to_ghz():
    return constant("CM_TO_GHZ")


def convert(value, unit, target="cm^-1"):
    """Convert a database value or standard uncertainty using the Rust CODATA values."""
    if target == "dimensionless":
        if unit in (None, "", "dimensionless", "1"):
            return value
        if power := re.fullmatch(r"x?10\^([+-]?\d+)", unit):
            return value * 10 ** int(power[1])
    elif target == "MHz":
        return convert(value, unit) * (cm_to_ghz() * 1000)
    elif target == "cm^-1":
        if unit in {"cm^-1", "cm-1", "cm⁻¹"}:
            return value
        if unit in {"m^-1", "m-1"}:
            return value / 100
        ghz = {"Hz": 1e-9, "kHz": 1e-6, "MHz": 1e-3, "GHz": 1, "THz": 1e3, "2π THz": 1e3}
        if unit in ghz:
            return value * ghz[unit] / cm_to_ghz()
        if unit == "eV":
            return value * constant("E_CHARGE_SI") / (constant("H_SI") * cm_to_ghz() * 1e9)
    raise Refusal("unsupported unit", repr(unit))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, contents):
    if path.exists() and path.read_text(encoding="utf-8") == contents:
        return
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(contents)
    try:
        temporary.chmod(path.stat().st_mode & 0o777 if path.exists() else 0o644)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def bare_species(species):
    return SPECIES.fullmatch(species)[2]


def isotope_refusal(row, atom, nuclear):
    mass, element = SPECIES.fullmatch(row["species"]).groups()
    if mass:
        if row["species"] != atom["species"]:
            raise Refusal("different isotope", row["species"])
        return
    isotopes = [
        entry for entry in nuclear
        if bare_species(entry["isotope"]) == element.removesuffix("+")
        and entry.get("abundance_percent") is not None
        and float(entry["abundance_percent"]["value"]) > 0
    ]
    if (len(isotopes) == 1 and float(isotopes[0]["abundance_percent"]["value"]) > 99
            and isotopes[0]["isotope"] == atom["species"].removesuffix("+")):
        return
    raise Refusal(NOT_STATED, "isotope")


def eligible(row, cannot_judge):
    if row["id"] in cannot_judge:
        raise Refusal("cannot judge", cannot_judge[row["id"]])
    if row["kind"] != "measured" and not (
        row["quantity"] not in ANCHOR_QUANTITIES and row["kind"] == "derived"
        and row.get("theory_input") is False
    ):
        raise Refusal("not measurement-only" if row["quantity"] not in ANCHOR_QUANTITIES
                      else "anchor is not measured")
    sigma = row["sigma"]
    if sigma is None or not isfinite(sigma) or sigma <= 0:
        raise Refusal("no uncertainty")
    if re.search(r"theory input|unresolved discrepancy|which .* (?:correct|intended)\?", metadata(row)):
        raise Refusal("ambiguous source metadata")


def state_label(label, family, species=None, source=None):
    """Parse an explicitly named level, allowing parity notation, unique S terms, and ion terms."""
    label = re.sub(r"(?<=[A-Z])[°o](?=\d)", "", label.strip())
    if family != "divalent":
        if re.fullmatch(r"\d+s", label, re.I):
            label += "1/2"
        elif species and source and (term := re.fullmatch(r"2?([SPDFGHIK])(\d+/2)", label)):
            if (n := ION_TERM_N.get((species, source), {}).get(term[1])) is not None:
                label = f"{n}{term[1]}{term[2]}"
    try:
        return exact_state(label, family)
    except Unreviewed:
        return None


def anchor_table(atom):
    if atom["class"] == "divalent":
        return atom.get("mqdt", {}).get("low_n_levels_cm", {})
    return atom.get("quantum_defects", {}).get("low_n_anchors", {})


def ground_state(atom):
    # The ground configuration is the lowest n among the catalog's S ground terms.
    suffix = "_1S0" if atom["class"] == "divalent" else "S1/2"
    terms = [term for term in anchor_table(atom) if re.fullmatch(r"\d+" + suffix, term)]
    return min(terms, key=lambda term: int(term.removesuffix(suffix)), default=None)


def hyperfine_parent(label):
    return re.sub(r"\s*\(?F\s*'?\s*=\s*\d+(?:/2)?\)?", "", label, flags=re.I)


def explicit_centroid(text):
    # An unresolved line is not necessarily a centre of gravity.
    return CENTROID.search(text) and re.search(
        r"cent(?:ers?|res?) of (?:gravity|mass)|\bcentroids?\b|hyperfine-free|hyperfine-averaged",
        text, re.I,
    ) and not re.search(r"not stated|infer(?:red|ence)|assum(?:ed|ing)|unresolved discrepancy", text, re.I)


def nuclear_spin(atom):
    return atom["nuclear_spin_I"]["value"]


def ionization(row, atom, ground):
    labels = row["states"]
    text = metadata(row)
    label = labels[0] if labels else ""
    source = row.get("source", {}).get("identifier")
    parent = state_label(hyperfine_parent(label), atom["class"], row["species"], source)
    if any(HYPERFINE.search(end) for end in labels[1:]):
        raise Refusal("different reference level", "resolved ionic threshold")
    if not ground or parent != ground:
        raise Refusal("different reference level" if parent else NOT_STATED, "ground reference level")

    # A stated J=0 electronic ground term is unsplit, as is the ground term for I=0.
    component = HYPERFINE.search(label)
    if not component and (
        explicit_centroid(f"{label} {text}") or not nuclear_spin(atom) or ground.endswith("_1S0")
    ):
        return 0.0, 0.0

    if not component:
        match = re.search(r"(?:relative to|referenced to|from) (?:the )?([^;,.]+)", text)
        if match and "not stated" not in text:
            component = HYPERFINE.search(match[1])
    interval = atom.get("ground_hfs_GHz")
    if not component or not interval or not ground.endswith("S1/2"):
        raise Refusal(NOT_STATED, "ground hyperfine centroid or named F level and interval")
    numerator, _, denominator = component[1].partition("/")
    f = int(numerator) / int(denominator or 1)
    i = nuclear_spin(atom)
    if i <= 0 or f not in (i + 0.5, i - 0.5) or not interval["value"]:
        raise Refusal("different reference level", "incompatible ground hyperfine assignment")
    # The signed interval is E(F=I+1/2)-E(F=I-1/2). The centroid is weighted by 2F+1.
    weight = i / (2 * i + 1) if f > i else -(i + 1) / (2 * i + 1)
    return (weight * convert(interval["value"], interval["unit"]),
            abs(weight) * convert(interval.get("uncertainty") or 0, interval["unit"]))


def anchor_state(row, atom, ground):
    labels = [hyperfine_parent(s) for s in row["states"]]
    source = row.get("source", {}).get("identifier")
    states = [state_label(label, atom["class"], row["species"], source) for label in labels]
    if row["quantity"] == "level_energy" and len(states) == 1:
        return states[0]
    if row["quantity"] == "transition_frequency" and len(states) == 2:
        if ground in states and None in states:
            raise Refusal(NOT_STATED, "excited anchor level")
        return next((state for state in states if state and state != ground
                     and state in anchor_table(atom)), None)
    if not any(states):
        raise Refusal(NOT_STATED, "anchor level")
    return None


def anchor(row, atom, ground, upper):
    text = metadata(row)
    labels = row["states"]
    if any(HYPERFINE.search(label) for label in labels) or re.search(
        r"\b[mM](?:_?[FJ])?\s*=|half the frequency|each of the two photons", " ".join(labels) + " " + text,
        re.I,
    ):
        raise Refusal("different reference level", "resolved component or partial interval")
    source = row.get("source", {}).get("identifier")
    if row["quantity"] == "level_energy":
        # An excitation energy must explicitly name the ground zero.
        match = re.search(
            r"(?:above|relative to|referenced to|from) (?:the )?([^.;]+)", text,
        )
        zero = match[1] if match else ""
        named_ground = re.sub(r"\s+(?:ground(?:[- ]state| level)?|hyperfine.*)$", "", zero)
        if not ground or not (
            re.search(r"\bground(?:[- ](?:state|level)|\b)", zero)
            or state_label(named_ground, atom["class"], row["species"], source) == ground
        ):
            raise Refusal(NOT_STATED, "ground energy zero")
    elif ground not in [state_label(label, atom["class"], row["species"], source) for label in labels]:
        raise Refusal("different reference level", "transition does not name the ground endpoint")
    if nuclear_spin(atom) and not explicit_centroid(text + " " + " ".join(labels)):
        if atom["class"] != "divalent" or not (ground.endswith("0") and upper.endswith("0")):
            raise Refusal(NOT_STATED, "hyperfine centroid of the excitation")
    if row["value"] < 0:
        raise Refusal("different reference level", "negative excitation energy")


def series_label(label):
    """Read an explicit n-series label, with resolved j or LSJ."""
    if match := re.fullmatch(rf"n\s*([{ORBITALS}])\s*(\d+)/2(?:\s+series)?(?:\s*\([^)]*\))?", label, re.I):
        orbital, twice_j = match.groups()
        if abs(int(twice_j) - 2 * ORBITALS.index(orbital.upper())) == 1:
            return f"{orbital.upper()}{twice_j}/2"
    if match := re.fullmatch(rf"\d+s\s*n([{ORBITALS}])\s+([13])([{ORBITALS}])(\d+)", label, re.I):
        orbital, mult, term, j = match.groups()
        if orbital.upper() == term.upper():
            return f"{mult}{term.upper()}{j}"
    return None


def ritz_model(text):
    """Read the stated Ritz convention and map coefficient subscripts to powers."""
    formula = re.sub(r"\s+", "", text.lower()).replace("−", "-")
    den = r"\(n-(delta_?0|d0|mu_?0|delta\(n\)|mu\(n\))\)"
    conventions = {
        ITERATIVE if name.endswith("(n)") else FIXED
        for name in re.findall(rf"/{den}\^", formula)
    }
    if not conventions:
        conventions = {name for name in (FIXED, ITERATIVE) if name in formula}
    if len(conventions) > 1:
        raise Refusal(NOT_STATED, "unique Ritz denominator")
    if re.search(
        rf"/\(n-(?:(?:delta|mu|d)_?[1-9]\d*|{NUMBER})\)\^", formula,
    ):
        raise Refusal("unsupported Ritz convention")
    powers = re.findall(rf"{COEFFICIENT}/{den}\^(\d+)", formula)
    for name, denominator, exponent in re.findall(rf"(t(?:_?n)?)=1/{den}\^(\d+)", formula):
        terms = re.findall(rf"{COEFFICIENT}{name}(?:\^(\d+))?(?![\w^])", formula)
        powers.extend((subscript, denominator, str(int(exponent) * int(power or "1")))
                      for subscript, power in terms)
    if not conventions or (not powers and not re.search(
        rf"(?:delta|mu)\(n\)=(?:delta_?0|mu_?0|d0)(?:$|\()", formula,
    )):
        raise Refusal(NOT_STATED, "supported Ritz denominator and coefficient powers")
    orders = {"0": 0, **{name: int(power) for name, _, power in powers}}
    if len(orders) != 1 + len(set(powers)) or set(orders.values()) != set(range(0, max(orders.values()) + 1, 2)):
        raise Refusal(NOT_STATED, "complete Ritz expansion")
    if "..." in formula or "…" in formula:
        raise Refusal(NOT_STATED, "last fitted Ritz order")
    return conventions.pop(), orders


def order_label(row, orders):
    pattern = rf"\b{COEFFICIENT}(?![\w/])"
    labels = " ".join(row["states"])
    locator = row["source"].get("locator") or ""
    subscripts = set(re.findall(pattern, labels, re.I) + re.findall(pattern, locator, re.I))
    if not subscripts:
        raise Refusal(NOT_STATED, "coefficient order")
    if len(subscripts) != 1 or not subscripts <= orders.keys():
        raise Refusal(NOT_STATED, "unambiguous coefficient order")
    return orders[subscripts.pop()]


def fit_range(row, series):
    fields = [row.get("conditions") or "", row.get("note") or "", row["source"].get("locator") or ""]
    ranges = set()
    for text in fields:
        # A source may give separate limits for nS and nD in one field.
        for match in re.finditer(r"(?:\bn\s*=\s*)?(\d+)\s*[-–]\s*(\d+)\s*\(n([spdfghik])\)", text, re.I):
            if series.startswith(match[3].upper()):
                ranges.add((int(match[1]), int(match[2])))
        if ranges:
            continue
        labeled = r"\bn\s*=\s*(\d+)\s*[-–]\s*(\d+)"
        added = re.search(rf"{labeled}\s+plus\b[^;]*?{labeled}", text, re.I)
        if added:
            low, high = sorted((tuple(map(int, added.groups()[:2])), tuple(map(int, added.groups()[2:]))))
            if low[1] + 1 >= high[0]:
                ranges.add((low[0], max(low[1], high[1])))
                continue
        for pattern in (r"\b(\d+)\s*(?:<=|≤)\s*n\s*(?:<=|≤)\s*(\d+)", labeled):
            ranges.update(tuple(map(int, m)) for m in re.findall(pattern, text, re.I))
    if not ranges:
        for text in fields:
            for pattern in (r"\b(\d+)\s*(?:<=|≤)\s*n\b", r"\bn\s*(?:>=|≥)\s*(\d+)"):
                ranges.update((int(n), None) for n in re.findall(pattern, text, re.I))
    return ranges


def fit_constant(text, names):
    pattern = (rf"(?:{names})\s*=\s*(?P<printed>"
               rf"(?P<number>{NUMBER}(?: \d{{3}})*(?:\.\d+)?)(?:\((?P<sigma>\d+)\))?"
               rf"\s*(?P<unit>cm\^?-1|m\^?-1|[kMGT]?Hz|eV))")
    match = re.search(pattern, text, re.I)
    if match:
        number = match["number"].replace(" ", "")
        sigma, unit = match["sigma"], match["unit"]
        resolution = 10 ** -len(number.partition(".")[2])
        return {"printed": match["printed"], "value": convert(float(number), unit),
                "uncertainty": convert(int(sigma) * resolution, unit) if sigma else None}
    return None


def ritz_nu(n, coefficients, convention):
    d0 = coefficients[0]
    base = n - d0
    nu = base
    for _ in range(16):
        if nu <= 0:
            break
        defect = d0 + sum(value / nu**power for power, value in coefficients.items() if power)
        next_nu = n - defect
        if next_nu > 0 and (convention == FIXED or abs(next_nu - nu) < 1e-13):
            return next_nu
        nu = next_nu
    raise Refusal("invalid Ritz evaluation", f"no positive effective quantum number at n={n}")


def series_constants(group, atom, ip_rows, fit_thresholds, series, n_min, n_max, convention):
    """Compare the excitation energies implied by the fit and catalog constants."""
    rows = [row for row, *_ in group]
    text = " ".join(row.get(field) or "" for row in rows for field in ("convention", "note", "conditions"))
    rydberg = fit_constant(text, r"\bR(?:_[\w]+|y\*?)?")
    threshold = fit_constant(text, r"\b(?:E_I(?:/hc)?|E_?ion|E_inf|I6s)")
    paper = source_paper(rows[0])
    matching = [entry for entry in ip_rows if source_paper(entry[0]) == paper]
    stated_threshold = None
    if threshold:
        # Link a database row only when it describes the threshold named by the fit.
        matching = [entry for entry in matching
                    if abs(convert(entry[0]["value"], entry[0]["unit"]) - threshold["value"])
                    <= max(threshold["uncertainty"] or 0, entry[2])]
    else:
        series_rows = [row for row in fit_thresholds if source_paper(row) == paper
                       and series in ionization_fit_series(row)
                       and (n_min, n_max) in fit_range(row, series)]
        if len(series_rows) == 1:
            stated_threshold = series_rows[0]
            matching = [entry for entry in matching if entry[0] is stated_threshold]
        elif not re.search(r"\bfit together with E_I\b", text, re.I):
            matching = []
    companion = matching[0] if len(matching) == 1 else None
    if companion:
        row, value, sigma = companion
        if threshold:
            threshold["value"] += value - convert(row["value"], row["unit"])
        else:
            threshold = {"printed": row["printed"], "value": value, "uncertainty": sigma}
    elif stated_threshold:
        row = stated_threshold
        # The series-specific result is available even when its row cannot set
        # the catalog's global threshold.
        value = convert(row["value"], row["unit"])
        sigma = convert(row["sigma"], row["unit"]) if row["sigma"] is not None else None
        threshold = {"printed": row["printed"], "value": value, "uncertainty": sigma}

    catalog = {key: atom[key]["value"] for key in ("Ip_cm", "R_mu_cm")}
    paper_ip = threshold["value"] if threshold else catalog["Ip_cm"]
    paper_r = rydberg["value"] if rydberg else catalog["R_mu_cm"]
    z_net = int(atom.get("z_net", 2 if atom["class"] == "ion" else 1))
    z2 = z_net * z_net
    coefficients = {order: value for _, order, value, _, _ in group}
    sigma_d0 = group[0][3]
    if n_min > n_max:
        raise Refusal("invalid fit range", f"n={n_min}–{n_max}")
    ratios = []
    for n in range(n_min, n_max + 1):
        nu = ritz_nu(n, coefficients, convention)
        # Subtract the terms separately to resolve small shifts of the excitation.
        shift = (paper_ip - catalog["Ip_cm"]) - z2 * (paper_r - catalog["R_mu_cm"]) / nu**2
        tolerance = 2 * z2 * paper_r * sigma_d0 / nu**3
        ratios.append((n, abs(shift) / tolerance))
    worst_n, max_ratio = max(ratios, key=lambda point: point[1])
    audit = {"paper": {"Ip_cm": threshold, "R_mu_cm": rydberg}, "catalog": catalog,
             "n_min": n_min, "n_max": n_max, "worst_n": worst_n, "max_ratio": max_ratio}
    if max_ratio > 1:
        raise Refusal("fit constants shift level beyond uncertainty",
                      f"ratio {max_ratio:.6g} at n={worst_n}", fit_constants=audit)
    return companion, audit


def datum(row, value, sigma):
    return {"value": value, "uncertainty": sigma,
            "source": row.get("origin") or row["source"]["citation"], "row": row["id"]}


def observation(row, value, sigma, old, unit, **extra):
    scale = 1 / convert(1, row["unit"], unit)
    return {
        "row": row["id"], "paper": list(source_paper(row)), "printed": row["printed"], "unit": row["unit"],
        "sigma_printed": row.get("sigma_printed"), "value": value, "uncertainty": sigma,
        "scale": scale,
        "catalog_unit": unit, "old_value": old, "old_minus_new": old - value if old is not None else None,
        "old_minus_new_mhz": convert(old - value, unit, "MHz") if old is not None and unit == "cm^-1" else None,
        **extra,
    }


def quotes_measurement(row, primary):
    if row is primary or any(row[key] != primary[key] for key in ("species", "quantity", "states")):
        return False
    citation = primary["source"]["citation"]
    if row.get("origin") == citation:
        return True
    attribution = re.search(
        r"\b(?:value|frequency) is attributed [^;]*?\(([\w'-]+) et al\. (\d{4})\)",
        row.get("note") or "", re.I,
    )
    return bool(attribution and re.match(rf"{re.escape(attribution[1])}\b", citation, re.I)
                and re.search(rf"\b{attribution[2]}\b", citation))


def ionization_fit_series(row):
    """Extract series named in the row's own statement of the ionization fit."""
    if row.get("origin"):
        return []
    series = set()
    for sentence in re.split(r";|(?<=\.)\s", (row.get("note") or "") + "; " + (row.get("conditions") or "")):
        if not re.search(r"\bfit(?:s|ted)?\b", sentence, re.I):
            continue
        series.update(match.upper() for match in re.findall(
            rf"\bn([{ORBITALS}](?:\d+/2)?)\b", sentence, re.I,
        ))
        series.update(re.findall(rf"\b[13][{ORBITALS}]\d+\b", sentence))
    return sorted(series)


def original(atom, item):
    family, _, key = item.partition("/")
    if family == "Ip_cm":
        return atom["Ip_cm"]
    if family == "anchor":
        return anchor_table(atom)[key]
    qd = atom["quantum_defects"]
    return {"values": qd["series"][key], "meta": qd["series_meta"][key]}


def replace(atom, item, value):
    family, _, key = item.partition("/")
    if family == "Ip_cm":
        atom["Ip_cm"] = value
    elif family == "anchor":
        anchor_table(atom)[key] = value
    else:
        qd = atom["quantum_defects"]
        qd["series"][key] = value["values"]
        qd["series_meta"][key] = value["meta"]


def build(catalog, rows, *, nuclear=(), cannot_judge=None, previous=None, blocked=None):
    """Return the overlaid catalog and a deterministic audit record."""
    cannot_judge = cannot_judge or {}
    blocked = blocked or {}
    atoms = {atom["species"]: atom for atom in catalog["species"]}
    previous = previous or {}
    originals = {}
    for entry in [*previous.get("ports", []), *previous.get("restored", [])]:
        replace(atoms[entry["species"]], entry["item"], entry["original"])
        originals[entry["species"], entry["item"]] = entry["original"]

    for entry in previous.get("rebased_anchors", []):
        replace(atoms[entry["species"]], entry["item"], entry["original"])

    by_element = defaultdict(list)
    for row in rows:
        if row["quantity"] in QUANTITIES:
            by_element[bare_species(row["species"])].append(row)
    record = {"schema_version": 1, "ports": [], "refusals": [], "rebased_anchors": []}

    for species, atom in atoms.items():
        ground = ground_state(atom)
        qd = atom.get("quantum_defects", {})
        candidates = defaultdict(list)
        coefficients = defaultdict(list)
        ip_rows = []
        fit_thresholds = []

        def refuse(row, item, reason, detail="", **audit):
            record["refusals"].append({"species": species, "item": item,
                                       "row": row["id"], "reason": reason, "detail": detail, **audit})

        def port(item, new, data, aliases=(), **audit):
            entry = {"species": species, "item": item,
                     "original": deepcopy(original(atom, item)), "data": data, **audit}
            if aliases:
                entry["aliases"] = aliases
            record["ports"].append(entry)
            replace(atom, item, new)

        for row in sorted(by_element[bare_species(species)], key=lambda row: row["id"]):
            quantity = row["quantity"]
            if quantity in ANCHOR_QUANTITIES:
                if not anchor_table(atom):
                    continue
                try:
                    key = anchor_state(row, atom, ground)
                except Refusal as exc:
                    if row["species"] in (species, bare_species(species)):
                        refuse(row, "anchor", exc.reason, exc.detail)
                    continue
                if key is None or key == ground or key not in anchor_table(atom):
                    continue  # The build only replaces existing, non-ground anchors.
                item = f"anchor/{key}"
            elif quantity == "quantum_defect":
                names = {key for label in row["states"] if (key := series_label(label))}
                key = next(iter(names)) if len(names) == 1 else None
                item = f"series/{key}" if key else "series"
            else:
                item = "Ip_cm"
            try:
                isotope_refusal(row, atom, nuclear)
                if quantity == "ionization_energy" and not any(HYPERFINE.search(label) for label in row["states"]):
                    fit_thresholds.append(row)
                eligible(row, cannot_judge)
                if quantity == "quantum_defect":
                    if key is None:
                        raise Refusal(NOT_STATED, "series with resolved j or term")
                    if key not in qd.get("series", {}):
                        raise Refusal("no existing Ritz series")
                    if any(HYPERFINE.search(label) for label in row["states"]):
                        raise Refusal("different reference level", "hyperfine series")
                    convention, orders = ritz_model(row.get("convention") or row.get("note") or "")
                    order = order_label(row, orders)
                    unit = "dimensionless"
                else:
                    unit = "cm^-1"
                if row["unit"] == "2π THz" and not re.search(r"omega/2π|ordinary frequency", metadata(row)):
                    raise Refusal(NOT_STATED, "frequency or angular frequency")
                value, sigma = (convert(row[field], row["unit"], unit) for field in ("value", "sigma"))
                if quantity == "ionization_energy":
                    offset, offset_sigma = ionization(row, atom, ground)
                    candidate = (row, value + offset, hypot(sigma, offset_sigma))
                    ip_rows.append(candidate)
                    if (species, item) in blocked:
                        raise Refusal("gate reverted", blocked[species, item])
                    candidates[item].append(candidate)
                elif quantity in ANCHOR_QUANTITIES:
                    anchor(row, atom, ground, key)
                    if (species, item) in blocked:
                        raise Refusal("gate reverted", blocked[species, item])
                    candidates[item].append((row, value, sigma))
                else:
                    # Distinct fits from the same paper must also have the same stated formula.
                    model = (convention, row.get("convention") or row.get("note"), row.get("conditions"))
                    coefficients[item, source_paper(row), model].append((row, order, value, sigma, set(orders.values())))
            except Refusal as exc:
                refuse(row, item, exc.reason, exc.detail)

        old_ip = atom["Ip_cm"]["value"]
        ported_anchors = set()
        for item, options in sorted(candidates.items()):
            minimum = min(option[2] for option in options)
            tied = [option for option in options if option[2] == minimum]
            primary = [option for option in tied
                       if all(other is option or quotes_measurement(other[0], option[0]) for other in tied)]
            if len(primary) != 1:
                for row, _, sigma in options:
                    refuse(row, item, "tied minimum uncertainty" if sigma == minimum else "higher uncertainty")
                continue
            winner, value, sigma = primary[0]
            aliases = []
            for row, _, _ in options:
                if quotes_measurement(row, winner):
                    aliases.append(row["id"])
                    refuse(row, item, "quotes selected measurement")
                elif row is not winner:
                    refuse(row, item, "higher uncertainty")
            if item.startswith("anchor/") and atom["class"] != "divalent":
                ported_anchors.add(item.removeprefix("anchor/"))
                ip = atom["Ip_cm"]
                value = ip["value"] - value
                sigma = hypot(sigma, ip.get("uncertainty") or 0)
            new = datum(winner, value, sigma)
            extra = {}
            if item == "Ip_cm":
                new["unit"] = "cm^-1"
                extra = {
                    "offset": convert(value, "cm^-1", "MHz") / convert(1, winner["unit"], "MHz")
                    - winner["value"],
                    "fit_series": ionization_fit_series(winner),
                }
            old = catalog_energy_value(original(atom, item))
            port(item, new, [observation(winner, value, sigma, old, "cm^-1", **extra)], aliases)

        new_ip = atom["Ip_cm"]["value"]
        if atom["class"] != "divalent" and new_ip != old_ip:
            for key, binding in sorted(anchor_table(atom).items()):
                if key in ported_anchors:
                    continue
                excitation = old_ip - catalog_energy_value(binding)
                value = new_ip - excitation
                revised = {**binding, "value": value} if isinstance(binding, dict) else [value, binding[1]]
                item = f"anchor/{key}"
                record["rebased_anchors"].append({
                    "species": species, "item": item, "original": binding,
                    "excitation_cm": excitation, "binding_cm": value,
                })
                replace(atom, item, revised)

        complete = defaultdict(list)
        for (item, _, (convention, _, _)), group in coefficients.items():
            key = item.partition("/")[2]
            rows_in_fit = [entry[0] for entry in group]
            try:
                orders = [entry[1] for entry in group]
                if set(orders) != group[0][4] or len(orders) != len(set(orders)):
                    raise Refusal("incomplete series" if len(set(orders)) == len(orders) else "ambiguous fit",
                                  "each fitted order must have exactly one eligible row in this model")
                ranges = set().union(*(fit_range(row, key) for row in rows_in_fit))
                ranges = {(n, end) for n, end in ranges if end is not None
                          or not any(n == start and stop is not None for start, stop in ranges)}
                if len(ranges) > 1:
                    raise Refusal("ambiguous fit", "multiple fitted n ranges")
                fitted = next(iter(ranges), None)
                n_min, n_max = fitted or (qd["series_meta"][key]["n_min"], None)
                group = sorted(group, key=lambda entry: entry[1])
                companion, audit = series_constants(
                    group, atom, ip_rows, fit_thresholds, key, n_min,
                    n_max if n_max is not None else n_min + 60, convention,
                )
                if (species, item) in blocked:
                    raise Refusal("gate reverted", blocked[species, item], fit_constants=audit)
                complete[item].append((group, fitted, companion, convention, audit))
            except Refusal as exc:
                for row in rows_in_fit:
                    refuse(row, item, exc.reason, exc.detail, **exc.audit)

        for item, options in sorted(complete.items()):
            options.sort(key=lambda fit: fit[0][0][3])
            group, fitted, companion, convention, audit = options[0]
            tied = len(options) > 1 and options[1][0][0][3] == group[0][3]
            for other, _, _, _, other_audit in options[0 if tied else 1:]:
                for row, *_ in other:
                    refuse(row, item, "higher leading uncertainty" if other[0][3] > group[0][3]
                           else "tied minimum leading uncertainty", fit_constants=other_audit)
            if tied:
                continue
            old = original(atom, item)
            values, data = [], []
            for row, order, value, sigma, _ in group:
                values.append(datum(row, value, sigma))
                index = order // 2
                old_value = catalog_energy_value(old["values"][index]) if index < len(old["values"]) else None
                data.append(observation(row, value, sigma, old_value, "dimensionless", order=order))
            meta = {**old["meta"], "source": "measured", "convention": convention,
                    "citation": values[0]["source"]}
            meta.pop("n_max", None)
            if fitted:
                meta["n_min"], n_max = fitted
                if n_max is not None:
                    meta["n_max"] = n_max
            if companion:
                row, value, sigma = companion
                data.append(observation(row, value, sigma, meta.get("threshold_cm"), "cm^-1", role="fit threshold"))
                meta["threshold_cm"], meta["threshold_unc_cm"] = value, sigma
                meta["fit_threshold"] = datum(row, value, sigma)
            port(item, {"values": values, "meta": meta}, data, fit_constants=audit)

    active = {(entry["species"], entry["item"]) for entry in record["ports"]}
    record["restored"] = [
        {"species": species, "item": item, "original": value}
        for (species, item), value in sorted(originals.items())
        if (species, item) not in active
    ]
    return catalog, record


def encode(document):
    return json.dumps(document, indent=2, ensure_ascii=False) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check catalog and provenance without writing")
    parser.add_argument("--root", type=Path, default=ROOT, help="Repository or fixture root")
    args = parser.parse_args()
    db = args.root / "benchmarks/ground_truth"
    source = args.root / "atoms/sources"
    canonical = source / "canonical_db.json"
    provenance = source / "energy_provenance.json"
    refused = source / "energy_port_refused.json"
    manifest = read(db / "MANIFEST.json")
    rows = [row for file in sorted(manifest["files"]) for row in read(db / file)["rows"]]
    catalog, record = build(
        read(canonical), rows, nuclear=read(args.root / "atoms/nuclear.json"),
        cannot_judge=read(db / "known_disagreements.json")["cannot_judge"],
        previous=read(provenance) if provenance.exists() else None,
        blocked={(item["species"], item["item"]): item["reason"]
                 for item in read(refused)["refusals"]} if refused.exists() else None,
    )
    # Write the originals first, so a restart can restore them even if publication
    # stops between the two replacements.
    outputs = {provenance: encode(record), canonical: encode(catalog)}
    if args.check:
        stale = [path.name for path, contents in outputs.items()
                 if not path.exists() or path.read_text(encoding="utf-8") != contents]
        if stale:
            parser.exit(1, "Out of sync: " + ", ".join(stale) + "\n")
    else:
        for path, contents in outputs.items():
            write(path, contents)
    print(f"{'Checked' if args.check else 'Built'} {len(record['ports'])} energy ports"
          f" and {len(record['refusals'])} refusals")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
