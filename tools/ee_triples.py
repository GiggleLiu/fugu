"""Compare odd J=1 excitation energies in one fugu dcb --cc --triples JSON report."""

import argparse
import json
import math
from pathlib import Path

HA_TO_CM = 2 * 109_737.315_681_60  # crates/fugu/src/constants.rs
TERMS = ("1P1", "3P1")


def number(value, name):
    if type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError(f"missing or invalid {name}")
    return value


def references(atom):
    mqdt = atom["mqdt"]
    levels = mqdt["low_n_levels_cm"]

    def energy(key):
        entry = levels[key]
        return number(entry["value"] if isinstance(entry, dict) else entry, key)

    ground, = [key for key in levels if key.endswith("_1S0") and energy(key) == 0]
    prefix = ground.removesuffix("1S0")
    energies = {term: energy(prefix + term) for term in TERMS}
    dipoles = {term: abs(number(mqdt["low_n_e1_au"][f"{ground}-{prefix}{term}"], term))
               for term in TERMS}
    if min(energies.values()) <= 0 or energies["1P1"] == energies["3P1"]:
        raise ValueError("expected positive, distinct catalog P energies")
    return energies, dipoles


def comparison(base, shift, reference):
    corrected = number(base + shift, "corrected energy")
    return {"ccsd_cm": base, "triples_shift_cm": shift, "ccsd_plus_triples_cm": corrected,
            "catalog_cm": reference, "ccsd_error_cm": base - reference,
            "ccsd_plus_triples_error_cm": corrected - reference,
            "ccsd_error_percent": 100 * (base - reference) / reference,
            "ccsd_plus_triples_error_percent": 100 * (corrected - reference) / reference}


def diagnose(report, atom):
    if report["sector_kind"] != "ClosedShellEe" or report["method"] != ["ccsd"]:
        raise ValueError("expected a closed-shell EE CCSD report")
    if (report["ion_charge"] != 0 or report["z"] != atom["Z"]["value"]
            or report["mass_number"] != round(atom["mass_amu"]["value"])):
        raise ValueError("report does not match the neutral catalog isotope")
    energies, dipoles = references(atom)
    states = [s for s in report["states"] if s["j"] == 1 and s["parity"] == 1]
    if (len(states) != 2 or len({s["label"] for s in states}) != 2
            or len({s["root_index"] for s in states}) != 2
            or any(not s["label"] or type(s["root_index"]) is not int for s in states)):
        raise ValueError("need exactly two distinct odd J=1 roots")
    roots = []
    for state in states:
        label = state["label"]
        methods = state.get("field_methods") or {}
        if (state["method"] != ["ee_eom_ccsd"]
                or methods.get("energy_cm", state["method"]) != ["ee_eom_ccsd"]
                or methods.get("triples_shift_cm") != ["ee_eom_ccsd_triples"]):
            raise ValueError(f"{label} requires unshifted EE-EOM-CCSD and a separate --triples shift")
        base = number(state["energy_cm"], "energy_cm")
        shift = number(state.get("triples_shift_cm"), "triples_shift_cm")
        energy_au = number(state["energy_au"], "energy_au")
        if base <= 0 or not math.isclose(base, energy_au * HA_TO_CM, rel_tol=1e-12):
            raise ValueError(f"{label} inconsistent unshifted energy")
        lines = [line for line in report["transitions"] if line["lower"] == "1S0"
                 and line["upper"] == label and line["multipole"] == "E1"]
        if len(lines) != 1 or lines[0]["units"] != "e a0":
            raise ValueError(f"{label} requires one ground-state E1 line in e a0")
        line = lines[0]
        if not math.isclose(base, number(line["omega_cm"], "omega_cm"), rel_tol=1e-12):
            raise ValueError(f"{label} ground E1 energy disagrees with unshifted root")
        g = number(state.get("g_j"), "g_j")
        d = abs(number(line["reduced_me"], "reduced_me"))
        root = {"label": label, "ccsd_g_j": g, "ccsd_abs_e1_au": d, "ccsd_cm": base,
                "triples_shift_cm": shift, "ccsd_plus_triples_cm": base + shift}
        roots.append(root)
    result = {"species": atom["species"], "l_max": report["l_max"], "n_fno": report["n_fno"],
              "active_core_electrons": report["active_core_electrons"], "roots": roots}
    # Classify using the calculated g factors and relative line strengths.
    # The catalog E1 amplitudes are comparison targets, never classifiers.
    triplet, singlet = sorted(roots, key=lambda root: root["ccsd_abs_e1_au"])
    if (triplet["ccsd_abs_e1_au"] == singlet["ccsd_abs_e1_au"]
            or abs(singlet["ccsd_g_j"] - 1.0) >= 0.25
            or abs(triplet["ccsd_g_j"] - 1.5) >= 0.25):
        return dict(result, assignment="ambiguous", reason="Landé g and E1 do not uniquely agree")
    # Keep the original identities even when the additive shifts reverse the ordering.
    result["assignment"] = "provisional"
    for term, root in zip(TERMS, (singlet, triplet)):
        reference = dipoles[term]
        magnitude = root["ccsd_abs_e1_au"]
        result[term] = dict(comparison(root["ccsd_cm"], root["triples_shift_cm"], energies[term]),
                            label=root["label"], catalog_abs_e1_au=reference,
                            ccsd_abs_e1_au=magnitude,
                            ccsd_e1_error_percent=100 * (magnitude / reference - 1) if reference else None)
    result["singlet_minus_triplet"] = comparison(
        singlet["ccsd_cm"] - triplet["ccsd_cm"],
        singlet["triples_shift_cm"] - triplet["triples_shift_cm"],
        energies["1P1"] - energies["3P1"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("atom", type=Path, help="matching atoms/<isotope>.json")
    args = parser.parse_args()
    try:
        result = diagnose(json.loads(args.report.read_text()), json.loads(args.atom.read_text()))
        print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, KeyError, TypeError, ValueError, AttributeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
