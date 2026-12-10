#!/usr/bin/env python3
"""Write ARC and PairInteraction comparison cells beside frozen ground-truth mappings."""

from __future__ import annotations

import argparse
import csv
import datetime as dt
from dataclasses import dataclass
from decimal import Decimal
from functools import cache
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
import json
import math
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import tempfile

# Permit both direct script invocation and imports by the offline tests.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.compare_baselines import (
    CM_PER_EV, LOOKUP_TOL_CM, PROTOCOL, ROOT, TOOLS, _converge, _quiet,
)
from tools.ground_truth_map import (
    A0_M, ELEMENTARY_CHARGE_C, HZ_PER_WAVENUMBER, HZ_PER_GHZ, HZ_PER_MHZ, ORBITALS,
    PLANCK_J_S, SPEED_OF_LIGHT_M_S,
)

CM_TO_GHZ = HZ_PER_WAVENUMBER / HZ_PER_GHZ
TABLE_LOOKUP = "table lookup"
TOTAL_LIFETIME_FIELDS = ("tau_total_us", "tau_total_with_pi_us")
COMPARISON_NOTES = {
    ("lifetime", "tau_total_with_pi_us"):
        "the temperature matches, but direct blackbody photoionization is not covered",
}
DISTRIBUTIONS = {"arc": "ARC-Alkali-Rydberg-Calculator", "pairinteraction": "pairinteraction"}
COMPARISON_PROTOCOL = {
    **{key: PROTOCOL[key] for key in ("API", "Convergence", "Unsupported", "Table lookups")},
    "Reference units": "use the reviewed mapping's unit scale, sign and printed frequency offset",
    "State assignment": "match the mapped labels and check the isotope at the reference precision",
    "PairInteraction LS terms": "Sr88 SQDT for explicit singlet and triplet labels",
    "PairInteraction MQDT": "unique state within 0.25 cm^-1 of the fugu level at the same n, l and J (or allowed F); "
    "for effective-n labels, use the same l and F, nu within 0.01, and energy within 0.01 cm^-1",
    "Lifetime": "match temperature and note when direct blackbody photoionization is absent, "
    "including any basis convergence failure on those finite estimates",
    "Scoring": "comparison cells only display (value - reference) / reference sigma",
}

ARC_ATOMS = {
    "1H": "Hydrogen", "6Li": "Lithium6", "7Li": "Lithium7", "23Na": "Sodium",
    "39K": "Potassium39", "40K": "Potassium40", "41K": "Potassium41",
    "85Rb": "Rubidium85", "87Rb": "Rubidium87", "133Cs": "Caesium",
    "40Ca": "Calcium40", "88Sr": "Strontium88", "174Yb": "Ytterbium174",
}
ARC_DIVALENT_TABLES = {"40Ca": "ca_level_data.csv", "88Sr": "sr_level_data.csv",
                      "174Yb": "yb_level_data.csv"}
PI_ATOMS = {
    "1H": "H", "6Li": "Li", "7Li": "Li", "23Na": "Na",
    "39K": "K", "40K": "K", "41K": "K", "85Rb": "Rb", "87Rb": "Rb", "133Cs": "Cs",
    "88Sr+": "Sr88_ion", "88Sr": "Sr88_sqdt",
    "171Yb": "Yb171_mqdt", "173Yb": "Yb173_mqdt", "174Yb": "Yb174_mqdt",
}
# The measured 1S–2S interval identifies H; the D lines identify Li-7 and K-39.
# Na and Cs each have one stable isotope. The Rb D lines give no consistent assignment.
PI_ALKALI_ISOTOPE = {"H": "1H", "Li": "7Li", "Na": "23Na", "K": "39K", "Rb": None, "Cs": "133Cs"}
PI_YB_NUCLEAR_SPIN = {"171Yb": 0.5, "173Yb": 2.5, "174Yb": 0}
MQDT_LS_TOL_CM = 0.25
MQDT_HYPERFINE_TOL_CM = 0.01
MQDT_NU_TOL = 0.01
SR_NON_E1_DECAYS = {
    "4_1D2": "the Sr I 4_1D2 total requires intercombination and E2 decay channels",
    "5_3P0": "this Sr I clock lifetime requires hyperfine-induced decay",
    "5_3P1": "this Sr I lifetime requires intercombination decay",
    "5_3P2": "this Sr I metastable lifetime requires non-E1 decay channels",
}


class Unavailable(Exception):
    """The public API cannot supply the matched quantity."""


class Unconverged(Unavailable):
    """The largest basis returned a finite estimate outside the convergence tolerance."""

    def __init__(self, value, basis):
        super().__init__(f"basis did not converge to 1/10 of the printed precision by {basis}")
        self.value = value
        self.basis = basis


@dataclass(frozen=True)
class State:
    n: int | None
    l: int
    j: float
    s: int | None = None
    nu: float | None = None

    @property
    def nlj(self):
        return self.n, self.l, self.j

    @property
    def spin(self):
        return {} if self.s is None else {"s": self.s}

    @property
    def label(self):
        orbital = ORBITALS[self.l]
        if self.nu is not None:
            return f"{self.nu}_{orbital}_F{int(2 * self.j)}/2"
        return f"{self.n}_{2 * self.s + 1}{orbital}{int(self.j)}"


def state(label):
    match = re.fullmatch(r"(\d+)([SPDFGHIK])(\d+)/2", label)
    if match:
        return State(int(match[1]), ORBITALS.index(match[2]), int(match[3]) / 2)
    match = re.fullmatch(r"(\d+)_([13])([SPDFGHIK])(\d+)", label)
    if match:
        return State(int(match[1]), ORBITALS.index(match[3]), int(match[4]), (int(match[2]) - 1) // 2)
    match = re.fullmatch(r"(\d+\.\d+)_([SPDFGHIK])_F(\d+)/2", label)
    if match:
        return State(None, ORBITALS.index(match[2]), int(match[3]) / 2, nu=float(match[1]))
    raise Unavailable("state label is unsupported")


def displayed_step(row):
    """Read the place of the last printed digit in the row's own unit."""
    printed = row["printed"].replace("−", "-")
    match = re.match(r"^[\s|]*([+-]?[\d ,]+(?:\.\d+(?: \d+)*)?(?:[eE][+-]?\d+)?)", printed)
    if not match:
        raise Unavailable("cannot determine the reference's displayed precision")
    number = Decimal(match[1].replace(" ", "").replace(",", ""))
    return float(Decimal(10) ** number.as_tuple().exponent)


def converged(compute, sizes, row, scale, basis):
    values = []

    def at(size):
        value = float(compute(size))
        if not math.isfinite(value):
            raise Unavailable("basis calculation returned a nonfinite value")
        values.append(value)
        return value

    tolerance = displayed_step(row) / (10 * abs(scale))
    value, size = _converge(at, sizes, tolerance)
    if abs(values[-1] - values[-2]) >= tolerance:
        raise Unconverged(value, basis(size))
    return value, basis(size)


class Arc:
    def __init__(self, module):
        self.module = module
        self.calculations = None

    @cache
    def atom(self, species):
        name = ARC_ATOMS.get(species)
        factory = getattr(self.module, name, None) if name else None
        if factory is None:
            raise Unavailable(f"no verified ARC model for isotope {species}")
        return _quiet(factory)

    def calculation(self, name):
        if self.calculations is None:
            self.calculations = import_module("arc.calculations_atom_single")
        return getattr(self.calculations, name)

    @cache
    def energy(self, species, st):
        atom = self.atom(species)
        energy = float(_quiet(atom.getEnergy, *st.nlj, **st.spin)) * CM_PER_EV
        stored = self.stored_terms(species).get(st)
        if stored is not None:
            term = energy + float(atom.ionisationEnergy) * CM_PER_EV
            if abs(term - stored) < LOOKUP_TOL_CM:
                return energy, TABLE_LOOKUP
        return energy, "ARC getEnergy (shipped levels/quantum defects)"

    @cache
    def stored_terms(self, species):
        """Use ARC's shipped level files to establish lookup provenance."""
        atom = self.atom(species)
        divalent = species in ARC_DIVALENT_TABLES
        name = ARC_DIVALENT_TABLES.get(species) if divalent else getattr(atom, "levelDataFromNIST", None)
        if not name:
            return {}
        data = Path(getattr(atom, "dataFolder", Path.home() / ".arc-data")) / name
        if not data.is_file():
            return {}
        lines = data.read_text(encoding="utf-8").splitlines()
        levels = {}
        if divalent:
            for n, l, s, j, term, *_ in csv.reader(lines):
                levels[State(int(n), int(l), float(j), int(s))] = float(term)
        else:
            orbit = None
            for fields in csv.reader(lines, delimiter="|"):
                if len(fields) < 4:
                    continue
                config, _, j, term = [field.strip() for field in fields[:4]]
                if config:
                    orbit = re.search(r"(\d+)([spdfghik])$", config, re.I)
                if orbit and re.fullmatch(r"\d+/2", j) and re.fullmatch(r"\d+(?:\.\d+)?", term):
                    st = State(int(orbit[1]), ORBITALS.index(orbit[2].upper()), int(j[:-2]) / 2)
                    levels[st] = float(term) * CM_PER_EV
        return levels

    @cache
    def ground(self, species, st):
        atom = self.atom(species)
        return self.energy(species, State(atom.groundStateN, 0, 0.5 if st.s is None else 0,
                                          None if st.s is None else 0))[0]

    def threshold(self, species):
        return float(self.atom(species).ionisationEnergy) * CM_PER_EV, TABLE_LOOKUP

    def binding(self, species, st):
        energy, basis = self.energy(species, st)
        return -energy, basis

    def electronic_g(self, species, st):
        atom = self.atom(species)
        if st.s is not None:
            raise Unavailable("ARC fine-structure gJ is not verified for LS-mixed terms")
        return atom.getLandegjExact(st.l, st.j), "ARC getLandegjExact (electronic gJ)"

    @cache
    def dipole(self, species, first, second):
        atom = self.atom(species)
        same_spin(first, second)
        args = (*first.nlj, *second.nlj)
        value = abs(float(_quiet(atom.getReducedMatrixElementJ, *args, **first.spin)))
        literature = getattr(atom, "getLiteratureDME", None)
        # The baseline verifies the lookup API and normalization for alkali DME.
        lookup = first.s is None and literature is not None and _quiet(literature, *args)[0] != 0
        return value, TABLE_LOOKUP if lookup else "ARC getReducedMatrixElementJ (symmetric)"

    def partial_rate(self, species, upper, lower):
        same_spin(upper, lower)
        atom = self.atom(species)
        value = _quiet(atom.getTransitionRate, *upper.nlj, *lower.nlj, temperature=0, **upper.spin)
        return value, "ARC getTransitionRate T=0 K"

    def lifetime(self, species, st, temp, row, scale):
        atom = self.atom(species)
        if temp == 0:
            value = _quiet(atom.getStateLifetime, *st.nlj, temperature=0, **st.spin)
            return value * 1e6, "ARC getStateLifetime T=0 K"

        def at(nmax):
            return _quiet(atom.getStateLifetime, *st.nlj, temperature=temp,
                          includeLevelsUpTo=nmax, **st.spin) * 1e6

        return converged(at, [st.n + dn for dn in (9, 19, 29, 39)], row, scale,
                         lambda n: f"ARC getStateLifetime T={temp:g} K, bound–bound nmax={n}")

    def polarizability(self, species, st, component, row, scale):
        atom = self.atom(species)
        if st.s is not None:
            raise Unavailable("ARC DynamicPolarizability is verified here for alkali fine structure only")

        def at(nmax):
            pol = self.calculation("DynamicPolarizability")(atom, *st.nlj)
            pol.defineBasis(atom.groundStateN, nmax)
            result = _quiet(pol.getPolarizability, 1.0, units="a.u.")
            return result[0] + result[3] if component == "scalar" else result[2]

        return converged(at, [st.n + dn for dn in (15, 25, 35, 50)], row, scale,
                         lambda n: f"ARC DynamicPolarizability {component}, 1 m, nmax={n}")

    def stark(self, species, st, mj, row, scale):
        atom = self.atom(species)
        if st.s is not None:
            raise Unavailable("ARC StarkMap basis is verified here for alkali fine structure only")
        import numpy as np

        def at(dn):
            sm = self.calculation("StarkMap")(atom)
            _quiet(sm.defineBasis, *st.nlj, mj, st.n - dn, st.n + dn, 20, Bz=0, progressOutput=False)
            _quiet(sm.diagonalise, np.linspace(0.0, 50.0, 11), progressOutput=False)
            return _quiet(sm.getPolarizability, showPlot=False, minStateContribution=0.9)

        return converged(at, [4, 6, 8, 10], row, scale,
                         lambda dn: f"ARC StarkMap n={st.n}±{dn}, lmax=20, E≤0.5 V/cm")


class PairInteraction:
    def __init__(self, module, database, *, fugu=None):
        self.module = module
        self.database = database
        self.fugu = fugu

    @cache
    def model(self, species):
        if species not in PI_ATOMS:
            raise Unavailable("no PairInteraction table for this species")
        model = PI_ATOMS[species]
        if getattr(self.database, "download_missing", True) is False:
            tables = self.database.database_dir / "tables"
            if not any(tables.glob(f"{model}_v*/states.parquet")):
                raise Unavailable("table not downloaded")
        return model

    def check_isotope(self, row, entry):
        cmd = entry["cmd"]
        command = cmd[0]
        species = cmd[2] if command == "atom" else cmd[1]
        model = self.model(species)
        if model not in PI_ALKALI_ISOTOPE:
            return
        isotope = PI_ALKALI_ISOTOPE[model]
        if isotope is not None and species != isotope:
            raise Unavailable(f"table describes {isotope}")
        if model != "Rb":
            return
        sigma = row.get("sigma") or 0
        if command == "transition":
            # Bound the measured D-line shifts (~78 MHz) and the ARC 5S–nF shifts
            # (~193 MHz) by 0.2 GHz, in the mapping's native frequency unit.
            if entry["value"] != "frequency_ghz" or 0.2 * abs(entry["scale"]) > sigma / 10:
                raise Unavailable("table isotope is ambiguous at this precision")
        elif command == "forster":
            # The isotope-specific ARC defects for this series differ by less than 30 Hz.
            if 0.01 * abs(entry["scale"]) > sigma / 10:  # raw_value supplies MHz
                raise Unavailable("table isotope is ambiguous at this precision")
        elif command == "lifetime" and 1e-4 * abs(row["value"]) > sigma / 10:
            # Allow 100 ppm, well above the reduced-mass correction to the radiative rates.
            raise Unavailable("table isotope is ambiguous at this precision")

    @cache
    def fugu_energy(self, species, st):
        if self.fugu is None:
            raise Unavailable("fugu is needed to match MQDT states")
        try:
            output = subprocess.run(
                [self.fugu, "level", species, st.label, "--json"], cwd=ROOT,
                capture_output=True, text=True, check=True,
            )
            return float(json.loads(output.stdout)["energy_cm"])
        except (OSError, subprocess.CalledProcessError, ValueError, KeyError) as exc:
            raise Unavailable("fugu level energy unavailable for MQDT matching") from exc

    def mqdt_ket(self, species, st, mj):
        model = self.model(species)
        spin = PI_YB_NUCLEAR_SPIN[species]
        m = spin % 1 if mj is None else mj
        quantum_numbers = {"l": (st.l, st.l), "m": (m, m)}
        tolerance = MQDT_LS_TOL_CM
        if st.nu is not None:
            quantum_numbers.update(f=(st.j, st.j), nu=(st.nu - MQDT_NU_TOL, st.nu + MQDT_NU_TOL))
            tolerance = MQDT_HYPERFINE_TOL_CM
        else:
            quantum_numbers["n"] = (st.n, st.n)
            if spin:
                quantum_numbers["f"] = (abs(st.j - spin), st.j + spin)
            else:
                quantum_numbers["j"] = (st.j, st.j)
        anchor = self.fugu_energy(species, st)
        try:
            basis = self.module.BasisAtom(model, database=self.database, **quantum_numbers)
        except ValueError as exc:
            if str(exc) == "No state found.":
                raise Unavailable("no MQDT state in the quantum number range") from exc
            raise
        matches = [ket for ket in basis.kets if abs(self.energy_cm(ket) - anchor) <= tolerance]
        if not matches:
            raise Unavailable(f"no MQDT state within {tolerance:g} cm^-1")
        if len(matches) > 1:
            raise Unavailable(f"multiple MQDT states within {tolerance:g} cm^-1")
        return matches[0]

    @cache
    def ket(self, species, st, mj=None):
        model = self.model(species)
        if species in PI_YB_NUCLEAR_SPIN:
            return self.mqdt_ket(species, st, mj)
        return self.module.KetAtom(
            species=model, n=st.n, l=st.l, j=st.j,
            m=(0.5 if st.s is None else 0) if mj is None else mj,
            database=self.database, **st.spin,
        )

    @staticmethod
    def energy_cm(ket):
        # Pint's 1/cm conversion in PairInteraction 2.7.0 divides by exact zero.
        return float(ket.get_energy(unit="GHz")) / CM_TO_GHZ

    @cache
    def energy(self, species, st):
        value = self.energy_cm(self.ket(species, st))
        model = self.model(species)
        match = ", matched to fugu level energy" if species in PI_YB_NUCLEAR_SPIN else ""
        return value, f"PairInteraction KetAtom.get_energy ({model}{match})"

    def ground(self, species, st):
        self.model(species)
        if species in PI_YB_NUCLEAR_SPIN:
            # Yb MQDT tabulates term energies above the ground reference.
            return 0.0
        if species == "88Sr" and st.s is not None:
            return self.energy(species, State(5, 0, 0, 0))[0]
        raise Unavailable("PairInteraction ground term is not verified for this mapping")

    def threshold(self, species):
        self.model(species)
        raise Unavailable("no verified PairInteraction first-ionization threshold API")

    def binding(self, species, st):
        self.model(species)
        raise Unavailable("PairInteraction energy origin is not verified against the first ionization limit")

    def electronic_g(self, species, st):
        self.model(species)
        raise Unavailable("no verified PairInteraction electronic Zeeman gJ API")

    @cache
    def dipole(self, species, first, second):
        model = self.model(species)
        same_spin(first, second)
        from sympy.physics.wigner import wigner_3j

        # Choose a common m with nonzero q=0 coupling, independent of the value.
        for twice_m in range(int(2 * min(first.j, second.j)), -1, -2):
            m = twice_m / 2
            w = float(wigner_3j(first.j, 1, second.j, -m, 0, m))
            if w:
                a, b = self.ket(species, first, m), self.ket(species, second, m)
                d = a.get_matrix_element(b, "electric_dipole", q=0, unit="bohr * elementary_charge")
                return abs(float(d) / w), f"PairInteraction {model} q=0 + Wigner–Eckart"
        raise Unavailable("no nonzero Wigner–Eckart divisor for this E1 transition")

    def partial_rate(self, species, upper, lower):
        dipole, basis = self.dipole(species, upper, lower)
        nu = (self.energy(species, upper)[0] - self.energy(species, lower)[0]) * HZ_PER_WAVENUMBER
        # A = omega^3 |d|² / (3 pi epsilon0 hbar c³ (2J_upper+1)).
        e0 = 8.854_187_812_8e-12
        rate = (16 * math.pi**3 * nu**3 * (dipole * ELEMENTARY_CHARGE_C * A0_M)**2
                / (3 * e0 * PLANCK_J_S * SPEED_OF_LIGHT_M_S**3 * (2 * upper.j + 1)))
        return rate, f"{basis} + Einstein A from KetAtom.get_energy"

    def lifetime(self, species, st, temp, row, scale):
        value = self.ket(species, st).get_lifetime(temperature=temp, temperature_unit="K", unit="us")
        return value, f"PairInteraction KetAtom.get_lifetime T={temp:g} K ({self.model(species)})"

    def polarizability(self, species, st, component, row, scale):
        self.model(species)
        raise Unavailable(f"no verified PairInteraction static {component} polarizability API")

    def stark(self, species, st, mj, row, scale):
        model = self.model(species)
        if st.s is not None or st.nu is not None:
            raise Unavailable("no verified PairInteraction LS-resolved Stark branch convention")
        import numpy as np

        target = self.ket(species, st, mj)
        e0 = target.get_energy(unit="MHz")
        fields = [0.1, 0.2, 0.3]  # V/cm, as in compare_baselines

        def at(dn):
            basis = self.module.BasisAtom(model, n=(st.n - dn, st.n + dn), l=(0, 20),
                                          m=(mj, mj), database=self.database)
            systems = [self.module.SystemAtom(basis).set_electric_field([0, 0, f], unit="V/cm")
                       for f in fields]
            self.module.diagonalize(systems)
            alphas = []
            for field, system in zip(fields, systems):
                overlaps = system.get_eigenbasis().get_overlaps(target)
                energy = system.get_eigenenergies(unit="MHz")[int(np.argmax(overlaps))]
                alphas.append(-2 * (energy - e0) / field**2)
            return np.mean(alphas)

        return converged(at, [4, 6, 8, 10], row, scale,
                         lambda dn: f"PairInteraction SystemAtom n={st.n}±{dn}, l≤20, E=0.1–0.3 V/cm")


def same_spin(first, second):
    if first.s != second.s:
        raise Unavailable("no verified intercombination matrix element for these LS labels")


def flag(cmd, name, default=None):
    return cmd[cmd.index(name) + 1] if name in cmd else default


def level_state(cmd, path):
    if cmd[0] == "level":
        return state(cmd[2])
    match = re.match(r"\[n=(\d+)\]\.", path)
    if not match:
        raise Unavailable("series mapping does not select one principal quantum number")
    return State(int(match[1]), int(flag(cmd, "--l")), int(flag(cmd, "--j")), int(flag(cmd, "--s")))


def raw_value(tool, entry, row, scale, *, difference=False):
    """Return the same native quantity as the mapping's fugu output, before conversion."""
    cmd, path = entry["cmd"], entry["value"]
    command, species = cmd[:2]
    leaf = path.rsplit("].", 1)[-1]

    if command == "atom" and leaf == "Ip_cm.value":
        return tool.threshold(cmd[2])
    if command in ("level", "series") and leaf in ("energy_cm", "binding_energy_cm"):
        st = level_state(cmd, path)
        if leaf == "binding_energy_cm" and not difference:
            return tool.binding(species, st)
        energy, basis = tool.energy(species, st)
        if leaf == "energy_cm":
            return (energy if difference else energy - tool.ground(species, st)), basis
        return -energy, basis
    if command == "transition":
        first, second = map(state, cmd[2:4])
        if leaf == "reduced_e1_ea0":
            return tool.dipole(species, first, second)
        if leaf in ("frequency_ghz", "wavelength_nm", "einstein_a_s_inv"):
            e1, basis = tool.energy(species, first)
            e2, other_basis = tool.energy(species, second)
            if basis != other_basis:
                basis = f"{basis}; {other_basis}"
            ghz = abs(e2 - e1) * CM_TO_GHZ
            if leaf == "frequency_ghz":
                return ghz, basis
            if leaf == "wavelength_nm":
                return SPEED_OF_LIGHT_M_S / ghz, basis  # 10^9 nm/m divided by 10^9 Hz/GHz
            if flag(cmd, "--multipole", "e1").lower() == "e1":
                upper, lower = (first, second) if e1 > e2 else (second, first)
                return tool.partial_rate(species, upper, lower)
        raise Unavailable(f"no verified multipole observable matching {leaf}")
    if command == "lifetime":
        st = state(cmd[2])
        temp = float(flag(cmd, "--temp", 0))
        if species in ("87Sr", "88Sr") and cmd[2] in SR_NON_E1_DECAYS:
            raise Unavailable(SR_NON_E1_DECAYS[cmd[2]])
        if leaf not in (*TOTAL_LIFETIME_FIELDS, "tau_radiative_us", "rate_radiative_s_inv") or (
                temp != 0 and leaf not in TOTAL_LIFETIME_FIELDS):
            raise Unavailable("no verified match for the lifetime channels and temperature")
        value, basis = tool.lifetime(species, st, temp, row, scale)
        return (1e6 / value if leaf == "rate_radiative_s_inv" else value), basis
    if command == "pol" and leaf in ("alpha_scalar_au", "alpha_tensor_au"):
        return tool.polarizability(species, state(cmd[2]), leaf.split("_")[1], row, scale)
    if command == "stark" and leaf == "alpha_dc_mhz_per_vcm2":
        st = state(cmd[2])
        mj = flag(cmd, "--mj")
        if mj is None and st.j != 0.5:
            raise Unavailable("no verified matching magnetic projection for DC Stark curvature")
        return tool.stark(species, st, float(mj) if mj is not None else 0.5, row, scale)
    if leaf == "lande_gj" and command in ("zeeman", "level", "series"):
        st = state(cmd[2]) if command == "zeeman" else level_state(cmd, path)
        return tool.electronic_g(species, st)
    if leaf == "lande_gf":
        raise Unavailable("no verified comparison for the same hyperfine gF and state")
    if command == "forster" and leaf == "defect_zero_field_mhz":
        match = re.fullmatch(r"candidates\[state_a=([^&]+)&state_b=([^]]+)\]\.defect_zero_field_mhz", path)
        if match:
            first, second = map(state, match.groups())
            e0, basis = tool.energy(species, state(cmd[2]))
            e1, _ = tool.energy(species, first)
            e2, _ = tool.energy(species, second)
            return (e1 + e2 - 2 * e0) * HZ_PER_WAVENUMBER / HZ_PER_MHZ, basis
    reasons = {
        "tuneout": "no verified hyperfine tune-out or differential optical clock crossing",
        "pair": "no verified same asymptotic C6 branch and geometry",
        "atom": "no verified public access to the same Ritz coefficients and expansion",
    }
    raise Unavailable(reasons.get(command, f"no verified comparison for {command} {path}"))


def annotated_value(tool, entry, row, scale, *, difference):
    note = COMPARISON_NOTES.get((entry["cmd"][0], entry["value"]))
    try:
        value, basis = raw_value(tool, entry, row, scale, difference=difference)
    except Unconverged as exc:
        if note is None:
            raise
        value, basis = exc.value, exc.basis
        note += ". The basis did not converge to 1/10 of the printed precision."
    return value, basis, note


def cell(tool, row, entry):
    try:
        if isinstance(tool, PairInteraction):
            tool.check_isotope(row, entry)
        scale = entry["scale"]
        if entry.get("divide_by"):
            raise Unavailable("no verified matching branching fraction with the same total decay channels")
        minus = entry.get("minus")
        value, basis, note = annotated_value(tool, entry, row, scale, difference=minus is not None)
        notes = [note] if note is not None else []
        if minus is not None:
            other, other_basis, other_note = annotated_value(tool, minus, row, scale, difference=True)
            if other_note is not None and other_note not in notes:
                notes.append(other_note)
            value -= other
            if other_basis != basis:
                basis = f"{basis}; {other_basis}"
        if entry.get("abs"):
            value = abs(value)
        if entry.get("reciprocal"):
            if value <= 0:
                raise Unavailable("reciprocal conversion needs a positive value")
            value = 1 / value
        value = float(scale * value - entry.get("offset", 0))
        if not math.isfinite(value):
            raise Unavailable("tool returned a nonfinite value")
        result = {"value": value, "unit": row["unit"], "basis": basis}
        if notes:
            result["note"] = " ".join(notes)
        return result
    except Unavailable as exc:
        return {"value": None, "reason": str(exc)}
    except Exception as exc:  # A failed comparison must not abort other cells.
        if isinstance(tool, PairInteraction):
            message = str(exc)
            if message.startswith("No tables found for species"):
                return {"value": None, "reason": "table not downloaded"}
            if message.startswith("No state found"):
                return {"value": None, "reason": "state not in table"}
            if message.startswith("The ket is not uniquely specified"):
                return {"value": None, "reason": "state is ambiguous in table"}
        return {"value": None, "reason": "tool calculation failed"}


def build_snapshot(reference, mapping, *, adapters, run_date, versions):
    rows = {row["id"]: row for row in reference["rows"]}
    return {
        "run_date": run_date,
        "python": platform.python_version(),
        "tools": {tool: versions[tool] for tool in TOOLS},
        "protocol": COMPARISON_PROTOCOL,
        "cells": {
            entry["id"]: {tool: cell(adapters[tool], rows[entry["row"]], entry) for tool in TOOLS}
            for entry in sorted(mapping["mappings"], key=lambda entry: entry["id"])
        },
    }


def load_tools():
    requirements = ROOT / "tools" / "baselines-requirements.txt"
    pins = dict(line.split("==") for line in requirements.read_text(encoding="utf-8").splitlines() if line)
    modules, versions = {}, {}
    for tool, package in DISTRIBUTIONS.items():
        expected = f"{package}=={pins[package]}"
        try:
            versions[tool] = version(package)
            modules[tool] = import_module(tool)
        except (PackageNotFoundError, ImportError) as exc:
            raise Unavailable(f"cannot import {expected} ({exc}); install it with make compare-ground-truth") from exc
        if versions[tool] != pins[package]:
            raise Unavailable(f"expected {expected}, found {versions[tool]}; use make compare-ground-truth")
    return modules, versions


def write_snapshot(path, snapshot):
    contents = json.dumps(snapshot, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
        try:
            file.write(contents)
            file.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT / "benchmarks" / "ground_truth")
    parser.add_argument("--pi-db", type=Path, default=ROOT / "target" / "pi-db")
    target = Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "target"))
    parser.add_argument("--fugu", type=Path, default=target / "release" / "fugu")
    parser.add_argument("--offline", action="store_true", help="use only downloaded PairInteraction tables")
    args = parser.parse_args()
    try:
        modules, versions = load_tools()
    except Unavailable as exc:
        parser.error(str(exc))
    pi = modules["pairinteraction"]
    database = pi.Database(download_missing=not args.offline, use_cache=True, database_dir=str(args.pi_db))
    adapters = {"arc": Arc(modules["arc"]),
                "pairinteraction": PairInteraction(pi, database, fugu=args.fugu.resolve())}
    run_date = dt.date.today().isoformat()
    for mapping_path in sorted(args.directory.glob("*.fugu.json")):
        element = mapping_path.name.removesuffix(".fugu.json")
        reference = json.loads((args.directory / f"{element}.json").read_text(encoding="utf-8"))
        mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
        result = build_snapshot(reference, mapping, adapters=adapters,
                                run_date=run_date, versions=versions)
        output = args.directory / f"{element}.compare.json"
        write_snapshot(output, result)
        print(f"wrote {output} ({len(result['cells'])} mappings)")


if __name__ == "__main__":
    main()
