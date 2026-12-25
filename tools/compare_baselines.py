#!/usr/bin/env python3
"""Compute ARC and PairInteraction baselines for the precision comparison table.

Writes benchmarks/baselines.json, read by pages/build.py. This script is the
only place ARC and PairInteraction are used; fugu never depends on them.

Setup (isolated venv, needs network for package install and the
PairInteraction state database):

    make compare-baselines

Fairness protocol (recorded in the snapshot):
  * each package's documented public API with its recommended model;
  * basis sizes enlarged until the value changes by less than 1/10 of the
    row's displayed precision; the final basis is stored per cell;
  * no per-row tuning; a quantity the public API cannot compute is "n/a"
    with the reason shown;
  * rows and references come from benchmarks/precision_rows.json, fixed
    before this script was first run.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import io
import json
import math
import platform
import sys
import warnings
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pages.precision import Row, load_rows  # noqa: E402

Cell = dict
Adapter = Callable[[Row], Cell]
TOOLS = ("arc", "pairinteraction")

PROTOCOL = {
    "API": "documented public API and recommended model of each package; no per-row tuning",
    "Convergence": "basis enlarged until the value changes by < 1/10 of the displayed precision; final basis stored per cell",
    "Unsupported": "a quantity the public API cannot compute is n/a, with the reason shown",
    "PairInteraction divalent model": "MQDT where the database has the state, otherwise SQDT (rule fixed before running)",
    "MQDT level assignment": "singlet/triplet-mixed MQDT states are matched to the nearest J=2 state with the same n label",
    "Table lookups": "a cell that returns the tool's stored copy of the reference is labelled as such and never highlighted as best",
    "Held-out levels": "tools are scored with their shipped parameters, which may have been fitted to data that includes the held-out levels; cells with unverified training overlap are labelled and never highlighted as best",
}

CM_PER_EV = 8065.543937
HOLDOUT_NOTE = "shipped parameters may include the held-out levels"


# ---------------------------------------------------------------------------
# snapshot assembly (no ARC / PairInteraction imports here)
# ---------------------------------------------------------------------------

def build_snapshot(rows: list[Row], adapters: dict[str, dict[str, Adapter]], *, run_date: str,
                   protocol: dict, versions: dict[str, str]) -> dict:
    out_rows: dict[str, dict] = {}
    for row in rows:
        cells = {}
        for tool in TOOLS:
            fn = adapters.get(tool, {}).get(row.id)
            if fn is None:
                cells[tool] = {"value": None, "reason": f"not supported by {tool}"}
                continue
            try:
                cells[tool] = fn(row)
            except Exception as exc:  # recorded, never fatal
                cells[tool] = {"value": None, "reason": f"{tool} error: {exc}"[:300]}
        out_rows[row.id] = cells
    return {
        "schema_version": 1,
        "run_date": run_date,
        "python": platform.python_version(),
        "tools": {t: {"version": versions.get(t, "?")} for t in TOOLS},
        "protocol": protocol,
        "rows": out_rows,
    }


def _quiet(fn, *a, **k):
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        return fn(*a, **k)


def _converge(compute: Callable[[int], float], sizes: list[int], tol: float) -> tuple[float, int]:
    prev = None
    for size in sizes:
        val = compute(size)
        if prev is not None and abs(val - prev) < tol:
            return val, size
        prev = val
    return prev, sizes[-1]


def _tol(row: Row) -> float:
    ref = abs(row.ref_value or 1.0)
    if row.dev_unit == "ppm":
        return ref * 1e-7  # 0.1 ppm, below the 0.01-ppm-digit display only for sub-ppm rows
    if row.dev_unit == "%":
        return ref * 1e-5  # 0.001 %
    return 1e-3


# ---------------------------------------------------------------------------
# ARC adapters
# ---------------------------------------------------------------------------

def arc_adapters() -> dict[str, Adapter]:
    import arc  # noqa: F401  (imported only inside the venv)
    from arc.calculations_atom_single import DynamicPolarizability, StarkMap
    from scipy.optimize import brentq

    atoms = {"7Li": arc.Lithium7, "23Na": arc.Sodium, "39K": arc.Potassium39,
             "87Rb": arc.Rubidium87, "133Cs": arc.Caesium}

    def static_alpha(species: str, n: int) -> Adapter:
        def run(row: Row) -> Cell:
            atom = atoms[species]()

            def at(nmax: int) -> float:
                p = DynamicPolarizability(atom, n, 0, 0.5)
                p.defineBasis(n, nmax)
                r = _quiet(p.getPolarizability, 1.0, units="a.u.")  # 1 m: static limit
                return float(r[0] + r[3])  # valence scalar + core

            v, nmax = _converge(at, [n + 15, n + 25, n + 35, n + 50], _tol(row))
            return {"value": v, "basis": f"DynamicPolarizability nmax={nmax}, incl. core"}
        return run

    def k39_tuneout(row: Row) -> Cell:
        atom = arc.Potassium39()

        def at(nmax: int) -> float:
            p = DynamicPolarizability(atom, 4, 0, 0.5)
            p.defineBasis(4, nmax)
            f = lambda lam_nm: float(sum(_quiet(p.getPolarizability, lam_nm * 1e-9, units="a.u.")[i] for i in (0, 3)))
            return brentq(f, 767.0, 770.0, xtol=1e-7)

        v, nmax = _converge(at, [20, 30, 40, 55], _tol(row))
        return {"value": v, "basis": f"fine-structure tune-out, nmax={nmax}"}

    def hfs_tuneout(row: Row) -> Cell:
        return {"value": None, "reason": "ARC polarizability is fine-structure resolved; no hyperfine (F) tune-out"}

    def rb_dipole(j2: float) -> Adapter:
        def run(row: Row) -> Cell:
            rb = arc.Rubidium87()
            v = abs(float(rb.getReducedMatrixElementJ(5, 0, 0.5, 5, 1, j2)))
            cell = {"value": v, "basis": "getReducedMatrixElementJ (symmetric convention)"}
            if rb.getLiteratureDME(5, 0, 0.5, 5, 1, j2)[0] != 0:
                cell.update(lookup=True, reason="ARC returns the tabulated literature value (the reference itself), not a computation")
            return cell
        return run

    def rb_gamma(j: float) -> Adapter:
        def run(row: Row) -> Cell:
            rb = arc.Rubidium87()
            tau = _quiet(rb.getStateLifetime, 5, 1, j)
            cell = {"value": 1.0 / (2 * math.pi * tau) / 1e6, "basis": "getStateLifetime, T=0"}
            if rb.getLiteratureDME(5, 0, 0.5, 5, 1, j)[0] != 0:
                cell.update(
                    lookup=True,
                    reason="ARC computes 5P lifetime from its tabulated literature D-line dipole (derived from the measured lifetime)",
                )
            return cell
        return run

    def no_c3(row: Row) -> Cell:
        return {"value": None, "reason": "getC3term is radial-only; no m-resolved Förster-channel C3"}

    def no_forster(row: Row) -> Cell:
        return {"value": None, "reason": "no public API for a pair Förster-resonance field"}

    def rb70_dc(row: Row) -> Cell:
        import numpy as np
        atom = arc.Rubidium87()

        def at(dn: int) -> float:
            sm = StarkMap(atom)
            _quiet(sm.defineBasis, 70, 0, 0.5, 0.5, 70 - dn, 70 + dn, 20, Bz=0, progressOutput=False)
            _quiet(sm.diagonalise, np.linspace(0.0, 5.0, 11), progressOutput=False)  # 0-0.05 V/cm
            return float(_quiet(sm.getPolarizability, showPlot=False, minStateContribution=0.9))

        v, dn = _converge(at, [4, 6, 8, 10], _tol(row))
        return {"value": v, "basis": f"StarkMap n=70±{dn}, lmax=20, F<=0.05 V/cm"}

    def divalent_levels(species_cls, ids_for: Callable[[Row], list[str]]) -> Adapter:
        def run(row: Row) -> Cell:
            atom = species_cls()
            ip_cm = atom.ionisationEnergy * CM_PER_EV
            levels = {}
            for lid in ids_for(row):
                n_str, term = lid.split("_")
                s = 0 if term.startswith("1") else 1
                levels[lid] = ip_cm + float(_quiet(atom.getEnergy, int(n_str), 2, 2, s=s)) * CM_PER_EV
            cell = {"value": None, "levels": levels, "reason": HOLDOUT_NOTE, "basis": "getEnergy"}
            if _is_lookup(levels, _measured_anchors(row.holdout.species)):
                cell.update(lookup=True, reason="ARC returns its tabulated measured levels here, not a prediction")
            else:
                cell["overlap_unverified"] = True
            return cell
        return run

    def sr_lifetime(row: Row) -> Cell:
        sr = arc.Strontium88()

        def at(up: int) -> float:
            return float(_quiet(sr.getStateLifetime, 61, 0, 1, temperature=300, includeLevelsUpTo=up, s=1)) * 1e6

        v, up = _converge(at, [70, 80, 90, 100], _tol(row))
        return {"value": v, "basis": f"getStateLifetime T=300 K, BBR to n={up}",
                "reason": "ARC warns its alkaline-earth lifetimes omit inter-electron correlation"}

    def no_divalent_pol(row: Row) -> Cell:
        return {"value": None, "reason": "ARC DynamicPolarizability supports alkali atoms only"}

    return {
        "rb87_tuneout_f2": hfs_tuneout, "rb87_tuneout_f1": hfs_tuneout, "k39_tuneout": k39_tuneout,
        "li7_alpha0": static_alpha("7Li", 2), "na23_alpha0": static_alpha("23Na", 3),
        "rb87_alpha0": static_alpha("87Rb", 5), "cs133_alpha0": static_alpha("133Cs", 6),
        "rb87_d1_dipole": rb_dipole(0.5), "rb87_d2_dipole": rb_dipole(1.5),
        "rb87_d1_gamma": rb_gamma(0.5), "rb87_d2_gamma": rb_gamma(1.5),
        "rb87_c3_ravets": no_c3, "rb87_forster_field": no_forster, "rydberg_dc_pol": rb70_dc,
        "sr88_1d2_holdout": divalent_levels(arc.Strontium88, lambda r: r.holdout.level_ids),
        "sr88_3d2_holdout": divalent_levels(arc.Strontium88, lambda r: r.holdout.level_ids),
        "yb174_holdout": divalent_levels(arc.Ytterbium174, lambda r: _yb_ids(r)),
        "sr88_lifetime_madjarov": sr_lifetime,
        "sr88_magic_empirical": no_divalent_pol, "sr88_magic_ab_initio": no_divalent_pol,
    }


LOOKUP_TOL_CM = 1e-4  # far below the 0.002 cm^-1 measurement uncertainty


def _is_lookup(levels: dict[str, float], measured: dict[str, float]) -> bool:
    """True when every returned level equals the measured value: a table lookup, not a prediction."""
    common = [k for k in levels if k in measured]
    return bool(common) and all(abs(levels[k] - measured[k]) < LOOKUP_TOL_CM for k in common)


def _catalog_name(pi_species: str) -> str:
    """'Yb174' -> '174Yb' (fugu catalog file naming)."""
    sym = pi_species.rstrip("0123456789")
    return pi_species[len(sym):] + sym


def _measured_anchors(species: str) -> dict[str, float]:
    cd = json.loads((ROOT / "atoms" / f"{species}.json").read_text(encoding="utf-8"))["mqdt"]["coupled_d2"]
    out = {}
    for term, key in (("1D2", "anchors_1d2"), ("3D2", "anchors_3d2")):
        for n, e in cd[key]:
            out[f"{int(round(n))}_{term}"] = float(e)
    return out


def _yb_ids(row: Row) -> list[str]:
    return [f"{n}_{t}D2" for n in range(row.holdout.n_split + 2, 35, 2) for t in (1, 3)]


# ---------------------------------------------------------------------------
# PairInteraction adapters
# ---------------------------------------------------------------------------

def pi_adapters(db_dir: Path) -> dict[str, Adapter]:
    import numpy as np
    import pairinteraction as pi

    db = pi.Database(download_missing=True, use_cache=True, database_dir=str(db_dir))

    def ket(**kw):
        return pi.KetAtom(database=db, **kw)

    def scope(row: Row) -> Cell:
        return {"value": None, "reason": "no public API for ground-state polarizability or tune-out"}

    def rb_gamma(j: float) -> Adapter:
        def run(row: Row) -> Cell:
            tau_s = ket(species="Rb", n=5, l=1, j=j, m=0.5).get_lifetime(unit="s")
            return {"value": 1.0 / (2 * math.pi * tau_s) / 1e6, "basis": "KetAtom.get_lifetime, T=0"}
        return run

    def rb_dipole(j2: float) -> Adapter:
        def run(row: Row) -> Cell:
            # reduced element from a q=0 component via Wigner-Eckart:
            # <j m|d_0|j' m> = (-1)^(j-m) (j 1 j'; -m 0 m) <j||d||j'>
            from sympy.physics.wigner import wigner_3j
            k1 = ket(species="Rb", n=5, l=0, j=0.5, m=0.5)
            k2 = ket(species="Rb", n=5, l=1, j=j2, m=0.5)
            me = k1.get_matrix_element(k2, "electric_dipole", q=0, unit="bohr * elementary_charge")
            w = float(wigner_3j(0.5, 1, j2, -0.5, 0, 0.5))
            return {"value": abs(float(me) / w), "basis": "get_matrix_element q=0 + Wigner-Eckart"}
        return run

    def no_c3(row: Row) -> Cell:
        return {"value": None, "reason": "C3 class computes |a,b>↔|b,a> exchange only, not this Förster channel"}

    def no_forster(row: Row) -> Cell:
        return {"value": None, "reason": "no public API for a pair Förster-resonance field"}

    def rb70_dc(row: Row) -> Cell:
        target = ket(species="Rb", n=70, l=0, j=0.5, m=0.5)
        fields = [0.02, 0.04, 0.05]  # V/cm

        def at(dn: int) -> float:
            basis = pi.BasisAtom("Rb", n=(70 - dn, 70 + dn), l=(0, 20), m=(0.5, 0.5), database=db)
            e0 = target.get_energy(unit="MHz")
            systems = [pi.SystemAtom(basis).set_electric_field([0, 0, f], unit="V/cm") for f in fields]
            pi.diagonalize(systems)
            alphas = []
            for f, s in zip(fields, systems):
                ov = s.get_eigenbasis().get_overlaps(target)
                e = s.get_eigenenergies(unit="MHz")[int(np.argmax(ov))]
                alphas.append(-2.0 * (e - e0) / f**2)
            return float(np.mean(alphas))

        v, dn = _converge(at, [4, 6, 8, 10], _tol(row))
        return {"value": v, "basis": f"SystemAtom n=70±{dn}, l<=20, F=0.02-0.05 V/cm"}

    def divalent_ket(species_base: str, n: int, l: int, s: int, j: int):
        for model in ("mqdt", "sqdt"):
            try:
                return ket(species=f"{species_base}_{model}", n=n, l=l, s=s, j=j, m=0), model
            except Exception:
                continue
        raise ValueError(f"no {species_base} state n={n} l={l} s={s} j={j}")

    def divalent_levels(species_base: str, ids_for: Callable[[Row], list[str]]) -> Adapter:
        def run(row: Row) -> Cell:
            levels, models = {}, set()
            for lid in ids_for(row):
                n_str, term = lid.split("_")
                s = 0 if term.startswith("1") else 1
                k, model = divalent_ket(species_base, int(n_str), 2, s, 2)
                levels[lid] = float(k.get_energy(unit="1/cm"))
                models.add(model)
            return {"value": None, "levels": levels, "reason": HOLDOUT_NOTE, "overlap_unverified": True,
                    "basis": f"KetAtom.get_energy, model={'/'.join(sorted(models))}"}
        return run

    def mqdt_levels_nearest(species: str, ids_for: Callable[[Row], list[str]]) -> Adapter:
        """MQDT states are singlet/triplet-mixed, so match each measured level to the
        nearest J=2 state carrying the same n label (generous to the tool)."""
        def run(row: Row) -> Cell:
            measured = _measured_anchors(_catalog_name(species))
            levels = {}
            for lid in ids_for(row):
                n = int(lid.split("_")[0])
                basis = pi.BasisAtom(f"{species}_mqdt", n=(n, n), l=(2, 2), j=(2, 2), m=(0, 0), database=db)
                energies = [float(k.get_energy(unit="1/cm")) for k in basis.kets]
                if not energies:
                    raise ValueError(f"no {species} MQDT J=2 states with n={n}")
                levels[lid] = min(energies, key=lambda e: abs(e - measured[lid]))
            return {"value": None, "levels": levels, "reason": HOLDOUT_NOTE, "overlap_unverified": True,
                    "basis": "KetAtom.get_energy, model=mqdt, nearest J=2 state with the same n label"}
        return run

    def sr_lifetime(row: Row) -> Cell:
        k, model = divalent_ket("Sr88", 61, 0, 1, 1)
        tau = k.get_lifetime(temperature=300, temperature_unit="K", unit="us")
        return {"value": float(tau), "basis": f"KetAtom.get_lifetime T=300 K, model={model}"}

    def no_magic(row: Row) -> Cell:
        return {"value": None, "reason": "no public API for clock magic wavelengths"}

    return {
        "rb87_tuneout_f2": scope, "rb87_tuneout_f1": scope, "k39_tuneout": scope,
        "li7_alpha0": scope, "na23_alpha0": scope, "rb87_alpha0": scope, "cs133_alpha0": scope,
        "rb87_d1_dipole": rb_dipole(0.5), "rb87_d2_dipole": rb_dipole(1.5),
        "rb87_d1_gamma": rb_gamma(0.5), "rb87_d2_gamma": rb_gamma(1.5),
        "rb87_c3_ravets": no_c3, "rb87_forster_field": no_forster, "rydberg_dc_pol": rb70_dc,
        "sr88_1d2_holdout": divalent_levels("Sr88", lambda r: r.holdout.level_ids),
        "sr88_3d2_holdout": divalent_levels("Sr88", lambda r: r.holdout.level_ids),
        "yb174_holdout": mqdt_levels_nearest("Yb174", _yb_ids),
        "sr88_lifetime_madjarov": sr_lifetime,
        "sr88_magic_empirical": no_magic, "sr88_magic_ab_initio": no_magic,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rows", type=Path, default=ROOT / "benchmarks" / "precision_rows.json")
    ap.add_argument("--out", type=Path, default=ROOT / "benchmarks" / "baselines.json")
    ap.add_argument("--pi-db", type=Path, default=ROOT / "target" / "pi-db")
    args = ap.parse_args()

    from importlib.metadata import version

    rows = load_rows(args.rows)
    snap = build_snapshot(
        rows,
        {"arc": arc_adapters(), "pairinteraction": pi_adapters(args.pi_db)},
        run_date=dt.date.today().isoformat(),
        protocol=PROTOCOL,
        versions={"arc": version("ARC-Alkali-Rydberg-Calculator"), "pairinteraction": version("pairinteraction")},
    )
    args.out.write_text(json.dumps(snap, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    na = sum(1 for c in snap["rows"].values() for t in c.values() if t.get("value") is None and not t.get("levels"))
    print(f"wrote {args.out}: {len(rows)} rows, {na} n/a cells")
    return 0


if __name__ == "__main__":
    sys.exit(main())
