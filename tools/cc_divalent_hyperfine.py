#!/usr/bin/env python3
"""Offline extractor and reference validator for divalent EE-EOM-CCSD hyperfine constants.

Reads a real `fugu --json dcb --cc` (`CcReport`) JSON file for a closed-shell
divalent atom (`sector_kind == "ClosedShellEe"`), resolves nuclear spin and
moments from `atoms/nuclear.json`, identifies the lowest odd `J=1` triplet
(`nsnp 3P1`, e.g. `5s5p 3P1` for Sr) strictly from independent electronic
observables (`g_j`, `1S0 -> J=1` E1 reduced matrix elements, and triplet-below-
singlet energy ordering — never from hyperfine constants or target references),
extracts signed magnetic-dipole `A` and electric-quadrupole `B` in MHz without
double-multiplying, and optionally validates against ground-truth reference rows.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from fractions import Fraction
import json
import math
from pathlib import Path
import re
import sys
from typing import Any

if __package__:
    from . import ground_truth_map as gt_map
else:
    import ground_truth_map as gt_map

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_NUCLEAR_PATH = ROOT / "atoms" / "nuclear.json"
DEFAULT_GROUND_TRUTH_DIR = ROOT / "benchmarks" / "ground_truth"

DEFAULT_G_TOL = 0.15
DEFAULT_MIN_E1_RATIO = 3.0
PASS_R_MAX = 3.0
SCALING_CONSISTENCY_REL_TOL = 1e-9
SCALING_CONSISTENCY_ABS_TOL = 1e-9

DIVALENT_TWO_ELECTRON_STATE = re.compile(
    r"(\d+)s(\d+)([spdfghik])\s+([13])([SPDFGHIK])(\d+)", re.I
)
RESOLVED_F_RE = re.compile(r"\bF'?\s*=", re.I)
PRINTED_MAGNITUDE_RE = re.compile(r"\s*\|[^|]+\|")
ASSIGNED_SIGN_RE = re.compile(
    r"\bsign (?:is )?(?:assigned|determined) by [^;]+ from (?:a )?scaling laws?\b",
    re.I,
)


@dataclass(frozen=True)
class NuclearInputs:
    isotope: str
    species: str
    z: int
    mass_number: int
    spin_i: float
    mu_nm: float | None
    g_i: float | None
    q_barn: float | None
    r_rms_fm: float | None
    mu_sigma_nm: float | None = None
    q_sigma_barn: float | None = None


@dataclass(frozen=True)
class RootAssignment:
    status: str  # "assigned" or "ambiguous"
    target_state: str
    singlet_state: str
    triplet_label: str | None
    singlet_label: str | None
    triplet_g_j: float | None
    singlet_g_j: float | None
    triplet_e1_ea0: float | None
    singlet_e1_ea0: float | None
    e1_ratio_singlet_to_triplet: float | None
    reason: str
    candidates: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True)
class StateHyperfine:
    label: str
    j: float
    parity: int
    energy_cm: float | None
    a_mhz: float | None
    a_source: str
    a_reason: str | None
    b_mhz: float | None
    b_source: str
    b_reason: str | None


@dataclass(frozen=True)
class RowValidation:
    id: str
    species: str
    quantity: str
    states: tuple[str, ...]
    component: str | None
    unit: str | None
    status: str  # pass, fail, info, unmapped, ambiguous, unavailable, incompatible_unit
    judge: bool
    calc: float | None
    calc_mhz: float | None
    reference: float | None
    sigma: float | None
    residual: float | None
    abs_error: float | None
    rel_error: float | None
    r: float | None
    sign_match: bool | None
    reason: str | None


def _is_real_number(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float))


def _require_finite_float(value: Any, name: str) -> float:
    if not _is_real_number(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return result


def _optional_finite_float(value: Any, name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            result = float(text)
        except ValueError as exc:
            raise ValueError(f"{name} must be a finite number, got {value!r}") from exc
        if not math.isfinite(result):
            raise ValueError(f"{name} must be finite, got {value!r}")
        return result
    return _require_finite_float(value, name)


def _require_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    return value


def _normalize_zero(value: float) -> float:
    return 0.0 if value == 0.0 else value


def parse_spin(raw: Any) -> float:
    """Parse nuclear spin I from a fraction string (e.g. '9/2'), int, or float."""
    if isinstance(raw, bool) or raw is None:
        raise ValueError(f"invalid nuclear spin {raw!r}")
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            raise ValueError("empty nuclear spin string")
        try:
            frac = Fraction(text)
        except ValueError as exc:
            raise ValueError(f"invalid nuclear spin {raw!r}") from exc
        if frac < 0 or frac.denominator not in (1, 2):
            raise ValueError(f"nuclear spin must be a non-negative integer or half-integer, got {raw!r}")
        return float(frac)
    spin = _require_finite_float(raw, "nuclear spin")
    if spin < 0.0 or abs(2.0 * spin - round(2.0 * spin)) > 1e-12:
        raise ValueError(f"nuclear spin must be a non-negative integer or half-integer, got {raw!r}")
    return _normalize_zero(round(2.0 * spin) / 2.0)


def load_nuclear_table(path: Path = DEFAULT_NUCLEAR_PATH) -> list[dict[str, Any]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"nuclear table at {path} must be a JSON list")
    return data


def _format_species(isotope: str, ion_charge: int) -> str:
    if ion_charge == 0:
        return isotope
    if ion_charge == 1:
        return f"{isotope}+"
    return f"{isotope}{ion_charge}+"


def _split_species_charge(species: str) -> tuple[str, int | None]:
    match = re.fullmatch(r"(\d+[A-Z][a-z]?)(?:(\d*)(\+))?", species.strip())
    if not match:
        return species.strip(), None
    isotope, digits, plus = match.groups()
    if not plus:
        return isotope, 0
    return isotope, int(digits) if digits else 1


def nuclear_inputs_from_record(record: dict[str, Any], ion_charge: int = 0) -> NuclearInputs:
    """Convert one `atoms/nuclear.json` entry into validated signed nuclear inputs."""
    isotope = record.get("isotope")
    if not isinstance(isotope, str) or not isotope:
        raise ValueError("nuclear record missing isotope name")
    z = _require_int(record.get("Z"), f"{isotope}.Z")
    mass_number = _require_int(record.get("A"), f"{isotope}.A")
    spin_datum = record.get("spin")
    if not isinstance(spin_datum, dict) or spin_datum.get("value") is None:
        raise ValueError(f"nuclear record for {isotope} is missing evaluated spin I")
    spin_i = parse_spin(spin_datum["value"])

    mu_datum = record.get("mu_N")
    mu_nm = _optional_finite_float(
        mu_datum.get("value") if isinstance(mu_datum, dict) else None,
        f"{isotope}.mu_N",
    )
    mu_sigma = _optional_finite_float(
        mu_datum.get("sigma") if isinstance(mu_datum, dict) else None,
        f"{isotope}.mu_N.sigma",
    )

    q_datum = record.get("Q_barn")
    q_barn = _optional_finite_float(
        q_datum.get("value") if isinstance(q_datum, dict) else None,
        f"{isotope}.Q_barn",
    )
    q_sigma = _optional_finite_float(
        q_datum.get("sigma") if isinstance(q_datum, dict) else None,
        f"{isotope}.Q_barn.sigma",
    )

    r_datum = record.get("r_rms_fm")
    r_rms_fm = _optional_finite_float(
        r_datum.get("value") if isinstance(r_datum, dict) else None,
        f"{isotope}.r_rms_fm",
    )

    if spin_i == 0.0 and mu_nm is not None and mu_nm != 0.0:
        raise ValueError(f"nuclear record for {isotope} has I=0 with nonzero mu_N={mu_nm}")
    if spin_i < 1.0 - 1e-12 and q_barn is not None and q_barn != 0.0:
        raise ValueError(f"nuclear record for {isotope} has I={spin_i:g}<1 with nonzero Q_barn={q_barn}")

    g_i = _normalize_zero(mu_nm / spin_i) if (spin_i > 0.0 and mu_nm is not None) else None
    effective_q = _normalize_zero(q_barn) if (spin_i >= 1.0 - 1e-12 and q_barn is not None) else None
    effective_mu = _normalize_zero(mu_nm) if (spin_i > 0.0 and mu_nm is not None) else None

    return NuclearInputs(
        isotope=isotope,
        species=_format_species(isotope, ion_charge),
        z=z,
        mass_number=mass_number,
        spin_i=spin_i,
        mu_nm=effective_mu,
        g_i=g_i,
        q_barn=effective_q,
        r_rms_fm=r_rms_fm,
        mu_sigma_nm=mu_sigma,
        q_sigma_barn=q_sigma,
    )


def resolve_nuclear_inputs(
    report: dict[str, Any],
    nuclear_records: list[dict[str, Any]],
    isotope: str | None = None,
) -> tuple[NuclearInputs, list[str]]:
    """Resolve `atoms/nuclear.json` inputs for a `CcReport` without inventing missing moments."""
    z = _require_int(report.get("z"), "report.z")
    if z < 1:
        raise ValueError(f"report.z must be >= 1, got {z}")
    ion_charge = _require_int(report.get("ion_charge", 0), "report.ion_charge")
    if ion_charge < 0 or ion_charge >= z:
        raise ValueError(f"report.ion_charge must satisfy 0 <= ion_charge < z, got {ion_charge}")
    report_mass = report.get("mass_number")
    if report_mass is not None:
        report_mass = _require_int(report_mass, "report.mass_number")
        if report_mass < z:
            raise ValueError(f"report.mass_number ({report_mass}) cannot be less than z ({z})")

    by_isotope = {r["isotope"]: r for r in nuclear_records if isinstance(r, dict) and "isotope" in r}
    warnings: list[str] = []

    if isotope is not None:
        base_isotope, requested_charge = _split_species_charge(isotope)
        if requested_charge is not None and requested_charge != ion_charge:
            raise ValueError(
                f"requested isotope {isotope!r} has ion charge {requested_charge}, "
                f"but CC report has ion_charge={ion_charge}"
            )
        record = by_isotope.get(base_isotope)
        if record is None:
            raise ValueError(f"isotope {isotope!r} not found in nuclear table")
        if record.get("Z") != z:
            raise ValueError(
                f"isotope {isotope!r} has Z={record.get('Z')}, which conflicts with report Z={z}"
            )
        if report_mass is not None and record.get("A") != report_mass:
            raise ValueError(
                f"isotope {isotope!r} has A={record.get('A')}, "
                f"which conflicts with report mass_number={report_mass}"
            )
        if report_mass is None:
            warnings.append(
                "CC report has mass_number=null; nuclear moments come from --isotope and "
                "the finite-nucleus charge radius used by the CC run was not verified against this isotope."
            )
    else:
        if report_mass is None:
            raise ValueError(
                "CC report has mass_number=null; pass --isotope or rerun fugu dcb --cc with --mass-number"
            )
        matches = [
            r for r in nuclear_records
            if isinstance(r, dict) and r.get("Z") == z and r.get("A") == report_mass
        ]
        if not matches:
            raise ValueError(f"no nuclear data record found for Z={z}, A={report_mass}")
        if len(matches) > 1:
            raise ValueError(f"multiple nuclear data records match Z={z}, A={report_mass}")
        record = matches[0]

    return nuclear_inputs_from_record(record, ion_charge=ion_charge), warnings


def valence_s_principal_n(report: dict[str, Any]) -> int:
    """Derive valence ns principal quantum number n_v from `active_core_shells`."""
    shells = report.get("active_core_shells")
    if not isinstance(shells, list) or not shells:
        raise ValueError("CC report must include non-empty active_core_shells")
    parsed: set[tuple[int, int]] = set()
    for entry in shells:
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            raise ValueError(f"invalid active_core_shells entry {entry!r}; expected [n, kappa]")
        n = _require_int(entry[0], "active_core_shells n")
        kappa = _require_int(entry[1], "active_core_shells kappa")
        if n < 1 or kappa == 0:
            raise ValueError(f"invalid Dirac subshell ({n}, {kappa}) in active_core_shells")
        parsed.add((n, kappa))

    s_shells = [n for n, kappa in parsed if kappa == -1]
    if not s_shells:
        raise ValueError("active_core_shells contains no s1/2 (kappa=-1) valence shell")
    n_v = max(s_shells)
    if n_v < 2:
        raise ValueError(
            f"valence s shell n={n_v} has no nsnp odd J=1 manifold (requires n >= 2)"
        )
    if (n_v, 1) in parsed or (n_v, -2) in parsed:
        raise ValueError(
            f"active_core_shells includes occupied {n_v}p subshell; expected closed-shell ns^2 divalent reference"
        )
    return n_v


def _validate_report_envelope(report: dict[str, Any]) -> None:
    if not isinstance(report, dict):
        raise ValueError("CC report must be a JSON object")
    sector_kind = report.get("sector_kind")
    if sector_kind != "ClosedShellEe":
        raise ValueError(
            f"divalent EE hyperfine extractor requires sector_kind='ClosedShellEe', got {sector_kind!r}"
        )
    states = report.get("states")
    if not isinstance(states, list) or not states:
        raise ValueError("CC report must include a non-empty states list")
    transitions = report.get("transitions")
    if not isinstance(transitions, list):
        raise ValueError("CC report must include a transitions list")
    seen_labels: set[str] = set()
    for state in states:
        if not isinstance(state, dict):
            raise ValueError("each entry in report.states must be an object")
        label = state.get("label")
        if not isinstance(label, str) or not label:
            raise ValueError(f"state entry missing string label: {state!r}")
        if label in seen_labels:
            raise ValueError(f"duplicate state label {label!r} in CC report")
        seen_labels.add(label)


def identify_odd_j1_triplet(
    report: dict[str, Any],
    *,
    g_tol: float = DEFAULT_G_TOL,
    min_e1_ratio: float = DEFAULT_MIN_E1_RATIO,
) -> RootAssignment:
    """Identify the `nsnp 3P1` root strictly from electronic g_J, E1(1S0->J=1), and E(3P1)<E(1P1).

    Never inspects hyperfine fields (`hfs_*`) or external reference values.
    Returns `status="ambiguous"` whenever the separation is incomplete, mixed,
    or inconsistent.
    """
    _validate_report_envelope(report)
    g_tol = _require_finite_float(g_tol, "g_tol")
    if not (0.0 < g_tol < 0.25):
        raise ValueError(f"g_tol must satisfy 0 < g_tol < 0.25 so singlet/triplet windows stay disjoint, got {g_tol}")
    min_e1_ratio = _require_finite_float(min_e1_ratio, "min_e1_ratio")
    if min_e1_ratio <= 1.0:
        raise ValueError(f"min_e1_ratio must be > 1.0, got {min_e1_ratio}")

    n_v = valence_s_principal_n(report)
    target_state = f"{n_v}s{n_v}p 3P1"
    singlet_state = f"{n_v}s{n_v}p 1P1"

    def ambiguous(reason: str, candidates: list[dict[str, Any]] | None = None) -> RootAssignment:
        return RootAssignment(
            status="ambiguous",
            target_state=target_state,
            singlet_state=singlet_state,
            triplet_label=None,
            singlet_label=None,
            triplet_g_j=None,
            singlet_g_j=None,
            triplet_e1_ea0=None,
            singlet_e1_ea0=None,
            e1_ratio_singlet_to_triplet=None,
            reason=reason,
            candidates=tuple(candidates or ()),
        )

    grounds = [
        s for s in report["states"]
        if s.get("label") == "1S0"
        and _is_real_number(s.get("j"))
        and abs(float(s["j"])) <= 1e-9
        and s.get("parity") == 0
    ]
    if len(grounds) != 1:
        return ambiguous(f"expected exactly one J=0 even '1S0' ground state, found {len(grounds)}")

    odd_j1: list[dict[str, Any]] = []
    for state in report["states"]:
        j = _require_finite_float(state.get("j"), f"state {state['label']}.j")
        parity = _require_int(state.get("parity"), f"state {state['label']}.parity")
        if abs(j - 1.0) <= 1e-9 and parity == 1:
            odd_j1.append(state)

    if len(odd_j1) < 2:
        return ambiguous(
            f"need at least two odd J=1 roots to separate {target_state} from {singlet_state}, found {len(odd_j1)}"
        )

    candidates: list[dict[str, Any]] = []
    for state in odd_j1:
        label = state["label"]
        energy_au = _optional_finite_float(state.get("energy_au"), f"{label}.energy_au")
        energy_cm = _optional_finite_float(state.get("energy_cm"), f"{label}.energy_cm")
        g_j = _optional_finite_float(state.get("g_j"), f"{label}.g_j")
        e1_matches = [
            t for t in report["transitions"]
            if isinstance(t, dict)
            and t.get("multipole") == "E1"
            and (
                (t.get("lower") == "1S0" and t.get("upper") == label)
                or (t.get("upper") == "1S0" and t.get("lower") == label)
            )
        ]
        e1_ea0: float | None = None
        e1_problem: str | None = None
        if len(e1_matches) != 1:
            e1_problem = f"expected exactly one 1S0<->{label} E1 transition, found {len(e1_matches)}"
        else:
            tr = e1_matches[0]
            if tr.get("lower") != "1S0" or tr.get("upper") != label:
                e1_problem = f"1S0<->{label} E1 transition has inverted lower/upper ordering"
            elif tr.get("units") != "e a0":
                e1_problem = f"1S0->{label} E1 transition has unexpected units {tr.get('units')!r} (expected 'e a0')"
            else:
                reduced_me = _optional_finite_float(tr.get("reduced_me"), f"E1({label}).reduced_me")
                if reduced_me is None or reduced_me < 0.0:
                    e1_problem = f"1S0->{label} E1 reduced_me must be finite and non-negative"
                else:
                    e1_ea0 = reduced_me

        candidates.append(
            {
                "label": label,
                "energy_au": energy_au,
                "energy_cm": energy_cm,
                "g_j": g_j,
                "e1_ea0": e1_ea0,
                "e1_problem": e1_problem,
            }
        )

    for cand in candidates:
        if cand["energy_au"] is None or cand["energy_au"] <= 0.0:
            return ambiguous(
                f"odd J=1 root {cand['label']!r} lacks a positive excitation energy_au",
                candidates,
            )
        if cand["g_j"] is None:
            return ambiguous(
                f"odd J=1 root {cand['label']!r} is missing Lande g_j",
                candidates,
            )
        if cand["e1_problem"] is not None:
            return ambiguous(cand["e1_problem"], candidates)

    triplets: list[dict[str, Any]] = []
    singlets: list[dict[str, Any]] = []
    mixed: list[dict[str, Any]] = []
    for cand in candidates:
        g_val = cand["g_j"]
        if abs(g_val - 1.5) <= g_tol:
            triplets.append(cand)
        elif abs(g_val - 1.0) <= g_tol:
            singlets.append(cand)
        elif (1.0 + g_tol) < g_val < (1.5 - g_tol):
            mixed.append(cand)

    if mixed:
        labels = ", ".join(c["label"] for c in mixed)
        return ambiguous(
            f"strongly mixed odd J=1 root(s) ({labels}) with g_j between singlet and triplet windows",
            candidates,
        )
    if len(triplets) != 1 or len(singlets) != 1:
        return ambiguous(
            f"expected exactly 1 triplet-like (g_j~1.5) and 1 singlet-like (g_j~1.0) odd J=1 root, "
            f"found {len(triplets)} triplet-like and {len(singlets)} singlet-like",
            candidates,
        )

    triplet = triplets[0]
    singlet = singlets[0]
    d_triplet = triplet["e1_ea0"]
    d_singlet = singlet["e1_ea0"]

    if d_singlet <= 0.0:
        return ambiguous(
            f"singlet candidate {singlet['label']!r} has non-positive 1S0->J=1 E1 reduced_me ({d_singlet})",
            candidates,
        )
    if d_triplet >= d_singlet:
        return ambiguous(
            f"g_j and 1S0->J=1 E1 strength conflict: triplet candidate {triplet['label']!r} "
            f"(g_j={triplet['g_j']:.4f}, d={d_triplet:.4f}) is at least as bright as singlet candidate "
            f"{singlet['label']!r} (g_j={singlet['g_j']:.4f}, d={d_singlet:.4f})",
            candidates,
        )
    if d_triplet * min_e1_ratio > d_singlet:
        ratio = d_singlet / d_triplet
        return ambiguous(
            f"insufficient 1S0->J=1 E1 contrast between singlet {singlet['label']!r} and triplet "
            f"{triplet['label']!r}: ratio {ratio:.3f} < {min_e1_ratio:.3f}",
            candidates,
        )
    for other in candidates:
        if other["label"] not in (triplet["label"], singlet["label"]) and other["e1_ea0"] >= d_singlet:
            return ambiguous(
                f"additional odd J=1 root {other['label']!r} has E1 strength >= singlet candidate {singlet['label']!r}",
                candidates,
            )
    if triplet["energy_au"] >= singlet["energy_au"]:
        return ambiguous(
            f"triplet candidate {triplet['label']!r} (energy_au={triplet['energy_au']:.6f}) is not below "
            f"singlet candidate {singlet['label']!r} (energy_au={singlet['energy_au']:.6f})",
            candidates,
        )

    e1_ratio = (d_singlet / d_triplet) if d_triplet > 0.0 else None
    ratio_text = f"{e1_ratio:.2f}x" if e1_ratio is not None else "infinite (d_triplet=0)"
    return RootAssignment(
        status="assigned",
        target_state=target_state,
        singlet_state=singlet_state,
        triplet_label=triplet["label"],
        singlet_label=singlet["label"],
        triplet_g_j=triplet["g_j"],
        singlet_g_j=singlet["g_j"],
        triplet_e1_ea0=d_triplet,
        singlet_e1_ea0=d_singlet,
        e1_ratio_singlet_to_triplet=e1_ratio,
        reason=(
            f"assigned {target_state} -> {triplet['label']!r} (g_j={triplet['g_j']:.4f}, "
            f"d_E1={d_triplet:.4f} e a0) against {singlet_state} -> {singlet['label']!r} "
            f"(g_j={singlet['g_j']:.4f}, d_E1={d_singlet:.4f} e a0, contrast {ratio_text})"
        ),
        candidates=tuple(
            {k: v for k, v in cand.items() if k != "e1_problem"} for cand in candidates
        ),
    )


def extract_state_hyperfine(state: dict[str, Any], nuclear: NuclearInputs) -> StateHyperfine:
    """Extract signed A and B in MHz for one `CcStateReport` without double-multiplying."""
    label = state.get("label")
    if not isinstance(label, str) or not label:
        raise ValueError("state missing label")
    j = _require_finite_float(state.get("j"), f"{label}.j")
    if j < 0.0 or abs(2.0 * j - round(2.0 * j)) > 1e-9:
        raise ValueError(f"{label}.j must be a non-negative integer or half-integer, got {j}")
    parity = _require_int(state.get("parity"), f"{label}.parity")
    energy_cm = _optional_finite_float(state.get("energy_cm"), f"{label}.energy_cm")

    if parity not in (0, 1):
        raise ValueError(f"{label}.parity must be 0 or 1")

    def constant(
        field: str,
        factor_field: str,
        min_spin: float,
        scale: float | None,
        scale_name: str,
        moment: str,
    ) -> tuple[float | None, str, str | None]:
        factor = _optional_finite_float(state.get(factor_field), f"{label}.{factor_field}")
        reported = _optional_finite_float(state.get(field), f"{label}.{field}")
        if j < min_spin or nuclear.spin_i < min_spin:
            spin = f"J={j:g}" if j < min_spin else f"I={nuclear.spin_i:g}"
            reason = f"{spin}<{min_spin:g} for {nuclear.isotope}"
            if reported is not None and abs(reported) > 1e-12:
                raise ValueError(f"{label} has nonzero {field}={reported} for {reason}")
            return None, "unavailable", reason

        if scale is None:
            reason = f"missing nuclear {moment} for {nuclear.isotope}"
            if reported is not None:
                raise ValueError(f"{label} contains {field} despite {reason}")
            return None, "unavailable", reason
        if factor is None:
            if reported is None:
                return None, "unavailable", f"CC report omits both {factor_field} and {field}"
            return _normalize_zero(reported), f"report_{field}_only", None

        expected = _require_finite_float(scale * factor, f"{label}.{field}")
        if reported is None:
            return _normalize_zero(expected), f"scaled_from_{factor_field}", None
        if not math.isclose(
            reported, expected,
            rel_tol=SCALING_CONSISTENCY_REL_TOL, abs_tol=SCALING_CONSISTENCY_ABS_TOL,
        ):
            raise ValueError(
                f"{label}.{field} ({reported}) disagrees with "
                f"{scale_name} * {factor_field} ({expected})"
            )
        return _normalize_zero(reported), f"report_{field}_verified", None

    a_mhz, a_source, a_reason = constant(
        "hfs_a_mhz", "hfs_a_per_gi_mhz", 0.5, nuclear.g_i, "g_I", "magnetic moment mu_N"
    )
    b_mhz, b_source, b_reason = constant(
        "hfs_b_mhz", "hfs_b_per_q_mhz_per_barn", 1.0, nuclear.q_barn, "Q_barn", "quadrupole moment Q_barn"
    )

    return StateHyperfine(
        label=label,
        j=j,
        parity=parity,
        energy_cm=energy_cm,
        a_mhz=a_mhz,
        a_source=a_source,
        a_reason=a_reason,
        b_mhz=b_mhz,
        b_source=b_source,
        b_reason=b_reason,
    )


def extract_report_hyperfine(
    report: dict[str, Any],
    *,
    nuclear_records: list[dict[str, Any]] | None = None,
    isotope: str | None = None,
    g_tol: float = DEFAULT_G_TOL,
    min_e1_ratio: float = DEFAULT_MIN_E1_RATIO,
) -> dict[str, Any]:
    """Resolve nuclear inputs, identify `nsnp 3P1`, and extract signed hyperfine A and B."""
    _validate_report_envelope(report)
    records = load_nuclear_table() if nuclear_records is None else nuclear_records
    nuclear, warnings = resolve_nuclear_inputs(report, records, isotope=isotope)
    assignment = identify_odd_j1_triplet(report, g_tol=g_tol, min_e1_ratio=min_e1_ratio)
    extracted_states = [extract_state_hyperfine(state, nuclear) for state in report["states"]]
    by_label = {item.label: item for item in extracted_states}
    target_hyperfine = (
        by_label[assignment.triplet_label]
        if assignment.status == "assigned" and assignment.triplet_label is not None
        else None
    )
    return {
        "nuclear": asdict(nuclear),
        "warnings": warnings,
        "assignment": asdict(assignment),
        "target_hyperfine": asdict(target_hyperfine) if target_hyperfine is not None else None,
        "states": [asdict(item) for item in extracted_states],
    }


def canonical_divalent_state(row: dict[str, Any]) -> str | None:
    """Return canonical `nsn'l (2S+1)L_J` string (e.g. '5s5p 3P1') for a single-state row, else None."""
    row_states = row.get("states")
    if not isinstance(row_states, list) or len(row_states) != 1 or not isinstance(row_states[0], str):
        return None
    label = row_states[0].strip()
    if label_match := gt_map.hyperfine_label(row):
        label = label_match[1].strip()
    if RESOLVED_F_RE.search(label):
        return None
    label = re.sub(r"^\((\d+s\d+[spdfghik])\)\s+", r"\1 ", label, flags=re.I)
    label = re.sub(r"^(\d+[pdfghik])(\d+s)(?=\s)", r"\2\1", label, flags=re.I)
    match = DIVALENT_TWO_ELECTRON_STATE.fullmatch(label)
    if not match:
        return None
    n_s, n_orb, orb, mult, term, j_str = match.groups()
    orb = orb.lower()
    term = term.upper()
    l_val = gt_map.ORBITALS.index(term)
    s_val = (int(mult) - 1) // 2
    j_val = int(j_str)
    if not (abs(l_val - s_val) <= j_val <= l_val + s_val):
        return None
    return f"{int(n_s)}s{int(n_orb)}{orb} {mult}{term}{j_val}"


def load_exclusions(ground_truth_dir: Path = DEFAULT_GROUND_TRUTH_DIR) -> dict[str, str]:
    """Load disputed/excluded row IDs from `known_disagreements.json` and `partial_uncertainty.json`."""
    exclusions: dict[str, str] = {}
    known_path = Path(ground_truth_dir) / "known_disagreements.json"
    if known_path.exists():
        known = json.loads(known_path.read_text(encoding="utf-8"))
        for row_id, reason in (known.get("cannot_judge") or {}).items():
            exclusions[row_id] = f"known_disagreements: {reason}"
    partial_path = Path(ground_truth_dir) / "partial_uncertainty.json"
    if partial_path.exists():
        partial = json.loads(partial_path.read_text(encoding="utf-8"))
        for row_id, reason in partial.items():
            exclusions.setdefault(row_id, f"partial_uncertainty: {reason}")
    return exclusions


def _unit_to_mhz_factor(unit: Any) -> float:
    if not isinstance(unit, str) or not unit.strip():
        raise gt_map.Unreviewed(f"Unit {unit!r} has no verified MHz conversion")
    return float(gt_map.unit_factor("MHz", unit))


def validate_references(
    report: dict[str, Any],
    rows: list[dict[str, Any]],
    *,
    nuclear_records: list[dict[str, Any]] | None = None,
    isotope: str | None = None,
    exclusions: dict[str, str] | None = None,
    g_tol: float = DEFAULT_G_TOL,
    min_e1_ratio: float = DEFAULT_MIN_E1_RATIO,
) -> dict[str, Any]:
    """Validate extracted signed `nsnp 3P1` A and B against reference rows without fitting.

    Unmapped, ambiguous, unavailable, incompatible-unit, and ineligible rows are
    never marked `"pass"`.
    """
    extraction = extract_report_hyperfine(
        report,
        nuclear_records=nuclear_records,
        isotope=isotope,
        g_tol=g_tol,
        min_e1_ratio=min_e1_ratio,
    )
    target_species = extraction["nuclear"]["species"]
    assignment = extraction["assignment"]
    target_state = assignment["target_state"]
    target_hfs = extraction["target_hyperfine"]
    exclusions = exclusions or {}

    validations: list[RowValidation] = []
    for row in rows:
        row_id = str(row.get("id", ""))
        species = str(row.get("species", ""))
        quantity = str(row.get("quantity", ""))
        raw_states = tuple(row.get("states") or ())
        unit = row.get("unit")
        ref = _optional_finite_float(row.get("value"), f"{row_id}.value")
        sigma = _optional_finite_float(row.get("sigma"), f"{row_id}.sigma")

        def record(
            status: str,
            reason: str | None,
            *,
            component: str | None = None,
            judge: bool = False,
            calc: float | None = None,
            calc_mhz: float | None = None,
            residual: float | None = None,
            abs_error: float | None = None,
            rel_error: float | None = None,
            r_val: float | None = None,
            sign_match: bool | None = None,
        ) -> None:
            validations.append(
                RowValidation(
                    id=row_id,
                    species=species,
                    quantity=quantity,
                    states=raw_states,
                    component=component,
                    unit=unit if isinstance(unit, str) else None,
                    status=status,
                    judge=judge,
                    calc=calc,
                    calc_mhz=calc_mhz,
                    reference=ref,
                    sigma=sigma,
                    residual=residual,
                    abs_error=abs_error,
                    rel_error=rel_error,
                    r=r_val,
                    sign_match=sign_match,
                    reason=reason,
                )
            )

        if quantity != "hyperfine_constant":
            record("unmapped", f"quantity {quantity!r} is not handled by CC divalent hyperfine validation")
            continue
        if species != target_species:
            record("unmapped", f"species {species!r} does not match CC report species {target_species!r}")
            continue
        state = canonical_divalent_state(row)
        if state != target_state:
            record("unmapped", f"state {list(raw_states)!r} does not match target {target_state!r}")
            continue
        try:
            component, _ = gt_map.hyperfine_component(row)
        except gt_map.Unreviewed as exc:
            record("unmapped", str(exc))
            continue
        if component not in ("a", "b"):
            record(
                "unmapped",
                f"hyperfine constant {component.upper()} is not supported by CC report",
                component=component.upper(),
            )
            continue
        if PRINTED_MAGNITUDE_RE.match(row.get("printed") or ""):
            record(
                "unmapped",
                "magnitude-only reference; signed comparison required",
                component=component.upper(),
            )
            continue
        if "includes diamagnetic shift" in (row.get("conditions") or "").lower():
            record(
                "unmapped",
                "reference includes a finite-field diamagnetic shift",
                component=component.upper(),
            )
            continue
        if ASSIGNED_SIGN_RE.search(gt_map.metadata(row)):
            record(
                "unmapped",
                "reference sign was assigned from a scaling law rather than measured",
                component=component.upper(),
            )
            continue

        try:
            mhz_per_unit = _unit_to_mhz_factor(unit)
        except gt_map.Unreviewed as exc:
            record("incompatible_unit", str(exc), component=component.upper())
            continue

        if assignment["status"] != "assigned" or target_hfs is None:
            record("ambiguous", assignment["reason"], component=component.upper())
            continue

        calc_mhz = target_hfs[f"{component}_mhz"]
        if calc_mhz is None:
            record(
                "unavailable",
                target_hfs[f"{component}_reason"],
                component=component.upper(),
            )
            continue

        if ref is None:
            record("unmapped", "missing or non-finite reference value", component=component.upper())
            continue

        calc = _normalize_zero(calc_mhz * (1.0 / mhz_per_unit))
        residual = _normalize_zero(calc - ref)
        abs_error = abs(residual)
        rel_error = (abs_error / abs(ref)) if ref != 0.0 else None
        sign_match = (calc == 0.0 and ref == 0.0) or (calc * ref > 0.0)

        exclusion_reason = exclusions.get(row_id)
        needs_clarification = gt_map.source_needs_clarification(row)
        eligible = (
            gt_map.can_judge(row)
            and exclusion_reason is None
            and not needs_clarification
        )
        r_val = (abs_error / sigma) if (sigma is not None and sigma > 0.0) else None
        if eligible and r_val is not None:
            status = "pass" if r_val <= PASS_R_MAX else "fail"
            reason = None if status == "pass" else (
                f"signed residual {residual:+.6g} {unit} exceeds {PASS_R_MAX:g} sigma_ref "
                f"(r={r_val:.3g}, sign_match={sign_match})"
            )
            record(
                status,
                reason,
                component=component.upper(),
                judge=True,
                calc=calc,
                calc_mhz=calc_mhz,
                residual=residual,
                abs_error=abs_error,
                rel_error=rel_error,
                r_val=r_val,
                sign_match=sign_match,
            )
        else:
            info_reason = (
                exclusion_reason
                or ("source needs clarification before judging" if needs_clarification else None)
                or "not eligible for judging (requires measured or non-theory derived row with positive sigma)"
            )
            record(
                "info",
                info_reason,
                component=component.upper(),
                judge=False,
                calc=calc,
                calc_mhz=calc_mhz,
                residual=residual,
                abs_error=abs_error,
                rel_error=rel_error,
                r_val=r_val,
                sign_match=sign_match,
            )

    counts = Counter(item.status for item in validations)
    summary = {
        "total": len(validations),
        **{
            status: counts[status]
            for status in (
                "pass",
                "fail",
                "info",
                "unmapped",
                "ambiguous",
                "unavailable",
                "incompatible_unit",
            )
        },
    }
    return {
        **extraction,
        "summary": summary,
        "validations": [asdict(item) for item in validations],
    }


def first_measured_validation_recipe() -> str:
    """Return the exact reproducible recipe for the first measured 87Sr 5s5p 3P1 check."""
    return """\
First measured divalent CC hyperfine validation recipe (87Sr 5s5p 3P1)
======================================================================

Nuclear inputs from atoms/nuclear.json (87Sr, Z=38, A=87):
  I      = 9/2 (4.5)
  mu_N   = -1.09316(11) mu_N   => g_I = mu_N / I = -0.242924444...
  Q_barn = +0.305(2) barn
  r_rms  = 4.2249 fm           (selected automatically by --mass-number 87)

Held-out measured targets in benchmarks/ground_truth/Sr.json:
  sr87.hyperfine_constant.5s5p_3p1_a : A = -260.084(2) MHz
  sr87.hyperfine_constant.5s5p_3p1_b : B =  -35.658(6) MHz

Step 1 — Build the release binary:
  make build

Step 2 — Run EE-EOM-CCSD on 87Sr (electronic factors only; --no-pol keeps g_j,
hfs_a_per_gi_mhz, hfs_b_per_q_mhz_per_barn, and 1S0->J=1 E1 transitions):
  ./target/release/fugu --json dcb --z 38 --mass-number 87 --cc --no-pol \\
    --l-max 3 --n-virt 4 --n-spans 32 --core-min-ha=-5.0 \\
    > target/sr87_cc_l3_v4.json

Step 3 — Extract signed A and B and validate against the held-out measured rows
(root identification uses g_j, 1S0->J=1 E1 contrast, and E(3P1) < E(1P1) only):
  python3 tools/cc_divalent_hyperfine.py target/sr87_cc_l3_v4.json \\
    --ground-truth benchmarks/ground_truth/Sr.json \\
    --row sr87.hyperfine_constant.5s5p_3p1_a \\
    --row sr87.hyperfine_constant.5s5p_3p1_b

Step 4 — Optional cross-check that Rust pre-scaling matches without double-multiplying:
  ./target/release/fugu --json dcb --z 38 --mass-number 87 --cc --no-pol \\
    --l-max 3 --n-virt 4 --n-spans 32 --core-min-ha=-5.0 \\
    --nuclear-spin 4.5 --nuclear-mu=-1.09316 --nuclear-q 0.305 \\
    > target/sr87_cc_l3_v4_scaled.json
  python3 tools/cc_divalent_hyperfine.py target/sr87_cc_l3_v4_scaled.json \\
    --ground-truth benchmarks/ground_truth/Sr.json \\
    --row sr87.hyperfine_constant.5s5p_3p1_a \\
    --row sr87.hyperfine_constant.5s5p_3p1_b

Step 5 — Basis and core-correlation convergence ladder before any wiring:
  Repeat Step 2–3 with increasing (l_max, n_virt, n_spans, core_min_ha), e.g.:
    (3, 4, 32, -5.0) -> (4, 6, 36, -5.0) -> (4, 8, 40, -10.0) -> (5, 8, 40, 0.0)
  Record signed A, B, residuals, relative errors, and sensitivity to l_max, n_virt,
  and core_min_ha before considering benchmark mapping or theoretical uncertainty.
"""


def _format_text_output(result: dict[str, Any], show_all: bool) -> str:
    nuclear = result["nuclear"]
    assignment = result["assignment"]
    lines = [
        f"Species: {nuclear['species']} (Z={nuclear['z']}, A={nuclear['mass_number']}, "
        f"I={nuclear['spin_i']:g}, mu_N={nuclear['mu_nm']}, Q_barn={nuclear['q_barn']})",
        f"Assignment [{assignment['status']}]: {assignment['reason']}",
    ]
    for warning in result["warnings"]:
        lines.append(f"WARNING: {warning}")
    target = result["target_hyperfine"]
    if target is not None:
        a_text = f"{target['a_mhz']:+.6f} MHz ({target['a_source']})" if target["a_mhz"] is not None else f"unavailable ({target['a_reason']})"
        b_text = f"{target['b_mhz']:+.6f} MHz ({target['b_source']})" if target["b_mhz"] is not None else f"unavailable ({target['b_reason']})"
        lines.append(f"Target {assignment['target_state']} ({target['label']}):")
        lines.append(f"  A = {a_text}")
        lines.append(f"  B = {b_text}")
    if "validations" in result:
        summary = result["summary"]
        lines.append(
            "Validation summary: "
            + ", ".join(f"{summary[k]} {k}" for k in (
                "pass", "fail", "info", "ambiguous", "unavailable", "incompatible_unit", "unmapped"
            ))
        )
        for item in result["validations"]:
            if not show_all and item["status"] == "unmapped":
                continue
            calc_str = f"{item['calc']:+.6g}" if item["calc"] is not None else "n/a"
            ref_str = f"{item['reference']:+.6g}" if item["reference"] is not None else "n/a"
            unit_str = item["unit"] or ""
            detail = f" ({item['reason']})" if item["reason"] else ""
            lines.append(
                f"  [{item['status']}] {item['id']}: calc={calc_str} {unit_str}, "
                f"ref={ref_str} {unit_str}{detail}"
            )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Extract signed divalent hyperfine A and B from a fugu CC JSON report."
    )
    parser.add_argument("report", nargs="?", type=Path, help="Path to `fugu --json dcb --cc` JSON report")
    parser.add_argument("--isotope", help="Explicit isotope (e.g. 87Sr) if report omits mass_number or to cross-check")
    parser.add_argument("--nuclear", type=Path, default=DEFAULT_NUCLEAR_PATH, help="Path to atoms/nuclear.json")
    parser.add_argument("--ground-truth", type=Path, help="Optional ground-truth JSON file (e.g. benchmarks/ground_truth/Sr.json)")
    parser.add_argument("--row", action="append", default=[], help="Filter validation to specific ground-truth row ID(s)")
    parser.add_argument("--all-rows", action="store_true", help="Include unmapped rows in validation output")
    parser.add_argument("--g-tol", type=float, default=DEFAULT_G_TOL, help="Half-width of Lande g_j window around 1.0 and 1.5")
    parser.add_argument("--min-e1-ratio", type=float, default=DEFAULT_MIN_E1_RATIO, help="Minimum d(1P1)/d(3P1) E1 contrast")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    parser.add_argument("--recipe", action="store_true", help="Print the first measured 87Sr 5s5p 3P1 validation recipe")
    args = parser.parse_args(argv)

    if args.recipe:
        print(first_measured_validation_recipe(), end="")
        return 0
    if args.report is None:
        parser.error("report path is required unless --recipe is passed")
    if args.row and args.ground_truth is None:
        parser.error("--row requires --ground-truth")

    report = json.loads(args.report.read_text(encoding="utf-8"))
    nuclear_records = load_nuclear_table(args.nuclear)

    if args.ground_truth is not None:
        gt_data = json.loads(args.ground_truth.read_text(encoding="utf-8"))
        rows = gt_data.get("rows")
        if not isinstance(rows, list):
            raise ValueError(f"ground-truth file {args.ground_truth} missing rows list")
        if args.row:
            by_id = {r["id"]: r for r in rows}
            missing = [rid for rid in args.row if rid not in by_id]
            if missing:
                raise ValueError(f"unknown ground-truth row ID(s): {', '.join(missing)}")
            rows = [by_id[rid] for rid in args.row]
        exclusions = load_exclusions(args.ground_truth.parent)
        result = validate_references(
            report,
            rows,
            nuclear_records=nuclear_records,
            isotope=args.isotope,
            exclusions=exclusions,
            g_tol=args.g_tol,
            min_e1_ratio=args.min_e1_ratio,
        )
        show_all = args.all_rows or bool(args.row)
    else:
        result = extract_report_hyperfine(
            report,
            nuclear_records=nuclear_records,
            isotope=args.isotope,
            g_tol=args.g_tol,
            min_e1_ratio=args.min_e1_ratio,
        )
        show_all = True

    if args.json:
        output = dict(result)
        if "validations" in output and not show_all:
            output["validations"] = [
                item for item in output["validations"] if item["status"] != "unmapped"
            ]
        print(json.dumps(output, indent=2, allow_nan=False))
    else:
        print(_format_text_output(result, show_all=show_all))
    return 0


if __name__ == "__main__":
    sys.exit(main())
