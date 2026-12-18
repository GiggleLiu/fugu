"""Render the README mosaic from the same score snapshots as SUMMARY.md."""

import argparse
from collections import Counter
from pathlib import Path

from ground_truth_report import load_snapshots

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "assets" / "benchmarks.svg"
GROUPS = {
    "H + alkalis": "H Li Na K Rb Cs Fr",
    "Ions": "Be+ Mg+ Ca+ Sr+ Ba+ Yb+",
    "Divalent": "Mg Ca Sr Ba Yb",
}
COLUMNS = {
    "Levels": "level_energy",
    "Transitions": "transition_frequency other:transition_energy other:wavenumber_vacuum",
    "Intervals": "other:fine_structure_interval other:level_separation",
    "Ionization": "ionization_energy",
    "Defects": "quantum_defect",
    "Lifetimes": "lifetime",
    "Decay rates": "decay_rate",
    "E1 / E2": "reduced_e1 reduced_e2",
    "Branching": "branching_ratio",
    "Polarizability": "polarizability",
    "Stark": "stark_polarizability",
    "Magic / tune-out": "magic_wavelength other:magic_frequency tuneout_wavelength",
    "g factors": "g_factor",
    "HFS A/B": "hyperfine_constant",
    "HFS splitting": "hyperfine_splitting",
    "Isotope shifts": "isotope_shift",
    "Pairs": "c6 forster_defect other:blockade_radius",
}
# Blank, zero, then four bands of nonzero agreement.
COLORS = ["#ffffff", "#f4ced8", "#c9ebe6", "#80c5bc", "#36968d", "#075e54"]


def band(passed, total):
    if not total:
        return 0
    if not passed:
        return 1
    return 2 + sum(100 * passed >= threshold * total for threshold in (25, 55, 85))


def render(snapshots):
    column = {q: i for i, names in enumerate(COLUMNS.values()) for q in names.split()}
    if set(snapshots) != set(" ".join(GROUPS.values()).split()):
        raise ValueError("Update the species groups to match the score snapshots")
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 724 798" width="724" height="798">',
        '<title>Agreement with experiment by atom or ion and property</title>',
        '<rect width="100%" height="100%" rx="16" fill="#fafcfb"/>',
        '<g font-family="Arial, sans-serif" font-size="15" fill="#163b37">',
    ]
    for i, name in enumerate(COLUMNS):
        svg.append(f'<text transform="translate({75 + 32*i} 111) rotate(-57)">{name}</text>')
    svg.append('<text x="683" y="110" text-anchor="end">Pass / total</text>')
    y = 125
    passed = total = 0
    for group, atoms in GROUPS.items():
        mid = y + 16 * len(atoms.split()) - 4
        svg.append(f'<text transform="translate(708 {mid}) rotate(90)" text-anchor="middle" fill="#496762">{group}</text>')
        for atom in atoms.split():
            counts = Counter()
            for score in snapshots[atom].values():
                if score["judge"]:
                    i = column[score["quantity"]]
                    counts[i, "total"] += 1
                    counts[i, "pass"] += score["status"] == "pass"
            svg.append(f'<text x="51" y="{y+18}" text-anchor="end" font-weight="bold">{atom}</text>')
            hits = cases = 0
            for i, name in enumerate(COLUMNS):
                n, k = counts[i, "total"], counts[i, "pass"]
                hits += k
                cases += n
                fill = COLORS[band(k, n)]
                label = f"{k}/{n}" if n else "No checks"
                svg.append(f'<rect x="{63+32*i}" y="{y}" width="25" height="25" rx="4" fill="{fill}" stroke="#163b37" stroke-opacity=".16"><title>{atom} · {name} · {label}</title></rect>')
            svg.append(f'<text x="683" y="{y+18}" text-anchor="end">{hits} / {cases}</text>')
            passed += hits
            total += cases
            y += 32
        y += 12
    svg.append(f'<text x="18" y="770" font-weight="bold">{passed:,} / {total:,} within 3σ</text>')
    for x, color, label in zip((201, 323, 379, 457, 541, 623), COLORS,
                               ("No checks", "0%", "0–25%", "25–55%", "55–85%", "≥85%")):
        svg.append(f'<rect x="{x}" y="755" width="18" height="18" rx="3" fill="{color}" stroke="#163b37" stroke-opacity=".16"/>')
        svg.append(f'<text x="{x+24}" y="769" font-size="14">{label}</text>')
    return "\n".join([*svg, "</g>", "</svg>", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = render(load_snapshots(ROOT / "benchmarks" / "ground_truth"))
    if args.check:
        if not OUTPUT.exists() or result != OUTPUT.read_text(encoding="utf-8"):
            raise SystemExit("Stale README mosaic. Run python3 tools/benchmark_mosaic.py")
    else:
        OUTPUT.write_text(result, encoding="utf-8")
