#!/usr/bin/env python3
"""Regenerate sr.json from the public Zenodo standard_readout.zip archive.

From the repository root run:
    python3 benchmarks/lab/freeze_sr.py /path/to/standard_readout.zip

Requires NumPy and SciPy. The reference populations come from the article's
analytic excited population and quadrature for the ground population.
"""
import argparse
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "articles" / "2027-01-01-sr-dynamics-review"))

from balance import ARCHIVE_MD5, CONTROL_PATH
from validate_lab import RATE_NAMES, benchmark, load_curves, populations

SOURCE = {
    "doi": "10.5281/zenodo.16621155",
    "url": "https://zenodo.org/records/16621155",
    "paper": "Direct measurement of the 3P0 clock state natural lifetime in 87Sr",
    "paper_doi": "10.1103/f6pt-flnt",
    "authors": ["J. Dolde", "D. Ganapathy", "S. Kolkowitz", "X. Zheng"],
    "license": "CC BY 4.0",
    "archive": "standard_readout.zip",
    "md5": ARCHIVE_MD5,
    "changes": (
        "Selected interior depths and relabeled the standard-readout fields. "
        "Measured time, signals, and supplied errors retain their original values. "
        "Added rates fitted at adjacent depths and linearly interpolated to each "
        "held-out depth, and independently calculated reference populations."
    ),
}


def member_paths(archive):
    paths = {}
    with ZipFile(archive) as source:
        for path in source.namelist():
            match = CONTROL_PATH.fullmatch(path)
            if match:
                excited_path = path.removesuffix("_g.json") + "_e.json"
                depth = float(json.loads(source.read(excited_path))["depth"])
                paths[(int(match.group(1)), depth)] = excited_path
    return paths


def cases_from_archive(archive):
    curves = load_curves(archive)
    paths = member_paths(archive)
    for row in benchmark(curves, lambda _, rates, times: populations(times, *rates)):
        isotope, suffix, depth = row["isotope"], row["suffix"], row["depth_Erec"]
        _, trace = curves[isotope][depth]
        rates = {name: float(row[name]) for name in RATE_NAMES}
        times = trace[f"x{suffix}"]
        reference_ground, reference_excited = populations(np.asarray(times), *rates.values())
        yield {
            "id": f"sr{isotope}.s{suffix}.d{depth:g}",
            "isotope": isotope,
            "suffix": suffix,
            "depth_er": depth,
            "calibration_depths_er": [row["left_depth_Erec"], row["right_depth_Erec"]],
            "path": paths[(isotope, depth)],
            "rates_s_inv": rates,
            "time_s": times,
            "ground": trace[f"yg{suffix}"],
            "excited": trace[f"ye{suffix}"],
            "ground_err": trace[f"yg{suffix}_err"],
            "excited_err": trace[f"ye{suffix}_err"],
            "reference_ground": reference_ground.tolist(),
            "reference_excited": reference_excited.tolist(),
        }


def write_fixture(output, cases, source=SOURCE):
    def compact_object(fields, indent):
        lines = [
            f"{' ' * (indent + 2)}{json.dumps(key)}: {json.dumps(value, allow_nan=False)}"
            for key, value in fields.items()
        ]
        return "{\n" + ",\n".join(lines) + "\n" + " " * indent + "}"

    records = ",\n".join("    " + compact_object(case, 4) for case in cases)
    content = '{\n  "source": ' + compact_object(source, 2)
    output.write_text(content + ',\n  "cases": [\n' + records + "\n  ]\n}\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    write_fixture(Path(__file__).with_name("sr.json"), cases_from_archive(args.archive))


if __name__ == "__main__":
    main()
