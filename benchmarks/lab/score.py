#!/usr/bin/env python3
"""Score frozen laboratory dynamics trajectories using the native fugu CLI."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SUITES = ("sr87", "sr88", "ramp", "noise")
TOL = 1e-8
SIGMAS = 5
POPULATIONS = ("ground", "excited", "dark", "lost")
CHANNELS = ("ground", "excited")
RATES = {"ground_loss", "excited_loss", "return_to_ground", "two_body"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def series(values, length):
    return len(values) == length and all(math.isfinite(v) for v in values)


def dataset():
    cases = {}
    digest = hashlib.sha256()
    for filename in ("sr.json", "controls.json"):
        data = json.loads((HERE / filename).read_text())
        digest.update(json.dumps(data, sort_keys=True, allow_nan=False).encode())
        for case in data["cases"]:
            key, times = case["id"], case["time_s"]
            require(key not in cases and times and times[0] >= 0 and series(times, len(times))
                    and all(a < b for a, b in zip(times, times[1:])), f"{key}: invalid ID or times")
            if filename == "sr.json":
                isotope, suffix, depth = case["isotope"], case["suffix"], case["depth_er"]
                left, right = case["calibration_depths_er"]
                require(key == f"sr{isotope}.s{suffix}.d{depth:g}" and left < depth < right
                        and len(times) > 1 and times[0] > 0 and case["excited"][0] > 0,
                        f"{key}: invalid held-out depth or normalization")
                rates = case["rates_s_inv"]
                require(set(rates) == RATES and all(math.isfinite(v) and v >= 0 for v in rates.values()),
                        f"{key}: invalid rate calibration")
                for field in CHANNELS:
                    require(all(series(case[f], len(times)) for f in
                                (field, field + "_err", "reference_" + field))
                            and min(case[field + "_err"]) > 0, f"{key}: invalid {field} trace")
            else:
                for field in reference_fields(case):
                    require(series(case[field], len(times)), f"{key}: invalid {field} reference")
                if "cosine" in case:
                    require(series(case["stderr"], len(times)) and min(case["stderr"]) > 0
                            and case["pulse_allowance"] >= 0, f"{key}: invalid standard errors")
            cases[key] = case
    return cases, digest.hexdigest()


def reference_fields(case):
    if case["id"].startswith("ramp."):
        return (*POPULATIONS, "coherence_re", "coherence_im")
    if case["id"] == "noise.echo":
        return ("excited", "ramsey_amplitude")
    return ("cosine",)


def problem(case):
    if "problem" in case:
        return case["problem"]
    times = case["time_s"]
    return {
        "system": f"{case['isotope']}Sr",
        "calibration": f"Interpolated rates for {case['id']} from adjacent depths",
        "initial": [0, 1, 0, 0], "rates_s_inv": case["rates_s_inv"],
        "segments": [{"duration_s": b - a} for a, b in zip([0] + times, times)],
    }


def run(binary, path, case):
    path.write_text(json.dumps(problem(case), allow_nan=False))
    result = subprocess.run([str(binary), "lab", "--problem", str(path), "--json"],
                            text=True, capture_output=True, timeout=60)
    require(result.returncode == 0, result.stderr.strip() or "lab command failed")
    return json.loads(result.stdout)["samples"]


def score(case, samples):
    """Score one complete history. A missing point must never shorten the comparison."""
    times = case["time_s"]
    skip = 1 if "isotope" in case else 2 if "cosine" in case else 0
    require(len(samples) == len(times) + skip and samples[0]["time_s"] == 0,
            "missing or extra samples")
    for s in samples:
        populations = [s[k] for k in POPULATIONS]
        require(min(populations) >= -TOL and abs(sum(populations) - 1) <= TOL
                and abs(sum(populations[:3]) - s["recapture"]) <= TOL,
                "invalid populations or recapture")
        require(series(s["coherence"], 2)
                and abs(s["ramsey_amplitude"] - 2 * math.hypot(*s["coherence"])) <= TOL,
                "inconsistent coherence")
    samples = samples[skip:]
    require(all(math.isclose(t, row["time_s"], rel_tol=1e-12, abs_tol=1e-14)
                for t, row in zip(times, samples)), "wrong output grid")
    if "isotope" in case:
        scale = samples[0]["excited"]
        require(scale > 0, "zero initial excited prediction")
        result = {"max_abs": max(abs(s[k] - ref) for k in CHANNELS
                                 for s, ref in zip(samples, case["reference_" + k]))}
        for k in CHANNELS:
            result[k + "_mae"] = mean(abs(s[k] / scale - y / case["excited"][0])
                                      for s, y in zip(samples[1:], case[k][1:]))
        return result
    if "cosine" in case:
        # Test a signed quadrature. Taking |mean coherence| would introduce a noise floor.
        residuals = [abs(-2 * row["coherence"][1] - expected)
                     for row, expected in zip(samples, case["cosine"])]
        return {"max_abs": max(residuals), "max_se": max(
            max(0, error - case["pulse_allowance"]) / se
            for error, se in zip(residuals, case["stderr"]))}
    fields = reference_fields(case)
    errors = []
    for i, s in enumerate(samples):
        if "coherence_re" in fields:
            expected = complex(case["coherence_re"][i], case["coherence_im"][i])
            errors.append(abs(complex(*s["coherence"]) - expected))
        errors.extend(abs(s[k] - case[k][i]) for k in fields if not k.startswith("coherence_"))
    return {"max_abs": max(errors)}


def failures(key, result, prior=None):
    require(all(math.isfinite(v) and v >= 0 for v in result.values()), f"{key}: nonfinite score")
    issues = []
    metric, limit = ("max_se", SIGMAS) if "max_se" in result else ("max_abs", TOL)
    if result[metric] > limit:
        issues.append(f"{key}: {metric} {result[metric]:.6g} exceeds {limit:g}")
    if prior is not None:
        for channel in CHANNELS:
            name = channel + "_mae"
            if name in result and result[name] > prior[name] + TOL:
                issues.append(f"{key}: {name} grew from {prior[name]:.10g} to {result[name]:.10g}")
    return issues


def baseline(cases, digest):
    previous = json.loads((HERE / "scores.json").read_text())
    require(previous["dataset_sha256"] == digest, "frozen data changed, review before rescoring")
    scores = previous["scores"]
    require(scores.keys() == cases.keys(), "snapshot IDs differ from the dataset")
    for key, case in cases.items():
        fields = {"max_abs"}
        if "isotope" in case:
            fields.update(("ground_mae", "excited_mae"))
        if "cosine" in case:
            fields.add("max_se")
        require(set(scores[key]) == fields and not failures(key, scores[key]),
                f"{key}: invalid baseline")
    return scores


def summary(scores, issues=()):
    lines = ["# Laboratory dynamics scorecard", ""]
    if issues:
        lines += ["## Regressions", "", *[f"- {error}" for error in issues], ""]
    if any("ground_mae" in v for v in scores.values()):
        lines += ["Each strontium row is a held-out pair of population curves. The ID gives the",
                  "isotope, archive suffix (s) and depth in recoil energies (d). Errors are mean",
                  "absolute differences in percentage points of the first excited signal.",
                  "The first sample sets the scale and is excluded from both means.", ""]
    for isotope in ("sr87", "sr88"):
        rows = [(k, v) for k, v in scores.items() if k.startswith(isotope + ".")]
        if not rows:
            continue
        lines += [f"## {isotope[2:]}Sr", "",
                  "| Held-out case | Ground MAE (pp) | Excited MAE (pp) | Solver max error |",
                  "| --- | ---: | ---: | ---: |"]
        for key, v in rows:
            lines.append(f"| {key} | {100*v['ground_mae']:.3f} | {100*v['excited_mae']:.3f} "
                         f"| {v['max_abs']:.2e} |")
        med = [median(v[k + "_mae"] for _, v in rows) for k in CHANNELS]
        lines += [f"| **Median** | **{100*med[0]:.3f}** | **{100*med[1]:.3f}** | |", ""]
    controls = [(k, v) for k, v in scores.items() if "ground_mae" not in v]
    if controls:
        lines += ["## Synthetic controls", "",
                  "| Case | Max absolute error | Max error in standard errors |",
                  "| --- | ---: | ---: |"]
        for key, v in controls:
            se = f"{v['max_se']:.3f}" if "max_se" in v else "—"
            lines.append(f"| {key} | {v['max_abs']:.3e} | {se} |")
    lines += ["", f"Deterministic references use an absolute tolerance of {TOL:g}. Gaussian controls",
              f"use {SIGMAS} standard errors after allowing for the finite preparation pulse.",
              "Experimental residuals describe interpolation within this dataset.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=SUITES)
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--fugu", type=Path, default=ROOT / "target/release/fugu")
    parser.add_argument("--out", type=Path, default=ROOT / "target/lab")
    parser.add_argument("--record", action="store_true",
                        help="produce a full candidate snapshot without comparing to the baseline")
    args = parser.parse_args()
    require(not args.record or not (args.suite or args.plan), "record requires a full run")
    cases, digest = dataset()
    prior = {} if args.record else baseline(cases, digest)
    selected = {k: c for k, c in cases.items() if not args.suite or k.startswith(args.suite + ".")}
    require(selected, "empty selection")
    print(f"{len(selected)} cases, {sum(len(c['time_s']) for c in selected.values())} time points")
    if args.plan:
        for key, case in selected.items():
            print(f"  {key:<19} {len(case['time_s']):2d} points")
        print("0 commands executed, 0 reused")
        return
    out = args.out / (args.suite or "full")
    require(HERE not in out.resolve().parents and out.resolve() != HERE, "keep snapshots read-only")
    scores, issues = {}, []
    with TemporaryDirectory() as tmp:
        for key, case in selected.items():
            try:
                samples = run(args.fugu.resolve(), Path(tmp) / f"{key}.json", case)
                scores[key] = score(case, samples)
                issues.extend(failures(key, scores[key], prior.get(key)))
            except (ValueError, KeyError, TypeError, OSError, subprocess.SubprocessError) as exc:
                raise ValueError(f"{key}: {exc}") from exc
    out.mkdir(parents=True, exist_ok=True)
    report = summary(scores, issues)
    (out / "SUMMARY.md").write_text(report)
    (out / "scores.json").write_text(json.dumps({"dataset_sha256": digest, "scores": scores},
                                               indent=2, allow_nan=False) + "\n")
    print(f"{len(scores)} commands executed, 0 reused. Report in {out / 'SUMMARY.md'}")
    for suite in SUITES:
        rows = [v for k, v in scores.items() if k.startswith(suite + ".")]
        if rows and "ground_mae" in rows[0]:
            print(suite, "median MAE (pp)", *(f"{k} {100*median(v[k+'_mae'] for v in rows):.3f}"
                                               for k in CHANNELS))
    require(not issues, "\n".join(issues))
    print("All selected checks passed.")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, TypeError) as error:
        sys.exit(str(error))
