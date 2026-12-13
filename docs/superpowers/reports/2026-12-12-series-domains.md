# Sr and Yb series domains in issue 17

Audited commit `723f606` using the checked-in mappings and score snapshots. No new scoring was run. The clearest follow-ups are the low-lying Sr triplet D energies and the high-lying Yb triplet P energies with J = 0. The frozen results give substantially less evidence for a single cause of the Yb Stark errors.

## What the catalog establishes

[Issue 17](https://github.com/GiggleLiu/fugu/issues/17) and the [phase 2 design](../specs/2026-12-09-validation-phase2-design.md) describe fits starting at n = 12 for Sr and spanning n = 6–12 for Yb. The files establish **root-labeling anchor ranges**. The original fit samples, parameter constraints and independent validity limits remain unverified.

- [88Sr](../../../atoms/88Sr.json) lists 3D1 anchors at 12, 14, 16 and 18. Its MQDT source cites Vaillant, Jones and Potvliege, Table III. The low-level table contains `4_3D1` and lacks `5_3D1` and `6_3D1`.
- [174Yb](../../../atoms/174Yb.json) lists seven anchors at 6 through 12 for each triplet P series. The MQDT source credits a fit to Peper et al. public levels. Each table has six nonzero K coefficients. The files do not identify which parameters varied. All three n = 6 levels have low-level entries.
- [MqdtSingleSeriesData](../../../crates/fugu/src/atoms.rs#L174) stores the anchors without a fitted range. [The ladder builder](../../../crates/fugu/src/divalent.rs#L2169) finds nearby roots, estimates a numbering offset from open-channel roots and assigns the anchor labels. Its effective-quantum-number search from 1.8 to about 80 is a numerical window. [The built-in fit example](../../../crates/fugu/src/mqdt_fit.rs#L2029) generates training points from the solver itself and cannot establish the original fit domain.

## Direct selections

Counts are mapped operands of `level` or `series`, including subtracted energies. Each inherits its parent score's status. A failed interval can depend on either endpoint. The range column gives the smallest and largest selected n, with gaps. Information-only rows have no independent verdict.

| Isotope and term | Selected n | Pass | Fail | Information only | Route evidence |
|---|---:|---:|---:|---:|---|
| 88Sr 3D1 | 5–6 | 0 | 3 | 0 | Below the anchors, three intervals |
| 88Sr 3D1 | 20, 30, 50 | 3 | 0 | 0 | Above the anchors, three levels |
| 174Yb 3P0 | 20–50 | 0 | 9 | 0 | Three levels and six intervals |
| 174Yb 3P1 | 20–65 | 4 | 2 | 4 | Coupled model can override single series |
| 174Yb 3P2 | 20–76 | 3 | 14 | 0 | All three direct levels pass, all 14 intervals fail |

[Level dispatch](../../../crates/fugu/src/divalent.rs#L558) checks coupled solutions, then stored low levels, then the single-series ladder with a constant-defect continuation above its last root. For Sr J = 1 D and Yb J = 0 or 2 P, a successful result at the listed n must use the single-series path outside the tabulated anchors. The snapshot does not distinguish an enumerated root from continuation. For Yb J = 1 P, [the embedded Fano model](../../../crates/fugu/src/divalent.rs#L274) groups roots with sufficient open fraction into bins starting at n = 16. A missing triplet bin can fall through. Both models report `two_electron_mqdt`. The n = 6 catalog entry for 3P1 is a separate g-factor selection.

Two diagnostics worth reproducing from the frozen data follow.

- `freq.5_3P2-5_3D1` misses by +4,455,660.804 MHz, about +148.625 cm⁻¹. Its lower level comes from the catalog. The seven primary commands mentioning `5_3D1` comprise this interval, three decay rates and three [isotope-fit-only calls](../../../crates/fugu-cli/src/transition.rs#L215) that bypass the electronic calculation. These counts do not establish the historical attribution of 13 line failures to this level.
- `yb174.level_energy.6s20p_3p0.aymar1984` misses by −11.27735 cm⁻¹ with reported calculation uncertainty 0.00329964 cm⁻¹. [The uncertainty routine](../../../crates/fugu/src/uncertainty.rs#L548) uses mixing and threshold sensitivity without checking single-series anchor coverage.

## Stark mappings

The snapshot has **38 failed Yb Stark rows out of 74**. The [earlier report](2026-12-10-why-rows-fail.md) recorded 59. No change in accuracy can be inferred without aligning revisions and row sets.

- 171Yb contributes 42 effective-n S targets with F = 1/2, including 20 failures. The [field command](../../../crates/fugu-cli/src/commands/fields.rs#L497) routes these through [hyperfine level lookup](../../../crates/fugu/src/hyperfine_mqdt.rs#L1599) and its [FJ basis](../../../crates/fugu/src/hyperfine_mqdt.rs#L2013).
- 174Yb contributes 16 triplet S rows at n = 31–36, 39 and 40 with m = 0 or 1, all failing, plus 16 singlet S rows at n = 35–50 with two failures. The [divalent Stark sum](../../../crates/fugu/src/divalent.rs#L1176) queries a default ±2 window, spanning n = 29–52 across these targets. Projection and angular rules filter P states. A missing level is skipped, and only nonzero coupled matrix elements with a resolved denominator contribute. An S target alone cannot identify which P ladder caused a miss.

## Uniform policy and next check

1. Record training rows, source papers, validated range and holdout residuals per solver and series. Keep an unknown domain explicit. Do not reject a successful level on anchor distance alone.
2. Trace actual solver choice per level, including catalog, coupled model, single-series root or continuation. Surface skipped roots and report unknown model discrepancy outside validated coverage. Preserve current acceptance thresholds.
3. Check candidate low levels and high-n refits against independent whole-source holdouts. For Stark rows, record contributing levels, matrix elements and denominators, then vary energies and dipoles separately. Until those controls exist, keep causal attribution open.

## Reproduction from the repository root

The script reads the selected n from each operand, ignoring unselected members of a batch. It covers explicit LSJ level labels and `series` commands with explicit L, S and J. It excludes indirect calls, expression mappings, hyperfine labels and Stark basis states.

```sh
python3.11 tools/audit_series_domains.py 88Sr 3D1
python3.11 tools/audit_series_domains.py 174Yb 3P0 3P1 3P2
python3.11 -m unittest pages.tests.test_audit_series_domains
python3.11 - <<'PY'
from collections import Counter
import json
from pathlib import Path
db = Path("benchmarks/ground_truth")
for element in ("Sr", "Yb"):
    maps = json.loads((db / f"{element}.fugu.json").read_text())["mappings"]
    scores = {r["id"]: r for r in json.loads((db / f"{element}.scores.json").read_text())["scores"]}
    print(Counter((m["cmd"][1], m["cmd"][2].split("_")[-1], scores[m["id"]]["status"])
                  for m in maps if m.get("cmd", [])[:1] == ["stark"]))
    print(Counter(m["value"] for m in maps if "5_3D1" in m.get("cmd", [])))
    for key in ("freq.5_3P2-5_3D1", "yb174.level_energy.6s20p_3p0.aymar1984"):
        if key in scores:
            row = scores[key]
            print(key, row["calc"] - row["reference"], row["unit"], row["s_calc"])
PY
```
