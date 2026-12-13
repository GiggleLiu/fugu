# Sr hyperfine and Zeeman coverage for issue #17, WP4

At `723f606`, **zero** of these 44 rows appear in either the Sr mapping or the saved scores.
The [WP4 estimate](../specs/2026-12-09-validation-phase2-design.md#wp4-coverage-for-the-sr-machine)
of 14 g-factor rows reconciles only by grouping seven `g_factor` and seven `zeeman_coefficient`
rows. Just two of those 14 concern ⁸⁷Sr.

## Reference inventory

| Isotope and states | Rows | Why excluded |
| --- | ---: | --- |
| ⁸⁷Sr 5s5p ¹P₁ (two A measurements), ³P₁ and ³P₂ (A and B each) | 6 measured | One-valence restriction |
| ⁸⁷Sr 5s6s ³S₁, 5s8p ¹P₁, 5s5d and 5s6d ³D₁,₂,₃ (A and B each, Stellmer set for D) | 16 derived | One-valence restriction |
| ⁸⁷Sr 5s4d ³D₁,₂,₃ and Zhang 2023 5s6d ³D₁ (A and B each) | 8 derived | `theory_input=true` |
| ⁸⁸Sr 5s² ¹S₀, 5s5p ¹P₁, ³P₀, ³P₁, ³P₂ and 5s6s ³S₁ | 6 + 6 derived | Formula values without reference uncertainties |
| ⁸⁷Sr 5s² ¹S₀ → 5s5p ³P₀ clock | 1 + 1 measured | Missing differential and quadratic clock observables |

The 30 `hyperfine_constant` rows contain 16 magnetic dipole A and 14 electric quadrupole B
constants in signed MHz. Some sources call B “Q” in the energy formula. This differs from
the nuclear moment Q in barns. `benchmarks/ground_truth/Sr.fugu.json` gives the same magnetic-dipole
reason for all 22 eligible rows, even B. This describes the existing one-electron route
(`crates/fugu/src/hyperfine_a.rs`), and B needs its own operator. The remaining eight fail
`is_eligible_reference` before mapping (`crates/fugu-cli/tests/ground_truth/mod.rs:72–83`).

The mapping excludes both magnetic quantities by key. For ⁸⁸Sr each dimensionless electronic
g_J has a matching μ_B g_J / h in MHz/G. These pairs can check unit conversions but provide
no independent measurements. For ⁸⁷Sr, g_F describes a hyperfine level of total angular
momentum F. Boyd 2007 measures Δg_F μ_B / h = −108.4(4) Hz/G per m_F between F = 9/2
clock levels. Both have J = 0. Subtracting electronic `lande_gj` values from `divalent.rs`
misses the hyperfine mixing. Nicholson 2015 measures a fractional quadratic shift divided
by the squared stretched-line splitting, −5.82(7) × 10⁻¹⁶/kHz². The mapping's “same as
g_factor” hides this distinct normalization.

## First independent check before wiring

Use the two measured ⁸⁷Sr `sr87.hyperfine_constant.5s5p_3p1_{a,b}` rows as held-out
checks. The EE driver labels roots by J, parity and index only. Identify the odd J = 1
triplet independently by its weak ground-state E1 transition and g_J near 1.5, checking
against the strong singlet transition. Leave ambiguous roots unmapped. The current
`EE_SECTORS` also omits even J = 1 and all J = 3 roots.

With `atoms/nuclear.json` inputs I = 9/2, μ = −1.09316 μ_N and Q = +0.305 barn,
check that `hfs_a_mhz` scales by (μ/μ_N)/I and `hfs_b_mhz` by Q in barns from their
respective electronic factors. Preserve missing moments as unavailable. Compare the signed
outputs to A = −260.084(2) MHz and B = −35.658(6) MHz without fitting or selecting by A/B.
Record residuals and basis convergence before claiming accuracy. See
`crates/fugu/src/dcb/cc/driver.rs:34,435–454,651–709`. This audit ran no solver.

## Offline check from the repository root

```python
import json
from collections import Counter
from pathlib import Path

def read(suffix):
    return json.loads(Path(f"benchmarks/ground_truth/Sr{suffix}.json").read_text())

mapping = read(".fugu")
covered = {r["row"] for r in mapping["mappings"] + read(".scores")["scores"]}
excluded = mapping["not_available"]
for quantity, count in [("hyperfine_constant", 30), ("g_factor", 7), ("zeeman_coefficient", 7)]:
    rows = [r for r in read("")["rows"] if r["quantity"] == quantity]
    assert len(rows) == count and not covered.intersection(r["id"] for r in rows)
    print(quantity, Counter((r["species"], r["kind"]) for r in rows))
    if quantity == "hyperfine_constant":
        assert Counter(r["convention"].split()[0] for r in rows) == {"magnetic": 16, "electric": 14}
        assert sum(r["id"] in excluded for r in rows) == 22
        assert all((r["id"] not in excluded) == bool(r.get("theory_input")) for r in rows)
    else:
        assert quantity in excluded and sum(r["sigma"] is None for r in rows) == 6
```
