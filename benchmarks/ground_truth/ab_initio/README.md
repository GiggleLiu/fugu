# Pure EA-EOM-CCSD comparisons

The [summary](SUMMARY.md) tracks a **small, unconverged basis** for regression testing.
It covers one isotope of each of eight one-valence systems. An independent prediction
can be compared with a measured value even when the ordinary catalog stores that
measurement. The catalog-assisted scorecards and their open failures remain separate.

## Run the benchmark

```sh
make score-ab-initio-plan
make score-ab-initio ELEMENT=Li QUANTITY=transition_frequency,other:fine_structure_interval
make score-ab-initio ELEMENT=Ca+,Sr+,Ba+ QUANTITY=branching_ratio
FUGU_SCORE_FRESH=1 make score-ab-initio ELEMENT=Li
make score-ab-initio ELEMENT=Li L_MAX=3 N_VIRT=6
```

Omit both filters to score the full table. The plan shows the exact solver command for
each selected isotope. Filters change the comparisons but preserve the command and
its cache key. The harness counts executed CLI commands and reused stdout separately.
A newly launched CLI can also reuse a versioned CC report. Set `FUGU_SCORE_FRESH=1`
to bypass both caches. Heavy open-shell response calculations can take tens of
minutes even at the reference size. Routine checks validate the files without solving.

Full per-element results go to `target/ab-initio/`. Changing `L_MAX` or `N_VIRT`
places exploratory runs in a separate `l<L_MAX>-nv<N_VIRT>/` directory. Quantity
filters add a `partial/` subdirectory. No scoring command edits the frozen results.
Use the same reference rows at every basis size. Inspect both the change between
successive predictions and the error against experiment. A smaller error at one size
does not demonstrate convergence.

## Physical inputs and observables

The common reference calculation uses `fugu --json dcb --cc`, 24 knot spans, maximum
orbital angular momentum 2, two retained virtual radial functions per κ, and the
`--core-min-ha=-5` core selection. The solver uses nuclear charge, isotope mass
number, ionic charge and, when available, evaluated atomic mass, spin and moments
from `atoms/nuclear.json`. The mass number selects the nuclear charge model and
finite-nuclear-mass relativistic Shabaev recoil (`H_NMS + H_SMS`). Connected triples
are omitted. The static Breit potential and relativistic Shabaev recoil enter both
the mean field and the correlated two-body CC interaction. No measured optical
frequency, quantum defect, catalog wavefunction, fitted scaling or reference answer
goes into the calculation.

`observables.json` groups frozen measurement IDs by expression. The only output
alias, `a`, is the isotope's CC report. Its expressions are evaluated by the same
Rust parser as the general benchmark. Each row keeps the units of its source.

* Positive binding energies give ionization energies. Their differences give
  level separations, signed fine structure and absolute optical frequencies.
  One inverse centimetre corresponds to 29.9792458 GHz. Electronic centroids
  exclude transitions to specifically resolved hyperfine components.
* E1 and E2 amplitudes, rates, zero-temperature lifetimes and branching ratios
  use relaxed core response and calculated transition energies. Decay to a
  given final level sums the contributing multipoles. Lifetime sums cover
  the bound roots reported by this EA calculation.
* Static scalar polarizabilities use the CC ground-state response. Commands
  skip this solve when the isotope has no such target. Magnetic dipole and
  electric quadrupole hyperfine constants use the signed nuclear moments.
* The parent measurement files, known disagreements and partial-uncertainty
  rules control eligibility. Measurements and derived values with no theory
  input can be scored. A pass requires agreement within three experimental
  standard deviations. Repeated values, unit conversions and shared sources
  mean row counts do not represent independent experiments.

## Review a change

At the reference size a previously passing row must stay within three sigma.
An open miss may grow by at most 10% in absolute error, matching the main
benchmark's regression bound. Missing predictions, unexplained coverage
changes and unexpected method tags are errors. Other basis sizes report changes
against the reference size without applying that regression bound.

Review the generated score differences and the numerical convergence before
replacing any committed snapshots. Copy only reviewed, full per-element results
from the reference size. Run `python3 benchmarks/ground_truth/ab_initio/summary.py`
and `make check` after changes. The existing catalog-assisted snapshots, reference
uncertainties and precision rows have independent review procedures.

## Lithium basis study

These ⁷Li results use the same 45 reference rows, nuclear inputs, radial box,
knot count and CC equations throughout. Each pair of basis parameters can
be reproduced with `make score-ab-initio ELEMENT=Li L_MAX=4 N_VIRT=6` after
substituting the first two columns. D1 and the signed 2P interval follow
from differences of the corresponding `energy_cm` fields. The other two
observables are `ground_alpha0_ccsd_au` and the 2P₁/₂ `lifetime_s` in ns.

| L_MAX | N_VIRT | D1 (GHz) | 2P interval (GHz) | Ground α (a.u.) | 2P₁/₂ lifetime (ns) | Within 3σ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 2 | 440500.331 | 9.3855 | 167.96675 | 27.73601 | 18 |
| 2 | 4 | 446763.168 | 9.5499 | 165.08777 | 26.82456 | 24 |
| 2 | 6 | 447024.106 | 9.6052 | 164.63571 | 26.91656 | 22 |
| 3 | 6 | 446761.402 | 9.8803 | 164.68956 | 26.97860 | 25 |
| 4 | 6 | 446720.541 | 9.9619 | 164.69006 | 26.98866 | 24 |

The last angular extension changes the polarizability less than the last
radial extension, and the 2P fine-structure interval converges monotonically
toward the measured value near 10.05 GHz (reaching 9.9619 GHz at `L_MAX=4`,
~0.09 GHz below experiment without higher partial waves and connected triples).
D1 still moves by tens of GHz across the last angular step, leaving radial and
angular convergence open. The comparison keeps every basis size, including
cases where increasing the basis increases the error.

## Partial-wave CBS and connected triples

Cold, uncached runs of unified spherical `J`-coupled `EA-EOM-CCSD(T)(a)*`
(with size-intensive normal-ordered core relaxation
`⟨L|[H̄, δT]_N|R⟩`) and two-point `(l + 1/2)^{-3}` partial-wave CBS
extrapolation use `FullStaticBreit`, `RelativisticShabaev` recoil, and
`FlambaumGinges2005` QED:

```sh
fugu --json dcb --z <Z> --mass-number <A> --cc --cbs --triples \
  --l-max <L_HI> --n-virt <N_VIRT> --no-pol --no-relaxed \
  --n-spans 24 --core-min-ha=-5 --no-cache
```

| Species | CBS `(l_lo, l_hi)` | `N_VIRT` | Ground IP CCSD (cm⁻¹) | `Δ(T)` (cm⁻¹) | `Δ_CBS` (cm⁻¹) | `Δ_CBS(T)` (cm⁻¹) | Ground IP CBS+T (cm⁻¹) | D1 CBS+T (GHz) | nP FS CBS+T (GHz) | Wall (s) | Peak RSS (MiB) |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ⁷Li | (3, 4) | 6 | 43475.8124 | +2.0568 | +1.4796 | +0.1166 | 43479.4653 | 446688.109 | 10.0346 | 42.9 | 393 |
| ⁷Li | (3, 4) | 8 | 43477.0764 | +2.0075 | +1.5038 | +0.1159 | 43480.7037 | 446700.224 | 10.0939 | 27.9 | 612 |
| ²³Na | (3, 4) | 4 | 41296.4052 | +78.5140 | +17.3762 | +0.1197 | 41392.4151 | 507405.538 | 510.8930 | 55.0 | 530 |
| ¹³³Cs | (2, 3) | 4 | 31104.5045 | -180.8698 | +261.1845 | -20.0810 | 31164.7382 | 329192.753 | 16472.4046 | 138.1 | 503 |

Normal-ordered core relaxation keeps the ²³Na `3D₅/₂` connected-triples shift
at `+2.5987 cm⁻¹` (`E_CBS = 12276.5483 cm⁻¹`), while ¹³³Cs shows the expected
negative connected-triples shift on `6S₁/₂` (`-180.87 cm⁻¹`) partially offset
by positive partial-wave CBS (`+261.18 cm⁻¹`).
