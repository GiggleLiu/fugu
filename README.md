<p align="center">
  <a href="https://giggleliu.github.io/fugu/"><img src="assets/fugu-logo.svg" width="112" alt="fugu"></a>
</p>

<h1 align="center">fugu</h1>

<p align="center">
  Atomic structure and pair interactions for Rydberg atom arrays<br>
  <a href="https://giggleliu.github.io/fugu/cards/"><strong>Try the browser calculator</strong></a> ·
  <a href="https://giggleliu.github.io/fugu/#install-heading">Install</a> ·
  <a href="https://giggleliu.github.io/fugu/#manuals-heading">Documentation</a>
</p>

Use the pure Rust library or CLI to calculate spectra, lifetimes, light shifts and
blockade potentials. The built-in catalog covers **28 neutral isotopes and ions**,
including Rb, Cs, Sr, Yb and Ca⁺.

```sh
fugu lifetime 87Rb 70S1/2 --temp 300
fugu pair 87Rb 70S1/2 --json
```

## How close are the calculations to experiment?

| Quantity | Results / checks | Median absolute error |
|---|---:|---:|
| Transition frequency | 370 / 374 | 0.254 ppm |
| Polarizability | 51 / 51 | 0.588% |
| Lifetime | 176 / 177 | 2.47% |
| ⁸⁵Rb Förster defect | 6 / 6 | 3.13 MHz |

Medians use returned values and include calculations with spectroscopic inputs.
Each tile shows the fraction of checks within **3σ** of the published value, using
the reference uncertainty. Missing results count against that fraction.

<p align="center">
  <a href="https://github.com/GiggleLiu/fugu/blob/main/benchmarks/ground_truth/SUMMARY.md"><img src="assets/benchmarks.svg" width="620" alt="Agreement across 18 atoms and ions and 17 property groups. 1,374 of 2,534 checks fall within three reference standard deviations."></a>
</p>

[Full results](https://github.com/GiggleLiu/fugu/blob/main/benchmarks/ground_truth/SUMMARY.md) ·
[Scoring method](https://github.com/GiggleLiu/fugu/tree/main/benchmarks/ground_truth) ·
[Rust API and CLI](https://github.com/GiggleLiu/fugu/blob/main/docs/public-api.md) ·
[Apache 2.0](LICENSE)
