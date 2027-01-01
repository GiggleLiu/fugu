# Laboratory dynamics scorecard

Each strontium row is a held-out pair of population curves. The ID gives the
isotope, archive suffix (s) and depth in recoil energies (d). Errors are mean
absolute differences in percentage points of the first excited signal.
The first sample sets the scale and is excluded from both means.

## 87Sr

| Held-out case | Ground MAE (pp) | Excited MAE (pp) | Solver max error |
| --- | ---: | ---: | ---: |
| sr87.s0.d20 | 0.834 | 2.539 | 1.15e-11 |
| sr87.s0.d30 | 2.044 | 2.540 | 1.16e-11 |
| sr87.s0.d40 | 0.771 | 1.390 | 1.37e-11 |
| sr87.s0.d50 | 1.952 | 4.251 | 1.47e-11 |
| sr87.s0.d60 | 1.614 | 3.144 | 1.50e-11 |
| sr87.s1.d20 | 0.374 | 5.897 | 1.13e-11 |
| sr87.s1.d30 | 2.267 | 2.537 | 1.16e-11 |
| sr87.s1.d40 | 1.652 | 1.151 | 1.37e-11 |
| sr87.s1.d50 | 2.656 | 6.750 | 1.51e-11 |
| sr87.s1.d60 | 1.939 | 4.113 | 1.47e-11 |
| **Median** | **1.795** | **2.842** | |

## 88Sr

| Held-out case | Ground MAE (pp) | Excited MAE (pp) | Solver max error |
| --- | ---: | ---: | ---: |
| sr88.s0.d19.5 | 0.123 | 3.911 | 1.96e-11 |
| sr88.s0.d32.5 | 0.823 | 5.253 | 2.09e-11 |
| sr88.s0.d42 | 0.268 | 3.203 | 2.12e-11 |
| sr88.s0.d53.5 | 0.669 | 0.804 | 2.12e-11 |
| sr88.s0.d64.5 | 0.880 | 3.492 | 2.07e-11 |
| sr88.s1.d19.5 | 0.177 | 2.749 | 2.16e-11 |
| sr88.s1.d32.5 | 0.608 | 3.107 | 2.10e-11 |
| sr88.s1.d42 | 0.133 | 2.585 | 2.16e-11 |
| sr88.s1.d53.5 | 0.568 | 1.675 | 2.15e-11 |
| sr88.s1.d64.5 | 0.477 | 2.023 | 2.16e-11 |
| **Median** | **0.523** | **2.928** | |

## Synthetic controls

| Case | Max absolute error | Max error in standard errors |
| --- | ---: | ---: |
| ramp.01 | 1.681e-11 | — |
| ramp.02 | 2.302e-10 | — |
| ramp.03 | 6.240e-11 | — |
| ramp.04 | 4.078e-11 | — |
| ramp.05 | 3.653e-11 | — |
| ramp.06 | 2.357e-11 | — |
| ramp.07 | 3.234e-11 | — |
| ramp.08 | 5.882e-11 | — |
| noise.echo | 1.863e-10 | — |
| noise.static | 9.095e-03 | 1.050 |
| noise.correlated | 7.980e-03 | 1.323 |

Deterministic references use an absolute tolerance of 1e-08. Gaussian controls
use 5 standard errors after allowing for the finite preparation pulse.
Experimental residuals describe interpolation within this dataset.
