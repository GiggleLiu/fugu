# Pure ab initio benchmark

Zero-catalog first-principles benchmarks grouped by valence sector (`hydrogen`, `ea`, `dea`).
See the [protocol](README.md) for the uniform basis settings and strict method allowlist.
Counts and medians give each reference row equal weight, including repeat measurements.
Relative errors omit zero references. Informational rows do not determine a pass.

| Solver | Rows | Within 3σ | Outside 3σ | Info | Median absolute relative error (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| dea | 69 | 10 | 59 | 0 | 10.433 |
| ea | 391 | 66 | 325 | 0 | 6.855 |
| hydrogen | 30 | 16 | 14 | 0 | 0.000 |
| Total | 490 | 92 | 398 | 0 | 5.786 |

| Element | Rows | Within 3σ | Outside 3σ | Info | Median absolute relative error (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ba | 10 | 6 | 4 | 0 | 16.329 |
| Ba+ | 20 | 9 | 11 | 0 | 1.490 |
| Be+ | 16 | 1 | 15 | 0 | 0.132 |
| Ca | 23 | 3 | 20 | 0 | 4.896 |
| Ca+ | 32 | 3 | 29 | 0 | 3.039 |
| Cs | 73 | 6 | 67 | 0 | 5.354 |
| Fr | 13 | 4 | 9 | 0 | 16.665 |
| H | 30 | 16 | 14 | 0 | 0.000 |
| K | 36 | 1 | 35 | 0 | 12.215 |
| Li | 45 | 18 | 27 | 0 | 5.152 |
| Mg | 11 | 1 | 10 | 0 | 5.107 |
| Mg+ | 14 | 5 | 9 | 0 | 1.441 |
| Na | 57 | 13 | 44 | 0 | 4.876 |
| Rb | 43 | 1 | 42 | 0 | 18.144 |
| Sr | 11 | 0 | 11 | 0 | 3.720 |
| Sr+ | 30 | 5 | 25 | 0 | 6.855 |
| Yb | 14 | 0 | 14 | 0 | 13.138 |
| Yb+ | 12 | 0 | 12 | 0 | 15.196 |
| Total | 490 | 92 | 398 | 0 | 5.786 |

| Quantity | Rows | Within 3σ | Outside 3σ | Info | Median absolute relative error (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| branching_ratio | 31 | 7 | 24 | 0 | 3.028 |
| decay_rate | 14 | 6 | 8 | 0 | 18.286 |
| g_factor | 1 | 0 | 1 | 0 | 0.000 |
| hyperfine_constant | 181 | 37 | 144 | 0 | 17.937 |
| hyperfine_splitting | 15 | 0 | 15 | 0 | 8.087 |
| ionization_energy | 30 | 0 | 30 | 0 | 1.055 |
| isotope_shift | 1 | 0 | 1 | 0 | 0.000 |
| level_energy | 10 | 0 | 10 | 0 | 0.248 |
| lifetime | 49 | 16 | 33 | 0 | 5.019 |
| linewidth | 4 | 2 | 2 | 0 | 3.266 |
| magic_wavelength | 3 | 0 | 3 | 0 | 7.533 |
| other:fine_structure_interval | 6 | 0 | 6 | 0 | 1.411 |
| polarizability | 26 | 8 | 18 | 0 | 12.536 |
| reduced_e1 | 17 | 0 | 17 | 0 | 8.015 |
| reduced_e2 | 2 | 0 | 2 | 0 | 12.791 |
| transition_frequency | 100 | 16 | 84 | 0 | 0.467 |
| Total | 490 | 92 | 398 | 0 | 5.786 |
