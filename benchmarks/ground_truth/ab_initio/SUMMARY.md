# Pure ab initio benchmark

Zero-catalog first-principles benchmarks grouped by valence sector (`hydrogen`, `ea`, `dea`).
See the [protocol](README.md) for the uniform basis settings and strict method allowlist.
Counts and medians give each reference row equal weight, including repeat measurements.
Relative errors omit zero references. Informational rows do not determine a pass.

| Solver | Rows | Within 3σ | Outside 3σ | Info | Median absolute relative error (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| dea | 69 | 23 | 46 | 0 | 1.093 |
| ea | 391 | 66 | 325 | 0 | 6.759 |
| hydrogen | 30 | 17 | 13 | 0 | 0.000 |
| Total | 490 | 106 | 384 | 0 | 4.111 |

| Element | Rows | Within 3σ | Outside 3σ | Info | Median absolute relative error (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ba | 10 | 5 | 5 | 0 | 16.340 |
| Ba+ | 20 | 11 | 9 | 0 | 1.530 |
| Be+ | 16 | 1 | 15 | 0 | 0.356 |
| Ca | 23 | 10 | 13 | 0 | 0.688 |
| Ca+ | 32 | 3 | 29 | 0 | 3.123 |
| Cs | 73 | 6 | 67 | 0 | 4.969 |
| Fr | 13 | 4 | 9 | 0 | 12.331 |
| H | 30 | 17 | 13 | 0 | 0.000 |
| K | 36 | 1 | 35 | 0 | 11.989 |
| Li | 45 | 18 | 27 | 0 | 6.225 |
| Mg | 11 | 1 | 10 | 0 | 1.093 |
| Mg+ | 14 | 5 | 9 | 0 | 1.706 |
| Na | 57 | 10 | 47 | 0 | 4.105 |
| Rb | 43 | 1 | 42 | 0 | 16.177 |
| Sr | 11 | 4 | 7 | 0 | 0.265 |
| Sr+ | 30 | 5 | 25 | 0 | 6.792 |
| Yb | 14 | 3 | 11 | 0 | 3.070 |
| Yb+ | 12 | 1 | 11 | 0 | 12.348 |
| Total | 490 | 106 | 384 | 0 | 4.111 |

| Quantity | Rows | Within 3σ | Outside 3σ | Info | Median absolute relative error (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| branching_ratio | 31 | 9 | 22 | 0 | 2.737 |
| decay_rate | 14 | 8 | 6 | 0 | 18.495 |
| g_factor | 1 | 0 | 1 | 0 | 0.000 |
| hyperfine_constant | 181 | 34 | 147 | 0 | 16.085 |
| hyperfine_splitting | 15 | 0 | 15 | 0 | 8.145 |
| ionization_energy | 30 | 0 | 30 | 0 | 0.313 |
| isotope_shift | 1 | 0 | 1 | 0 | 0.000 |
| level_energy | 10 | 0 | 10 | 0 | 0.105 |
| lifetime | 49 | 21 | 28 | 0 | 4.118 |
| linewidth | 4 | 4 | 0 | 0 | 1.087 |
| magic_wavelength | 3 | 0 | 3 | 0 | 0.524 |
| other:fine_structure_interval | 6 | 0 | 6 | 0 | 1.324 |
| polarizability | 26 | 11 | 15 | 0 | 5.077 |
| reduced_e1 | 17 | 2 | 15 | 0 | 5.540 |
| reduced_e2 | 2 | 0 | 2 | 0 | 12.311 |
| transition_frequency | 100 | 17 | 83 | 0 | 0.199 |
| Total | 490 | 106 | 384 | 0 | 4.111 |
