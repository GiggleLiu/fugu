# Pure ab initio benchmark

Zero-catalog first-principles benchmarks grouped by valence sector (`hydrogen`, `ea`, `dea`).
See the [protocol](README.md) for the uniform basis settings and strict method allowlist.
Counts and medians give each reference row equal weight, including repeat measurements.
Relative errors omit zero references. Informational rows do not determine a pass.

| Solver | Rows | Within 3σ | Outside 3σ | Info | Median absolute relative error (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| dea | 69 | 23 | 46 | 0 | 1.093 |
| ea | 391 | 66 | 325 | 0 | 6.855 |
| hydrogen | 30 | 17 | 13 | 0 | 0.000 |
| Total | 490 | 106 | 384 | 0 | 4.631 |

| Element | Rows | Within 3σ | Outside 3σ | Info | Median absolute relative error (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ba | 10 | 5 | 5 | 0 | 16.340 |
| Ba+ | 20 | 9 | 11 | 0 | 1.490 |
| Be+ | 16 | 1 | 15 | 0 | 0.132 |
| Ca | 23 | 10 | 13 | 0 | 0.688 |
| Ca+ | 32 | 3 | 29 | 0 | 3.039 |
| Cs | 73 | 6 | 67 | 0 | 5.354 |
| Fr | 13 | 4 | 9 | 0 | 16.665 |
| H | 30 | 17 | 13 | 0 | 0.000 |
| K | 36 | 1 | 35 | 0 | 12.215 |
| Li | 45 | 18 | 27 | 0 | 5.152 |
| Mg | 11 | 1 | 10 | 0 | 1.093 |
| Mg+ | 14 | 5 | 9 | 0 | 1.441 |
| Na | 57 | 13 | 44 | 0 | 4.876 |
| Rb | 43 | 1 | 42 | 0 | 18.144 |
| Sr | 11 | 4 | 7 | 0 | 0.265 |
| Sr+ | 30 | 5 | 25 | 0 | 6.855 |
| Yb | 14 | 3 | 11 | 0 | 3.070 |
| Yb+ | 12 | 0 | 12 | 0 | 15.196 |
| Total | 490 | 106 | 384 | 0 | 4.631 |

| Quantity | Rows | Within 3σ | Outside 3σ | Info | Median absolute relative error (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| branching_ratio | 31 | 7 | 24 | 0 | 3.028 |
| decay_rate | 14 | 8 | 6 | 0 | 18.495 |
| g_factor | 1 | 0 | 1 | 0 | 0.000 |
| hyperfine_constant | 181 | 37 | 144 | 0 | 17.937 |
| hyperfine_splitting | 15 | 0 | 15 | 0 | 8.087 |
| ionization_energy | 30 | 0 | 30 | 0 | 1.055 |
| isotope_shift | 1 | 0 | 1 | 0 | 0.000 |
| level_energy | 10 | 0 | 10 | 0 | 0.161 |
| lifetime | 49 | 20 | 29 | 0 | 4.614 |
| linewidth | 4 | 4 | 0 | 0 | 0.950 |
| magic_wavelength | 3 | 0 | 3 | 0 | 0.524 |
| other:fine_structure_interval | 6 | 0 | 6 | 0 | 1.411 |
| polarizability | 26 | 11 | 15 | 0 | 5.361 |
| reduced_e1 | 17 | 2 | 15 | 0 | 5.844 |
| reduced_e2 | 2 | 0 | 2 | 0 | 12.791 |
| transition_frequency | 100 | 17 | 83 | 0 | 0.238 |
| Total | 490 | 106 | 384 | 0 | 4.631 |
