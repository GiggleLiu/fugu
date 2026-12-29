# Pure ab initio benchmark

Zero-catalog first-principles benchmarks grouped by valence sector (`hydrogen`, `ea`, `dea`).
See the [protocol](README.md) for the uniform basis settings and strict method allowlist.
Counts and medians give each reference row equal weight, including repeat measurements.
Relative errors omit zero references. Informational rows do not determine a pass.

| Solver | Rows | Within 3σ | Outside 3σ | Info | Median absolute relative error (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| dea | 69 | 23 | 46 | 0 | 1.093 |
| ea | 391 | 87 | 304 | 0 | 2.921 |
| hydrogen | 30 | 19 | 11 | 0 | 0.000 |
| Total | 490 | 129 | 361 | 0 | 1.918 |

| Element | Rows | Within 3σ | Outside 3σ | Info | Median absolute relative error (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ba | 10 | 5 | 5 | 0 | 16.340 |
| Ba+ | 20 | 11 | 9 | 0 | 1.494 |
| Be+ | 16 | 2 | 14 | 0 | 0.272 |
| Ca | 23 | 10 | 13 | 0 | 0.688 |
| Ca+ | 32 | 2 | 30 | 0 | 9.940 |
| Cs | 73 | 13 | 60 | 0 | 3.247 |
| Fr | 13 | 2 | 11 | 0 | 6.759 |
| H | 30 | 19 | 11 | 0 | 0.000 |
| K | 36 | 6 | 30 | 0 | 4.482 |
| Li | 45 | 21 | 24 | 0 | 1.335 |
| Mg | 11 | 1 | 10 | 0 | 1.093 |
| Mg+ | 14 | 5 | 9 | 0 | 0.327 |
| Na | 57 | 18 | 39 | 0 | 1.547 |
| Rb | 43 | 2 | 41 | 0 | 6.758 |
| Sr | 11 | 4 | 7 | 0 | 0.265 |
| Sr+ | 30 | 5 | 25 | 0 | 5.325 |
| Yb | 14 | 3 | 11 | 0 | 3.070 |
| Yb+ | 12 | 0 | 12 | 0 | 9.773 |
| Total | 490 | 129 | 361 | 0 | 1.918 |

| Quantity | Rows | Within 3σ | Outside 3σ | Info | Median absolute relative error (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| branching_ratio | 31 | 9 | 22 | 0 | 2.806 |
| decay_rate | 14 | 8 | 6 | 0 | 17.969 |
| g_factor | 1 | 0 | 1 | 0 | 0.000 |
| hyperfine_constant | 181 | 52 | 129 | 0 | 5.229 |
| hyperfine_splitting | 15 | 2 | 13 | 0 | 9.773 |
| ionization_energy | 30 | 0 | 30 | 0 | 0.579 |
| isotope_shift | 1 | 0 | 1 | 0 | 0.000 |
| level_energy | 10 | 0 | 10 | 0 | 0.087 |
| lifetime | 49 | 24 | 25 | 0 | 1.710 |
| linewidth | 4 | 4 | 0 | 0 | 0.495 |
| magic_wavelength | 3 | 0 | 3 | 0 | 0.524 |
| other:fine_structure_interval | 6 | 0 | 6 | 0 | 3.059 |
| polarizability | 26 | 11 | 15 | 0 | 4.030 |
| reduced_e1 | 17 | 2 | 15 | 0 | 3.247 |
| reduced_e2 | 2 | 0 | 2 | 0 | 8.925 |
| transition_frequency | 100 | 17 | 83 | 0 | 0.167 |
| Total | 490 | 129 | 361 | 0 | 1.918 |
