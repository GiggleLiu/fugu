# Pure ab initio benchmark

Zero-catalog first-principles benchmarks grouped by valence sector (`hydrogen`, `ea`, `dea`).
See the [protocol](README.md) for the uniform basis settings and strict method allowlist.
Counts and medians give each reference row equal weight, including repeat measurements.
Relative errors omit zero references. Informational rows do not determine a pass.

| Solver | Rows | Within 3σ | Outside 3σ | Info | Median absolute relative error (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| dea | 69 | 23 | 46 | 0 | 1.093 |
| ea | 391 | 86 | 305 | 0 | 2.812 |
| hydrogen | 30 | 19 | 11 | 0 | 0.000 |
| Total | 490 | 128 | 362 | 0 | 1.861 |

| Element | Rows | Within 3σ | Outside 3σ | Info | Median absolute relative error (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ba | 10 | 5 | 5 | 0 | 16.340 |
| Ba+ | 20 | 11 | 9 | 0 | 1.494 |
| Be+ | 16 | 2 | 14 | 0 | 0.211 |
| Ca | 23 | 10 | 13 | 0 | 0.688 |
| Ca+ | 32 | 2 | 30 | 0 | 9.940 |
| Cs | 73 | 13 | 60 | 0 | 3.247 |
| Fr | 13 | 2 | 11 | 0 | 6.759 |
| H | 30 | 19 | 11 | 0 | 0.000 |
| K | 36 | 6 | 30 | 0 | 4.511 |
| Li | 45 | 20 | 25 | 0 | 1.215 |
| Mg | 11 | 1 | 10 | 0 | 1.093 |
| Mg+ | 14 | 5 | 9 | 0 | 0.327 |
| Na | 57 | 18 | 39 | 0 | 1.490 |
| Rb | 43 | 2 | 41 | 0 | 6.755 |
| Sr | 11 | 4 | 7 | 0 | 0.265 |
| Sr+ | 30 | 5 | 25 | 0 | 5.325 |
| Yb | 14 | 3 | 11 | 0 | 3.070 |
| Yb+ | 12 | 0 | 12 | 0 | 10.397 |
| Total | 490 | 128 | 362 | 0 | 1.861 |

| Quantity | Rows | Within 3σ | Outside 3σ | Info | Median absolute relative error (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| branching_ratio | 31 | 9 | 22 | 0 | 2.806 |
| decay_rate | 14 | 8 | 6 | 0 | 17.969 |
| g_factor | 1 | 0 | 1 | 0 | 0.000 |
| hyperfine_constant | 181 | 51 | 130 | 0 | 5.192 |
| hyperfine_splitting | 15 | 2 | 13 | 0 | 10.397 |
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
| Total | 490 | 128 | 362 | 0 | 1.861 |
