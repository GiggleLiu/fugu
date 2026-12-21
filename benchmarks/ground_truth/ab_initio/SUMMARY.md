# EA-EOM-CCSD benchmark

This small basis tests reproducibility. See the [protocol](README.md) for its limits.
Counts and medians give each reference row equal weight, including repeat measurements.
Relative errors omit zero references. Informational rows do not determine a pass.

| Element | Rows | Within 3σ | Outside 3σ | Info | Median absolute relative error (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ba+ | 20 | 1 | 19 | 0 | 20.887 |
| Ca+ | 32 | 1 | 31 | 0 | 30.475 |
| Cs | 73 | 6 | 67 | 0 | 4.930 |
| K | 36 | 1 | 35 | 0 | 17.027 |
| Li | 45 | 18 | 27 | 0 | 1.396 |
| Na | 57 | 10 | 47 | 0 | 8.113 |
| Rb | 43 | 1 | 42 | 0 | 18.969 |
| Sr+ | 30 | 3 | 27 | 0 | 30.820 |
| Total | 336 | 41 | 295 | 0 | 13.948 |

| Quantity | Rows | Within 3σ | Outside 3σ | Info | Median absolute relative error (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| branching_ratio | 30 | 2 | 28 | 0 | 50.042 |
| decay_rate | 7 | 2 | 5 | 0 | 86.419 |
| hyperfine_constant | 158 | 33 | 125 | 0 | 17.237 |
| ionization_energy | 30 | 0 | 30 | 0 | 3.718 |
| level_energy | 6 | 0 | 6 | 0 | 2.562 |
| lifetime | 29 | 2 | 27 | 0 | 5.376 |
| other:fine_structure_interval | 6 | 0 | 6 | 0 | 6.621 |
| polarizability | 14 | 2 | 12 | 0 | 13.542 |
| reduced_e1 | 9 | 0 | 9 | 0 | 10.020 |
| reduced_e2 | 1 | 0 | 1 | 0 | 18.322 |
| transition_frequency | 46 | 0 | 46 | 0 | 18.089 |
| Total | 336 | 41 | 295 | 0 | 13.948 |
