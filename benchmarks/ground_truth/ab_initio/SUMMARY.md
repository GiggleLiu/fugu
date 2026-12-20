# EA-EOM-CCSD benchmark

This small basis tests reproducibility. See the [protocol](README.md) for its limits.
Counts and medians give each reference row equal weight, including repeat measurements.
Relative errors omit zero references. Informational rows do not determine a pass.

| Element | Rows | Within 3σ | Outside 3σ | Info | Median absolute relative error (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ba+ | 20 | 1 | 19 | 0 | 20.902 |
| Ca+ | 32 | 1 | 31 | 0 | 30.592 |
| Cs | 73 | 6 | 67 | 0 | 4.953 |
| K | 36 | 1 | 35 | 0 | 16.997 |
| Li | 45 | 20 | 25 | 0 | 1.404 |
| Na | 57 | 10 | 47 | 0 | 8.071 |
| Rb | 43 | 1 | 42 | 0 | 18.932 |
| Sr+ | 30 | 3 | 27 | 0 | 30.827 |
| Total | 336 | 43 | 293 | 0 | 14.043 |

| Quantity | Rows | Within 3σ | Outside 3σ | Info | Median absolute relative error (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| branching_ratio | 30 | 2 | 28 | 0 | 50.025 |
| decay_rate | 7 | 2 | 5 | 0 | 86.167 |
| hyperfine_constant | 158 | 35 | 123 | 0 | 17.187 |
| ionization_energy | 30 | 0 | 30 | 0 | 3.716 |
| level_energy | 6 | 0 | 6 | 0 | 2.562 |
| lifetime | 29 | 2 | 27 | 0 | 5.342 |
| other:fine_structure_interval | 6 | 0 | 6 | 0 | 667.536 |
| polarizability | 14 | 2 | 12 | 0 | 13.541 |
| reduced_e1 | 9 | 0 | 9 | 0 | 10.011 |
| reduced_e2 | 1 | 0 | 1 | 0 | 18.371 |
| transition_frequency | 46 | 0 | 46 | 0 | 18.084 |
| Total | 336 | 43 | 293 | 0 | 14.043 |
