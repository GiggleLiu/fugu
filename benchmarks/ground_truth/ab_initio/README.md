# Pure ab initio benchmark

The [summary](SUMMARY.md) tracks zero-catalog first-principles calculations across all
18 ground-truth elements, grouped strictly by valence sector (`hydrogen`, `ea`, `dea`).
No measured optical frequency, quantum defect, catalog wavefunction, empirical scaling,
King fit, model potential, or stored literature value enters any calculation. The
catalog-assisted scorecards and their open failures remain separate.

## Run the benchmark

```sh
make score-ab-initio-plan
make score-ab-initio ELEMENT=Li QUANTITY=transition_frequency,other:fine_structure_interval
make score-ab-initio ELEMENT=Ca+,Sr+,Ba+ QUANTITY=branching_ratio
make score-ab-initio ELEMENT=H
make score-ab-initio ELEMENT=Mg,Ca,Sr,Ba,Yb
FUGU_SCORE_FRESH=1 make score-ab-initio ELEMENT=Li
```

Omit both filters to score the full 18-element table. The plan shows the exact solver
command(s) for each selected isotope. Filters change the comparisons while preserving
each solver command and its cache key. Set `FUGU_SCORE_FRESH=1` to bypass cached CLI
stdout and CC reports.

Full per-element results go to `target/ab-initio/`. Overriding `L_MAX` or `N_VIRT`
places exploratory runs in `l<L_MAX>-nv<N_VIRT>/`. Quantity filters add `partial/`.

## Uniform solver prescriptions

| Sector | Elements | Solver command |
| --- | --- | --- |
| `hydrogen` | `H` (`1H`, `2H`) | `transition <iso> ... --bound-qed`, `hyperfine 1H ...` |
| `ea` (12) | `Li, Na, K, Rb, Cs, Fr, Be+, Mg+, Ca+, Sr+, Ba+, Yb+` | `dcb --cc --l-max 3 --n-virt 5 --n-spans 24 --core-min-ha=-50 --cbs --triples --triples-core-nl 2 --triples-virt-per-kappa 2 --triples-virt-l-max 2` (+ nuclear moments; `--no-pol` when no ground scalar target exists) |
| `dea` (5) | `Mg, Ca, Sr, Ba, Yb` | `dcb --cc --dea --l-max 4 --n-virt 4 --n-spans 24 --core-min-ha=-5 --cbs` (with linear-response `DeaElectric` polarizabilities and clock magic wavelengths) |

All EA and DEA calculations use `FullStaticBreit`, `RelativisticShabaev` recoil, and
`FlambaumGinges2005` QED. Energy observables on EA elements use `cbs_energy_cm`
(projected active-space `EA-EOM-CCSDT` with `--triples --triples-core-nl 2 --triples-virt-per-kappa 2 --triples-virt-l-max 2`,
which retains up to 2 outermost complete `(n, l)` shells capped at 14 core electrons — always keeping
at least the outermost shell; `0` correlates all active core shells without cap — and
records the exact effective space in `CcReport::{triples_core_shells, triples_core_electrons}`,
+ two-point `(l + 1/2)^{-3}` partial-wave CBS extrapolation);
EA hyperfine moments, radiative transitions, and static electric polarizabilities use exact
biorthogonal `EA-EOM-CCSDT` response (`EaSdtMomentResponse`, `EaSdtTransitionResponse`,
`EaSdtElectric`). Energy observables on DEA elements use
`cbs_energy_cm` (`DEA-EOM-CCSD(2p+3p1h)+(4p2h)` with exact folded `2p <-> 4p2h` coupling,
spherical `J`-coupled `IP-EOM-CCSD(T)(a)*` core-hole triples, and partial-wave CBS
extrapolation).

## Strict method allowlist

Every scored row must return a finite value, `e1_source != "stored_literature"`, and
methods drawn exclusively from the pure-ab-initio allowlist enforced in both
`crates/fugu-cli/tests/support/ab_initio.rs` and `summary.py`:

`hydrogen_analytic`, `bound_state_qed`, `dirac_fock`, `dirac_fock_rpa`, `ccsd`, `ccsdt`,
`ccsd_response`, `ccsd_perturbative_triples`, `ea_eom_ccsd`, `ea_eom_ccsdt`,
`ea_ccsd_response`, `ea_ccsdt_response`, `ea_eom_ccsd_triples`, `ee_eom_ccsd`,
`ee_eom_ccsd_triples`, `dea_eom_ccsd`, `cbs_extrapolation`, `dirac_bloch_qdt`,
`normal_mass_shift`, `specific_mass_shift`, `angular_algebra`.

Rows returning `stored_catalog`, `ritz_quantum_defect`, `mqdt_fit`, `isotope_fit`,
`one_electron_model_potential`, `sum_over_states`, or `ci_rpa` are rejected.

## Review a change

At the default basis a previously passing row must stay within three experimental
standard deviations, and an open miss may grow by at most 10% in absolute error.
Run `python3 benchmarks/ground_truth/ab_initio/summary.py` after copying reviewed
snapshots into this directory, and verify with `make check`.

### Prescription refresh note (2026-12-29)

Upgrading the uniform EA prescription from `--l-max 3 --n-virt 3 --core-min-ha=-5 --cbs --triples`
to `--l-max 3 --n-virt 5 --core-min-ha=-50 --cbs --triples --triples-core-nl 2 --triples-virt-per-kappa 2 --triples-virt-l-max 2`
moves the 490-row table from `106/490` (`21.6%`, median error `4.111%`) to `127/490` (`25.9%`,
median error `1.918%`; EA `66 → 87` pass, `6.759% → 2.921%`; `hyperfine_constant` `34 → 52` pass,
`16.085% → 5.229%`). Across the 391 EA rows, 265 moved closer to experiment and 25 newly passed
3σ. Documented trade-offs from this basis change:

- **4 lost narrow-σ lifetime passes:** `Ca+ 4P1/2` (`6.927 → 6.816 ns` vs `6.904 ± 0.026 ns`),
  `Fr 7P1/2` (`29.701 → 30.029 ns` vs `29.45 ± 0.11 ns`), `Fr 7P3/2` (`20.889 → 21.391 ns` vs
  `21.02 ± 0.11 ns`), and `Yb+ 6P1/2` (`8.056 → 7.294 ns` vs `8.07 ± 0.09 ns`, reflecting
  `4f^14` filling the 14-electron triples cap).
- **86 open misses grew >10%:** dominated by the `l_max=(2,3)` two-point `(l+1/2)^{-3}` CBS
  overshoot on `Ca+ 3d` (`4s–3d` error `3.12% → 13.94%`, even though all `Ca+` E1/E2 matrix
  elements and branching ratios improved sharply) and `Cs 6s` ionization energy (`0.31% → 0.58%`).
