# Benchmark: EE-EOM-CCSD vs. `divalent_e1` across Mg, Ca, Sr, Ba, and Yb

Date: 2026-12-11  
Commit: `3fd12fc` (`main`)

## Question

Can `fugu`'s unified four-component `EE-EOM-CCSD` engine (`crates/fugu/src/dcb/cc/driver.rs`, `fugu dcb --cc`) replace the legacy low-$n$ divalent E1 table (`crates/fugu/src/dcb/divalent_e1.rs`, Brueckner + RPA + 2-valence CI) and supply E1, E2, M1, Lande $g_J$, and static polarizabilities for `crates/fugu/src/divalent.rs` from a single wavefunction across `24Mg`, `40Ca`, `88Sr`, `138Ba`, and `174Yb`?

## Verdict

**Not yet.** Do not wire plain `EE-EOM-CCSD` into `crates/fugu/src/divalent.rs`:

- Replacing `divalent_e1.rs` outright would **regress** resonance (`1S0-1P1`) and intercombination (`1S0-3P1`) E1 matrix elements across `Mg`, `Ca`, `Sr`, and `Ba`.
- Keeping `divalent_e1.rs` for E1 and bolting `EE-EOM-CCSD` alongside it for E2, M1, and $g_J$ would violate `AGENTS.md` by creating a Chimera algorithm.

The benchmark exposes one dominant physical root cause (missing `3p3h` triples on top of the $ns^2$ closed shell, pushing $E(^1P_1)$ up by $+5.8\%$ to $+13.0\%$), plus two secondary constraints (default `30 a0` box wall for diffuse `24Mg 3s3d`, and `24e` runtime in `174Yb`).

## Commands

All runs used `./target/release/fugu` built at `3fd12fc` with `--no-cache` for uncached wall-clock times:

```sh
# Legacy low-n E1 table (CI + Brueckner + RPA)
fugu dcb --z <Z> --mass-number <A> --divalent-e1 --atom <SP> --no-cache --json

# Unified 4c EE-EOM-CCSD
fugu dcb --z <Z> --mass-number <A> --cc --l-max 4 --n-virt <V> --core-min-ha <CMIN> --no-cache --json
```

Reference energies and catalog E1 amplitudes come from `atoms/{24Mg,40Ca,88Sr,138Ba,174Yb}.json`; experimental lifetimes, decay rates, $g$-factors, and static polarizabilities come from `benchmarks/ground_truth/{Mg,Ca,Sr,Ba,Yb}.json` and `*.scores.json`.

## Wall-clock timing

| Species | `divalent_e1` | `EE-EOM-CCSD` (`l_max=4`, `r_max=30 a0`) | Correlated shells |
| --- | ---: | ---: | --- |
| `24Mg` | `9.08 s` | `17.17 s` (`n_virt=6`, `core_min=-4.0`) | `2s2 2p6 3s2` (`10e`) |
| `40Ca` | `13.77 s` | `19.53 s` (`n_virt=6`, `core_min=-2.5`) | `3s2 3p6 4s2` (`10e`) |
| `88Sr` | `24.87 s` | `19.86 s` (`n_virt=6`) / `37.99 s` (`n_virt=8`, `core_min=-2.5`) | `4s2 4p6 5s2` (`10e`) |
| `138Ba` | `26.87 s` | `22.00 s` (`n_virt=6`, `core_min=-2.5`) | `5s2 5p6 6s2` (`10e`) |
| `174Yb` | refused (`open-core`) | `65.25 s` (`n_virt=6`, `core_min=-0.8`) | `4f14 6s2` (`16e`) |
| `174Yb` | refused (`open-core`) | `>180 s` timeout (`n_virt=6`, `core_min=-2.5`) | `5s2 5p6 4f14 6s2` (`24e`) |

## Results vs. experiment and `divalent_e1`

### 1. Excitation energies (cm^-1)

| Species (basis) | State | Expt | `EE-EOM-CCSD` | Error |
| --- | --- | ---: | ---: | ---: |
| `24Mg` (`l4v6`) | `3_3P0 / 3_3P1 / 3_3P2` | `21850 / 21871 / 21911` | `23098 / 23122 / 23169` | `+5.7%` |
| `24Mg` (`l4v6`) | `3_1P1` | `35051` | `39589` | **`+13.0%`** |
| `24Mg` (`l4v6`) | `3_1D2 / 3_3D2` | `46403 / 47957` | `53580 / 53685` | `+15.5% / +11.9%` |
| `40Ca` (`l4v6`) | `4_3P0 / 4_3P1 / 4_3P2` | `15158 / 15210 / 15316` | `15638 / 15696 / 15812` | `+3.2%` |
| `40Ca` (`l4v6`) | `4_1P1` | `23652` | `26187` | **`+10.7%`** |
| `40Ca` (`l4v6`) | `3_3D2 / 3_1D2` | `20349 / 21850` | `21689 / 23692` | `+6.6% / +8.4%` |
| `88Sr` (`l4v6 -> l4v8`) | `5_3P0 / 5_3P1 / 5_3P2` | `14318 / 14504 / 14899` | `14239 / 14430 / 14830` (`v8`) | `-0.5%` |
| `88Sr` (`l4v6 -> l4v8`) | `5_1P1` | `21699` | `23656` (`v6`) -> `22952` (`v8`) | **`+9.0% -> +5.8%`** |
| `88Sr` (`l4v6 -> l4v8`) | `4_3D2 / 4_1D2` | `18219 / 20150` | `18175 / 20643` (`v8`) | `-0.2% / +2.5%` |
| `138Ba` (`l4v6`) | `6_3P0 / 6_3P1 / 6_3P2` | `12266 / 12637 / 13515` | `12143 / 12540 / 13436` | `-1.0% to -0.6%` |
| `138Ba` (`l4v6`) | `6_1P1` | `18060` | `19903` | **`+10.2%`** |
| `138Ba` (`l4v6`) | `5_3D2 / 5_1D2` | `9216 / 11395` | `9067 / 11893` | `-1.6% / +4.4%` |
| `174Yb` (`l4v6, 16e`) | `6_3P0 / 6_3P1 / 6_3P2` | `17288 / 17992 / 19710` | `16236 / 16958 / 18633` | `-6.1% to -5.5%` |
| `174Yb` (`l4v6, 16e`) | `6_1P1` | `25068` | `24309` | `-3.0%` |
| `174Yb` (`l4v6, 16e`) | `5_3D2 / 5_1D2` | `24752 / 27678` | `25767 / 28252` | `+4.1% / +2.1%` |

### 2. E1 reduced matrix elements `|d|` (e a0): `EE-EOM-CCSD` vs. `divalent_e1`

| Species | Transition | Catalog / Expt | `divalent_e1` | `EE-EOM-CCSD` | Notes |
| --- | --- | ---: | ---: | ---: | --- |
| `24Mg` | `3_1S0 - 3_1P1` | `4.120` | `4.031` (`-2.2%`) | `4.047` (`-1.8%`) | Comparable |
| `24Mg` | `3_1S0 - 3_3P1` | `0.0056` | `0.0056` | `0.0059` | Comparable |
| `24Mg` | `3_3P1 - 3_3D2` | - | `4.218` | **`1.950`** (`0.46x`) | `3s3d` hits `30 a0` box wall |
| `40Ca` | `4_1S0 - 4_1P1` | `4.940` | `4.903` (`-0.7%`) | `4.993` (`+1.1%`) | `divalent_e1` closer |
| `40Ca` | `4_1S0 - 4_3P1` | `0.0315` | `0.0310` (`-1.6%`) | `0.0294` (`-6.5%`) | `divalent_e1` closer |
| `88Sr` (`v8`) | `5_1S0 - 5_1P1` | `5.248` | **`5.256`** (`+0.14%`) | `5.421` (`+3.3%`) | `divalent_e1` much closer |
| `88Sr` (`v8`) | `5_1S0 - 5_3P1` | `0.158` | **`0.149`** (`-5.5%`) | `0.131` (`-17.0%`) | `Delta E(1P1-3P1)` 18.5% too wide |
| `88Sr` (`v8`) | `5_3P1 - 4_3D2` | - | `3.993` | `3.920` (`0.98x`) | Converged by `v8` |
| `88Sr` (`v8`) | `5_1P1 - 4_1D2` | `1.786` | `1.786` | `1.886` (`+5.6%`) | Converged from `1.44` (`v6`) |
| `88Sr` (`v8`) | `5_3P1 - 4_1D2` | `~0.143`* | `0.187` (`+31%`) | **`0.142`** (`-0.7%`) | `EE-EOM-CCSD` beats `divalent_e1` |
| `138Ba` (`v6`) | `6_1S0 - 6_1P1` | `5.470` | **`5.368`** (`-1.9%`) | `5.810` (`+6.2%`) | `divalent_e1` much closer |
| `138Ba` (`v6`) | `6_1S0 - 6_3P1` | `0.517` | **`0.488`** (`-5.6%`) | `0.374` (`-27.6%`) | `Delta E(1P1-3P1)` 35.8% too wide |
| `174Yb` (`16e`) | `6_1S0 - 6_1P1` | `4.148` | refused | **`3.005`** (`-27.6%`) | Over-mixed with `4f^13 5d 6s^2` |
| `174Yb` (`16e`) | `6_1S0 - 6_3P1` | `0.544` | refused | `0.477` (`-12.3%`) | Reasonable at `16e` |

\*Implied by experimental `A(4_1D2 -> 5_3P1) = 1950(100) s^-1` in `benchmarks/ground_truth/Sr.json`.

### 3. Where `EE-EOM-CCSD` already beats current `fugu`

| Species | Observable | Expt | Current `fugu` (`*.scores.json`) | `EE-EOM-CCSD` |
| --- | --- | ---: | ---: | ---: |
| `40Ca` | `3_1D2` lifetime | `1.71(3) ms` | `2.81 ms` (`+64%`, fail) | **`1.62 ms`** (`-5.3%`) |
| `88Sr` (`v8`) | `4_1D2` lifetime (`A -> 5_3P1`) | `412(10) us` (`1950(100) s^-1`) | `319 us` (`-23%`, fail) | **`403.4 us`** (**`1960 s^-1`**) |
| `88Sr` (`v8`) | `5_1S0` static `alpha0` (a.u.) | `197.14(20)` | catalog | **`197.16`** (EOM) / `195.31` (CCSD) |
| `88Sr` (`v8`) | `5_3P2` M1 lifetime (`A_M1`) | `520(310) s` (M1+M2) | no 4c M1 | `1154 s` (`8.7e-4 s^-1`, M1 only) |
| `138Ba` (`v6`) | `5_1D2` E2 lifetime | `0.25 s` | no 4c E2 | **`0.295 s`** (`\|Q\| = 25.21 e a0^2`) |
| `138Ba` (`v6`) | `6_1S0` static `alpha0` (a.u.) | `268(22)` | catalog | **`267.4`** (CCSD) / `270.4` (EOM) |
| `174Yb` (`16e`) | `6_3P1` Lande `g_J` | `1.49282` | `1.50116` (pure LS, fail) | **`1.49438`** |
| `174Yb` (`16e`) | `5d6s 1D2` lifetime | `6.7(5) us` | `2.68 us` (`-60%`, fail) | **`7.96 us`** (`+19%`) |
| `174Yb` (`16e`) | `6_1S0` static `alpha0` (a.u.) | `141(3)` | catalog | `147.7` (CCSD) / `148.6` (EOM) |

Note on `174Yb 6s6p 1P1`: `EE-EOM-CCSD (16e)` gives `g_J = 1.138` vs. expt `1.035(5)` (current `fugu` gives `1.000`), confirming that `4f^13 5d 6s^2` is captured natively when `4f^14` is correlated, but sits too close to `6s6p 1P1` without triples and `5s5p` core correlation.

## Physical root causes

1. **Missing `3p3h` triples in `EE-EOM-CCSD` on the $ns^2$ closed shell.**  
   In alkaline-earth ground states $ns^2\ (^1S_0)$, the $ns^2 \to np^2$ pair correlation is strong ($t_2 \sim 0.3\text{--}0.4$). Exciting with `1p1h + 2p2h` leaves the diffuse singlet $^1P_1$ (and doubly-excited perturbers $np^2$, $(n-1)d^2$, $4f^{13}5d6s^2$) systematically under-correlated relative to $^1S_0$ and $^3P_J$. The resulting $+6\%$ to $+13\%$ upward error in $E(^1P_1)$ widens the singlet-triplet splitting $\Delta E(^1P_1 - {}^3P_1)$ by:
   - `+18.5%` in `88Sr` (`8522` vs. `7194 cm^-1`), predicting `|d(1S0-3P1)| ~ 0.158 / 1.185 = 0.133` (computed: `0.131`).
   - `+35.8%` in `138Ba` (`7363` vs. `5423 cm^-1`), predicting `|d(1S0-3P1)| ~ 0.517 / 1.358 = 0.381` (computed: `0.374`).
   - `+24.3%` in `40Ca` (`10491` vs. `8442 cm^-1`).

   The intercombination dipole deficit is therefore a direct consequence of the `1P1` energy error, not a separate operator issue.

2. **Default EE cavity radius (`r_max = 30 a0`).**  
   In `24Mg`, `3s3d` is diffuse enough that `r_max = 30 a0` pushes `3_1D2 / 3_3D2` up by `+12%` to `+15%` and cuts `|d(3_3P1 - 3_3D2)|` in half (`1.95` vs. `4.22`).

3. **Sector coverage and runtime.**  
   `EE_SECTORS` in `crates/fugu/src/dcb/cc/driver.rs` currently solves only `(J=0 odd #0), (J=1 odd #0..1), (J=2 odd #0), (J=2 even #0..1)` and omits `3D1`, `3D3`, `(n+1)s 1S0/3S1`, and higher low-$n$ states (`5s6p`, `5s5d`, `5s7s`). Correlating `5s2 5p6 4f14 6s2` (`24e`) in `174Yb` at `l4v6` exceeded `180 s`.

## Candidate unified fixes (before replacing `divalent_e1.rs`)

1. **Test connected triples (`--triples` / `EeTriples`) on `88Sr` and `174Yb` first** to quantify how much `3p3h` closes $E(^1P_1)$ and the `Yb 4f^13 5d 6s^2` gap. If triples closes both gaps, **iterative `EE-EOM-CCSDT-1`** gives a single closed-shell CC method covering `Be..Ra` and open-`4f` `Yb` uniformly (including E1, E2, M1, $g_J$, hyperfine, and polarizability).
2. **Evaluate `2p-EA-CCSD` (Fock-space `(2,0)` on the $X^{2+}$ closed core)** as an alternative for closed-$p^6$ alkaline earths (`Be..Ra`), where $ns^2$, $nsnp$, $np^2$, and $nsnd$ are all `2p` states treated on equal footing at doubles level without large $t_2$ in the reference (note: `Yb` still needs `4f` hole excitations, so `EE-EOM-CCSDT-1` is more universal if fast enough).
3. **Verify cavity radius (`r_max >= 40 a0`)** for light atoms (`Mg`) and sector coverage (`3D1`, `3D3`, `ns(n+1)s`, `ns(n+1)p`) before replacing `divalent_e1.rs`.

## Acceptance criteria for replacing `divalent_e1.rs`

Before wiring unified CC into `crates/fugu/src/divalent.rs` and deleting `crates/fugu/src/dcb/divalent_e1.rs`, the replacement method must satisfy all of the following uniformly across `24Mg`, `40Ca`, `88Sr`, `138Ba`, and `174Yb` with zero species-specific branching:

- `E(1P1)` within `~2%` of experiment across `Mg, Ca, Sr, Ba, Yb`.
- `|d(1S0-1P1)|` and `|d(1S0-3P1)|` matching or beating `divalent_e1.rs` on `Mg, Ca, Sr, Ba` (`<= 2%` on `1P1`, `<= 5%` on `3P1`) and reaching `<= 5%` on `174Yb`.
- `174Yb 6s6p 1P1 g_J` within `~0.02` of `1.035` and `6s6p 3P1 g_J` within `~0.005` of `1.4928`.
- Preserve `EE-EOM-CCSD`'s gains on `1D2` lifetimes (`Ca, Sr, Ba, Yb`), `3P2` M1 decay, and ground `alpha0`.
- Cached disk lookup via `crates/fugu/src/disk_cache.rs` with uncached solve times practical for CI/catalog builds.
