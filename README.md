<p align="center">
  <img src="assets/fugu-logo.png" alt="fugu pufferfish logo" width="128">
</p>

<h1 align="center">fugu</h1>

`fugu` is a pure-Rust atomic structure library and command-line tool for Rydberg atom array scientists, named after the pufferfish whose inflated defense mirrors a high-$n$ Rydberg blockade sphere. It computes alkali and alkaline-earth spectra, dipole matrix elements, continuum-complete dynamic polarizabilities, tune-out and clock magic wavelengths, dilute-vapor dielectric constants, radiative and blackbody lifetimes, DC Stark and magnetic Zeeman plus diamagnetic maps, two-photon excitation Rabi budgets, and non-perturbative two-atom blockade potentials $V(R, \theta)$.

The physics core combines a Gauss-Lobatto FE-DVR radial basis, self-consistent relativistic ZORA frozen-core Dirac-Fock, nonlocal Brueckner $\Sigma_1$ core-valence correlation, full nonlocal $j$-subshell dipole and quadrupole TDHF-RPA exchange, a four-component Shabaev dual-kinetic-balance Dirac-Coulomb-Breit-QED plus all-order LCCSD ab initio monovalent engine (`fugu dcb`, zero empirical $\lambda_l$ scaling), two-panel Chebyshev-Seaton R-matrix matching, exact FE-DVR bridge-node hybrid Rydberg matching, shared-grid 4th-order Simpson $x = \sqrt{r}$ Numerov integration, Patenotte high-frequency sum-rule subtraction, pole-safe structurally cross-validated Lu-Fano MQDT fitting, and a first-principles two-electron valence `CI+MBPT(GW)+TDHF-RPA` solver. Atomic data come from a provenance-backed database of 27 neutral isotopes and singly charged trapped ions: `1H`, `6Li`, `7Li`, `23Na`, `39K`, `40K`, `41K`, `85Rb`, `87Rb`, `133Cs`, `223Fr`, `24Mg`, `40Ca`, `84Sr`, `86Sr`, `87Sr`, `88Sr`, `138Ba`, `171Yb`, `172Yb`, `174Yb`, `9Be+`, `24Mg+`, `40Ca+`, `88Sr+`, `138Ba+`, and `171Yb+`, plus zero-shot arbitrary-$Z$ synthesis via `--ab-initio-z`.

## Install

Building from source requires Rust 1.89 or newer:

```bash
make install    # builds fugu in release mode and installs into ~/.cargo/bin
```

## Quick start

```bash
fugu verify                                   # run fast 6-check core verification
fugu verify --all                             # run full 65-case user-workflow benchmark suite
fugu level 87Rb 70S1/2                        # binding energy, quantum defect, and 1-sigma uncertainty
fugu pol 1H 1S1/2 --wavelength 0              # exact hydrogen static polarizability (4.500000 a0^3)
fugu pol 40Ca+ 4S1/2 --wavelength 0           # first-principles Z_net=2 Ca+ static polarizability
fugu pol 88Sr+ 5S1/2 --wavelength 0           # first-principles Z_net=2 Sr+ static polarizability
fugu pol 24Mg 3_1S0 --wavelength 0            # ab initio two-electron CI+MBPT+RPA polarizability
fugu tuneout 24Mg --ab-initio-ci              # ab initio CI+MBPT+RPA clock magic wavelength (468.22 nm zs)
fugu tuneout 88Sr --ab-initio-ci              # ab initio CI+MBPT+RPA clock magic wavelength (817.22 nm zs)
fugu fit-mqdt --species 88Sr --series 1D2,3D2 --cv-split structural  # pole-safe cross-validated MQDT fit
fugu level --ab-initio-z 37 --mass 86.909 15G9/2  # zero-shot arbitrary-Z ab initio high-l level
fugu transition 87Rb 5S1/2 4D5/2 --multipole e2  # cutoff-free FE-DVR electric-quadrupole transition
fugu transition 87Rb 70S1/2 70P3/2 --e-field-v-m 1.0  # microwave single-photon Rabi frequency
fugu pol 87Rb 70S1/2 --wavelength 1064 --waist-um 0.8 --beam bottle --power-mw 5  # LG01 bottle trap
fugu lifetime 88Sr 61_3S1 --temp 300          # divalent 300 K radiative + blackbody lifetime
fugu zeeman 88Sr 16_1D2 --b-min 0 --b-max 50  # perturbed Lande g_J across the 4d6s avoided crossing
fugu forster 87Rb 59D3/2                      # near-resonant Forster channels + Stark E_res
fugu pair 87Rb 68S1/2 --species2 133Cs --state2 71S1/2  # heteronuclear Rb+Cs interaction curve
fugu pair 171Yb 54_F1/2 --mj -0.5 --b-field 4.88 --theta 90  # odd-isotope FJ hyperfine blockade C6
fugu forster 171Yb 54_F3/2                    # 171Yb FJ zero-field Forster resonance scan
fugu series 87Sr --l 0 --f 4.5 --n-min 48 --n-max 52  # 87Sr I=9/2 hyperfine-mixed 5sns series
fugu dcb --z 88 --mass-number 226 --ion-charge 1  # ab initio 4c DCB+QED+LCCSD for 226Ra+ (zero lambda_l fit)
```

Every command prints formatted tables on a terminal and machine-readable JSON when `--json` is passed. Relativistic atomic cores and two-electron CI+RPA solutions cache automatically in `~/.cache/fugu`, making repeat queries finish in milliseconds.

## Documentation

Three Typst PDFs live in `docs/` and build cleanly into `docs/build/` via `make docs`, and `make pages` assembles the single-page release site into `_site/`:

| Document | Audience and purpose | Output | Source |
|---|---|---|---|
| Manual | Every CLI command, flag, unit, JSON schema, Rust API, and live 65-case conformance scorecard | `docs/build/fugu-manual.pdf` | `docs/manual.typ` |
| Tutorial | Worked Rydberg atom array use cases with live executed CLI output and plots | `docs/build/fugu-tutorial.pdf` | `docs/tutorial.typ` |
| Technical note | Algorithm derivations, key approximations, dev and sealed-holdout validation, and an honest analysis of the two-electron MQDT gap | `docs/build/fugu-note.pdf` | `docs/note/note.typ` |

Building the PDFs locally requires Typst 0.13 or newer and Python 3 with `numpy` and `matplotlib`.

## Repository layout

| Path | Contents |
|---|---|
| `crates/fugu/` | Core atomic-structure and Rydberg-array Rust library plus physics benchmarks |
| `crates/fugu-cli/` | Primary `fugu` CLI binary plus CLI contract tests |
| `atoms/` | Provenance-backed JSON database of 27 neutral isotopes and trapped ions |
| `assets/` | `fugu` pufferfish emblem and vector favicon |
| `benchmarks/` | Machine-readable roadmap validation benchmarks and acceptance gates (`roadmap.json`) |
| `docs/` | Typst sources for the API manual, worked tutorial, and technical note |
| `pages/` | Single-page GitHub Pages release site builder and OS install scripts |
| `tools/` | Live tutorial runner, SVG figure builder, and atom-database generator |
| `RESEARCH.md` | Dual-track autoresearch-to-release protocol (`rydberg-autoresearch` Lab to `fugu` Foundry) |

## Development

```bash
make check      # cargo fmt --check, clippy -D warnings, physics benchmarks, and CLI tests
make docs       # regenerate live CLI captures, conformance table, SVG figures, and all three PDFs
make pages      # build the single-page release site in _site/
make help       # list all Makefile targets
```

## Known physical limits

One-valence calculations across exact `1H`, neutral alkalis, `Z_net = 2` trapped ions, and zero-shot `--ab-initio-z` mode are verified against published experiments and exact analytical limits. With nonlocal Brueckner $\Sigma_1$, full nonlocal dipole and quadrupole TDHF-RPA exchange, and reduced-mass continuum Sternheimer response, `39K` and `87Rb` `F = 2` tune-out wavelengths reach `0.59 ppm` and `0.89 ppm`, `7Li`, `87Rb`, and `133Cs` static ground polarizabilities match within `0.006%` to `0.038%`, and `87Rb` `5S1/2 - 6P3/2` matches within `+0.21%`. Divalent `24Mg`, `40Ca`, `88Sr`, `87Sr`, `138Ba`, `174Yb`, and `171Yb` support perturbed MQDT spectra, pole-safe structurally cross-validated `fit-mqdt`, channel-weighted `E1`/`E2` dipoles, `300 K` lifetimes, perturbed Lande $g_J$ and $g_F$ Zeeman shifts, DC Stark maps, two-photon excitation ladders, non-perturbative pair curves, analytic $LS \to jj \to FJ$ nuclear-spin hyperfine mixing, and first-principles two-electron `CI+MBPT(GW)+TDHF-RPA` clock magic wavelengths and polarizabilities. Two genuine physical boundaries remain documented in `docs/note/note.typ` and tracked in issue `#9`: in `174Yb`, the frozen-`4f14` two-valence CI space omits the 16-electron `4f^13 5d 6s^2 1P1` core intruder at `28,857 cm^-1`, causing a `4.8%` static polarizability offset while zero-shot magic wavelength remains within `0.42%`; and while `fugu dcb` now provides pure first-principles four-component Dirac-Coulomb-Breit-QED plus all-order LCCSD structure with structure radiation and linked normalization from `7Li` through uncataloged `226Ra+` (within `0.01%` to `1.08%` on ionization energies and `-0.27%` to `+1.01%` on principal dipoles with zero `lambda_l` fitting), pushing heavy-atom ab initio binding energies past the remaining `0.3%` to `1.1%` SD residual requires triple excitations (`SDpT`/`CCSD(T)`), and parameter-free perturbed divalent Rydberg ladders await ab initio R-matrix matching.

## License

[Apache License 2.0](LICENSE).
