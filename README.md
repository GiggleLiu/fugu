<p align="center">
  <img src="assets/fugu-logo.png" alt="fugu pufferfish logo" width="128">
</p>

<h1 align="center">fugu</h1>

`fugu` is a pure-Rust atomic structure library and command-line tool for Rydberg atom array scientists, named after the pufferfish whose inflated defense mirrors a high-$n$ Rydberg blockade sphere. It computes alkali and alkaline-earth spectra, dipole matrix elements, continuum-complete dynamic polarizabilities, tune-out and clock magic wavelengths, dilute-vapor dielectric constants, radiative and blackbody lifetimes, DC Stark and magnetic Zeeman plus diamagnetic maps, two-photon excitation Rabi budgets, and non-perturbative two-atom blockade potentials $V(R, \theta)$.

The physics core combines a Gauss-Lobatto FE-DVR radial basis, self-consistent relativistic ZORA frozen-core Dirac-Fock, exact $j$-subshell RPA core response, two-panel Chebyshev-Seaton R-matrix matching, $x = \sqrt{r}$ Numerov radial integration, Patenotte high-frequency sum-rule subtraction, and Lu-Fano multichannel quantum defect theory for divalent `Sr` and `Yb`. Atomic data come from a provenance-backed database of 13 isotopes: `6Li`, `7Li`, `23Na`, `39K`, `41K`, `85Rb`, `87Rb`, `133Cs`, `223Fr`, `88Sr`, `87Sr`, `174Yb`, and `171Yb`.

## Install

Building from source requires Rust 1.88 or newer:

```bash
make install    # builds fugu in release mode and installs into ~/.cargo/bin
```

## Quick start

```bash
fugu verify                                   # run fast 6-check core verification
fugu verify --all                             # run full 44-case user-workflow benchmark suite
fugu level 87Rb 70S1/2                        # binding energy, quantum defect, and 1-sigma uncertainty
fugu transition 87Rb 5S1/2 4D5/2 --multipole e2  # cutoff-free FE-DVR electric-quadrupole transition
fugu transition 87Rb 70S1/2 70P3/2 --e-field-v-m 1.0  # microwave single-photon Rabi frequency
fugu pol 87Rb 70S1/2 --wavelength 1064 --waist-um 0.8 --beam bottle --power-mw 5  # LG01 bottle trap
fugu lifetime 87Rb 70S1/2 --temp 300          # radiative + 300 K blackbody lifetime
fugu stark 87Rb 70S1/2 --e-min 0 --e-max 0.6  # non-perturbative DC Stark map
fugu forster 87Rb 59D3/2                      # near-resonant Forster channels + Stark E_res
fugu pair 87Rb 68S1/2 --species2 133Cs --state2 71S1/2  # heteronuclear Rb+Cs interaction curve
fugu pair 87Rb 53D3/2 --multipole-order 5     # C5 + C6 + C8 non-perturbative pair potential
fugu series 88Sr --l 2 --s 0 --j 2 --n-min 10 --n-max 22    # coupled 6-channel 1D2 MQDT across 4d6s
```

Every command prints formatted tables on a terminal and machine-readable JSON when `--json` is passed. Relativistic atomic cores cache automatically in `~/.cache/fugu`, making repeat queries finish in milliseconds.

## Documentation

Three Typst PDFs live in `docs/` and build cleanly into `docs/build/` via `make docs`, and `make pages` assembles the single-page release site into `_site/`:

| Document | Audience and purpose | Output | Source |
|---|---|---|---|
| Manual | Every CLI command, flag, unit, JSON schema, Rust API, and live 36-case conformance scorecard | `docs/build/fugu-manual.pdf` | `docs/manual.typ` |
| Tutorial | Worked Rydberg atom array use cases with live executed CLI output and plots | `docs/build/fugu-tutorial.pdf` | `docs/tutorial.typ` |
| Technical note | Algorithm derivations, key approximations, dev and sealed-holdout validation, and an honest analysis of the two-electron MQDT gap | `docs/build/fugu-note.pdf` | `docs/note/note.typ` |

Building the PDFs locally requires Typst 0.13 or newer and Python 3 with `numpy` and `matplotlib`.

## Repository layout

| Path | Contents |
|---|---|
| `crates/fugu/` | Core atomic-structure and Rydberg-array Rust library plus physics benchmarks |
| `crates/fugu-cli/` | Primary `fugu` CLI binary plus CLI contract tests |
| `atoms/` | Provenance-backed JSON database of 13 isotopes |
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

Alkali energies, high-$l$ polarization states, ground-state continuum polarizabilities, tune-out wavelengths, Stark/Zeeman maps, lifetimes, and pair blockade curves are verified against published experiments. Divalent `Sr` and `Yb` currently provide perturbed MQDT energy spectra, channel mixing fractions, `1S0` asymptotic $C_6$, and tabulated CI clock magic wavelengths; generic first-principles divalent dipole matrix elements, lifetimes, Lande $g$-factors, and hyperfine $FJ$ frame transformations remain open work documented in `docs/note/note.typ`.

## License

[Apache License 2.0](LICENSE).
