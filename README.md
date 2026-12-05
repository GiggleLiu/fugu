<p align="center">
  <img src="assets/fugu-logo.png" alt="fugu pufferfish logo" width="128">
</p>

<h1 align="center">fugu</h1>

`fugu` is a pure-Rust atomic structure library and command-line tool for Rydberg atom array scientists, named after the pufferfish whose inflated defense mirrors a high-$n$ Rydberg blockade sphere. It computes alkali and alkaline-earth spectra, dipole matrix elements, continuum-complete dynamic polarizabilities, tune-out and clock magic wavelengths, dilute-vapor dielectric constants, radiative and blackbody lifetimes, DC Stark and magnetic Zeeman plus diamagnetic maps, two-photon excitation Rabi budgets, and non-perturbative two-atom blockade potentials $V(R, \theta)$.

The physics core combines a Gauss-Lobatto FE-DVR radial basis, self-consistent relativistic ZORA frozen-core Dirac-Fock, nonlocal Brueckner $\Sigma_1$ core-valence correlation, full nonlocal $j$-subshell dipole and quadrupole TDHF-RPA exchange, a pure first-principles four-component Shabaev dual-kinetic-balance Dirac-Coulomb-Breit-QED engine (`fugu dcb`: all-order LCCSD, focal nonlinear `CBS-EA-CCSD(T)` with Dyson Brueckner plus 4c TDHF-RPA dipoles, direct threshold Dirac-Bloch $R$-matrix `EA-CCSD(T)` with two-body Gaunt, Shabaev SMS recoil, two-point high-$l$ extrapolation, and an all-order Bethe-Goldstone `pp`-ladder CBS tail, divalent Bloch-MQDT, and open-core `2v + 3p1h/4p1h` MR-RPA clocks with zero empirical $\lambda_l$ scaling), two-panel Chebyshev-Seaton R-matrix matching, exact $C^1$ FE-DVR bridge-node hybrid Rydberg matching with direct blackbody photoionization, shared-grid 4th-order Simpson $x = \sqrt{r}$ Numerov integration, Patenotte high-frequency sum-rule subtraction, pole-safe structurally cross-validated Lu-Fano MQDT fitting, high-$L$ ($F$ to $H$) and 3D/heteronuclear order-5 pair diagonalization, planar retarded QED Casimir-Polder Green's tensors (`fugu surface`), regularized Coulomb Green's-function Rydberg molecules (`fugu molecule`), and a two-electron valence `CI+MBPT(GW)+TDHF-RPA` solver. Atomic data come from a provenance-backed database of 28 neutral isotopes and singly charged trapped ions: `1H`, `6Li`, `7Li`, `23Na`, `39K`, `40K`, `41K`, `85Rb`, `87Rb`, `133Cs`, `223Fr`, `24Mg`, `40Ca`, `84Sr`, `86Sr`, `87Sr`, `88Sr`, `138Ba`, `171Yb`, `172Yb`, `173Yb`, `174Yb`, `9Be+`, `24Mg+`, `40Ca+`, `88Sr+`, `138Ba+`, and `171Yb+`, plus zero-shot arbitrary-$Z$ synthesis via `--ab-initio-z` and `--ab-initio-dcb`.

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
fugu dcb --z 88 --mass-number 226 --ion-charge 1 --ccsdpt     # 4c CBS-EA-CCSD(T) for uncataloged 226Ra+ (zero fit)
fugu dcb --z 37 --mass-number 87 --bloch-qdt --direct-cc      # direct threshold Bloch EA-CCSD(T)+PP QDT (S..G)
fugu dcb --z 38 --mass-number 88 --bloch-mqdt                 # pure ab initio 4c divalent Bloch-MQDT
fugu dcb --z 70 --mass-number 174 --divalent-clock            # open-4f14 2v+3p1h/4p1h MR-RPA clock solver
fugu surface 87Rb --material silica                           # planar retarded QED Casimir-Polder potential
fugu molecule 87Rb 35S1/2                                     # regularized Green's-function Rydberg dimer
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
| `atoms/` | Provenance-backed JSON database of 28 neutral isotopes and trapped ions |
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

One-valence calculations across exact `1H`, neutral alkalis, `Z_net = 2` trapped ions, and zero-shot `--ab-initio-z` / `--ab-initio-dcb` modes are verified against published experiments and exact analytical limits. With nonlocal Brueckner $\Sigma_1$, full nonlocal dipole and quadrupole TDHF-RPA exchange, and reduced-mass continuum Sternheimer response, `39K` and `87Rb` `F = 2` tune-out wavelengths reach `0.59 ppm` and `0.82 ppm`, calibrated static ground polarizabilities match within `0.63%`, and `87Rb` `5S1/2 - 6P3/2` matches within `+0.21%`. Divalent `24Mg`, `40Ca`, `88Sr`, `87Sr`, `138Ba`, `174Yb`, `173Yb`, and `171Yb` support perturbed MQDT spectra (including $F$ to $H$ series), pole-safe structurally cross-validated `fit-mqdt`, channel-weighted `E1`/`E2` dipoles, `300 K` lifetimes, perturbed Lande $g_J$ and $g_F$ Zeeman shifts, DC Stark maps, two-photon excitation ladders, order-5 3D and heteronuclear pair curves, planar Casimir-Polder Green's tensors, Green's-function Rydberg molecules, analytic $LS \to jj \to FJ$ nuclear-spin hyperfine mixing, and two-electron `CI+MBPT(GW)+TDHF-RPA` clock magic wavelengths.

The pure first-principles four-component engine (`fugu dcb`, zero empirical fitting from $(Z, A, q)$ alone) closes the heavy-$Z$ and open-core ceilings: focal nonlinear `CBS-EA-CCSD(T)` (`--ccsdpt`) predicts eight monovalent atoms and ions from `7Li` through uncataloged `226Ra+` within `-0.03%` to `+0.21%` on ionization energies, `-0.21%` to `+0.24%` on fine structure, `-0.38%` to `+0.31%` on principal dipoles, and `-0.75%` to `+0.14%` on static $\alpha_0$; direct threshold Dirac-Bloch $R$-matrix `EA-CCSD(T)` with two-body Gaunt, Shabaev SMS recoil, two-point high-$l$ extrapolation, and an all-order Bethe-Goldstone `pp`-ladder CBS tail (`--bloch-qdt --direct-cc`) reaches `0.00055` (`87Rb`) and `0.00098` (`133Cs`) seven-channel $S\text{--}F$ RMS quantum-defect error (`0.3` to `22 MHz` at $n = 70$, down to `4e-7` to `9e-7` on `87Rb 70P` at $l_{\mathrm{cc}} = 5$ and `133Cs 70F7/2`) and `+9.9 MHz` on `223Fr 70S`; divalent Bloch-MQDT (`--bloch-mqdt`) extracts symmetric $K_{\mathrm{eff}}(E)$ across all eight $(J, \pi)$ sectors (`88Sr` `1S0` within `-0.0006`); and open-core `2v + 3p1h/4p1h` MR-RPA (`--divalent-clock`) captures `174Yb`'s `4f^13 5d 6s^2` intruder at `27,100 cm^-1` (cutting `d(1P1)` error from `+16.6%` to `-3.3%`, `--ccsdpt` $\alpha_0 = 141.7\,a_0^3$), tightens `88Sr` $\Delta\alpha$ to `-1.20%`, and lands Group-12 open-$d^{10}$ dipoles within `0.5%` to `0.7%`.

Three physical boundaries remain explicit: (1) optical ground-to-Rydberg frequencies inherit the ground ionization-energy budget, which heavy-atom nuclear charge-radius uncertainty and two-loop QED bound near `1e-5` to `1e-4` without spectroscopic anchors (so sub-MHz optical lines rely on calibrated tables in `fugu`'s fast pipeline, while `--bloch-qdt --direct-cc` delivers MHz Rydberg binding and microwave search guides for uncataloged species); (2) pushing pure ab initio divalent $\Delta\alpha$ to the `0.2%` BBR clock metrology bar without experimental level calibration requires connected multi-valence triples on `3D1` and `4f^13 5d 6s 6p`; and (3) open-$4f^k$ lanthanide shells (`Er`, `Dy`) remain outside the closed-core one- and two-valence scope.

## License

[Apache License 2.0](LICENSE).
