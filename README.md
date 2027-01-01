<p align="center">
  <a href="https://giggleliu.github.io/fugu/"><img src="assets/fugu-logo.svg" width="112" alt="fugu"></a>
</p>

<h1 align="center">fugu</h1>

<p align="center">
  Atomic structure and pair interactions for Rydberg atom arrays<br>
  <a href="https://giggleliu.github.io/fugu/cards/"><strong>Try it in your browser</strong></a> ·
  <a href="#installation">Installation</a> ·
  <a href="https://giggleliu.github.io/fugu/#manuals-heading">Manual and tutorial</a> ·
  <a href="https://github.com/GiggleLiu/fugu/blob/main/docs/public-api.md">Rust API</a>
</p>

**fugu** is a pure Rust library and command-line tool for designing neutral-atom
and trapped-ion experiments. Explore **28 neutral isotopes and ions** in the
[browser calculator](https://giggleliu.github.io/fugu/cards/), including
[Rb](https://giggleliu.github.io/fugu/cards/Rb.html),
[Cs](https://giggleliu.github.io/fugu/cards/Cs.html),
[Sr](https://giggleliu.github.io/fugu/cards/Sr.html),
[Yb](https://giggleliu.github.io/fugu/cards/Yb.html) and
[Ca⁺](https://giggleliu.github.io/fugu/cards/Ca+.html).

## Features

- **Spectroscopy** — calculate energy levels, quantum defects, transition frequencies and electric dipole and quadrupole matrix elements.
- **Optical traps** — find magic and tune-out wavelengths, polarizabilities and light shifts.
- **Lifetimes** — resolve spontaneous decay and blackbody-induced transitions at a chosen temperature.
- **[Lab dynamics](docs/lab.md)** — simulate clock pulses, field ramps and noise, then separate state transfer, trap loss and Ramsey contrast.
- **External fields** — map Stark and Zeeman shifts and follow hyperfine levels with Breit–Rabi curves.
- **Rydberg pairs** — compute angle-dependent potentials, C₆ coefficients, Förster resonances and blockade radii for identical or mixed species.

Use measured spectra and quantum defects from the catalog, or run first-principles
calculations with the relativistic Dirac–Coulomb–Breit solver. Add `--json` to
inspect the methods behind each result or use the output in a script.

## Installation

**macOS and Linux**

```sh
curl -fsSL https://giggleliu.github.io/fugu/install.sh | sh
```

**Windows PowerShell**

```powershell
irm https://giggleliu.github.io/fugu/install.ps1 | iex
```

Run `fugu verify` to check the installation. You can also
[download a binary](https://giggleliu.github.io/fugu/#install-heading) or run
`make install` from a clone of this repository with Rust 1.89 or newer.

## Example · ⁸⁷Rb blockade

How far apart can two ⁸⁷Rb atoms in the 70S₁/₂ state be and still block each other?

```sh
fugu pair 87Rb 70S1/2
fugu lifetime 87Rb 70S1/2 --temp 300
```

At Ω/2π = 2 MHz, fugu predicts a **blockade radius of 8.69 µm** for
mⱼ = ½ and θ = 0°. At 300 K, the predicted lifetime is **145 µs** including
blackbody photoionization.

## Feature coverage at experimental precision

Across **18 atoms and ions** and **17 property groups**, fugu matches experiment
within 3σ in **1,424 of 2,500 checks**. These include 140 of 177 lifetime checks
and 129 of 162 Stark polarizability checks.

<p align="center">
  <a href="https://github.com/GiggleLiu/fugu/blob/main/benchmarks/ground_truth/SUMMARY.md"><img src="assets/benchmarks.svg" width="440" alt="Feature coverage at experimental precision by atom or ion and property group"></a>
</p>

Darker green means a larger share of checks fall within three times the published
uncertainty. Pink marks zero passes and white marks untested combinations.
The counts include 5 checks without a result.

[Full results](https://github.com/GiggleLiu/fugu/blob/main/benchmarks/ground_truth/SUMMARY.md) ·
[Scoring method](https://github.com/GiggleLiu/fugu/tree/main/benchmarks/ground_truth) ·
[Lab dynamics scorecard](benchmarks/lab/SUMMARY.md) ·
[Apache 2.0](LICENSE)
