# Strontium clock dynamics

Start with the [two-page survey](sr-clock-survey.pdf) or its [standalone Typst source](sr-clock-survey.typ). The [longer review](review.pdf) discusses the evidence, channel inventory, field model and proposed experiments. [NOTES.md](NOTES.md) and [references.bib](references.bib) cover 23 papers and one data record. This package contains no journal full texts.

## Try the laboratory simulator

Run the [experiment files](../../crates/fugu-cli/tests/data/lab) from the Fugu repository root. The [lab guide](../../docs/lab.md) describes the controls, units and readout. The input files document their assumptions. The two hold examples use different apparatus conditions, so their survival fractions cannot isolate an isotope effect.

```sh
cargo build -p fugu-cli
for problem in crates/fugu-cli/tests/data/lab/*.json; do
    target/debug/fugu lab --problem "$problem"
done
```

## Check field ramps against a dense master equation

From the repository root, run the independent SciPy calculation with the native executable.

```sh
python3 articles/2027-01-01-sr-dynamics-review/check_ramps.py --fugu target/debug/fugu
```

Eight seeded synthetic sequences combine electric and magnetic ramps, pulse phase, probe intensity, trap depth, jumps and loss. The reference propagates a full four-state density matrix in the common rotating frame with DOP853. The maximum discrepancy over all matrix elements at eleven times per sequence was 2.31 × 10⁻¹⁰ or less. This checks the implementation of the equations. It does not establish experimental accuracy.

## Reproduce the pulse controls

Run these commands from the fugu repository root with the release binary present. Both scripts require only the Python standard library. Change the script directory if you extracted the archive elsewhere.

```sh
study=articles/2027-01-01-sr-dynamics-review
python3 "$study/check_pulse.py"
python3 "$study/field_ramsey.py"
```

The first script checks population return, leakage, finite Ramsey pulses and pure dephasing. The second checks an idealized weak-field ⁸⁸Sr Ramsey sequence using [Origlia et al.](https://doi.org/10.1103/PhysRevA.98.053443). It assumes resonant pulses and programs the integrated phase on the second pulse. Only the dark interval sees the electric and magnetic perturbations. Both scripts use controlled synthetic inputs. Their tolerances test numerical propagation. They say nothing about the uncertainty of laboratory coefficients.

## Reproduce the data diagnostic and PDF

Run from this directory. The analysis was checked with NumPy 2.0.2, SciPy 1.13.1, Matplotlib 3.9.4 and Typst 0.15.1. The public ZIP is 24.6 kB. Its published checksum is checked by the analysis script. The PDF compiles from the supplied SVG and bibliography without the ZIP or Python.

```sh
curl --fail --location 'https://zenodo.org/records/16621155/files/standard_readout.zip?download=1' --output standard_readout.zip
python3 balance.py standard_readout.zip --endpoints endpoints.csv --holds holds.csv
python3 plot.py endpoints.csv balance.svg
typst compile review.typ review.pdf
typst compile sr-clock-survey.typ sr-clock-survey.pdf
```

The derived table [endpoints.csv](endpoints.csv) and plot [balance.svg](balance.svg) use the standard-readout data of Jonathan Dolde, Dhruva Ganapathy, Shimon Kolkowitz and Xin Zheng, [Zenodo version 1](https://doi.org/10.5281/zenodo.16621155), licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes include fitting controls, integrating measured excited signals, fitting conditional coefficients and withholding the last ground signal in each series. The experiment is described by [Dolde et al.](https://doi.org/10.1103/f6pt-flnt).

Each row pairs one ground-prepared control with one excited-prepared series at the recorded JSON depth. The suffix identifies the original array, without asserting a density assignment. The time coordinate follows the paper in seconds. Signals retain their published scale. A and g are the fitted ground-control amplitude and loss rate. The coefficient q absorbs the relative detection gain between channels. The final observed ground signal, its supplied error and the estimate are yg_last, yg_err_last and yg_pred_last. The relative absolute error is a fraction. The plot shows signed percentage errors.

This is a conditional diagnostic. The last excited sample enters the integral. The error columns are used as relative weights. The archive contains signed signals, with no complete covariance or calibration record. Neither the fitted coefficients nor the observed residuals should be interpreted as estimates of isotope lifetimes or intrinsic model uncertainty. The next check withholds the curves at an entire depth during rate fitting.

## Predict the curves at an omitted depth

Run from the article directory, using the same public ZIP, Python environment and locally built CLI.

```sh
python3 validate_lab.py standard_readout.zip --fugu ../../target/debug/fugu --output depth_validation.csv
```

For each isotope and archive suffix, withhold each of the five interior depths in turn. Fit only the two adjacent settings for that prediction. The ground-prepared control constrains ground loss. A joint weighted fit of both excited-prepared signals at each calibration setting estimates return, excited loss, mean-field pair loss and one common signal amplitude. The fits use independent nonnegative rates and the supplied measurement errors as weights. Linearly interpolate all four rates in the recorded JSON depth. The target's control and signal traces never enter its rate fits.

The script ran **20 native simulations**. Each native ground and excited population agreed within 10⁻⁸ absolute error with an independent analytic decay and numerical quadrature calculation at the same rates. To compare shapes, divide both measured channels by the first measured excited signal at 0.1 s. Divide both predicted channels by the corresponding simulated value. Exclude that first time from the mean absolute error (MAE) of each curve. Medians below are percentage points of the initial excited signal.

| Isotope | Held-out pairs of curves | Ground MAE | Excited MAE |
| --- | ---: | ---: | ---: |
| ⁸⁷Sr | 10 | 1.80 | 2.84 |
| ⁸⁸Sr | 10 | 0.52 | 2.93 |

The largest excited-channel MAE was 6.75 points for ⁸⁷Sr at 50 recoil energies, suffix 1. Several predictions share calibration settings. These numbers describe interpolation within this dataset. Absolute calibration, thermal averaging of trap depth, differences in channel gains and shot covariance remain unresolved. The conditional endpoint errors above use a different denominator and test.

The [derived rates and errors](depth_validation.csv) use the [same Zenodo data](https://doi.org/10.5281/zenodo.16621155) by Dolde, Ganapathy, Kolkowitz and Zheng under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Each row gives the isotope, archive suffix, omitted depth, two calibration depths, fractional errors and four interpolated rates in s⁻¹.
