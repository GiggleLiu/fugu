# Perturbative triples check for odd J = 1

This is an offline diagnostic for [issue #16](https://github.com/GiggleLiu/fugu/issues/16).
It reads one unmodified JSON report per isotope. In `crates/fugu/src/dcb/cc/driver.rs`,
`ee_properties` writes the original `energy_cm` and a separate signed `triples_shift_cm`
on the same root. The script checks the base energy against `energy_au` and the ground E1
line before adding the shift once. No separate CCSD run or matching between runs is needed.

## Reproduce

Run the lightweight checks from the repository root with
`python3 -m unittest pages.tests.test_ee_triples`.

For the expensive calculation, run these steps sequentially in a separate build directory.
They use the [benchmark](superpowers/reports/2026-12-11-ee-eom-ccsd-divalent-benchmark.md)
Sr v8 and Yb v6 settings. The `--no-pol` option skips static polarizabilities.

```sh
set -eu
out=target/ee-triples
mkdir -p "$out"
git rev-parse HEAD > "$out/commit.txt"
cargo build --locked --release -p fugu-cli --target-dir "$out/build"
fugu="$out/build/release/fugu"
"$fugu" --no-cache --json dcb --cc --triples --no-pol --z 38 --mass-number 88 \
  --l-max 4 --n-virt 8 --core-min-ha=-2.5 --r-max 30 --n-spans 32 > "$out/88Sr.json"
python3 tools/ee_triples.py "$out/88Sr.json" atoms/88Sr.json > "$out/88Sr-diagnostic.json"
"$fugu" --no-cache --json dcb --cc --triples --no-pol --z 70 --mass-number 174 \
  --l-max 4 --n-virt 6 --core-min-ha=-0.8 --r-max 30 --n-spans 32 > "$out/174Yb.json"
python3 tools/ee_triples.py "$out/174Yb.json" atoms/174Yb.json > "$out/174Yb-diagnostic.json"
```

Check `active_core_electrons` against the intended 10 for Sr and 16 for Yb. Keep the raw
reports with the diagnostics. Errors are calculated minus catalog values. The signed gap
is the singlet energy minus the triplet energy before and after adding their respective
shifts. Compare the absolute errors to see if either energy or the gap improves.

## Root identity and limits

The driver reports two odd J = 1 roots without LS assignments. A provisional match needs
both an unshifted Landé factor within 0.25 of the LS value (1 for singlet, 1.5 for
triplet) and a larger calculated ground-state E1 magnitude for the singlet.
The window is half the separation of the two LS factors. Ties or conflicting
assignments yield `assignment=ambiguous` and only raw root results.
Missing evidence or mismatched input causes an error.

Catalog energies and E1 magnitudes enter only the comparison after assignment.
The reported E1 percentage error uses the unshifted CCSD magnitude and is
unavailable for a zero reference magnitude.

The diagnostic cannot resolve Yb's separate 4f-hole perturber gap from two roots.
That needs more roots and independent configuration or overlap evidence. The shifts
leave the reported E1 amplitudes, Landé factors, wavefunctions and lifetimes unchanged.
Use the result to evaluate energy shifts only. The full cross-species criteria for
replacing the low-lying E1 solver still apply.
