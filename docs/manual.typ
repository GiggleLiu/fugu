// fugu command-line and library API manual.
// Build from repository root:  make manual
#let root = sys.inputs.at("artifacts", default: "../target/manual")
#let cli = json(root + "/cli-reference.json")
#let commands = cli.commands

#let ink = rgb("253a34")
#let teal = rgb("277765")
#let pale = rgb("eef2ef")
#set document(title: "fugu manual", description: "CLI and Rust API contract " + cli.contract_version)
#set page(paper: "a4", margin: (x: 2cm, y: 2cm), numbering: "1")
#set text(font: "New Computer Modern", size: 10pt, fill: ink)
#set par(justify: false, leading: .62em, spacing: .9em)
#set heading(numbering: "1.")
#show heading.where(level: 1): set text(size: 15pt)
#show heading.where(level: 2): set text(size: 11.5pt)
#show link: set text(fill: teal)
#show raw: set text(font: "DejaVu Sans Mono", size: 8pt)
#show raw.where(block: true): it => block(width: 100%, inset: 8pt, radius: 3pt, fill: pale, breakable: true, it)
#set table(inset: 4.5pt, stroke: (x: none, y: .4pt + rgb("d6ded8")), align: left)
#let note(body) = block(width: 100%, inset: 9pt, fill: pale, stroke: (left: 2pt + teal), body)

#let semantics = (
  "atom": (
    purpose: [Inspect the built-in provenance-backed catalog of 28 neutral isotopes and singly charged alkaline-earth ions: `1H`, `6Li`, `7Li`, `23Na`, `39K`, `40K`, `41K`, `85Rb`, `87Rb`, `133Cs`, `223Fr`, `24Mg`, `40Ca`, `84Sr`, `86Sr`, `87Sr`, `88Sr`, `138Ba`, `171Yb`, `172Yb`, `173Yb`, `174Yb`, `9Be+`, `24Mg+`, `40Ca+`, `88Sr+`, `138Ba+`, and `171Yb+`.],
    outputs: [Terminal table or full JSON record containing every constant with unit, source citation, and uncertainty.],
  ),
  "level": (
    purpose: [Compute the binding energy, total energy, effective principal quantum number $n^*$, and quantum defect of a single hydrogenic, alkali, singly charged trapped-ion, even divalent, or odd-isotope `FJ` hyperfine divalent state, or any arbitrary atomic number $Z$ via `--ab-initio-z`. For divalent MQDT states, also reports the open-channel normalization $|Z_o|^2$, singlet and triplet amplitudes, and perturbed Lande $g_J$ or $g_F$.],
    outputs: [Binding energy in cm#super[-1], GHz, and Hartree atomic units; quantum defect; Lande $g$-factor; calculation method tag.],
  ),
  "hyperfine": (
    purpose: [Compute the magnetic-dipole constant $A$ of a bound fine-structure state outside a closed-shell core using the four-component calculation. The command requires nonzero nuclear spin and a localized orbital.],
    outputs: [Signed $A$ in MHz and its values at Dirac-Fock, Dirac-Fock plus M1 core polarization, Brueckner, Brueckner plus M1 core polarization, and with the quasiparticle residue. JSON includes the relative Bohr-Weisskopf shift, nuclear inputs, and the stored measurement when available. The quadrupole constant $B$ is unavailable.],
  ),
  "series": (
    purpose: [Tabulate an entire Rydberg series over principal quantum numbers `n_min..=n_max`. Supports alkali $(l, j)$ ladders, even divalent $(l, s, j)$ MQDT ladders across avoided crossings, and odd-isotope `171Yb`/`87Sr` $(l, F)$ hyperfine MQDT ladders via `--f`.],
    outputs: [Multi-row table or JSON array of `AlkaliLevel`, `DivalentLevel`, or `HyperfineMqdtLevel` records. The integer-`n` divalent series returns one row per requested level. A failed solve gives `n`, `status` set to `"unavailable"`, and `reason`. Check the status before reading energies.],
  ),
  "transition": (
    purpose: [Compute the transition frequency in GHz, vacuum wavelength in nm, Einstein $A$ rate, and reduced `E1` ($e a_0$) or `E2` ($e a_0^2$) matrix element via `--multipole e1|e2` across both alkali and divalent species. Low-lying alkali transitions use Brueckner $Sigma_1$ FE-DVR wavefunctions with full nonlocal dipole or quadrupole TDHF-RPA exchange, hybrid low-$n$ to Rydberg lines use exact FE-DVR bridge-node boundary-value matching, and Rydberg-Rydberg and divalent lines use shared-grid 4th-order Simpson $x = sqrt(r)$ Numerov integrals. Passing `--e-field-v-m` adds single-photon microwave or optical Rabi frequency and $pi$-pulse duration.],
    outputs: [Frequency in GHz, vacuum wavelength in nm, reduced `E1`/`E2` matrix element, maximum Zeeman coupling, Einstein $A$, and optional single-photon Rabi budget.],
  ),
  "lifetime": (
    purpose: [Sum spontaneous Einstein $A$ decay rates (including E2 quadrupole and fine-structure M1 channels for metastable ion $D$ states such as `40Ca+ 3D5/2`, `88Sr+ 4D5/2`, and `138Ba+ 5D5/2`) and Planck-weighted blackbody-radiation transition rates at arbitrary temperature $T$ for alkali, ion, divalent, and hyperfine-resolved odd-isotope `FJ` states such as `171Yb 54_F1/2`. By default `tau_total_us` reports the bound-bound lifetime (spontaneous + BBR bound-bound transitions), while `tau_total_with_pi_us` and `rate_bbr_pi_s_inv` separately report direct bound-free BBR photoionization. For divalent and hyperfine MQDT states at positive temperature, JSON reports both photoionization fields as `null` and explains why in `bbr_pi_reason`. The Rust fields are `Option<f64>`. At zero kelvin the photoionization rate is zero and the inclusive lifetime equals the bound-bound lifetime.],
    outputs: [Lifetimes in microseconds, rates in s#super[-1], and ranked decay/BBR channel list.],
  ),
  "cooling": (
    purpose: [Compute laser-cooling transition parameters on the primary cycling line: wavelength, natural linewidth $Gamma / (2 pi)$, saturation intensity $I_"sat"$, Doppler temperature $T_D$, and recoil velocity $v_r$.],
    outputs: [Cycling-transition table or JSON record with cooling parameters and provenance.],
  ),
  "breit-rabi": (
    purpose: [Diagonalize the ground-state hyperfine-plus-Zeeman Breit-Rabi Hamiltonian across a magnetic-field sweep for any isotope with nuclear spin $I > 0$.],
    outputs: [Sublevel energies and effective magnetic moments across the requested magnetic-field grid.],
  ),
  "catalog-export": (
    purpose: [Export complete `datasheet-v1` atomic-property data sheets (one JSON plus four CSVs per species) for the static catalog site, with configurable Rydberg spacing `--n-step` and `ab_initio` versus `semi_empirical` method tags.],
    outputs: [Species JSON and CSV data sheets under the target output directory.],
  ),
  "pol": (
    purpose: [Compute static or dynamic scalar, vector, and tensor polarizabilities in atomic units $a_0^3$. Ground alkali and ion states solve continuum-complete FE-DVR Sternheimer equations coupled to frequency-dependent $j$-subshell RPA core response plus the real-frequency valence-core Pauli-blocking counterterm $Delta alpha_"vc" (omega)$, returning both scalar $alpha_0$ and non-zero circular-light vector $alpha_1$ polarizabilities. Ground `1S0` and clock `3P0` states of helium and divalent alkaline-earth atoms use the first-principles two-electron `CI+MBPT(GW)+TDHF-RPA` solver. Excited Rydberg states use Patenotte high-frequency sum-rule subtraction. Passing `--waist-um` and `--beam gaussian|bottle` computes 3D paraxial finite-waist ponderomotive averaging over `TEM00` or `LG01` tweezers, and `--density` adds the dilute-vapor Clausius-Mossotti dielectric constant $epsilon_r$ and refractivity $n - 1$.],
    outputs: [Polarizability components in $a_0^3$, RPA core polarizability, optional finite-waist trap character and radial depth in MHz, and optional dielectric estimate.],
  ),
  "tuneout": (
    purpose: [Locate the zero-polarizability tune-out wavelength between the $D_1$ and $D_2$ lines for any alkali atom using reduced-mass Brueckner continuum Sternheimer plus full nonlocal RPA exchange and real-frequency valence-core Pauli blocking, including hyperfine ground-state shifts via `--state 5S1/2_F1` or `--state 5S1/2_F2`. For divalent `88Sr`, `87Sr`, `174Yb`, and `171Yb`, default mode reports the `1S0 - 3P0` clock magic wavelength from tabulated CI+all-order dipole sums, while `--ab-initio-ci` runs the first-principles two-electron `CI+MBPT(GW)+TDHF-RPA` solver. For divalent atoms without tabulated dipole tables such as `24Mg`, `40Ca`, and `138Ba`, `tuneout` runs the first-principles two-electron solver automatically, with `--zero-shot` omitting low-$n$ anchor calibration. Every JSON output includes a typed `provenance` block (`CalculationProvenance`).],
    outputs: [Vacuum tune-out or magic wavelength in nm, static `1S0` and `3P0` polarizabilities for CI+RPA runs, and typed provenance metadata.],
  ),
  "fit-mqdt": (
    purpose: [Run the pole-safe, cross-validated Lu-Fano MQDT fitter on either a custom JSON spectrum via `--input` or a built-in divalent series via `--species` and `--series`. Uses cotangent-pole Schur-complement parameterization, bounded column-equilibrated SVD Levenberg-Marquardt optimization, leave-block-out cross-validation, anti-pole-pinning guards, and SVD rank refusal on ill-conditioned inputs.],
    outputs: [Status, selected model tier, active pole energies, SVD condition number and effective rank, stray-pole and branch-swap audit counts, training RMS in cm#super[-1], and predicted query energies.],
  ),
  "stark": (
    purpose: [Diagonalize the non-perturbative DC electric-field Stark Hamiltonian $H_0 + E_z z$ across an alkali, even divalent, or odd-isotope `FJ` hyperfine manifold, tracking the dressed eigenstate by maximum bare-state overlap.],
    outputs: [Weak-field scalar DC polarizability in MHz/(V/cm)#super[2] and $a_0^3$, plus energy shift, overlap squared, and induced dipole moment at each electric-field step.],
  ),
  "zeeman": (
    purpose: [Diagonalize the magnetic-field Hamiltonian $H_0 + mu_B g_J m_j B + frac(1, 8) B^2 r^2 sin^2 theta$ across same-parity $Delta l = 0, plus.minus 2$ alkali, even divalent, and `FJ` hyperfine manifolds, capturing perturbed Lande $g_J$ or $g_F$ factors and high-$n$ diamagnetic shifts.],
    outputs: [Lande $g_J$ or $g_F$, expectation value $⟨ r^2 ⟩$, and per-field linear, diamagnetic, and total shifts in MHz.],
  ),
  "pair": (
    purpose: [Compute asymptotic van der Waals $C_6$ in GHz $mu$m#super[6], blockade radius $R_b = (frac(|C_6|, Omega))^(1/6)$, dominant Forster channels, discarded-space truncation estimates (`truncation_est_c6_ghz_um6` and `truncation_est_rel`), and non-perturbative pair potential curves $V(R, theta)$ versus separation $R$ and polar angle $theta$. Supports alkali homonuclear and heteronuclear pairs via `--species2`/`--state2`, external collinear or 3D `(E, B)` fields via `--e-field`/`--b-field` (with order-5 rank-3 octupole $V_(1,3) + V_(3,1)$ and exact $C_8^("dd-do")$ cross-terms in both collinear and 3D pair engines), unified `--forster` scanning, channel-weighted even divalent `1S0`/`3S1`/`1D2`/`3D2` pair curves, and `171Yb`/`87Sr`/`173Yb` nuclear-spin `FJ` hyperfine pair curves.],
    outputs: [Asymptotic $C_5$, $C_6$, $C_8$, discarded-space truncation estimate, blockade radius, field-shifted asymptotic energy, top Forster channels, and per-distance exact shift, perturbative shift, bare overlap squared, and strongest perturbing pair state.],
  ),
  "forster": (
    purpose: [Scan all dipole-coupled pair channels within a configurable zero-field defect window `|Delta_0| <= max_defect_mhz` for alkali homonuclear or heteronuclear pairs, even divalent pairs, and odd-isotope `FJ` hyperfine pairs, ranking near-resonant channels by defect and $C_3$ and solving for alkali Stark tuning fields $E_"res"$. Equivalent scanning is also accessible through `fugu pair --forster`.],
    outputs: [Ranked channel table with zero-field defect in MHz, resonant $C_3$ in GHz $mu$m#super[3], $C_6$ contribution, and solved tuning field $E_"res"$ in mV/cm.],
  ),
  "verify": (
    purpose: [Run built-in numerical and literature physics verification checks, stratified by reference class (`experimental`, `theoretical`, `exact_identity`). Default mode runs 6 fast core checks in under one second; `--all` runs the complete 69-case user-workflow benchmark suite (`28 experimental`, `30 theoretical`, `11 exact_identity`) spanning every simulation command across `1H`, `He`, `7Li`, `9Be`, `23Na`, `24Mg`, `39K`, `40Ca`, `87Rb`, `88Sr`, `87Sr`, `133Cs`, `138Ba`, `174Yb`, `171Yb`, `40Ca+`, `88Sr+`, `138Ba+`, arbitrary-$Z$ `--ab-initio-z`, `dcb`, pole-safe `fit-mqdt`, and two-electron `CI+MBPT(GW)+TDHF-RPA`.],
    outputs: [Pass/fail scorecard table with `ref_class` stratum summary or JSON array; exits with status 1 if any check fails.],
  ),
  "dcb": (
    purpose: [Run the pure ab initio four-component relativistic engine (Shabaev dual-kinetic-balance B-splines, two-parameter Fermi nucleus, static Breit interaction, Flambaum-Ginges or Ginges-Berengut QED radiative potentials, and four-component TDHF-RPA with zero empirical $lambda_l$ scaling). Supports monovalent LCCSD and focal nonlinear `CBS-EA-CCSD(T)` (`--ccsdpt`, Dyson Brueckner plus 4c TDHF-RPA dipoles), compact Dirac-Bloch R-matrix QDT (`--bloch-qdt`, plus direct threshold `EA-CCSD(T)` / `EA-CCSDT-1b` with two-body Gaunt, Shabaev SMS recoil, two-point high-$l$ extrapolation, and an all-order Bethe-Goldstone `pp`-ladder CBS tail via `--direct-cc`, `--ccsdt`, `--l-cc`), divalent Bloch-MQDT (`--bloch-mqdt`), and open-core `2v + 3p1h/4p1h` MR-RPA divalent clocks (`--divalent-clock`).],
    outputs: [Ab initio binding energies, fine-structure splittings, decomposed $D_1$/$D_2$ dipoles, static polarizabilities, $S$ to $G$ Ritz quantum-defect tables, divalent reaction matrices $K_"eff"(E)$, or open-core divalent clock $Delta alpha$ and magic wavelengths.],
  ),
  "ritz": (
    purpose: [Generate certified four-component Dirac-Bloch QDT Ritz quantum-defect series (`ab_initio_4c_bloch_qdt`) for any species and charge state, failing loudly on any unconverged SCF, coupled-cluster, or R-matrix step. Supports emitting `schema_version = 2` `series_meta` provenance JSON for inspection or atom-database ingestion.],
    outputs: [Certified per-series Ritz coefficients (`delta_0`, `delta_2`, `delta_4`), `series_meta` provenance block, and convergence audit flags.],
  ),
  "solve": (
    purpose: [Execute a self-contained JSON problem specification (`--problem <FILE>`, validated against `schemas/solve-problem.schema.json`) in explicit `ab_initio`, `measured_assisted`, or `catalog_default` mode with zero implicit catalog leakage, writing structured results and typed `CalculationProvenance` records to `--output <FILE>` or stdout.],
    outputs: [Structured JSON solution object (`SolveOutput`) containing per-task observables, uncertainties, and explicit provenance records.],
  ),
  "reference": (
    purpose: [Emit the live Clap CLI metadata as JSON so this manual stays synchronized with the compiled binary.],
    outputs: [JSON object listing `contract_version`, every subcommand, flags, defaults, and help strings.],
  ),
)

#align(center)[
  #image("../assets/fugu-logo.png", width: 52pt)
  #v(4pt)
  #text(size: 20pt, weight: "bold")[fugu manual] \
  #v(2pt)
  #text(size: 10.5pt, fill: luma(80))[Command-line contract #cli.contract_version · Rust library API · data formats]
]
#v(6pt)

#note[
  *Primary interface.* `fugu` is a self-contained Rust CLI and library for alkali and alkaline-earth atomic structure and Rydberg-array calculations. Every command emits readable tables on a terminal and structured JSON when `--json` is passed. Relativistic frozen-core Dirac-Fock and RPA core solutions cache automatically under `~/.cache/fugu` or `$FUGU_CACHE_DIR`; pass `--no-cache` to recompute from scratch.
]

= Conventions and units

All inputs and outputs use explicit, standard atomic-physics and laboratory units:

#table(
  columns: (auto, auto, 1fr),
  [*Quantity*], [*Unit*], [*Definition / notes*],
  [Binding energy $E_b$], [cm#super[-1], GHz, Ha], [Positive below the ionization threshold $I_p$; electronic energy $E = -E_b$ in reduced-mass Hartree $2 R_mu$.],
  [Transition frequency], [GHz, MHz], [$(Delta E) / h$ with CODATA 2018 $c = 299 thin 792 thin 458$ m/s.],
  [Vacuum wavelength $lambda$], [nm], [$10^7 / ((Delta E) / (h c))$ in vacuum; `0` means static DC field.],
  [Dipole matrix element], [$e a_0$], [Reduced matrix element $⟨ n_1 l_1 j_1 || d || n_2 l_2 j_2 ⟩$ in the Edmonds/Wigner-Eckart convention.],
  [Polarizability $alpha$], [$a_0^3$, MHz/(V/cm)#super[2]], [Atomic units $4 pi epsilon_0 a_0^3$; DC Stark shift $Delta nu = -frac(1, 2) alpha_"DC" E^2$.],
  [Electric and magnetic field], [V/cm, Gauss], [External fields aligned along quantization axis $hat(z)$.],
  [Pair coefficients $C_3$, $C_6$], [GHz $mu$m#super[3], GHz $mu$m#super[6]], [$V(R) = C_6 / R^6$ in frequency units $V / h$; positive $C_6$ denotes repulsion.],
  [Lifetimes $tau$], [$mu$s], [Inverse of total radiative plus blackbody transition rate.],
)

== State label syntax

Three unambiguous state label formats are accepted across all commands:

- *Alkali fine-structure and hyperfine states:* `<n><L><2J>/2` with optional `_F<F>`, for example `5S1/2`, `5S1/2_F1`, `6P3/2`, `53D3/2`, `70S1/2`, `45F7/2`.
- *Even-isotope divalent LS-coupled states:* `<n>_<2S+1><L><J>`, for example `60_1S0`, `61_3S1`, `16_1D2`, `16_3D2`, `20_3P1`.
- *Odd-isotope divalent `FJ` hyperfine states:* `<n_or_nu>_F<F>` or `<n_or_nu>_<L>_F<F>`, for example `54_F1/2`, `54.28_S_F1/2`, `54_F3/2`, `50_S_F9/2`.

For an odd-parity level with mixed $p$ and $f$ character, use `<nu>_ODD_F<F>`.
For example, `fugu --json level 171Yb 33.0043773_ODD_F3/2` uses the effective quantum
number relative to the upper ionic hyperfine threshold (Kuroda et al., 2025, Table S33).
Supply a noninteger $nu$. The solver searches both orbital channels at fixed $F$ and
rejects ambiguous assignments or a nearest root farther than 0.01 in $nu$.

== Uncertainty estimation

For the normal mass component, use electronic levels without hyperfine labels. For example,
```sh
fugu --json transition 88Sr 5_1S0 5_3P1 --isotope-reference 86 --normal-mass-shift-only
```
The signed frequency is the second electronic energy minus the first, divided by Planck's constant. Multiply this frequency in MHz by the electron mass in u to obtain `k_nms_mhz_u`. The shift in MHz equals that coefficient times the difference between the reciprocal reference mass and the reciprocal requested mass. Both masses are evaluated neutral atomic masses, including for ions. Reversing the two states reverses the shift. The JSON records the energy methods and mass sources.

This diagnostic excludes the specific mass shift, field shift and empirical King fit. Its model uncertainty is unavailable. Do not add it to a prediction that already contains recoil. The default transition output remains unchanged.

For a one-valence atom, the experimental `--df-isotope-shift` diagnostic computes the normal mass, specific mass and field contributions on a common Dirac–Fock reference.
```sh
fugu --json transition 7Li 2S1/2 2P3/2 --isotope-reference 6 --df-isotope-shift
```
The sign is requested isotope minus reference isotope. Both states must be the lowest valence orbitals in their respective channels, with no hyperfine labels. Both isotopes need evaluated masses and charge radii. Use `--field-shift-only` to isolate the linear radius contribution. The calculation relaxes the core but omits correlation and higher recoil terms. Step and basis spreads describe numerical sensitivity only. The model uncertainty is unknown. Keep the fitted prediction and these diagnostics separate.

Where available, physics commands display an estimated 1-sigma $plus.minus$ uncertainty inline on the terminal using standard UTF-8 physics notation together with its physical basis and any active regime caveat, while `--json` emits the same numeric error budget under pure-ASCII keys inside an additive `"uncertainty"` object with structured `"components"` (`input_unc`, `numerical_unc`, `truncation_unc`, `model_discrepancy_status`, and optional `pole_proximity`). Calibrated alkali levels propagate per-series `series_meta` uncertainties (`sigma_mu`, `threshold_unc_cm`, and optional correlation) analytically via `propagate_ritz_level_sigma`; pair interactions propagate live discarded-space $Q$-space truncation estimates (`truncation_est_c6_ghz_um6`); divalent MQDT levels flag perturber-crossing proximity (`PoleProximityStatus`); uncalibrated frozen-core regimes and four-component convergence ladders (`compute_dcb_convergence_ladder`) mark `model_discrepancy_unquantified` explicitly rather than hiding systematic gaps inside inflated error bars.

== One-valence radiative transitions and lifetimes

Use `dcb --cc` to compute E1, E2 and M1 lines between the lowest bound S, P and D states in each angular channel. For a small lithium calculation, run

```sh
fugu --json dcb --cc --z 3 --mass-number 7 --l-max 2 --n-virt 2 --n-spans 24 --no-pol
```

For each line, the core responds at opposite frequencies in the two transition directions. The reported `reduced_me` is the geometric mean of the magnitudes of the two reduced matrix elements. Use `--no-relaxed` to hold core amplitudes fixed for moments and transitions. The separate `--no-pol` switch skips static polarizability.

The lifetime `lifetime_s` is the reciprocal of the sum of `einstein_a_s_inv` over lines with this upper state. Multiply a line’s rate by the upper state’s lifetime for its branching fraction. A null lifetime means the report contains no positive decay rate for that state. These estimates cover only the included channels. Check basis convergence and missing decay paths before comparing with experiment.

== Ground-state dispersion for identical closed-shell atoms

Use the experimental `dcb --cc --c6` mode for a finite-basis CCSD response calculation. For example, to compute the ground-state helium pair coefficient, run

```sh
fugu --json dcb --cc --c6 --z 2 --mass-number 4 --l-max 2 --n-virt 12 --n-spans 32
```

The two atoms share one reference and one imaginary-frequency sweep. The Casimir–Polder integral gives `c6_au` in atomic units. The absolute difference between the 16- and 24-node integrals measures quadrature sensitivity only. Basis and model uncertainties remain unknown. The separate `dcb --ccsdpt --c6` mode uses TDHF-RPA for the response.

The CCSD diagnostic uses one worker and disables disk caching. Its five-minute deadline includes setup. Lower it with `--c6-timeout-ms`. Before allocating the basis, the command checks an estimate of the main arrays against 512 MiB. Lower that budget with `--c6-memory-mib`. The estimate can reject a basis that would fit and does not cap process memory. The JSON report includes elapsed time and, when Linux exposes it, peak resident memory in bytes.

== Where a two-electron dipole element comes from

For an E1-allowed pair, fugu uses the first source that applies. The CI
magnitude takes the sign of the Coulomb amplitude for the same pair, with a
positive sign at zero.

#table(
  columns: (auto, 1fr, auto),
  [*Source*], [*Rule*], [*Example*],
  [`ci`], [Both levels are catalogued and the four-component CI table has the pair.],
    [`88Sr 5_3P0 6_3S1`],
  [`stored_literature`], [A published amplitude is embedded for the pair.],
    [`174Yb 6_1S0 6_1P1`],
  [`coulomb_low_level`], [At least one level is catalogued. The Coulomb integral is outside its tested range.],
    [`88Sr 5_3P2 7_3S1`],
  [`coulomb`], [The remaining pairs use the channel-weighted Coulomb integral.],
    [`88Sr 40_3S1 41_3P0`],
)

`transition --json` reports `e1_source` and `e1_note`. In `lifetime --json`,
each divalent E1 channel reports its source. Both commands set
`stored_literature` when output values depend on an embedded dipole and list
their JSON paths in `stored_literature_fields`. The fixed E1 error estimates apply to `coulomb`. A
lifetime carries an estimate only if every contributing channel has one.

== Global CLI flags

#table(
  columns: (auto, 1fr),
  [*Flag*], [*Effect*],
  [`--json`], [Print machine-readable JSON instead of formatted terminal tables.],
  [`--no-cache`], [Bypass `~/.cache/fugu` and solve frozen-core ZORA Dirac-Fock and RPA fresh.],
  [`--atom-file <PATH>`], [Load a custom isotope JSON file matching the `atoms/*.json` schema instead of the built-in catalog.],
  [`--ab-initio-z <Z>`], [Synthesize a zero-shot one-valence species from nuclear charge $Z$ alone without catalog quantum defects.],
  [`--ab-initio-mode <MODE>`], [Select the ab initio solver for `--ab-initio-z`: `zora` (default ZORA DFCP + RPA), `dcb` (4c Dirac-Bloch QDT; alias `--ab-initio-dcb`), or `ccsdpt` (4c CBS-EA-CCSD(T) Bloch-QDT; alias `--ab-initio-ccsdpt`).],
  [`--mass <AMU>`], [Nuclear mass in atomic mass units for `--ab-initio-z`; defaults to standard isotopic mass.],
  [`--charge <Z_NET>`], [Ionic charge for `--ab-initio-z`: `0` for neutral atoms ($Z_"net" = 1$), `1` for singly charged alkali-like ions ($Z_"net" = 2$).],
)

= Command reference

Every subcommand table below is generated directly from `fugu reference` so flag names and defaults match the compiled binary.

#for c in commands [
  == #raw("fugu " + c.name)
  #let sem = semantics.at(c.name, default: none)
  #if sem != none [
    #sem.purpose
  ] else [
    #c.about
  ]

  #if c.args.len() > 0 [
    #table(
      columns: (auto, auto, 1fr),
      [*Argument / Flag*], [*Default*], [*Description*],
      ..c.args.map(a => {
        let nm = if a.positional { raw("<" + a.id + ">") } else { raw(a.at("long", default: a.id)) }
        let def = if a.default != none { raw(a.default) } else if a.required { [_required_] } else { [none] }
        (nm, def, [#a.help])
      }).flatten()
    )
  ]
  #if sem != none [
    *Outputs.* #sem.outputs
  ]
]

= Atom database format

Built-in isotopes live in `atoms/*.json` at `schema_version = 2` and compile into the binary when the default `embedded-data` Cargo feature is enabled (`cargo build --no-default-features` compiles a zero-embedded-data build exposing `HAS_EMBEDDED_DATA = false` for strict `--atom-file` or `fugu solve` workflows). Every numeric constant carries an explicit `value`, `unit`, `source`, and optional `uncertainty`, and `python3 tools/build_atoms_db.py --check` reproduces all 28 files deterministically from the self-contained `atoms/sources/canonical_db.json` manifest.

```json
{
  "schema_version": 2,
  "species": "87Rb",
  "class": "alkali",
  "Z": { "value": 37, "unit": "1", "source": "IUPAC / NIST" },
  "core": "[Kr]",
  "mass_amu": { "value": 86.909180531, "unit": "u", "source": "AME2020 / NIST" },
  "nuclear_spin_I": { "value": 1.5, "unit": "1", "source": "NIST / Steck" },
  "Ip_cm": { "value": 33690.80484, "unit": "cm^-1", "uncertainty": 1e-5, "source": "Mack et al., PRA 83, 052515 (2011)" },
  "R_mu_cm": { "value": 109736.623008, "unit": "cm^-1", "source": "CODATA 2018" },
  "alpha_d_core_au": { "value": 9.076, "unit": "a0^3", "source": "Berl et al., PRA 102, 062818 (2020)" }
}
```

Alkali and trapped-ion records include `quantum_defects` with published or certified 4c Dirac-Bloch Ritz coefficients (such as computed `40Ca+` `F5/2` and `F7/2` series), nonempty coefficient lists ordered as $delta_0, delta_2, delta_4, dots$, per-series `series_meta` blocks (`source`, `convention`, `sigma_mu`, `threshold_unc_cm`, `n_min`, `n_max`), and low-$n$ calibration anchors. Legacy `schema_version = 1` files migrate automatically on load. Divalent records include `excited_core_thresholds_cm` and an `mqdt` block storing single-series and coupled `1D2`/`3D2` reaction-matrix parameters plus anchor energies. Users can pass any custom isotope JSON matching this schema via `--atom-file`.

= Rust library API

The `crates/fugu` crate exposes every solver directly for Rust applications and high-throughput parameter sweeps:

#table(
  columns: (auto, 1fr),
  [*Module / Type*], [*Primary public API*],
  [`fugu::atoms`], [`list_atoms()`, `load_atom(species)`, `load_atom_file(path)`, `AtomData::ab_initio(z, mass_amu, charge)`, `ATOM_SCHEMA_VERSION`, `HAS_EMBEDDED_DATA`, `RitzConvention`, `SeriesMeta`, `SeriesSource`.],
  [`fugu::provenance`], [`CalculationProvenance`, `InputMode`, `ElectronicDataSource`.],
  [`fugu::solve`], [`execute_solve_problem`, `SolveProblem`, `SolveOutput`, `SolveMode`, `SolveTask`, `SolveTaskResult`, `ProblemSpecies`, `SelfEnergyModel`, `HyperfinePolicy`, `TrainingLevel`.],
  [`fugu::fedvr::FeDvr`], [`graded_edges(...)`, `new(...)`, `build_zora_t(kappa, m_r)`, `build_poisson_kernels(k_max)`, `check_commutator_gauge(h1, h2)`.],
  [`fugu::core_df`], [`solve_frozen_core_rel_hf_znet`, `solve_rel_rpa_core_full`, `solve_rel_rpa_quadrupole_full`, `build_brueckner_sigma1`, `apply_rpa_dipole_to_vec`, `apply_rpa_quadrupole_to_vec`, `load_or_solve_core_znet` with JSON disk cache.],
  [`fugu::dcb`], [`NuclearModel`, `BSplineGrid`, `DkbChannelBasis`, `QedConfig`, `QedModel`, `BreitMode`, `DcbConfig`, `DiracFockAtom`, `validate_closed_core`, `Rpa4cSolution`, `Rpa4cWorkspace`, `LccsdConfig`, `Tier1CcsdptConfig`, `run_tier1_monovalent_ccsdpt_with_rpa`, `DcbCacheStore`, `PoleSpectrumCache`, `compute_dcb_convergence_ladder`, `compute_nuclear_radius_sensitivity`, `DirectBlochCcConfig`, `try_compute_ab_initio_ritz_table_bloch_qdt`, `try_compute_ab_initio_ritz_table_direct_bloch_cc`, `DivalentBlochMqdtWorkspace`, `DivalentClock4cConfig`, `solve_divalent_clock_4c`.],
  [`fugu::seaton::SeatonInterpolator`], [`new(r0, l_max)`, `new_znet(r0, l_max, z_net)`, `eval_fg(e_au, l)`, `mu_from_rmat_znet(e_au, l, r_mat)`, `verify_exact_hydrogenic_ion(n, l, eval_rmat)`.],
  [`fugu::numerov`], [`integrate_rydberg_wf_sqrt_znet`, `radial_e1_rydberg_znet`, `radial_e2_rydberg_znet`, `outer_logderiv_numerov`.],
  [`fugu::alkali::AlkaliAtom`], [`new(data)`, `level(n, l, j)`, `level_ab_initio_dfcp(...)`, `reduced_e1(...)`, `reduced_e2(...)`, `einstein_a_e2(...)`, `exact_hydrogen_e2_fedvr(...)`, `ground_dynamic_pol_au(...)`, `find_tune_out_nm(...)`, `polarizability(...)`, `ponderomotive_polarizability(...)`, `compute_ground_c6_au(...)`.],
  [`fugu::divalent::DivalentAtom`], [`new(data)`, `new_data_free(z, mass_amu)`, `level(n, l, s, j)`, `series(...)`, `reduced_e1`, `reduced_e2`, `compute_single_photon_drive`, `compute_lifetime`, `compute_stark_map`, `compute_zeeman_map`, `compute_pair_interaction`, `scan_forster_resonances`, `clock_magic_wavelength_nm()`, `ab_initio_ci_rpa(solve_magic, cache_dir)`.],
  [`fugu::mqdt_fit`], [`fit_mqdt_pole_safe(input)`, `build_builtin_mqdt_fit_input(data, series)`, `PoleSafeMqdtModel`, `MqdtFitInput`, `MqdtFitResult`.],
  [`fugu::ci_rpa`], [`solve_divalent_ci_rpa(z, solve_magic, low_n_anchors)`, `solve_divalent_ci_rpa_cached(...)`, `CiRpaResult::dynamic_pol_au(state, omega_au, calibrated)`.],
  [`fugu::hyperfine_mqdt::HyperfineMqdtAtom`], [`new(data)`, `with_core_hfs(data, a_core_ghz)`, `series_nu(l, f, nu_min, nu_max)`, `find_level(...)`, `reduced_e1_fj`, `compute_stark_map`, `compute_zeeman_map`, `compute_pair_interaction`, `scan_forster_resonances`.],
  [`fugu::fields`], [`compute_stark_map`, `compute_zeeman_map`, `compute_lifetime`, `compute_single_photon_drive`, `compute_cooling_properties`, `compute_breit_rabi`, `single_atom_dressed_energy_au`, `clausius_mossotti`.],
  [`fugu::pair` & `fugu::pair_3d`], [`compute_pair_interaction`, `compute_pair_interaction_ext`, `compute_resonant_c3`, `scan_forster_resonances`, `solve_single_atom_3d`, `compute_pair_3d`.],
  [`fugu::uncertainty`], [`UncertaintyComponents`, `ModelDiscrepancyStatus`, `PoleProximityStatus`, `ReferenceClass`, `CoverageRecord`, `StratumCoverage`, `propagate_ritz_level_sigma`, `compute_stratified_coverage`, plus per-observable uncertainty builders.],
)

Example embedding in Rust:

```rust
use fugu::{AlkaliAtom, compute_pair_interaction, load_atom};

fn main() -> anyhow::Result<()> {
    let rb = AlkaliAtom::new(load_atom("87Rb")?)?;
    let pair = compute_pair_interaction(&rb, 70, 0, 0.5, 0.5, 0.0, 4.0, 12.0, 17, 2.0, 5);
    println!("C6 = {:.2} GHz um^6, R_b = {:.2} um", pair.c6_ghz_um6, pair.blockade_radius_um);
    Ok(())
}
```

= Benchmarks and conformance

#if sys.inputs.at("mode", default: "live") == "ci" [
  Run `fugu verify` for the core checks or `fugu verify --all --json` for the full numerical comparison.
  In a source checkout, `make manual` includes the results in this section.
] else [
#let bench = json(root + "/benchmarks.json")
Every row below is measured live from `fugu verify --all --json` during `make manual`. Together with the integration suites in `crates/fugu/tests/benchmarks.rs` and `crates/fugu-cli/tests/cli.rs`, these checks verify every advertised CLI simulation against primary experimental measurements, high-precision many-body theory, or exact analytical limits.

#let pass-badge = box(inset: (x: 3.5pt, y: 1.2pt), radius: 2pt, fill: rgb("#e4f2e7"), text(size: 7.4pt, fill: rgb("#2b7a3d"), weight: "bold", [PASS]))
#let fail-badge = box(inset: (x: 3.5pt, y: 1.2pt), radius: 2pt, fill: rgb("#f8e3e3"), text(size: 7.4pt, fill: rgb("#a32d2d"), weight: "bold", [FAIL]))

#block[
  #set text(size: 8.1pt)
  #show raw: set text(size: 7.3pt)
  #table(
    columns: (auto, 1.35fr, auto, 1.45fr, auto, auto),
    [*Cmd*], [*User-case benchmark*], [*Measured*], [*Published reference*], [*Tol.*], [*Status*],
    ..bench.map(b => (
      raw(b.command),
      [#b.name],
      raw(b.measured),
      [#b.reference],
      raw(b.tolerance),
      if b.pass { pass-badge } else { fail-badge },
    )).flatten()
  )
]

#note[
  *Scope of conformance.* The table reports each check against an experiment, a theoretical reference, or an exact identity. One-valence calculations cover exact hydrogen `1H`, neutral alkalis, singly charged `Z_net = 2` trapped ions `9Be+`, `24Mg+`, `40Ca+`, `88Sr+`, `138Ba+`, and `171Yb+`, and zero-shot arbitrary-$Z$ `--ab-initio-z` mode (`zora`, `dcb`, `ccsdpt`), combining nonlocal Brueckner $Sigma_1$ self-energy, full nonlocal dipole and quadrupole TDHF-RPA exchange, real-frequency valence-core Pauli blocking, exact $C^1$ FE-DVR bridge-node hybrid Rydberg matching, and shared-grid 6th-order Chawla-Numerov integration. Verified observables span spectra, zero-shot high-$l$ series, reduced `E1` and `E2` matrix elements including Cooper-minimum transitions, microwave single-photon drive, dipole and quadrupole RPA ionic cores, continuum ground-state scalar and vector polarizabilities, `1064 nm` point-dipole and finite-waist Gaussian/bottle optical tweezers, sub-ppm to 1-ppm tune-out wavelengths, natural linewidths, metastable ion E2+M1 lifetimes, `300 K` BBR lifetimes, DC Stark maps, Zeeman plus diamagnetic shifts, electric-field-tuned Forster resonances (`forster` and `pair --forster`), external-field and heteronuclear `87Rb + 133Cs` pair interactions, order-5 `C5`/`C6`/`C8` collinear and 3D multipole curves with discarded-space truncation bounds, four-component ab initio `dcb` benchmarks, certified `fugu ritz` defect generation, and provenance-tracked `fugu solve` problem execution. Divalent `88Sr`, `87Sr`, `174Yb`, `173Yb`, and `171Yb` cover perturbed MQDT energy spectra, channel-weighted `E1`/`E2` dipoles, `300 K` lifetimes (including hyperfine-resolved `FJ` lifetimes), perturbed Lande $g_J$ and $g_F$ Zeeman shifts, DC Stark maps, non-perturbative pair curves, pole-safe cross-validated `fugu fit-mqdt`, analytic $L S -> j j -> F J$ hyperfine mixing, and first-principles two-electron `CI+MBPT(GW)+TDHF-RPA` clock magic wavelengths and polarizabilities across `He`, `9Be`, `24Mg`, `40Ca`, `88Sr`, `138Ba`, and `174Yb`, with the frozen-`4f^14` `174Yb` core-intruder caveat documented in `fugu-note.pdf`.
]
]
