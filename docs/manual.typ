// fugu command-line and library API manual.
// Build from repository root:  make manual
#let root = sys.inputs.at("artifacts", default: "../target/manual")
#let cli = json(root + "/cli-reference.json")
#let bench = json(root + "/benchmarks.json")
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
  "series": (
    purpose: [Tabulate an entire Rydberg series over principal quantum numbers `n_min..=n_max`. Supports alkali $(l, j)$ ladders, even divalent $(l, s, j)$ MQDT ladders across avoided crossings, and odd-isotope `171Yb`/`87Sr` $(l, F)$ hyperfine MQDT ladders via `--f`.],
    outputs: [Multi-row table or JSON array of `AlkaliLevel`, `DivalentLevel`, or `HyperfineMqdtLevel` records.],
  ),
  "transition": (
    purpose: [Compute the transition frequency in GHz, vacuum wavelength in nm, Einstein $A$ rate, and reduced `E1` ($e a_0$) or `E2` ($e a_0^2$) matrix element via `--multipole e1|e2` across both alkali and divalent species. Low-lying alkali transitions use Brueckner $Sigma_1$ FE-DVR wavefunctions with full nonlocal dipole or quadrupole TDHF-RPA exchange, hybrid low-$n$ to Rydberg lines use exact FE-DVR bridge-node boundary-value matching, and Rydberg-Rydberg and divalent lines use shared-grid 4th-order Simpson $x = sqrt(r)$ Numerov integrals. Passing `--e-field-v-m` adds single-photon microwave or optical Rabi frequency and $pi$-pulse duration.],
    outputs: [Frequency in GHz, vacuum wavelength in nm, reduced `E1`/`E2` matrix element, maximum Zeeman coupling, Einstein $A$, and optional single-photon Rabi budget.],
  ),
  "lifetime": (
    purpose: [Sum spontaneous Einstein $A$ decay rates to all lower levels and Planck-weighted blackbody-radiation transition rates at arbitrary temperature $T$ for both alkali and divalent species, reporting radiative lifetime $tau_0$, BBR lifetime $tau_"BBR"$, total lifetime $tau_"tot"$, and the 10 dominant channels.],
    outputs: [Lifetimes in microseconds, rates in s#super[-1], and ranked decay/BBR channel list.],
  ),
  "pol": (
    purpose: [Compute static or dynamic scalar, vector, and tensor polarizabilities in atomic units $a_0^3$. Ground alkali states use continuum-complete FE-DVR Sternheimer equations plus frequency-dependent $j$-subshell RPA core response. Ground `1S0` and clock `3P0` states of helium and divalent alkaline-earth atoms use the first-principles two-electron `CI+MBPT(GW)+TDHF-RPA` solver. Excited Rydberg states use Patenotte high-frequency sum-rule subtraction. Passing `--waist-um` and `--beam gaussian|bottle` computes exact 2D paraxial finite-waist ponderomotive averaging over `TEM00` or `LG01` tweezers, and `--density` adds the dilute-vapor Clausius-Mossotti dielectric constant $epsilon_r$ and refractivity $n - 1$.],
    outputs: [Polarizability components in $a_0^3$, RPA core polarizability, optional finite-waist trap character and radial depth in MHz, and optional dielectric estimate.],
  ),
  "tuneout": (
    purpose: [Locate the zero-polarizability tune-out wavelength between the $D_1$ and $D_2$ lines for any alkali atom using reduced-mass Brueckner continuum Sternheimer plus full nonlocal RPA exchange, including hyperfine ground-state shifts via `--state 5S1/2_F1` or `--state 5S1/2_F2`. For divalent `88Sr`, `87Sr`, `174Yb`, and `171Yb`, default mode reports the `1S0 - 3P0` clock magic wavelength from tabulated CI+all-order dipole sums, while `--ab-initio-ci` runs the first-principles two-electron `CI+MBPT(GW)+TDHF-RPA` solver. For divalent atoms without tabulated dipole tables such as `24Mg`, `40Ca`, and `138Ba`, `tuneout` runs the first-principles two-electron solver automatically, with `--zero-shot` omitting low-$n$ anchor calibration.],
    outputs: [Vacuum tune-out or magic wavelength in nm, static `1S0` and `3P0` polarizabilities for CI+RPA runs, and reference or model provenance.],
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
    outputs: [Lande $g_J$ or $g_F$, expectation value $chevron.l r^2 chevron.r$, and per-field linear, diamagnetic, and total shifts in MHz.],
  ),
  "rabi": (
    purpose: [Evaluate a two-photon Rydberg excitation ladder `ground -> inter -> rydberg` for two Gaussian laser beams on alkali or divalent atoms, computing individual leg Rabi frequencies, effective two-photon Rabi frequency $Omega_"eff" = frac(Omega_1 Omega_2, 2 Delta)$, $pi$-pulse duration, intermediate-state scattering probability per $pi$ pulse, and ground/Rydberg AC light shifts.],
    outputs: [Leg wavelengths in nm, reduced E1 matrix elements, Rabi frequencies in MHz, $pi$-pulse time in microseconds, scattering probability, and light shifts.],
  ),
  "pair": (
    purpose: [Compute asymptotic van der Waals $C_6$ in GHz $mu$m#super[6], blockade radius $R_b = (frac(|C_6|, Omega))^(1/6)$, dominant Forster channels, and non-perturbative pair potential curves $V(R, theta)$ versus separation $R$ and polar angle $theta$. Supports alkali homonuclear and heteronuclear pairs via `--species2`/`--state2`, external collinear `(E, B)` fields via `--e-field`/`--b-field`, multipole expansion up to `--multipole-order 5`, channel-weighted even divalent `1S0`/`3S1`/`1D2`/`3D2` pair curves, and `171Yb`/`87Sr` nuclear-spin `FJ` hyperfine pair curves.],
    outputs: [Asymptotic $C_5$, $C_6$, $C_8$, blockade radius, field-shifted asymptotic energy, top Forster channels, and per-distance exact shift, perturbative shift, bare overlap squared, and strongest perturbing pair state.],
  ),
  "forster": (
    purpose: [Scan all dipole-coupled pair channels within a configurable zero-field defect window `|Delta_0| <= max_defect_mhz` for alkali homonuclear or heteronuclear pairs, even divalent pairs, and odd-isotope `FJ` hyperfine pairs, ranking near-resonant channels by defect and $C_3$ and solving for alkali Stark tuning fields $E_"res"$.],
    outputs: [Ranked channel table with zero-field defect in MHz, resonant $C_3$ in GHz $mu$m#super[3], $C_6$ contribution, and solved tuning field $E_"res"$ in mV/cm.],
  ),
  "verify": (
    purpose: [Run built-in numerical and literature physics verification checks. Default mode runs 6 fast core checks in under one second; `--all` runs the complete 65-case user-workflow benchmark suite spanning every simulation command across `1H`, `He`, `7Li`, `9Be`, `23Na`, `24Mg`, `39K`, `40Ca`, `87Rb`, `88Sr`, `87Sr`, `133Cs`, `138Ba`, `174Yb`, `171Yb`, `40Ca+`, `88Sr+`, `138Ba+`, arbitrary-$Z$ `--ab-initio-z`, pole-safe `fit-mqdt`, and two-electron `CI+MBPT(GW)+TDHF-RPA`.],
    outputs: [Pass/fail scorecard table or JSON array; exits with status 1 if any check fails.],
  ),
  "dcb": (
    purpose: [Run the pure ab initio four-component relativistic engine (Shabaev dual-kinetic-balance B-splines, two-parameter Fermi nucleus, static Breit interaction, Flambaum-Ginges or Ginges-Berengut QED radiative potentials, and four-component TDHF-RPA with zero empirical $lambda_l$ scaling). Supports monovalent LCCSD and focal nonlinear `CBS-EA-CCSD(T)` (`--ccsdpt`, Dyson Brueckner plus 4c TDHF-RPA dipoles), compact Dirac-Bloch R-matrix QDT (`--bloch-qdt`, plus direct threshold `EA-CCSD(T)` / `EA-CCSDT-1b` with two-body Gaunt, Shabaev SMS recoil, two-point high-$l$ extrapolation, and an all-order Bethe-Goldstone `pp`-ladder CBS tail via `--direct-cc`, `--ccsdt`, `--l-cc`), divalent Bloch-MQDT (`--bloch-mqdt`), and open-core `2v + 3p1h/4p1h` MR-RPA divalent clocks (`--divalent-clock`).],
    outputs: [Ab initio binding energies, fine-structure splittings, decomposed $D_1$/$D_2$ dipoles, static polarizabilities, $S$ to $G$ Ritz quantum-defect tables, divalent reaction matrices $K_"eff"(E)$, or open-core divalent clock $Delta alpha$ and magic wavelengths.],
  ),
  "molecule": (
    purpose: [Compute sub-Le-Roy Fermi-Omont $s$/$p$-wave ultralong-range Rydberg molecule potential curves and kilodebye trilobite states using the exact scale-invariant regularized Coulomb Green's function.],
    outputs: [Born-Oppenheimer potential energy curves in MHz versus internuclear separation $R$, outer well depths, and permanent electric dipole moments.],
  ),
  "surface": (
    purpose: [Compute planar atom-surface retarded QED Casimir-Polder potentials $U_"CP"(z)$ via Lifshitz / Wylie-Sipe Green's tensors for PEC, gold, silica, sapphire, or silicon substrates across alkali and divalent clock states.],
    outputs: [Potential $U_"CP"(z)$ in MHz or kHz, local power-law exponent $p_"eff"(z)$, and fitted $C_3$ / $C_4$ asymptotes.],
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
  [Dipole matrix element], [$e a_0$], [Reduced matrix element $chevron.l n_1 l_1 j_1 || d || n_2 l_2 j_2 chevron.r$ in the Edmonds/Wigner-Eckart convention.],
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

== Uncertainty estimation

Every physics command displays an estimated 1-sigma $plus.minus$ uncertainty inline on the terminal using standard UTF-8 physics notation together with its physical basis and any active regime caveat, while `--json` emits the same numeric error budget under pure-ASCII keys inside an additive `"uncertainty"` object. Uncertainties are calibrated against the dev and sealed-holdout validation suite in `fugu-note.pdf`, tightening automatically to `< 1e-9` on exact bare-nucleus hydrogenic states and widening when the solver enters a lower-accuracy regime such as uncalibrated `--ab-initio` penetrating states, strong Stark or short-range pair mixing, or high-$n$ point-dipole optical tweezers.

== Global CLI flags

#table(
  columns: (auto, 1fr),
  [*Flag*], [*Effect*],
  [`--json`], [Print machine-readable JSON instead of formatted terminal tables.],
  [`--no-cache`], [Bypass `~/.cache/fugu` and solve frozen-core ZORA Dirac-Fock and RPA fresh.],
  [`--atom-file <PATH>`], [Load a custom isotope JSON file matching the `atoms/*.json` schema instead of the built-in catalog.],
  [`--ab-initio-z <Z>`], [Synthesize a zero-shot one-valence species from nuclear charge $Z$ alone, solving ZORA Dirac-Fock plus dipole and quadrupole RPA without catalog quantum defects.],
  [`--mass <AMU>`], [Nuclear mass in atomic mass units for `--ab-initio-z`; defaults to standard isotopic mass.],
  [`--charge <Z_NET>`], [Net asymptotic core charge $Z_"net"$ for `--ab-initio-z`: `1` for neutral alkali or hydrogenic atoms, `2` for singly charged alkali-like ions.],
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

Built-in isotopes live in `atoms/*.json` and compile directly into the binary. Every numeric constant carries an explicit `value`, `unit`, `source`, and optional `uncertainty`.

```json
{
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

Alkali records include `quantum_defects` with published Ritz coefficients and low-$n$ calibration anchors. Divalent records include `excited_core_thresholds_cm` and an `mqdt` block storing single-series and coupled `1D2`/`3D2` reaction-matrix parameters plus anchor energies. Users can pass any custom isotope JSON matching this schema via `--atom-file`.

= Rust library API

The `crates/fugu` crate exposes every solver directly for Rust applications and high-throughput parameter sweeps:

#table(
  columns: (auto, 1fr),
  [*Module / Type*], [*Primary public API*],
  [`fugu::atoms`], [`list_atoms()`, `load_atom(species)`, `load_atom_file(path)`, `AtomData::ab_initio(z, mass_amu, charge)` returning `AtomData`.],
  [`fugu::fedvr::FeDvr`], [`graded_edges(...)`, `new(...)`, `build_zora_t(kappa, m_r)`, `build_poisson_kernels(k_max)`, `check_commutator_gauge(h1, h2)`.],
  [`fugu::core_df`], [`solve_frozen_core_rel_hf_znet`, `solve_rel_rpa_core_full`, `solve_rel_rpa_quadrupole_full`, `build_brueckner_sigma1`, `apply_rpa_dipole_to_vec`, `apply_rpa_quadrupole_to_vec`, `load_or_solve_core_znet` with JSON disk cache.],
  [`fugu::dcb`], [`NuclearModel`, `BSplineGrid`, `DkbChannelBasis`, `QedConfig`, `QedModel`, `BreitMode`, `DcbConfig`, `DiracFockAtom`, `validate_closed_core`, `Rpa4cSolution`, `LccsdConfig`, `Tier1CcsdptConfig`, `run_tier1_monovalent_ccsdpt_with_rpa`, `DirectBlochCcConfig`, `compute_ab_initio_ritz_table_bloch_qdt`, `compute_ab_initio_ritz_table_direct_bloch_cc`, `DivalentBlochMqdtWorkspace`, `DivalentClock4cConfig`, `solve_divalent_clock_4c`.],
  [`fugu::seaton::SeatonInterpolator`], [`new(r0, l_max)`, `new_znet(r0, l_max, z_net)`, `eval_fg(e_au, l)`, `mu_from_rmat_znet(e_au, l, r_mat)`, `verify_exact_hydrogenic_ion(n, l, eval_rmat)`.],
  [`fugu::numerov`], [`integrate_rydberg_wf_sqrt_znet`, `radial_e1_rydberg_znet`, `radial_e2_rydberg_znet`, `outer_logderiv_numerov`.],
  [`fugu::alkali::AlkaliAtom`], [`new(data)`, `level(n, l, j)`, `level_ab_initio_dfcp(...)`, `reduced_e1(...)`, `reduced_e2(...)`, `einstein_a_e2(...)`, `exact_hydrogen_e2_fedvr(...)`, `ground_dynamic_pol_au(...)`, `find_tune_out_nm(...)`, `polarizability(...)`, `ponderomotive_polarizability(...)`.],
  [`fugu::divalent::DivalentAtom`], [`new(data)`, `level(n, l, s, j)`, `series(...)`, `reduced_e1`, `reduced_e2`, `compute_single_photon_drive`, `compute_lifetime`, `compute_stark_map`, `compute_zeeman_map`, `compute_two_photon_rabi`, `compute_pair_interaction`, `scan_forster_resonances`, `clock_magic_wavelength_nm()`, `ab_initio_ci_rpa(solve_magic, cache_dir)`.],
  [`fugu::mqdt_fit`], [`fit_mqdt_pole_safe(input)`, `build_builtin_mqdt_fit_input(data, series)`, `PoleSafeMqdtModel`, `MqdtFitInput`, `MqdtFitResult`.],
  [`fugu::ci_rpa`], [`solve_divalent_ci_rpa(z, solve_magic, low_n_anchors)`, `solve_divalent_ci_rpa_cached(...)`, `DivalentCiRpaResult::dynamic_pol_au(state, omega_au, calibrated)`.],
  [`fugu::hyperfine_mqdt::HyperfineMqdtAtom`], [`new(data)`, `with_core_hfs(data, a_core_ghz)`, `series_nu(l, f, nu_min, nu_max)`, `find_level(...)`, `reduced_e1_fj`, `compute_stark_map`, `compute_zeeman_map`, `compute_pair_interaction`, `scan_forster_resonances`.],
  [`fugu::fields`], [`compute_stark_map`, `compute_zeeman_map`, `compute_lifetime`, `compute_two_photon_rabi`, `compute_single_photon_drive`, `single_atom_dressed_energy_au`, `clausius_mossotti`.],
  [`fugu::pair`], [`compute_pair_interaction`, `compute_pair_interaction_ext`, `compute_resonant_c3`, `scan_forster_resonances`.],
  [`fugu::uncertainty`], [`alkali_level_unc`, `divalent_level_unc`, `hyperfine_level_unc`, `single_photon_drive_unc`, `divalent_single_photon_drive_unc`, `lifetime_unc`, `divalent_lifetime_unc`, `polarizability_unc`, `tweezer_pol_unc`, `stark_unc`, `zeeman_unc`, `rabi_unc`, `divalent_rabi_unc`, `alkali_pair_unc`, `divalent_pair_ext_unc`, `forster_scan_unc`, `mqdt_fit_unc`, `ci_rpa_magic_unc`, `ci_rpa_pol_unc`.],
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
  *Scope of conformance.* One-valence calculations pass across exact hydrogen `1H`, neutral alkalis, singly charged `Z_net = 2` trapped ions `9Be+`, `24Mg+`, `40Ca+`, `88Sr+`, `138Ba+`, and `171Yb+`, and zero-shot arbitrary-$Z$ `--ab-initio-z` mode, combining nonlocal Brueckner $Sigma_1$ self-energy, full nonlocal dipole and quadrupole TDHF-RPA exchange, exact FE-DVR bridge-node hybrid Rydberg matching, and shared-grid Simpson $x = sqrt(r)$ Numerov integration. Verified observables span spectra, zero-shot high-$l$ series, reduced `E1` and `E2` matrix elements including Cooper-minimum transitions, microwave single-photon drive, dipole and quadrupole RPA ionic cores, continuum ground-state polarizabilities, `1064 nm` point-dipole and finite-waist Gaussian/bottle optical tweezers, sub-ppm tune-out wavelengths, natural linewidths, `300 K` BBR lifetimes, DC Stark maps, Zeeman plus diamagnetic shifts, two-photon Rabi ladders, electric-field-tuned Forster resonances, external-field and heteronuclear `87Rb + 133Cs` pair interactions, and `C5`/`C6`/`C8` multipole curves. Divalent `88Sr`, `87Sr`, `174Yb`, and `171Yb` cover perturbed MQDT energy spectra, channel-weighted `E1`/`E2` dipoles, `300 K` lifetimes, perturbed Lande $g_J$ and $g_F$ Zeeman shifts, DC Stark maps, two-photon excitation ladders, non-perturbative pair curves, and analytic $L S -> j j -> F J$ hyperfine mixing. Milestone 4 adds pole-safe cross-validated Lu-Fano MQDT fitting via `fugu fit-mqdt` with zero stray poles and zero branch swaps, plus first-principles two-electron `CI+MBPT(GW)+TDHF-RPA` for `1S0 - 3P0` clock magic wavelengths and divalent static or dynamic polarizabilities across `He`, `9Be`, `24Mg`, `40Ca`, `88Sr`, `138Ba`, and `174Yb`, with the frozen-`4f^14` `174Yb` core-intruder caveat documented in `fugu-note.pdf`.
]
