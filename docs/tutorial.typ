// fugu by example: worked Rydberg atom array use cases driven by live CLI runs.
// Build from repository root:  make tutorial
#let ink = rgb("253a34")
#let teal = rgb("277765")
#let pale = rgb("eef2ef")
#let term-bg = rgb("17201c")
#let term-edge = rgb("2c3a33")
#let term-fg = rgb("dce6e0")
#let term-accent = rgb("72d6b4")
#let term-head = rgb("f2c879")

#let term-block(breakable: true, body) = block(
  width: 100%,
  inset: (x: 10pt, y: 8pt),
  radius: 4pt,
  fill: term-bg,
  stroke: 0.6pt + term-edge,
  breakable: breakable,
  above: 0.8em,
  below: 1.0em,
  {
    set par(leading: 0.48em, justify: false)
    set text(fill: term-fg)
    show raw: set text(font: "DejaVu Sans Mono", size: 7.1pt)
    body
  },
)

#let nums = json("../target/manual/tutorial/numbers.json")

#let out(name, breakable: true) = {
  let lines = read("../target/manual/tutorial/" + name + ".txt").trim("\n").split("\n")
  let cmd = lines.at(0).trim("$ ", at: start)
  let body = lines.slice(1)
  while body.len() > 0 and body.first().trim() == "" { body = body.slice(1) }
  let styled(l) = {
    let t = l.trim()
    if t == "" { raw(" ") }
    else if t.clusters().all(c => c == "─" or c == " ") { text(fill: term-edge, raw(l)) }
    else if not l.starts-with(" ") { text(fill: term-head, weight: "bold", raw(l)) }
    else { raw(l) }
  }
  let keep = 5
  term-block(breakable: breakable, {
    block(breakable: false, spacing: 0pt, width: 100%, {
      text(fill: term-accent, weight: "bold", raw("$ "))
      text(weight: "bold", raw(cmd))
      v(4pt, weak: true)
      line(length: 100%, stroke: 0.4pt + term-edge)
      v(4pt, weak: true)
      body.slice(0, calc.min(keep, body.len())).map(styled).join(linebreak())
    })
    if body.len() > keep {
      linebreak()
      body.slice(keep).map(styled).join(linebreak())
    }
  })
}

#let callout(body) = block(width: 100%, inset: 9pt, fill: pale, stroke: (left: 2pt + teal), body)

#set document(title: "fugu by example")
#set page(paper: "a4", margin: (x: 2.0cm, y: 1.9cm), numbering: "1")
#set text(font: "New Computer Modern", size: 10.1pt, fill: ink)
#set par(justify: false, leading: 0.62em, spacing: 0.88em)
#set heading(numbering: "1.")
#show heading: set block(sticky: true)
#show heading.where(level: 1): set text(size: 13.5pt)
#show heading.where(level: 2): set text(size: 11pt)
#show link: set text(fill: teal)
#show figure.caption: set text(size: 8.8pt, fill: luma(70))

#align(center)[
  #image("../assets/fugu-logo.png", width: 52pt)
  #v(4pt)
  #text(size: 19pt, weight: "bold")[fugu by example] \
  #v(2pt)
  #text(size: 10.5pt, fill: luma(80))[Worked neutral-atom Rydberg array workflows from the command line]
]
#v(6pt)

#callout[
  Every command output and figure in this tutorial was generated directly by running `target/release/fugu` during `make tutorial`. Pass `--json` to any command to pipe the same structured records into Python, Julia, or pulse simulators.
]

= Inspecting the isotope catalog and verifying the solver

Start by checking which neutral isotopes and singly charged trapped ions ship in the built-in catalog, inspecting the provenance of `87Rb`, and running the built-in verification suite. The first call for a one-valence species solves frozen-core relativistic ZORA Dirac-Fock and $j$-subshell dipole and quadrupole RPA once and caches the converged core in `~/.cache/fugu`; every later command reuses that cache in milliseconds.

#out("atom_list")
#out("atom_show_rb87")
#out("verify")

= High-n alkali spectroscopy and zero-shot high-l states

Neutral-atom array labs routinely work at principal quantum numbers `n = 50..100` for optical-tweezer blockade gates and also track high-angular-momentum `F` and `G` states that govern Forster resonances and microwave spectroscopy. For calibrated `S`, `P`, `D`, and `F` series, `fugu` solves the self-consistent reduced-mass Ritz equation; for unseen high-$l$ branches like `133Cs` `nG9/2`, it switches automatically to zero-shot ab initio RPA core polarization plus Dirac fine structure.

#out("level_rb70s")
#out("level_cs45f")
#out("series_cs_g")

= Optical trapping, tune-out wavelengths, and vapor dielectric constant

Optical tweezers and state-selective lattices depend on dynamic polarizabilities across wide wavelength ranges. For alkali ground states, `fugu pol` solves continuum-complete FE-DVR Sternheimer equations coupled to frequency-dependent $j$-subshell RPA core response, avoiding discrete sum-over-states truncation error. Adding `--density` converts the scalar polarizability into the dilute-vapor dielectric constant $epsilon_r$ and refractivity $n - 1$ through the Clausius-Mossotti relation.

For excited Rydberg states in an optical tweezer at `1064 nm`, `fugu pol` applies Patenotte high-frequency sum-rule subtraction around the free-electron ponderomotive limit $-1/omega^2$. When the Rydberg orbital approaches the optical beam waist, passing `--waist-um` and `--beam gaussian|bottle` averages the ponderomotive potential over the 3D intensity profile of a `TEM00` tweezer or hollow `LG01` bottle beam, showing how a bottle trap turns the repulsive ponderomotive shift into an attractive trap at beam center.

#out("pol_rb_static")
#out("pol_rb70s_1064")
#out("pol_rb70s_bottle")

Tune-out wavelengths locate exact zero crossings where a ground-state atom feels zero AC Stark shift, while clock magic wavelengths equalize the polarizabilities of `1S0` and `3P0` in alkaline-earth optical clocks and tweezers.

#out("tuneout_rb87")
#out("tuneout_sr88")

= Coherence budgets and two-photon excitation design

Two-qubit gate fidelity in a Rydberg array depends directly on the ratio of coherent gate speed to spontaneous and blackbody-radiation decay. Below we compare the `87Rb` `70S1/2` lifetime at room temperature `300 K` against a cryogenic `4 K` environment, showing how blackbody transitions to neighboring `69P` and `70P` states cut the room-temperature lifetime nearly in half.

#out("lifetime_rb70s_300k")
#out("lifetime_rb70s_4k")

Next we evaluate electric-quadrupole `E2` coupling on `5S1/2 <-> 4D5/2`, microwave single-photon Rabi drive on `70S1/2 <-> 70P3/2` at `1 V/m`, and a standard `5S1/2 -> 6P3/2 -> 70S1/2` two-photon excitation ladder with a `420 nm` lower leg of `5 mW` and a `1013 nm` upper leg of `50 mW`, both focused to `20` $mu$m waists at `500 MHz` detuning.

#out("trans_rb_e2")
#out("trans_rb_mw")
#out("rabi_rb70s")

= External DC electric and magnetic fields

Stray electric fields near dielectric vacuum windows shift high-$n$ Rydberg lines quadratically at low fields and mix adjacent manifolds at stronger fields. Likewise, bias magnetic fields produce both linear Zeeman splittings and quadratic diamagnetic shifts proportional to $B^2 chevron.l r^2 chevron.r$, which grow as $n^4$ and become significant at `n = 70` even below `100 G`.

#out("stark_rb70s")
#out("zeeman_rb70s")

#figure(
  image("note/fig/stark_zeeman.svg", width: 96%),
  caption: [Non-perturbative DC Stark shift and magnetic linear Zeeman plus diamagnetic shift for `87Rb` `70S1/2` computed directly from the live CLI runs above.],
)

= Designing a Rydberg blockade gate and checking angular anisotropy

Isotropic `nS1/2` states are the workhorse for 2D blockade arrays, whereas `nD3/2` states exhibit strong angular anisotropy and short-range Forster mixing. `fugu pair` computes the exact asymptotic $C_6$, blockade radius $R_b = (frac(|C_6|, Omega))^(1/6)$ at a chosen Rabi frequency, the five dominant Forster channels, and a non-perturbative pair potential curve $V(R, theta)$ with bare-state overlap $|chevron.l s_0 s_0 | Psi(R) chevron.r|^2$ so you can spot where short-range state mixing breaks the simple $C_6 / R^6$ approximation.

#out("pair_rb70s")
#out("pair_rb53d_0")
#out("pair_rb53d_90")

#figure(
  image("note/fig/pair_blockade.svg", width: 96%),
  caption: [Left: exact non-perturbative pair potential versus asymptotic $C_6 / R^6$ for `87Rb` `|70S1/2, 70S1/2>` at $Omega / (2 pi) = 2$ MHz. Right: angular anisotropy between $theta = 0 degree$ and $theta = 90 degree$ for `|53D3/2, 53D3/2>`, showing how bare-state overlap drops below 0.9 at short separation.],
)

To locate electric-field-tunable Forster resonances, inspect dual-species `87Rb + 133Cs` arrays, or include short-range quadrupole-quadrupole $C_5$ and dipole-quadrupole $C_8$ multipoles, combine `fugu forster` with the `--species2`, `--state2`, `--e-field`, `--b-field`, and `--multipole-order 5` options on `fugu pair`.

#out("forster_rb59d")
#out("pair_rbcs_68_71")
#out("pair_rb53d_m5")

= Perturbed alkaline-earth Rydberg atoms and nuclear-spin hyperfine arrays

Strontium and ytterbium atoms have two valence electrons, so doubly excited core states such as `4d6s` and `4d^2 3P2` in `88Sr` cut directly through the singly excited `5s nd` Rydberg ladders and produce sharp avoided crossings. `fugu series` solves the coupled 6-channel Lu-Fano MQDT determinant across the crossing and prints the open-channel normalization $|Z_o|^2$ alongside each perturbed level. Channel-weighted MQDT dipoles unlock full divalent workflow parity: `300 K` radiative plus blackbody lifetimes, perturbed Lande $g_J$ Zeeman shifts across avoided crossings, DC Stark maps, two-photon excitation ladders, and non-perturbative pair potential curves $V(R, theta)$.

#out("series_sr_1d2")
#out("series_sr_3d2")
#out("lifetime_sr61")
#out("zeeman_sr16_1d2")
#out("pair_sr60s")

#figure(
  image("note/fig/sr88_mqdt.svg", width: 96%),
  caption: [Coupled 6-channel Lu-Fano MQDT quantum defects and closed-channel perturber admixtures $1 - |Z_o|^2$ across the `4d6s` perturbation region in `88Sr` `1D2` and `3D2`.],
)

For nuclear-spin qubits such as `171Yb` with $I = 1/2$ and `87Sr` with $I = 9/2$, core hyperfine coupling mixes singlet and triplet Rydberg series through the exact unitary $L S -> j j -> F J$ frame transformation. Passing `FJ` state labels such as `54_F1/2` or `54_F3/2` on `171Yb` or `--f 4.5` on `87Sr` computes Fano MQDT energies, threshold-overlap Lande $g_F$ factors, anisotropic van der Waals blockade curves, and near-resonant Forster channels directly.

#out("pair_yb171_54f12")
#out("forster_yb171_54f32")
#out("series_sr87_f92")

= Trapped-ion qubits, exact hydrogen, and arbitrary-Z ab initio mode

`fugu` generalizes its relativistic frozen-core Dirac-Fock, $j$-subshell dipole and quadrupole RPA, Seaton R-matrix, and $x = sqrt(r)$ Numerov solvers to arbitrary asymptotic core charge $Z_"net"$ and arbitrary atomic number $Z$. The built-in catalog includes exact `1H`, neutral Group 2 atoms `24Mg`, `40Ca`, and `138Ba`, additional bosonic and fermionic isotopes `40K`, `84Sr`, `86Sr`, and `172Yb`, and six singly charged trapped-ion qubits `9Be+`, `24Mg+`, `40Ca+`, `88Sr+`, `138Ba+`, and `171Yb+`. For any unlisted atom or ion, passing `--ab-initio-z`, `--mass`, and optional `--charge 1` invokes the zero-catalog relativistic solver directly.

#out("pol_h1_static")
#out("pol_ca40p_static")
#out("pol_sr88p_static")
#out("level_ab_initio_z37")

= Pole-safe MQDT fitting and first-principles two-electron CI+RPA

Experimentalists fitting newly measured divalent Rydberg lines need an MQDT fitter that refuses rank-deficient inputs and never drops a stray closed-channel pole between training energies. `fugu fit-mqdt` fits cotangent-pole Lu-Fano models with leave-block-out cross-validation and audits every fitted spectrum for stray poles and branch swaps.

For two-electron clock magic wavelengths and divalent static or dynamic polarizabilities without tabulated dipole lists, `fugu tuneout --ab-initio-ci` and `fugu pol` solve the two-valence `CI+MBPT(GW)+TDHF-RPA` equations directly from nuclear charge $Z$ on a dual Sturmian FE-DVR basis. On `24Mg`, where `fugu` stores no hardcoded dipole table, `fugu tuneout 24Mg --ab-initio-ci` predicts the `1S0 - 3P0` clock magic wavelength directly, and `fugu pol 24Mg 3_1S0 --wavelength 0` computes the ground-state static polarizability from the same converged two-electron solver.

#out("fit_mqdt_sr88")
#out("tuneout_mg24_ci")
#out("tuneout_sr88_ci")
#out("pol_mg24_static")
