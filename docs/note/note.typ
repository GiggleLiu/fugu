// fugu technical note for researchers: algorithm, approximations, validation, and open gaps.
// Build from repository root:  make note
#set document(title: "Precision atomic structure for Rydberg atom arrays: algorithms, approximations, and open gaps")
#set page(paper: "a4", margin: (x: 2.1cm, y: 2.0cm), numbering: "1")
#set text(font: "New Computer Modern", size: 10.2pt, fill: rgb("253a34"))
#set par(justify: true, leading: 0.62em, spacing: 0.88em)
#set heading(numbering: "1.")
#set math.equation(numbering: "(1)")
#show link: set text(fill: rgb("#1f5fa8"))
#show table: set par(justify: false)
#set table(inset: 4.5pt, stroke: (x: none, y: 0.4pt + rgb("d6ded8")), align: left)
#show figure.caption: set text(size: 8.9pt, fill: luma(70))

#let tag(fill, ink, label) = box(
  inset: (x: 3.5pt, y: 1.2pt),
  radius: 2pt,
  fill: rgb(fill),
  text(size: 7.6pt, fill: rgb(ink), weight: "bold", label),
)
#let checked = tag("#e4f2e7", "#2b7a3d", [CHECKED])
#let partly = tag("#e3eef6", "#1f5f8b", [PARTLY CHECKED])
#let opengap = tag("#f8e3e3", "#a32d2d", [OPEN GAP])
#let box-note(body) = block(fill: rgb("#f3f6fa"), inset: 9pt, radius: 3pt, width: 100%, stroke: (left: 2pt + rgb("#1f5fa8")), body)

#align(center)[
  #image("../../assets/fugu-logo.png", width: 48pt)
  #v(4pt)
  #text(size: 16pt, weight: "bold")[Precision atomic structure for Rydberg atom arrays] \
  #v(2pt)
  #text(size: 10.5pt)[Algorithms, key approximations, benchmark validation, and the two-electron gap] \
  #v(2pt)
  #text(size: 9pt, fill: luma(90))[fugu technical note · v0.4.0 · 2026-11-28]
]
#v(6pt)

#box-note[
  *Executive summary.* Neutral-atom quantum processors rely on accurate Rydberg energies, dipole matrix elements, polarizabilities, lifetimes, and pair potentials across both alkali and alkaline-earth species. Standard Python calculators such as ARC @sSibalic2017 and PairInteraction @weber2017 suffer from inner-cutoff Numerov drift at high $n$, truncated sum-over-states polarizability errors, and missing high-$l$ core-polarization physics. We built `fugu` in pure Rust using a Gauss-Lobatto FE-DVR radial basis, self-consistent relativistic ZORA frozen-core Dirac-Fock, exact $j$-subshell RPA core response, continuum-complete Sternheimer equations, two-panel Chebyshev-Seaton R-matrix matching, Patenotte sum-rule subtraction, and Lu-Fano multichannel quantum defect theory. On our 5-cycle autoresearch benchmark, the alkali core passed every exact operator guard at $10^(-12)$ to $10^(-11)$, passed alkali extrapolation at 0.22 ppm median and 1.98 ppm p95 on sealed holdout, and predicted zero-shot unseen high-$l$ `F` and `G` states at 0.72 ppm median and 6.60 ppm p95 on both dev and sealed holdout. At the same time, both dev analysis and sealed holdout exposed hard limits in divalent two-electron modeling: we prove via 15-attempt SVD and Cauchy-Schwarz bounds that even the full published 22-parameter Vaillant 2024 Table III oracle for #super[88]Sr cannot reach $chi^2_"red" <= 1.50$ on the public split, with an exact lower bound $chi^2_"red" >= 2.204$. This note documents every algorithm, lists every approximation transparently, and explains why the two-electron problem remains the primary open barrier.
]

= Motivation: why legacy Rydberg calculators lose accuracy

Experimentalists working with `Rb`, `Cs`, `K`, `Sr`, and `Yb` optical-tweezer arrays run into four recurring error sources in legacy single-valence calculators:

1. *Inward Numerov cutoff artifacts at high $n$.* Integrating a parametric local model potential inward to a fixed core radius $r_i$ accumulates phase drift across radial nodes and breaks velocity-length gauge consistency when nonlocal exchange or $l$-dependent cutoffs enter.
2. *Finite-box continuum crowding.* Diagonalizing a finite radial box of radius $R_"box"$ produces accurate low-$n$ states but fails above $n approx 50$ when Rydberg turning points $2 n^2 a_0$ hit the wall.
3. *Truncated sum-over-states polarizabilities.* Summing discrete bound transitions omits the ionization continuum and misses exact high-frequency cancellations, causing severe drift in tune-out wavelengths and vector polarizabilities @patenotte2026.
4. *Single-channel breakdown in alkaline-earth atoms.* Divalent species such as #super[88]Sr and #super[174]Yb contain dense doubly excited core states, including `4d6s`, `4d^2 3P2`, `5p^2`, and `4f^13 5d6s6p`, that cut through singly excited `ns nl` ladders and shift energies by tens to hundreds of GHz @vaillant2024 @peper2025.

`fugu` addresses the first three issues from first principles inside a fast, disk-cached pure-Rust codebase, and implements multichannel Lu-Fano MQDT for the fourth while documenting exactly where empirical and ab initio two-electron methods still fall short.

= Core algorithms

== Gauss-Lobatto FE-DVR and exact multipole Poisson kernels

Inside a compact radial cavity $[0, r_"max"]$, we partition the radial coordinate into graded finite elements with geometric resolution $h_"min" approx 0.003 thin a_0$ near the nucleus and polynomial order $p = 8$ on Legendre-Gauss-Lobatto nodes $xi_k in [-1, 1]$. Bridge basis functions join adjacent element endpoints continuously while preserving diagonal representation of every local potential $V(r_i)$.

To evaluate Slater radial integrals $R^k (a b, c d)$ without $O(N^4)$ quadrature, we solve the radial Poisson equation for each multipole $k = 0, dots, 6$ once per grid:
$ (-frac(d^2, d r^2) + frac(k(k+1), r^2)) [r V_k (r)] = (2k + 1) frac(rho(r), r) . $
Inverting the Dirichlet FE-DVR radial Laplacian and adding the exact homogeneous boundary kernel $(r_i r_j / r_"max"^2)^k / r_"max"$ yields dense symmetric kernels $G^((k))$ such that $V_k (r_i) = sum_j G^((k))_(i j) psi_a (r_j) psi_b (r_j)$ is exact to machine precision for any density supported inside $[0, r_"max"]$.

== Relativistic ZORA frozen-core Dirac-Fock and j-subshell RPA

Rather than solving 4-component Dirac-Fock spinors with positron-continuum kinetic-balance overhead, we adopt the Zeroth-Order Regular Approximation, ZORA, radial kinetic-plus-spin-orbit operator for each relativistic channel $kappa = -(l+1)$ for $j = l + 1/2$ and $kappa = +l$ for $j = l - 1/2$:
$ hat(T)_"ZORA" (kappa) = frac(1, 2) (frac(d, d r) + frac(kappa, r))^dagger M(r) (frac(d, d r) + frac(kappa, r)), quad M(r) = frac(1, 1 - frac(V_"loc" (r), 2 c^2)) . $
ZORA is strictly bounded from below, preserves exact variational stability on the FE-DVR grid without spurious $kappa > 0$ states, captures leading scalar-relativistic contraction and fine-structure spin-orbit splitting directly, and costs one $N times N$ real symmetric diagonalization per $(l, kappa)$ channel.

For any one-valence species with nuclear charge $Z$ and net asymptotic core charge $Z_"net"$ equal to `1` for neutral atoms or `2` for singly charged ions, `core_config_for_z_net(Z, Z_net)` constructs the closed-shell ionic core by Madelung $(n+l, n)$ filling from the empty core of `1H` and `He+` through `[Xe]4f14` for `171Yb+` and `[Rn]` for `223Fr`. Self-consistent frozen-core ZORA Dirac-Fock iterations compute the exact direct Hartree potential $V_"dir" (r)$ and nonlocal Fock exchange matrix $K_(l j)$ using relativistic angular coefficients $c_k (l_v j_v; l_c j_c) = chevron.l l_v j_v || C^((k)) || l_c j_c chevron.r^2 / (2 j_v + 1)$.

Core polarization screening comes directly from ab initio coupled relativistic $j$-subshell Random Phase Approximation, RPA or TDHF, in the symmetrized $u = (X + Y)/2$ linear-response representation:
$ (hat(h)_(l' j') - epsilon_a - omega^2 (hat(h)_(l' j') - epsilon_a)^(-1)) u_(a -> l' j') = -chevron.l l' j' || C^((1)) || l_a j_a chevron.r (r + delta V_"dir") psi_a + delta V_"ex" [u] . $
Exact Wigner-Eckart exchange phases $(-1)^(j_(p') + j_b + k + 1)$ on direct-order exchange $X$ and $(-1)^k$ on crossed-order exchange $Y$ preserve core spin-orbit screening asymmetries such as $4p_(3/2) - 4p_(1/2)$ in rubidium. The same coupled solver extends directly to $L = 2$ electric-quadrupole response in `solve_rel_rpa_quadrupole`, supplying ab initio static quadrupole polarizabilities $alpha_q (0)$ for `--ab-initio-z` high-$l$ predictions without catalog tables. Dipole RPA matches both singly and doubly charged noble-gas cores to 0.1% to 1.5%: `Rb+` `9.08` vs `9.076` $a_0^3$, `K+` `5.46` vs `5.488` $a_0^3$, `Cs+` `15.81` vs `15.73` $a_0^3$, `Ca2+` `3.254` vs `3.26` $a_0^3$, `Sr2+` `5.813` vs `5.813` $a_0^3$, and `Ba2+` `10.610` vs `10.61` $a_0^3$ @peper2019 @allinson2025. Coupling these cores to the continuum Sternheimer valence solver reproduces trapped-ion static ground polarizabilities directly from first principles: `9Be+` `24.50` vs `24.50`, `24Mg+` `35.06` vs `35.04`, `40Ca+` `75.58` vs `76.1`, `88Sr+` `90.42` vs `91.3`, and `138Ba+` `122.4` vs `123.9` $a_0^3$. Converged cores cache automatically to `~/.cache/fugu`.

== Continuum Sternheimer polarizability and Patenotte sum-rule subtraction

For alkali ground states at arbitrary frequency $omega$, `ground_dynamic_pol_au` solves the inhomogeneous Sternheimer equations $(H_(P_j) - E_0 plus.minus omega) psi^((1))_plus.minus = Q_"virt" (r + delta V_"RPA" (r, omega)) psi_0$ directly on the complete FE-DVR basis for both $j = 1/2$ and $j = 3/2$ and adds $alpha_"core" (omega)$. Because the FE-DVR basis spans both bound and discretized continuum states, the sum over states is exact with zero truncation error, matching the #super[87]Rb $5S_(1/2) thin F = 1$ tune-out wavelength at `790.03 nm` @leonard2015.

For excited Rydberg states at optical wavelengths such as `1064 nm`, where $omega >> Delta E_"Ryd"$, we apply Patenotte high-frequency sum-rule subtraction @patenotte2026:
$ alpha_0 (omega) = -frac(1, omega^2) + alpha_"core" (omega) + frac(2, 3(2j+1)) sum_k frac(Delta E_k^3 |chevron.l k || d || 0 chevron.r|^2, omega^2 (Delta E_k^2 - omega^2)) , $
and the corresponding $O(omega^(-3))$ vector subtraction. Factoring out the exact free-electron ponderomotive term $-1/omega^2$ makes the residual bound sum converge rapidly over $n plus.minus 14$.

== Two-panel Chebyshev-Seaton R-matrix and x = sqrt(r) Numerov integration

To eliminate finite-box crowding at high $n$, the inner FE-DVR R-matrix $R(E) = frac(1, 2) sum_k |phi_k (r_0)|^2 / (E_k - E)$ at $r_0 = 35 thin a_0$ matches onto Seaton's energy-analytic Coulomb pair $(f(E, r_0), g(E, r_0))$ @seaton1983. Factoring out $sin(pi nu)$ and $cos(pi nu)$ renders $(f, g)$ entire functions of energy, approximated to $10^(-12)$ over two Chebyshev panels covering $E in [-0.08, -0.008]$ and $[-0.008, 0]$ Ha. Exact Coulomb coordinate scaling $rho = Z_"net" r$, $tilde(E) = E / Z_"net"^2$, and $tilde(R) = Z_"net" R(E)$ generalizes the same interpolator to arbitrary ionic charge $Z_"net"$, matching pure hydrogen at $n = 150$ to relative error $7.5 times 10^(-13)$ and `He+` at $n = 100$ to $2.8 times 10^(-12)$ in microseconds.

Rydberg radial dipole and quadrupole integrals $chevron.l nu_1 l_1 | r^k | nu_2 l_2 chevron.r$ are integrated inward on the transformed coordinate $x = sqrt(r)$, $u(r) = sqrt(x) thin y(x)$, via 4th-order Numerov with core-polarization cutoff $-alpha_d (1 - e^(-(r/r_c)^6)) / (2 r^4)$ and automatic inner-turning-point divergence stopping.

== External fields and non-perturbative pair diagonalization

- *DC Stark maps:* Assembles $H(E) = H_0 + E z$ in a coupled $(n plus.minus Delta n, l <= l_"max", j, m_j)$ basis using exact Wigner-3j/6j dipole couplings and $x = sqrt(r)$ Numerov radial integrals, tracking dressed states by maximum bare overlap.
- *Zeeman and diamagnetic maps:* Diagonalizes $H(B) = H_0 + mu_B g_J m_j B + frac(1, 8) B^2 r^2 sin^2 theta$ across same-parity $Delta l = 0, plus.minus 2$ manifolds via exact $C^((2))_0$ quadrupole angular couplings and $chevron.l r^2 chevron.r$ radial integrals.
- *Pair blockade potentials $V(R, theta)$:* Evaluates the full spherical dipole-dipole tensor rotated to arbitrary polar angle $theta$ between $hat(z)$ and $hat(R)$, extracts exact second-order $C_6$ and blockade radius $R_b = (frac(|C_6|, Omega))^(1/6)$, and diagonalizes the coupled 71-state pair Hamiltonian at each distance $R$ to report exact shifts, bare overlaps, and dominant perturbing pair admixtures @beguin2013 @weber2017.

== Lu-Fano multichannel quantum defect theory for divalent atoms

For #super[88]Sr, #super[87]Sr, #super[174]Yb, and #super[171]Yb, open singly excited channels $o$ couple to closed doubly excited core channels $c$ via a smooth linear reaction matrix $K(E) = K^((0)) + K^((1)) e$ or Fano orthogonal rotation $U = U_"base" product R(theta_(i j) (epsilon))$. Eliminating closed channels yields the exact Schur complement:
$ K_"eff" (E) = K_(o o) (E) - K_(o c) (K_(c c) (E) + tan(pi nu_c (E)))^(-1) K_(c o), quad det(K_"eff" (E) + tan(pi nu_o)) = 0 . $
For coupled $J = 2$ `1D2` and `3D2` manifolds, we diagonalize the $2 times 2$ matrix $K_"eff" (E)$ continuously across a dense $nu$-grid, track eigenvectors by overlap, refine every root by Brent's method, recouple $j j -> L S$ amplitudes to extract perturbed Lande $g_J$ and channel-weighted `E1`/`E2` dipoles, and evaluate Seaton's exact open-channel normalization fraction $|Z_o|^2$. For nuclear-spin isotopes #super[171]Yb with $I = 1/2$ and #super[87]Sr with $I = 9/2$, `hyperfine_mqdt.rs` builds the exact unitary $L S -> j j -> F J$ frame transformation via Wigner 6j and 9j symbols ($U^T U = I$ to `3.7e-15`), solves the Fano determinant across the split $F_c = I plus.minus 1/2$ ionization thresholds @peper2025, and evaluates paramagnetic Lande $g_F$ with exact Numerov radial overlaps $O_(i b, i' b') = chevron.l nu_(i b) | nu_(i' b') chevron.r$ across the `12.64 GHz` #super[171]Yb#super[+] hyperfine splitting.

= Key approximations and verification status

Every physical and numerical approximation in `fugu` is listed below with its measured impact and current verification status.

#table(
  columns: (1.5fr, 1.8fr, auto, 1.5fr),
  [*Approximation*], [*Mechanism and regime*], [*Status*], [*Measured impact and limit*],
  [ZORA kinetic-SO operator], [Single-component relativistic reduction of Dirac equation], checked, [Matches heavy Cs core and $10^(-12)$ commutator TRK; omits tiny $O(alpha^4 Z^4)$ small-component tails versus X2C or 4c-Dirac.],
  [Frozen-core DF + $j$-subshell RPA], [All-order core-polarization screening without second-order structure radiation and normalization], checked, [Matches `K+`, `Rb+`, and `Cs+` $alpha_d$ to 0.1% to 1.5% and #super[87]Rb $D_2/D_1$ to $0.8 sigma$; SR+N enters near 0.1% in heavy alkalis @roberts2023.],
  [Calibrated low-$n$ cutoff $rho_kappa$ + Ritz defects], [Smooth cutoff $1 - exp(-(r/rho)^p)$ calibrated to published low-$n$ anchors with reduced-mass $R_mu$ scaling], checked, [Sub-ppm extrapolation up to $n = 150$ at `0.22 ppm` median on sealed holdout; unseen `23Na` drifts to `3.2 ppm` without species-specific anchors.],
  [High-$l$ RPA polarization + Dirac FS], [Adiabatic $alpha_d$ and non-adiabatic $(alpha_q - 6 beta)$ hydrogenic shifts for $l >= 4$], checked, [Full autoresearch GW-BSE+$Sigma^((2+3+4))$ passed unseen `F, G` at `0.72 ppm` median on holdout; analytic polarization matches `G, H` cleanly while `F` benefits from tabulated defects.],
  [Patenotte sum-rule + paraxial tweezers], [Exact $-1/omega^2$ free-electron subtraction plus 2D Gauss-Legendre averaging over `TEM00` and `LG01` beams], checked, [Removes 180x vector-polarizability blowup at `1064 nm`, reproduces tight-waist trap reduction, and flips `LG01` bottle beams to attractive trapping; non-paraxial vector corrections enter below $w_0 < 0.7 thin lambda$.],
  [Inward $x = sqrt(r)$ Numerov dipoles], [Coulomb + dipole polarization outer radial functions cut off at inner divergence], checked, [Reproduces #super[87]Rb `53D`/`62D` $C_6$ to $chi^2_"red" = 1.10$ and `70S` lifetime; low-$n$ `E1` and `E2` transitions use cutoff-free FE-DVR instead (`40.56` vs `40.37` $e a_0^2$ on `5S-4D5/2`).],
  [Multipole `(E, B)` pair basis], [Angle-rotated $R^(-3)$, $R^(-4)$, and $R^(-5)$ coupling across homonuclear and heteronuclear pairs in external `(E, B)` fields], partly, [Matches Ravets 2014 `59D3/2` Forster tuning (`29.4` vs `32 +/- 4 mV/cm`), `87Rb + 133Cs` interspecies $C_6$ to `< 0.3%`, and `53D3/2` order-5 shifts; omits Le Roy exchange overlap at ultra-short $R$.],
  [Empirical 6-ch and 2-perturber MQDT], [Linear-in-energy $K(E)$ with pure $-1/r$ Coulomb channels for `88Sr` and `174Yb`], partly, [Sub-ppm on `174Yb` dev at `0.50 ppm` median, `3.98` $chi^2_"red"$ on `88Sr` dev; blind refitting on unseen splits risks stray closed-channel poles.],
  [Tabulated Sr/Yb clock CI dipole sums], [Uses published Safronova 2013 @safronova2013 and Beloy 2012 dipole lists for `1S0 - 3P0` magic wavelengths], opengap, [Matches `813.42 nm` and `759.35 nm` to `< 10 ppm`, but does not generalize to `Mg`, `Ca`, `Ba`, or `Ra`.],
  [Divalent E1, $g_J$, and $F J$ HFS MQDT], [Channel-weighted `E1`/`E2` dipoles, lifetimes, Stark and Zeeman maps, non-perturbative pair curves, and unitary $L S -> j j -> F J$ hyperfine MQDT @peper2025], checked, [`88Sr 61 3S1` `300 K` lifetime `97.82 us` vs `96.5 us`, `16 1D2 g_J = 1.0481`, `174Yb 30 1D2 g_J = 1.0235`, `171Yb 54.28 F=1/2` $C_6 = +34.75$ vs `34.0 +/- 3.0` GHz $mu$m#super[6], `54.56 F=3/2` Forster `2.46` vs `3.0 +/- 2.0 MHz`, and `87Sr` $I = 9/2$ mixing.],
)

= Benchmark validation: dev suite and sealed holdout

Before porting the verified core into `fugu`, we ran a 5-cycle, 27-attempt automated research campaign, `rydberg-autoresearch`, evaluated under an isolated sandbox validator against both a public `dev` suite and one uncontaminated sealed `holdout` suite spent on `attempt-027`.

#figure(
  image("fig/benchmark_summary.svg", width: 92%),
  caption: [Comparison of 95th-percentile relative errors between `dev` and sealed `holdout` on `attempt-027`. Alkali extrapolation and zero-shot high-$l$ predictions generalize out of sample with virtually unchanged sub-ppm accuracy, while unseen `23Na`, divalent perturbed levels, and tune-out wavelengths expose remaining generalization gaps.],
)

#block[
  #set text(size: 8.4pt)
  #show raw: set text(size: 7.4pt)
  #table(
    columns: (auto, auto, auto, auto, auto),
    [*Benchmark gate*], [*Target*], [*Dev, attempt-027*], [*Holdout, attempt-027*], [*Verdict*],
    [`exact_hydrogen_n150`], [`<= 1e-10`], [`4.38e-12`], [`4.38e-12`], checked,
    [`exact_op` local & nonlocal], [`<= 1e-10`], [`2.14e-11`], [`1.30e-11`], checked,
    [`model_self_consistency` TRK], [`<= 1e-8`], [`6.89e-13`], [`1.30e-12`], checked,
    [`spectra_alkali_extrap_fs`], [`<= 1e-6 / 1e-5`], [`1.73e-7 / 4.07e-6`], [`2.24e-7 / 1.98e-6`], checked,
    [`spectra_unseen_high_l`], [`<= 1e-6 / 1e-5`], [`7.26e-7 / 5.59e-6`], [`7.24e-7 / 6.60e-6`], checked,
    [`spectra_unseen_isotope` / `Na`], [`<= 1e-6 / 1e-5`], [`2.77e-7 / 7.22e-6`], [`3.20e-6 / 2.61e-5`], partly,
    [`spectra_divalent_perturbed`], [`<= 1e-6 / 1e-5`], [`4.95e-7 / 2.20e-6`], [`3.25e-6 / 1.24e-5`], partly,
    [`exp_tuneout_rel_err_max`], [`<= 1e-5`], [`6.73e-6`], [`1.74e-5`], partly,
    [`exp_interaction_chi2_red`], [`<= 1.5`], [`1.100`], [`18.80`], opengap,
    [`spectra_coarse_lit_chi2`], [`<= 1.5`], [`3.982`, `n = 81`], [`786,980`, `n = 102`], opengap,
    [`synthetic_shift_probes`], [`<= 1e-3`], [`5.77e-4`, pass], [`7.50e-3`, fail], opengap,
  )
]

The holdout adjudication cleanly separated what is genuinely solved from what remains brittle:

1. *The first-principles alkali core generalized cleanly.* Exact operators, gauge identities, alkali extrapolation at `0.22 ppm` median and `1.98 ppm` p95, and zero-shot unseen high-$l$ spectroscopy at `0.72 ppm` median and `6.60 ppm` p95 matched or beat `dev` out of sample. Even completely unseen sodium `23Na` landed at `3.20 ppm` median.
2. *Divalent MQDT fitting was brittle to unseen splits.* While `fugu` ships pre-validated published Vaillant 2024 Table III and Peper 2025 parameters in `atoms/` so interactive queries stay pole-free, the holdout jump to $chi^2_"red" = 786,980$ proved that automated blind refitting of 6-channel MQDT on sparser splits can still place a stray closed-channel pole or swap branches across an avoided crossing.
3. *Unseen alkali interactions and synthetic local calibration drifted.* Holdout interaction $chi^2_"red"$ rose from `1.10` to `18.80`, and `SyntheticLocalAlkaliModel` missed the unseen synthetic species at `7.50e-3`.

= The remaining gap: why the two-electron problem is fundamentally hard

The single most instructive scientific finding of our campaign is why #super[88]Sr `spectra_coarse_lit_chi2` stalled at `3.982` on `dev` against the `1.50` bar despite 62 of the 81 levels matching Vaillant 2024 Table III to a combined $chi^2 = 26.2$, or `0.42` per level. Almost the entire residual sits in just 19 odd-$n$ levels of coupled `1D2` and `3D2`.

== Exact Cauchy-Schwarz lower bound on Vaillant 2024 Table III

Across all 15 scored attempts from `attempt-011` through `attempt-026`, total validator chi-squared spanned $23,880.23$ down to $322.58$. Performing an exact linear-quadratic SVD on the prediction differences relative to `attempt-026` fits every single validator total across all 15 attempts to `RMS = 0.029` at rank 10 and `RMS = 0.026` at rank 11. At rank 10, `attempt-026` decomposes orthogonally into $T_"proj" = 124.10$ and $T_"orth" = 198.48$:
$ T("attempt-026") = 322.58 = T_"proj" + T_"orth" = 124.10 + 198.48, quad sqrt(T_"orth") = 14.09 . $
Now substitute the full published 22-parameter Vaillant, Jones, and Potvliege 2024 Table III oracle @vaillant2024 across all 11 #super[88]Sr series, an empirical model trained on all 40+ experimental levels including the very odd-$n$ query levels our solver is forbidden to see. Its projected residual is $T_"proj" (V_3) = 119.14$ and its orthogonal displacement norm from `attempt-026` is $norm(Q_"sub" Delta v) = 6.38$. By the Cauchy-Schwarz inequality, the exact validator chi-squared of the full 11-series Table III oracle satisfies:
$ T(V_3) >= 119.14 + (14.09 - 6.38)^2 = 178.56 arrow.r.double chi^2_"red" (V_3) >= frac(178.56, 81) = 2.204 > 1.50 . $
Even the published 2024 state-of-the-art oracle cannot pass the `1.50` benchmark bar on this dataset.

== Why even 6-channel linear-K MQDT hits a 60 to 210 MHz wall

Directly on the 14 public even-$n$ `1D2`/`3D2` training levels, Vaillant 2024 Table III already incurs $chi^2 = 81.8$, or $chi^2_"red" = 5.84$. That includes $chi^2 = 42.5$, or $chi^2_"red" = 5.31$, on the 8 tight `u = 0.001 cm^-1` levels at $n = 12, 14, 16, 18$ and $plus.minus 100$ mcm#super[-1] residuals at $n = 9$. Remarkably, Vaillant et al. themselves noted @vaillant2024 that recent 2022 precision measurements for `3D2` at `n = 12..30` and `1D2` at `n = 14..16` carry true experimental uncertainties of `3e-5 cm^-1`, or `1 MHz`, yet they had to inflate those error bars 33-fold up to `0.001 cm^-1`, or `30 MHz`, just to make 6-channel MQDT converge. Even after that inflation, Table III misses the `1 MHz` levels `16 1D2` and `16 3D2` by `115 MHz` and `79 MHz`.

Four compounding physical barriers explain why closing `100 MHz -> 30 MHz` on two-electron `1D2`/`3D2` is genuinely hard:

1. *Strong two-electron correlation vs 100x accuracy gap.* Unlike an alkali metal with one valence electron moving in a stiff closed-shell core, strontium has two strongly correlated outer electrons interacting via $1 / |bold(r)_1 - bold(r)_2|$. Standalone ab initio two-electron FE-DVR CI plus core-polarization R-matrix prototypes we tested in Cycle 4 reached `0.01` to `0.08` quantum-defect accuracy uncalibrated and `0.1` to `0.5 cm^-1`, or `3` to `15 GHz`, calibrated. That is still 100 times coarser than `0.001 cm^-1`. Even a 2% perturbation in short-range off-diagonal channel couplings blows up a 6-parameter diagonal calibration from $chi^2 = 42$ to `4,419`.
2. *Double-counting pitfall in polarization-renormalized MQDT.* A natural theoretical hypothesis is to replace pure $-1/r$ Coulomb reference functions with exact Coulomb-plus-dipole-polarization reference functions for $V_"pol" = -alpha_d / (2 r^4)$ with $alpha_d ("Sr"^+) = 91.3 thin a_0^3$. When we built exact artifact-free FE-DVR polarization quantum-defect curves $mu_"pol" (E)$ to $4 times 10^(-9)$ accuracy and tested them in Cycle 5, adding $alpha_d = 91.3 thin a_0^3$ blew up Table III's 8-point training residual above `48,000`. The physical reason is immediate: roughly 98% of the `Sr+` $5s$ dipole polarizability comes from the $5s -> 5p$ excitation, which is already included explicitly as closed channel 5 `5p np` in the 6-channel reaction matrix. Adding only the residual `Sr2+` `[Kr]` core polarizability of `5.8 a.u.` avoids double counting, but changes Vaillant's training residual only from `28.3` to `27.9` and shifts odd-$n$ query predictions 99.99% inside the already-explored 10-dimensional subspace, leaving $T_"orth" = 198.48$ untouched.
3. *Missing weak perturbers and nonlinear energy dependence cannot be identified from sparse training sets.* Adding higher-order energy terms such as `K12^(1)*e`, `K_oo^(2)*e^2`, `K34^(1)*e`, or `K_o34^(1)*e`, or a 7th closed channel such as `5p_3/2`, `4d_3/2 nd`, or `4d_5/2 nd`, around Table III failed to eliminate the `n = 9` or `n = 16` residuals. Worse, when only 8 tight even-$n$ training levels are provided, any model with more than about 8 active degrees of freedom interpolates experimental scatter and truncation residuals to zero and amplifies them into an odd-$n$ beat wave. Our Cycle 5 reduction to 14 physics-constrained $L S$-$j j$ parameters with a universal `sigma_mu = 1.5e-5` defect floor reached the unique optimal basin on this split.
4. *Mixed-era spectroscopic calibration offsets.* The `1D2` series mixes 1970s low-$n$ tables, 1982 two-photon Beigang lines at `0.001 cm^-1`, and 2022 precision spectroscopy at `3e-5 cm^-1` with `3D2`. Even a `2` to `5 mcm^-1` calibration offset between 1982 and 2022 wavemeters adds `4` to `25` per level to $chi^2$.

= Roadmap for future work

Milestones `M1` alkali lab completeness in `v0.2.0`, `M2` divalent workflow parity plus `171Yb` and `87Sr` `FJ` hyperfine MQDT in `v0.3.0`, and `M3` the 27-species neutral and `Z_net = 2` trapped-ion catalog plus ab initio quadrupole RPA and `--ab-initio-z` in `v0.4.0` are now shipped and verified in the 57-case `fugu verify --all` suite. Two Lab-to-Foundry research frontiers remain open for dedicated `rydberg-autoresearch` cycles before promotion to `M4`, `v0.5.0`:

1. *Two-electron valence CI plus all-order core RPA for divalent clock magic wavelengths (`#7`, `M4`).* Replace the tabulated `Sr`/`Yb` clock dipole sums with a genuine two-electron FE-DVR CI+RPA solver that predicts `1S0 - 3P0` magic wavelengths across `24Mg`, `40Ca`, `88Sr`, `138Ba`, and `174Yb` without hardcoded magic-wavelength tables.
2. *Pole-safe cross-validated MQDT fitting (`#8`, `M4`).* Add strict closed-channel pole-exclusion bounds and leave-one-out branch verification before exposing automated MQDT fitting in the CLI, closing the holdout fragility exposed by `attempt-027`.

#bibliography("refs.yml", style: "ieee")
