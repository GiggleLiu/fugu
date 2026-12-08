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
  #text(size: 10.5pt)[Algorithms, key approximations, benchmark validation, and two-electron progress] \
  #v(2pt)
  #text(size: 9pt, fill: luma(90))[fugu technical note · v0.6.0 · 2026-12-07]
]
#v(6pt)

#box-note[
  *Executive summary.* Neutral-atom quantum processors rely on accurate Rydberg energies, dipole matrix elements, polarizabilities, lifetimes, and pair potentials across both alkali and alkaline-earth species. Standard Python calculators such as ARC @sSibalic2017 and PairInteraction @weber2017 suffer from inner-cutoff Numerov drift at high $n$, truncated sum-over-states polarizability errors, and missing high-$l$ core-polarization physics. We built `fugu` in pure Rust using a Gauss-Lobatto FE-DVR radial basis, self-consistent relativistic ZORA frozen-core Dirac-Fock, nonlocal Brueckner $Sigma_1$ core-valence correlation, full nonlocal $j$-subshell dipole and quadrupole TDHF-RPA exchange, continuum-complete reduced-mass Sternheimer equations with real-frequency valence-core Pauli blocking, a four-component Shabaev DKB Dirac-Coulomb-Breit-QED engine (`fugu dcb`), two-panel Chebyshev-Seaton R-matrix matching, $C^1$ FE-DVR bridge-node Rydberg matching, shared-grid 6th-order Chawla-Numerov integration, Patenotte sum-rule subtraction, Lu-Fano multichannel quantum defect theory, pole-safe cross-validated MQDT fitting, and first-principles two-electron `CI+MBPT(GW)+TDHF-RPA`. On Campaign 1, the alkali core passed every exact operator guard at $10^(-12)$ to $10^(-11)$, passed alkali extrapolation at 0.22 ppm median and 1.98 ppm p95 on sealed holdout, and predicted zero-shot unseen high-$l$ `F` and `G` states at 0.72 ppm median and 6.60 ppm p95 on both dev and sealed holdout. In `v0.6.0`, coupling nonlocal Brueckner $Sigma_1$, full nonlocal TDHF-RPA exchange, real-frequency valence-core Pauli blocking $Delta alpha_"vc" (omega)$, exact reduced-mass frequency scaling, and $C^1$ FE-DVR bridge-node Rydberg matching yields `7Li`, `23Na`, `39K`, `87Rb`, `133Cs`, `40Ca+`, and `88Sr+` static polarizabilities within `0.004%` to `0.55%` of primary references, `39K` and `87Rb F = 2` tune-outs at `-0.86 ppm` and `-1.04 ppm` via ZORA (tightening to `-0.36 ppm`, or `0.28 pm` residual at `790.032044 nm`, and `alpha_0 = 320.09 a_0^3` in the energy-matched 4c `EnergyMatched4cMonovalent` route), the Cooper-minimum `87Rb 5S1/2 - 6P3/2` dipole at `+0.21%`, and `87Rb 50S` and `70S` radiative lifetimes to `-0.03%` against ARC. On Campaign 2 for the two-electron frontier, our cotangent-pole MQDT fitter reached `9/9` dev pass and `0/10` stray poles and `0/10` branch swaps across all dev and sealed-holdout splits, while our generic two-electron `CI+MBPT(GW)+TDHF-RPA` solver reproduced exact helium to `9.1e-5`, zero-shot `24Mg`, `88Sr`, and `174Yb` clock magic wavelengths below `0.5%`, and out-of-sample `9Be`, `40Ca`, and `138Ba` static polarizabilities within `0.56%` to `1.12%`. The v0.6.0 release also adds strict `embedded-data` separation with typed `CalculationProvenance` and `fugu solve`, schema v2 atom records with certified `fugu ritz` generation, versioned 4c response caches (`0.02 ms` 100-wavelength sweeps), order-5 octupole couplings in `pair_3d`, metastable E2+M1 ion and hyperfine `FJ` lifetimes, and derived uncertainty components with stratified `69/69` CLI verification. We also document the remaining physical walls transparently: the exact $chi^2_"red" >= 2.204$ Cauchy-Schwarz lower bound on Vaillant 2024 Table III for #super[88]Sr `1D2`/`3D2` and the frozen-`4f^14` `4f^13 5d 6s^2 1P1` core intruder in #super[174]Yb.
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
Exact Wigner-Eckart exchange phases $(-1)^(j_(p') + j_b + k + 1)$ on direct-order exchange $X$ and $(-1)^k$ on crossed-order exchange $Y$ preserve core spin-orbit screening asymmetries such as $4p_(3/2) - 4p_(1/2)$ in rubidium. Both the dipole `L = 1` and electric-quadrupole `L = 2` coupled TDHF-RPA equations store the full induced core response channels `u_(a -> l' j')`, so `reduced_e1`, `reduced_e2`, and `ground_dynamic_pol_au` apply the complete nonlocal dressed operator $r^L + delta V_"dir" + delta V_"ex" [u]$ directly to valence orbitals rather than stopping at the local direct potential $delta V_"dir"$. Dipole RPA matches both singly and doubly charged noble-gas cores to 0.1% to 1.5%: `Rb+` `9.0765` vs `9.076` $a_0^3$, `K+` `5.46` vs `5.488` $a_0^3$, `Cs+` `15.81` vs `15.73` $a_0^3$, `Ca2+` `3.254` vs `3.26` $a_0^3$, `Sr2+` `5.813` vs `5.813` $a_0^3$, and `Ba2+` `10.610` vs `10.61` $a_0^3$ @peper2019 @allinson2025.

Low-lying one-valence `s`, `p`, and `d` channels replace the local parametric core-polarization potential with the ab initio nonlocal Brueckner self-energy $Sigma_1$ computed by `build_brueckner_sigma1`: second-order MBPT plus Pauli spin-1/2 `gamma_0 = 0.5` dynamical monopole `GW` screening and TDHF-RPA multipole screening `gamma_lf`. Default calibrated spectroscopy applies one spin-orbit-averaged Brueckner scale factor $lambda_l$ per `(l, j)` doublet plus a minimal lowest-eigenstate fine-structure shift to preserve exact $D_1$ and $D_2$ transition poles, while uncalibrated `--ab-initio-z` uses pure $lambda_l = 1.0$, cutting zero-parameter `87Rb 5S1/2` binding error from `1.6%` to `0.92%`. Coupling nonlocal Brueckner orbitals to the full nonlocal TDHF-RPA operator and the real-frequency valence-core Pauli-blocking counterterm $Delta alpha_"vc" (omega)$ brings neutral alkali and trapped-ion static ground polarizabilities into `0.004%` to `0.55%` agreement with reference values: `7Li` `164.21` vs `164.2`, `23Na` `163.36` vs `162.7`, `39K` `291.61` vs `290.0` (Gregoire) or `290.6` (Holmgren), `87Rb` `319.23` vs `320.1` (`319.8`), `133Cs` `400.07` vs `401.2` (`400.8`), `40Ca+` `76.16` vs `76.1`, and `88Sr+` `91.15` vs `91.3` $a_0^3$. It also cuts error on the cancellation-sensitive Cooper-minimum `87Rb 5S1/2 - 6P3/2` dipole from `-1.4%` to `+0.21%` at `0.5241` vs `0.5230` $e a_0$ and matches `87Rb 5S1/2 - 4D5/2` quadrupole `E2` at `40.496` vs `40.37` $e a_0^2$. Converged cores cache automatically to `~/.cache/fugu`.

== Continuum Sternheimer polarizability and Patenotte sum-rule subtraction

For alkali and ion ground states at arbitrary frequency $omega$, `ground_dynamic_pol_au` converts photon frequency to the exact reduced-mass energy scale $omega_mu = omega (R_infinity / R_mu)$, solves the inhomogeneous Sternheimer equations $(H_(P_j) - E_0 plus.minus omega_mu) psi^((1))_plus.minus = Q_"virt" (r + delta V_"dir" + delta V_"ex" [u]) psi_0$ directly on the complete FE-DVR basis for both $j = 1/2$ and $j = 3/2$, adds the frequency-dependent core response $alpha_"core" (omega)$, and subtracts the real-frequency valence-core Pauli-blocking counterterm $Delta alpha_"vc" (omega)$ for occupied $p$-core excitations blocked by the valence $s$ electron. The same Sternheimer solutions also yield the exact non-zero ground-state vector polarizability $alpha_1 (omega)$ (giving `-14.675 a_0^3` for `87Rb 5S1/2` at `1064 nm`, matching our 4c solver `-14.70 a_0^3` to `0.17%`). Because the FE-DVR basis spans both bound and discretized continuum states with zero truncation error, bare-nucleus `1H` reproduces `4.5000000000` $a_0^3$ to `< 1e-9`, while ZORA alkali tune-out wavelengths reach the 1-ppm scale: `39K` at `768.9705 nm` vs `768.9712(15)` nm (`-0.86 ppm`, inside $1 sigma_"expt"$); `87Rb` $5S_(1/2) thin F = 2$ at `790.0315 nm` vs the corrected Leonard erratum `790.032326(32)` nm (`-1.04 ppm`) @leonard2015; `87Rb` $5S_(1/2) thin F = 1$ at `790.0173 nm` vs `790.01858(23)` nm (`-1.65 ppm`); and `133Cs` at `880.227 nm` vs $880.25 plus.minus 0.04$ nm (`-0.58 sigma`). Moving to the energy-matched four-component DCB+QED+scaled $Sigma^((infinity))$+real-frequency full-exchange 4c TDHF-RPA route (`EnergyMatched4cMonovalent`) tightens `87Rb` $F = 2$ further to `790.032044 nm` (`-0.36 ppm`, `0.28 pm` residual) and static `alpha_0 = 320.09 a_0^3` (`+0.09%` vs `319.8`).

For excited Rydberg states at optical wavelengths such as `1064 nm`, where $omega >> Delta E_"Ryd"$, we apply Patenotte high-frequency sum-rule subtraction @patenotte2026:
$ alpha_0 (omega) = -frac(1, omega^2) + alpha_"core" (omega) + frac(2, 3(2j+1)) sum_k frac(Delta E_k^3 |chevron.l k || d || 0 chevron.r|^2, omega^2 (Delta E_k^2 - omega^2)) , $
and the corresponding $O(omega^(-3))$ vector subtraction. Factoring out the exact free-electron ponderomotive term $-1/omega^2$ makes the residual bound sum converge rapidly over $n plus.minus 14$.

== Two-panel Chebyshev-Seaton R-matrix, C1 FE-DVR matching, and Simpson Numerov

To eliminate finite-box crowding at high $n$, the inner FE-DVR R-matrix $R(E) = frac(1, 2) sum_k |phi_k (r_0)|^2 / (E_k - E)$ at $r_0 = 35 thin a_0$ matches onto Seaton's energy-analytic Coulomb pair $(f(E, r_0), g(E, r_0))$ @seaton1983. Factoring out $sin(pi nu)$ and $cos(pi nu)$ renders $(f, g)$ entire functions of energy, approximated to $10^(-12)$ over two Chebyshev panels covering $E in [-0.08, -0.008]$ and $[-0.008, 0]$ Ha. Exact Coulomb coordinate scaling $rho = Z_"net" r$, $tilde(E) = E / Z_"net"^2$, and $tilde(R) = Z_"net" R(E)$ generalizes the same interpolator to arbitrary ionic charge $Z_"net"$, matching pure hydrogen at $n = 150$ to relative error $7.5 times 10^(-13)$ and `He+` at $n = 100$ to $2.8 times 10^(-12)$ in microseconds.

Rydberg-Rydberg radial dipole and quadrupole integrals $chevron.l nu_1 l_1 | r^k | nu_2 l_2 chevron.r$ are integrated inward on a shared uniform grid in $x = sqrt(r)$, $u(r) = sqrt(x) thin y(x)$, via 4th-order Numerov and composite 4th-order Simpson quadrature with zero interpolation error and Weisheit-Hameed core-polarization dipole screening $r (1 - alpha_d (1 - e^(-(r/r_c)^3)) / r^3)$. For hybrid low-$n$ to Rydberg `E1` and `E2` transitions such as `5P -> 70S` or `6P -> 70S`, `matched_rydberg_fedvr_wf` solves the inner ZORA Dirac-Fock boundary-value problem directly on the FE-DVR cavity and matches both wavefunction amplitude $u(r_m)$ and spectral radial derivative $u'(r_m)$ continuously at an element bridge node $r_m in [20, 48] / Z_"net"$ before applying the full nonlocal TDHF-RPA operator. That removes inner-cutoff drift completely: exact `1H` hybrid `1S -> 6P..40P` and `50S -> 50P` dipoles match the analytical Gordon formula to `< 1e-5` and `< 1e-6`, `87Rb 5P3/2 -> 8S1/2` matches Safronova all-order at `0.717` vs `0.710` $e a_0$, and `87Rb` and `133Cs` `50S`/`70S` lifetimes match quantum-mechanical ARC @sSibalic2017 to `-0.03%` at `0 K` and `+0.25%` to `+0.70%` at `300 K`.

== External fields and non-perturbative pair diagonalization

- *DC Stark maps:* Assembles $H(E) = H_0 + E z$ in a coupled $(n plus.minus Delta n, l <= l_"max", j, m_j)$ basis using exact Wigner-3j/6j dipole couplings and $x = sqrt(r)$ Numerov radial integrals, tracking dressed states by maximum bare overlap.
- *Zeeman and diamagnetic maps:* Diagonalizes $H(B) = H_0 + mu_B g_J m_j B + frac(1, 8) B^2 r^2 sin^2 theta$ across same-parity $Delta l = 0, plus.minus 2$ manifolds via exact $C^((2))_0$ quadrupole angular couplings and $chevron.l r^2 chevron.r$ radial integrals.
- *Pair blockade potentials $V(R, theta)$:* Evaluates the full spherical dipole-dipole tensor rotated to arbitrary polar angle $theta$ between $hat(z)$ and $hat(R)$, extracts exact second-order $C_6$ and blockade radius $R_b = (frac(|C_6|, Omega))^(1/6)$, and diagonalizes the coupled 71-state pair Hamiltonian at each distance $R$ to report exact shifts, bare overlaps, and dominant perturbing pair admixtures @beguin2013 @weber2017.

== Lu-Fano multichannel quantum defect theory for divalent atoms

For #super[88]Sr, #super[87]Sr, #super[174]Yb, and #super[171]Yb, open singly excited channels $o$ couple to closed doubly excited core channels $c$ via a smooth linear reaction matrix $K(E) = K^((0)) + K^((1)) e$ or Fano orthogonal rotation $U = U_"base" product R(theta_(i j) (epsilon))$. Eliminating closed channels yields the exact Schur complement:
$ K_"eff" (E) = K_(o o) (E) - K_(o c) (K_(c c) (E) + tan(pi nu_c (E)))^(-1) K_(c o), quad det(K_"eff" (E) + tan(pi nu_o)) = 0 . $
For coupled $J = 2$ `1D2` and `3D2` manifolds, we diagonalize the $2 times 2$ matrix $K_"eff" (E)$ continuously across a dense $nu$-grid, track eigenvectors by overlap, refine every root by Brent's method, recouple $j j -> L S$ amplitudes to extract perturbed Lande $g_J$ and channel-weighted `E1`/`E2` dipoles, and evaluate Seaton's exact open-channel normalization fraction $|Z_o|^2$. For nuclear-spin isotopes #super[171]Yb with $I = 1/2$ and #super[87]Sr with $I = 9/2$, `hyperfine_mqdt.rs` builds the exact unitary $L S -> j j -> F J$ frame transformation via Wigner 6j and 9j symbols ($U^T U = I$ to `3.7e-15`), solves the Fano determinant across the split $F_c = I plus.minus 1/2$ ionization thresholds @peper2025, and evaluates paramagnetic Lande $g_F$ with exact Numerov radial overlaps $O_(i b, i' b') = chevron.l nu_(i b) | nu_(i' b') chevron.r$ across the `12.64 GHz` #super[171]Yb#super[+] hyperfine splitting.

== Pole-safe cross-validated Lu-Fano MQDT fitting

Blind nonlinear fitting of closed-channel reaction matrices $K_(c c) (E)$ can drift a closed-channel tangent pole `tan(pi nu_c)` directly into an unobserved gap between training levels, creating a spurious level or swapping singlet and triplet branches across an avoided crossing. `crates/fugu/src/mqdt_fit.rs` eliminates that failure mode with a cotangent-pole Schur-complement parameterization:
$ K_"eff" (E) = K_(o o) (E) - sum_p frac(bold(g)_p bold(g)_p^T, tan(pi (nu_(c, p) (E) - nu_(c, p) (E_p)))) , $
where each physical pole energy $E_p$ is box-constrained inside verified perturber windows or detected defect spikes and every coupling vector $bold(g)_p$ must pass leave-block-out cross-validation before adding a pole tier. Two numerical safeguards keep the optimizer well-behaved. First, clamping the local defect slope factor $(1 + d mu / d nu)$ inside `[0.2, 4.0]` in the fast residual proxy prevents Levenberg-Marquardt from collapsing a Froissart doublet onto a single training point with $bold(g)_p -> 0$. Second, exact SVD rank and condition-number diagnostics on the column-equilibrated Jacobian refuse underdetermined inputs with `refused_ill_conditioned` rather than extrapolating noise, while rotation-invariant asymptotic eigenvector projection assigns every predicted query root without branch swaps.

== First-principles two-electron valence CI+MBPT(GW)+TDHF-RPA

To predict divalent static polarizabilities and `1S0 - 3P0` clock magic wavelengths from nuclear charge $Z$ alone without hardcoded dipole tables, `crates/fugu/src/ci_rpa.rs` couples a relativistic frozen-core `V^(N-2)` ZORA Dirac-Fock ionic core to a two-electron configuration-interaction plus many-body perturbation theory solver on a dual Sturmian FE-DVR basis. For helium at $Z = 2$, an exact Coulomb-Sturmian dual basis yields $E("1S0") = -2.903460$ Ha, relative error `9.09e-5`, and static polarizability $1.383907 thin a_0^3$, relative error `5.16e-4`. For alkaline-earth atoms `9Be`, `24Mg`, `40Ca`, `88Sr`, `138Ba`, and `174Yb`, the solver combines three ab initio core-valence ingredients:

1. *Dynamical monopole GW self-energy with Pauli spin-1/2 exchange.* The $k = 0$ one-body core-polarization self-energy $Sigma_1$ evaluates the exact 24-point rational Gauss-Legendre imaginary-frequency integral with Cauchy half-residue, weighted by the Pauli spin-1/2 monopole exchange factor $gamma_0 = 1 - 1 / (2 s + 1) = 0.5$ so a valence electron does not screen itself through same-spin monopole bubbles. We verified the coupled $K = 0$ RPA linear response to 6 digits against finite-difference Hartree-Fock on `Be2+`.
2. *All-order TDHF-RPA screening in $Sigma_2$ and $k >= 1$ multipoles.* Two-body core-valence screening $Sigma_2$ uses full monopole dRPA at $k = 0$ and ab initio TDHF-RPA screening factors $gamma_"lf"$ for $k >= 1$, paired with Brueckner orbital renormalization $Z_v$ and coupled $j$-subshell RPA dipole dressing on the transition operator $hat(d) + delta V_"RPA" (omega)$.
3. *Frequency-dependent CI polarizability with optional low-$n$ anchor calibration.* Exact Lanczos or dense resolvent inversion over the correlated `J = 0, 1` CI eigenspectrum yields dynamic `1S0` and `3P0` polarizabilities $alpha(omega)$ and locates the zero-shot magic crossing directly, with optional transition-energy anchoring to low-$n$ experimental clock and resonance lines when `--zero-shot` is not requested.

= Key approximations and verification status

Every physical and numerical approximation in `fugu` is listed below with its measured impact and current verification status.

#table(
  columns: (1.5fr, 1.8fr, auto, 1.5fr),
  [*Approximation*], [*Mechanism and regime*], [*Status*], [*Measured impact and limit*],
  [ZORA kinetic-SO operator], [Single-component relativistic reduction of Dirac equation], checked, [Matches heavy Cs core and $10^(-12)$ commutator TRK; omits tiny $O(alpha^4 Z^4)$ small-component tails versus X2C or 4c-Dirac.],
  [Frozen-core DF + full nonlocal TDHF-RPA + $Delta alpha_"vc"$], [All-order core-polarization direct plus exchange screening on $L = 1, 2$ operators with real-frequency valence-core Pauli blocking, without second-order structure radiation and normalization], checked, [Matches `Rb+`, `K+`, `Cs+` $alpha_d$ to `0.005%` to `0.5%`, `7Li`/`87Rb`/`133Cs`/`40Ca+`/`88Sr+` $alpha_0$ to `0.004%` to `0.28%`, `87Rb 5S-6P3/2` to `+0.21%`, `87Rb 5S` vector $alpha_1(1064)$ to `0.17%` vs 4c, and `39K`/`87Rb F=2` tune-outs to `0.86` and `1.04 ppm` (`0.36 ppm` in energy-matched 4c); SR+N enters near `0.1%` in heavy alkalis @roberts2023.],
  [Nonlocal Brueckner $Sigma_1$ + Ritz defects], [Spin-orbit-averaged `lambda_l Sigma_1` calibrated to low-$n$ anchors with exact reduced-mass $R_mu$ scaling], checked, [Sub-ppm extrapolation up to $n = 150$ at `0.22 ppm` median on sealed holdout; uncalibrated `lambda = 1` cuts `87Rb 5S1/2` error to `0.92%`.],
  [High-$l$ RPA polarization + Dirac FS], [Adiabatic $alpha_d$ and non-adiabatic $(alpha_q - 6 beta)$ hydrogenic shifts for $l >= 4$], checked, [Full autoresearch GW-BSE+$Sigma^((2+3+4))$ passed unseen `F, G` at `0.72 ppm` median on holdout; analytic polarization matches `G, H` below `0.5 ppm` while `F` benefits from tabulated defects.],
  [Patenotte sum-rule + paraxial tweezers], [Exact $-1/omega^2$ free-electron subtraction plus 2D Gauss-Legendre averaging over `TEM00` and `LG01` beams], checked, [Removes 180x vector-polarizability blowup at `1064 nm`, reproduces tight-waist trap reduction, and flips `LG01` bottle beams to attractive trapping; non-paraxial vector corrections enter below $w_0 < 0.7 thin lambda$.],
  [$C^1$ FE-DVR matching + Simpson Numerov], [Exact $C^1$ FE-DVR bridge-node matching for hybrid low-$n$ to Rydberg lines plus shared-grid Simpson $x = sqrt(r)$ Numerov], checked, [Matches exact `1H` Gordon `< 1e-6`, `87Rb 5P3/2-8S1/2` `0.717` vs `0.710` $e a_0$, `87Rb 5S-4D5/2` `E2` `40.496` vs `40.37` $e a_0^2$, and `87Rb`/`133Cs` `50S`/`70S` lifetimes to `-0.03%` at `0 K` and `0.25%` to `0.70%` at `300 K` vs ARC.],
  [Multipole `(E, B)` pair basis (collinear & 3D)], [Angle-rotated $R^(-3)$, $R^(-4)$, and $R^(-5)$ including rank-3 octupole $V_(1,3) + V_(3,1)$ and $C_8^("dd-do")$ across collinear and 3D `(E, B)` fields], partly, [Matches Ravets 2014 `59D3/2` Forster tuning (`29.6` vs `32 +/- 4 mV/cm`), `87Rb + 133Cs` interspecies $C_6$ to `< 0.3%`, and `53D3/2` order-5 shifts (`C5 = +0.2070, C6 = -16.5037, C8 = -0.6513, V(4 um) = -3.529 MHz`) identically between `pair` and `pair_3d` with live discarded-space truncation estimates; omits Le Roy exchange overlap at ultra-short $R$.],
  [Empirical and pole-safe Lu-Fano MQDT], [Cotangent-pole Schur complement with leave-block-out CV, anti-pole-pinning guard, and SVD rank refusal], checked, [`0/10` stray poles and `0/10` branch swaps across all Campaign 2 dev and holdout splits; `174Yb` extrapolation `6.10e-6` p95 and `88Sr` `1.50e-3` p95 on holdout.],
  [Two-electron `CI+MBPT(GW)+TDHF-RPA`], [Frozen-core `V^(N-2)` ZORA DF, Pauli `gamma_0 = 0.5` dynamical `GW`, TDHF-RPA `gamma_lf`, Brueckner `Z_v`, and dual Sturmian CI], partly, [Zero-shot `24Mg` `0.051%`, `88Sr` `0.466%`, `174Yb` `0.423%`, `40Ca` `0.905%`, `9Be` `0.563%`, `138Ba` `0.599%`; frozen-`4f^14` `174Yb` omits the 16-electron `4f^13 5d 6s^2 1P1` intruder at `28,857 cm^-1` @dzuba2010 @safronova2012.],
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
2. *Divalent MQDT fitting was brittle to unseen splits in Campaign 1.* That holdout jump to $chi^2_"red" = 786,980$ motivated Campaign 2's cotangent-pole fitter in `v0.5.0`.
3. *Unseen alkali interactions and synthetic local calibration drifted.* Holdout interaction $chi^2_"red"$ rose from `1.10` to `18.80`, and `SyntheticLocalAlkaliModel` missed the unseen synthetic species at `7.50e-3`.

== Campaign 2 validation: two-electron frontier in v0.5.0

Following the Lab-to-Foundry protocol, we opened a dedicated Campaign 2 (`m4-two-electron`) with separate public `dev` and sealed `holdout` suites covering both pole-safe MQDT fitting (`#8`) and generic two-electron `CI+MBPT(GW)+TDHF-RPA` (`#7`). Candidate `attempt-007` passed all `9/9` dev instances before spending the sealed holdout gate once and porting identically to pure Rust.

#block[
  #set text(size: 8.2pt)
  #show raw: set text(size: 7.3pt)
  #table(
    columns: (auto, auto, auto, auto, auto),
    [*Campaign 2 instance*], [*Split*], [*Measured, attempt-007*], [*Guard / Target*], [*Verdict*],
    [`sr88_d2_even_odd`], [`dev`], [`0` poles, `0` swaps, `5.96e-4` p95], [`0` poles/swaps, `<= 1.5e-3`], checked,
    [`sr88_d2_block_crossing`], [`dev`], [`0` poles, `0` swaps, `3.68e-4` p95], [`0` poles/swaps, `<= 1.5e-3`], checked,
    [`yb174_d2_sparse_dev`], [`dev`], [`0` poles, `0` swaps, `2.14e-6` p95], [`0` poles/swaps, `<= 2e-5`], checked,
    [`synthetic_d2_dev`], [`dev`], [`exact_rms_z = 1.284`, `chi2_med = 0.619`], [`<= 1.5`], checked,
    [`rank_deficient_refusal`], [`dev`], [`refused_ill_conditioned`, `rank = 2.0`], [refuse with finite SVD], checked,
    [`he_exact`], [`dev`], [`E`: `9.09e-5`, `alpha_0`: `5.16e-4`], [`<= 1.5e-4` / `<= 1e-3`], checked,
    [`mg24_clock`], [`dev`], [`zs` `0.051%`, `cal` `0.042 nm`, `alpha_0` `0.388%`], [`<= 0.5%` / `<= 0.3 nm` / `<= 1.5%`], checked,
    [`sr88_clock`], [`dev`], [`zs` `0.466%`, `cal` `0.938 nm`, `alpha_0` `1.468%`], [`<= 0.5%` / `<= 2 nm` / `<= 2%`], checked,
    [`z_shift_control`], [`dev`], [`d_magic = -29.72 nm`, `d_1P1 = +1324 cm^-1`], [smooth non-zero shift], checked,
    [`yb174_d2_extrap`], [`holdout`], [`0` poles, `0` swaps, `6.10e-6` p95], [`0` poles/swaps, `<= 2e-5`], checked,
    [`synthetic_d2`], [`holdout`], [`0` poles, `0` swaps, `p95 = 1.53e-5`], [`0` poles/swaps, `chi2 <= 3`], checked,
    [`sr88_d2_extrap / stride3`], [`holdout`], [`0` poles, `0` swaps, `1.50e-3` / `7.33e-3` p95], [`0` poles/swaps], partly,
    [`be9_static` / `ba138_static`], [`holdout`], [`alpha_0` `0.563%` / `0.599%`], [`<= 1.5%` / `<= 2%`], checked,
    [`ca40_clock`], [`holdout`], [`zs` `0.905%`, `cal` `3.08 nm`, `alpha_0` `1.123%`], [`<= 1.5%` / `<= 2%`], partly,
    [`yb174_clock`], [`holdout`], [`zs` `0.423%`, `alpha_0` `4.752%`, `cal` `18.12 nm`], [frozen-`4f^14` boundary], partly,
  )
]

Two physical takeaways stand out from the Campaign 2 holdout. First, pole-safe cotangent-pole fitting completely eliminated the Campaign 1 failure mode: across all 10 dev and holdout MQDT splits, stray-pole and branch-swap counts stayed identically zero, while pure-Rust parallel CV completes `88Sr` `1D2`/`3D2` in under `0.15 s`. Second, adding the exact Pauli spin-1/2 factor `gamma_0 = 0.5` to the $k = 0$ dynamical `GW` self-energy brought zero-shot magic wavelengths under `0.5%` on `24Mg`, `88Sr`, and `174Yb`, and held out-of-sample `9Be`, `40Ca`, and `138Ba` static polarizabilities at `0.56%` to `1.12%` with zero species-specific tuning. The residual `4.75%` static and `18.1 nm` calibrated shift on `174Yb` is not a numerical artifact: it is the well-known 16-electron `4f^13 5d 6s^2 1P1` core-excited intruder at `28,857 cm^-1` @dzuba2010 @safronova2012, which mixes directly into `6s6p 1P1` and cannot appear inside any frozen-`4f^14` two-valence basis. `fugu` flags that physical boundary explicitly inside `uncertainty.rs` and CLI output.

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

= Architecture, 4c polarizability, and derived uncertainties

Beyond the core solvers above, `v0.6.0` hardens provenance, data hygiene, pair physics, and uncertainty accounting across six subsystems:

1. *Explicit provenance and data-free problem runner.* Compiling with `--no-default-features` disables the `embedded-data` Cargo feature (`HAS_EMBEDDED_DATA = false`), ensuring no catalog record can leak implicitly into ab initio runs. Every `fugu solve --problem <json>` execution (validated against `schemas/solve-problem.schema.json`) and `fugu tuneout` output carries a typed `CalculationProvenance` object (`InputMode`, `ElectronicDataSource`, `uses_measured_energies`, `uses_empirical_amplitudes`, `nuclear_inputs`), while `DivalentAtom::new_data_free` constructs divalent solvers without built-in tables.
2. *Schema v2 catalog and certified 4c Ritz generation.* All 28 `atoms/*.json` records carry `schema_version = 2` with per-series `series_meta` (`source`, `convention`, `sigma_mu`, `threshold_unc_cm`, `n_min`, `n_max`), regenerated deterministically from `atoms/sources/canonical_db.json` via `python3 tools/build_atoms_db.py --check`. Certified four-component Dirac-Bloch QDT defect series (`fugu ritz`) propagate convergence failures loudly and populate previously unmeasured ion series such as `40Ca+` `F5/2` and `F7/2` (`delta_0 = 0.0295 / 0.0293`).
3. *Energy-matched 4c polarizability and versioned response cache.* `EnergyMatched4cMonovalent` (`crates/fugu/src/dcb/sigma_inf.rs`) couples four-component DCB+QED+scaled $Sigma^((infinity))$ orbitals to real-frequency full-exchange 4c TDHF-RPA, reaching `alpha_0 = 320.09 a_0^3` (`+0.09%` vs `319.8`) and `87Rb F = 2` tune-out `790.032044 nm` (`-0.36 ppm`, `0.28 pm` residual) in `1.55 s` cold. Serializing the converged pole representation into `DcbCacheStore` / `PoleSpectrumCache` (`crates/fugu/src/dcb/cache.rs`) evaluates 100-wavelength sweeps in `0.02 ms` while refusing direct pole evaluations.
4. *Complete order-5 3D pairs, metastable ion lifetimes, and hyperfine `FJ` lifetimes.* `pair_3d.rs` now includes rank-3 octupole tensors (`d3_red`/`t3`), order-5 `(1,3)+(3,1)` couplings, and the exact $C_8^("dd-do")$ cross-term, matching `pair.rs` to four decimals on `87Rb 53D3/2` (`C5 = +0.2070`, `C6 = -16.5037`, `C8 = -0.6513`), while `pair.rs` exposes live discarded-space $Q$-space truncation estimates (`truncation_est_c6_ghz_um6`) and unified `fugu pair --forster`. `fields.rs` adds electric-quadrupole `E2` plus fine-structure `M1` metastable ion lifetimes (`40Ca+ 3D5/2 = 1.130 s`, `88Sr+ 4D5/2 = 0.386 s`, `138Ba+ 5D5/2 = 32.42 s`) and hyperfine-resolved `FJ` radiative plus `300 K` BBR lifetimes (`171Yb 54_F1/2 = 108.67 us`).
5. *Derived uncertainty components, 4c convergence ladders, and stratified verification.* `crates/fugu/src/uncertainty.rs` emits structured `UncertaintyComponents` (`input_unc`, `numerical_unc`, `truncation_unc`, `model_discrepancy_status`, `pole_proximity`), propagates `series_meta` covariances analytically via `propagate_ritz_level_sigma`, detects MQDT perturber crossings (`PoleProximityStatus`), computes four-component `(l_cc, n_virt, r_max)` numerical convergence ladders plus AM2013 nuclear-radius sensitivities (`compute_dcb_convergence_ladder`, giving `7Li` $I_s$ spread `0.272 cm^-1` and $sigma_"nuc" = 1.58 times 10^(-5)$ cm#super[-1], labeled `numerical_truncation_sensitivity` and `ModelDiscrepancyUnquantified`), and stratifies coverage with RMS standardized residuals and proper 95% interval scores (`compute_stratified_coverage`). All `69/69` checks in `fugu verify --all` report explicit `ref_class` strata (`28 experimental`, `30 theoretical`, `11 exact_identity`).

= Remaining physical boundaries

All planned roadmap milestones plus the pure first-principles four-component relativistic engine (`fugu dcb`) are shipped and verified across 69 live stratified CLI checks (`28 experimental`, `30 theoretical`, `11 exact_identity`): `M1` to `M4` cover the 28-isotope alkali, trapped-ion, and divalent catalog, high-$L$ ($F$ to $H$) and `173Yb` MQDT, order-5 collinear and 3D/heteronuclear pairs, pole-safe cross-validated Lu-Fano MQDT fitting, and two-electron `CI+MBPT(GW)+TDHF-RPA` (retired application-level commands from the 2026 paper remain reproducible at git tag `paper-2026-12`). On top of that fast pipeline, `fugu dcb` solves the four-component Shabaev DKB Dirac-Coulomb-Breit-QED equations with zero empirical fitting: focal nonlinear `CBS-EA-CCSD(T)` (`--ccsdpt`, `<= 0.24%` on $I_s$/FS and `<= 0.75%` on $alpha_0$ from #super[7]Li to #super[226]Ra#super[+]), direct threshold Dirac-Bloch R-matrix `EA-CCSD(T)` with two-body Gaunt, Shabaev SMS recoil, two-point high-$l$ extrapolation, and an all-order Bethe-Goldstone `pp`-ladder CBS tail (`--bloch-qdt --direct-cc`, `0.00055` and `0.00098` seven-channel $S$--$F$ RMS on #super[87]Rb and #super[133]Cs at $l_"cc" = 4$, tightening to `0.00041` / `0.00102` at $l_"cc" = 5$ and `0.00043` / `0.00109` at $l_"cc" = 6$), divalent Bloch-MQDT (`--bloch-mqdt`), and open-core `2v + 3p1h/4p1h` MR-RPA divalent clocks (`--divalent-clock`, capturing the #super[174]Yb `4f^13 5d 6s^2` intruder at `27,100 cm^-1`, tightening #super[88]Sr $Delta alpha$ to `-1.20%`, and landing Zn/Cd/Hg dipoles within `0.5%` to `0.7%`).

Three physical boundaries remain explicit:

1. *High-$n$ Rydberg binding versus optical ground-to-Rydberg lines.* Pure ab initio `--bloch-qdt --direct-cc` reaches $4 times 10^(-7)$ to $3 times 10^(-5)$ fractional binding-energy precision at $n = 70$ (`0.3` to `22 MHz`) and MHz Rydberg-Rydberg search guides for uncataloged heavy atoms. Absolute optical ground-to-Rydberg frequencies inherit the ground ionization-energy budget, bounded near $10^(-5)$ to $10^(-4)$ in heavy atoms by nuclear charge-radius uncertainty and two-loop QED, so sub-MHz optical lines rely on calibrated spectroscopic anchors.
2. *Cluster-scale multi-valence triples and open-$4f^k$ shells.* Reaching the `0.2%` BBR clock metrology bar purely ab initio without experimental level calibration requires connected multi-valence triples on `3D1` and `4f^13 5d 6s 6p` @dzuba2010 @safronova2012, and open-$4f^k$ lanthanides (`Er`, `Dy`) sit beyond closed-core one- and two-valence scope.
3. *Mixed-era wavemeter offsets in empirical MQDT.* As proved by our Cauchy-Schwarz bound above, moving below the `60` to `210 MHz` wall on #super[88]Sr `1D2`/`3D2` requires uniform modern spectroscopy without mixed-era calibration offsets.

#bibliography("refs.yml", style: "ieee")
