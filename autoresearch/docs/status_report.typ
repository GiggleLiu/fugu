#set page(
  paper: "us-letter",
  margin: (top: 0.42in, bottom: 0.44in, left: 0.50in, right: 0.50in),
  footer: context [
    #set text(size: 7.2pt, fill: rgb("#64748b"))
    #line(length: 100%, stroke: 0.4pt + rgb("#cbd5e1"))
    #v(1.5pt)
    Rydberg Autoresearch Status Report #h(1fr) Attempt 016, 2026-11-26 #h(1fr) Page #counter(page).display("1 / 1", both: true)
  ],
)

#set text(
  font: ("Helvetica Neue", "Helvetica", "Arial"),
  size: 8.3pt,
  fill: rgb("#0f172a"),
)
#set super(typographic: false, size: 0.68em, baseline: -0.35em)
#set sub(typographic: false, size: 0.68em, baseline: 0.18em)
#set par(justify: true, leading: 0.48em, spacing: 0.55em)
#set heading(numbering: "1.")

#show heading.where(level: 1): it => [
  #v(0.45em)
  #text(size: 9.8pt, weight: "bold", fill: rgb("#0f172a"))[#it]
  #v(-0.45em)
  #line(length: 100%, stroke: 0.7pt + rgb("#1d4ed8"))
  #v(0.2em)
]

#show heading.where(level: 2): it => [
  #v(0.25em)
  #text(size: 8.6pt, weight: "bold", fill: rgb("#1e3a8a"))[#it.body]
  #v(0.08em)
]

#let badge(label, bg, fg) = box(
  fill: bg,
  inset: (x: 4pt, y: 1.4pt),
  radius: 2pt,
  text(size: 7.0pt, weight: "bold", fill: fg)[#label],
)

#let pass-badge = badge("PASS", rgb("#dcfce7"), rgb("#166534"))
#let fail-badge = badge("GAP", rgb("#fee2e2"), rgb("#991b1b"))

// ==================== HEADER BANNER ====================
#box(
  width: 100%,
  fill: rgb("#f8fafc"),
  stroke: (left: 3pt + rgb("#1d4ed8"), rest: 0.5pt + rgb("#cbd5e1")),
  inset: (x: 9pt, y: 6.5pt),
  radius: 2pt,
)[
  #text(size: 13.0pt, weight: "bold", fill: rgb("#0f172a"))[
    First-principles Rydberg atom simulation at machine precision
  ]
  #v(1.5pt)
  #text(size: 8.3pt, fill: rgb("#334155"))[
    Autoresearch campaign status after Attempt 016: unified relativistic many-body and spectral-element solver for alkali and divalent neutral-atom processors
  ]
  #v(3.5pt)
  #grid(
    columns: (1fr, 1fr, 1fr, 1fr),
    gutter: 6pt,
    [
      #text(size: 7.0pt, fill: rgb("#64748b"), weight: "bold")[COMPOSITE SCORE] \
      #text(size: 10.2pt, weight: "bold", fill: rgb("#1d4ed8"))[3.836] #text(size: 7.4pt, fill: rgb("#475569"))[down from 1.40e7]
    ],
    [
      #text(size: 7.0pt, fill: rgb("#64748b"), weight: "bold")[VALIDATION GATES] \
      #text(size: 10.2pt, weight: "bold", fill: rgb("#059669"))[9 / 11 passing] #text(size: 7.4pt, fill: rgb("#475569"))[2 gaps left]
    ],
    [
      #text(size: 7.0pt, fill: rgb("#64748b"), weight: "bold")[OPERATOR PRECISION] \
      #text(size: 10.2pt, weight: "bold", fill: rgb("#0f172a"))[2.14e-11] #text(size: 7.4pt, fill: rgb("#475569"))[TRK 1.53e-12]
    ],
    [
      #text(size: 7.0pt, fill: rgb("#64748b"), weight: "bold")[CPU WALL-CLOCK] \
      #text(size: 10.2pt, weight: "bold", fill: rgb("#0f172a"))[142.5 s] #text(size: 7.4pt, fill: rgb("#475569"))[budget 300 s]
    ],
  )
]

= High-level picture and quantum-computing motivation

Neutral-atom quantum processors built on alkali species such as #super[87]Rb and #super[133]Cs and divalent species such as #super[88]Sr and #super[171]Yb rely on accurate atomic structure constants for every gate and optical trap. Entangling CZ gates depend on van der Waals blockade $C_6$ or resonant dipole-dipole Förster exchange $C_3$, optical tweezer arrays require magic and tune-out wavelengths where differential AC Stark shifts cancel, and stray-field budgets require dynamic polarizabilities $alpha(omega)$ up to principal quantum number $n = 150$.

Standard toolkits such as ARC 3.10.2 and PairInteraction 2.7.0 model the atom with a local potential, integrate radial wavefunctions inward using 4th-order Numerov, and compute $alpha(omega)$ and $C_6$ by truncating discrete sums over bound states. That approach breaks down in three ways. First, inward Numerov integration from an arbitrary inner cutoff accumulates about 1% error on high-$n$ dipole matrix elements by $n = 150$. Second, omitting relativistic core-polarization screening produces a 117$sigma$ error on the #super[87]Rb $D_2 slash D_1$ dipole ratio and shifts tune-out wavelengths. Third, empirical single-channel quantum defects fail to predict unseen high angular-momentum branches such as $n F$ and $n G$ and cannot model strong perturber avoided crossings in #super[88]Sr and #super[171]Yb.

This campaign builds a single sandboxed solver in `solve.py` with zero external atomic libraries, running under 300 s on one local CPU and passing strict causality probes on perturbed masses and synthetic potentials. The acceptance bar demands three simultaneous guarantees on a sealed holdout suite: numerical operator error $lt.eq 10^(-10)$ up to $n = 150$ with gauge and sum-rule residuals $lt.eq 10^(-8)$, sub-ppm held-out experimental spectra with median $lt.eq 10^(-6)$ and p95 $lt.eq 10^(-5)$ across every holdout family, and held-out interaction accuracy $lt.eq 10^(-5)$ on magic and tune-out wavelengths with reduced $chi^2 lt.eq 1.5$ on $E 1$, $alpha(omega)$, $C_3$, and $C_6$.

= Technical architecture: many-body physics and spectral algorithms

Instead of uniform finite differences, the solver partitions radial space at a compact cavity radius $r_0 = 35 a_0$ enclosing the entire ionic core, exchange kernel, and correlation self-energy. Four algorithmic modules connect quantum many-body theory to exact spectral linear algebra.

#grid(
  columns: (1fr, 1fr),
  gutter: 8pt,
  [
    == Spectral FE-DVR cavity and exact exterior matching
    Inside $r lt.eq r_0$, we discretize kinetic and nonlocal exchange operators using Gauss-Lobatto Finite-Element Discrete Variable Representation with order-10 Lobatto polynomials on a graded mesh down to $h_"min" = 2 times 10^(-3) a_0$. Because quadrature and interpolation nodes coincide, local potentials stay diagonal while Poisson multipole kernels $G_k (r, r')$ invert by dense spectral solves. At $r = r_0$, we extract the exact Bloch R-matrix $R(E) = 1/2 sum_k (|phi_k (r_0)|^2) / (E_k - E)$ and match $(psi'(r_0)) / (psi(r_0)) = [M(r_0) R(E)]^(-1)$ to exact exterior solutions: Chebyshev-interpolated Seaton Coulomb-Whittaker functions for penetrating $S, P, D$ states and exact inward Numerov integration on the stretched grid $x = sqrt(r)$ for high-$l$ polarization tails. This removes finite-box continuum crowding all the way to $n = 150$.

    == Continuum-complete response and pair downfolding
    To eliminate basis-truncation errors in $alpha(omega)$ and dispersion sums, we solve the inhomogeneous Dalgarno-Lewis linear system $(H_(l') - E_0 plus.minus omega)|psi^((1))chevron.r = hat(d)|psi_0 chevron.r$ on the complete FE-DVR Hilbert space, summing bound and continuum spectra simultaneously. Exact operator identities are verified directly on the fitted Hamiltonian: length-versus-velocity gauge via the exact nonlocal commutator $[H, r]$ and the Thomas-Reiche-Kuhn sum rule hold to $1.5 times 10^(-12)$. For two-atom $C_6$ and $C_3$, far-detuned pair manifolds with $|Delta E| gt 3$ GHz fold into the target block by second-order Schrieffer-Wolff perturbation theory, while near-resonant Förster blocks diagonalize non-perturbatively.
  ],
  [
    == Relativistic many-body theory and GW-BSE for alkalis
    For each closed-shell ionic core such as K#super[+], Rb#super[+], or Cs#super[+], we converge a self-consistent relativistic ZORA Dirac-Fock core inside $r_0$ with exact Wigner-Eckart angular recoupling. Penetrating $S, P, D$ series combine frozen-core relativistic Hartree-Fock, RPA-screened second-order exchange $Sigma^((2))_"ex"$, and a minimal short-range core-polarization calibration using cutoff radii $rho_kappa$ and two separable projectors. For unseen high-$l$ $F$ and $G$ states with zero training lines, we assemble an ab initio nonlocal energy-dependent correlation self-energy:
    $ hat(Sigma)(E) = hat(Sigma)^((2))_("GW+SOSEX") (E) + hat(Sigma)^((3,4))_"non-adiab" (E). $
    SVD compresses Goldstone 2p-1h denominators $(E + epsilon_a - epsilon_m - epsilon_n)^(-1)$ to rank $r approx 8$, assembling the $O(N^3)$ operator in milliseconds. We dress only the valence propagator $G_m$ with the calibrated inner $S, P, D$ Hamiltonian to capture $5 d$ collapse in #super[133]Cs and $3 d$ collapse in #super[39]K, keeping core excitations $G_n$ on bare Hartree-Fock so RPA sum rules hold. Core dipole response $(alpha_1, beta_1)$ comes from coupled imaginary-frequency Bethe-Salpeter equations with statically screened ladder kernels $W_k = (I - G_k chi_(0,k))^(-1) G_k$ and GW core-hole shifts, paired with exact direct-plus-exchange third-order $C_7$.

    == Schur-complement MQDT for divalent atoms
    In #super[88]Sr, #super[87]Sr, #super[174]Yb, and #super[171]Yb, doubly excited perturbers such as $4 d n d$ and $5 p n p$ mix strongly with open Rydberg series. Eliminating closed channels analytically gives the exact Schur complement:
    $ K_"eff" (E) = K_(o o) (E) - K_(o c) [K_(c c) (E) + tan(pi nu_c (E))]^(-1) K_(c o). $
    Analytic $L S$-to-$j j$ frame-transformation diagonality regularizes the 6-channel #super[88]Sr $D_2$ block, and exact reduced-mass scaling $R_mu$ transfers models zero-shot across isotopes.
  ],
)

#pagebreak()

= Current achievements through attempt 016

Over 16 tracked attempts across three autoresearch cycles, the composite validation score fell by a factor of $3.6 times 10^6$, from `1.40e7` in the initial FE-DVR baseline down to `3.836` in Attempt 016. Nine of eleven validation gates now pass simultaneously, and the solver already beats ARC 3.10.2 by $4.5 times 10^8$ on exact high-$n$ operators, by $290 times$ on the #super[87]Rb $D_2 slash D_1$ ratio, and by $2.3 times$ on unseen high-$l$ p95 error with zero $F$ or $G$ training lines.

#v(1pt)
#align(center)[
  #image("status_fig.svg", width: 100%)
]
#v(-4pt)
#text(size: 7.4pt, fill: rgb("#475569"))[
  *Figure 1.* Left: log-scale descent of the composite dev score from Attempt 003 through Attempt 016, reaching 3.84 against the 1.0 acceptance bar. Right: Attempt 016 normalized ratios against each gate threshold, with black diamonds marking ARC 3.10.2 reference values where available.
]

#v(3pt)
#table(
  columns: (2.35fr, 1.32fr, 1.45fr, 1.15fr, 0.65fr),
  inset: (x: 4.5pt, y: 2.3pt),
  stroke: (x: none, y: 0.35pt + rgb("#cbd5e1")),
  fill: (_, row) => if row == 0 { rgb("#f1f5f9") } else if calc.odd(row) { white } else { rgb("#f8fafc") },
  align: (left, right, right, right, center),
  text(weight: "bold", size: 7.8pt)[Validation gate],
  text(weight: "bold", size: 7.8pt)[Acceptance bar],
  text(weight: "bold", size: 7.8pt)[Attempt 016],
  text(weight: "bold", size: 7.8pt)[ARC 3.10.2],
  text(weight: "bold", size: 7.8pt)[Status],
  [Exact H operators up to $n = 150$], [$lt.eq 1.0 times 10^(-10)$], [`4.38e-12`], [`9.60e-3`], pass-badge,
  [Local and nonlocal synthetic operators], [$lt.eq 1.0 times 10^(-10)$], [`2.14e-11`], [n/a], pass-badge,
  [Gauge $[H, r]$ and TRK sum rule], [$lt.eq 1.0 times 10^(-8)$], [`1.53e-12`], [n/a], pass-badge,
  [Self-consistency and causality probes], [exact / pass], [`1.16e-12` / pass], [n/a], pass-badge,
  [Alkali extrap. and fine structure, $n = 78$], [med $10^(-6)$, p95 $10^(-5)$], [`1.73e-7` / `4.07e-6`], [uses full tables], pass-badge,
  [Divalent perturbed crossings, $n = 57$], [med $10^(-6)$, p95 $10^(-5)$], [`4.95e-7` / `2.20e-6`], [no Sr/Yb MQDT], pass-badge,
  [Unseen isotope transfer, $n = 8$], [med $10^(-6)$, p95 $10^(-5)$], [`1.75e-7` / `7.17e-6`], [full tables], pass-badge,
  [Tune-out and clock magic wavelengths], [max rel $lt.eq 1.0 times 10^(-5)$], [`6.73e-6`], [fails core pol.], pass-badge,
  [Interactions: $E 1$, $alpha$, $C_3$, $C_6$], [$chi^2_"red" lt.eq 1.5$], [`1.241`], [$D_2 slash D_1$ 117$sigma$], pass-badge,
  [*Unseen alkali high-$l$ $F, G$, $n = 59$*], [med $10^(-6)$, p95 $10^(-5)$], [*`2.29e-6` / `2.32e-5`*], [`5.38e-5` p95], fail-badge,
  [*#super[88]Sr coarse literature lines, $n = 81$*], [$chi^2_"red" lt.eq 1.5$], [*`5.754`*], [`2.14`], fail-badge,
)
#v(2pt)
#text(size: 8.0pt)[
  *Key Attempt 016 breakthroughs:* Combining GW-BSE core dipole response, dressed valence propagators in $Sigma^((2))$ and $S_(34)$, direct-plus-exchange $C_7$, and exact inward Numerov R-matrix matching cut unseen high-$l$ median error by $4.4 times$ from `1.00e-5` to `2.29e-6` and p95 by $2.2 times$ from `5.01e-5` to `2.32e-5`. Improved zero-shot #super[87]Rb $F$-state energies simultaneously lowered interaction $chi^2_"red"$ from `1.492` to `1.241`, bringing #super[87]Rb $53 D_(3 slash 2)$ and $62 D_(3 slash 2)$ $|C_6|$ to `15.05` and `740.5` GHz $mu"m"^6$ against experimental `13.7(1.2)` and `730(20)`. Overall sub-ppm spectral median is now `3.71e-7`, nearly $3 times$ better than the `1.0e-6` goal.
]

= Closing the final two gaps

Two authorized attempts remain in Cycle 3, Attempts 017 and 018, and the single sealed holdout adjudication budget stands untouched at `0 / 1`. Both remaining gaps are sharply localized rather than architectural.

#grid(
  columns: (1fr, 1fr),
  gutter: 7pt,
  [
    #box(
      width: 100%,
      fill: rgb("#fffbeb"),
      stroke: 0.6pt + rgb("#f59e0b"),
      inset: 6pt,
      radius: 2.5pt,
    )[
      #text(weight: "bold", fill: rgb("#92400e"), size: 8.4pt)[Gap 1: #super[88]Sr coarse $chi^2_"red"$ at `5.754` vs `1.5`, factor $3.8 times$]
      #v(2pt)
      *Diagnosis.* Switching the 6-channel #super[88]Sr $D_2$ fit to soft-$L_1$ loss cut the $11 \, ""^1 D_2$ residual by $30 times$, from `+0.181` to `-0.006` $"cm"^(-1)$, yet total coarse $chi^2_"red"$ moved from `5.222` up to `5.754`. That rules out $11 \, ""^1 D_2$ as the main driver and points to either the shifted $""^3 D_3$ closed-channel slope prior or an unmodeled perturber pole in another held-out #super[88]Sr series such as $""^1 P_1$, $""^3 P_J$, or high-$n$ $""^3 D_2$.

      *Plan for Attempt 017.* Audit all 81 held-out #super[88]Sr series curves individually against published Vaillant and Esherick quantum-defect tables, ablate soft-$L_1$ against the $""^3 D_3$ slope prior, and fix the offending channel's MQDT pole structure or frame-transformation constraint. Target: $chi^2_"red" lt.eq 1.2$.
    ]
  ],
  [
    #box(
      width: 100%,
      fill: rgb("#eff6ff"),
      stroke: 0.6pt + rgb("#3b82f6"),
      inset: 6pt,
      radius: 2.5pt,
    )[
      #text(weight: "bold", fill: rgb("#1e40af"), size: 8.4pt)[Gap 2: Zero-shot $F, G$ at `2.29e-6 / 2.32e-5`, factor $2.3 times$]
      #v(2pt)
      *Diagnosis.* High-$n$ #super[133]Cs $45 F_(5 slash 2, 7 slash 2)$ and $5 G$ to $45 G$ already land within `1` to `6 ppm`. Two localized residuals cause the remaining $2.3 times$ gap: low-$n$ #super[133]Cs $4 F$ to $6 F$ sit `+40` to `+64 ppm` high because at $E_v approx -0.031$ Ha static `scale = 1` dressing of $G_m$ and static Unsöld $macron(omega)_1$ in $S_(34)$ overestimate repulsion; and #super[39]K $30 F$ to $40 F$ sit `+6.5 ppm` high, pushing K $P -> F$ intervals to `22 ppm`.

      *Plan for Attempt 017 and 018.* Apply energy-dependent $G_m (E_v)$ dressing and exact $omega_"eff" = alpha_d slash (2 beta_1)$ resolvents in $S_(34)$, which already cut #super[133]Cs $4 F$ by 30% locally, and tighten GW-BSE core-hole consistency on #super[39]K $3 d$ and #super[133]Cs $5 d$ with zero empirical $F$ or $G$ parameters.
    ]
  ],
)

#v(3pt)
*Path to holdout adjudication.* Once both remaining gates pass on `dev`, we will execute a full 12-isotope local stress test covering all species, symmetric and asymmetric $C_3$, and the #super[174]Yb clock magic wavelength at `759.355 nm`, which already verifies to `0.5 ppm`, confirm wall-clock runtime stays under 150 s, and then spend the single sealed holdout evaluation.
