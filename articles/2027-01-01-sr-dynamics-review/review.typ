#let title = [What limits the lifetime of a trapped strontium clock state?]
#let review_date = [1 January 2027   ·   Evidence and simulation plan for fugu]
#let short_title = [Strontium clock dynamics     /     fugu research notes]
#let serif = "Libertinus Serif"
#let sans = (sys.inputs.at("heading-font", default: "Libertinus Serif"), serif)
#let ink = rgb("24282b")
#let muted = rgb("53616b")
#let accent = rgb("245b65")
#let tint = rgb("f2f6f6")
#let rule = rgb("cbd4d7")

#set document(title: title)
#set page(
  paper: "a4", margin: (x: 18mm, y: 18mm),
  footer: context {
    set text(font: sans, size: 8pt, fill: muted)
    grid(columns: (1fr, auto), gutter: 12pt, short_title, counter(page).display())
  },
)
#set text(font: serif, size: 10pt, fill: ink)
#set par(justify: true, leading: 0.55em, spacing: 0.65em)
#set heading(numbering: "1.1")
#set list(indent: 1em, body-indent: 0.5em, spacing: 0.35em)
#show heading: set text(font: sans, weight: "bold")
#show heading.where(level: 1): set text(size: 13pt)
#show heading.where(level: 2): set text(size: 11pt)
#show heading.where(level: 1): set block(above: 1.3em, below: 0.55em)
#show heading.where(level: 2): set block(above: 1em, below: 0.45em)
#show link: set text(fill: accent)
#show figure.caption: set text(size: 9pt, fill: muted)
#set figure(gap: 6pt)

#let report_table(columns, headers, rows) = {
  assert(headers.len() == columns.len(), message: "report_table: "
    + str(headers.len()) + " headers but " + str(columns.len()) + " columns")
  for (i, row) in rows.enumerate() {
    assert(row.len() == columns.len(), message: "report_table: row " + str(i + 1)
      + " has " + str(row.len()) + " cells but the table has " + str(columns.len()) + " columns")
  }
  set text(size: 9pt)
  set par(justify: false, leading: 0.45em)
  table(
    columns: columns, align: left + top,
    inset: (x: 5pt, y: 5pt),
    stroke: (x, y) => (bottom: if y == 0 { 0.8pt + accent } else { 0.4pt + rule }),
    fill: (x, y) => if y == 0 { tint },
    table.header(repeat: true, ..headers.map(h => text(weight: "bold", h))),
    ..rows.flatten(),
  )
}

#let problem_table(
  rows,
  columns: (auto, 1.2fr, 1.6fr, 1fr, auto),
  headers: ([No.], [Problem], [Why it matters], [Who can act], [Urgency]),
) = report_table(columns, headers, rows)

// Title is not a numbered section or an outline entry.
#block(breakable: false, below: 10pt)[
  #text(font: sans, size: 18pt, weight: "bold", title)
  #v(5pt)
  #text(font: sans, size: 9pt, fill: muted)[#review_date]
]

#let note(title, body) = block(width: 100%, fill: tint, inset: 9pt, stroke: (left: 1.5pt + accent), breakable: false)[
  #text(weight: "bold", fill: accent, title)
  #v(2pt)
  #body
]
#let sub(textbody) = text(fill: accent, weight: "bold", textbody)
#let e = [³P₀]
#let g = [¹S₀]
#let er = [$E_"R"$]
#let ket(a) = $|#a chevron.r$
#let bra(a) = $chevron.l #a|$

= Overview

An atom missing from the excited clock state may have returned to the ground state, moved into a dark state or left the trap. An atom still in the excited state can lose its optical phase. A laboratory measurement can distinguish these outcomes by recording ground and excited populations, independent recapture and Ramsey fringes. This review uses the 698 nm #g–#e transition of neutral strontium in traps near 813 nm to design that experiment and a simulator for it @ludlow2015 @young2020.

The isotope determines which decay channels exist before laboratory noise enters. For ⁸⁷Sr an intrinsic lifetime of order 100 s is expected. For ⁸⁸Sr the same observation would call for a search for environmental channels. The first useful software goal is to predict what the detector counts when the trap depth or pulse sequence changes, with the atomic data and apparatus settings recorded separately @santra2004 @dolde2025.

= Key questions

== When does a single photon suffice?

At zero external field an isolated atom with zero nuclear spin cannot emit one photon on a $J=0 -> J=0$ transition. In ⁸⁷Sr, nuclear spin $I=9/2$ allows the hyperfine interaction to mix electronic $J=1$ components into the clock state. The weak electric dipole amplitude supports both excitation and spontaneous emission @dolde2025 @santra2004.

#report_table((1.05fr, 1.22fr, 1.86fr), ([System], [Reported time], [Quantity and conditions]), (
  ([⁸⁸Sr in isolation], [About 5,800 years], [Calculated electric–magnetic dipole two-photon lifetime. A single-photon model gives zero rate @santra2004.]),
  ([⁸⁷Sr in a lattice], [$167^(+79)_(-40)$ s], [Natural lifetime inferred from the difference between zero-depth intercepts for two isotopes @dolde2025.]),
  ([⁸⁷Sr in a shallow lattice], [174(28) s and 118(9) s], [Independent natural lifetime estimate and low-density atomic coherence time, respectively @kim2025.]),
  ([⁸⁸Sr in tweezers], [46(5) s and 96(8) s], [Excited-state survival and ground-state trap survival at the same depth of 14 recoil energies @young2020.]),
))

== Why can a magic trap still shorten survival?

At a magic wavelength the leading differential electric dipole light shift cancels. Inelastic scattering and recoil persist. Deeper confinement can reduce escape while increasing Raman scattering. A shallower trap can therefore shorten survival even when it reduces scattering @dorscher2018 @young2020.

#note([A worked ⁸⁸Sr budget at 15 recoil energies], [
  Young et al., supplementary Table S1, used an inferred trap loss of $1/92$ per second, Raman transfer to ³P₁ and ³P₂ of $15 times 0.000782$ per second, and thermal return via ³P₁ of $0.00223$ per second. The inverse sum gives *40.3 s*. Their interpolated observation was *43(4) s*. This calculation follows their approximation of neglecting the small thermal ³P₂ branch. The loss term came from that apparatus @young2020.
])

== Can a measurement identify the cause?

An excited-population trace alone usually fixes only the sum of rates out of that state. Recording the ground population constrains the return branch. A selective repump can reveal trapped dark states. Two optical pulses with a controlled phase then test coherence, including scattering cycles that return to the original population @ma2025 @young2020.

#sub[What the simulator must return.] Label clock and ground populations by $P_e$ and $P_g$, trapped spectators by $P_d$ and physical loss by $P_l$. Ideal recapture gives $P_g+P_e+P_d$. The normalized clock fraction $P_e/(P_e+P_g)$ can stay at one even while most atoms disappear. Compare it with the unnormalized signal.

For an isolated two-level system with only irreversible return at rate $Gamma$ and Markov pure dephasing $gamma_phi$, the excited population lifetime is $1/Gamma$ and the coherence decay rate is $Gamma/2+gamma_phi$. Additional loss, quasi-static frequency spread, echo and postselection each change what a fitted coherence time means @bishof2013 @ma2025.

#sub[Reading the numbers.] Parentheses indicate uncertainty in the last digits. Natural lifetime refers to spontaneous decay in isolation. Trapped survival includes the preparation, environment and choice of observed levels.

#pagebreak()
= Technical approaches
== Map the disturbance to a measurement

Start with the rows that affect the chosen observable. A static differential shift moves a line. A distribution of shifts broadens it, and fields near a resonance can transfer population. The last column suggests a control or a measurement to distinguish these possibilities. Check the first four rows early in a dark Sr hold.

#report_table((0.94fr, 2.05fr, 1.31fr), ([Source], [Physical effect and scope], [Discriminating check]), (
  ([Intrinsic decay and state mixing], [Spontaneous electric or magnetic multipoles, hyperfine admixture, two-photon decay and field-induced quenching change the radiative rate and branching fractions @santra2004 @lu2017.], [Change isotope and hold field. Detect growth in #g after clearing initial #g.]),
  ([Trap, probe and stray photons], [Raman scattering through ³P₁ feeds #g. Transfer to ³P₂ shelves atoms. Residual cooling, repump, imaging light, sidebands or amplifier background can pump or heat them @dorscher2018 @young2020.], [Scan effective depth and extinction independently. Read out with and without the ³P₂ repump.]),
  ([Thermal radiation], [Blackbody radiation (BBR) shifts levels and drives transitions. Electric dipole excitation to ³D₁ branches back to #e or to ³P₁,₂. Magnetic dipole excitation to ³P₁ also matters @dolde2025 @young2020.], [Record shield, window and oven temperatures and view factors. Compare a second thermal environment.]),
  ([Vacuum and collisions], [Residual gas can eject atoms, quench states or shift phase. Excited–excited and excited–ground collisions cause density-dependent losses. Elastic interactions shift lines @lisdat2009 @dolde2025.], [Run ground-only holds, compare single occupancy with multiple densities and vary excitation fraction.]),
  ([Trap motion and heating], [Pointing, lattice-phase vibration, depth noise, recoil and beam drift heat atoms. Tunnelling, transport and spilling alter recapture or site identity @savard1997 @young2020.], [Measure trap frequencies and sidebands. Check pointing noise near the trap frequency and intensity noise near twice it.]),
  ([Static and oscillating electric fields], [Electrode drift, patch charge, photocharging, line pickup and gradients cause Stark shifts. Near-resonant RF can mix nearby levels, especially in Rydberg manifolds @nicholson2015 @tauschinsky2010.], [Reverse each applied field about a bias. Map the parabola and spatial gradients. Scan suspected RF tones.]),
  ([Magnetic environment], [Bias drift, supply ripple, eddy currents and gradients affect Zeeman shifts. Transverse fluctuations can flip spins. In ⁸⁸Sr the same field enables the probe coupling @origlia2018 @lu2017.], [Reverse the spin projection in ⁸⁷Sr. Vary field magnitude, orientation and settling time separately.]),
  ([Imperfect light shifts], [Lattice wavelength, polarization, intensity and spatial mode vary. Vector and tensor terms where allowed, higher multipoles, hyperpolarizability and motional dependence survive simple magic tuning @ushijima2018 @nicholson2015.], [Scan wavelength and depth together. Resolve sites, spin projections and vibrational bands.]),
  ([Probe and electronics], [Laser frequency and phase fluctuations, path vibration, servo peaks, amplitude noise, chirp, switching transients, timing jitter, polarization impurity and crosstalk change rotation or phase @bishof2013 @tsai2025.], [Record phase and power at the atoms. Compare Rabi, Ramsey and echo with a calibrated modulation.]),
  ([Temperature and motion], [Velocity, wavefronts and misalignment cause Doppler phase. Finite motional occupation changes carrier couplings and sideband excitation. Thermal sampling changes actual intensity @eckel2022 @dolde2025.], [Reverse the beam. Measure sideband ratios, radial temperature and trap depth at each setting.]),
  ([Elastic scattering and neighbours], [Only distinguishable scattered light directly reveals the state. Common scattering can heat both states. Spectator spins, exchange and collective radiation change phase or decay @dorscher2018 @kim2025 @hutson2024.], [Change spacing, occupancy, polarization or probe angle. Compare single sites with arrays.]),
  ([Preparation and detection], [Incomplete transfer, residual #g, dark-state misclassification, imaging loss, background drift, finite counts and conditioning on recapture can mimic decay or improve apparent contrast @ma2025 @young2020.], [Calibrate readout on known inputs. Retain raw counts, no-atom outcomes and selection fractions.]),
))

#sub[Additional checks for other platforms.] In magnetic microtraps, thermal current noise in nearby metal can cause spin flips @jones2003. In Rydberg experiments, test trap photoionization, autoionization for accessible core excitations, field ionization, anti-trapping and delayed recapture. Trapping depends on both level and wavelength @wilson2022. Conducting boundaries or a cavity can suppress or enhance radiative modes @pultinevicius2026. BBR redistribution can seed resonant dipole interactions and correlated loss @festa2022. Scan atom spacing, sample size, trap illumination and enclosure geometry before adopting independent rates.

#pagebreak()
== Fit the dark hold before simulating pulses

Let $N_e$ and $N_g$ denote the numbers of trapped atoms in the two detected levels. Dolde et al. used these equations during the dark hold @dolde2025.
$ dot(N)_e = -(Gamma_(e g) + ell_e) N_e - b N_e^2, quad dot(N)_g = Gamma_(e g) N_e - ell_g N_g. $
Here $Gamma_(e g)$ transfers atoms to the ground state, $ell_e$ and $ell_g$ remove them from the respective observed pools, and $b$ describes excited-pair loss at fixed effective volume. Set $b=0$ for single occupancy. A tracked ³P₂ population needs its own equation and detection probability. Subtract its flux from the corresponding lumped loss when adding that equation.

#sub[What the experiment constrains.] The experiment used a clock pulse for ⁸⁷Sr and optical pumping for ⁸⁸Sr. With $N_g(0)=0$, the initial slope $dot(N)_g(0)/N_e(0)$ directly measures return if the gains are calibrated and the fast cascade has finished. The simultaneous slope $-dot(N)_e(0)/N_e(0)$ includes loss and $b N_e(0)$. Their difference at two densities helps distinguish the two. A ground-only control constrains $ell_g$ without using the excited decay curve @dolde2025.

#sub[Compare rates at the depth sampled by the atoms.] For the geometry in Dolde et al., use $U_"eff" = U_"ax" / (1 + k_"B" T_r / U_"ax")$ with radial atomic temperature $T_r$. With depth expressed in units of the recoil energy #er, their fitted ground-return slopes were $(4.6 plus.minus 0.2) times 10^(-4)$ and $(4.0 plus.minus 0.5) times 10^(-4)$ per second per recoil for ⁸⁷Sr and ⁸⁸Sr, respectively. The difference between the zero-depth intercepts was $(6.0 plus.minus 1.9) times 10^(-3)$ per second. This subtraction assumes common offsets and negligible field-induced decay in ⁸⁸Sr. A trap-dependent total Raman loss includes additional branches @dolde2025 @dorscher2018.

#sub[A conditional check on the public signals.] I used every isotope, recorded depth and readout index in the standard archive @doldeData. For each of the 28 curves I fitted $A exp(-ell_g t)$ to its ground-only control. For the excited preparation I initialized the ground signal $G$ at the first observation $t_0$ and integrated the measured excited signal $X$ by linear interpolation,
$ hat(G)(t) = G(t_0) e^(-ell_g (t-t_0)) + q integral_(t_0)^t e^(-ell_g (t-s)) X(s) dif s. $
I fitted one nonnegative $q$ per curve using only the interior ground observations. Both fits use inverse squared reported errors as weights. The last ground measurement was withheld. The final excited measurement contributes to the integral, so this tests the ground equation conditional on $X$. Unknown relative gains enter $q$.

#figure(image("balance.svg", width: 100%), caption: [
  Signed error relative to the magnitude of the last observed ground signal. Circles and triangles preserve the archive’s two indices. The horizontal coordinate is the JSON depth before any thermal correction. Derived from Dolde, Ganapathy, Kolkowitz and Zheng, CC BY 4.0 @doldeData.
])

#note([A test of the measurement model], [
  Median absolute relative error was *6.48% for ⁸⁷Sr* and *21.60% for ⁸⁸Sr*. Small final signals magnify relative errors at the shallowest ⁸⁸Sr setting. Both indices also overshoot at 53.5 recoil energies. Check the readout gains, the first-sample offset, sparse interpolation and state-dependent ground survival before assigning a mechanism. Temperature affects the subsequent depth comparison. This diagnostic does not estimate the natural lifetime or propagate input covariances.
])

#sub[What to test next.] Fit the ground and excited time series together, allowing for uncertainty in both. Reserve an entire experimental setting with neither channel supplied, including the last excited observation. A recurring bias in that test would be much stronger evidence for a missing process than a single large fractional error.

#pagebreak()
== Propagate a driven atom for each field history

Keep a single reduced model across isotopes. Its inputs are matrix elements or validated response coefficients, transition energies, nuclear spin, branching fractions, the apparatus waveforms and the detection map. Distinguish calculated values, literature measurements, independently calibrated controls and fitted nuisance parameters. Flag unavailable channels and state which predictions they limit.

#sub[Select the levels.] Start with a resolved pair $g,e$, a trapped dark level $d$ representing ³P₂ when distinguishable, and an absorbing lost state $l$. For ⁸⁷Sr select a prepared pair of $F=9/2$ sublevels and include other $m_F$ states when RF, polarization errors or scattered atoms populate them appreciably. In particular, population in other ground sublevels may count as ground fluorescence without taking part in a second pulse @ma2025 @kim2025.

#sub[Set the phase convention.] Let $f_"R"=Omega/(2 pi)$ and detuning $delta$ be in Hz, time in seconds, and the commanded phase $phi$ in radians. With $P_j=ket(j)bra(j)$, drive the clock block in a frame following the laser frequency,
$ H / h = -delta(t) P_e + frac(f_"R"(t), 2) ( e^(-i phi(t)) ket(e)bra(g) + "h.c." ), $
$ delta(t)= nu_"laser"(t) - nu_0 - Delta nu_"atom"(t) - frac(bold(k) dot bold(v)(t), 2 pi). $
The optical wave vector is $bold(k)$ and the velocity is $bold(v)$. Apply frequency noise through the detuning or through the integrated phase once. Preserve accumulated phase through dark gaps, phase jumps and pulse boundaries. Likewise, use either the Doppler term or the changing spatial laser phase.

#sub[Translate controls to couplings.] Use fields calibrated at the atom, including offsets, gradients and coil or electrode settling. For weak fields with a fixed quantization axis, expand the resonance shift as follows @nicholson2015 @origlia2018 @ushijima2018.
$ Delta nu_"atom" = a B_z + beta |bold(B)|^2 - (Delta alpha(0))/(2h) |bold(E)_"dc"|^2 + Delta nu_"trap" + Delta nu_"probe" + Delta nu_"BBR" + Delta nu_"coll". $
Here $nu_0$ is the field-free transition frequency, $a$ depends on the chosen sublevels, $beta$ is the differential quadratic Zeeman coefficient and $Delta alpha = alpha_e - alpha_g$ is in SI units. Evaluate the static electric response using the total slowly varying field including stray charge. Optical fields have their own intensity and frequency dependent Stark response. A resolved microwave or radio-frequency drive needs the off-diagonal electric or magnetic dipole matrix elements.

- For ⁸⁷Sr, use the hyperfine-induced line strength and the correct polarization projection. Reverse $m_F$ to distinguish linear Zeeman and vector shifts from even terms @nicholson2015.
- For ⁸⁸Sr, at weak field the complex drive amplitude scales as $(bold(B) dot bold(epsilon)) sqrt(I_"probe")$ for probe polarization $bold(epsilon)$. The induced radiative rate scales as $|bold(B)|^2$. Derive the two from the same mixed dipole when predicting absolute rates. Field reversal changes the drive phase. Permit different pulse and hold fields @origlia2018 @lu2017.
- For fast rotations, strong mixing or avoided crossings, propagate the full dipole and magnetic moment matrices in a fixed basis. Adding fitted Stark or Zeeman shifts for couplings already present would count them twice.

#sub[Account for dissipation.] For each classical history, evolve the density matrix $rho$ with nonnegative jump rates $r_(j i)$ using the Lindblad equation @lambert2026.
$ dot(rho) = -i [H/ℏ, rho] + sum_k (L_k rho L_k^dagger - 1/2 {L_k^dagger L_k, rho}), quad L_(j i)=sqrt(r_(j i)) ket(j)bra(i). $
Use separate jumps for $e -> g$, $e -> d$ and state-dependent escape. The operator $sqrt(2 gamma_phi) P_e$ gives pure coherence damping $gamma_phi$. An incoherent return to $e$ with a distinguishable photon record at rate $r$ has operator $sqrt(r) P_e$ and damps coherence at $r/2$. Common elastic scattering proportional to the identity has zero internal dissipator. It still deposits recoil @young2020 @dorscher2018.

#note([A reproducible ⁸⁸Sr Ramsey example with both fields], [
  In `field_ramsey.py`, two ideal resonant $pi/2$ pulses use a 1 mT field parallel to the probe polarization and a probe intensity of 100 mW/cm². With the weak-field coefficients in Origlia et al., the Rabi frequency is 1.98 Hz. Each pulse lasts 126.26 ms and the combined Zeeman and probe shift during the pulse is −25.6 Hz. Assume that the laser compensates this shift @origlia2018.

  During a 1 s hold the local oscillator follows the nominal dark shift of −23.8 Hz. Apply 100 V/m throughout the hold and raise the bias by 1 µT for the last half. The electric and magnetic contributions integrate to 0.03078 and 0.02381 cycles. The script passes the combined phase of *+0.3430 rad* to the second pulse. The excited fraction is *0.97088* with zero added analysis phase and *0.33184* with a $+pi/2$ analysis phase.

  This is a synthetic check of phase accumulation. The script integrates diagonal shifts outside the solver, assumes instantaneous field changes and omits dissipation. For all four field choices and both readout phases the probabilities agreed with the analytic fringe to within $6 times 10^(-11)$. A finite ramp that mixes levels requires explicit propagation.
])

#pagebreak()
== Resolve time scales and model what the camera sees

#sub[Fast processes.] Eliminate a short-lived intermediate only if the process is weak, incoherent and fast relative to the pulse and readout scales. For an excitation rate $R$ to that level, assign each effective jump $R$ times its cascade probability. Check against an explicit intermediate on a short interval. Keep coherently driven intermediates if elimination fails. Feeding an atom back to the same electronic term need not restore its spin or optical phase @young2020 @ma2025.

#sub[Thermal channels.] For isotropic equilibrium radiation at temperature $T$, upward and downward rates for whole unpolarized levels use the Einstein coefficient $A_(u l)$, degeneracies $g_j$ and occupation $n_"th"=1/(exp(h nu/(k_"B" T))-1)$. They are $(g_u/g_l) A_(u l) n_"th"$ and $A_(u l)(1+n_"th")$, respectively. For resolved sublevels sum allowed components directly. A nonuniform enclosure needs the angular and spectral irradiance incident on the atom @ludlow2015 @dolde2025.

In the published Appendix C, Dolde et al. compare the zero-depth intercept with a 300 K BBR estimate of $2.47(14) times 10^(-3)$ per second, including the magnetic channel. Use this as a check on the return budget. Do not add it to the older ³D₁ estimate or equate it to the total rate of scattering events. Their unconstrained ⁸⁸Sr intercept $-0.8(1.7) times 10^(-3)$ per second illustrates the uncertainty in this subtraction. Every physical jump rate must stay nonnegative @dolde2025 @kim2025.

#sub[Slow fluctuations.] Start with measured waveforms, then sample static offsets and motion from measured distributions. Draw shared laser and supply noise once per shot and local fields once per site. Preserve time correlations and relative delays when the same actuator changes power, phase and pointing. Apply the field response to each sample before averaging. For example, even at zero mean electric field the mean quadratic shift depends on field variance.

#sub[Finite bandwidth.] If only spectra are available, record the one-sided convention, sampling rate, measured bandwidth and low-frequency cutoff. Include coherent mains lines with the correct trigger phase. For jointly Gaussian inputs use the cross-spectral matrix. A spectrum alone cannot fix rare jumps, drifts or non-Gaussian tails. Replay time records for those. Avoid adding white dephasing for noise already simulated explicitly @bishof2013 @tsai2025.

#note([A phase-sensitive test with an analytic answer], [
  With instantaneous pulses, stationary zero-mean Gaussian detuning noise of one-sided spectrum $S_nu(f)$ in Hz²/Hz multiplies the ideal contrast by
  $ exp(-1/2 (2 pi)^2 integral_0^infinity S_nu(f) abs(integral_0^T y(t) e^(i 2 pi f t) dif t)^2 dif f). $
  The sensitivity $y$ is one during Ramsey free evolution and changes sign at a perfect echo pulse halfway through the hold. A constant random detuning of standard deviation $sigma_nu$ therefore gives $exp(-2 pi^2 sigma_nu^2 T^2)$ in Ramsey and cancels in echo. Finite pulses need the driven response. Bishof et al. tested the frequency dependence in ⁸⁷Sr @bishof2013.
])

#sub[Detection.] Propagate the prepared mixture through each history. Apply the calibrated probabilities $M_(a j)=P("outcome " a | j)$ to final populations, including a no-atom outcome. Include backgrounds and gains for fluorescence. Report unconditioned signals per loaded atom, total recapture, and the fraction in $e$ among detected clock states separately. Fit the fringe amplitude and phase by scanning the analysis pulse. Directly averaging fringe magnitudes can hide phase noise. Report every discarded fraction @ma2025.

#sub[Computation.] A four-state density matrix has 16 entries. Use adaptive propagation during pulses with steps aligned to events. During a diagonal dark hold use the rate propagator for populations and integrated phase and damping for coherence. Integrating an optical carrier over 100 seconds is unnecessary. Benchmark constant generators against a matrix exponential and a few cases against QuTiP. Quantum trajectories are useful for individual photon records. Classical field histories are needed even when using a density matrix @lambert2026.

#sub[Which solver earns its cost?] Use rate equations for dark holds with negligible coherent drive. The density matrix is the first choice for driven clock states. For thermal motion, first average over measured positions and velocities. Upgrade to sampled classical trajectories and stochastic recoil when heating changes recapture during a sequence. PyLCP offers a useful comparison for optical forces. Add quantized vibrational levels if resolved sidebands, tunnelling or state-dependent motional superpositions matter @eckel2022 @young2020.

#sub[Convergence checks.] Test nonnegative populations, Hermiticity, positivity of the density matrix and unit trace including lost population. Check the zero-drive limit, the zero-temperature limit and detailed balance in an isolated thermal pair. Halve the integration step bound, widen the retained levels and double the sampled histories independently. Report numerical, sampling and input uncertainties separately.

#sub[Minimum set of measurements.] Interleave a ground hold and an excited hold at each of three depths, with time points near preparation, during ground-state growth and through the late tail. Repeat at two densities where multiple occupancy is possible. Record both repump settings, radial temperature and the bias field throughout. Then repeat at the central depth with coherent interrogation. Alternate the two analysis quadratures and include a no-atom reference.

#pagebreak()
== What fugu can do now

The existing Rust module `crates/fugu/src/pulse.rs` accepts shaped drives, detunings, phases, chirps, jumps, leakage and dephasing for one or two atoms. Use its `PulseProblem` with `fugu pulse --pulse-json`. Time is in µs, ordinary frequencies in MHz, phase in radians and rates in inverse µs. Convert Hz and inverse seconds by multiplying by $10^(-6)$. A decay rate gets no extra $2 pi$.

The isotope shortcut rejects a bare $J=0 -> 0$ intensity conversion. Supply a calibrated Rabi frequency. In `simulate_divalent_pulse`, `--gamma-decay` sends the entire override to leakage. Use explicit jumps to record ground return. The present schedule accepts fixed level offsets and rates. General field and rate histories need an extension. The divalent lifetime code in `divalent/fields_pair.rs` can include hyperfine quenching under the DCB feature when the requisite inputs exist. Treat a missing modeled decay channel as unavailable. Static field calculations alone do not provide the time-dependent clock response.

#note([Numerical controls run with fugu 0.6.0], [
  In `check_pulse.py`, a synthetic rate of 0.01 per second for 100 s left 0.367879 in #e for both a jump and a leakage channel. Only the jump fed 0.632121 into #g. Two finite Ramsey pulses separated by 1 s gave the expected fringe at 0 and 0.5 Hz. Pure dephasing preserved dark populations. All 14 comparisons passed an absolute tolerance of $2 times 10^(-8)$. These are tests of propagation and channel semantics.
])

= Open problems

#problem_table((
  ([1], [Separate shelving and escape], [A dark atom and an absent atom can produce the same signal @young2020 @ma2025.], [Lab team], [Critical]),
  ([2], [Calibrate both isotopes], [Radial temperature, effective depth and preparation differ. The ⁸⁸Sr density comparison is especially sensitive @dolde2025.], [Lab and analysis teams], [Critical]),
  ([3], [Preserve phases across field changes], [A field can enable, shift and quench the same line. Independent scalar noise terms miss these correlations @origlia2018 @lu2017.], [Solver team], [High]),
  ([4], [Test independent atoms], [Residual density and geometry dependence can signal pair loss, spectator spins or collective emission @kim2025 @hutson2024.], [Lab and theory teams], [High]),
  ([5], [Extend beyond clock states], [Rydberg applications require additional branches, motion and correlated dipole dynamics @tsai2025 @festa2022.], [Theory team], [Later]),
))

== Proposed first milestone

#sub[Deliverable.] One reproducible run for a specified isotope, spin pair, trap, preparation, pulse sequence and field record. Output time series for each state, loss, recapture, Ramsey amplitude and phase, predicted detector signals and integrated probability flow by channel. Save the assumptions, units, inputs, random seeds and numerical tolerances with the results. A fitted trap loss is apparatus-specific.

+ *Reconstruct populations.* Use both densities and ground controls. Fit standard readout jointly with calibration uncertainties. Reserve one whole depth and the separate repeated-readout protocol. Reset the detected ground population after each destructive read and preserve the excited population to the calibrated accuracy @dolde2025 @doldeData.
+ *Connect pulses and fields.* In the existing Hamiltonian and dissipator, evaluate synchronized field and laser controls at each integration stage. Split at discontinuities. Precompute matrix elements. Calibrate on Rabi scans, then predict withheld Ramsey and echo sequences under a known perturbation without refitting @bishof2013.
+ *Decide whether to extend.* Require stable predictions under time-step refinement, basis enlargement and increased sampling. Inspect held-out residuals against combined uncertainty and by depth, density and delay. If parameters remain inseparable, report a combined rate and the extra control needed. Add motion or interacting atoms only when a specific residual or measurement requires them @eckel2022 @kim2025.

#note([Proposed acceptance criterion], [
  Before collecting the validation data, fix the depth, injected field waveform and echo timing to withhold. For the ground return, survival and fringe quadratures, require that the numerical error be below one tenth of the experimental standard error. Compare joint residuals with the preregistered 95% predictive region including calibration covariance. Retain the original result when testing a revised model on fresh data.
])

#pagebreak()
// IEEE converts numeric pages to integers. Preserve leading zeros on article IDs.
#let bib = read("references.bib").replace(
  regex("number = \\{([0-9]+)\\},\\s+pages = \\{(0[0-9]{5})\\},"),
  m => "number = {" + m.captures.at(0) + ", Art. " + m.captures.at(1) + "},",
)
#bibliography(bytes(bib), title: "References", style: "ieee")
