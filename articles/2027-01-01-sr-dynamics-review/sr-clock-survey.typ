// Standalone A4 survey. Compile with typst compile sr-clock-survey.typ
#let title = [What limits the ³P₀ lifetime in strontium?]
#let ink = rgb("20282e")
#let accent = rgb("176362")
#let muted = rgb("49616c")
#let hair = rgb("bfd0d0")
#let tint = rgb("eff6f5")
#let serif = "Libertinus Serif"
#let sources = (
  ("santra2004", "Santra et al.", "Phys. Rev. A 69, 042510 (2004)", "10.1103/PhysRevA.69.042510"),
  ("dolde2025", "Dolde et al.", "Phys. Rev. A 112, 023121 (2025)", "10.1103/f6pt-flnt"),
  ("young2020", "Young et al.", "Nature 588, 408–413 (2020)", "10.1038/s41586-020-3009-y"),
  ("kim2025", "Kim et al.", "Phys. Rev. Lett. 135, 103601 (2025)", "10.1103/3wtv-sty2"),
  ("dorscher2018", "Dörscher et al.", "Phys. Rev. A 97, 063419 (2018)", "10.1103/PhysRevA.97.063419"),
  ("savard1997", "Savard et al.", "Phys. Rev. A 56, R1095–R1098 (1997)", "10.1103/PhysRevA.56.R1095"),
  ("nicholson2015", "Nicholson et al.", "Nat. Commun. 6, 6896 (2015)", "10.1038/ncomms7896"),
  ("origlia2018", "Origlia et al.", "Phys. Rev. A 98, 053443 (2018)", "10.1103/PhysRevA.98.053443"),
  ("bishof2013", "Bishof et al.", "Phys. Rev. Lett. 111, 093604 (2013)", "10.1103/PhysRevLett.111.093604"),
  ("ma2025", "Ma et al.", "PRX Quantum 6, 040340 (2025)", "10.1103/2rqf-r9gw"),
  ("doldeData", "Dolde et al.", "Zenodo (2025)", "10.5281/zenodo.16621155"),
  ("festa2022", "Festa et al.", "Phys. Rev. A 105, 013109 (2022)", "10.1103/PhysRevA.105.013109"),
)
#let cite(..keys) = {
  let numbers = keys.pos().map(k => sources.position(s => s.first() == k))
  text(size: 0.84em, fill: accent, box([
    \[#numbers.map(n => link("https://doi.org/" + sources.at(n).last(), str(n + 1))).join([, ])\]
  ]))
}
#set document(title: title, description: "A survey of laboratory noise, survival and coherent control in ⁸⁷Sr and ⁸⁸Sr magic traps.")
#set page(paper: "a4", margin: (x: 18mm, top: 17mm, bottom: 18mm),
  footer: context {
    set text(size: 8.5pt, fill: muted)
    line(length: 100%, stroke: 0.45pt + hair)
    v(3pt)
    grid(columns: (1fr, auto), [fugu  ·  Atomic physics survey], [#counter(page).display() / 2])
  })
#set text(font: serif, size: 10pt, fill: ink, lang: "en")
#set par(justify: true, leading: 0.64em, spacing: 0.84em)
#show heading: set text(weight: "bold", size: 13.2pt)
#show heading: set block(above: 14pt, below: 7pt)
#let page-title(topic, name) = block(below: 9pt)[
  #set text(fill: accent, weight: "bold", size: 8.5pt, tracking: 0.08em)
  #grid(columns: (1fr, auto), upper(topic), [1 JANUARY 2027])
  #v(3pt)
  #text(size: 21pt, tracking: 0pt, fill: ink, name)
]
#let label(name) = text(fill: accent, weight: "bold", name)
#let band(body) = block(width: 100%, breakable: false, inset: (x: 10pt, y: 8pt),
  stroke: (left: 1.6pt + accent), fill: tint, body)
#let report-table(columns, heads, rows) = {
  set text(size: 9.4pt)
  set par(justify: false, leading: 0.52em)
  table(columns: columns, align: left + top, inset: (x: 5pt, y: 6.4pt),
    stroke: (x,y) => (bottom: if y == 0 { 0.8pt + accent } else { 0.4pt + hair }),
    fill: (x,y) => if y == 0 { tint },
    table.header(repeat: true, ..heads.map(h => label(h))),
    ..rows.flatten())
}

#page-title([Evidence from magic-wavelength traps], title)

A 100-second lifetime means different things for the two strontium isotopes. In ⁸⁷Sr, hyperfine mixing weakly allows the 698 nm transition from ³P₀ to ¹S₀. Two lattice experiments inferred natural lifetimes of $167^(+79)_(-40)$ s and $174 plus.minus 28$ s. In ⁸⁸Sr, zero nuclear spin closes that single-photon channel at zero field. A two-photon calculation gives about *5,800 years* for an isolated atom. #cite("santra2004", "dolde2025", "kim2025")

In ⁸⁸Sr tweezers at a depth of 14 photon recoil energies, Young et al. measured *46 ± 5 s* of excited-state survival and *96 ± 8 s* of ground-state trap survival. A magic wavelength near 813 nm cancels the leading differential light shift. The light can still scatter, change the internal state and heat the atom. #cite("young2020", "dorscher2018")

= Where did the excited atoms go?

An atom can return to ¹S₀, enter a trapped state invisible to the detector, or escape. Each path lowers the measured ³P₀ population. An atom that remains in ³P₀ can also lose phase coherence. Measuring both populations, recapture and Ramsey contrast separates these effects. #cite("dolde2025", "young2020", "ma2025")

#report-table((0.93fr, 2.12fr, 1.44fr), ([Source], [Effect on the atom or signal], [Experimental check]), (
  ([Trap and stray light], [Raman scattering through ³P₁ feeds ¹S₀. Scattering to ³P₂ leaves a dark population. Residual probe and cooling light can pump either state. #cite("young2020", "dorscher2018")], [Scan depth and beam extinction separately. Repeat with the ³P₂ repump on and off.]),
  ([Thermal radiation], [Blackbody photons shift the resonance and drive transitions via ³D₁ or ³P₁. A cycle back to ³P₀ can erase phase. #cite("dolde2025", "young2020")], [Measure the temperatures and viewing angles of windows, shields and hot sources.]),
  ([Vacuum and density], [Background gas ejects atoms. Inelastic collisions remove pairs. Interactions with atoms in other spin states reduce contrast. #cite("dolde2025", "kim2025")], [Compare ground-only holds and two densities. Check singly occupied sites.]),
  ([Motion and heating], [Recoil, trap displacement and intensity noise heat atoms. Motion samples intensity gradients and adds Doppler phase. #cite("savard1997", "nicholson2015")], [Measure sidebands and pointing noise near the trap frequency, intensity noise near twice it.]),
  ([Electric fields], [Stray charge, electrode noise and gradients shift and broaden the resonance through the Stark effect. #cite("nicholson2015")], [Reverse each applied field about a bias and map the quadratic response.]),
  ([Magnetic fields], [Coil drift and gradients cause Zeeman shifts. In ⁸⁸Sr the bias field also enables excitation. #cite("nicholson2015", "origlia2018")], [Vary field strength and direction. Record transients during switching.]),
  ([Probe and timing], [Frequency and phase noise, vibration, pulse-area errors, polarization drift and switching transients alter the fringes. #cite("origlia2018", "bishof2013")], [Record power and phase. Compare Rabi oscillations, Ramsey fringes and spin echo.]),
  ([State readout], [Preparation errors, imperfect repumping and imaging loss bias the apparent lifetime. Selecting survivors can hide loss. #cite("young2020", "ma2025")], [Calibrate each readout channel. Keep absolute counts and empty-site outcomes.]),
))

= Why a deeper trap can shorten survival

// Reconstruct the approximation in Young et al., supplementary Table S1.
#let rates = (1 / 92, 15 * 0.000782, 0.00223)
#let total = rates.sum()
#let pct(i) = str(calc.round(100 * rates.at(i) / total, digits: 1)) + "%"
#let lifetime = calc.round(1 / total, digits: 1)
At 15 recoil energies, the ⁸⁸Sr model of Young et al. gives nearly equal contributions from trap loss and Raman scattering. Stronger confinement can suppress escape while increasing scattering. #cite("young2020")

#block(width: 100%, above: 6pt, below: 5pt)[
  #grid(columns: rates.map(r => r * 1fr), gutter: 1pt,
    ..(accent, rgb("548f8d"), rgb("a5c9c5")).map(c => rect(width: 100%, height: 8pt, fill: c)))
  #v(4pt)
  #set text(size: 9.2pt)
  #grid(columns: (1fr, 1fr, auto),
    [*#pct(0)*  Trap loss], [*#pct(1)*  Raman transfer], [*#pct(2)*  Thermal return])
]
The three rates are 1/92, 0.01173 and 0.00223 s⁻¹. The inverse of their sum gives *#lifetime s*, close to the interpolated measurement of *43 ± 4 s*. This estimate uses the experiment’s inferred trap loss and omits a small thermal branch to ³P₂. #cite("young2020")

#pagebreak()
#page-title([Simulation and validation], [From field histories to measured populations])

What should change in a hold or Ramsey experiment when the trap depth or fields change? The new `fugu lab` simulator uses the same equations for both isotopes, with transition coefficients and apparatus parameters supplied in an experiment file.

= 1. Measure return and loss during a dark hold

Let $N_e$ and $N_g$ count trapped atoms in ³P₀ and ¹S₀. With the clock probe off, Dolde et al. fitted the two populations using a transfer rate $Gamma_(e g)$, one-body losses $ell_e$ and $ell_g$, and a pair-loss coefficient $b$. #cite("dolde2025")
$ dot(N)_e = -(Gamma_(e g) + ell_e) N_e - b N_e^2, quad
  dot(N)_g = Gamma_(e g) N_e - ell_g N_g. $

After clearing the ground state, its initial growth rate divided by $N_e(0)$ gives $Gamma_(e g)$. The excited-state decay alone also includes escape and pair loss. A ground-only hold constrains $ell_g$. Repeat at two densities or set $b=0$ for single occupancy. Include ³P₂ explicitly when the repump resolves it, removing that branch from the lumped loss. #cite("dolde2025", "young2020")

= 2. Drive the atom with synchronized pulses and fields

For a resolved clock pair, write the rotating-frame Hamiltonian in Hz. The complex Rabi frequency $f_"R"$ carries the pulse envelope and phase, and $delta$ is the laser frequency minus the instantaneous atomic resonance including Doppler shifts. For weak, slowly varying fields the electric and magnetic shifts are
$ H/h = mat(0, f_"R"^ast / 2; f_"R"/2, -delta), quad
  Delta nu_(E,B) = -frac(Delta alpha(0), 2 h) |bold(E)|^2 + a B_z + beta |bold(B)|^2 . $
Here $Delta alpha(0)$ is the excited minus ground static polarizability, and $a$ and $beta$ are the linear and quadratic Zeeman coefficients for the selected states. Add trap, probe and thermal shifts. In ⁸⁸Sr the weak-field drive scales with the magnetic field projected onto the probe polarization times the square root of the probe intensity. The same field fluctuation therefore changes both coupling and detuning. #cite("nicholson2015", "origlia2018")

#label[Open-system dynamics.] Propagate a Lindblad density matrix for each measured or sampled field history. Track separate jumps to ground, trapped dark states and an absorbing lost state. Pure dephasing damps the optical coherence while leaving the dark-hold populations unchanged. Preserve correlations between laser phase, intensity and fields, and count each noise source once. Map populations to measured signals using calibrated detection probabilities. #cite("young2020", "bishof2013", "ma2025")

#label[Feasibility.] The simulator reuses the `fugu pulse` integrator for shaped pulses and varying rates. For constant one-body rates with the probe off, it propagates populations and phase analytically. Strong fields that mix nearby sublevels require a larger basis.

= 3. Test predictions on an unseen setting

We withheld each interior trap depth and interpolated rates from the two adjacent depths. For 20 pairs of public curves, we normalized both channels to the first excited reading and averaged absolute errors over subsequent times. Median errors for ground and excited signals were *1.80 and 2.84* percentage points in ⁸⁷Sr and *0.52 and 2.93* in ⁸⁸Sr. This tests curve shapes. Absolute gains and thermal corrections remain uncertain. #cite("doldeData")

#band[
  #label[First experiment.] Interleave ground and excited holds at three depths. Measure radial temperature, recapture and repump response. Fit two depths and predict both populations at the third. Then inject a known field step and predict Ramsey and echo contrast without refitting. Compare residuals with measurement and calibration uncertainties. #cite("dolde2025", "bishof2013")
]

For Rydberg arrays, add thermal redistribution and dipolar interactions when transferred atoms perturb their neighbours. A single independent loss rate misses this correlated process. #cite("festa2022")

#block(above: 7pt, inset: (top: 6pt), stroke: (top: 0.5pt + hair), width: 100%)[
  #label[Selected references and data]
  #v(4pt)
  #set text(size: 8.8pt)
  #set par(justify: false, leading: 0.32em)
  #let entry(i) = {
    let (_, author, record, doi) = sources.at(i)
    grid(columns: (19pt, 1fr), text(fill: accent, [\[#(i+1)\]]),
      link("https://doi.org/" + doi)[#author #record])
  }
  #grid(columns: (1fr, 1fr), column-gutter: 11pt, row-gutter: 3pt,
    ..range(6).map(i => (entry(i), entry(i+6))).flatten())
]
