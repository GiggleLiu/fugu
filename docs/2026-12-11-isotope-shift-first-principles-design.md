# Isotope shifts from first principles: design

Date: 2026-12-11. Status: draft for approval.

## Intent

fugu should predict isotope shifts of any level it can compute, including species and levels with no measured shifts (for example Rydberg lines of 84/86/87Sr, or Ca, which has no rows today). The current weighted King fit (`isotope_fit.rs`) only interpolates measured data and stays as a check against experiment, not as the source of the constants.

An isotope shift between isotopes A and A' of a transition is

    δν = (K_NMS + K_SMS) · (M' − M)/(M M') + F · δ⟨r²⟩ (+ small higher-order terms)

fugu will compute K_NMS, K_SMS and F per level (a transition takes the difference of its two levels) and take δ⟨r²⟩ from the nuclear data catalog, which already holds the AM2013 radii and their uncertainties.

## Goals

- K_NMS, K_SMS and F for every level an existing energy method serves, by one general mechanism, with no per-species code.
- Uncertainty from the method (basis and derivative step), reported like other fugu values.
- `fugu transition` reports the predicted shift for any isotope pair with both radii in the catalog, labelled with its method.
- Database scoring of the computed shifts against the existing 218 isotope-shift rows.

## Non-goals

- Second-order field shift, nuclear deformation and polarisation, and QED corrections to F. The Yb King-plot nonlinearity is therefore out of reach. Report it as a known limitation, not a fit parameter.
- Removing the King fit. It stays as an independent check.

## Approach: finite field (chosen)

Every quantity is a derivative of an energy that fugu already computes, so the same wrapper serves every energy method.

- **F.** Solve the level energies with the nuclear rms radius displaced by ±δr (Fermi model, fixed diffuseness, same radial grid). F = ΔE / Δ⟨r²⟩. The deleted `isotope-shifts` branch has a working version of this for the divalent CI, saved as a patch. It becomes the general wrapper.
- **K_SMS.** Add λ Σ_{i<j} p_i·p_j to the electron–electron interaction and take dE/dλ by central difference at ±λ. Berengut, Dzuba and Flambaum, PRA 68, 022502 (2003), introduced this. The operator is separable: ⟨ab|p₁·p₂|cd⟩ is a rank-1 angular factor times p_ac p_bd. It enters in two places:
  1. the Dirac–Fock exchange (core relaxation), as an extra exchange-type term;
  2. the factorised integral space (`CoulombSpace`, low-rank factors per multipole k), as one extra signed separable term at k = 1, so CCSD, EOM and CI see it without changes to their equations.
  The first version uses the nonrelativistic form on the large components. The relativistic recoil operator (Shabaev) is a later refinement, noted as a limitation for heavy atoms.
- **K_NMS.** Exact: K_NMS = ν · mₑ (frequency units, mass in u). No calculation.
- **Rydberg levels.** As n grows, K and F of a Rydberg level approach those of the ion core ground state (the Rydberg electron's density at the nucleus and its correlation with the core vanish as n⁻³). Rydberg K and F come from the ion's computed constants plus an n⁻³ correction from the quantum-defect scaling. This is a rule, not a fit.

Energy methods served, by species type:
- one valence electron: EA-EOM-CCSD (`dcb::cc` driver);
- two valence electrons, low n: CI+MBPT (`divalent_e1` low-n solver);
- closed shell ground states: CCSD (`dcb::cc`);
- Rydberg: the ion-core rule above.

## Alternative considered: expectation values

⟨p₁·p₂⟩ and ⟨δ(r)⟩ directly from the wavefunction. One calculation per level, cheaper. Rejected as the main path, because it misses core relaxation and the response of correlation, which is 30 % or more of K_SMS for alkali-like and alkaline-earth atoms (Berengut 2003, Table III). It can serve as a cross-check.

## Correctness tests (few, small, under 5 s each)

1. Hydrogen-like F: for ns states of a one-electron ion, F → (2/3) Z⁴ / n³ (atomic units, nonrelativistic limit), checked at small Z where relativistic corrections are small.
2. One-electron atom: K_SMS = 0 exactly (no electron pairs).
3. Helium ground state: two electrons, so CCSD equals full CI, and dE/dλ must equal ⟨p₁·p₂⟩. The basis-limit value is 0.159069 a.u. (Pekeris; Drake). A compact basis gives a known lower value, checked with a tolerance set by the basis.
4. The finite-difference step: the central difference at δ and δ/2 agrees to O(δ²).
5. Rydberg rule: for large n, the computed level constants approach the ion's.

Comparison with measured shifts runs in `make validate` and the database scoring, not in CI.

## Steps

1. A general finite-field wrapper over a level-energy function, and F for all four methods. Tests 1 and 4.
2. The SMS operator in the Dirac–Fock exchange and the factorised integral space. Tests 2 and 3.
3. The Rydberg rule. Test 5.
4. `fugu transition` output, database mappings for the isotope-shift rows, one scoring run.

## Left to the builder

Step sizes δr and λ (chosen by the O(δ²) check), the exact output field names, and the cache key.
