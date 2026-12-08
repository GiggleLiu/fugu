//! Pole-resolved linear response of an S1/2 ground state between its D lines.
//! Line positions and the two directed response vertices can be inspected
//! separately. Spectroscopic positions change only the principal denominators.

use super::{CoreResponse, Derivatives, EaState, Property};
use crate::angular::wigner3j;
use crate::constants::omega_au_to_wavelength_nm;
use crate::dcb::tuneout_budget::ExcitedHyperfine;

/// Wigner–Eckart factor of a rank-one, q=0 operator at M=+1/2.
/// Divide a directed axial matrix element by this factor to obtain the
/// corresponding reduced matrix element, in the same radial phase convention.
pub fn axial_rank_one_coefficient(j_bra: f64, j_ket: f64) -> f64 {
    (-1.0_f64).powi((j_bra - 0.5).round() as i32) * wigner3j(j_bra, 1., j_ket, -0.5, 0., 0.5)
}

/// The two fixed-cluster, Wigner–Eckart reduced E1 transition moments.
/// Their individual signs depend on the phases chosen for the two EA states.
#[derive(Clone, Copy, Debug)]
pub struct E1Transition {
    pub bra_from_ket: f64,
    pub ket_from_bra: f64,
}

impl E1Transition {
    /// Biorthogonal magnitude in e a₀, invariant under rescaling either right root.
    pub fn magnitude(self) -> f64 {
        (self.bra_from_ket * self.ket_from_bra).abs().sqrt()
    }

    /// Reduce q=0, M=1/2 EA moments in both directions.
    pub fn from_states(
        bra: &EaState,
        j_bra: f64,
        ket: &EaState,
        j_ket: f64,
        dipole: &impl Property,
    ) -> Result<Self, String> {
        super::response::require_space(bra.space_id, ket.space_id)?;
        super::response::require_space(bra.space_id, dipole.space_id())?;
        for j in [j_bra, j_ket] {
            if !j.is_finite() || j < 0.5 || j.fract() != 0.5 {
                return Err("the axial EA projection requires half-integer angular momenta".into());
            }
        }
        let up = axial_rank_one_coefficient(j_bra, j_ket);
        let down = axial_rank_one_coefficient(j_ket, j_bra);
        if up == 0.0 || down == 0.0 {
            return Err("angular momenta cannot be connected by this E1 component".into());
        }
        Ok(Self {
            bra_from_ket: bra.moment(ket, dipole) / up,
            ket_from_bra: ket.moment(bra, dipole) / down,
        })
    }
}

/// Pair of absorption and stimulated-emission poles with equal residue.
#[derive(Clone, Copy, Debug)]
pub struct CcE1Pole {
    /// Positive excitation energy in Hartree.
    pub gap: f64,
    /// Product of the two directed, on-shell q=0 vertices in (e a₀)².
    pub residue: f64,
}

impl CcE1Pole {
    /// Contribution to the polarizability in a₀³, away from resonance.
    pub fn alpha(self, omega: f64) -> f64 {
        self.residue * ((self.gap - omega).recip() + (self.gap + omega).recip())
    }
}

/// Electronic S1/2 → P1/2,P3/2 poles of the original CC response and the
/// positions used to evaluate it. Hyperfine components share the electronic
/// residue according to scalar line strengths.
#[derive(Clone, Debug)]
pub struct PrincipalE1Doublet {
    electronic: [CcE1Pole; 2],
    components: [Vec<CcE1Pole>; 2],
}

#[derive(Clone, Copy, Debug)]
pub struct CcTuneOut {
    pub wavelength_nm: f64,
    pub alpha_residual_au: f64,
    /// Calls to the full dynamic response, excluding the supplied static value.
    pub full_response_calls: usize,
}

impl PrincipalE1Doublet {
    /// Construct the poles of the supplied response, at positive excitation energies.
    pub fn new(electronic: [CcE1Pole; 2]) -> Result<Self, String> {
        if electronic
            .iter()
            .any(|p| !p.gap.is_finite() || p.gap <= 0. || !p.residue.is_finite() || p.residue <= 0.)
        {
            return Err("principal poles require positive finite gaps and residues".into());
        }
        Ok(Self { electronic, components: electronic.map(|p| vec![p]) })
    }

    /// Compute both on-shell response vertices in each direction on the
    /// supplied stationary states. The order is P1/2 followed by P3/2.
    pub fn from_states(
        backend: &impl Derivatives,
        response: &CoreResponse,
        ground: &EaState,
        excited: [&EaState; 2],
        dipole: &impl Property,
    ) -> Result<Self, String> {
        let line = |state: &EaState| -> Result<CcE1Pole, String> {
            let up = response.transition(backend, state, ground, dipole)?;
            let down = response.transition(backend, ground, state, dipole)?;
            Ok(CcE1Pole { gap: state.energy - ground.energy, residue: up * down })
        };
        Self::new([line(excited[0])?, line(excited[1])?])
    }

    /// Unshifted on-shell poles in increasing angular momentum order.
    pub fn electronic(&self) -> [CcE1Pole; 2] {
        self.electronic
    }

    /// Resolved components, grouped by electronic D line.
    pub fn components(&self) -> &[Vec<CcE1Pole>; 2] {
        &self.components
    }

    /// Squared reduced D1 and D2 matrix elements, derived from the q=0 residues.
    /// At M=1/2 the two (J' 1 1/2; -M 0 M) factors have squared magnitude 1/6.
    pub fn reduced_line_strengths(&self) -> [f64; 2] {
        self.electronic.map(|p| 6. * p.residue)
    }

    /// Use new fine-structure centroid positions in Hartree. A ground-state
    /// shift reduces each gap. If present, the excited hyperfine constants
    /// resolve each electronic pole into allowed F → F' components.
    pub fn with_positions(
        &self,
        gaps: [f64; 2],
        ground_shift: f64,
        hfs: Option<ExcitedHyperfine>,
    ) -> Result<Self, String> {
        if let Some(h) = hfs {
            let i2 = 2. * h.nuclear_spin;
            if !(i2.is_finite()
                && i2 >= 0.
                && i2 == i2.round()
                && ((h.ground_f == (h.nuclear_spin - 0.5).abs())
                    || h.ground_f == h.nuclear_spin + 0.5))
            {
                return Err("invalid nuclear spin or ground F for an S1/2 level".into());
            }
        }
        let components = [0, 1].map(|i| {
            let mut lines = Vec::new();
            let mut add = |weight, shift| {
                lines.push(CcE1Pole {
                    gap: gaps[i] + shift - ground_shift,
                    residue: self.electronic[i].residue * weight,
                })
            };
            match hfs {
                Some(h) => h.components(0.5 + i as f64, add),
                None => add(1., 0.),
            }
            lines
        });
        for (lines, electronic) in components.iter().zip(self.electronic) {
            if lines.is_empty()
                || lines.iter().any(|p| {
                    !p.gap.is_finite() || p.gap <= 0. || !p.residue.is_finite() || p.residue <= 0.
                })
                || (lines.iter().map(|p| p.residue).sum::<f64>() / electronic.residue - 1.).abs()
                    > 1e-12
            {
                return Err("invalid resolved principal pole positions or weights".into());
            }
        }
        Ok(Self { electronic: self.electronic, components })
    }

    /// Subtract the two electronic terms at a frequency away from the original poles.
    /// Evaluating the regular continuation exactly at a removed pole requires deflation.
    /// Evaluate away from the electronic poles themselves, where subtracting
    /// the divergent full response and pole terms cannot give their finite limit.
    pub fn background(&self, full_alpha: f64, omega: f64) -> f64 {
        full_alpha - self.electronic.iter().map(|p| p.alpha(omega)).sum::<f64>()
    }

    /// Replace only the two principal denominators in a full response value.
    /// The supplied value and this evaluation must use the same frequency.
    /// The input must be finite and off the original electronic poles.
    pub fn replace_principal(&self, full_alpha: f64, omega: f64) -> f64 {
        self.background(full_alpha, omega)
            + self.components.iter().flatten().map(|p| p.alpha(omega)).sum::<f64>()
    }

    /// Find the inter-doublet zero. The starting predictor uses the static
    /// background. The stopping test always uses the full dynamic response at
    /// the returned wavelength, including the higher poles and core response.
    pub fn tune_out(
        &self,
        alpha0: f64,
        alpha: impl Fn(f64) -> Result<f64, String>,
    ) -> Result<CcTuneOut, String> {
        if !alpha0.is_finite() {
            return Err("nonfinite static polarizability".into());
        }
        let mut lo = self.components[0].iter().map(|p| p.gap).fold(f64::NEG_INFINITY, f64::max);
        let mut hi = self.components[1].iter().map(|p| p.gap).fold(f64::INFINITY, f64::min);
        if !(lo > 0. && hi > lo) {
            return Err(format!("unordered principal poles {lo:.9}, {hi:.9} Ha"));
        }
        let principal = |w| self.components.iter().flatten().map(|p| p.alpha(w)).sum::<f64>();
        let mut background = self.background(alpha0, 0.);
        for step in 1..=50 {
            let (mut a, mut b) = (lo, hi);
            // Simple poles of positive strength give opposite boundary signs.
            // Once full evaluations narrow the bracket, a badly varying
            // remainder may put the predictor outside it. Bisect in that case.
            let mid = (lo + hi) * 0.5;
            let mut w = mid;
            if step <= 8 {
                for _ in 0..54 {
                    let trial = (a + b) * 0.5;
                    if trial == a || trial == b {
                        break;
                    }
                    if background + principal(trial) < 0. {
                        a = trial;
                    } else {
                        b = trial;
                    }
                }
                let predicted = (a + b) * 0.5;
                if lo < predicted && predicted < hi {
                    w = predicted;
                }
            }
            background = self.background(alpha(w)?, w);
            let residual = background + principal(w);
            if !residual.is_finite() {
                return Err("nonfinite dynamic polarizability".into());
            }
            if residual.abs() < 1e-7 {
                return Ok(CcTuneOut {
                    wavelength_nm: omega_au_to_wavelength_nm(w),
                    alpha_residual_au: residual,
                    full_response_calls: step,
                });
            }
            if residual < 0. {
                lo = w;
            } else {
                hi = w;
            }
        }
        Err("full CC response zero failed residual check".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constants::wavelength_nm_to_omega_au;

    #[test]
    fn principal_replacement_preserves_the_dynamic_background() {
        let e = [CcE1Pole { gap: 0.06, residue: 2. }, CcE1Pole { gap: 0.065, residue: 4. }];
        let tail = CcE1Pole { gap: 0.12, residue: 0.45 };
        let full = |w| Ok(e.iter().map(|p| p.alpha(w)).sum::<f64>() + tail.alpha(w));
        let shifted =
            PrincipalE1Doublet::new(e).unwrap().with_positions([0.057, 0.0602], 0., None).unwrap();
        let original_alpha0 = full(0.).unwrap();
        let target = [CcE1Pole { gap: 0.057, ..e[0] }, CcE1Pole { gap: 0.0602, ..e[1] }];
        let exact = |w| target.iter().map(|p| p.alpha(w)).sum::<f64>() + tail.alpha(w);
        assert!((shifted.replace_principal(original_alpha0, 0.) - exact(0.)).abs() < 1e-12);
        let result = shifted.tune_out(original_alpha0, full).unwrap();
        let w = wavelength_nm_to_omega_au(result.wavelength_nm);
        assert!(w > target[0].gap && w < target[1].gap);
        assert!(exact(w).abs() < 1e-7);
        assert!(result.full_response_calls <= 5);
    }
}
