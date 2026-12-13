//! Bound-state energy corrections for light one-electron atoms.
//! CODATA 2022, Sec. III A, https://doi.org/10.1063/5.0279860.
//! No measured line frequency or fitted quantum defect enters this model.
use super::*;
use std::f64::consts::{LN_2, PI};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HydrogenSpectrum {
    PointDirac,
    BoundQed,
}

impl HydrogenSpectrum {
    pub fn limits(self) -> &'static str {
        match self {
            Self::PointDirac => POINT_DIRAC_LIMITS,
            Self::BoundQed => "Leading recoil and one-loop QED through α(Zα)⁵ for a point nucleus. Higher orders, spin-dependent recoil and nuclear size are omitted. Matrix elements are unchanged. Model uncertainty is unquantified.",
        }
    }

    pub(crate) fn methods(self) -> Vec<Method> {
        match self {
            Self::PointDirac => vec![Method::HydrogenAnalytic],
            Self::BoundQed => vec![Method::HydrogenAnalytic, Method::BoundStateQed],
        }
    }

    /// Electronic binding, with the sign opposite to the level energy.
    pub fn binding_cm(self, data: &AtomData, state: &StateSpec) -> Result<f64> {
        let binding = point_dirac_binding_cm(data, state)?;
        if self == Self::PointDirac {
            return Ok(binding);
        }
        let corrected = binding - HA_TO_CM * shift_au(data, state, binding)?;
        if !corrected.is_finite() || corrected <= 0.0 {
            bail!("invalid corrected binding energy");
        }
        Ok(corrected)
    }

    /// Electronic level with optional hyperfine shift.
    pub fn level(
        self,
        data: &AtomData,
        state: &StateSpec,
        cache_dir: Option<&Path>,
    ) -> Result<AlkaliLevel> {
        let mut fine = state.clone();
        fine.f = None;
        let binding = self.binding_cm(data, &fine)?;
        let nu = data.z_net_f() * (data.r_mu_cm.value / binding).sqrt();
        let mut level = AlkaliLevel {
            methods: self.methods(),
            species: data.species.clone(),
            n: state.n,
            l: state.l,
            j: state.j,
            energy_au: -binding / HA_TO_CM,
            binding_energy_cm: binding,
            binding_energy_ghz: binding * CM_TO_GHZ,
            nu,
            quantum_defect: state.n as f64 - nu,
            method: match self {
                Self::PointDirac => "point_dirac_reduced_mass",
                Self::BoundQed => "point_dirac_bound_qed",
            }
            .into(),
            hyperfine: None,
        };
        apply_hyperfine_shift(data, cache_dir, state, &mut level)?;
        Ok(level)
    }
}

// CODATA Table V. Missing theoretical Bethe logarithms are not zero.
fn bethe_log(n: usize, l: usize) -> Result<f64> {
    Ok(match (n, l) {
        (1, 0) => 2.984_128_556,
        (2, 0) => 2.811_769_893,
        (3, 0) => 2.767_663_612,
        (4, 0) => 2.749_811_840,
        (6, 0) => 2.735_664_207,
        (8, 0) => 2.730_267_261,
        (2, 1) => -0.030_016_709,
        (4, 1) => -0.041_954_895,
        (4, 2) => -0.006_740_939,
        (6, 2) => -0.008_147_204,
        (8, 2) => -0.008_785_043,
        (12, 2) => -0.009_342_954,
        _ => bail!("no tabulated Bethe logarithm for n={n}, l={l}"),
    })
}

fn shift_au(data: &AtomData, state: &StateSpec, binding_cm: f64) -> Result<f64> {
    let n = state.n as f64;
    let l = state.l as f64;
    let za = data.z_net_f() * ALPHA_FS;
    let mu = data.hartree_mu_cm() / HA_TO_CM; // m_r/m_e
    if za >= 0.1 || !(0.5..1.0).contains(&mu) {
        bail!("bound QED requires a light one-electron atom (Zα < 0.1) with a finite nuclear mass");
    }
    let log_k = bethe_log(state.n, state.l)?;
    let log_za = -2.0 * za.ln();
    let kappa = kappa_for(state.l, state.j) as f64;
    let s = state.l == 0;

    // Eqs. 30–31, first kinematic correction after reduced mass. m_e/M = 1 - mu.
    let kinetic = -0.5 * (1.0 - mu) * (binding_cm / HA_TO_CM * ALPHA_FS).powi(2);

    // Eqs. 35–40, self-energy plus Uehling vacuum polarization.
    let a40 = -4.0 / 3.0 * log_k;
    let radiative = if s {
        4.0 / 3.0 * (log_za - mu.ln()) + a40 + 10.0 / 9.0 - 4.0 / 15.0
            + za * PI * (139.0 / 32.0 - 2.0 * LN_2 + 5.0 / 48.0)
    } else {
        a40 - 1.0 / (2.0 * mu * kappa * (2.0 * l + 1.0))
    };

    // Eqs. 32–33. eta = m_e/m_N. The mass logarithms use the same
    // reduced mass as the Dirac term, including for a different isotope.
    let eta = (1.0 - mu) / mu;
    let salpeter = -8.0 / 3.0 * log_k
        + if s {
            let harmonic: f64 = (1..=state.n).map(|i| 1.0 / i as f64).sum();
            let a_n = -2.0 * (2.0 / n).ln() - 2.0 + 1.0 / n - 2.0 * harmonic;
            let mass_log = -mu.ln() + eta.powi(2) * (1.0 - mu).ln();
            log_za / 3.0 - 1.0 / 9.0 - 7.0 / 3.0 * a_n - 2.0 * mass_log / (1.0 - eta.powi(2))
        } else {
            -7.0 / (3.0 * l * (l + 1.0) * (2.0 * l + 1.0))
        };
    let scale = za.powi(4) * (mu / n).powi(3) / (PI * ALPHA_FS.powi(2));
    Ok(kinetic + scale * (ALPHA_FS * radiative + za * eta * salpeter))
}
