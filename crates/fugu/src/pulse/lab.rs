//! Laboratory dynamics of a resolved clock pair, a trapped spectator and an absorbing loss state.
//!
//! The caller supplies effective weak-field coefficients and rates, never implicit isotope defaults.
//! Times are seconds, ordinary frequencies Hz, phases radians, rates per second. Populations are
//! unconditional fractions of the prepared ensemble. See `docs/lab.md` for the JSON contract.

use super::{PulseEnvelope, C64};
use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};

mod evolution;
mod noise;
pub use noise::{Noise, NoisePoint};

/// Differential response of the selected transition. Omitted terms are disabled.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Response {
    /// Excited minus ground DC polarizability in C m²/V.
    pub delta_alpha_si: f64,
    pub linear_zeeman_hz_per_t: f64,
    pub quadratic_zeeman_hz_per_t2: f64,
    pub probe_shift_hz_per_mw_cm2: f64,
    pub trap_shift_hz_per_er: f64,
    /// Ordinary and magnetically enabled amplitudes add coherently.
    pub rabi_hz_per_sqrt_mw_cm2: f64,
    pub magnetic_rabi_hz_per_t_sqrt_mw_cm2: f64,
    pub magnetic_return_s_inv_per_t2: f64,
    /// Rates per effective recoil depth for distinct Raman branches.
    pub return_s_inv_per_er: f64,
    pub shelving_s_inv_per_er: f64,
}

/// Baseline rates. Each transfer must appear in exactly one branch.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Rates {
    pub return_to_ground: f64,
    pub shelving: f64,
    pub ground_loss: f64,
    pub excited_loss: f64,
    pub dark_loss: f64,
    /// Damping rate of the clock coherence in addition to population changes.
    pub dephasing: f64,
    /// Optional mean-field pair loss, dP_e/dt = -two_body * P_e². Zero for one atom.
    pub two_body: f64,
}

impl Rates {
    fn validate(&self) -> Result<()> {
        ensure!(
            [
                self.return_to_ground,
                self.shelving,
                self.ground_loss,
                self.excited_loss,
                self.dark_loss,
                self.dephasing,
                self.two_body
            ]
            .iter()
            .all(|x| x.is_finite() && *x >= 0.0),
            "rates_s_inv must be finite and nonnegative"
        );
        Ok(())
    }
}

/// Controls at the atom. A segment can interpolate between two complete records.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Controls {
    pub electric_v_m: [f64; 3],
    pub magnetic_t: [f64; 3],
    /// Local oscillator minus the field-free resonance, including any programmed correction.
    pub detuning_hz: f64,
    /// Direct signed Rabi frequency, mutually exclusive with a probe-derived coupling.
    pub rabi_hz: f64,
    pub phase_rad: f64,
    pub probe_mw_cm2: f64,
    pub trap_depth_er: f64,
}

impl Controls {
    fn validate(&self) -> Result<()> {
        ensure!(
            self.electric_v_m.iter().chain(&self.magnetic_t).all(|x| x.is_finite())
                && [
                    self.detuning_hz,
                    self.rabi_hz,
                    self.phase_rad,
                    self.probe_mw_cm2,
                    self.trap_depth_er
                ]
                .iter()
                .all(|x| x.is_finite()),
            "non-finite field or pulse control"
        );
        ensure!(
            self.probe_mw_cm2 >= 0.0 && self.trap_depth_er >= 0.0,
            "probe_mw_cm2 and trap_depth_er must be nonnegative"
        );
        Ok(())
    }
}

fn one() -> usize {
    1
}

/// Contiguous pulse or hold. All output samples precede any destructive readout at that time.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Segment {
    pub duration_s: f64,
    #[serde(default = "one")]
    pub intervals: usize,
    #[serde(default)]
    pub controls: Controls,
    pub end_controls: Option<Controls>,
    #[serde(default)]
    pub envelope: PulseEnvelope,
    /// Replace the entire baseline for this segment, e.g. while a repump is on.
    pub rates_s_inv: Option<Rates>,
    /// Remove ground population at the end, leaving excited and dark atoms undisturbed.
    #[serde(default)]
    pub clear_ground: bool,
}

fn initial_ground() -> [f64; 4] {
    [1.0, 0.0, 0.0, 0.0]
}
fn z_axis() -> [f64; 3] {
    [0.0, 0.0, 1.0]
}

/// All state arrays use the order ground, excited, trapped dark, lost.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LabProblem {
    /// Descriptive label, e.g. isotope and selected spin projections.
    pub system: String,
    /// Source and assumptions for the supplied coefficients and rates.
    pub calibration: String,
    #[serde(default = "initial_ground")]
    pub initial: [f64; 4],
    #[serde(default)]
    pub response: Response,
    #[serde(default = "z_axis")]
    pub probe_polarization: [f64; 3],
    #[serde(default)]
    pub rates_s_inv: Rates,
    pub segments: Vec<Segment>,
    #[serde(default)]
    pub noise: Noise,
    /// Row i gives the conditional probabilities of recorded outcomes for true state i.
    /// If absent, report ideal detection.
    pub readout: Option<[[f64; 4]; 4]>,
}

/// Integrated probability currents per initially prepared atom. A recycled atom can return twice.
#[derive(Clone, Debug, Default, Serialize)]
pub struct Flows {
    pub return_to_ground: f64,
    pub shelving: f64,
    pub ground_loss: f64,
    pub excited_loss: f64,
    pub dark_loss: f64,
    pub two_body: f64,
    pub cleared_ground: f64,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct LabSample {
    pub time_s: f64,
    pub ground: f64,
    pub excited: f64,
    pub dark: f64,
    pub lost: f64,
    pub recapture: f64,
    /// Real and imaginary parts of ensemble-averaged rho_eg.
    pub coherence: [f64; 2],
    /// Twice |mean rho_eg|, the unconditioned ideal fringe contrast before analysis.
    pub ramsey_amplitude: f64,
    pub ramsey_phase_rad: Option<f64>,
    pub detected: [f64; 4],
    pub flows: Flows,
}

#[derive(Clone, Debug, Serialize)]
pub struct LabResult {
    pub system: String,
    pub calibration: String,
    /// Noise realizations do not quantify uncertainty in the input calibration.
    pub uncertainty_status: &'static str,
    pub histories: usize,
    pub seed: Option<u64>,
    pub samples: Vec<LabSample>,
}

fn probabilities(p: &[f64; 4]) -> bool {
    p.iter().all(|v| v.is_finite() && *v >= 0.0) && (p.iter().sum::<f64>() - 1.0).abs() <= 1e-12
}

impl LabProblem {
    fn validate(&self) -> Result<usize> {
        ensure!(
            !self.system.trim().is_empty() && !self.calibration.trim().is_empty(),
            "provide a system label and calibration source"
        );
        ensure!(
            probabilities(&self.initial),
            "initial probabilities must be nonnegative and sum to one"
        );
        if let Some(rows) = &self.readout {
            ensure!(
                rows.iter().all(probabilities),
                "each readout row must be nonnegative and sum to one"
            );
        }
        let r = &self.response;
        ensure!(
            [
                r.delta_alpha_si,
                r.linear_zeeman_hz_per_t,
                r.quadratic_zeeman_hz_per_t2,
                r.probe_shift_hz_per_mw_cm2,
                r.trap_shift_hz_per_er,
                r.rabi_hz_per_sqrt_mw_cm2,
                r.magnetic_rabi_hz_per_t_sqrt_mw_cm2
            ]
            .iter()
            .all(|v| v.is_finite()),
            "non-finite response"
        );
        ensure!(
            [r.return_s_inv_per_er, r.shelving_s_inv_per_er, r.magnetic_return_s_inv_per_t2]
                .iter()
                .all(|x| x.is_finite() && *x >= 0.0),
            "rate coefficients must be finite and nonnegative"
        );
        ensure!(
            (self.probe_polarization.iter().map(|x| x * x).sum::<f64>() - 1.0).abs() < 1e-10,
            "probe_polarization must be a real unit vector"
        );
        self.rates_s_inv.validate()?;
        ensure!(!self.segments.is_empty(), "at least one segment is required");
        let mut time = 0.0;
        let mut samples = 1usize;
        for (i, s) in self.segments.iter().enumerate() {
            let next = time + s.duration_s;
            ensure!(
                next.is_finite() && next > time && s.intervals > 0,
                "segment {i} requires a positive finite duration_s and nonzero intervals"
            );
            time = next;
            samples = samples.checked_add(s.intervals).context("too many output samples")?;
            s.envelope.validate()?;
            let end = s.end_controls.unwrap_or(s.controls);
            s.controls.validate()?;
            end.validate()?;
            let direct = s.controls.rabi_hz != 0.0 || end.rabi_hz != 0.0;
            let from_probe = (s.controls.probe_mw_cm2 > 0.0 || end.probe_mw_cm2 > 0.0)
                && (r.rabi_hz_per_sqrt_mw_cm2 != 0.0
                    || r.magnetic_rabi_hz_per_t_sqrt_mw_cm2 != 0.0);
            ensure!(
                !(direct && from_probe),
                "segment {i} mixes direct and probe-derived Rabi frequencies"
            );
            if let Some(rates) = s.rates_s_inv {
                rates.validate()?;
            }
        }
        self.noise.validate(time)?;
        Ok(samples)
    }
}

// The only possible off-diagonal entries are rho_eg and its conjugate. The state holds
// populations, that one complex coherence and the integrated currents. No trace renormalization.
const G: usize = 0;
const E: usize = 1;
const D: usize = 2;
const EG: usize = 3;
const RETURN: usize = 4;
const SHELF: usize = 5;
const G_LOSS: usize = 6;
const E_LOSS: usize = 7;
const D_LOSS: usize = 8;
const PAIR: usize = 9;
const CLEARED: usize = 10;
type State = [C64; 11];

impl LabSample {
    fn accumulate(&mut self, y: &State, initial_lost: f64, weight: f64) -> Result<()> {
        let lost = initial_lost + y[G_LOSS..].iter().map(|z| z.re).sum::<f64>();
        let trace = y[G].re + y[E].re + y[D].re + lost;
        ensure!(
            y.iter().all(|z| z.re.is_finite() && z.im.is_finite())
                && (trace - 1.0).abs() < 1e-8
                && y[..=D].iter().all(|z| z.re >= -1e-8)
                && y[EG].norm_sqr() <= y[G].re * y[E].re + 1e-8,
            "nonphysical clock state at t={} s",
            self.time_s
        );
        self.ground += weight * y[G].re;
        self.excited += weight * y[E].re;
        self.dark += weight * y[D].re;
        self.lost += weight * lost;
        self.coherence[0] += weight * y[EG].re;
        self.coherence[1] += weight * y[EG].im;
        self.flows.return_to_ground += weight * y[RETURN].re;
        self.flows.shelving += weight * y[SHELF].re;
        self.flows.ground_loss += weight * y[G_LOSS].re;
        self.flows.excited_loss += weight * y[E_LOSS].re;
        self.flows.dark_loss += weight * y[D_LOSS].re;
        self.flows.two_body += weight * y[PAIR].re;
        self.flows.cleared_ground += weight * y[CLEARED].re;
        Ok(())
    }

    fn finish(&mut self, readout: Option<&[[f64; 4]; 4]>) {
        self.recapture = self.ground + self.excited + self.dark;
        let [x, y] = self.coherence;
        self.ramsey_amplitude = 2.0 * x.hypot(y);
        self.ramsey_phase_rad = (self.ramsey_amplitude > 1e-10).then(|| y.atan2(x));
        let populations = [self.ground, self.excited, self.dark, self.lost];
        self.detected = match readout {
            Some(m) => std::array::from_fn(|j| (0..4).map(|i| m[i][j] * populations[i]).sum()),
            None => populations,
        };
    }
}

/// Simulate every history independently and average complex coherence before computing contrast.
pub fn simulate(problem: &LabProblem) -> Result<LabResult> {
    let count = problem.validate()?;
    let mut samples = Vec::new();
    samples.try_reserve_exact(count).context("cannot allocate lab output")?;
    samples.resize_with(count, LabSample::default);
    let histories = problem.noise.count();
    for shot in 0..histories {
        let trace = problem.noise.history(shot);
        evolution::run(problem, trace, &mut samples, 1.0 / histories as f64)
            .with_context(|| format!("lab history {shot}"))?;
    }
    for sample in &mut samples {
        sample.finish(problem.readout.as_ref());
    }
    Ok(LabResult {
        system: problem.system.clone(),
        calibration: problem.calibration.clone(),
        uncertainty_status: "unavailable",
        histories,
        seed: problem.noise.seed(),
        samples,
    })
}

#[cfg(test)]
#[path = "../unit_tests/pulse/lab.rs"]
mod tests;
