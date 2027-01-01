//! Classical controls are drawn on a physical time grid, never inside an adaptive solver step.

use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};
use std::f64::consts::TAU;

/// Simultaneous offsets held from `time_s` to the next point, including across pulse boundaries.
/// Amplitude multiplies the field by (1 + amplitude_fraction) and intensity by its square.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NoisePoint {
    pub time_s: f64,
    #[serde(default)]
    pub detuning_hz: f64,
    #[serde(default)]
    pub phase_rad: f64,
    #[serde(default)]
    pub amplitude_fraction: f64,
    #[serde(default)]
    pub magnetic_t: [f64; 3],
    #[serde(default)]
    pub electric_v_m: [f64; 3],
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Noise {
    #[default]
    None,
    /// Equally weighted measured or externally generated traces, starting at t=0.
    Replay { histories: Vec<Vec<NoisePoint>> },
    /// Stationary Gaussian detuning. Omit step_s for a single offset per history.
    /// Otherwise hold the sampled process at step_s intervals. Zero correlation means iid draws.
    Gaussian {
        seed: u64,
        histories: usize,
        sigma_hz: f64,
        step_s: Option<f64>,
        #[serde(default)]
        correlation_s: f64,
    },
}

impl Noise {
    pub(super) fn count(&self) -> usize {
        match self {
            Self::None => 1,
            Self::Replay { histories } => histories.len(),
            Self::Gaussian { histories, .. } => *histories,
        }
    }

    pub(super) fn seed(&self) -> Option<u64> {
        if let Self::Gaussian { seed, .. } = self {
            Some(*seed)
        } else {
            None
        }
    }

    pub(super) fn validate(&self, duration: f64) -> Result<()> {
        ensure!(self.count() > 0, "noise requires at least one history");
        match self {
            Self::None => (),
            Self::Replay { histories } => {
                for (i, trace) in histories.iter().enumerate() {
                    ensure!(
                        trace.first().is_some_and(|p| p.time_s == 0.0),
                        "history {i} must start at time_s = 0"
                    );
                    let mut last = -1.0;
                    for p in trace {
                        ensure!(
                            p.time_s > last && p.time_s < duration,
                            "history {i} times must increase strictly and precede the final time"
                        );
                        ensure!(
                            p.magnetic_t.iter().chain(&p.electric_v_m).all(|x| x.is_finite())
                                && p.detuning_hz.is_finite()
                                && p.amplitude_fraction.is_finite()
                                && p.phase_rad.is_finite(),
                            "non-finite noise point in history {i}"
                        );
                        last = p.time_s;
                    }
                }
            }
            Self::Gaussian { sigma_hz, step_s, correlation_s, .. } => {
                ensure!(
                    sigma_hz.is_finite()
                        && *sigma_hz >= 0.0
                        && correlation_s.is_finite()
                        && *correlation_s >= 0.0,
                    "invalid Gaussian noise parameters"
                );
                if let Some(step) = step_s {
                    ensure!(
                        step.is_finite() && *step > 0.0 && duration / step < (1u64 << 52) as f64,
                        "step_s must be positive and resolvable over the schedule"
                    );
                } else {
                    ensure!(*correlation_s == 0.0, "correlation_s requires step_s");
                }
            }
        }
        Ok(())
    }

    pub(super) fn history(&self, shot: usize) -> Box<dyn Iterator<Item = NoisePoint> + '_> {
        match self {
            Self::None => Box::new(std::iter::once(NoisePoint::default())),
            Self::Replay { histories } => Box::new(histories[shot].iter().copied()),
            Self::Gaussian { seed, sigma_hz, step_s, correlation_s, .. } => {
                let mut rng = mix(seed.wrapping_add(shot as u64));
                let (memory, innovation) = match step_s {
                    Some(dt) if *correlation_s > 0.0 => {
                        let ratio = dt / correlation_s;
                        ((-ratio).exp(), sigma_hz * (-(-2.0 * ratio).exp_m1()).sqrt())
                    }
                    _ => (0.0, *sigma_hz),
                };
                let mut previous = 0.0;
                Box::new((0u64..).map_while(move |index| {
                    let time_s = if index == 0 { 0.0 } else { (*step_s)? * index as f64 };
                    previous = if index == 0 {
                        sigma_hz * normal(&mut rng)
                    } else {
                        memory * previous + innovation * normal(&mut rng)
                    };
                    Some(NoisePoint { time_s, detuning_hz: previous, ..Default::default() })
                }))
            }
        }
    }
}

// SplitMix64 followed by Box–Muller. Separate deterministic streams for each history.
fn mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

fn normal(state: &mut u64) -> f64 {
    let mut uniform = || {
        *state = state.wrapping_add(0x9e3779b97f4a7c15);
        ((mix(*state) >> 12) as f64 + 0.5) / (1u64 << 52) as f64
    };
    (-2.0 * uniform().ln()).sqrt() * (TAU * uniform()).cos()
}
