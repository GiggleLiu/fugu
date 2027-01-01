use super::*;
use crate::constants::H_SI;
use crate::pulse::integrate_dopri5;
use std::f64::consts::{PI, TAU};

struct Generator {
    detuning_hz: f64,
    rabi_hz: f64,
    rates: Rates,
}

struct Interval<'a> {
    problem: &'a LabProblem,
    segment: &'a Segment,
    offset: NoisePoint,
}

impl Interval<'_> {
    fn at(&self, u: f64) -> Generator {
        let s = self.segment;
        let a = s.controls;
        let b = s.end_controls.unwrap_or(a);
        let r = &self.problem.response;
        let noise = self.offset;
        let lerp = |x: f64, y: f64| (1.0 - u) * x + u * y;
        let mut e2 = 0.0;
        let mut b2 = 0.0;
        let mut projection = 0.0;
        let mut bz = 0.0;
        for i in 0..3 {
            let e = lerp(a.electric_v_m[i], b.electric_v_m[i]) + noise.electric_v_m[i];
            let field = lerp(a.magnetic_t[i], b.magnetic_t[i]) + noise.magnetic_t[i];
            e2 += e * e;
            b2 += field * field;
            projection += field * self.problem.probe_polarization[i];
            if i == 2 {
                bz = field;
            }
        }
        let envelope = s.envelope.eval(u) * (1.0 + noise.amplitude_fraction);
        let intensity = lerp(a.probe_mw_cm2, b.probe_mw_cm2);
        let depth = lerp(a.trap_depth_er, b.trap_depth_er);
        let shift = r.linear_zeeman_hz_per_t * bz + r.quadratic_zeeman_hz_per_t2 * b2
            - r.delta_alpha_si / (2.0 * H_SI) * e2
            + r.trap_shift_hz_per_er * depth
            + r.probe_shift_hz_per_mw_cm2 * intensity * envelope * envelope;
        let rabi_hz = envelope
            * (lerp(a.rabi_hz, b.rabi_hz)
                + intensity.sqrt()
                    * (r.rabi_hz_per_sqrt_mw_cm2
                        + r.magnetic_rabi_hz_per_t_sqrt_mw_cm2 * projection));
        let mut rates = s.rates_s_inv.unwrap_or(self.problem.rates_s_inv);
        rates.return_to_ground +=
            depth * r.return_s_inv_per_er + b2 * r.magnetic_return_s_inv_per_t2;
        rates.shelving += depth * r.shelving_s_inv_per_er;
        Generator {
            detuning_hz: lerp(a.detuning_hz, b.detuning_hz) + noise.detuning_hz - shift,
            rabi_hz,
            rates,
        }
    }

    fn propagate(&self, y: &mut State, left: f64, right: f64) -> Result<()> {
        let s = self.segment;
        let dt = right - left;
        let u0 = left / s.duration_s;
        let u1 = right / s.duration_s;
        let a = s.controls;
        let b = s.end_controls.unwrap_or(a);
        // Without a probe or a direct drive, the scalar detuning commutes with every
        // dissipator. Simpson integration is exact for a quadratic response to a field ramp.
        let dark =
            a.rabi_hz == 0.0 && b.rabi_hz == 0.0 && a.probe_mw_cm2 == 0.0 && b.probe_mw_cm2 == 0.0;
        let phase;
        let mut chirp_hz = 0.0;
        if dark {
            let start = self.at(u0);
            phase = TAU
                * dt
                * (start.detuning_hz
                    + 4.0 * self.at((u0 + u1) * 0.5).detuning_hz
                    + self.at(u1).detuning_hz)
                / 6.0;
            ensure!(phase.is_finite(), "non-finite dark phase");
            if s.end_controls.is_none() && start.rates.two_body == 0.0 {
                start.rates.validate()?;
                dark_hold(y, dt, start.rates);
                y[EG] = y[EG].mul(C64::from_polar(1.0, phase));
                return Ok(());
            }
        } else {
            // Work with exp(i phi) rho_eg so an unwrapped linear phase ramp is an exact
            // frequency offset. Restore the common frame before the next readout or jump.
            let delta_phi = b.phase_rad - a.phase_rad;
            let phi0 = a.phase_rad + self.offset.phase_rad + delta_phi * u0;
            phase = -(a.phase_rad + self.offset.phase_rad + delta_phi * u1);
            chirp_hz = delta_phi / (TAU * s.duration_s);
            y[EG] = y[EG].mul(C64::from_polar(1.0, phi0));
        }
        let us = dt * 1e6;
        ensure!(us.is_finite() && us > 0.0, "invalid duration in microseconds");
        integrate_dopri5(y, 0.0, us, us / 8.0, |t, state, out| {
            let u = (u0 + (u1 - u0) * (t / us)).clamp(u0, u1);
            let mut h = self.at(u);
            h.detuning_hz = if dark { 0.0 } else { h.detuning_hz + chirp_hz };
            derivative(&h, state, out);
        })?;
        y[EG] = y[EG].mul(C64::from_polar(1.0, phase));
        Ok(())
    }
}

// Reduced Lindblad equation for a real drive in the instantaneous laser phase frame.
// Only the clock block can be coherent. Jumps to/from spectators affect populations only.
fn derivative(h: &Generator, y: &[C64], out: &mut [C64]) {
    let r = h.rates;
    let (g, e, d, c) = (y[G].re, y[E].re, y[D].re, y[EG]);
    let drive = PI * h.rabi_hz;
    let detune = TAU * h.detuning_hz;
    let pair_rate = r.two_body * e;
    let e_out = r.return_to_ground + r.shelving + r.excited_loss + pair_rate;
    let damping = (e_out + r.ground_loss) * 0.5 + r.dephasing;
    let transfer = -2.0 * drive * c.im;
    // Shared pulse integrator uses microseconds.
    let per_us = |x| C64::new(x * 1e-6, 0.0);
    out[G] = per_us(-transfer + r.return_to_ground * e - r.ground_loss * g);
    out[E] = per_us(transfer - e_out * e);
    out[D] = per_us(r.shelving * e - r.dark_loss * d);
    out[EG] =
        C64::new(-detune * c.im - damping * c.re, detune * c.re - drive * (g - e) - damping * c.im)
            .scale(1e-6);
    out[RETURN] = per_us(r.return_to_ground * e);
    out[SHELF] = per_us(r.shelving * e);
    out[G_LOSS] = per_us(r.ground_loss * g);
    out[E_LOSS] = per_us(r.excited_loss * e);
    out[D_LOSS] = per_us(r.dark_loss * d);
    out[PAIR] = per_us(pair_rate * e);
    out[CLEARED] = C64::zero();
}

// Integral of exp(-a*s) exp(-b*(dt-s)), including the equal-rate limit.
fn kernel(a: f64, b: f64, dt: f64) -> f64 {
    let gap = (a - b).abs();
    let integral = if gap == 0.0 { dt } else { -(-gap * dt).exp_m1() / gap };
    (-a.min(b) * dt).exp() * integral
}

fn dark_hold(y: &mut State, dt: f64, r: Rates) {
    let rate = r.return_to_ground + r.shelving + r.excited_loss;
    let e = y[E].re;
    let integrated = e * kernel(rate, 0.0, dt);
    y[RETURN].re += r.return_to_ground * integrated;
    y[SHELF].re += r.shelving * integrated;
    y[E_LOSS].re += r.excited_loss * integrated;
    for (level, loss, branch, sink) in
        [(G, r.ground_loss, r.return_to_ground, G_LOSS), (D, r.dark_loss, r.shelving, D_LOSS)]
    {
        let fed = e * kernel(rate, loss, dt);
        y[sink].re += y[level].re * -(-loss * dt).exp_m1() + branch * (integrated - fed);
        y[level].re = y[level].re * (-loss * dt).exp() + branch * fed;
    }
    y[E].re *= (-rate * dt).exp();
    y[EG] = y[EG].scale((-((rate + r.ground_loss) * 0.5 + r.dephasing) * dt).exp());
}

// Force integration boundaries at envelope knots. A narrow Gaussian can otherwise
// lie entirely between adaptive stages when the leading tail is effectively zero.
fn knots(segment: &Segment) -> Vec<f64> {
    let mut knots = Vec::new();
    match &segment.envelope {
        PulseEnvelope::Piecewise { points } => knots.extend(points.iter().map(|p| p.0)),
        PulseEnvelope::Gaussian { sigma_frac: Some(sigma) } => {
            for n in [-8.0, -1.0, 0.0, 1.0, 8.0] {
                knots.push(0.5 + n * sigma);
            }
        }
        _ => (),
    }
    knots.retain(|u| *u > 0.0 && *u < 1.0);
    for t in &mut knots {
        *t *= segment.duration_s;
    }
    knots
}

pub(super) fn run(
    problem: &LabProblem,
    mut history: impl Iterator<Item = NoisePoint>,
    samples: &mut [LabSample],
    weight: f64,
) -> Result<()> {
    let mut y = [C64::zero(); 11];
    for i in 0..3 {
        y[i].re = problem.initial[i];
    }
    let mut offset = history.next().context("missing initial noise point")?;
    let mut next = history.next();
    let mut start = 0.0;
    let mut index = 0;
    samples[0].accumulate(&y, problem.initial[3], weight)?;
    for (i, s) in problem.segments.iter().enumerate() {
        let mut knots = knots(s).into_iter().peekable();
        let mut left = 0.0;
        for j in 1..=s.intervals {
            let target = s.duration_s * (j as f64 / s.intervals as f64);
            while left < target {
                while next.is_some_and(|p| p.time_s - start <= left) {
                    offset = next.unwrap();
                    next = history.next();
                }
                while knots.peek().is_some_and(|&t| t <= left) {
                    knots.next();
                }
                let right = target
                    .min(next.map_or(target, |p| p.time_s - start))
                    .min(knots.peek().copied().unwrap_or(target));
                Interval { problem, segment: s, offset }
                    .propagate(&mut y, left, right)
                    .with_context(|| format!("segment {i} at t={} s", start + left))?;
                left = right;
            }
            index += 1;
            samples[index].time_s = start + target;
            samples[index].accumulate(&y, problem.initial[3], weight)?;
        }
        if s.clear_ground {
            y[CLEARED].re += y[G].re;
            y[G] = C64::zero();
            y[EG] = C64::zero();
        }
        start += s.duration_s;
    }
    Ok(())
}
