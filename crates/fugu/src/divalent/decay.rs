//! Coherent multichannel radiative decay and blackbody photoionization for divalent states.
//!
//! A divalent bound eigenstate is a physically normalized coherent superposition of open
//! and closed collision channels `|i> = sum_k Z_k |k>` with `sum_k |Z_k|^2 = 1`.
//! Both bound-bound transitions (`|i> -> |f>`) and bound-free blackbody photoionization
//! (`|i> -> |E, c_f>`) combine signed channel contributions into each final state before
//! squaring.
//!
//! Built-in `atoms/*.json` records do not store signed closed-channel amplitudes,
//! closed-channel dipole couplings, or validated divalent continuum phase shifts. This
//! module provides an opt-in library path accepting complete supplied inputs while
//! preserving unavailability (`None` at `T > 0`, exact `Some(0.0)` at `T == 0`) whenever
//! required phases or continuum inputs are missing.

use std::collections::BTreeSet;
use std::fmt;
use std::sync::Arc;

use anyhow::{bail, ensure, Result};
use serde::{Deserialize, Serialize};

use crate::angular::ck_lsj;
use crate::constants::{l_letter, HA_TO_GHZ, KB_AU_PER_K};
use crate::divalent::{e1_rate_prefactor, DivalentAtom, DivalentLevel, E1Source};
use crate::fields::{DecayChannel, LifetimeResult, GL16_W, GL16_X};
use crate::numerov::bound_free_radial_dipole;
use crate::Method;

/// Maximum tolerated deviation of `sum_k |Z_k|^2` from `1.0` for a supplied multichannel state.
pub const CHANNEL_NORM_TOL: f64 = 1.0e-6;

/// Whether a collision channel converges to an open (lowest) or closed (excited) ionic threshold.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChannelKind {
    Open,
    Closed,
}

/// Amplitude of one collision channel in a bound divalent eigenstate.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChannelAmplitude {
    /// Complete signed real amplitude `Z_k` with known relative phase (weight `Z_k^2`).
    Signed(f64),
    /// Incomplete unsigned channel probability `|Z_k|^2` whose relative sign/phase is unknown.
    UnsignedFraction(f64),
}

impl ChannelAmplitude {
    /// Validate finiteness (and non-negativity for unsigned fractions), returning `|Z_k|^2`.
    pub fn weight(self) -> Result<f64> {
        match self {
            Self::Signed(z) => {
                ensure!(z.is_finite(), "channel amplitude must be finite");
                Ok(z * z)
            }
            Self::UnsignedFraction(p) => {
                ensure!(p.is_finite() && p >= 0.0, "channel fraction must be finite and >= 0");
                Ok(p)
            }
        }
    }

    /// Return the signed amplitude when its phase is known.
    pub fn signed(self) -> Option<f64> {
        match self {
            Self::Signed(z) => Some(z),
            Self::UnsignedFraction(_) => None,
        }
    }
}

/// One open or closed channel component of an initial divalent bound state.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DivalentChannel {
    pub label: String,
    pub kind: ChannelKind,
    pub amplitude: ChannelAmplitude,
}

/// Supplied multichannel specification of an initial divalent bound state `|i>`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DivalentChannelState {
    pub species: String,
    pub label: String,
    /// Total electronic angular momentum `J_i`.
    pub j: f64,
    /// Bound-state energy `E_i` in Hartree atomic units (common energy zero with all final
    /// bound states and continuum thresholds).
    pub energy_au: f64,
    /// True when `|i>` is the atomic ground state (no lower bound decay states exist).
    pub is_ground: bool,
    /// Complete set of open and closed channels normalized to `sum_k |Z_k|^2 = 1`.
    pub channels: Vec<DivalentChannel>,
    #[serde(default)]
    pub energy_methods: Vec<Method>,
}

impl DivalentChannelState {
    /// Build a channel state from a resolved [`DivalentLevel`].
    ///
    /// Open-channel `LS` singlet/triplet amplitudes preserve their signs. Any nonzero entry
    /// in [`DivalentLevel::closed_channel_fractions`] is marked [`ChannelAmplitude::UnsignedFraction`]
    /// because catalog levels do not carry closed-channel signs/phases.
    pub fn from_divalent_level(
        species: impl Into<String>,
        lv: &DivalentLevel,
        is_ground: bool,
    ) -> Self {
        let mut channels = Vec::new();
        let j_i = lv.j.round() as i32;
        if lv.ls_singlet_amp != 0.0 || (lv.ls_triplet_amp == 0.0 && lv.s == 0) {
            channels.push(DivalentChannel {
                label: format!("open_1{}{j_i}", l_letter(lv.l)),
                kind: ChannelKind::Open,
                amplitude: ChannelAmplitude::Signed(lv.ls_singlet_amp),
            });
        }
        if lv.ls_triplet_amp != 0.0 || (lv.ls_singlet_amp == 0.0 && lv.s != 0) {
            channels.push(DivalentChannel {
                label: format!("open_3{}{j_i}", l_letter(lv.l)),
                kind: ChannelKind::Open,
                amplitude: ChannelAmplitude::Signed(lv.ls_triplet_amp),
            });
        }
        for (idx, &frac) in lv.closed_channel_fractions.iter().enumerate() {
            if frac != 0.0 {
                channels.push(DivalentChannel {
                    label: format!("closed_{idx}"),
                    kind: ChannelKind::Closed,
                    amplitude: ChannelAmplitude::UnsignedFraction(frac),
                });
            }
        }
        Self {
            species: species.into(),
            label: lv.display_label(),
            j: lv.j,
            energy_au: lv.energy_au(),
            is_ground,
            channels,
            energy_methods: lv.methods.clone(),
        }
    }

    /// Validate physical invariants (finite energy, valid `J`, non-empty channels, unit norm)
    /// and return the signed channel amplitude vector if every channel has a known phase.
    pub fn signed_amplitudes(&self) -> Result<Option<Vec<f64>>> {
        validate_j(self.j)?;
        ensure!(self.energy_au.is_finite(), "initial state energy must be finite");
        ensure!(!self.channels.is_empty(), "multichannel state must contain at least one channel");

        let mut labels = BTreeSet::new();
        let mut norm_sq = 0.0_f64;
        let mut signed = Some(Vec::with_capacity(self.channels.len()));
        for ch in &self.channels {
            ensure!(
                !ch.label.trim().is_empty() && labels.insert(ch.label.trim()),
                "missing or duplicate initial channel label"
            );
            norm_sq += ch.amplitude.weight()?;
            match (signed.as_mut(), ch.amplitude.signed()) {
                (Some(vec), Some(z)) => vec.push(z),
                _ => signed = None,
            }
        }
        ensure!(
            (norm_sq - 1.0).abs() <= CHANNEL_NORM_TOL,
            "channel amplitudes for '{}' are not normalized: sum |Z_k|^2 = {norm_sq:.9}",
            self.label
        );
        Ok(signed)
    }
}

/// Reduced E1 dipole matrix element `<initial_channel_k || D || final>` in `e a0`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChannelDipole {
    /// Known signed reduced E1 matrix element in `e a0`.
    Signed(f64),
    /// Missing amplitude or phase (prevents silent zero filling or incoherent fallback).
    MissingPhase,
}

/// One orthogonal final bound state `|f>` with per-channel reduced E1 amplitudes.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BoundDecayTarget {
    pub label: String,
    /// Final total electronic angular momentum `J_f`.
    pub j: f64,
    /// Final bound-state energy `E_f` in Hartree atomic units (common energy zero with `|i>`).
    pub energy_au: f64,
    /// Signed reduced E1 amplitude `<initial_channel_k || D || f>` in `e a0`, ordered to
    /// match [`DivalentChannelState::channels`].
    pub channel_dipoles_au: Vec<ChannelDipole>,
    #[serde(default)]
    pub energy_methods: Vec<Method>,
    #[serde(default)]
    pub matrix_method: Option<Method>,
    #[serde(default)]
    pub e1_source: Option<E1Source>,
}

/// How one initial bound channel `k` couples to an energy-normalized continuum channel `|E, c_f>`.
#[derive(Clone)]
pub enum ContinuumCoupling {
    /// Explicitly zero (selection-rule forbidden or uncoupled core/electron channel).
    Zero,
    /// Signed energy-normalized Milne-WKB Numerov bound-free radial integral multiplied by
    /// the signed reduced angular factor `<initial_channel_k || C^(1) || final>`.
    ///
    /// Requires [`ContinuumFinalChannel::phase_shift_pi`] to be `Some(delta_f)`; when `None`,
    /// finite-temperature photoionization remains unavailable.
    CoulombNumerov {
        nu_initial: f64,
        l_initial: usize,
        l_final: usize,
        angular_factor: f64,
        alpha_d_au: f64,
        r_in_au: f64,
        z_net: f64,
    },
    /// Supplied signed energy-normalized reduced E1 amplitude `d_{k -> f}(E)` in `e a0 / E_h^(1/2)`
    /// as a function of photoelectron kinetic energy `E > 0` in Hartrees.
    Supplied(Arc<dyn Fn(f64) -> f64 + Send + Sync>),
    /// Missing continuum coupling amplitude or phase (preserves PI unavailability at `T > 0`).
    MissingPhase,
}

impl fmt::Debug for ContinuumCoupling {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Zero => f.write_str("Zero"),
            Self::CoulombNumerov {
                nu_initial,
                l_initial,
                l_final,
                angular_factor,
                alpha_d_au,
                r_in_au,
                z_net,
            } => f
                .debug_struct("CoulombNumerov")
                .field("nu_initial", nu_initial)
                .field("l_initial", l_initial)
                .field("l_final", l_final)
                .field("angular_factor", angular_factor)
                .field("alpha_d_au", alpha_d_au)
                .field("r_in_au", r_in_au)
                .field("z_net", z_net)
                .finish(),
            Self::Supplied(_) => f.write_str("Supplied(<fn>)"),
            Self::MissingPhase => f.write_str("MissingPhase"),
        }
    }
}

impl ContinuumCoupling {
    /// Construct a [`Self::CoulombNumerov`] coupling for an `LS`-coupled channel
    /// `(l_initial, s, j_initial) -> (l_final, s, j_final)` using [`crate::angular::ck_lsj`].
    #[allow(clippy::too_many_arguments)]
    pub fn coulomb_lsj(
        nu_initial: f64,
        l_initial: usize,
        s: usize,
        j_initial: f64,
        l_final: usize,
        j_final: f64,
        alpha_d_au: f64,
        r_in_au: f64,
        z_net: f64,
    ) -> Self {
        let angular_factor = ck_lsj(l_initial, s as f64, j_initial, l_final, j_final, 1);
        Self::CoulombNumerov {
            nu_initial,
            l_initial,
            l_final,
            angular_factor,
            alpha_d_au,
            r_in_au,
            z_net,
        }
    }

    /// Construct a supplied energy-dependent signed reduced dipole amplitude `d(E)` (`e a0 / E_h^(1/2)`).
    pub fn supplied(f: impl Fn(f64) -> f64 + Send + Sync + 'static) -> Self {
        Self::Supplied(Arc::new(f))
    }

    /// Construct a constant energy-normalized signed reduced dipole amplitude `d0` (`e a0 / E_h^(1/2)`).
    pub fn constant(d0: f64) -> Self {
        Self::Supplied(Arc::new(move |_| d0))
    }
}

/// One orthogonal final continuum channel `|E, c_f>` above ionic threshold `threshold_au`.
#[derive(Debug, Clone)]
pub struct ContinuumFinalChannel {
    pub label: String,
    /// Final total electronic angular momentum `J_f`.
    pub j_final: f64,
    /// Ionization threshold energy `I_f` in Hartree atomic units (must exceed `initial.energy_au`).
    pub threshold_au: f64,
    /// Short-range continuum phase shift `delta_f` in units of `pi` (`phi_coul + pi * delta_f`),
    /// required by [`ContinuumCoupling::CoulombNumerov`]. `None` preserves PI unavailability at `T > 0`.
    pub phase_shift_pi: Option<f64>,
    /// Per-channel bound-free couplings ordered to match [`DivalentChannelState::channels`].
    pub channel_couplings: Vec<ContinuumCoupling>,
}

/// Supplied continuum specification for blackbody photoionization.
#[derive(Debug, Clone)]
pub enum DivalentContinuumSpec {
    /// Continuum inputs are absent or incomplete (`None` at `T > 0`, exact `Some(0.0)` at `T == 0`).
    Unavailable,
    /// Complete set of dipole-allowed orthogonal final continuum channels.
    Complete(Vec<ContinuumFinalChannel>),
}

/// Complete opt-in supplied input bundle for [`DivalentAtom::compute_lifetime_with_supplied_channels`].
#[derive(Debug, Clone)]
pub struct SuppliedDivalentDecayInput {
    pub state: DivalentChannelState,
    pub bound_final_states: Vec<BoundDecayTarget>,
    pub continuum: DivalentContinuumSpec,
}

fn validate_j(j: f64) -> Result<()> {
    ensure!(
        j.is_finite() && j >= 0.0 && (2.0 * j).fract() == 0.0,
        "angular momentum J={j} must be a finite nonnegative integer or half-integer"
    );
    Ok(())
}

fn e1_j_allowed(j1: f64, j2: f64) -> bool {
    (j1 - j2).fract() == 0.0 && (j1 - j2).abs() <= 1.0 && j1 + j2 >= 1.0
}

fn rate_to_tau_us(rate: f64) -> f64 {
    if rate > 0.0 {
        1.0e6 / rate
    } else {
        f64::INFINITY
    }
}

fn validate_temperature(temperature_k: f64) -> Result<()> {
    ensure!(
        temperature_k.is_finite() && temperature_k >= 0.0,
        "temperature must be finite and >= 0 K (got {temperature_k})"
    );
    Ok(())
}

/// Coherently combine signed open and closed channel reduced E1 amplitudes into one final
/// bound state `|f>`:
///
/// `<i || D || f> = sum_k Z_k <k || D || f>`.
///
/// Returns `Ok(None)` when any required channel or coupling phase is missing (preserving
/// unavailability without silent zero filling or incoherent fallback), and `Err` on invalid inputs.
pub fn coherent_reduced_e1(
    initial: &DivalentChannelState,
    target: &BoundDecayTarget,
) -> Result<Option<f64>> {
    let signed_amps = initial.signed_amplitudes()?;
    validate_j(target.j)?;
    ensure!(target.energy_au.is_finite(), "final state '{}' energy must be finite", target.label);
    ensure!(
        target.channel_dipoles_au.len() == initial.channels.len(),
        "final state '{}' has {} channel dipoles but initial state '{}' has {} channels",
        target.label,
        target.channel_dipoles_au.len(),
        initial.label,
        initial.channels.len()
    );

    let allowed = e1_j_allowed(initial.j, target.j);
    let mut missing_dipole_phase = false;
    for &dipole in &target.channel_dipoles_au {
        match dipole {
            ChannelDipole::Signed(d) => {
                ensure!(d.is_finite(), "non-finite E1 dipole in final state '{}'", target.label);
                if !allowed {
                    ensure!(
                        d == 0.0,
                        "nonzero E1 dipole ({d}) for J-forbidden transition {} -> {}",
                        initial.j,
                        target.j
                    );
                }
            }
            ChannelDipole::MissingPhase => missing_dipole_phase = true,
        }
    }

    if !allowed {
        return Ok(Some(0.0));
    }
    let Some(amps) = signed_amps else {
        return Ok(None);
    };
    if missing_dipole_phase {
        return Ok(None);
    }

    let mut total = 0.0_f64;
    for (&amp, &dipole) in amps.iter().zip(target.channel_dipoles_au.iter()) {
        if let ChannelDipole::Signed(d) = dipole {
            total += amp * d;
        }
    }
    ensure!(total.is_finite(), "coherent amplitude overflow");
    Ok(Some(total))
}

/// Geometric-plus-thermal breakpoints in `u = E / (k_B T)` for 16-point Gauss-Legendre
/// continuum quadrature, resolving both threshold structure at `u ~ a = Delta_I / (k_B T)`
/// and the Planck tail out to `u = 40`.
fn pi_u_knots(a: f64) -> Vec<f64> {
    let mut knots = vec![0.0];
    let mut u = a.max(1.0e-8);
    while u < 1.5 {
        if u > *knots.last().unwrap() + 1.0e-12 {
            knots.push(u);
        }
        u *= 4.0;
    }
    for &k in &[3.0, 12.0, 40.0] {
        if k > *knots.last().unwrap() + 1.0e-12 {
            knots.push(k);
        }
    }
    knots
}

fn validate_continuum(
    initial: &DivalentChannelState,
    continuum: &DivalentContinuumSpec,
) -> Result<bool> {
    let DivalentContinuumSpec::Complete(channels) = continuum else {
        return Ok(false);
    };
    let mut seen_labels = BTreeSet::new();
    let mut complete = !channels.is_empty();

    for ch in channels {
        ensure!(!ch.label.trim().is_empty(), "continuum channel label must be non-empty");
        ensure!(
            seen_labels.insert(ch.label.as_str()),
            "duplicate continuum channel label '{}'",
            ch.label
        );
        validate_j(ch.j_final)?;
        ensure!(
            ch.threshold_au.is_finite(),
            "continuum channel '{}' threshold must be finite",
            ch.label
        );
        ensure!(
            ch.threshold_au > initial.energy_au,
            "continuum channel '{}' threshold ({}) must exceed initial energy ({})",
            ch.label,
            ch.threshold_au,
            initial.energy_au
        );
        if let Some(delta) = ch.phase_shift_pi {
            ensure!(
                delta.is_finite(),
                "continuum channel '{}' phase shift must be finite",
                ch.label
            );
        }
        ensure!(
            ch.channel_couplings.len() == initial.channels.len(),
            "continuum channel '{}' has {} couplings but initial state '{}' has {} channels",
            ch.label,
            ch.channel_couplings.len(),
            initial.label,
            initial.channels.len()
        );

        let allowed = e1_j_allowed(initial.j, ch.j_final);
        let ion_au = ch.threshold_au - initial.energy_au;
        let e_probe = 1.0e-6 * ion_au;

        for coupling in &ch.channel_couplings {
            match coupling {
                ContinuumCoupling::Zero => {}
                ContinuumCoupling::CoulombNumerov {
                    nu_initial,
                    l_initial,
                    l_final,
                    angular_factor,
                    alpha_d_au,
                    r_in_au,
                    z_net,
                } => {
                    ensure!(
                        nu_initial.is_finite() && *nu_initial > 0.0,
                        "continuum channel '{}': nu_initial must be finite and > 0",
                        ch.label
                    );
                    ensure!(
                        l_initial.abs_diff(*l_final) == 1,
                        "continuum channel '{}': E1 requires |l_final - l_initial| == 1 (got {l_initial} -> {l_final})",
                        ch.label
                    );
                    ensure!(
                        angular_factor.is_finite(),
                        "continuum channel '{}': angular_factor must be finite",
                        ch.label
                    );
                    ensure!(
                        alpha_d_au.is_finite() && *alpha_d_au >= 0.0,
                        "continuum channel '{}': alpha_d_au must be finite and >= 0",
                        ch.label
                    );
                    ensure!(
                        r_in_au.is_finite() && *r_in_au > 0.0,
                        "continuum channel '{}': r_in_au must be finite and > 0",
                        ch.label
                    );
                    ensure!(
                        z_net.is_finite() && *z_net > 0.0,
                        "continuum channel '{}': z_net must be finite and > 0",
                        ch.label
                    );
                    if !allowed {
                        ensure!(
                            *angular_factor == 0.0,
                            "continuum channel '{}': nonzero E1 angular_factor for J-forbidden transition {} -> {}",
                            ch.label,
                            initial.j,
                            ch.j_final
                        );
                    }
                    if ch.phase_shift_pi.is_none() {
                        complete = false;
                    }
                }
                ContinuumCoupling::Supplied(f) => {
                    let probe = f(e_probe);
                    ensure!(
                        probe.is_finite(),
                        "continuum channel '{}': supplied dipole amplitude must be finite",
                        ch.label
                    );
                    if !allowed {
                        ensure!(
                            probe == 0.0,
                            "continuum channel '{}': nonzero E1 amplitude for J-forbidden transition {} -> {}",
                            ch.label,
                            initial.j,
                            ch.j_final
                        );
                    }
                }
                ContinuumCoupling::MissingPhase => complete = false,
            }
        }
    }

    Ok(complete)
}

fn eval_continuum_coupling(
    coupling: &ContinuumCoupling,
    amp: f64,
    ch: &ContinuumFinalChannel,
    e_cont: f64,
    allowed: bool,
    j_initial: f64,
) -> Result<f64> {
    match coupling {
        ContinuumCoupling::Zero => Ok(0.0),
        ContinuumCoupling::CoulombNumerov {
            nu_initial,
            l_initial,
            l_final,
            angular_factor,
            alpha_d_au,
            r_in_au,
            z_net,
        } => {
            if amp == 0.0 || *angular_factor == 0.0 {
                return Ok(0.0);
            }
            let delta_p = ch.phase_shift_pi.expect("validated complete");
            let (nu, l0, lp, alpha_d, r_in, zn) =
                (*nu_initial, *l_initial, *l_final, *alpha_d_au, *r_in_au, *z_net);
            let rad = bound_free_radial_dipole(nu, l0, alpha_d, r_in, zn, e_cont, lp, delta_p);
            ensure!(
                rad.is_finite(),
                "non-finite bound-free radial dipole in continuum channel '{}'",
                ch.label
            );
            Ok(angular_factor * rad)
        }
        ContinuumCoupling::Supplied(f) => {
            let val = f(e_cont);
            ensure!(
                val.is_finite(),
                "non-finite supplied dipole amplitude in continuum channel '{}'",
                ch.label
            );
            if !allowed {
                ensure!(
                    val == 0.0,
                    "nonzero E1 continuum coupling for J-forbidden transition {j_initial} -> {}",
                    ch.j_final
                );
            }
            Ok(val)
        }
        ContinuumCoupling::MissingPhase => unreachable!("validated complete"),
    }
}

/// Direct blackbody-radiation bound-free photoionization rate `Gamma_PI` (`s^-1`) for a
/// multichannel divalent state:
///
/// `Gamma_PI = 4 / (3 c^3 (2 J_i + 1) t_au) * sum_f int_0^inf ((I_f - E_i + E)^3 / expm1((I_f - E_i + E) / (k_B T))) * |sum_k Z_k d_{k -> f}(E)|^2 dE`.
///
/// - Always validates all supplied inputs (`Err` on invalid data even at `T == 0`).
/// - Preserves the exact zero-temperature limit: returns `Ok(Some(0.0))` when `temperature_k == 0.0`.
/// - Preserves unavailability at `T > 0`: returns `Ok(None)` when initial channel phases,
///   continuum channels, continuum phase shifts, or coupling phases are missing.
pub fn compute_multichannel_bbr_pi_rate(
    initial: &DivalentChannelState,
    continuum: &DivalentContinuumSpec,
    temperature_k: f64,
) -> Result<Option<f64>> {
    validate_temperature(temperature_k)?;
    let signed_amps = initial.signed_amplitudes()?;
    let continuum_complete = validate_continuum(initial, continuum)?;

    if temperature_k == 0.0 {
        return Ok(Some(0.0));
    }
    let Some(amps) = signed_amps else {
        return Ok(None);
    };
    if !continuum_complete {
        return Ok(None);
    }
    let DivalentContinuumSpec::Complete(channels) = continuum else {
        return Ok(None);
    };

    let kbt = KB_AU_PER_K * temperature_k;
    let pref = e1_rate_prefactor(initial.j);
    let mut gamma_pi = 0.0_f64;

    for ch in channels {
        let allowed = e1_j_allowed(initial.j, ch.j_final);
        let ion_au = ch.threshold_au - initial.energy_au;
        let a = ion_au / kbt;
        if a > 700.0 {
            continue;
        }
        let knots = pi_u_knots(a);
        for panel in knots.windows(2) {
            let (u_lo, u_hi) = (panel[0], panel[1]);
            let half = 0.5 * (u_hi - u_lo);
            let mid = 0.5 * (u_hi + u_lo);
            for (&xi, &wi) in GL16_X.iter().zip(GL16_W.iter()) {
                let u = mid + half * xi;
                let e_cont = u * kbt;
                let omega = ion_au + e_cont;
                let x = omega / kbt;
                if x > 700.0 {
                    continue;
                }
                let mut d_coherent = 0.0_f64;
                for (&amp, coupling) in amps.iter().zip(ch.channel_couplings.iter()) {
                    let d_ch =
                        eval_continuum_coupling(coupling, amp, ch, e_cont, allowed, initial.j)?;
                    d_coherent += amp * d_ch;
                }
                let n_bar = 1.0 / x.exp_m1();
                gamma_pi +=
                    pref * omega.powi(3) * n_bar * (d_coherent * d_coherent) * (half * wi * kbt);
            }
        }
    }

    ensure!(gamma_pi.is_finite(), "photoionization rate overflow");
    Ok(Some(gamma_pi))
}

/// Compute coherent multichannel radiative (`T = 0`), bound-bound blackbody (`T > 0`), and
/// optional bound-free blackbody photoionization lifetime for a divalent state with supplied
/// physically normalized channel amplitudes.
pub fn compute_multichannel_lifetime(
    initial: &DivalentChannelState,
    bound_final_states: &[BoundDecayTarget],
    continuum: &DivalentContinuumSpec,
    temperature_k: f64,
) -> Result<LifetimeResult> {
    validate_temperature(temperature_k)?;
    if initial.signed_amplitudes()?.is_none() {
        bail!(
            "initial state '{}' is missing signed channel amplitudes/phases required for coherent decay",
            initial.label
        );
    }

    let pref_a = e1_rate_prefactor(initial.j);
    let mut rate_rad = 0.0_f64;
    let mut rate_bbr = 0.0_f64;
    let mut channels: Vec<DecayChannel> = Vec::new();
    let mut seen_labels = BTreeSet::new();
    let mut has_lower_target = false;

    for target in bound_final_states {
        ensure!(!target.label.trim().is_empty(), "bound final state label must be non-empty");
        ensure!(
            seen_labels.insert(target.label.as_str()),
            "duplicate bound final state label '{}'",
            target.label
        );
        let Some(d_red) = coherent_reduced_e1(initial, target)? else {
            bail!(
                "bound final state '{}' is missing phase information for coherent E1 combination",
                target.label
            );
        };
        if target.energy_au < initial.energy_au {
            has_lower_target = true;
        }
        let omega = (initial.energy_au - target.energy_au).abs();
        if omega == 0.0 {
            continue;
        }
        let a_rate = pref_a * omega.powi(3) * d_red * d_red;
        let energy_methods = Method::combine(&initial.energy_methods, &target.energy_methods);
        if target.energy_au < initial.energy_au && a_rate > 0.0 {
            rate_rad += a_rate;
            channels.push(DecayChannel {
                energy_methods: energy_methods.clone(),
                matrix_method: target.matrix_method,
                e1_source: target.e1_source,
                final_state: target.label.clone(),
                frequency_ghz: omega * HA_TO_GHZ,
                rate_s_inv: a_rate,
                kind: "spontaneous".to_string(),
            });
        }
        if temperature_k > 0.0 && a_rate > 0.0 {
            let x = omega / (KB_AU_PER_K * temperature_k);
            if x < 700.0 {
                let n_bar = 1.0 / x.exp_m1();
                let bbr_r = a_rate * n_bar;
                rate_bbr += bbr_r;
                if bbr_r > 0.0 {
                    channels.push(DecayChannel {
                        energy_methods,
                        matrix_method: target.matrix_method,
                        e1_source: target.e1_source,
                        final_state: target.label.clone(),
                        frequency_ghz: omega * HA_TO_GHZ,
                        rate_s_inv: bbr_r,
                        kind: if target.energy_au > initial.energy_au {
                            "bbr_absorb".to_string()
                        } else {
                            "bbr_stim_emit".to_string()
                        },
                    });
                }
            }
        }
    }

    ensure!(
        initial.is_ground || has_lower_target,
        "no lower bound decay state supplied for non-ground state '{}'",
        initial.label
    );

    let rate_bbr_pi_s_inv = compute_multichannel_bbr_pi_rate(initial, continuum, temperature_k)?;
    channels.sort_by(|a, b| b.rate_s_inv.total_cmp(&a.rate_s_inv));

    let rate_tot = rate_rad + rate_bbr;
    let tau_rad_us = rate_to_tau_us(rate_rad);
    let tau_bbr_us = rate_to_tau_us(rate_bbr);
    let tau_tot_us = rate_to_tau_us(rate_tot);
    let tau_total_with_pi_us = rate_bbr_pi_s_inv.map(|pi| rate_to_tau_us(rate_tot + pi));

    ensure!(rate_tot.is_finite(), "bound transition rate overflow");
    let mut pi_methods = Vec::new();
    if let DivalentContinuumSpec::Complete(channels) = continuum {
        for coupling in channels.iter().flat_map(|c| &c.channel_couplings) {
            let method = match coupling {
                ContinuumCoupling::CoulombNumerov { .. } => Method::BoundFreeNumerov,
                ContinuumCoupling::Supplied(_) => Method::SuppliedContinuum,
                _ => continue,
            };
            Method::extend(&mut pi_methods, [method]);
        }
    }
    Ok(LifetimeResult {
        pi_methods,
        initial_energy_methods: initial.energy_methods.clone(),
        species: initial.species.clone(),
        state: initial.label.clone(),
        temperature_k,
        tau_radiative_us: tau_rad_us,
        tau_bbr_us,
        tau_total_us: tau_tot_us,
        rate_radiative_s_inv: rate_rad,
        rate_bbr_s_inv: rate_bbr,
        rate_bbr_pi_s_inv,
        tau_total_with_pi_us,
        top_channels: channels,
    })
}

impl DivalentAtom {
    /// Opt-in multichannel radiative decay and blackbody photoionization using a complete
    /// supplied set of physically normalized channel amplitudes, per-channel bound-bound
    /// dipoles, and continuum channels.
    ///
    /// Default [`Self::compute_lifetime`] remains unchanged and preserves PI unavailability
    /// whenever atom files lack signed closed-channel phases and continuum inputs.
    pub fn compute_lifetime_with_supplied_channels(
        &self,
        input: &SuppliedDivalentDecayInput,
        temperature_k: f64,
    ) -> Result<LifetimeResult> {
        ensure!(
            input.state.species == self.data.species,
            "supplied decay state species '{}' does not match atom '{}'",
            input.state.species,
            self.data.species
        );
        compute_multichannel_lifetime(
            &input.state,
            &input.bound_final_states,
            &input.continuum,
            temperature_k,
        )
    }
}

#[cfg(test)]
#[path = "../unit_tests/divalent/decay.rs"]
mod tests;
