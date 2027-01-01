//! Pure-Rust time-domain quantum dynamics solver for 1–2 neutral atoms or ions.
//!
//! Propagates either the coherent time-dependent Schrödinger equation (`i d|ψ>/dt = H(t)|ψ>`)
//! or the Gorini–Kossakowski–Sudarshan–Lindblad (GKSL) master equation
//! (`dρ/dt = -i[H(t), ρ] + sum_k D[L_k](ρ) - 0.5 sum_j {Γ_leak,j |j><j|, ρ}`) using an
//! adaptive Dormand–Prince RK45 (DOPRI5) integrator with FSAL and exact splitting at pulse
//! boundaries.
//!
//! # Units and conventions
//! - Time: microseconds (`us`).
//! - Frequencies, detunings, Rabi rates, and pair shifts: ordinary `MHz` (`1 / (2π)` convention),
//!   so angular frequencies are `2π * f_mhz` in `rad / us`.
//! - Decay, leakage, and pure-dephasing rates: `us^-1` (`rate_us_inv = 1 / tau_us`).
//!   - [`DecaySpec::Jump`] adds `L = sqrt(rate_us_inv) |to><from|` per atom.
//!   - [`DecaySpec::Leakage`] adds `-0.5 * rate_us_inv * {|from><from|, ρ}` per atom; the
//!     population lost to out-of-basis states is `leakage(t) = 1 - Tr(ρ(t))`.
//!   - [`DecaySpec::Dephasing`] adds `L = sqrt(2 * rate_us_inv) |state><state|` per atom, so
//!     coherences decay as `exp(-(Γ/2 + γ_φ) t)` (`T_2^* = 1 / γ_φ`).
//! - Single-atom level detuning `δ_k = level.detuning_mhz` adds `-2π δ_k |k><k|` to `H(t)` on
//!   every atom for the entire evolution.
//! - Each [`PulseDrive`] active on `[start_us, start_us + duration_us]` adds
//!   `0.5 * Ω(t) * (exp(-i Φ(t)) |upper><lower| + exp(+i Φ(t)) |lower><upper|)`
//!   with `Ω(t) = 2π * omega_mhz * f_env(u)`, `u = (t - start_us) / duration_us`, and
//!   `Φ(t) = phase_rad + 2π * detuning_mhz * (t - t_mid) + π * chirp_mhz_per_us * (t - t_mid)^2`
//!   where `t_mid = start_us + 0.5 * duration_us`.
//! - Two-atom tensor product basis `|i, j>` is indexed `i * d + j` (`d = levels.len()`, `D = d^2`).

pub mod lab;

use std::f64::consts::PI;

use anyhow::{bail, ensure, Result};
use serde::{Deserialize, Serialize};

use crate::alkali::AlkaliAtom;
use crate::constants::{C_SI, EPS0_SI, HA_TO_GHZ};
use crate::divalent::DivalentAtom;
use crate::fields::{compute_lifetime, compute_single_photon_drive};
use crate::pair::{compute_pair_interaction_ext, PairConfig};
use crate::{DivalentPairConfig, Method, StateSpec};

const TWO_PI: f64 = 2.0 * PI;
const RTOL: f64 = 1.0e-10;
const ATOL: f64 = 1.0e-12;
const MAX_SUBSTEPS_PER_SEGMENT: usize = 20_000;
const MAX_TRACE_ERROR_LIMIT: f64 = 1.0e-3;
const DEFAULT_GAUSSIAN_SIGMA_FRAC: f64 = 1.0 / 6.0;

/// Maximum Hilbert-space dimension supported by the native pulse solver.
pub const MAX_HILBERT_DIM: usize = 64;

/// Maximum Hilbert-space dimension recommended for instant browser WASM runs.
pub const WASM_MAX_HILBERT_DIM: usize = 16;

/// Canonical Levine–Pichler (PRL 123, 170503 (2019)) global Rydberg CZ gate parameters
/// in the `-Δ |r><r|` rotating frame.
pub const LEVINE_PICHLER_DELTA_OVER_OMEGA: f64 = 0.377371;
pub const LEVINE_PICHLER_OMEGA_TAU: f64 = 4.29268;
pub const LEVINE_PICHLER_PHASE_JUMP_RAD: f64 = 3.90242;

/// Minimal zero-dependency complex number.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct C64 {
    re: f64,
    im: f64,
}

impl C64 {
    #[inline]
    const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    #[inline]
    const fn zero() -> Self {
        Self { re: 0.0, im: 0.0 }
    }

    #[inline]
    const fn one() -> Self {
        Self { re: 1.0, im: 0.0 }
    }

    #[inline]
    fn from_polar(r: f64, theta: f64) -> Self {
        let (s, c) = theta.sin_cos();
        Self { re: r * c, im: r * s }
    }

    #[inline]
    fn conj(self) -> Self {
        Self { re: self.re, im: -self.im }
    }

    #[inline]
    fn norm_sqr(self) -> f64 {
        self.re * self.re + self.im * self.im
    }

    #[inline]
    fn norm(self) -> f64 {
        self.norm_sqr().sqrt()
    }

    #[inline]
    fn arg(self) -> f64 {
        self.im.atan2(self.re)
    }

    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self { re: self.re + rhs.re, im: self.im + rhs.im }
    }

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self { re: self.re - rhs.re, im: self.im - rhs.im }
    }

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self { re: self.re * rhs.re - self.im * rhs.im, im: self.re * rhs.im + self.im * rhs.re }
    }

    #[inline]
    fn scale(self, s: f64) -> Self {
        Self { re: self.re * s, im: self.im * s }
    }

    #[inline]
    fn mul_neg_i(self) -> Self {
        // -i * (a + ib) = b - ia
        Self { re: self.im, im: -self.re }
    }
}

/// Which atom(s) a single-atom laser drive addresses.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AtomMask {
    #[default]
    Both,
    Atom1,
    Atom2,
}

/// Time-dependent amplitude envelope `f(u)` over normalized pulse coordinate `u in [0, 1]`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PulseEnvelope {
    /// Constant amplitude `f(u) = 1`.
    #[default]
    Square,
    /// Gaussian `exp(-0.5 * ((u - 0.5) / sigma)^2)` (default `sigma = 1/6`).
    Gaussian {
        #[serde(default)]
        sigma_frac: Option<f64>,
    },
    /// Blackman window `0.42 - 0.5 cos(2π u) + 0.08 cos(4π u)` (zero at endpoints, area `0.42`).
    Blackman,
    /// Raised-sine window `sin^2(π u)` (zero at endpoints, area `0.5`).
    Sin2,
    /// Piecewise-linear amplitude interpolation over sorted `(u, amp)` knots in `[0, 1]`.
    Piecewise { points: Vec<(f64, f64)> },
}

impl PulseEnvelope {
    /// Validate envelope parameters.
    pub fn validate(&self) -> Result<()> {
        match self {
            Self::Square | Self::Blackman | Self::Sin2 => Ok(()),
            Self::Gaussian { sigma_frac } => {
                if let Some(s) = sigma_frac {
                    ensure!(
                        s.is_finite() && *s > 0.0,
                        "gaussian sigma_frac must be finite and > 0, got {s}"
                    );
                }
                Ok(())
            }
            Self::Piecewise { points } => {
                ensure!(points.len() >= 2, "piecewise envelope requires at least 2 points");
                let mut prev = -f64::INFINITY;
                for &(u, a) in points {
                    ensure!(
                        u.is_finite() && a.is_finite(),
                        "piecewise envelope points must be finite"
                    );
                    ensure!(
                        (0.0..=1.0).contains(&u),
                        "piecewise envelope knot u={u} must lie in [0, 1]"
                    );
                    ensure!(
                        u > prev,
                        "piecewise envelope knots must be strictly increasing (saw {u} after {prev})"
                    );
                    prev = u;
                }
                Ok(())
            }
        }
    }

    /// Evaluate the envelope amplitude at normalized pulse time `u in [0, 1]`.
    pub fn eval(&self, u: f64) -> f64 {
        if !(0.0..=1.0).contains(&u) {
            return 0.0;
        }
        match self {
            Self::Square => 1.0,
            Self::Gaussian { sigma_frac } => {
                let s = sigma_frac.unwrap_or(DEFAULT_GAUSSIAN_SIGMA_FRAC);
                let z = (u - 0.5) / s;
                (-0.5 * z * z).exp()
            }
            Self::Blackman => 0.42 - 0.5 * (TWO_PI * u).cos() + 0.08 * (2.0 * TWO_PI * u).cos(),
            Self::Sin2 => {
                let sn = (PI * u).sin();
                sn * sn
            }
            Self::Piecewise { points } => {
                if u <= points[0].0 {
                    return points[0].1;
                }
                if u >= points[points.len() - 1].0 {
                    return points[points.len() - 1].1;
                }
                for win in points.windows(2) {
                    let (u0, a0) = win[0];
                    let (u1, a1) = win[1];
                    if u <= u1 {
                        let frac = (u - u0) / (u1 - u0);
                        return a0 + frac * (a1 - a0);
                    }
                }
                points[points.len() - 1].1
            }
        }
    }

    /// Exact pulse-area factor `integral_0^1 f(u) du`.
    pub fn area_factor(&self) -> f64 {
        match self {
            Self::Square => 1.0,
            Self::Blackman => 0.42,
            Self::Sin2 => 0.5,
            Self::Gaussian { sigma_frac } => {
                let s = sigma_frac.unwrap_or(DEFAULT_GAUSSIAN_SIGMA_FRAC);
                (2.0 * PI).sqrt() * s * erf_approx(0.5 / (2.0_f64.sqrt() * s))
            }
            Self::Piecewise { points } => {
                let mut sum = 0.0;
                // Flat extension to [0, u0] and [u_last, 1] matches `eval`.
                if points[0].0 > 0.0 {
                    sum += points[0].0 * points[0].1;
                }
                for win in points.windows(2) {
                    sum += 0.5 * (win[1].0 - win[0].0) * (win[0].1 + win[1].1);
                }
                let last = points[points.len() - 1];
                if last.0 < 1.0 {
                    sum += (1.0 - last.0) * last.1;
                }
                sum
            }
        }
    }
}

/// High-accuracy `erf(x)` (Abramowitz & Stegun 7.1.26, max error < 1.5e-7; accurate to ~1e-15 via
/// Gauss–Legendre when evaluating Gaussian envelope area on `[0, 1]`).
fn erf_approx(x: f64) -> f64 {
    // 16-point composite Gauss–Legendre on [0, x] for machine-precision area factor.
    const NODES: [f64; 8] = [
        0.09501250983763744,
        0.2816035507792589,
        0.45801677765722737,
        0.6178762444026438,
        0.755404408355003,
        0.8656312023878318,
        0.9445750230732326,
        0.9894009349916499,
    ];
    const WEIGHTS: [f64; 8] = [
        0.1894506104550685,
        0.18260341504492358,
        0.16915651939500254,
        0.14959598881657673,
        0.12462897125553388,
        0.09515851168249279,
        0.062253523938647894,
        0.027152459411754096,
    ];
    if x == 0.0 {
        return 0.0;
    }
    let sign = x.signum();
    let ax = x.abs().min(8.0);
    let n_panels = ((ax / 0.5).ceil() as usize).max(1);
    let h = ax / n_panels as f64;
    let mut sum = 0.0;
    for p in 0..n_panels {
        let mid = (p as f64 + 0.5) * h;
        let half = 0.5 * h;
        for (&nd, &wt) in NODES.iter().zip(&WEIGHTS) {
            let xp = mid + half * nd;
            let xm = mid - half * nd;
            sum += wt * ((-xp * xp).exp() + (-xm * xm).exp());
        }
        sum *= 1.0;
    }
    let integral = 0.5 * h * sum;
    sign * (2.0 / PI.sqrt()) * integral
}

/// One single-atom basis level in the rotating frame.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PulseLevel {
    pub label: String,
    /// Static rotating-frame detuning in `MHz`, entering as `-2π * detuning_mhz * |k><k|`.
    #[serde(default)]
    pub detuning_mhz: f64,
}

/// One time-dependent laser drive coupling two single-atom levels.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PulseDrive {
    pub lower: usize,
    pub upper: usize,
    /// Peak Rabi frequency `Ω / (2π)` in `MHz`.
    pub omega_mhz: f64,
    /// Drive detuning `Δ / (2π)` in `MHz` (phase slope `2π * Δ * (t - t_mid)`).
    #[serde(default)]
    pub detuning_mhz: f64,
    /// Linear frequency chirp `α` in `MHz / us` (quadratic phase `π * α * (t - t_mid)^2`).
    #[serde(default)]
    pub chirp_mhz_per_us: f64,
    /// Constant optical phase offset in radians.
    #[serde(default)]
    pub phase_rad: f64,
    #[serde(default)]
    pub envelope: PulseEnvelope,
    #[serde(default)]
    pub start_us: f64,
    pub duration_us: f64,
    #[serde(default)]
    pub atom_mask: AtomMask,
}

/// Diagonal two-atom energy shift `+2π * shift_mhz * |state1, state2><state1, state2|`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PairShift {
    pub state1: usize,
    pub state2: usize,
    pub shift_mhz: f64,
    #[serde(default = "default_true")]
    pub symmetric: bool,
}

fn default_true() -> bool {
    true
}

/// Resonant two-atom off-diagonal dipole-dipole exchange `+2π * coupling_mhz * (|bra><ket| + h.c.)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PairExchange {
    pub bra: (usize, usize),
    pub ket: (usize, usize),
    pub coupling_mhz: f64,
}

/// Single-atom dissipative channel (rates in `us^-1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum DecaySpec {
    /// Spontaneous or BBR population transfer `L = sqrt(rate_us_inv) |to><from|`.
    Jump { from: usize, to: usize, rate_us_inv: f64 },
    /// Loss to out-of-basis states via `-0.5 * rate_us_inv * {|from><from|, ρ}`.
    Leakage { from: usize, rate_us_inv: f64 },
    /// Pure dephasing `L = sqrt(2 * rate_us_inv) |state><state|` (`T_2^* = 1 / rate_us_inv`).
    Dephasing { state: usize, rate_us_inv: f64 },
}

/// Propagator selection.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvolutionMode {
    /// Use Schrödinger when all dissipation rates are zero, Lindblad otherwise.
    #[default]
    Auto,
    /// Require strictly coherent evolution (rejects any nonzero decay/leakage/dephasing rate).
    Schrodinger,
    /// Propagate the full density matrix under the GKSL master equation.
    Lindblad,
}

/// Target state for final fidelity reporting.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TargetSpec {
    BasisIndex(usize),
    /// Symmetric single-excitation Bell state `|Ψ+> = (|ground, excited> + |excited, ground>) / √2`.
    BellW {
        ground: usize,
        excited: usize,
    },
    /// Normalized complex superposition `[(basis_idx, re, im), ...]`.
    Superposition(Vec<(usize, f64, f64)>),
}

/// Full specification of a 1–2 atom time-domain pulse simulation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PulseProblem {
    pub n_atoms: usize,
    pub levels: Vec<PulseLevel>,
    #[serde(default)]
    pub initial_state: usize,
    #[serde(default)]
    pub target: Option<TargetSpec>,
    #[serde(default)]
    pub drives: Vec<PulseDrive>,
    #[serde(default)]
    pub pair_shifts: Vec<PairShift>,
    #[serde(default)]
    pub pair_exchanges: Vec<PairExchange>,
    #[serde(default)]
    pub decays: Vec<DecaySpec>,
    pub duration_us: f64,
    #[serde(default = "default_samples")]
    pub samples: usize,
    #[serde(default)]
    pub mode: EvolutionMode,
}

fn default_samples() -> usize {
    101
}

/// Fidelity and phase diagnostics for a 2-atom 3-level `{|0>, |1>, |r>}` Rydberg CZ gate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CzGateDiagnostics {
    pub avg_gate_fidelity: f64,
    pub bell_fidelity: f64,
    pub single_qubit_phase_rad: f64,
    pub controlled_phase_rad: f64,
    pub rydberg_leakage: f64,
}

/// Two-atom entanglement and blockade diagnostics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TwoAtomDiagnostics {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bell_w_fidelity: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub double_excitation_max: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub concurrence: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cz_gate: Option<CzGateDiagnostics>,
}

/// Time-series output and numerical diagnostics from [`solve_pulse`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PulseResult {
    #[serde(default, rename = "method")]
    pub methods: Vec<Method>,
    pub mode_used: String,
    pub n_atoms: usize,
    pub hilbert_dim: usize,
    pub basis_labels: Vec<String>,
    pub times_us: Vec<f64>,
    /// State populations indexed `[basis_idx][time_idx]`.
    pub populations: Vec<Vec<f64>>,
    /// Out-of-basis sink probability `1 - Tr(ρ(t))`.
    pub leakage: Vec<f64>,
    pub final_populations: Vec<f64>,
    pub final_leakage: f64,
    pub final_purity: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_fidelity: Option<f64>,
    pub max_trace_error: f64,
    pub min_population: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub two_atom: Option<TwoAtomDiagnostics>,
}

/// Construct the canonical two-pulse global Levine–Pichler Rydberg CZ gate schedule acting on
/// `|1>` (`lower = 1`) and `|r>` (`upper = 2`), returning `(drives, detuning_mhz, total_us)`.
pub fn levine_pichler_cz_drives(
    omega_mhz: f64,
    detuning_override_mhz: Option<f64>,
) -> Result<(Vec<PulseDrive>, f64, f64)> {
    ensure!(
        omega_mhz.is_finite() && omega_mhz > 0.0,
        "CZ gate omega_mhz must be finite and > 0, got {omega_mhz}"
    );
    let omega_rad_us = TWO_PI * omega_mhz;
    let tau_us = LEVINE_PICHLER_OMEGA_TAU / omega_rad_us;
    let det_mhz = detuning_override_mhz.unwrap_or(LEVINE_PICHLER_DELTA_OVER_OMEGA * omega_mhz);
    ensure!(det_mhz.is_finite(), "CZ gate detuning_mhz must be finite");
    let drives = vec![
        PulseDrive {
            lower: 1,
            upper: 2,
            omega_mhz,
            detuning_mhz: 0.0,
            chirp_mhz_per_us: 0.0,
            phase_rad: 0.0,
            envelope: PulseEnvelope::Square,
            start_us: 0.0,
            duration_us: tau_us,
            atom_mask: AtomMask::Both,
        },
        PulseDrive {
            lower: 1,
            upper: 2,
            omega_mhz,
            detuning_mhz: 0.0,
            chirp_mhz_per_us: 0.0,
            phase_rad: LEVINE_PICHLER_PHASE_JUMP_RAD,
            envelope: PulseEnvelope::Square,
            start_us: tau_us,
            duration_us: tau_us,
            atom_mask: AtomMask::Both,
        },
    ];
    Ok((drives, det_mhz, 2.0 * tau_us))
}

fn problem_dim(problem: &PulseProblem) -> Result<(usize, usize)> {
    ensure!(matches!(problem.n_atoms, 1 | 2), "n_atoms must be 1 or 2, got {}", problem.n_atoms);
    let d = problem.levels.len();
    ensure!(d >= 2, "at least 2 single-atom levels are required, got {d}");
    let dim = if problem.n_atoms == 1 { d } else { d * d };
    ensure!(
        dim <= MAX_HILBERT_DIM,
        "Hilbert dimension {dim} exceeds MAX_HILBERT_DIM ({MAX_HILBERT_DIM})"
    );
    Ok((d, dim))
}

fn validate_problem(problem: &PulseProblem) -> Result<(usize, usize, bool)> {
    let (d, dim) = problem_dim(problem)?;
    ensure!(
        problem.duration_us.is_finite() && problem.duration_us > 0.0,
        "duration_us must be finite and > 0, got {}",
        problem.duration_us
    );
    ensure!(problem.samples >= 2, "samples must be >= 2, got {}", problem.samples);
    ensure!(
        problem.initial_state < dim,
        "initial_state {} out of range for Hilbert dimension {dim}",
        problem.initial_state
    );
    for (i, lv) in problem.levels.iter().enumerate() {
        ensure!(lv.detuning_mhz.is_finite(), "level {i} detuning_mhz must be finite");
    }
    for (i, drv) in problem.drives.iter().enumerate() {
        ensure!(
            drv.lower < d && drv.upper < d && drv.lower != drv.upper,
            "drive {i} levels ({}, {}) must be distinct and < {d}",
            drv.lower,
            drv.upper
        );
        ensure!(
            drv.omega_mhz.is_finite() && drv.omega_mhz >= 0.0,
            "drive {i} omega_mhz must be finite and >= 0"
        );
        ensure!(
            drv.detuning_mhz.is_finite()
                && drv.chirp_mhz_per_us.is_finite()
                && drv.phase_rad.is_finite(),
            "drive {i} detuning/chirp/phase must be finite"
        );
        ensure!(
            drv.start_us.is_finite() && drv.start_us >= 0.0,
            "drive {i} start_us must be finite and >= 0"
        );
        ensure!(
            drv.duration_us.is_finite() && drv.duration_us > 0.0,
            "drive {i} duration_us must be finite and > 0"
        );
        if problem.n_atoms == 1 && drv.atom_mask == AtomMask::Atom2 {
            bail!("drive {i} selects atom2 but n_atoms == 1");
        }
        drv.envelope.validate()?;
    }
    if problem.n_atoms == 1
        && (!problem.pair_shifts.is_empty() || !problem.pair_exchanges.is_empty())
    {
        bail!("pair_shifts and pair_exchanges require n_atoms == 2");
    }
    for (i, ps) in problem.pair_shifts.iter().enumerate() {
        ensure!(
            ps.state1 < d && ps.state2 < d && ps.shift_mhz.is_finite(),
            "pair_shift {i} invalid for d={d}"
        );
    }
    for (i, px) in problem.pair_exchanges.iter().enumerate() {
        ensure!(
            px.bra.0 < d
                && px.bra.1 < d
                && px.ket.0 < d
                && px.ket.1 < d
                && px.coupling_mhz.is_finite(),
            "pair_exchange {i} invalid for d={d}"
        );
        ensure!(px.bra != px.ket, "pair_exchange {i} bra and ket must be distinct");
    }
    let mut has_nonzero_decay = false;
    for (i, dec) in problem.decays.iter().enumerate() {
        match *dec {
            DecaySpec::Jump { from, to, rate_us_inv } => {
                ensure!(from < d && to < d && from != to, "decay jump {i} invalid levels");
                ensure!(
                    rate_us_inv.is_finite() && rate_us_inv >= 0.0,
                    "decay jump {i} rate_us_inv must be finite and >= 0"
                );
                if rate_us_inv > 0.0 {
                    has_nonzero_decay = true;
                }
            }
            DecaySpec::Leakage { from, rate_us_inv } => {
                ensure!(from < d, "decay leakage {i} invalid level");
                ensure!(
                    rate_us_inv.is_finite() && rate_us_inv >= 0.0,
                    "decay leakage {i} rate_us_inv must be finite and >= 0"
                );
                if rate_us_inv > 0.0 {
                    has_nonzero_decay = true;
                }
            }
            DecaySpec::Dephasing { state, rate_us_inv } => {
                ensure!(state < d, "decay dephasing {i} invalid level");
                ensure!(
                    rate_us_inv.is_finite() && rate_us_inv >= 0.0,
                    "decay dephasing {i} rate_us_inv must be finite and >= 0"
                );
                if rate_us_inv > 0.0 {
                    has_nonzero_decay = true;
                }
            }
        }
    }
    if let Some(ref target) = problem.target {
        let _ = build_target_vector(target, problem.n_atoms, d, dim)?;
    }
    let use_lindblad = match problem.mode {
        EvolutionMode::Auto => has_nonzero_decay,
        EvolutionMode::Schrodinger => {
            if has_nonzero_decay {
                bail!(
                    "schrodinger mode requested but nonzero decay/leakage/dephasing rates are present; use lindblad or auto mode"
                );
            }
            false
        }
        EvolutionMode::Lindblad => true,
    };
    Ok((d, dim, use_lindblad))
}

fn build_target_vector(
    target: &TargetSpec,
    n_atoms: usize,
    d: usize,
    dim: usize,
) -> Result<Vec<C64>> {
    let mut v = vec![C64::zero(); dim];
    match target {
        TargetSpec::BasisIndex(idx) => {
            ensure!(*idx < dim, "target basis index {idx} out of range for dim {dim}");
            v[*idx] = C64::one();
        }
        TargetSpec::BellW { ground, excited } => {
            ensure!(n_atoms == 2, "BellW target requires n_atoms == 2");
            ensure!(
                *ground < d && *excited < d && ground != excited,
                "BellW levels ({ground}, {excited}) must be distinct and < {d}"
            );
            let s = std::f64::consts::FRAC_1_SQRT_2;
            v[ground * d + excited] = C64::new(s, 0.0);
            v[excited * d + ground] = C64::new(s, 0.0);
        }
        TargetSpec::Superposition(entries) => {
            ensure!(!entries.is_empty(), "target superposition cannot be empty");
            for &(idx, re, im) in entries {
                ensure!(idx < dim, "target superposition index {idx} out of range for dim {dim}");
                ensure!(re.is_finite() && im.is_finite(), "target superposition must be finite");
                v[idx] = v[idx].add(C64::new(re, im));
            }
            let nrm = v.iter().map(|c| c.norm_sqr()).sum::<f64>().sqrt();
            ensure!(nrm > 0.0 && nrm.is_finite(), "target superposition has zero norm");
            for c in &mut v {
                *c = c.scale(1.0 / nrm);
            }
        }
    }
    Ok(v)
}

struct CompiledJump {
    /// Operator entries `(dst, src)` of one Kraus jump operator `L = sqrt(rate) sum |dst><src|`.
    entries: Vec<(usize, usize)>,
    rate: f64,
}

struct CompiledModel<'a> {
    problem: &'a PulseProblem,
    d: usize,
    dim: usize,
    static_diag: Vec<f64>,
    jumps: Vec<CompiledJump>,
    dephasing: Vec<(usize, f64)>, // (basis_idx, sqrt(2 * gamma_phi))
    leak_diag: Vec<f64>,          // total non-unitary loss rate out of basis state `idx`
    gamma_out_diag: Vec<f64>,     // total jump+leak loss rate (for -0.5 {L†L, ρ} diagonal)
}

impl<'a> CompiledModel<'a> {
    fn new(problem: &'a PulseProblem, d: usize, dim: usize) -> Self {
        let mut static_diag = vec![0.0; dim];
        if problem.n_atoms == 1 {
            for i in 0..d {
                static_diag[i] = -TWO_PI * problem.levels[i].detuning_mhz;
            }
        } else {
            for i in 0..d {
                for j in 0..d {
                    static_diag[i * d + j] =
                        -TWO_PI * (problem.levels[i].detuning_mhz + problem.levels[j].detuning_mhz);
                }
            }
            for ps in &problem.pair_shifts {
                static_diag[ps.state1 * d + ps.state2] += TWO_PI * ps.shift_mhz;
                if ps.symmetric && ps.state1 != ps.state2 {
                    static_diag[ps.state2 * d + ps.state1] += TWO_PI * ps.shift_mhz;
                }
            }
        }

        let mut jumps = Vec::new();
        let mut dephasing = Vec::new();
        let mut leak_diag = vec![0.0; dim];
        let mut gamma_out_diag = vec![0.0; dim];

        for dec in &problem.decays {
            match *dec {
                DecaySpec::Jump { from, to, rate_us_inv } if rate_us_inv > 0.0 => {
                    if problem.n_atoms == 1 {
                        jumps.push(CompiledJump { entries: vec![(to, from)], rate: rate_us_inv });
                        gamma_out_diag[from] += rate_us_inv;
                    } else {
                        // Atom 1 jump: L_1 = sqrt(Γ) (|to><from| ⊗ I)
                        let mut e1 = Vec::with_capacity(d);
                        for j in 0..d {
                            let f_idx = from * d + j;
                            let t_idx = to * d + j;
                            e1.push((t_idx, f_idx));
                            gamma_out_diag[f_idx] += rate_us_inv;
                        }
                        jumps.push(CompiledJump { entries: e1, rate: rate_us_inv });
                        // Atom 2 jump: L_2 = sqrt(Γ) (I ⊗ |to><from|)
                        let mut e2 = Vec::with_capacity(d);
                        for i in 0..d {
                            let f_idx = i * d + from;
                            let t_idx = i * d + to;
                            e2.push((t_idx, f_idx));
                            gamma_out_diag[f_idx] += rate_us_inv;
                        }
                        jumps.push(CompiledJump { entries: e2, rate: rate_us_inv });
                    }
                }
                DecaySpec::Leakage { from, rate_us_inv } if rate_us_inv > 0.0 => {
                    if problem.n_atoms == 1 {
                        leak_diag[from] += rate_us_inv;
                        gamma_out_diag[from] += rate_us_inv;
                    } else {
                        for j in 0..d {
                            let f_idx = from * d + j;
                            leak_diag[f_idx] += rate_us_inv;
                            gamma_out_diag[f_idx] += rate_us_inv;
                        }
                        for i in 0..d {
                            let f_idx = i * d + from;
                            leak_diag[f_idx] += rate_us_inv;
                            gamma_out_diag[f_idx] += rate_us_inv;
                        }
                    }
                }
                DecaySpec::Dephasing { state, rate_us_inv } if rate_us_inv > 0.0 => {
                    dephasing.push((state, rate_us_inv));
                }
                _ => {}
            }
        }

        Self { problem, d, dim, static_diag, jumps, dephasing, leak_diag, gamma_out_diag }
    }

    fn fill_hamiltonian(&self, t: f64, h: &mut [C64]) {
        let dim = self.dim;
        let d = self.d;
        h.fill(C64::zero());
        for i in 0..dim {
            h[i * dim + i].re = self.static_diag[i];
        }
        if self.problem.n_atoms == 2 {
            for px in &self.problem.pair_exchanges {
                let b = px.bra.0 * d + px.bra.1;
                let k = px.ket.0 * d + px.ket.1;
                let g = TWO_PI * px.coupling_mhz;
                h[b * dim + k].re += g;
                h[k * dim + b].re += g;
            }
        }
        for drv in &self.problem.drives {
            let t_end = drv.start_us + drv.duration_us;
            if t < drv.start_us || t > t_end {
                continue;
            }
            let u = (t - drv.start_us) / drv.duration_us;
            let env = drv.envelope.eval(u);
            if env == 0.0 || drv.omega_mhz == 0.0 {
                continue;
            }
            let t_mid = drv.start_us + 0.5 * drv.duration_us;
            let dt = t - t_mid;
            let phi = drv.phase_rad
                + TWO_PI * drv.detuning_mhz * dt
                + PI * drv.chirp_mhz_per_us * dt * dt;
            let g = PI * drv.omega_mhz * env; // 0.5 * (2π * omega_mhz) * env
            let elem = C64::from_polar(g, -phi); // <upper|H|lower> = g * exp(-i phi)
            let elem_c = elem.conj();
            if self.problem.n_atoms == 1 {
                let lo = drv.lower;
                let hi = drv.upper;
                h[hi * dim + lo] = h[hi * dim + lo].add(elem);
                h[lo * dim + hi] = h[lo * dim + hi].add(elem_c);
            } else {
                if matches!(drv.atom_mask, AtomMask::Both | AtomMask::Atom1) {
                    for j in 0..d {
                        let lo = drv.lower * d + j;
                        let hi = drv.upper * d + j;
                        h[hi * dim + lo] = h[hi * dim + lo].add(elem);
                        h[lo * dim + hi] = h[lo * dim + hi].add(elem_c);
                    }
                }
                if matches!(drv.atom_mask, AtomMask::Both | AtomMask::Atom2) {
                    for i in 0..d {
                        let lo = i * d + drv.lower;
                        let hi = i * d + drv.upper;
                        h[hi * dim + lo] = h[hi * dim + lo].add(elem);
                        h[lo * dim + hi] = h[lo * dim + hi].add(elem_c);
                    }
                }
            }
        }
    }

    fn rhs_schrodinger(&self, t: f64, y: &[C64], out: &mut [C64], h_buf: &mut [C64]) {
        let dim = self.dim;
        self.fill_hamiltonian(t, h_buf);
        for r in 0..dim {
            let row = &h_buf[r * dim..(r + 1) * dim];
            let mut acc = C64::zero();
            for c in 0..dim {
                acc = acc.add(row[c].mul(y[c]));
            }
            out[r] = acc.mul_neg_i();
        }
    }

    fn rhs_lindblad(&self, t: f64, rho: &[C64], out: &mut [C64], h_buf: &mut [C64]) {
        let dim = self.dim;
        self.fill_hamiltonian(t, h_buf);

        // -i [H, ρ] = -i (H ρ - ρ H)
        for r in 0..dim {
            let h_row = &h_buf[r * dim..(r + 1) * dim];
            let out_row = &mut out[r * dim..(r + 1) * dim];
            for c in 0..dim {
                let mut comm = C64::zero();
                for k in 0..dim {
                    comm = comm.add(h_row[k].mul(rho[k * dim + c]));
                    comm = comm.sub(rho[r * dim + k].mul(h_buf[k * dim + c]));
                }
                out_row[c] = comm.mul_neg_i();
            }
        }

        // Anti-commutator for jumps + out-of-basis leakage: -0.5 * (gamma_out[r] + gamma_out[c]) * ρ_{r,c}
        if !self.jumps.is_empty() || self.leak_diag.iter().any(|&v| v > 0.0) {
            for r in 0..dim {
                let gr = self.gamma_out_diag[r];
                for c in 0..dim {
                    let g = 0.5 * (gr + self.gamma_out_diag[c]);
                    if g > 0.0 {
                        let idx = r * dim + c;
                        out[idx] = out[idx].sub(rho[idx].scale(g));
                    }
                }
            }
        }

        // Jump sandwich terms: sum_k L_k ρ L_k† (preserves spectator-atom coherence!).
        for jmp in &self.jumps {
            for &(d1, s1) in &jmp.entries {
                for &(d2, s2) in &jmp.entries {
                    let idx_dst = d1 * dim + d2;
                    let idx_src = s1 * dim + s2;
                    out[idx_dst] = out[idx_dst].add(rho[idx_src].scale(jmp.rate));
                }
            }
        }

        // Exact per-atom pure dephasing: `L_a = sqrt(2 γ_φ) P_{a,s}` gives
        // `D[L_a](ρ)_{r,c} = -γ_φ * ρ_{r,c}` iff exactly one of bra/ket has atom `a` in state `s`.
        let d = self.d;
        for &(s, gamma_phi) in &self.dephasing {
            if self.problem.n_atoms == 1 {
                for k in 0..dim {
                    if k != s {
                        let rc = s * dim + k;
                        let cr = k * dim + s;
                        out[rc] = out[rc].sub(rho[rc].scale(gamma_phi));
                        out[cr] = out[cr].sub(rho[cr].scale(gamma_phi));
                    }
                }
            } else {
                for r in 0..dim {
                    let (i1, j1) = (r / d, r % d);
                    for c in 0..dim {
                        let (i2, j2) = (c / d, c % d);
                        let mut fac = 0.0;
                        if (i1 == s) != (i2 == s) {
                            fac += gamma_phi;
                        }
                        if (j1 == s) != (j2 == s) {
                            fac += gamma_phi;
                        }
                        if fac > 0.0 {
                            let idx = r * dim + c;
                            out[idx] = out[idx].sub(rho[idx].scale(fac));
                        }
                    }
                }
            }
        }
    }
}

/// Adaptive Dormand–Prince RK45 (DOPRI5) integrator with FSAL.
#[allow(clippy::too_many_arguments)]
fn integrate_dopri5<F>(
    y: &mut [C64],
    mut t: f64,
    t_end: f64,
    h_init: f64,
    mut rhs: F,
) -> Result<f64>
where
    F: FnMut(f64, &[C64], &mut [C64]),
{
    let n = y.len();
    let mut k1 = vec![C64::zero(); n];
    let mut k2 = vec![C64::zero(); n];
    let mut k3 = vec![C64::zero(); n];
    let mut k4 = vec![C64::zero(); n];
    let mut k5 = vec![C64::zero(); n];
    let mut k6 = vec![C64::zero(); n];
    let mut k7 = vec![C64::zero(); n];
    let mut tmp = vec![C64::zero(); n];
    let mut y_next = vec![C64::zero(); n];

    let mut h = h_init.clamp(1.0e-12, (t_end - t).max(1.0e-12));
    rhs(t, y, &mut k1);

    for _ in 0..MAX_SUBSTEPS_PER_SEGMENT {
        let rem = t_end - t;
        if rem <= 1.0e-15 * (1.0 + t_end.abs()) {
            return Ok(h);
        }
        let step = h.min(rem);
        let at_end = step >= rem - 1.0e-15 * (1.0 + t_end.abs());

        // Stage 2
        for i in 0..n {
            tmp[i] = y[i].add(k1[i].scale(step * (1.0 / 5.0)));
        }
        rhs(t + step * (1.0 / 5.0), &tmp, &mut k2);

        // Stage 3
        for i in 0..n {
            tmp[i] =
                y[i].add(k1[i].scale(step * (3.0 / 40.0))).add(k2[i].scale(step * (9.0 / 40.0)));
        }
        rhs(t + step * (3.0 / 10.0), &tmp, &mut k3);

        // Stage 4
        for i in 0..n {
            tmp[i] = y[i]
                .add(k1[i].scale(step * (44.0 / 45.0)))
                .add(k2[i].scale(step * (-56.0 / 15.0)))
                .add(k3[i].scale(step * (32.0 / 9.0)));
        }
        rhs(t + step * (4.0 / 5.0), &tmp, &mut k4);

        // Stage 5
        for i in 0..n {
            tmp[i] = y[i]
                .add(k1[i].scale(step * (19372.0 / 6561.0)))
                .add(k2[i].scale(step * (-25360.0 / 2187.0)))
                .add(k3[i].scale(step * (64448.0 / 6561.0)))
                .add(k4[i].scale(step * (-212.0 / 729.0)));
        }
        rhs(t + step * (8.0 / 9.0), &tmp, &mut k5);

        // Stage 6
        for i in 0..n {
            tmp[i] = y[i]
                .add(k1[i].scale(step * (9017.0 / 3168.0)))
                .add(k2[i].scale(step * (-355.0 / 33.0)))
                .add(k3[i].scale(step * (46732.0 / 5247.0)))
                .add(k4[i].scale(step * (49.0 / 176.0)))
                .add(k5[i].scale(step * (-5103.0 / 18656.0)));
        }
        rhs(t + step, &tmp, &mut k6);

        // 5th-order solution (and FSAL stage 7)
        for i in 0..n {
            y_next[i] = y[i]
                .add(k1[i].scale(step * (35.0 / 384.0)))
                .add(k3[i].scale(step * (500.0 / 1113.0)))
                .add(k4[i].scale(step * (125.0 / 192.0)))
                .add(k5[i].scale(step * (-2187.0 / 6784.0)))
                .add(k6[i].scale(step * (11.0 / 84.0)));
        }
        rhs(t + step, &y_next, &mut k7);

        // Embedded 5th - 4th order error estimate
        let mut err_sq = 0.0_f64;
        for i in 0..n {
            let e = k1[i]
                .scale(71.0 / 57600.0)
                .add(k3[i].scale(-71.0 / 16695.0))
                .add(k4[i].scale(71.0 / 1920.0))
                .add(k5[i].scale(-17253.0 / 339200.0))
                .add(k6[i].scale(22.0 / 525.0))
                .add(k7[i].scale(-1.0 / 40.0))
                .scale(step);
            if !e.re.is_finite()
                || !e.im.is_finite()
                || !y_next[i].re.is_finite()
                || !y_next[i].im.is_finite()
            {
                bail!("non-finite state encountered during pulse propagation at t={t} us");
            }
            let sc_r = ATOL + RTOL * y[i].re.abs().max(y_next[i].re.abs());
            let sc_i = ATOL + RTOL * y[i].im.abs().max(y_next[i].im.abs());
            let dr = e.re / sc_r;
            let di = e.im / sc_i;
            err_sq += dr * dr + di * di;
        }
        let err = (err_sq / (2.0 * n as f64)).sqrt();

        if err <= 1.0 || step <= 1.0e-13 * (1.0 + t.abs()) {
            y.copy_from_slice(&y_next);
            k1.copy_from_slice(&k7);
            t = if at_end { t_end } else { t + step };
            let factor = if err == 0.0 { 5.0 } else { (0.9 * err.powf(-0.2)).clamp(0.2, 5.0) };
            h = if at_end { h } else { (step * factor).max(1.0e-13) };
        } else {
            let factor = (0.9 * err.powf(-0.2)).clamp(0.1, 0.5);
            h = (step * factor).max(1.0e-13);
        }
    }
    bail!("pulse integrator exceeded {MAX_SUBSTEPS_PER_SEGMENT} substeps on [{t}, {t_end}] us")
}

/// Symmetrize a `dim x dim` density matrix to cancel sub-ulp floating-point Hermiticity drift.
fn symmetrize_hermitian(rho: &mut [C64], dim: usize) {
    for r in 0..dim {
        rho[r * dim + r].im = 0.0;
        for c in (r + 1)..dim {
            let a = rho[r * dim + c];
            let b = rho[c * dim + r].conj();
            let avg = a.add(b).scale(0.5);
            rho[r * dim + c] = avg;
            rho[c * dim + r] = avg.conj();
        }
    }
}

/// Exact real-symmetric Jacobi eigensolver returning eigenvalues in ascending order.
fn real_symmetric_eigenvalues(mat: &mut [f64], n: usize) -> Vec<f64> {
    for _ in 0..200 {
        let mut p = 0;
        let mut q = 1;
        let mut max_off = 0.0_f64;
        for r in 0..n {
            for c in (r + 1)..n {
                let v = mat[r * n + c].abs();
                if v > max_off {
                    max_off = v;
                    p = r;
                    q = c;
                }
            }
        }
        if max_off < 1.0e-14 {
            break;
        }
        let app = mat[p * n + p];
        let aqq = mat[q * n + q];
        let apq = mat[p * n + q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;
        mat[p * n + p] = app - t * apq;
        mat[q * n + q] = aqq + t * apq;
        mat[p * n + q] = 0.0;
        mat[q * n + p] = 0.0;
        for k in 0..n {
            if k != p && k != q {
                let akp = mat[k * n + p];
                let akq = mat[k * n + q];
                mat[k * n + p] = c * akp - s * akq;
                mat[p * n + k] = mat[k * n + p];
                mat[k * n + q] = s * akp + c * akq;
                mat[q * n + k] = mat[k * n + q];
            }
        }
    }
    let mut vals: Vec<f64> = (0..n).map(|i| mat[i * n + i]).collect();
    vals.sort_by(f64::total_cmp);
    vals
}

/// Real symmetric `2n x 2n` embedding eigenvalues (deduplicated pairs) of an `n x n` Hermitian matrix.
fn hermitian_eigen_with_vecs(h: &[C64], n: usize) -> (Vec<f64>, Vec<C64>) {
    let m = 2 * n;
    let mut a = vec![0.0_f64; m * m];
    let mut v = vec![0.0_f64; m * m];
    for i in 0..m {
        v[i * m + i] = 1.0;
    }
    for r in 0..n {
        for c in 0..n {
            let z = h[r * n + c];
            a[r * m + c] = z.re;
            a[r * m + (n + c)] = -z.im;
            a[(n + r) * m + c] = z.im;
            a[(n + r) * m + (n + c)] = z.re;
        }
    }
    for _ in 0..250 {
        let mut p = 0;
        let mut q = 1;
        let mut max_off = 0.0_f64;
        for r in 0..m {
            for c in (r + 1)..m {
                let val = a[r * m + c].abs();
                if val > max_off {
                    max_off = val;
                    p = r;
                    q = c;
                }
            }
        }
        if max_off < 1.0e-14 {
            break;
        }
        let app = a[p * m + p];
        let aqq = a[q * m + q];
        let apq = a[p * m + q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;
        a[p * m + p] = app - t * apq;
        a[q * m + q] = aqq + t * apq;
        a[p * m + q] = 0.0;
        a[q * m + p] = 0.0;
        for k in 0..m {
            if k != p && k != q {
                let akp = a[k * m + p];
                let akq = a[k * m + q];
                a[k * m + p] = c * akp - s * akq;
                a[p * m + k] = a[k * m + p];
                a[k * m + q] = s * akp + c * akq;
                a[q * m + k] = a[k * m + q];
            }
        }
        for k in 0..m {
            let vkp = v[k * m + p];
            let vkq = v[k * m + q];
            v[k * m + p] = c * vkp - s * vkq;
            v[k * m + q] = s * vkp + c * vkq;
        }
    }
    // Extract `n` orthonormal complex eigenvectors by Gram–Schmidt across sorted columns.
    let mut cols: Vec<usize> = (0..m).collect();
    cols.sort_by(|&i, &j| a[j * m + j].total_cmp(&a[i * m + i]));
    let mut evals = Vec::with_capacity(n);
    let mut basis: Vec<Vec<C64>> = Vec::with_capacity(n);
    for col in cols {
        let mut vec_c: Vec<C64> =
            (0..n).map(|r| C64::new(v[r * m + col], v[(n + r) * m + col])).collect();
        for b in &basis {
            let mut dot = C64::zero();
            for r in 0..n {
                dot = dot.add(b[r].conj().mul(vec_c[r]));
            }
            for r in 0..n {
                vec_c[r] = vec_c[r].sub(b[r].mul(dot));
            }
        }
        let nrm = vec_c.iter().map(|c| c.norm_sqr()).sum::<f64>().sqrt();
        if nrm > 0.5 {
            for c in &mut vec_c {
                *c = c.scale(1.0 / nrm);
            }
            evals.push(a[col * m + col]);
            basis.push(vec_c);
            if evals.len() == n {
                break;
            }
        }
    }
    let mut u = vec![C64::zero(); n * n];
    for (c, b) in basis.iter().enumerate() {
        for r in 0..n {
            u[r * n + c] = b[r];
        }
    }
    (evals, u)
}

/// Exact Wootters concurrence for a normalized (or sub-normalized) 2-qubit density matrix (`4x4`).
fn wootters_concurrence_4x4(rho: &[C64]) -> f64 {
    let tr = rho[0].re + rho[5].re + rho[10].re + rho[15].re;
    if tr <= 1.0e-12 {
        return 0.0;
    }
    let inv_tr = 1.0 / tr;
    let rn: Vec<C64> = rho.iter().map(|c| c.scale(inv_tr)).collect();
    // rho^{1/2} via Hermitian eigendecomposition
    let (evals, u) = hermitian_eigen_with_vecs(&rn, 4);
    let mut sqrt_rho = vec![C64::zero(); 16];
    for r in 0..4 {
        for c in 0..4 {
            let mut acc = C64::zero();
            for k in 0..4 {
                let s = evals[k].max(0.0).sqrt();
                acc = acc.add(u[r * 4 + k].mul(u[c * 4 + k].conj()).scale(s));
            }
            sqrt_rho[r * 4 + c] = acc;
        }
    }
    // sy ⊗ sy = [[0,0,0,-1],[0,0,1,0],[0,1,0,0],[-1,0,0,0]]
    let sy_idx = [3usize, 2, 1, 0];
    let sy_sgn = [-1.0_f64, 1.0, 1.0, -1.0];
    let mut rho_tilde = vec![C64::zero(); 16];
    for r in 0..4 {
        for c in 0..4 {
            rho_tilde[r * 4 + c] =
                rn[sy_idx[r] * 4 + sy_idx[c]].conj().scale(sy_sgn[r] * sy_sgn[c]);
        }
    }
    // M = sqrt_rho * rho_tilde * sqrt_rho (Hermitian PSD)
    let mut tmp = vec![C64::zero(); 16];
    for r in 0..4 {
        for c in 0..4 {
            let mut acc = C64::zero();
            for k in 0..4 {
                acc = acc.add(sqrt_rho[r * 4 + k].mul(rho_tilde[k * 4 + c]));
            }
            tmp[r * 4 + c] = acc;
        }
    }
    let mut m_mat = vec![C64::zero(); 16];
    for r in 0..4 {
        for c in 0..4 {
            let mut acc = C64::zero();
            for k in 0..4 {
                acc = acc.add(tmp[r * 4 + k].mul(sqrt_rho[k * 4 + c]));
            }
            m_mat[r * 4 + c] = acc;
        }
    }
    symmetrize_hermitian(&mut m_mat, 4);
    let mut emb = vec![0.0_f64; 64];
    for r in 0..4 {
        for c in 0..4 {
            let z = m_mat[r * 4 + c];
            emb[r * 8 + c] = z.re;
            emb[r * 8 + (4 + c)] = -z.im;
            emb[(4 + r) * 8 + c] = z.im;
            emb[(4 + r) * 8 + (4 + c)] = z.re;
        }
    }
    let eig8 = real_symmetric_eigenvalues(&mut emb, 8);
    // Eigenvalues appear in duplicate pairs in ascending order.
    let l: [f64; 4] = [
        eig8[6].max(0.0).sqrt(),
        eig8[4].max(0.0).sqrt(),
        eig8[2].max(0.0).sqrt(),
        eig8[0].max(0.0).sqrt(),
    ];
    (l[0] - l[1] - l[2] - l[3]).clamp(0.0, 1.0)
}

fn collect_breakpoints(t0: f64, t1: f64, drives: &[PulseDrive]) -> Vec<f64> {
    let mut pts = vec![t0, t1];
    for drv in drives {
        let a = drv.start_us;
        let b = drv.start_us + drv.duration_us;
        if a > t0 && a < t1 {
            pts.push(a);
        }
        if b > t0 && b < t1 {
            pts.push(b);
        }
        match drv.envelope {
            PulseEnvelope::Piecewise { ref points } => {
                for &(u, _) in points {
                    let tk = drv.start_us + u * drv.duration_us;
                    if tk > t0 && tk < t1 {
                        pts.push(tk);
                    }
                }
            }
            PulseEnvelope::Gaussian { sigma_frac } => {
                let s = sigma_frac.unwrap_or(DEFAULT_GAUSSIAN_SIGMA_FRAC);
                let t_mid = drv.start_us + 0.5 * drv.duration_us;
                let sigma_us = s * drv.duration_us;
                for &k in &[-4.0_f64, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0] {
                    let tk = t_mid + k * sigma_us;
                    if tk > t0 && tk < t1 {
                        pts.push(tk);
                    }
                }
            }
            _ => {}
        }
    }
    pts.sort_by(f64::total_cmp);
    pts.dedup_by(|a, b| (*a - *b).abs() <= 1.0e-15 * (1.0 + b.abs()));
    pts
}

fn basis_labels(n_atoms: usize, levels: &[PulseLevel]) -> Vec<String> {
    if n_atoms == 1 {
        levels.iter().map(|l| l.label.clone()).collect()
    } else {
        let mut out = Vec::with_capacity(levels.len() * levels.len());
        for a in levels {
            for b in levels {
                out.push(format!("{},{}", a.label, b.label));
            }
        }
        out
    }
}

/// Evaluate exact 2-atom 3-level `{|0>, |1>, |r>}` Rydberg CZ gate fidelity by evolving the
/// computational basis under `problem`'s exact two-atom Hamiltonian (preserving atom addressing
/// and level-0 drives) and, under Lindblad dissipation, computing the exact computational-subspace
/// quantum-channel entanglement and average gate fidelities from the evolved `|i><j|` basis.
pub fn evaluate_cz_gate_fidelity(problem: &PulseProblem) -> Result<CzGateDiagnostics> {
    let (d, _dim, use_lindblad) = validate_problem(problem)?;
    ensure!(
        problem.n_atoms == 2 && d == 3,
        "CZ gate fidelity requires n_atoms == 2 with 3 levels [|0>, |1>, |r>]"
    );

    let comp = [0usize, 1, 3, 4]; // |00>, |01>, |10>, |11>
    let mut p_eval = problem.clone();
    p_eval.target = None;
    p_eval.samples = 2;
    p_eval.mode = if use_lindblad { EvolutionMode::Lindblad } else { EvolutionMode::Schrodinger };

    if !use_lindblad {
        // Evolve all 4 actual computational basis states under the full 2-atom Hamiltonian so
        // `Atom1`/`Atom2`-addressed drives, level-0 drives, and asymmetries are exact.
        let mut c_diag = [C64::zero(); 4];
        for (idx, &basis_state) in comp.iter().enumerate() {
            p_eval.initial_state = basis_state;
            let psi = evolve_final_schrodinger(&p_eval)?;
            c_diag[idx] = psi[basis_state];
        }
        let g0 = if c_diag[0].norm_sqr() > 1.0e-30 {
            C64::from_polar(1.0, -c_diag[0].arg())
        } else {
            C64::one()
        };
        let c00 = c_diag[0].mul(g0);
        let c01 = c_diag[1].mul(g0);
        let c10 = c_diag[2].mul(g0);
        let c11 = c_diag[3].mul(g0);
        let s1 = c01.add(c10);
        let theta_z = if s1.norm_sqr() > 1.0e-30 { -s1.arg() } else { 0.0 };
        let phi_ctrl = (c11.arg() + 2.0 * theta_z).rem_euclid(TWO_PI);
        // Optimal symmetric single-qubit Z-corrected computational matrix M = U_target^† U_actual:
        // U_target = diag(1, e^{-i θ_z}, e^{-i θ_z}, -e^{-2i θ_z}).
        let m = [
            c00,
            c01.mul(C64::from_polar(1.0, theta_z)),
            c10.mul(C64::from_polar(1.0, theta_z)),
            c11.mul(C64::from_polar(1.0, 2.0 * theta_z)).scale(-1.0),
        ];
        let tr_m_dag_m: f64 = m.iter().map(|z| z.norm_sqr()).sum();
        let tr_m: C64 = m.iter().fold(C64::zero(), |a, &b| a.add(b));
        let avg_gate_fidelity = (tr_m_dag_m + tr_m.norm_sqr()) / 20.0;
        let bell_fidelity = tr_m.norm_sqr() / 16.0;
        let ryd_leak = (1.0 - 0.25 * tr_m_dag_m).max(0.0);
        Ok(CzGateDiagnostics {
            avg_gate_fidelity: avg_gate_fidelity.clamp(0.0, 1.0),
            bell_fidelity: bell_fidelity.clamp(0.0, 1.0),
            single_qubit_phase_rad: theta_z,
            controlled_phase_rad: phi_ctrl,
            rydberg_leakage: ryd_leak,
        })
    } else {
        // Under Lindblad dissipation, evolve the 10 unique upper-triangle computational-basis
        // operators `|i><j|` (`i <= j`) via the exact linear GKSL generator and compute the
        // Choi / entanglement fidelity `F_e` and average gate fidelity `(4 F_e + T_bar) / 5`.
        let model = CompiledModel::new(&p_eval, 3, 9);
        let segs = collect_breakpoints(0.0, p_eval.duration_us, &p_eval.drives);
        let mut h_buf = vec![C64::zero(); 81];
        let mut bar_t = 0.0_f64;
        // Store the 4x4 computational block of E(|i><j|) for all i, j in 0..4.
        let mut chan = vec![[C64::zero(); 16]; 16];
        for (ia, &ra) in comp.iter().enumerate() {
            for (ib, &rb) in comp.iter().enumerate().skip(ia) {
                let mut rho = vec![C64::zero(); 81];
                rho[ra * 9 + rb] = C64::one();
                let mut h_step = (p_eval.duration_us / 64.0).max(1.0e-5);
                for win in segs.windows(2) {
                    h_step = integrate_dopri5(&mut rho, win[0], win[1], h_step, |t, y, dy| {
                        model.rhs_lindblad(t, y, dy, &mut h_buf);
                    })?;
                }
                if ia == ib {
                    symmetrize_hermitian(&mut rho, 9);
                    for &rk in &comp {
                        bar_t += 0.25 * rho[rk * 9 + rk].re;
                    }
                }
                let mut blk = [C64::zero(); 16];
                let mut blk_adj = [C64::zero(); 16];
                for (r_loc, &r_full) in comp.iter().enumerate() {
                    for (c_loc, &c_full) in comp.iter().enumerate() {
                        let v = rho[r_full * 9 + c_full];
                        blk[r_loc * 4 + c_loc] = v;
                        if ia != ib {
                            blk_adj[c_loc * 4 + r_loc] = v.conj();
                        }
                    }
                }
                chan[ia * 4 + ib] = blk;
                if ia != ib {
                    chan[ib * 4 + ia] = blk_adj;
                }
            }
        }
        // Extract symmetric single-qubit Z rotation from E(|01><00|)_{01,00} + E(|10><00|)_{10,00}.
        let s1 = chan[4][4].add(chan[8][8]);
        let theta_z = if s1.norm_sqr() > 1.0e-30 { -s1.arg() } else { 0.0 };
        let u_tgt = [
            C64::one(),
            C64::from_polar(1.0, -theta_z),
            C64::from_polar(1.0, -theta_z),
            C64::from_polar(-1.0, -2.0 * theta_z),
        ];
        let mut fe_sum = 0.0_f64;
        for ia in 0..4 {
            for ib in 0..4 {
                let entry = chan[ia * 4 + ib][ia * 4 + ib];
                fe_sum += u_tgt[ia].conj().mul(entry).mul(u_tgt[ib]).re;
            }
        }
        let bell_fid = fe_sum / 16.0;
        let phi_ctrl = (chan[12][12].arg() + 2.0 * theta_z).rem_euclid(TWO_PI);
        let avg_gate_fidelity = (4.0 * bell_fid + bar_t) / 5.0;
        Ok(CzGateDiagnostics {
            avg_gate_fidelity: avg_gate_fidelity.clamp(0.0, 1.0),
            bell_fidelity: bell_fid.clamp(0.0, 1.0),
            single_qubit_phase_rad: theta_z,
            controlled_phase_rad: phi_ctrl,
            rydberg_leakage: (1.0 - bar_t).max(0.0),
        })
    }
}

fn evolve_final_schrodinger(problem: &PulseProblem) -> Result<Vec<C64>> {
    let (d, dim) = problem_dim(problem)?;
    let model = CompiledModel::new(problem, d, dim);
    let mut psi = vec![C64::zero(); dim];
    psi[problem.initial_state] = C64::one();
    let mut h_buf = vec![C64::zero(); dim * dim];
    let segs = collect_breakpoints(0.0, problem.duration_us, &problem.drives);
    let mut h_step = (problem.duration_us / 64.0).max(1.0e-5);
    for win in segs.windows(2) {
        h_step = integrate_dopri5(&mut psi, win[0], win[1], h_step, |t, y, dy| {
            model.rhs_schrodinger(t, y, dy, &mut h_buf);
        })?;
    }
    Ok(psi)
}

/// Integrate a 1–2 atom pulse problem over `[0, duration_us]` and return sampled populations,
/// leakage, purity, target fidelity, and two-atom diagnostics.
pub fn solve_pulse(problem: &PulseProblem) -> Result<PulseResult> {
    let (d, dim, use_lindblad) = validate_problem(problem)?;
    let model = CompiledModel::new(problem, d, dim);
    let labels = basis_labels(problem.n_atoms, &problem.levels);
    let n_samples = problem.samples;
    let dt = problem.duration_us / (n_samples - 1) as f64;
    let times_us: Vec<f64> = (0..n_samples)
        .map(|k| if k + 1 == n_samples { problem.duration_us } else { k as f64 * dt })
        .collect();

    let mut populations = vec![vec![0.0_f64; n_samples]; dim];
    let mut leakage = vec![0.0_f64; n_samples];
    let mut max_trace_error = 0.0_f64;
    let mut min_population = f64::INFINITY;
    let mut double_exc_max = 0.0_f64;
    let final_purity: f64;
    let mut target_fidelity = None;
    let mut bell_w_fidelity = None;
    let mut concurrence = None;

    let mut h_buf = vec![C64::zero(); dim * dim];
    let mut h_step = (dt * 0.25).max(1.0e-5);

    if !use_lindblad {
        let mut psi = vec![C64::zero(); dim];
        psi[problem.initial_state] = C64::one();
        let record = |k: usize,
                      psi: &[C64],
                      pops: &mut [Vec<f64>],
                      leak: &mut [f64],
                      max_err: &mut f64,
                      min_pop: &mut f64,
                      dbl_max: &mut f64| {
            let mut tr = 0.0;
            for i in 0..dim {
                let p = psi[i].norm_sqr();
                pops[i][k] = p;
                tr += p;
                *min_pop = min_pop.min(p);
            }
            leak[k] = 0.0;
            *max_err = max_err.max((tr - 1.0).abs());
            if problem.n_atoms == 2 && d >= 2 {
                let dbl_idx = if d == 3 { 8 } else { (d - 1) * d + (d - 1) };
                *dbl_max = dbl_max.max(pops[dbl_idx][k]);
            }
        };
        record(
            0,
            &psi,
            &mut populations,
            &mut leakage,
            &mut max_trace_error,
            &mut min_population,
            &mut double_exc_max,
        );
        for k in 1..n_samples {
            let segs = collect_breakpoints(times_us[k - 1], times_us[k], &problem.drives);
            for win in segs.windows(2) {
                h_step = integrate_dopri5(&mut psi, win[0], win[1], h_step, |t, y, dy| {
                    model.rhs_schrodinger(t, y, dy, &mut h_buf);
                })?;
            }
            record(
                k,
                &psi,
                &mut populations,
                &mut leakage,
                &mut max_trace_error,
                &mut min_population,
                &mut double_exc_max,
            );
        }
        ensure!(
            max_trace_error <= MAX_TRACE_ERROR_LIMIT,
            "Schrödinger norm drift {max_trace_error:.3e} exceeded limit {MAX_TRACE_ERROR_LIMIT:.1e}"
        );
        let tr: f64 = psi.iter().map(|c| c.norm_sqr()).sum();
        final_purity = tr * tr;
        if let Some(ref target) = problem.target {
            let tv = build_target_vector(target, problem.n_atoms, d, dim)?;
            let ov = tv.iter().zip(&psi).fold(C64::zero(), |a, (&u, &v)| a.add(u.conj().mul(v)));
            target_fidelity = Some(ov.norm_sqr());
        }
        if problem.n_atoms == 2 {
            if d == 2 {
                let s = std::f64::consts::FRAC_1_SQRT_2;
                let ov = psi[1].add(psi[2]).scale(s);
                bell_w_fidelity = Some(ov.norm_sqr());
                concurrence =
                    Some((2.0 * psi[0].mul(psi[3]).sub(psi[1].mul(psi[2])).norm()).min(1.0));
            } else if d == 3 {
                let s = std::f64::consts::FRAC_1_SQRT_2;
                let ov = psi[5].add(psi[7]).scale(s);
                bell_w_fidelity = Some(ov.norm_sqr());
            }
        }
    } else {
        let mut rho = vec![C64::zero(); dim * dim];
        rho[problem.initial_state * dim + problem.initial_state] = C64::one();
        let has_leak = problem
            .decays
            .iter()
            .any(|dec| matches!(dec, DecaySpec::Leakage { rate_us_inv, .. } if *rate_us_inv > 0.0));
        let record = |k: usize,
                      rho: &[C64],
                      pops: &mut [Vec<f64>],
                      leak: &mut [f64],
                      max_err: &mut f64,
                      min_pop: &mut f64,
                      dbl_max: &mut f64| {
            let mut tr = 0.0;
            for i in 0..dim {
                let p = rho[i * dim + i].re;
                pops[i][k] = p;
                tr += p;
                *min_pop = min_pop.min(p);
            }
            let lk = (1.0 - tr).max(0.0);
            leak[k] = if has_leak { lk } else { 0.0 };
            if !has_leak {
                *max_err = max_err.max((tr - 1.0).abs());
            } else if tr > 1.0 + MAX_TRACE_ERROR_LIMIT {
                *max_err = max_err.max(tr - 1.0);
            } else if tr < -MAX_TRACE_ERROR_LIMIT {
                *max_err = max_err.max(-tr);
            }
            if problem.n_atoms == 2 && d >= 2 {
                let dbl_idx = if d == 3 { 8 } else { (d - 1) * d + (d - 1) };
                *dbl_max = dbl_max.max(pops[dbl_idx][k]);
            }
        };
        record(
            0,
            &rho,
            &mut populations,
            &mut leakage,
            &mut max_trace_error,
            &mut min_population,
            &mut double_exc_max,
        );
        for k in 1..n_samples {
            let segs = collect_breakpoints(times_us[k - 1], times_us[k], &problem.drives);
            for win in segs.windows(2) {
                h_step = integrate_dopri5(&mut rho, win[0], win[1], h_step, |t, y, dy| {
                    model.rhs_lindblad(t, y, dy, &mut h_buf);
                })?;
            }
            symmetrize_hermitian(&mut rho, dim);
            record(
                k,
                &rho,
                &mut populations,
                &mut leakage,
                &mut max_trace_error,
                &mut min_population,
                &mut double_exc_max,
            );
        }
        ensure!(
            max_trace_error <= MAX_TRACE_ERROR_LIMIT,
            "Lindblad trace error {max_trace_error:.3e} exceeded limit {MAX_TRACE_ERROR_LIMIT:.1e}"
        );
        let mut pur = 0.0;
        for i in 0..dim {
            for j in 0..dim {
                pur += rho[i * dim + j].norm_sqr();
            }
        }
        final_purity = pur;
        if let Some(ref target) = problem.target {
            let tv = build_target_vector(target, problem.n_atoms, d, dim)?;
            let mut fid = 0.0;
            for r in 0..dim {
                for c in 0..dim {
                    fid += tv[r].conj().mul(rho[r * dim + c]).mul(tv[c]).re;
                }
            }
            target_fidelity = Some(fid);
        }
        if problem.n_atoms == 2 {
            if d == 2 {
                let fid = 0.5 * (rho[5].re + rho[10].re + 2.0 * rho[6].re);
                bell_w_fidelity = Some(fid);
                concurrence = Some(wootters_concurrence_4x4(&rho));
            } else if d == 3 {
                let a = 5;
                let b = 7;
                let fid = 0.5 * (rho[a * 9 + a].re + rho[b * 9 + b].re + 2.0 * rho[a * 9 + b].re);
                bell_w_fidelity = Some(fid);
            }
        }
    }

    let final_populations: Vec<f64> =
        populations.iter().map(|v| *v.last().unwrap_or(&0.0)).collect();
    let final_leakage = *leakage.last().unwrap_or(&0.0);
    let methods = vec![if use_lindblad {
        Method::LindbladMasterEquation
    } else {
        Method::TimeDomainSchrodinger
    }];
    let two_atom = (problem.n_atoms == 2).then_some(TwoAtomDiagnostics {
        bell_w_fidelity,
        double_excitation_max: Some(double_exc_max),
        concurrence,
        cz_gate: None,
    });

    Ok(PulseResult {
        methods,
        mode_used: if use_lindblad { "lindblad".into() } else { "schrodinger".into() },
        n_atoms: problem.n_atoms,
        hilbert_dim: dim,
        basis_labels: labels,
        times_us,
        populations,
        leakage,
        final_populations,
        final_leakage,
        final_purity,
        target_fidelity,
        max_trace_error,
        min_population,
        two_atom,
    })
}

/// High-level pulse sequence presets for atomic transitions.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PulseSequence {
    #[default]
    Single,
    /// Two equal-duration pulses separated by `wait_us` with relative phase `phase2_rad`.
    Ramsey { wait_us: f64, phase2_rad: f64 },
    /// Canonical Levine–Pichler global Rydberg CZ gate on `{|0>, |1>, |r>}` (`n_atoms == 2`).
    Cz,
}

/// Atomic pulse simulation request sourcing transition strengths, lifetimes, and `V(R)` from
/// `fugu`'s atomic structure solvers.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AtomicPulseSpec {
    pub lower: String,
    pub upper: String,
    #[serde(default = "default_one")]
    pub n_atoms: usize,
    #[serde(default)]
    pub r_um: Option<f64>,
    #[serde(default)]
    pub v_rr_mhz: Option<f64>,
    #[serde(default)]
    pub omega_mhz: Option<f64>,
    #[serde(default)]
    pub intensity_w_cm2: Option<f64>,
    #[serde(default)]
    pub detuning_mhz: f64,
    #[serde(default)]
    pub chirp_mhz_per_us: f64,
    #[serde(default)]
    pub phase_rad: f64,
    #[serde(default)]
    pub envelope: PulseEnvelope,
    #[serde(default = "default_duration")]
    pub duration_us: f64,
    #[serde(default)]
    pub sequence: PulseSequence,
    #[serde(default)]
    pub include_decay: bool,
    #[serde(default = "default_temp_k")]
    pub temp_k: f64,
    #[serde(default)]
    pub gamma_decay_us_inv: Option<f64>,
    #[serde(default)]
    pub dephasing_us_inv: f64,
    #[serde(default = "default_samples")]
    pub samples: usize,
    #[serde(default)]
    pub mode: EvolutionMode,
    #[serde(default)]
    pub theta_deg: f64,
    #[serde(default)]
    pub b_field_gauss: f64,
    #[serde(default)]
    pub e_field_v_cm: f64,
}

fn default_one() -> usize {
    1
}
fn default_duration() -> f64 {
    1.0
}
fn default_temp_k() -> f64 {
    300.0
}

/// Output from [`simulate_alkali_pulse`] or [`simulate_divalent_pulse`], combining resolved
/// atomic parameters with the full [`PulseResult`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AtomicPulseOutcome {
    #[serde(default, rename = "method")]
    pub methods: Vec<Method>,
    pub species: String,
    pub lower: String,
    pub upper: String,
    pub transition_wavelength_nm: f64,
    pub transition_frequency_ghz: f64,
    pub omega_mhz: f64,
    pub detuning_mhz: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub r_um: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub v_rr_mhz: Option<f64>,
    pub gamma_in_basis_us_inv: f64,
    pub gamma_leakage_us_inv: f64,
    pub dephasing_us_inv: f64,
    pub result: PulseResult,
}

fn resolve_e_field_from_intensity(intensity_w_cm2: f64) -> Result<f64> {
    ensure!(
        intensity_w_cm2.is_finite() && intensity_w_cm2 >= 0.0,
        "intensity_w_cm2 must be finite and >= 0"
    );
    Ok((2.0 * intensity_w_cm2 * 1.0e4 / (C_SI * EPS0_SI)).sqrt())
}

fn infer_multipole(sp1: &StateSpec, sp2: &StateSpec) -> Option<&'static str> {
    let dl = sp1.l.abs_diff(sp2.l);
    let dj = (sp1.j - sp2.j).abs();
    if dl == 1 && dj <= 1.0 + 1.0e-9 && !(sp1.j == 0.0 && sp2.j == 0.0) {
        Some("e1")
    } else if matches!(dl, 0 | 2) && dj <= 2.0 + 1.0e-9 && (sp1.j + sp2.j) >= 2.0 - 1.0e-9 {
        Some("e2")
    } else {
        None
    }
}

fn format_alkali_label(sp: &StateSpec) -> String {
    format!("{}{}{}/2", sp.n, crate::constants::l_letter(sp.l), (2.0 * sp.j).round() as usize)
}

fn assemble_atomic_problem(
    spec: &AtomicPulseSpec,
    lower_label: &str,
    upper_label: &str,
    omega_mhz: f64,
    v_rr_mhz: Option<f64>,
    gamma_in_basis: f64,
    gamma_leak: f64,
) -> Result<(PulseProblem, f64)> {
    ensure!(matches!(spec.n_atoms, 1 | 2), "n_atoms must be 1 or 2, got {}", spec.n_atoms);
    ensure!(
        spec.dephasing_us_inv.is_finite() && spec.dephasing_us_inv >= 0.0,
        "dephasing_us_inv must be finite and >= 0"
    );
    ensure!(spec.temp_k.is_finite() && spec.temp_k >= 0.0, "temp_k must be finite and >= 0");

    let mut decays = Vec::new();
    match spec.sequence {
        PulseSequence::Cz => {
            ensure!(spec.n_atoms == 2, "CZ sequence requires n_atoms == 2");
            let (drives, det_mhz, total_us) = levine_pichler_cz_drives(
                omega_mhz,
                (spec.detuning_mhz != 0.0).then_some(spec.detuning_mhz),
            )?;
            if gamma_in_basis > 0.0 {
                decays.push(DecaySpec::Jump { from: 2, to: 1, rate_us_inv: gamma_in_basis });
            }
            if gamma_leak > 0.0 {
                decays.push(DecaySpec::Leakage { from: 2, rate_us_inv: gamma_leak });
            }
            if spec.dephasing_us_inv > 0.0 {
                decays.push(DecaySpec::Dephasing { state: 2, rate_us_inv: spec.dephasing_us_inv });
            }
            let mut pair_shifts = Vec::new();
            if let Some(v) = v_rr_mhz {
                pair_shifts.push(PairShift {
                    state1: 2,
                    state2: 2,
                    shift_mhz: v,
                    symmetric: false,
                });
            }
            let prob = PulseProblem {
                n_atoms: 2,
                levels: vec![
                    PulseLevel { label: "|0>".into(), detuning_mhz: 0.0 },
                    PulseLevel { label: lower_label.into(), detuning_mhz: 0.0 },
                    PulseLevel { label: upper_label.into(), detuning_mhz: det_mhz },
                ],
                initial_state: 4, // |1, 1>
                target: None,
                drives,
                pair_shifts,
                pair_exchanges: Vec::new(),
                decays,
                duration_us: total_us,
                samples: spec.samples,
                mode: spec.mode,
            };
            Ok((prob, det_mhz))
        }
        PulseSequence::Single => {
            if gamma_in_basis > 0.0 {
                decays.push(DecaySpec::Jump { from: 1, to: 0, rate_us_inv: gamma_in_basis });
            }
            if gamma_leak > 0.0 {
                decays.push(DecaySpec::Leakage { from: 1, rate_us_inv: gamma_leak });
            }
            if spec.dephasing_us_inv > 0.0 {
                decays.push(DecaySpec::Dephasing { state: 1, rate_us_inv: spec.dephasing_us_inv });
            }
            let mut pair_shifts = Vec::new();
            if spec.n_atoms == 2 {
                if let Some(v) = v_rr_mhz {
                    pair_shifts.push(PairShift {
                        state1: 1,
                        state2: 1,
                        shift_mhz: v,
                        symmetric: false,
                    });
                }
            }
            let target = if spec.n_atoms == 2 && v_rr_mhz.is_some_and(|v| v.abs() > omega_mhz) {
                Some(TargetSpec::BellW { ground: 0, excited: 1 })
            } else {
                Some(TargetSpec::BasisIndex(if spec.n_atoms == 2 { 3 } else { 1 }))
            };
            let prob = PulseProblem {
                n_atoms: spec.n_atoms,
                levels: vec![
                    PulseLevel { label: lower_label.into(), detuning_mhz: 0.0 },
                    PulseLevel { label: upper_label.into(), detuning_mhz: spec.detuning_mhz },
                ],
                initial_state: 0,
                target,
                drives: vec![PulseDrive {
                    lower: 0,
                    upper: 1,
                    omega_mhz,
                    detuning_mhz: 0.0,
                    chirp_mhz_per_us: spec.chirp_mhz_per_us,
                    phase_rad: spec.phase_rad,
                    envelope: spec.envelope.clone(),
                    start_us: 0.0,
                    duration_us: spec.duration_us,
                    atom_mask: AtomMask::Both,
                }],
                pair_shifts,
                pair_exchanges: Vec::new(),
                decays,
                duration_us: spec.duration_us,
                samples: spec.samples,
                mode: spec.mode,
            };
            Ok((prob, spec.detuning_mhz))
        }
        PulseSequence::Ramsey { wait_us, phase2_rad } => {
            ensure!(wait_us.is_finite() && wait_us >= 0.0, "Ramsey wait_us must be >= 0");
            ensure!(phase2_rad.is_finite(), "Ramsey phase2_rad must be finite");
            if gamma_in_basis > 0.0 {
                decays.push(DecaySpec::Jump { from: 1, to: 0, rate_us_inv: gamma_in_basis });
            }
            if gamma_leak > 0.0 {
                decays.push(DecaySpec::Leakage { from: 1, rate_us_inv: gamma_leak });
            }
            if spec.dephasing_us_inv > 0.0 {
                decays.push(DecaySpec::Dephasing { state: 1, rate_us_inv: spec.dephasing_us_inv });
            }
            let mut pair_shifts = Vec::new();
            if spec.n_atoms == 2 {
                if let Some(v) = v_rr_mhz {
                    pair_shifts.push(PairShift {
                        state1: 1,
                        state2: 1,
                        shift_mhz: v,
                        symmetric: false,
                    });
                }
            }
            let total_us = 2.0 * spec.duration_us + wait_us;
            let prob = PulseProblem {
                n_atoms: spec.n_atoms,
                levels: vec![
                    PulseLevel { label: lower_label.into(), detuning_mhz: 0.0 },
                    PulseLevel { label: upper_label.into(), detuning_mhz: spec.detuning_mhz },
                ],
                initial_state: 0,
                target: Some(TargetSpec::BasisIndex(if spec.n_atoms == 2 { 3 } else { 1 })),
                drives: vec![
                    PulseDrive {
                        lower: 0,
                        upper: 1,
                        omega_mhz,
                        detuning_mhz: 0.0,
                        chirp_mhz_per_us: spec.chirp_mhz_per_us,
                        phase_rad: spec.phase_rad,
                        envelope: spec.envelope.clone(),
                        start_us: 0.0,
                        duration_us: spec.duration_us,
                        atom_mask: AtomMask::Both,
                    },
                    PulseDrive {
                        lower: 0,
                        upper: 1,
                        omega_mhz,
                        detuning_mhz: 0.0,
                        chirp_mhz_per_us: spec.chirp_mhz_per_us,
                        phase_rad: spec.phase_rad + phase2_rad,
                        envelope: spec.envelope.clone(),
                        start_us: spec.duration_us + wait_us,
                        duration_us: spec.duration_us,
                        atom_mask: AtomMask::Both,
                    },
                ],
                pair_shifts,
                pair_exchanges: Vec::new(),
                decays,
                duration_us: total_us,
                samples: spec.samples,
                mode: spec.mode,
            };
            Ok((prob, spec.detuning_mhz))
        }
    }
}

/// Simulate a 1–2 atom pulse on a one-valence atom or ion (`AlkaliAtom`).
pub fn simulate_alkali_pulse(
    atom: &AlkaliAtom,
    spec: &AtomicPulseSpec,
) -> Result<AtomicPulseOutcome> {
    let sp1 = StateSpec::parse_for_atom(&spec.lower, &atom.data)?;
    let sp2 = StateSpec::parse_for_atom(&spec.upper, &atom.data)?;
    let lv1 = atom.level(sp1.n, sp1.l, sp1.j);
    let lv2 = atom.level(sp2.n, sp2.l, sp2.j);
    let mut methods = Method::combine(&lv1.methods, &lv2.methods);

    let omega_au = (lv2.energy_au - lv1.energy_au).abs();
    let freq_ghz_base = omega_au * HA_TO_GHZ;
    let wl_nm_base = crate::constants::omega_au_to_wavelength_nm(omega_au);
    let lbl1 = format_alkali_label(&sp1);
    let lbl2 = format_alkali_label(&sp2);

    let (omega_mhz, wl_out, freq_out, lo_lbl, hi_lbl) = match (spec.omega_mhz, spec.intensity_w_cm2)
    {
        (Some(_), Some(_)) => bail!("specify either omega_mhz or intensity_w_cm2, not both"),
        (Some(w), None) => {
            ensure!(w.is_finite() && w >= 0.0, "omega_mhz must be finite and >= 0");
            (w, wl_nm_base, freq_ghz_base, lbl1, lbl2)
        }
        (None, Some(i)) => {
            let e_field = resolve_e_field_from_intensity(i)?;
            let Some(mp) = infer_multipole(&sp1, &sp2) else {
                bail!(
                    "transition {lbl1} <-> {lbl2} is single-photon E1/E2 forbidden; supply omega_mhz directly instead of intensity_w_cm2"
                );
            };
            let drive = compute_single_photon_drive(
                atom,
                (sp1.n, sp1.l, sp1.j),
                (sp2.n, sp2.l, sp2.j),
                mp,
                Some(e_field),
            );
            Method::extend(&mut methods, drive.matrix_methods.iter().copied());
            let w = drive.omega_rabi_mhz.ok_or_else(|| {
                anyhow::anyhow!("intensity did not yield a finite Rabi frequency")
            })?;
            (w, drive.wavelength_nm, drive.frequency_ghz, drive.state1, drive.state2)
        }
        (None, None) => bail!("specify either omega_mhz or intensity_w_cm2"),
    };

    let (v_rr_mhz, r_out) = if spec.n_atoms == 2 {
        match (spec.v_rr_mhz, spec.r_um) {
            (Some(v), r) => {
                ensure!(v.is_finite(), "v_rr_mhz must be finite");
                (Some(v), r)
            }
            (None, Some(r)) => {
                ensure!(r.is_finite() && r > 0.0, "r_um must be finite and > 0");
                crate::require_rydberg_pair_state(&atom.data, &sp2)?;
                let pair = compute_pair_interaction_ext(&PairConfig {
                    atom1: atom,
                    state1: (sp2.n, sp2.l, sp2.j, sp2.j),
                    atom2: atom,
                    state2: (sp2.n, sp2.l, sp2.j, sp2.j),
                    theta_deg: spec.theta_deg,
                    e_field_v_cm: spec.e_field_v_cm,
                    b_field_gauss: spec.b_field_gauss,
                    multipole_order: 3,
                    r_min_um: r,
                    r_max_um: r + 0.01,
                    steps: 2,
                    omega_mhz: omega_mhz.max(1.0e-3),
                    dn_cut: 3,
                });
                Method::extend(&mut methods, pair.methods.iter().copied());
                let v = pair
                    .curve
                    .first()
                    .map(|p| p.energy_shift_mhz)
                    .ok_or_else(|| anyhow::anyhow!("pair solver returned empty curve"))?;
                (Some(v), Some(r))
            }
            (None, None) => (None, None),
        }
    } else {
        (None, None)
    };

    let (gamma_in_basis, gamma_leak) = if let Some(g_ov) = spec.gamma_decay_us_inv {
        ensure!(g_ov.is_finite() && g_ov >= 0.0, "gamma_decay_us_inv must be finite and >= 0");
        (0.0, g_ov)
    } else if spec.include_decay {
        let lf = compute_lifetime(atom, sp2.n, sp2.l, sp2.j, spec.temp_k);
        let rate_tot_s_inv =
            lf.rate_radiative_s_inv + lf.rate_bbr_s_inv + lf.rate_bbr_pi_s_inv.unwrap_or(0.0);
        let rate_in_basis_s_inv = lf
            .top_channels
            .iter()
            .filter(|ch| {
                (ch.kind.starts_with("spontaneous") || ch.kind == "bbr_stim_emit")
                    && ch.final_state == lo_lbl
            })
            .map(|ch| ch.rate_s_inv)
            .sum::<f64>()
            .min(rate_tot_s_inv);
        let rate_leak_s_inv = (rate_tot_s_inv - rate_in_basis_s_inv).max(0.0);
        Method::extend(
            &mut methods,
            lf.rate_methods(true, spec.temp_k > 0.0, lf.rate_bbr_pi_s_inv.is_some()),
        );
        (rate_in_basis_s_inv * 1.0e-6, rate_leak_s_inv * 1.0e-6)
    } else {
        (0.0, 0.0)
    };

    let (problem, det_used) = assemble_atomic_problem(
        spec,
        &lo_lbl,
        &hi_lbl,
        omega_mhz,
        v_rr_mhz,
        gamma_in_basis,
        gamma_leak,
    )?;
    let mut result = solve_pulse(&problem)?;
    if matches!(spec.sequence, PulseSequence::Cz) {
        let cz = evaluate_cz_gate_fidelity(&problem)?;
        if let Some(ref mut two) = result.two_atom {
            two.cz_gate = Some(cz);
        }
    }
    Method::extend(&mut methods, result.methods.iter().copied());
    Ok(AtomicPulseOutcome {
        methods,
        species: atom.data.species.clone(),
        lower: lo_lbl,
        upper: hi_lbl,
        transition_wavelength_nm: wl_out,
        transition_frequency_ghz: freq_out,
        omega_mhz,
        detuning_mhz: det_used,
        r_um: r_out,
        v_rr_mhz,
        gamma_in_basis_us_inv: gamma_in_basis,
        gamma_leakage_us_inv: gamma_leak,
        dephasing_us_inv: spec.dephasing_us_inv,
        result,
    })
}

/// Simulate a 1–2 atom pulse on a divalent atom (`DivalentAtom`).
pub fn simulate_divalent_pulse(
    atom: &DivalentAtom,
    spec: &AtomicPulseSpec,
) -> Result<AtomicPulseOutcome> {
    let sp1 = StateSpec::parse_for_atom(&spec.lower, &atom.data)?;
    let sp2 = StateSpec::parse_for_atom(&spec.upper, &atom.data)?;
    let s1 = sp1.s.round() as usize;
    let s2 = sp2.s.round() as usize;
    let lv1 = atom.level(sp1.n, sp1.l, s1, sp1.j)?;
    let lv2 = atom.level(sp2.n, sp2.l, s2, sp2.j)?;
    let mut methods = Method::combine(&lv1.methods, &lv2.methods);
    let lbl1 = lv1.display_label();
    let lbl2 = lv2.display_label();

    let omega_au = (lv2.energy_au() - lv1.energy_au()).abs();
    let freq_ghz = omega_au * HA_TO_GHZ;
    let wl_nm = crate::constants::omega_au_to_wavelength_nm(omega_au);

    let (omega_mhz, wl_out, freq_out) = match (spec.omega_mhz, spec.intensity_w_cm2) {
        (Some(_), Some(_)) => bail!("specify either omega_mhz or intensity_w_cm2, not both"),
        (Some(w), None) => {
            ensure!(w.is_finite() && w >= 0.0, "omega_mhz must be finite and >= 0");
            (w, wl_nm, freq_ghz)
        }
        (None, Some(i)) => {
            let e_field = resolve_e_field_from_intensity(i)?;
            let Some(mp) = infer_multipole(&sp1, &sp2) else {
                bail!(
                    "transition {lbl1} <-> {lbl2} is single-photon E1/E2 forbidden; supply omega_mhz directly instead of intensity_w_cm2"
                );
            };
            let drive = atom.compute_single_photon_drive(&lv1, &lv2, mp, Some(e_field));
            Method::extend(&mut methods, drive.matrix_methods.iter().copied());
            let w = drive.omega_rabi_mhz.ok_or_else(|| {
                anyhow::anyhow!("intensity did not yield a finite Rabi frequency")
            })?;
            (w, drive.wavelength_nm, drive.frequency_ghz)
        }
        (None, None) => bail!("specify either omega_mhz or intensity_w_cm2"),
    };

    let (v_rr_mhz, r_out) = if spec.n_atoms == 2 {
        match (spec.v_rr_mhz, spec.r_um) {
            (Some(v), r) => {
                ensure!(v.is_finite(), "v_rr_mhz must be finite");
                (Some(v), r)
            }
            (None, Some(r)) => {
                ensure!(r.is_finite() && r > 0.0, "r_um must be finite and > 0");
                crate::require_rydberg_pair_state(&atom.data, &sp2)?;
                let mut cfg = DivalentPairConfig::homonuclear(
                    (sp2.n, sp2.l, s2, sp2.j, sp2.j),
                    spec.theta_deg,
                    spec.b_field_gauss,
                    r,
                    r + 0.01,
                    2,
                    omega_mhz.max(1.0e-3),
                );
                cfg.e_field_v_cm = spec.e_field_v_cm;
                cfg.dn = 3;
                cfg.max_basis = 140;
                let pair = atom.compute_pair_interaction_ext(&cfg)?;
                Method::extend(&mut methods, pair.methods.iter().copied());
                let v =
                    pair.curve.first().map(|p| p.energy_shift_mhz).ok_or_else(|| {
                        anyhow::anyhow!("divalent pair solver returned empty curve")
                    })?;
                (Some(v), Some(r))
            }
            (None, None) => (None, None),
        }
    } else {
        (None, None)
    };

    let (gamma_in_basis, gamma_leak) = if let Some(g_ov) = spec.gamma_decay_us_inv {
        ensure!(g_ov.is_finite() && g_ov >= 0.0, "gamma_decay_us_inv must be finite and >= 0");
        (0.0, g_ov)
    } else if spec.include_decay {
        let lf = atom.compute_lifetime(sp2.n, sp2.l, s2, sp2.j, spec.temp_k)?;
        let rate_tot_s_inv =
            lf.rate_radiative_s_inv + lf.rate_bbr_s_inv + lf.rate_bbr_pi_s_inv.unwrap_or(0.0);
        let rate_in_basis_s_inv = lf
            .top_channels
            .iter()
            .filter(|ch| {
                (ch.kind.starts_with("spontaneous") || ch.kind == "bbr_stim_emit")
                    && ch.final_state == lbl1
            })
            .map(|ch| ch.rate_s_inv)
            .sum::<f64>()
            .min(rate_tot_s_inv);
        let rate_leak_s_inv = (rate_tot_s_inv - rate_in_basis_s_inv).max(0.0);
        Method::extend(
            &mut methods,
            lf.rate_methods(true, spec.temp_k > 0.0, lf.rate_bbr_pi_s_inv.is_some()),
        );
        (rate_in_basis_s_inv * 1.0e-6, rate_leak_s_inv * 1.0e-6)
    } else {
        (0.0, 0.0)
    };

    let (problem, det_used) = assemble_atomic_problem(
        spec,
        &lbl1,
        &lbl2,
        omega_mhz,
        v_rr_mhz,
        gamma_in_basis,
        gamma_leak,
    )?;
    let mut result = solve_pulse(&problem)?;
    if matches!(spec.sequence, PulseSequence::Cz) {
        let cz = evaluate_cz_gate_fidelity(&problem)?;
        if let Some(ref mut two) = result.two_atom {
            two.cz_gate = Some(cz);
        }
    }
    Method::extend(&mut methods, result.methods.iter().copied());
    Ok(AtomicPulseOutcome {
        methods,
        species: atom.data.species.clone(),
        lower: lbl1,
        upper: lbl2,
        transition_wavelength_nm: wl_out,
        transition_frequency_ghz: freq_out,
        omega_mhz,
        detuning_mhz: det_used,
        r_um: r_out,
        v_rr_mhz,
        gamma_in_basis_us_inv: gamma_in_basis,
        gamma_leakage_us_inv: gamma_leak,
        dephasing_us_inv: spec.dephasing_us_inv,
        result,
    })
}

#[cfg(test)]
#[path = "unit_tests/pulse.rs"]
mod tests;
