//! Wigner-Eckart reduction of an operator acting on one constituent.

use crate::angular::wigner6j;
pub(crate) use crate::angular::{hat, phase_f as phase};

pub(crate) fn triangle(a: f64, b: f64, rank: f64) -> bool {
    (a - b).abs() <= rank && rank <= a + b
}

pub(crate) fn pair_norm(p: usize, q: usize) -> f64 {
    if p == q {
        std::f64::consts::FRAC_1_SQRT_2
    } else {
        1.0
    }
}

/// Multiplier of <j_out || U(k) || j_in> when coupling the active
/// angular momentum to a spectator s, in active-first order on both sides.
pub(crate) fn lift(j_out: f64, j_in: f64, s: f64, out: f64, input: f64, k: f64) -> f64 {
    phase(j_out + s + input + k) * hat(out) * hat(input) * wigner6j(j_out, out, s, input, j_in, k)
}

/// Outcome of the signed biorthogonal reduced magnitude check.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum BiorthogonalStrength {
    Value(f64),
    Negative { sign: f64, ab: f64, ba: f64 },
}

/// Evaluate `sqrt((-1)^{J_a - J_b} M_{ab} M_{ba})` for a Hermitian tensor `O^(K)` between states
/// with doubled angular momenta `two_j_a = 2 J_a`, `two_j_b = 2 J_b`, returning a typed
/// [`BiorthogonalStrength::Negative`] when `S < -1e-20` instead of bailing immediately.
pub(crate) fn biorthogonal_reduced_strength_two_j(
    two_j_a: usize,
    two_j_b: usize,
    ab: f64,
    ba: f64,
) -> anyhow::Result<BiorthogonalStrength> {
    anyhow::ensure!(
        ab.is_finite() && ba.is_finite(),
        "non-finite biorthogonal transition matrix elements (ab={ab}, ba={ba})"
    );
    let diff = two_j_a.abs_diff(two_j_b);
    anyhow::ensure!(
        diff.is_multiple_of(2),
        "incompatible angular-momentum parity (2J_a={two_j_a}, 2J_b={two_j_b})"
    );
    let sign = if ((diff / 2) & 1) == 0 { 1.0 } else { -1.0 };
    if ab == 0.0 || ba == 0.0 {
        return Ok(BiorthogonalStrength::Value(0.0));
    }
    // Check sign separately and combine sqrt magnitudes to prevent overflow/underflow in `ab * ba`.
    let mag = ab.abs().sqrt() * ba.abs().sqrt();
    if sign * ab.signum() * ba.signum() > 0.0 {
        Ok(BiorthogonalStrength::Value(mag))
    } else if mag <= 1e-10 {
        Ok(BiorthogonalStrength::Value(0.0))
    } else {
        Ok(BiorthogonalStrength::Negative { sign, ab, ba })
    }
}

/// Signed biorthogonal reduced magnitude `sqrt((-1)^{J_a - J_b} M_{ab} M_{ba})` for a Hermitian
/// tensor `O^(K)` between states with doubled angular momenta `two_j_a = 2 J_a`, `two_j_b = 2 J_b`.
///
/// Rejects negative biorthogonal line strengths beyond numerical roundoff (`< -1e-20`) rather
/// than silently turning an unphysical opposite-sign product into a real transition rate.
pub(crate) fn biorthogonal_reduced_magnitude_two_j(
    two_j_a: usize,
    two_j_b: usize,
    ab: f64,
    ba: f64,
) -> anyhow::Result<f64> {
    match biorthogonal_reduced_strength_two_j(two_j_a, two_j_b, ab, ba)? {
        BiorthogonalStrength::Value(mag) => Ok(mag),
        BiorthogonalStrength::Negative { sign, ab, ba } => anyhow::bail!(
            "negative biorthogonal transition strength S = {sign:+}|{ab:.6e}*{ba:.6e}| (2J_a={two_j_a}, 2J_b={two_j_b})"
        ),
    }
}
