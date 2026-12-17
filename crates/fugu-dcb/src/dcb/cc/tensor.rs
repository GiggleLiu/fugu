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
