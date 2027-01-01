use anyhow::{ensure, Result};

pub(crate) mod dcb;
pub(crate) mod fields;
pub(crate) mod lab;
pub(crate) mod pair;
pub(crate) mod pulse;
pub(crate) mod spectroscopy;
pub(crate) mod verify;

pub(crate) fn validate_magnetic_projection(flag: &str, m: f64, j: f64) -> Result<()> {
    ensure!(
        m.is_finite() && m.abs() <= j + 1.0e-9 && ((j - m) - (j - m).round()).abs() < 1.0e-6,
        "invalid magnetic projection {flag}={m} for J={j} (expected -J..=J in integer steps)"
    );
    Ok(())
}
