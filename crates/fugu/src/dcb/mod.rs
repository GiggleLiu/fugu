//! Four-component Dual-Kinetic-Balance (DKB) Dirac-Coulomb-Breit + Fermi finite nucleus +
//! Flambaum-Ginges QED radiative potential + 4c TDHF-RPA + all-order LCCSD solver (Tier 1).

pub use fugu_dcb::*;

#[cfg(not(target_arch = "wasm32"))]
pub mod ea_properties;
pub mod isotope_shift;
