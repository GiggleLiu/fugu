//! Four-component Dual-Kinetic-Balance (DKB) Dirac-Coulomb-Breit + Fermi finite nucleus +
//! Flambaum-Ginges QED radiative potential + 4c TDHF-RPA + all-order LCCSD solver (Tier 1).

pub mod active_ci;
pub mod all_order;
pub mod breit;
pub mod bspline;
pub mod cache;
pub mod cc;
pub mod ci_mbpt;
pub mod closed_channel_e1;
mod davidson;
pub mod dirac_fock;
pub mod divalent_e1;
pub mod fno;
pub mod hyperfine;
pub mod ip_ccsd;
pub mod isotope_shift;
pub mod mqdt_bloch;
pub mod multipole;
pub mod nucleus;
pub mod qed;
pub mod ritz_qdt;
pub mod rpa4c;
pub mod sigma_inf;
#[cfg(test)]
#[path = "../unit_tests/dcb/slater_oracle.rs"]
mod slater_oracle;
pub mod sms;
pub mod tuneout_budget;
