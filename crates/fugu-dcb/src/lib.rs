//! Four-component Dual-Kinetic-Balance (DKB) Dirac-Coulomb-Breit, QED, 4c TDHF-RPA, CI+MBPT,
//! and relativistic coupled-cluster (`CCSD`, `EA/EE/IP/DEA-EOM-CCSD`) solvers for `fugu`.

#[cfg(not(target_arch = "wasm32"))]
use fugu_core::disk_cache;
use fugu_core::{angular, constants, fedvr, linalg, numerov, par, provenance, seaton, Method};

mod dcb;

pub use dcb::dirac_fock::DcbConfig;
pub use dcb::*;
