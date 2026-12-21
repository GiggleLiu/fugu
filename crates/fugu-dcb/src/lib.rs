//! Four-component Dual-Kinetic-Balance (DKB) Dirac-Coulomb-Breit, QED, 4c TDHF-RPA, CI+MBPT,
//! and relativistic coupled-cluster (`CCSD`, `EA/EE/IP/DEA-EOM-CCSD`) solvers for `fugu`.

use fugu_core::{
    angular, constants, disk_cache, fedvr, linalg, nuclear_data, numerics, numerov, par,
    provenance, seaton, Method,
};

mod dcb;

pub use dcb::dirac_fock::DcbConfig;
pub use dcb::*;
