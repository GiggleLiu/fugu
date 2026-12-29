//! Symmetry-reduced active-space iterative `CCSDT` and `EA-EOM-CCSDT` engines.
//!
//! Uses exact antisymmetric `J`-coupled `3p3h` (`CoreT3Basis`) and `3p2h` (`Ea3p2hBasis`)
//! manifolds over the outermost `triples_core_nl` complete `(n, l)` closed core shells
//! (`0` = all active core shells in `cs.core_indices`), sharing one `Peel`-parentage action
//! engine across ground `CCSDT`, `EA-EOM-CCSDT`, core linear response, and dynamic electric
//! polarizability.

mod action3;
mod basis;
mod core;
mod ea;
mod ea_response;
mod electric;
mod operator;
mod response;

pub(in crate::dcb::cc) fn sdt_prof() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("FUGU_PROFILE_SDT").is_some())
}

pub(in crate::dcb) use basis::ActiveTriplesSpace;
pub(in crate::dcb::cc) use basis::MAX_ACTIVE_TRIPLES_CORE_ELECTRONS;
#[cfg(test)]
pub(in crate::dcb::cc) use basis::{CoreT3Basis, Ea3p2hBasis};
pub(in crate::dcb::cc) use core::solve_ccsdt_core_with_active;
#[cfg(test)]
pub(in crate::dcb::cc) use core::{
    eval_ccsdt_core_residual, pack_scalar_sd_from_core, solve_ccsdt_core, unpack_scalar_sd_to_core,
    CcsdtCore,
};
pub(in crate::dcb::cc) use ea::EaSdtHamiltonian;
#[cfg(test)]
pub(in crate::dcb::cc) use ea::EaSdtRoot;
#[cfg(test)]
pub(in crate::dcb::cc) use ea_response::{CoreFieldPrecomp, EaSdtMomentResponse};
pub(in crate::dcb::cc) use ea_response::{
    EaInactCache, EaKetDriveCache, EaSdtCoreFieldResponse, EaSdtTransitionResponse,
    SdtStateCoreDerivative,
};
pub(in crate::dcb::cc) use electric::EaSdtElectric;
pub(in crate::dcb::cc) use operator::EaSdtTensor;
pub(in crate::dcb::cc) use response::SdtSector;
#[cfg(test)]
pub(in crate::dcb::cc) use response::{
    core_drive_sdt, flat_doubles_idx_roundtrip, flat_w_vovo_packed_wide_roundtrip,
    lad_block_checked_bytes,
};
