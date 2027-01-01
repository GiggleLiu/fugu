//! Neutral excitations and electric response of a spherical CCSD core.

pub(in crate::dcb) mod basis;
mod curvature;
mod dipole;
mod dispersion;
pub use dispersion::{
    cc_dispersion_from_curves, check_cc_dispersion_budget, compute_cc_imag_curves,
    compute_cc_imag_curves_bounded, current_peak_rss_bytes, estimate_cc_dispersion_workspace,
    CancelToken, CcDispersion, CcGroundPolarizabilities, CcImagPolCurve, CcImagPolCurves,
    CcWorkspaceEstimate, ResourceBudget, ResourceBudgetError, ResourceUsageReport,
};
pub mod driver;
pub use driver::{
    cbs_partial_wave_weight, check_cc_properties_budget, compute_cc_properties,
    compute_cc_properties_bounded, compute_cc_properties_cached, compute_ea_e1_table,
    compute_ea_e1_table_bounded, compute_ea_gj_table, compute_ea_gj_table_bounded,
    estimate_cc_properties_workspace, CcConfig, CcReport, CcSectorKind, CcStateReport,
    CcTransitionReport, EaE1State, EaE1Table, EaE1Transition, NuclearMoments, OmittedTransition,
};
pub mod dea;
pub mod ea;
pub mod ee;
mod hbar;
mod ladders;
mod lambda;
mod mixed;
mod rings;
pub mod sdt;
mod sector_2p2h;
mod solver;
pub(super) mod tensor;
mod traces;
pub(in crate::dcb) mod triples;
pub use ee::{
    EeElectric, EeMagicWavelength, EePolarizabilities, EeResponse, EeRightRoot, EeRoot, EeSector,
    EeStatePolarizability, EeTensor,
};

#[cfg(test)]
#[path = "../unit_tests/dcb/cc/oracle.rs"]
mod oracle;

pub use triples::{EaTriples, EeTriples};
