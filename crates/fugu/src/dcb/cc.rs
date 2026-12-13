//! Neutral excitations and electric response of a spherical CCSD core.

mod basis;
mod curvature;
mod dipole;
mod dispersion;
pub use dispersion::{
    cc_dispersion_from_curves, compute_cc_imag_curves, CcDispersion, CcGroundPolarizabilities,
    CcImagPolCurve, CcImagPolCurves,
};
pub mod driver;
pub use driver::{
    compute_cc_properties, compute_cc_properties_cached, CcConfig, CcReport, CcSectorKind,
    CcStateReport, CcTransitionReport, NuclearMoments,
};
pub mod ea;
pub mod ee;
mod hbar;
mod ladders;
mod lambda;
mod mixed;
mod rings;
mod sector_2p2h;
mod solver;
mod tensor;
mod traces;
mod triples;
pub use ee::{
    EeElectric, EeMagicWavelength, EePolarizabilities, EeResponse, EeRightRoot, EeRoot, EeSector,
    EeStatePolarizability, EeTensor,
};

#[cfg(test)]
#[path = "../unit_tests/dcb/cc/oracle.rs"]
mod oracle;

pub use triples::{EaTriples, EeTriples};
