//! Double electron attachment (DEA-EOM-CCSD / FS-CCSD(2,0)) on a spherical closed-shell CCSD
//! reference `X^{2+}` in normalized `2p + 3p1h` coordinates.
//!
//! All low-lying two-valence states (`ns^2`, `nsnp`, `nsnd`, `np^2`, `(n-1)d^2`, and core-excited
//! `3p1h` perturbers such as `4f^{13} 5d 6s^2`) are treated on equal footing as biorthogonal
//! eigenstates of a single similarity-transformed Hamiltonian `Hbar = exp(-T) H exp(T)`, with
//! E1, E2, M1, and Lande `g_J` matrix elements evaluated consistently via `Obar = exp(-T) O exp(T)`.

mod electric;
pub(super) mod hamiltonian;
mod operator;

pub use electric::{DeaElectric, DeaMagicWavelength, DeaStatePolarizability};
pub(in crate::dcb) use hamiltonian::{bare_2p_ci_eigenstates_with, DeaHoleContext};
pub use hamiltonian::{DeaHamiltonian, DeaPair, DeaRightRoot, DeaRoot, DeaTriple};
pub(in crate::dcb) use operator::bare_2p_reduced_transition;
pub(crate) use operator::biorthogonal_reduced_magnitude;
#[doc(hidden)]
pub use operator::{bare_2p_reduced_expectation, coherent_2p_virtual_1rdm};
pub use operator::{DeaTransitionDensity, DressedDeaOperator};
