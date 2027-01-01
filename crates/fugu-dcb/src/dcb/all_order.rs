//! Relativistic Linearized and Nonlinear Coupled-Cluster (LCCSD / CCSD / EA-CCSD(T))
//! on the four-component DKB Dirac-Coulomb-Breit-QED no-pair basis:
//! - Exact low-rank Cholesky/spectral factorization of piecewise-Gauss Coulomb kernels `G_w[k]`
//!   for fast `O(r_k N_v^3)` particle-particle ladder contractions without 4-index virtual storage
//! - Pandya dual-scheme (`J`-scheme PP/HH ladders + `k`-scheme PH rings) core `T = T_1 + T_2`
//!   and valence `S_v = S_{1v} + S_{2v}` amplitude solvers
//! - Complete linked LCCSD electric-dipole reduced matrix elements `D_wv^{SD}` and
//!   Bloch R-matrix coupled-cluster response
//!
//! Every angular phase and symmetry factor is verified to `< 1e-11` against a direct,
//! zero-angular-reduction spin-orbital Wick-contraction oracle in unit tests.

use std::collections::BTreeMap;

use colmat::{Col, Mat};

use crate::angular::{ck_j, wigner6j};
use crate::dcb::bspline::{j_from_kappa, l_from_kappa};
use crate::dcb::dirac_fock::DiracFockAtom;
use crate::dcb::rpa4c::Rpa4cSolution;
use crate::par::*;

mod bloch_response;
mod ccsd;
mod ccsd_core;
mod ccsd_valence;
mod lccsd;
mod rank_one;
mod space;
mod triples;

#[cfg(test)]
#[path = "../unit_tests/dcb/all_order.rs"]
pub(super) mod tests;

pub use bloch_response::{
    eval_ea_ccsd_t_block, eval_ea_ccsd_t_block_reff, sigma_pp_ladder_beyond_mbpt2_combos,
    sigma_pp_ladder_beyond_mbpt2_matrix, solve_bloch_rmatrix_cc_response_batch, BlochCcResponse,
};
pub use ccsd_core::solve_ccsd_core;
pub(in crate::dcb) use ccsd_core::solve_ccsd_core_checked;
#[doc(hidden)]
pub use ccsd_core::{solve_ccsd_core_with_amplitudes, solve_ccsd_core_with_guess};
#[doc(hidden)]
pub use ccsd_valence::solve_ccsd_valence_with_guess;
pub use ccsd_valence::{eval_b33_core_relaxation, solve_ccsd_valence, solve_ccsdpt_valence};
pub use lccsd::{
    outer_core_energy_cutoff, solve_lccsd_core, solve_lccsd_valence, solve_sdpt_valence,
};
pub use rank_one::{
    lccsd_reduced_e1, run_tier1_monovalent, run_tier1_monovalent_with_rpa, LccsdDipoleResult,
    Tier1MonovalentSummary,
};
pub use space::{
    residual_converged, ActiveOrb, CcsdCore, CcsdHBar, CoulombSpace, DoublesTensor, LccsdConfig,
    LccsdCore, LccsdValence,
};
pub use triples::{
    eval_ea_ccsd_t4_cached, eval_ea_ccsdt1b_feedback, EaCcsdt1bFeedback, T4CoreCache,
};

pub(in crate::dcb) use ccsd_core::CcsdCoreWorkspace;
pub(crate) use lccsd::outer_core_cutoff_from_energies;
pub(in crate::dcb) use lccsd::{build_core_t2_tilde, DiisMixer};
pub(crate) use space::{signed_matmul_tr_a_add, signed_matmul_tr_b, PhBlock, T1CoulombFactors};

use ccsd::*;
use ccsd_valence::*;
use lccsd::*;
use space::*;
use triples::*;
