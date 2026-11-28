//! `fugu`: relativistic FE-DVR, `j`-subshell RPA, Seaton R-matrix, Lu-Fano MQDT,
//! and Rydberg-array physics library for alkali and alkaline-earth atoms.

pub mod alkali;
pub mod angular;
pub mod atoms;
pub mod constants;
pub mod core_df;
pub mod divalent;
pub mod fedvr;
pub mod fields;
pub mod numerov;
pub mod pair;
pub mod seaton;
pub mod uncertainty;

pub use alkali::{AlkaliAtom, AlkaliLevel, PolarizabilityResult, TuneOutResult};
pub use atoms::{list_atoms, load_atom, load_atom_file, AtomData};
pub use constants::StateSpec;
pub use divalent::{DivalentAtom, DivalentLevel};
pub use fields::{
    clausius_mossotti, compute_lifetime, compute_stark_map, compute_two_photon_rabi,
    compute_zeeman_map, DielectricEstimate, LifetimeResult, StarkResult, TwoPhotonResult,
    ZeemanResult,
};
pub use pair::{compute_pair_interaction, compute_resonant_c3, PairInteractionResult};
