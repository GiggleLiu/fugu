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
pub mod hyperfine_mqdt;
pub mod numerov;
pub mod pair;
pub mod seaton;
pub mod uncertainty;

pub use alkali::{
    exact_hydrogen_e2_fedvr, ponderomotive_beam_overlaps, AlkaliAtom, AlkaliLevel,
    PolarizabilityResult, TuneOutResult, TweezerBeam, TweezerPolarizabilityResult,
};
pub use atoms::{list_atoms, load_atom, load_atom_file, AtomData};
pub use constants::StateSpec;
pub use divalent::{DivalentAtom, DivalentLevel};
pub use fields::{
    clausius_mossotti, compute_lifetime, compute_single_photon_drive, compute_stark_map,
    compute_two_photon_rabi, compute_zeeman_map, single_atom_dressed_energy_au, DielectricEstimate,
    LifetimeResult, SinglePhotonDriveResult, StarkResult, TwoPhotonResult, ZeemanResult,
};
pub use hyperfine_mqdt::{HyperfineMqdtAtom, HyperfineMqdtLevel};
pub use pair::{
    compute_pair_interaction, compute_pair_interaction_ext, compute_resonant_c3,
    scan_forster_resonances, ForsterCandidate, ForsterScanResult, PairConfig,
    PairInteractionResult,
};
