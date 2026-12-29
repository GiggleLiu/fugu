//! `fugu`: relativistic FE-DVR, `j`-subshell RPA, Seaton R-matrix, Lu-Fano MQDT,
//! and Rydberg-array physics library for alkali and alkaline-earth atoms.

pub(crate) use fugu_core::par;

pub mod alkali;
pub use fugu_core::angular;
pub mod atoms;
pub mod ci_rpa;
pub use fugu_core::constants;
pub mod core_df;
#[cfg(feature = "dcb")]
pub mod dcb;
#[cfg(any(not(target_arch = "wasm32"), feature = "dcb"))]
pub(crate) use fugu_core::disk_cache;
pub mod divalent;
pub use fugu_core::fedvr;
pub mod fields;
pub mod hyperfine_a;
pub mod hyperfine_mqdt;
pub mod isotope_fit;
pub(crate) use fugu_core::linalg;
pub(crate) use fugu_core::method;
pub mod mqdt_fit;
pub use fugu_core::nuclear_data;
pub(crate) use fugu_core::numerics;
pub use fugu_core::numerov;
pub mod pair;
pub mod pair_3d;
pub(crate) mod pair_collinear;
pub use fugu_core::provenance;
pub mod pulse;
pub use fugu_core::seaton;
#[cfg(feature = "dcb")]
pub mod solve;
pub mod uncertainty;

pub use alkali::{
    compute_ground_c6_au, exact_hydrogen_e2_fedvr, ponderomotive_beam_overlaps, AlkaliAtom,
    AlkaliLevel, PolarizabilityResult, TuneOutResult, TweezerBeam, TweezerPolarizabilityResult,
};
pub use atoms::{
    list_atoms, load_atom, load_atom_file, AtomData, RitzConvention, SeriesMeta, SeriesSource,
    ATOM_SCHEMA_VERSION, HAS_EMBEDDED_DATA,
};
pub use ci_rpa::{
    solve_divalent_ci_rpa, solve_divalent_ci_rpa_cached, CiOscillator, CiRpaResult, CiRpaTransition,
};
pub use colmat::{Col, Mat};
pub use constants::{low_n_e1_supported, StateSpec};
#[cfg(feature = "dcb")]
pub use dcb::all_order::{
    eval_ea_ccsdt1b_feedback, lccsd_reduced_e1, residual_converged, run_tier1_monovalent,
    run_tier1_monovalent_with_rpa, solve_bloch_rmatrix_cc_response_batch, solve_ccsd_core,
    solve_ccsd_valence, solve_lccsd_core, solve_lccsd_valence, BlochCcResponse, CcsdCore,
    CoulombSpace, EaCcsdt1bFeedback, LccsdConfig, LccsdCore, LccsdDipoleResult, LccsdValence,
    T4CoreCache, Tier1MonovalentSummary,
};
#[cfg(feature = "dcb")]
pub use dcb::breit::BreitMode;
#[cfg(feature = "dcb")]
pub use dcb::cache::{
    DcbCacheKey, DcbCacheRecord, DcbCacheStore, PoleEntry, PoleSpectrumCache,
    DCB_CACHE_SCHEMA_VERSION,
};
#[cfg(feature = "dcb")]
pub use dcb::cc::{
    cbs_partial_wave_weight, check_cc_dispersion_budget, check_cc_properties_budget,
    compute_cc_imag_curves_bounded, compute_cc_properties, compute_cc_properties_bounded,
    compute_cc_properties_cached, estimate_cc_dispersion_workspace,
    estimate_cc_properties_workspace, CancelToken, CcConfig, CcReport, CcSectorKind, CcStateReport,
    CcTransitionReport, CcWorkspaceEstimate, NuclearMoments, OmittedTransition, ResourceBudget,
    ResourceBudgetError, ResourceUsageReport,
};
#[cfg(feature = "dcb")]
pub use dcb::ci_mbpt::{
    solve_divalent_clock_4c, solve_sector_1o_with_open_core, try_solve_divalent_clock_4c,
    CiSectorSolution, CiValenceOrbital, DivalentCiConfig, DivalentCiSpace, DivalentClock4cConfig,
    DivalentClock4cResult, OpenCore3p1hCsf,
};
#[cfg(feature = "dcb")]
pub use dcb::dirac_fock::{validate_closed_core, DcbConfig, DiracFockAtom};
#[cfg(feature = "dcb")]
pub use dcb::divalent_e1::{
    solve_low_n_e1, solve_low_n_e1_cached, ClockQuenchCoupling, LowNE1Config, LowNE1Table,
    LowNState,
};
#[cfg(feature = "dcb")]
pub use dcb::ip_ccsd::{
    solve_cbs_ip_ccsd_core_holes, solve_ip_eom_ccsd, CbsIpHoleConfig, CbsIpHoleState, IpHoleState,
    IpPairAmplitude,
};
#[cfg(feature = "dcb")]
pub use dcb::mqdt_bloch::{
    AbInitioDivalentLevel, BlochMqdtEval, BlochMqdtSector, DivalentBlochMqdtWorkspace, MqdtChannel,
};
#[cfg(feature = "dcb")]
pub use dcb::qed::{QedConfig, QedModel};
#[cfg(feature = "dcb")]
pub use dcb::ritz_qdt::{
    compute_ab_initio_ritz_table_bloch_qdt, compute_ab_initio_ritz_table_direct_bloch_cc,
    try_compute_ab_initio_ritz_table_bloch_qdt, try_compute_ab_initio_ritz_table_direct_bloch_cc,
    AbInitioRitzSeries, AbInitioRitzTable, BlochQdtCbsConfig, DirectBlochCcConfig,
};
#[cfg(feature = "dcb")]
pub use dcb::rpa4c::{Rpa4cSolution, Rpa4cWorkspace};
#[cfg(feature = "dcb")]
pub use dcb::sigma_inf::{
    c6_from_imag_curves_au, compute_dcb_ccsdpt_imag_pol_and_c6, compute_dcb_convergence_ladder,
    compute_divalent_ion_ccsdpt_lambdas, compute_nuclear_radius_sensitivity,
    default_dcb_ladder_steps, run_tier1_monovalent_ccsdpt, run_tier1_monovalent_ccsdpt_with_rpa,
    solve_cbs_ccsdpt_channels, solve_cbs_ccsdpt_states, try_run_tier1_monovalent_ccsdpt,
    try_run_tier1_monovalent_ccsdpt_with_rpa, CbsSdptState, CcsdptDipoleBreakdown,
    ConvergenceLadderStep, DcbConvergenceLadder, DcbImagPolCurve, NuclearRadiusSensitivity,
    SigmaInfConfig, SigmaInfEngine, Tier1CcsdptConfig, Tier1CcsdptSummary,
};
#[cfg(feature = "dcb")]
pub use dcb::RecoilMode;
pub use divalent::{DivalentAtom, DivalentLevel, DivalentPairConfig, E1Source};
pub use fields::{
    clausius_mossotti, clausius_mossotti_dn_unc, compute_breit_rabi, compute_cooling_properties,
    compute_lifetime, compute_single_photon_drive, compute_stark_map, compute_zeeman_map,
    single_atom_dressed_energy_au, BreitRabiLevel, BreitRabiPoint, BreitRabiResult, CoolingResult,
    CoolingTransition, DielectricEstimate, LifetimeResult, SinglePhotonDriveResult, StarkResult,
    ZeemanResult,
};
pub use fugu_core::nucleus::{default_r_rms_fm, default_r_rms_unc_fm, NuclearModel};
pub use hyperfine_a::{
    hyperfine_a, hyperfine_a_auto_qdt, hyperfine_a_qdt_scaled, hyperfine_a_qdt_scaled_with_ritz,
    hyperfine_a_with_cache, qdt_hyperfine_scale, ritz_qdt_state, HyperfineAOutput,
    HyperfineMagnetizationModel, NuclearInputs, QdtHyperfineScaling, QdtState, StoredHyperfine,
};
pub use hyperfine_mqdt::{
    core_polarization_mu_poly, core_polarization_quantum_defect, hydrogenic_fs_mu_shift,
    HyperfineMqdtAtom, HyperfineMqdtLevel, HyperfinePairConfig,
};
pub use method::Method;
pub use mqdt_fit::{
    assign_and_predict_queries, asymptotic_mu_ref, build_anchor_mqdt_fit_input,
    build_builtin_mqdt_fit_input, fit_mqdt_pole_safe, MqdtBoundRoot, MqdtFitInput, MqdtFitKind,
    MqdtFitResult, MqdtLevelPoint, MqdtQueryPoint, PoleSafeMqdtModel,
};
pub use pair::{
    compute_pair_interaction, compute_pair_interaction_ext, compute_resonant_c3,
    scan_forster_resonances, DressedPairState, ForsterCandidate, ForsterScanResult, PairConfig,
    PairInteractionResult, PairSpectrumPoint,
};
pub use pair_3d::{
    compute_pair_3d, solve_single_atom_3d, BareAtomLevel, DressedSingle3DState, FieldGeometry3D,
    Pair3DConfig, SingleAtom3DResult, SingleAtomManifold,
};
pub use pair_collinear::require_rydberg_pair_state;
pub use provenance::{CalculationProvenance, ElectronicDataSource, InputMode};
pub use pulse::{
    evaluate_cz_gate_fidelity, levine_pichler_cz_drives, simulate_alkali_pulse,
    simulate_divalent_pulse, solve_pulse, AtomMask, AtomicPulseOutcome, AtomicPulseSpec,
    CzGateDiagnostics, DecaySpec, EvolutionMode, PairExchange, PairShift, PulseDrive,
    PulseEnvelope, PulseLevel, PulseProblem, PulseResult, PulseSequence, TargetSpec,
    TwoAtomDiagnostics, LEVINE_PICHLER_DELTA_OVER_OMEGA, LEVINE_PICHLER_OMEGA_TAU,
    LEVINE_PICHLER_PHASE_JUMP_RAD, MAX_HILBERT_DIM, WASM_MAX_HILBERT_DIM,
};
#[cfg(feature = "dcb")]
pub use solve::{
    execute_solve_problem, HyperfinePolicy, ProblemSpecies, SelfEnergyModel, SolveMode,
    SolveOutput, SolveProblem, SolveTask, SolveTaskResult, TrainingLevel,
};
pub use uncertainty::{
    compute_stratified_coverage, propagate_ritz_level_sigma, CoverageRecord,
    ModelDiscrepancyStatus, PoleProximityStatus, ReferenceClass, StratumCoverage,
    UncertaintyComponents,
};
