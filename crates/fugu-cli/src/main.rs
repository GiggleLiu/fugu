//! Command-line interface for `fugu`.

use std::f64::consts::PI;
use std::path::PathBuf;

use anyhow::{bail, ensure, Result};
use clap::{CommandFactory, Parser, Subcommand};
use serde::Serialize;

use fugu::angular::u_ls_to_fj_matrix;
use fugu::constants::{core_shells_by_l_znet, l_letter, CM_TO_GHZ, HA_TO_CM};
use fugu::core_df::default_cache_dir;
use fugu::fedvr::FeDvr;
use fugu::seaton::SeatonInterpolator;
use fugu::uncertainty::{
    alkali_level_unc, alkali_pair_unc, alkali_tuneout_unc, ci_rpa_magic_unc, ci_rpa_pol_unc,
    divalent_e1_lifetime_unc, divalent_level_unc, divalent_lifetime_unc, divalent_magic_unc,
    divalent_pair_ext_unc, forster_scan_unc, hyperfine_level_unc, lifetime_unc, mqdt_fit_unc,
    polarizability_unc, stark_unc, tweezer_pol_unc, zeeman_unc, E1_UNCERTAINTY_UNAVAILABLE,
};
use fugu::{
    build_anchor_mqdt_fit_input, build_builtin_mqdt_fit_input, clausius_mossotti,
    compute_ab_initio_ritz_table_bloch_qdt, compute_ab_initio_ritz_table_direct_bloch_cc,
    compute_breit_rabi, compute_cooling_properties, compute_dcb_ccsdpt_imag_pol_and_c6,
    compute_lifetime, compute_nuclear_radius_sensitivity, compute_pair_interaction,
    compute_pair_interaction_ext, compute_resonant_c3, compute_single_photon_drive,
    compute_stark_map, compute_zeeman_map, exact_hydrogen_e2_fedvr, fit_mqdt_pole_safe, list_atoms,
    load_atom, load_atom_file, run_tier1_monovalent_with_rpa, scan_forster_resonances,
    solve_divalent_ci_rpa_cached, solve_divalent_clock_4c, try_run_tier1_monovalent_ccsdpt,
    try_run_tier1_monovalent_ccsdpt_with_rpa, validate_closed_core, AlkaliAtom, BlochQdtCbsConfig,
    BreitMode, DcbConfig, DiracFockAtom, DirectBlochCcConfig, DivalentAtom,
    DivalentBlochMqdtWorkspace, DivalentCiConfig, DivalentClock4cConfig, DivalentPairConfig,
    E1Source, HyperfineMqdtAtom, HyperfinePairConfig, LccsdConfig, Method, MqdtFitInput,
    NuclearModel, NuclearRadiusSensitivity, PairConfig, QedConfig, QedModel, Rpa4cSolution,
    SigmaInfConfig, SigmaInfEngine, StateSpec, Tier1CcsdptConfig, TweezerBeam,
};

mod datasheet;
mod isotope_fit;
mod transition;

const CONTRACT_VERSION: &str = "0.6.0";

#[derive(Parser, Debug)]
#[command(
    name = "fugu",
    version,
    about = "Relativistic atomic structure and Rydberg-array calculator for neutral atoms and trapped ions"
)]
struct Cli {
    /// Emit machine-readable JSON instead of formatted terminal tables
    #[arg(long, global = true)]
    json: bool,

    /// Disable disk caching of converged relativistic atomic cores
    #[arg(long, global = true)]
    no_cache: bool,

    /// Load species parameters from an external atom JSON file instead of the built-in catalog
    #[arg(long, global = true)]
    atom_file: Option<PathBuf>,

    /// Run zero-catalog ab initio ZORA DFCP + j-subshell RPA solver for arbitrary atomic number Z
    #[arg(long, global = true)]
    ab_initio_z: Option<u32>,

    /// Ab initio solver method for --ab-initio-z: `zora` (default), `dcb` (4c Bloch-QDT), or `ccsdpt` (4c CBS-EA-CCSD(T))
    #[arg(long, global = true, value_parser = ["zora", "dcb", "ccsdpt"])]
    ab_initio_mode: Option<String>,

    /// Alias for `--ab-initio-mode dcb` (4-component DCB+QED+Dirac-Bloch QDT)
    #[arg(long, global = true)]
    ab_initio_dcb: bool,

    /// Alias for `--ab-initio-mode ccsdpt` (4c DCB+QED+Dirac-Bloch QDT calibrated ab initio with CBS-EA-CCSD(T))
    #[arg(long, global = true)]
    ab_initio_ccsdpt: bool,

    /// Atomic mass in u used with --ab-initio-z (defaults to standard mass estimate for Z)
    #[arg(long, global = true)]
    mass: Option<f64>,

    /// Ionic charge used with --ab-initio-z: 0 for neutral (Z_net=1), 1 for singly charged ion (Z_net=2)
    #[arg(long, global = true, default_value_t = 0)]
    charge: u32,

    /// Comma-delimited isotope-shift row IDs. Withhold their full measurement groups.
    #[arg(long, global = true, value_delimiter = ',')]
    holdout: Vec<String>,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Inspect the provenance-backed built-in isotope database
    Atom {
        #[command(subcommand)]
        action: AtomAction,
    },
    /// Compute binding energy, quantum defect, and channel fractions for a single state
    Level {
        /// Isotope name (e.g. 1H, 87Rb, 40Ca+, 88Sr, 171Yb) or state label when --ab-initio-z is set
        species: String,
        /// State label (e.g. 70S1/2, 53D3/2, 15_1D2, 54_F1/2); omit if <species> is the state under --ab-initio-z
        state: Option<String>,
        /// Use pure ab initio ZORA DFCP eigenvalues for low-n alkali/ion states instead of calibrated anchors
        #[arg(long)]
        ab_initio: bool,
    },
    /// Compute the magnetic-dipole hyperfine constant of a one-valence state
    Hyperfine {
        /// Isotope and optional ionic charge (e.g. 87Rb or 43Ca+)
        species: String,
        /// Fine-structure state (e.g. 5S1/2)
        state: String,
    },
    /// Tabulate a Rydberg series over principal quantum numbers n_min..=n_max
    Series {
        /// Isotope name (optional when --ab-initio-z is set)
        species: Option<String>,
        /// Orbital angular momentum l (0=S, 1=P, 2=D, 3=F, 4=G)
        #[arg(long)]
        l: usize,
        /// Total electronic angular momentum J (e.g. 0.5, 1.5, 2.0; optional when --f is set)
        #[arg(long, default_value_t = 0.0)]
        j: f64,
        /// Spin S (0 or 1 for even divalent atoms; ignored for alkalis and --f hyperfine series)
        #[arg(long, default_value_t = 0)]
        s: usize,
        /// Total hyperfine angular momentum F for odd divalent isotopes (e.g. 0.5, 1.5 for 171Yb; 4.5 for 87Sr)
        #[arg(long)]
        f: Option<f64>,
        /// Starting principal quantum number n (or nu_min for --f hyperfine series)
        #[arg(long, default_value_t = 10)]
        n_min: usize,
        /// Ending principal quantum number n (or nu_max for --f hyperfine series)
        #[arg(long, default_value_t = 30)]
        n_max: usize,
    },
    /// Compute transition frequency, vacuum wavelength, E1/E2 matrix element, and microwave Rabi drive
    Transition(transition::Args),
    /// Compute radiative (T=0) and blackbody-radiation (T>0) lifetime and dominant decay channels
    Lifetime {
        /// Isotope name (or state label when --ab-initio-z is set)
        species: String,
        /// State label (e.g. 70S1/2, 61_3S1, 4P3/2)
        state: Option<String>,
        /// Blackbody radiation temperature in Kelvin (0 for radiative only)
        #[arg(long, default_value_t = 300.0)]
        temp: f64,
    },
    /// Compute laser-cooling and MOT parameters (wavelength, linewidth, I_sat, v_rec, T_D, T_r, a_max)
    Cooling {
        /// Isotope or ion name (e.g. 87Rb, 133Cs, 88Sr, 171Yb, 40Ca+)
        species: String,
    },
    /// Compute exact Breit-Rabi hyperfine Zeeman curves and clock sensitivity from B_min to B_max
    BreitRabi {
        /// Alkali isotope name with ground hyperfine structure (e.g. 87Rb, 133Cs)
        species: String,
        /// Minimum magnetic field in Gauss
        #[arg(long, default_value_t = 0.0)]
        b_min: f64,
        /// Maximum magnetic field in Gauss
        #[arg(long, default_value_t = 100.0)]
        b_max: f64,
        /// Number of magnetic-field grid points
        #[arg(long, default_value_t = 11)]
        steps: usize,
    },
    /// Export a versioned static JSON bundle for the AMO Atomic Properties web catalog
    CatalogExport {
        /// Output directory where catalog.json and per-species JSON files are written
        #[arg(long, default_value = "target/catalog")]
        out_dir: PathBuf,
        /// Comma-separated list of species to export, or "all" for all 28 built-in isotopes
        #[arg(long, default_value = "all")]
        species: String,
        /// Step in principal quantum number n for the Rydberg series tables (n = 30..=100)
        #[arg(long, default_value_t = 1)]
        n_step: usize,
    },
    /// Compute dynamic polarizability, finite-waist ponderomotive tweezer shift, and vapor dielectric constant
    Pol {
        /// Isotope name (e.g. 1H, 87Rb, 40Ca+, 88Sr+) or state label when --ab-initio-z is set
        species: String,
        /// State label (e.g. 1S1/2, 5S1/2, 4S1/2, 70S1/2)
        state: Option<String>,
        /// Vacuum laser wavelength in nm (0 for static DC polarizability)
        #[arg(long, default_value_t = 0.0)]
        wavelength: f64,
        /// Optional atomic vapor number density in m^-3 for Clausius-Mossotti dielectric constant
        #[arg(long)]
        density: Option<f64>,
        /// Optional optical tweezer 1/e^2 beam waist in um for finite-waist ponderomotive averaging
        #[arg(long)]
        waist_um: Option<f64>,
        /// Optical tweezer beam profile when --waist-um is set: gaussian (TEM00) or bottle (LG01)
        #[arg(long, default_value = "gaussian")]
        beam: String,
        /// Magnetic projection m_j for finite-waist angular averaging (defaults to +J)
        #[arg(long, allow_hyphen_values = true)]
        mj: Option<f64>,
        /// Optional tweezer optical power in mW for AC Stark trap shift and radial depth in MHz
        #[arg(long)]
        power_mw: Option<f64>,
    },
    /// Find ground-state tune-out wavelength (alkali/ion) or clock magic wavelength (divalent)
    Tuneout {
        /// Isotope name (e.g. 87Rb, 39K, 40Ca+, 24Mg, 40Ca, 88Sr, 174Yb; optional with --ab-initio-z)
        species: Option<String>,
        /// Optional hyperfine state suffix for alkalis (e.g. 5S1/2_F1)
        #[arg(long)]
        state: Option<String>,
        /// Solve divalent 1S0-3P0 clock magic wavelength from first-principles two-electron CI+MBPT(GW)+TDHF-RPA (zero dipole tables)
        #[arg(long)]
        ab_initio_ci: bool,
        /// Disable optional NIST excitation-energy calibration in --ab-initio-ci mode (pure zero-shot)
        #[arg(long)]
        zero_shot: bool,
    },
    /// Compute a non-perturbative DC Stark map and scalar polarizability
    Stark {
        /// Isotope name (or state label when --ab-initio-z is set)
        species: String,
        /// Target state label (e.g. 70S1/2, 61_3S1, 54_F1/2)
        state: Option<String>,
        /// Minimum DC electric field in V/cm
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
        e_min: f64,
        /// Maximum DC electric field in V/cm
        #[arg(long, default_value_t = 0.6, allow_hyphen_values = true)]
        e_max: f64,
        /// Number of field grid points
        #[arg(long, default_value_t = 13)]
        steps: usize,
        /// Magnetic projection m_j or m_F (defaults to +J or +F)
        #[arg(long, allow_hyphen_values = true)]
        mj: Option<f64>,
        /// Principal quantum number basis window ±dn
        #[arg(long, default_value_t = 2)]
        dn: usize,
        /// Maximum orbital angular momentum included in Stark manifold
        #[arg(long, default_value_t = 4)]
        l_max: usize,
    },
    /// Compute linear Zeeman and diamagnetic shifts in an external magnetic field
    Zeeman {
        /// Isotope name (or state label when --ab-initio-z is set)
        species: String,
        /// Target state label (e.g. 70S1/2, 16_1D2, 54_F1/2)
        state: Option<String>,
        /// Minimum magnetic field in Gauss
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
        b_min: f64,
        /// Maximum magnetic field in Gauss
        #[arg(long, default_value_t = 100.0, allow_hyphen_values = true)]
        b_max: f64,
        /// Number of magnetic field grid points
        #[arg(long, default_value_t = 11)]
        steps: usize,
        /// Magnetic projection m_j or m_F (defaults to +J or +F)
        #[arg(long, allow_hyphen_values = true)]
        mj: Option<f64>,
        /// Principal quantum number basis window ±dn
        #[arg(long, default_value_t = 1)]
        dn: usize,
    },
    /// Compute asymptotic C5/C6/C8, blockade radius, Forster channels, and V(R, theta) with optional (E, B) fields
    Pair {
        /// Isotope name (or state label when --ab-initio-z is set)
        species: String,
        /// Single-atom target state (e.g. 70S1/2, 53D3/2, 60_1S0, 61_3S1, 54_F1/2)
        state: Option<String>,
        /// Optional second isotope name for heteronuclear pairs (e.g. 133Cs; defaults to <species>)
        #[arg(long)]
        species2: Option<String>,
        /// Optional second atom state (e.g. 84S1/2; defaults to <state>)
        #[arg(long)]
        state2: Option<String>,
        /// Minimum interatomic distance in um
        #[arg(long, default_value_t = 3.5)]
        r_min: f64,
        /// Maximum interatomic distance in um
        #[arg(long, default_value_t = 12.0)]
        r_max: f64,
        /// Number of distance points
        #[arg(long, default_value_t = 18)]
        steps: usize,
        /// Angle theta in degrees between quantization axis z and interatomic axis R
        #[arg(long, default_value_t = 0.0)]
        theta: f64,
        /// Azimuthal angle phi in degrees of interatomic axis R in the lab xy-plane (3D non-collinear mode)
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
        phi: f64,
        /// Magnetic projection m_j or m_F for atom 1 (defaults to +J or +F)
        #[arg(long, allow_hyphen_values = true)]
        mj: Option<f64>,
        /// Magnetic projection m_j or m_F for atom 2 (defaults to --mj if homonuclear, else +J2)
        #[arg(long, allow_hyphen_values = true)]
        mj2: Option<f64>,
        /// External DC electric field E_z in V/cm
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
        e_field: f64,
        /// Optional 3D electric field vector `Ex,Ey,Ez` in V/cm (overrides --e-field for non-collinear fields)
        #[arg(long, allow_hyphen_values = true)]
        e_vec: Option<String>,
        /// External magnetic field B_z in Gauss
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
        b_field: f64,
        /// Optional 3D magnetic field vector `Bx,By,Bz` in Gauss (overrides --b-field for non-collinear fields)
        #[arg(long, allow_hyphen_values = true)]
        b_vec: Option<String>,
        /// Maximum electrostatic multipole order: 3 (R^-3 C6), 4 (+R^-4 C8), or 5 (+R^-5 C5)
        #[arg(long, default_value_t = 3)]
        multipole_order: usize,
        /// Reference laser Rabi frequency in MHz for blockade radius R_b = (|C6|/Omega)^(1/6)
        #[arg(long, default_value_t = 2.0)]
        omega_mhz: f64,
        /// Principal quantum number basis window ±dn
        #[arg(long, default_value_t = 5)]
        dn: usize,
        /// Run a near-resonant Forster channel scan instead of a pair potential curve (unified entry point)
        #[arg(long)]
        forster: bool,
        /// Maximum zero-field Forster defect window |Delta_0| in MHz (used with --forster)
        #[arg(long, default_value_t = 500.0)]
        max_defect_mhz: f64,
    },
    /// Scan near-resonant Forster pair channels and solve electric tuning fields E_res
    Forster {
        /// Isotope name for atom 1 (or state label when --ab-initio-z is set)
        species: String,
        /// Target state for atom 1 (e.g. 59D3/2, 54_F3/2)
        state: Option<String>,
        /// Optional second isotope name for heteronuclear scan (defaults to <species>)
        #[arg(long)]
        species2: Option<String>,
        /// Optional second atom state (defaults to <state>)
        #[arg(long)]
        state2: Option<String>,
        /// Magnetic projection m_j or m_F for atom 1 (defaults to +J or +F)
        #[arg(long, allow_hyphen_values = true)]
        mj: Option<f64>,
        /// Magnetic projection m_j or m_F for atom 2 (defaults to --mj or +J2)
        #[arg(long, allow_hyphen_values = true)]
        mj2: Option<f64>,
        /// Angle theta in degrees between quantization axis z and interatomic axis R
        #[arg(long, default_value_t = 0.0)]
        theta: f64,
        /// Maximum zero-field Forster defect window |Delta_0| in MHz
        #[arg(long, default_value_t = 500.0)]
        max_defect_mhz: f64,
        /// Principal quantum number search window ±dn
        #[arg(long, default_value_t = 4)]
        dn: usize,
        /// Maximum DC electric field in V/cm searched for exact Forster tuning E_res
        #[arg(long, default_value_t = 2.0)]
        max_e_field: f64,
        /// Maximum number of ranked channels to display
        #[arg(long, default_value_t = 10)]
        top: usize,
    },
    /// Fit a pole-safe, structurally cross-validated Lu-Fano MQDT model with SVD identifiability guard
    FitMqdt {
        /// Divalent isotope name (e.g. 88Sr, 174Yb) used when --input is omitted
        #[arg(long, default_value = "88Sr")]
        species: String,
        /// Series to fit: coupled `1D2,3D2` or single series (`1S0`, `3S1`, `1P1`, etc.)
        #[arg(long, default_value = "1D2,3D2")]
        series: String,
        /// Optional path to a custom MqdtFitInput JSON file
        #[arg(long)]
        input: Option<PathBuf>,
        /// Cross-validation scheme: structural leave-block-out (`structural`)
        #[arg(long, default_value = "structural")]
        cv_split: String,
        /// Train on the catalog's measured anchor energies instead of model-evaluated levels (coupled 1D2,3D2 only)
        #[arg(long)]
        from_anchors: bool,
        /// Hold out levels with n > N from the fit and report their prediction residuals
        #[arg(long)]
        train_n_max: Option<usize>,
    },
    /// Fit measured isotope shifts and charge-radius priors, sharing radii for joint inputs
    FitIsotopeShifts {
        /// JSON with z, optional grounds by species, and shift rows tagged with species
        rows: PathBuf,
    },
    /// Run built-in numerical and literature physics verification checks
    Verify {
        /// Run the full 69-case user-workflow benchmark suite across all commands and species
        #[arg(long)]
        all: bool,
    },
    /// Run pure ab initio 4-component Dirac-Coulomb-Breit + QED + 4c RPA + LCCSD (zero lambda_l scaling)
    Dcb {
        /// Nuclear charge Z (e.g. 3=Li, 37=Rb, 55=Cs, 87=Fr; use --ion-charge 1 for 20=Ca+, 38=Sr+, 56=Ba+, 88=Ra+)
        #[arg(long)]
        z: u32,
        /// Optional isotope mass number A for Angeli & Marinova (2013) Fermi nuclear radius
        #[arg(long)]
        mass_number: Option<u32>,
        /// Ionic charge (0 for neutral alkali Z_net=1; 1 for singly charged ion Z_net=2; overrides global --charge)
        #[arg(long, default_value_t = 0)]
        ion_charge: u32,
        /// Disable static Breit interaction (Dirac-Coulomb only)
        #[arg(long, conflicts_with = "gaunt_only")]
        no_breit: bool,
        /// Use Gaunt magnetic interaction only (omit retardation)
        #[arg(long)]
        gaunt_only: bool,
        /// Disable Flambaum-Ginges QED radiative potential
        #[arg(long)]
        no_qed: bool,
        /// QED radiative potential model: fg2005 (default) or gb2016
        #[arg(long, default_value = "fg2005")]
        qed_model: String,
        /// Run 4c DKB Dirac-Fock + 4c RPA only (skip all-order LCCSD)
        #[arg(long)]
        df_only: bool,
        /// Maximum orbital angular momentum l_max for DKB basis and LCCSD
        #[arg(long, default_value_t = DcbConfig::COMMAND_L_MAX, default_value_if("divalent_e1", "true", "6"))]
        l_max: usize,
        /// Number of sinh B-spline knot spans
        #[arg(long, default_value_t = DcbConfig::COMMAND_N_SPANS, default_value_if("divalent_e1", "true", "36"))]
        n_spans: usize,
        /// Number of virtual orbitals per kappa kept in LCCSD active space
        #[arg(long, default_value_t = DcbConfig::COMMAND_N_VIRT)]
        n_virt: usize,
        /// Cavity radius R in Bohr radii
        #[arg(long, default_value_t = DcbConfig::COMMAND_R_MAX, default_value_if("divalent_e1", "true", "26"))]
        r_max: f64,
        /// Minimum core orbital energy (Ha) correlated in LCCSD (0.0 correlates all core shells)
        #[arg(long, default_value_t = DcbConfig::COMMAND_CORE_MIN_HA, allow_hyphen_values = true)]
        core_min_ha: f64,
        /// Run 4c relativistic divalent clock solver (`V^{N-2}` CI + Sigma_1^(inf) + Sigma_2^(RPA) + 4c RPA + open-core 3p1h)
        #[arg(long)]
        divalent_clock: bool,
        /// Compute the four-component low-lying two-valence E1 table
        #[arg(long, requires = "mass_number", conflicts_with_all = ["divalent_clock", "ccsdpt", "bloch_qdt", "bloch_mqdt", "df_only", "frozen_core", "no_qed", "no_breit", "gaunt_only", "ion_charge", "qed_model", "core_min_ha", "n_virt"])]
        divalent_e1: bool,
        /// Match CI roots to this isotope's catalog and include measured-frequency E1 rates
        #[arg(long, requires = "divalent_e1")]
        atom: Option<String>,
        /// Valence orbitals per kappa for l <= 2 in the low-lying E1 table
        #[arg(long, requires = "divalent_e1")]
        n_orb: Option<usize>,
        /// Evaluate the E1 RPA operator at each CI transition frequency
        #[arg(long, hide = true, requires = "divalent_e1")]
        rpa_at_transition: bool,
        /// Keep shallow core shells frozen in `--divalent-clock` mode (ablation against open-core `2v + 3p1h`)
        #[arg(long)]
        frozen_core: bool,
        /// Use focal nonlinear `CBS-EA-CCSD(T)` triples (with all-order Brueckner + full-core 4c RPA dipoles, or as ab initio calibration for `--bloch-qdt`/`--bloch-mqdt`)
        #[arg(long, conflicts_with = "df_only")]
        ccsdpt: bool,
        /// Also evaluate imaginary-frequency 4c TDHF-RPA dynamic polarizability and homonuclear ground-state Casimir-Polder `C6` (`E_h a0^6`) in `--ccsdpt` mode
        #[arg(long, requires = "ccsdpt", conflicts_with_all = ["divalent_clock", "bloch_qdt", "bloch_mqdt"])]
        c6: bool,
        /// Run pure ab initio 4c Dirac-Bloch R-matrix QDT Ritz quantum-defect extractor across S1/2..G9/2
        #[arg(long, conflicts_with_all = ["divalent_clock", "bloch_mqdt", "df_only"])]
        bloch_qdt: bool,
        /// Use direct threshold Dirac-Bloch R-matrix `EA-CCSD(T)` + 2b-Gaunt + Shabaev SMS + Bethe-Goldstone high-l pp-ladder CBS tail inside `--bloch-qdt`
        #[arg(long, requires = "bloch_qdt", conflicts_with = "ccsdpt")]
        direct_cc: bool,
        /// Upgrade `--direct-cc` from perturbative `EA-CCSD(T)` to full iterative on-the-fly `EA-CCSDT-1b` (`l <= 2`)
        #[arg(long, requires = "direct_cc")]
        ccsdt: bool,
        /// Optional maximum coupled-cluster angular momentum `l_cc` for `--direct-cc` (`4` default, `5` high precision)
        #[arg(long, requires = "direct_cc")]
        l_cc: Option<usize>,
        /// Run pure ab initio 4c divalent Dirac-Bloch R-matrix MQDT across all 8 (J, parity) sectors
        #[arg(long, conflicts_with_all = ["divalent_clock", "bloch_qdt", "df_only"])]
        bloch_mqdt: bool,
    },
    /// Generate a certified pure ab initio 4c Dirac-Bloch Ritz table (`schema_version = 2` AtomData JSON)
    Ritz {
        /// Nuclear charge Z (e.g. 3=Li, 11=Na, 20=Ca+, 37=Rb, 55=Cs, 87=Fr)
        #[arg(long)]
        z: u32,
        /// Optional isotope mass number A for Fermi nuclear radius and reduced mass
        #[arg(long)]
        mass_number: Option<u32>,
        /// Optional exact nuclear mass in atomic mass units (defaults to mass_number or standard atomic weight)
        #[arg(long)]
        mass: Option<f64>,
        /// Ionic charge (0 for neutral alkali Z_net=1; 1 for singly charged ion Z_net=2)
        #[arg(long, default_value_t = 0)]
        ion_charge: u32,
        /// Certified 4c QDT generator tier: `bloch-qdt` (fast Sigma^(inf)), `ccsdpt` (CBS-EA-CCSD(T)), or `direct-cc`
        #[arg(long, default_value = "bloch-qdt")]
        method: String,
        /// Optional maximum coupled-cluster angular momentum `l_cc` for `direct-cc` (default 4)
        #[arg(long)]
        l_cc: Option<usize>,
        /// Optional output file path for writing a standalone `--atom-file`-compatible JSON record
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Execute a native JSON problem file in spectrum-free or measured-assisted mode (data-free safe)
    Solve {
        /// Path to the JSON SolveProblem file
        #[arg(long)]
        problem: PathBuf,
        /// Optional output path for SolveOutput JSON (prints to stdout if omitted)
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Emit machine-readable CLI contract metadata for manual generation
    Reference,
}

#[derive(Subcommand, Debug)]
enum AtomAction {
    /// List all built-in isotopes
    List,
    /// Show provenance-backed constants and parameters for one isotope
    Show {
        /// Isotope name (e.g. 87Rb, 88Sr)
        species: String,
    },
}

#[derive(Serialize)]
struct ReferenceDoc {
    contract_version: String,
    binary: String,
    about: String,
    commands: Vec<CmdMeta>,
}

#[derive(Serialize)]
struct CmdMeta {
    name: String,
    about: String,
    args: Vec<ArgMeta>,
}

#[derive(Serialize)]
struct ArgMeta {
    id: String,
    long: Option<String>,
    positional: bool,
    required: bool,
    default: Option<String>,
    help: String,
}

fn build_reference() -> ReferenceDoc {
    let cmd = Cli::command();
    let mut commands = Vec::new();
    for sc in cmd.get_subcommands() {
        let mut args = Vec::new();
        for a in sc.get_arguments() {
            if a.get_id() == "help" || a.get_id() == "version" {
                continue;
            }
            let default = a.get_default_values().first().map(|v| v.to_string_lossy().into_owned());
            args.push(ArgMeta {
                id: a.get_id().to_string(),
                long: a.get_long().map(|s| format!("--{s}")),
                positional: a.is_positional(),
                required: a.is_required_set(),
                default,
                help: a.get_help().map(|h| h.to_string()).unwrap_or_default(),
            });
        }
        commands.push(CmdMeta {
            name: sc.get_name().to_string(),
            about: sc.get_about().map(|h| h.to_string()).unwrap_or_default(),
            args,
        });
    }
    ReferenceDoc {
        contract_version: CONTRACT_VERSION.to_string(),
        binary: "fugu".to_string(),
        about: cmd.get_about().map(|h| h.to_string()).unwrap_or_default(),
        commands,
    }
}

fn default_mass_for_z(z: u32) -> f64 {
    match z {
        1 => 1.007825,
        2 => 4.002603,
        3 => 7.016003,
        4 => 9.012183,
        11 => 22.989769,
        12 => 23.985042,
        19 => 38.963706,
        20 => 39.962591,
        30 => 63.929142,
        37 => 86.909181,
        38 => 87.905613,
        48 => 113.903365,
        55 => 132.905452,
        56 => 137.905247,
        70 => 173.938866,
        80 => 199.968326,
        87 => 223.019736,
        88 => 226.025410,
        _ => (2.15 * (z as f64)).max(1.0),
    }
}

fn load_species(cli: &Cli, species: Option<&str>) -> Result<fugu::AtomData> {
    if let Some(z) = cli.ab_initio_z {
        let m = cli.mass.unwrap_or_else(|| default_mass_for_z(z));
        let mode = match cli.ab_initio_mode.as_deref() {
            Some(explicit) => explicit,
            None if cli.ab_initio_ccsdpt => "ccsdpt",
            None if cli.ab_initio_dcb => "dcb",
            None => "zora",
        };
        match mode {
            "dcb" => {
                let a_est = Some(m.round().max(1.0) as u32);
                fugu::AtomData::ab_initio_dcb(z, a_est, m, cli.charge, false)
            }
            "ccsdpt" => {
                let a_est = Some(m.round().max(1.0) as u32);
                fugu::AtomData::ab_initio_dcb(z, a_est, m, cli.charge, true)
            }
            "zora" => fugu::AtomData::ab_initio(z, m, cli.charge),
            other => bail!("unsupported --ab-initio-mode '{other}' (use zora, dcb, or ccsdpt)"),
        }
    } else if let Some(ref path) = cli.atom_file {
        load_atom_file(path)
    } else {
        let sp = species.ok_or_else(|| {
            anyhow::anyhow!("missing <SPECIES> (or pass --ab-initio-z <Z> --mass <amu>)")
        })?;
        load_atom(sp)
    }
}

fn resolve_species_and_state(
    cli: &Cli,
    species: &str,
    state: Option<&str>,
) -> Result<(fugu::AtomData, String)> {
    if cli.ab_initio_z.is_some() && state.is_none() {
        let data = load_species(cli, None)?;
        Ok((data, species.to_string()))
    } else if let Some(st) = state {
        let data = load_species(cli, Some(species))?;
        Ok((data, st.to_string()))
    } else {
        bail!("missing <STATE> argument for species '{species}'")
    }
}

fn refuse_f(command: &str, supported: bool, labels: &[&str]) -> Result<()> {
    ensure!(
        supported || labels.iter().all(|label| !label.contains("_F")),
        "F is not supported by {command} for these states or options"
    );
    Ok(())
}

fn parse_field_state(command: &str, label: &str, data: &fugu::AtomData) -> Result<StateSpec> {
    refuse_f(command, !data.is_one_valence() && data.nuclear_spin_i.value > 0.0, &[label])?;
    StateSpec::parse_for_atom(label, data)
}

fn pair_valence_n_base(data: &fugu::AtomData, l: usize) -> usize {
    // The divalent ionization limit leaves one active electron on the ion.
    let core_charge = data.z_net.max(1) + u32::from(!data.is_one_valence());
    l + 1 + core_shells_by_l_znet(data.atomic_number(), core_charge, l)
}

fn is_ground_s_state(data: &fugu::AtomData, state: &StateSpec) -> bool {
    state.nu_target.is_none()
        && state.l == 0
        && state.n == pair_valence_n_base(data, 0)
        && (data.is_one_valence() || (state.s == 0.0 && state.j == 0.0))
}

fn require_rydberg_pair_state(data: &fugu::AtomData, state: &StateSpec) -> Result<()> {
    // An effective-n label is resolved directly in the FJ Rydberg ladder.
    if state.nu_target.is_some() {
        return Ok(());
    }
    let outside_domain =
        if is_ground_s_state(data, state) || state.n < pair_valence_n_base(data, state.l) {
            true
        } else if data.is_one_valence() {
            let series = format!("{}{}/2", l_letter(state.l), (2.0 * state.j).round() as i32);
            data.n_min_for_series(&series).is_some_and(|n_min| state.n < n_min)
                || data.quantum_defects.as_ref().is_some_and(|qd| {
                    qd.low_n_anchors.contains_key(&format!("{}{series}", state.n))
                })
        } else {
            let lsj = StateSpec { f: None, ..state.clone() };
            // A solved coupled ladder can take precedence over a catalog entry.
            data.mqdt
                .as_ref()
                .is_some_and(|mqdt| mqdt.low_n_levels_cm.contains_key(&lsj.display_label()))
                && DivalentAtom::new(data.clone())?
                    .level(state.n, state.l, state.s.round() as usize, state.j)?
                    .methods
                    .contains(&Method::StoredCatalog)
        };
    ensure!(
        !outside_domain,
        "pair interaction not available for {} {}. This state is outside the Rydberg model domain, \
         and there is no applicable imaginary-frequency polarizability method for this pair.",
        data.species,
        state.display_label()
    );
    Ok(())
}

fn cache_dir_for(cli: &Cli) -> Option<PathBuf> {
    if cli.no_cache {
        None
    } else {
        default_cache_dir()
    }
}

/// Keep the numeric paths stable when attaching methods to a serialized result.
fn with_methods(result: impl Serialize, methods: &[Method]) -> Result<serde_json::Value> {
    let mut value = serde_json::to_value(result)?;
    let fields = value.as_object_mut().expect("method attribution requires a result object");
    if let Some(detail) = fields.remove("method") {
        fields.insert("method_detail".into(), detail);
    }
    fields.insert("method".into(), serde_json::to_value(methods)?);
    Ok(value)
}

fn bloch_methods(ccsdpt: bool, iterative_triples: bool) -> Vec<Method> {
    let mut methods = vec![Method::DiracBlochQdt];
    if iterative_triples {
        methods.insert(0, Method::Ccsdt1b);
    } else if ccsdpt {
        methods.insert(0, Method::CcsdPerturbativeTriples);
    }
    methods
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let cache = cache_dir_for(&cli);

    match &cli.command {
        Commands::FitIsotopeShifts { rows } => isotope_fit::run(rows, &cli.holdout)?,
        Commands::Reference => {
            println!("{}", serde_json::to_string_pretty(&build_reference())?);
        }
        Commands::Atom { action } => match action {
            AtomAction::List => {
                let all = list_atoms()?;
                if cli.json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(
                            &all.iter()
                                .map(|atom| with_methods(atom, &[Method::StoredCatalog]))
                                .collect::<Result<Vec<_>>>()?
                        )?
                    );
                } else {
                    println!("Built-in isotopes ({} total)", all.len());
                    println!(
                        "──────────────────────────────────────────────────────────────────────"
                    );
                    println!(
                        "  {:<7} {:>3}  {:<9} {:<14} {:>12}  {:>4}  {:>8}",
                        "species", "Z", "class", "core", "Ip [cm⁻¹]", "I", "α_d"
                    );
                    for a in &all {
                        println!(
                            "  {:<7} {:>3}  {:<9} {:<14} {:>12.4}  {:>4.1}  {:>8.3}",
                            a.species,
                            a.atomic_number(),
                            a.atom_class,
                            a.core,
                            a.ip_cm.value,
                            a.nuclear_spin_i.value,
                            a.alpha_d_core_au.value
                        );
                    }
                }
            }
            AtomAction::Show { species } => {
                let a = load_species(&cli, Some(species))?;
                if cli.json {
                    let mut output = with_methods(&a, &[Method::StoredCatalog])?;
                    if !a.ionization_methods.is_empty() {
                        output["field_methods"] = serde_json::json!({
                            "Ip_cm": a.ionization_methods,
                            "R_mu_cm": [Method::HydrogenAnalytic],
                        });
                        if a.quantum_defects.is_some() {
                            output["field_methods"]["quantum_defects"] =
                                serde_json::to_value(&a.ionization_methods)?;
                            output["field_methods"]["alpha_d_core_au"] =
                                serde_json::json!([Method::DiracFockRpa]);
                            output["field_methods"]["alpha_q_core_au"] =
                                serde_json::json!([Method::DiracFockRpa]);
                        }
                    }
                    println!("{}", serde_json::to_string_pretty(&output)?);
                } else {
                    println!("Isotope {}", a.species);
                    println!(
                        "──────────────────────────────────────────────────────────────────────"
                    );
                    println!("  class            {} (Z_net = {})", a.atom_class, a.z_net);
                    println!("  Z                {} ({})", a.atomic_number(), a.z.source);
                    println!("  core             {}", a.core);
                    println!(
                        "  mass             {:.9} {} ({})",
                        a.mass_amu.value, a.mass_amu.unit, a.mass_amu.source
                    );
                    println!("  nuclear spin I   {:.1}", a.nuclear_spin_i.value);
                    if let Some(ip_u) = a.ip_cm.uncertainty {
                        println!(
                            "  Ip               {:.6} ± {:.6} cm⁻¹ ({})",
                            a.ip_cm.value, ip_u, a.ip_cm.source
                        );
                    } else {
                        println!(
                            "  Ip               {:.6} cm⁻¹ ({})",
                            a.ip_cm.value, a.ip_cm.source
                        );
                    }
                    println!("  R_μ              {:.6} cm⁻¹", a.r_mu_cm.value);
                    println!(
                        "  α_d (core)       {:.4} a₀³ ({})",
                        a.alpha_d_core_au.value, a.alpha_d_core_au.source
                    );
                    if let Some(ref hfs) = a.ground_hfs_ghz {
                        println!(
                            "  ground HFS       {:.9} {} ({})",
                            hfs.value, hfs.unit, hfs.source
                        );
                    }
                    if !a.excited_core_thresholds_cm.is_empty() {
                        println!("\nExcited ionic-core thresholds [cm⁻¹]");
                        for (k, v) in &a.excited_core_thresholds_cm {
                            println!("  {:<16} {:>12.4}", k, v);
                        }
                    }
                }
            }
        },
        Commands::Level { species, state, ab_initio } => {
            let (data, state_str) = resolve_species_and_state(&cli, species, state.as_deref())?;
            let sp = StateSpec::parse_for_atom(&state_str, &data)?;
            if data.is_one_valence() {
                // `--ab-initio` uses the unscaled solver: the calibrated one fits its low-n
                // eigenvalues to the measured anchors and would just echo them.
                let atom = AlkaliAtom::new_with_options(data, cache.as_deref(), !*ab_initio)?;
                let lv = atom.level_resolved(&sp, *ab_initio)?;
                let unc = alkali_level_unc(&atom.data, &lv);
                if cli.json {
                    #[derive(Serialize)]
                    struct LevelWrap<'a> {
                        #[serde(flatten)]
                        level: &'a fugu::AlkaliLevel,
                        uncertainty: fugu::uncertainty::LevelUncertainty,
                    }
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&with_methods(
                            LevelWrap { level: &lv, uncertainty: unc },
                            &lv.methods
                        )?)?
                    );
                } else {
                    println!("Level {} {}", lv.species, sp.display_label());
                    println!(
                        "──────────────────────────────────────────────────────────────────────"
                    );
                    println!(
                        "  binding energy   {:.6} ± {:.6} cm⁻¹   ({:.6} ± {:.6} GHz)",
                        lv.binding_energy_cm,
                        unc.binding_energy_cm_unc,
                        lv.binding_energy_ghz,
                        unc.binding_energy_ghz_unc
                    );
                    println!("  energy (a.u.)    {:.10} Ha", lv.energy_au);
                    println!("  effective n*     {:.7}", lv.nu);
                    println!("  quantum defect   {:.7}", lv.quantum_defect);
                    println!("  RPA core α_d     {:.4} a₀³", atom.core.alpha_d_rpa_0);
                    if let Some(hf) = &lv.hyperfine {
                        println!(
                            "  hyperfine A      {:.8} MHz ({}, {})",
                            hf.a_mhz, hf.kind, hf.source
                        );
                        println!("  hyperfine shift  {:+.8} MHz", hf.shift_mhz);
                    }
                    println!("  method           {}", lv.method);
                    println!("  est. 1σ          {}", unc.basis);
                    if let Some(ref c) = unc.caveat {
                        println!("  caveat           {c}");
                    }
                }
            } else if sp.f.is_some() {
                let hf = HyperfineMqdtAtom::new(data)?;
                let lv = hf.level_resolved(&sp)?;
                let unc = hyperfine_level_unc(&lv);
                let input_number_kind = if sp.nu_target.is_some() {
                    "effective_quantum_number"
                } else {
                    "principal_quantum_number"
                };
                if cli.json {
                    #[derive(Serialize)]
                    struct HfLevelWrap {
                        #[serde(flatten)]
                        level: fugu::HyperfineMqdtLevel,
                        input_number_kind: &'static str,
                        uncertainty: fugu::uncertainty::LevelUncertainty,
                    }
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&HfLevelWrap {
                            level: lv,
                            input_number_kind,
                            uncertainty: unc
                        })?
                    );
                } else {
                    println!("Hyperfine FJ MQDT level {} {}", lv.species, lv.display_label());
                    println!(
                        "──────────────────────────────────────────────────────────────────────"
                    );
                    println!(
                        "  total energy     {:.6} ± {:.5} cm⁻¹",
                        lv.energy_cm, unc.binding_energy_cm_unc
                    );
                    println!(
                        "  binding energy   {:.6} ± {:.5} cm⁻¹   ({:.4} ± {:.4} GHz)",
                        lv.binding_energy_cm,
                        unc.binding_energy_cm_unc,
                        lv.binding_energy_cm * CM_TO_GHZ,
                        unc.binding_energy_ghz_unc
                    );
                    println!("  effective ν      {:.7}  (ref upper Fc threshold)", lv.nu);
                    println!("  input number     {}", input_number_kind.replace('_', " "));
                    println!(
                        "  spin character   singlet = {:.4},  triplet = {:.4},  open = {:.4}",
                        lv.singlet_fraction, lv.triplet_fraction, lv.open_channel_fraction
                    );
                    println!("  Lande g_F        {:.5}  (incl. radial overlap O_ii')", lv.lande_gf);
                    println!("  est. 1σ          {}", unc.basis);
                }
            } else {
                let atom = DivalentAtom::new(data)?;
                let lv = atom.level(sp.n, sp.l, sp.s.round() as usize, sp.j)?;
                let unc = divalent_level_unc(&atom.data, &lv);
                if cli.json {
                    #[derive(Serialize)]
                    struct DivLevelWrap {
                        #[serde(flatten)]
                        level: fugu::DivalentLevel,
                        uncertainty: fugu::uncertainty::LevelUncertainty,
                    }
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&DivLevelWrap {
                            level: lv,
                            uncertainty: unc,
                        })?
                    );
                } else {
                    println!("Divalent MQDT level {} {}", atom.data.species, sp.display_label());
                    println!(
                        "──────────────────────────────────────────────────────────────────────"
                    );
                    println!(
                        "  total energy     {:.6} ± {:.4} cm⁻¹",
                        lv.energy_cm, unc.binding_energy_cm_unc
                    );
                    println!(
                        "  binding energy   {:.6} ± {:.4} cm⁻¹   ({:.4} ± {:.4} GHz)",
                        lv.binding_energy_cm,
                        unc.binding_energy_cm_unc,
                        lv.binding_energy_cm * CM_TO_GHZ,
                        unc.binding_energy_ghz_unc
                    );
                    println!("  effective n*     {:.7}", lv.nu);
                    println!("  quantum defect   {:.7}", lv.quantum_defect);
                    println!(
                        "  open fraction    {:.4}  (|¹L|²={:.4}, |³L|²={:.4})",
                        lv.open_channel_fraction,
                        lv.ls_singlet_amp * lv.ls_singlet_amp,
                        lv.ls_triplet_amp * lv.ls_triplet_amp
                    );
                    println!(
                        "  closed admixture {:.4}  (Lande g_J = {:.5})",
                        1.0 - lv.open_channel_fraction,
                        lv.lande_gj
                    );
                    println!("  est. 1σ          {}", unc.basis);
                    if let Some(ref c) = unc.caveat {
                        println!("  caveat           {c}");
                    }
                }
            }
        }
        Commands::Hyperfine { species, state } => {
            let hfs = fugu::hyperfine_a(species, state).map_err(anyhow::Error::msg)?;
            let levels = &hfs.levels_of_theory;
            let values = [
                ("a_df_mhz", levels.a_df_mhz, "Dirac-Fock"),
                ("a_rpa_mhz", levels.a_rpa_mhz, "Dirac-Fock + M1 core polarization"),
                ("a_brueckner_bare_mhz", levels.a_brueckner_bare_mhz, "Brueckner"),
                (
                    "a_brueckner_rpa_mhz",
                    levels.a_brueckner_rpa_mhz,
                    "Brueckner + M1 core polarization",
                ),
                (
                    "a_brueckner_rpa_znorm_mhz",
                    levels.a_brueckner_rpa_znorm_mhz,
                    "Brueckner + M1 core polarization + residue",
                ),
            ];
            let b_reason = "quadrupole operator not implemented";
            if cli.json {
                let theory: std::collections::BTreeMap<_, _> =
                    values.into_iter().map(|(key, value, _)| (key, value)).collect();
                let mut output = serde_json::json!({
                    "species": hfs.species,
                    "state": hfs.state,
                    "a_mhz": hfs.a_mhz,
                    "method": hfs.methods,
                    "levels_of_theory": theory,
                    "bohr_weisskopf_rel_shift": levels.bohr_weisskopf_rel_shift,
                    "rpa_converged": levels.rpa_converged,
                    "nuclear": hfs.nuclear,
                    "b_mhz": null,
                    "b_reason": b_reason,
                });
                if let Some(stored) = hfs.stored_measurement {
                    output["stored"] = serde_json::to_value(stored)?;
                }
                println!("{}", serde_json::to_string_pretty(&output)?);
            } else {
                println!("Hyperfine {} {}", hfs.species, hfs.state);
                println!("  A = {:.8} MHz", hfs.a_mhz);
                for (_, value, description) in values {
                    println!("  {description:<49} {value:>14.8} MHz");
                }
                println!(
                    "  Bohr-Weisskopf shift  {:+.6}%",
                    100.0 * levels.bohr_weisskopf_rel_shift
                );
                println!(
                    "  nuclear spin I = {}, μ = {} μ_N ({})",
                    hfs.nuclear.spin, hfs.nuclear.mu_n, hfs.nuclear.source
                );
                if let Some(stored) = hfs.stored_measurement {
                    println!("  stored measurement  {:.8} MHz ({})", stored.a_mhz, stored.source);
                }
                println!("  B unavailable ({b_reason})");
            }
        }
        Commands::Series { species, l, j, s, f, n_min, n_max } => {
            let data = load_species(&cli, species.as_deref())?;
            if data.is_one_valence() {
                let j_val = if *j == 0.0 { *l as f64 + 0.5 } else { *j };
                let atom = AlkaliAtom::new_with_cache(data, cache.as_deref())?;
                let levels: Vec<_> = (*n_min..=*n_max)
                    .map(|n| {
                        let lv = atom.level(n, *l, j_val);
                        let unc = alkali_level_unc(&atom.data, &lv);
                        (lv, unc)
                    })
                    .collect();
                if cli.json {
                    #[derive(Serialize)]
                    struct Row<'a> {
                        #[serde(flatten)]
                        level: &'a fugu::AlkaliLevel,
                        uncertainty: &'a fugu::uncertainty::LevelUncertainty,
                    }
                    let rows = levels
                        .iter()
                        .map(|(lv, u)| with_methods(Row { level: lv, uncertainty: u }, &lv.methods))
                        .collect::<Result<Vec<_>>>()?;
                    println!("{}", serde_json::to_string_pretty(&rows)?);
                } else {
                    println!(
                        "Series {} {}{}/2  (n = {}..{})",
                        atom.data.species,
                        l_letter(*l),
                        (2.0 * j_val).round() as i32,
                        n_min,
                        n_max
                    );
                    println!(
                        "──────────────────────────────────────────────────────────────────────────────"
                    );
                    println!(
                        "  {:>4}  {:>13}  {:>10}  {:>14}  {:>11}  {:>10}",
                        "n", "E_bind [cm⁻¹]", "± cm⁻¹", "E_bind [GHz]", "n*", "defect"
                    );
                    for (lv, u) in &levels {
                        println!(
                            "  {:>4}  {:>13.6}  {:>10.5}  {:>14.6}  {:>11.6}  {:>10.6}",
                            lv.n,
                            lv.binding_energy_cm,
                            u.binding_energy_cm_unc,
                            lv.binding_energy_ghz,
                            lv.nu,
                            lv.quantum_defect
                        );
                    }
                    if let Some((_, u)) = levels.last() {
                        println!("  est. 1σ: {}", u.basis);
                    }
                }
            } else if data.nuclear_spin_i.value > 0.0 && (f.is_some() || (*j == 0.0 && *s == 0)) {
                let f_val = f.unwrap_or(data.nuclear_spin_i.value);
                let hf = HyperfineMqdtAtom::new(data)?;
                let levels: Vec<_> = hf
                    .series_nu(*l, f_val, *n_min as f64, *n_max as f64)?
                    .into_iter()
                    .map(|lv| {
                        let u = hyperfine_level_unc(&lv);
                        (lv, u)
                    })
                    .collect();
                if cli.json {
                    #[derive(Serialize)]
                    struct Row<'a> {
                        #[serde(flatten)]
                        level: &'a fugu::HyperfineMqdtLevel,
                        uncertainty: &'a fugu::uncertainty::LevelUncertainty,
                    }
                    let rows: Vec<_> =
                        levels.iter().map(|(lv, u)| Row { level: lv, uncertainty: u }).collect();
                    println!("{}", serde_json::to_string_pretty(&rows)?);
                } else {
                    println!(
                        "Hyperfine FJ MQDT series {} L={} F={:.1}  (ν = {}..{})",
                        hf.data.species,
                        l_letter(*l),
                        f_val,
                        n_min,
                        n_max
                    );
                    println!(
                        "──────────────────────────────────────────────────────────────────────────────"
                    );
                    println!(
                        "  {:>10}  {:>12}  {:>11}  {:>8}  {:>8}  {:>8}",
                        "ν", "E [cm⁻¹]", "E_bind", "|¹L|²", "|³L|²", "g_F"
                    );
                    for (lv, _) in &levels {
                        println!(
                            "  {:>10.5}  {:>12.5}  {:>11.5}  {:>8.4}  {:>8.4}  {:>8.4}",
                            lv.nu,
                            lv.energy_cm,
                            lv.binding_energy_cm,
                            lv.singlet_fraction,
                            lv.triplet_fraction,
                            lv.lande_gf
                        );
                    }
                    if let Some((_, u)) = levels.last() {
                        println!("  est. 1σ: {}", u.basis);
                    }
                }
            } else {
                let atom = DivalentAtom::new(data)?;
                let levels: Vec<_> = atom
                    .series(*l, *s, *j, *n_min, *n_max)
                    .into_iter()
                    .map(|lv| {
                        let u = divalent_level_unc(&atom.data, &lv);
                        (lv, u)
                    })
                    .collect();
                if cli.json {
                    #[derive(Serialize)]
                    struct Row<'a> {
                        #[serde(flatten)]
                        level: &'a fugu::DivalentLevel,
                        uncertainty: &'a fugu::uncertainty::LevelUncertainty,
                    }
                    let rows: Vec<_> =
                        levels.iter().map(|(lv, u)| Row { level: lv, uncertainty: u }).collect();
                    println!("{}", serde_json::to_string_pretty(&rows)?);
                } else {
                    println!(
                        "Divalent MQDT series {} {}{}{}  (n = {}..{})",
                        atom.data.species,
                        2 * s + 1,
                        l_letter(*l),
                        j.round() as i32,
                        n_min,
                        n_max
                    );
                    println!(
                        "──────────────────────────────────────────────────────────────────────────────"
                    );
                    println!(
                        "  {:>4}  {:>12}  {:>9}  {:>12}  {:>10}  {:>9}  {:>8}  {:>7}",
                        "n", "E [cm⁻¹]", "± cm⁻¹", "E_bind", "n*", "defect", "|Z_o|²", "g_J"
                    );
                    for (lv, u) in &levels {
                        println!(
                            "  {:>4}  {:>12.4}  {:>9.4}  {:>12.4}  {:>10.5}  {:>9.5}  {:>8.4}  {:>7.4}",
                            lv.n,
                            lv.energy_cm,
                            u.binding_energy_cm_unc,
                            lv.binding_energy_cm,
                            lv.nu,
                            lv.quantum_defect,
                            lv.open_channel_fraction,
                            lv.lande_gj
                        );
                    }
                    if let Some((_, u)) = levels.last() {
                        println!("  est. 1σ: {}", u.basis);
                        if let Some(ref c) = u.caveat {
                            println!("  caveat: {c}");
                        }
                    }
                }
            }
        }
        Commands::Transition(args) => transition::run(&cli, args)?,
        Commands::Lifetime { species, state, temp } => {
            let (data, state_str) = resolve_species_and_state(&cli, species, state.as_deref())?;
            let sp = parse_field_state("lifetime", &state_str, &data)?;
            let (res, unc) = if data.is_one_valence() {
                let atom = AlkaliAtom::new_with_cache(data, cache.as_deref())?;
                let res = compute_lifetime(&atom, sp.n, sp.l, sp.j, *temp);
                let is_ground = sp.n == atom.data.n_base(0) && sp.l == 0 && sp.j == 0.5;
                fugu::fields::require_modeled_decay(res.rate_radiative_s_inv, is_ground)?;
                let unc = lifetime_unc(&atom, sp.n, sp.l, &res);
                (res, Some(unc))
            } else if sp.f.is_some() && data.nuclear_spin_i.value > 0.0 {
                let hf = HyperfineMqdtAtom::new(data)?;
                let lv = hf.level_resolved(&sp)?;
                let res = hf.compute_lifetime(&lv, *temp)?;
                let unc = divalent_lifetime_unc(&res);
                (res, Some(unc))
            } else {
                let atom = DivalentAtom::new(data)?.with_cache_dir(cache.clone());
                let res = atom.compute_lifetime(sp.n, sp.l, sp.s.round() as usize, sp.j, *temp)?;
                let unc = divalent_e1_lifetime_unc(&res);
                (res, unc)
            };
            let uncertainty_note = unc.is_none().then_some(E1_UNCERTAINTY_UNAVAILABLE);
            if cli.json {
                let mut channel_fields = Vec::new();
                let (mut radiative, mut bbr) = (false, false);
                for (index, ch) in res.top_channels.iter().enumerate() {
                    if ch.rate_s_inv > 0.0 && ch.e1_source == Some(E1Source::StoredLiterature) {
                        channel_fields.push(format!("top_channels.{index}.rate_s_inv"));
                        if ch.kind == "spontaneous" {
                            radiative = true;
                        } else {
                            bbr = true;
                        }
                    }
                }
                let stored_literature = radiative || bbr;
                let mut fields = Vec::new();
                if stored_literature {
                    fields.extend(["tau_total_us", "tau_total_with_pi_us"]);
                }
                if radiative {
                    fields.extend(["rate_radiative_s_inv", "tau_radiative_us"]);
                }
                if bbr {
                    fields.extend(["rate_bbr_s_inv", "tau_bbr_us"]);
                }
                #[derive(Serialize)]
                struct LifeWrap<'a> {
                    #[serde(flatten)]
                    result: &'a fugu::LifetimeResult,
                    stored_literature: bool,
                    stored_literature_fields: Vec<String>,
                    #[serde(skip_serializing_if = "Option::is_none")]
                    uncertainty: Option<fugu::uncertainty::LifetimeUncertainty>,
                    #[serde(skip_serializing_if = "Option::is_none")]
                    uncertainty_note: Option<&'static str>,
                }
                let total = res.rate_methods(true, true, false);
                let radiative = res.rate_methods(true, false, false);
                let bbr = res.rate_methods(false, true, false);
                let photoionization = res.rate_methods(false, false, true);
                let with_pi = res.rate_methods(true, true, true);
                let mut output = with_methods(
                    LifeWrap {
                        result: &res,
                        stored_literature,
                        stored_literature_fields: fields
                            .into_iter()
                            .map(str::to_owned)
                            .chain(channel_fields)
                            .collect(),
                        uncertainty: unc,
                        uncertainty_note,
                    },
                    &total,
                )?;
                output["field_methods"] = serde_json::json!({
                    "tau_radiative_us": radiative,
                    "rate_radiative_s_inv": radiative,
                    "tau_bbr_us": bbr,
                    "rate_bbr_s_inv": bbr,
                    "rate_bbr_pi_s_inv": photoionization,
                    "tau_total_with_pi_us": with_pi,
                });
                for (index, channel) in res.top_channels.iter().enumerate() {
                    output["top_channels"][index]["method"] = serde_json::to_value(
                        Method::combine(&channel.energy_methods, channel.matrix_method.as_slice()),
                    )?;
                    output["top_channels"][index]["field_methods"] = serde_json::json!({
                        "frequency_ghz": channel.energy_methods,
                    });
                }
                println!("{}", serde_json::to_string_pretty(&output)?);
            } else {
                println!(
                    "Lifetime {} {}  (T = {:.1} K)",
                    res.species, res.state, res.temperature_k
                );
                println!("──────────────────────────────────────────────────────────────────────");
                let estimate = |value: f64, sigma: Option<f64>| match sigma {
                    Some(sigma) => format!("{value:.2} ± {sigma:.2}"),
                    None => format!("{value:.2}"),
                };
                let unc = unc.as_ref();
                println!(
                    "  radiative τ₀     {} μs   (rate = {:.1} s⁻¹)",
                    estimate(res.tau_radiative_us, unc.map(|u| u.tau_radiative_us_unc)),
                    res.rate_radiative_s_inv
                );
                println!(
                    "  BBR τ_BBR        {} μs   (rate = {:.1} s⁻¹)",
                    estimate(res.tau_bbr_us, unc.and_then(|u| u.tau_bbr_us_unc)),
                    res.rate_bbr_s_inv
                );
                if let Some(unc) = unc {
                    println!(
                        "  total lifetime   {:.2} ± {:.2} μs   ({:.1}%, bound-bound; excludes BBR PI)",
                        res.tau_total_us, unc.tau_total_us_unc, 100.0 * unc.rel_unc
                    );
                } else {
                    println!(
                        "  total lifetime   {:.2} μs   (bound-bound; excludes BBR PI)",
                        res.tau_total_us
                    );
                }
                if res.rate_bbr_pi_s_inv > 0.0 {
                    println!(
                        "  incl. BBR PI     {:.2} μs   (Γ_PI = {:.1} s⁻¹)",
                        res.tau_total_with_pi_us, res.rate_bbr_pi_s_inv
                    );
                }
                if let Some(unc) = unc {
                    println!("  est. 1σ          {}", unc.basis);
                }
                if let Some(note) = uncertainty_note {
                    println!("  {note}");
                }
                let sources: std::collections::BTreeSet<_> = res
                    .top_channels
                    .iter()
                    .filter_map(|ch| ch.e1_source.map(E1Source::as_str))
                    .collect();
                if !sources.is_empty() {
                    println!(
                        "  E1 sources       {}",
                        sources.into_iter().collect::<Vec<_>>().join(", ")
                    );
                }
                println!("\nDominant channels");
                println!(
                    "  {:<10} {:>12}  {:>12}  {:<14}",
                    "final", "freq [GHz]", "rate [s⁻¹]", "process"
                );
                for ch in res.top_channels.iter().take(10) {
                    println!(
                        "  {:<10} {:>12.3}  {:>12.1}  {:<14}",
                        ch.final_state, ch.frequency_ghz, ch.rate_s_inv, ch.kind
                    );
                }
            }
        }
        Commands::Cooling { species } => {
            let data = load_species(&cli, Some(species.as_str()))?;
            let res = if data.is_one_valence() {
                let atom = AlkaliAtom::new_with_cache(data, cache.as_deref())?;
                compute_cooling_properties(&atom)
            } else {
                let atom = DivalentAtom::new(data)?;
                atom.compute_cooling_properties()?
            };
            if cli.json {
                println!("{}", serde_json::to_string_pretty(&res)?);
            } else {
                println!(
                    "Laser Cooling {}  (mass = {:.4} u, I = {:.1})",
                    res.species, res.mass_amu, res.nuclear_spin_i
                );
                println!("  cycling: {}", res.cycling_transition);
                println!("──────────────────────────────────────────────────────────────────────");
                println!(
                    "  {:<4} {:>9} {:>8} {:>7} {:>8} {:>7} {:>7} {:>8}",
                    "line", "λ [nm]", "Γ/2π", "τ [ns]", "Isat", "v_rec", "T_D", "a_max"
                );
                for t in &res.transitions {
                    println!(
                        "  {:<4} {:>9.3} {:>7.3}M {:>7.2} {:>7.3}  {:>6.3}  {:>6.1}μ {:>6.1}k",
                        t.label,
                        t.wavelength_vac_nm,
                        t.gamma_mhz,
                        t.lifetime_ns,
                        t.i_sat_mw_cm2,
                        t.v_recoil_mm_s,
                        t.t_doppler_uk,
                        t.a_max_km_s2
                    );
                }
            }
        }
        Commands::BreitRabi { species, b_min, b_max, steps } => {
            let data = load_species(&cli, Some(species.as_str()))?;
            if !data.is_one_valence() {
                bail!(
                    "`fugu breit-rabi` currently supports alkali hyperfine ground states (got {})",
                    data.species
                );
            }
            let atom = AlkaliAtom::new_with_cache(data, cache.as_deref())?;
            let res = compute_breit_rabi(&atom, *b_min, *b_max, *steps)?;
            if cli.json {
                println!("{}", serde_json::to_string_pretty(&res)?);
            } else {
                println!(
                    "Breit-Rabi {} {}  (I = {:.1}, Δν_HFS = {:.6} GHz)",
                    res.species, res.ground_state, res.nuclear_spin_i, res.hfs_ghz
                );
                println!("──────────────────────────────────────────────────────────────────────");
                println!("  {:>10} {:>16} {:>16}", "B [G]", "clock shift [kHz]", "dν/dB [Hz/G]");
                for p in &res.points {
                    println!(
                        "  {:>10.2} {:>+16.3} {:>+16.2}",
                        p.b_field_gauss, p.clock_shift_khz, p.clock_df_db_hz_per_g
                    );
                }
            }
        }
        Commands::CatalogExport { out_dir, species, n_step } => {
            let sp_list: Vec<String> = if species.trim().eq_ignore_ascii_case("all") {
                list_atoms()?.into_iter().map(|a| a.species).collect()
            } else {
                species
                    .split(',')
                    .map(|s| s.trim())
                    .filter(|s| !s.is_empty())
                    .map(|s| s.to_string())
                    .collect()
            };
            let (index_path, count) =
                datasheet::export::export(out_dir, &sp_list, *n_step, cache.as_deref())?;
            if cli.json {
                println!(
                    "{}",
                    serde_json::json!({
                        "out_dir": out_dir,
                        "catalog_json": index_path,
                        "species_count": count,
                    })
                );
            } else {
                println!("Exported {} species to {}", count, index_path.display());
            }
        }
        Commands::Pol { species, state, wavelength, density, waist_um, beam, mj, power_mw } => {
            let (data, state_str) = resolve_species_and_state(&cli, species, state.as_deref())?;
            refuse_f("pol", false, &[&state_str])?;
            let sp = StateSpec::parse(&state_str)?;
            if !data.is_one_valence() || (cli.ab_initio_z == Some(2) && cli.charge == 0) {
                if waist_um.is_some() {
                    bail!("finite-waist ponderomotive averaging (--waist-um) currently supports one-valence Rydberg states");
                }
                let is_3p0 = sp.l == 1 && sp.s.round() as usize == 1 && sp.j.round() as i32 == 0;
                let is_1s0 = sp.l == 0 && sp.s.round() as usize == 0 && sp.j.round() as i32 == 0;
                if !is_1s0 && !is_3p0 {
                    bail!(
                        "two-electron CI+RPA polarizability supports ground 1S0 and clock 3P0 states (got '{}')",
                        state_str
                    );
                }
                let ci =
                    solve_divalent_ci_rpa_cached(data.z.value, is_3p0, None, cache.as_deref())?;
                let alpha_scalar = ci.dynamic_pol_au(is_3p0, *wavelength);
                let omega_au =
                    if *wavelength > 0.0 { 1.0e7 / (*wavelength * HA_TO_CM) } else { 0.0 };
                let pol = fugu::PolarizabilityResult {
                    species: data.species.clone(),
                    state: state_str.clone(),
                    wavelength_nm: *wavelength,
                    omega_au,
                    alpha_scalar_au: alpha_scalar,
                    alpha_vector_au: 0.0,
                    alpha_tensor_au: 0.0,
                    alpha_core_au: ci.alpha_core_0_au,
                    methods: vec![Method::CiRpa],
                    method: "ab_initio_two_electron_ci_mbpt_rpa".to_string(),
                };
                let unc = ci_rpa_pol_unc(&ci, alpha_scalar, is_3p0);
                let diel = density.map(|n_m3| clausius_mossotti(pol.alpha_scalar_au, n_m3));
                if cli.json {
                    #[derive(Serialize)]
                    struct DivPolWrap<'a> {
                        #[serde(flatten)]
                        pol: &'a fugu::PolarizabilityResult,
                        #[serde(skip_serializing_if = "Option::is_none")]
                        dielectric: Option<fugu::DielectricEstimate>,
                        uncertainty: fugu::uncertainty::PolarizabilityUncertainty,
                    }
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&with_methods(
                            DivPolWrap { pol: &pol, dielectric: diel, uncertainty: unc },
                            &pol.methods
                        )?)?
                    );
                } else {
                    println!(
                        "Two-electron CI+RPA polarizability {} {}  (λ = {})",
                        pol.species,
                        pol.state,
                        if pol.wavelength_nm == 0.0 {
                            "DC (static)".to_string()
                        } else {
                            format!("{:.3} nm", pol.wavelength_nm)
                        }
                    );
                    println!(
                        "──────────────────────────────────────────────────────────────────────"
                    );
                    println!(
                        "  α₀ scalar        {:.4} ± {:.4} a₀³",
                        pol.alpha_scalar_au, unc.alpha_scalar_au_unc
                    );
                    println!(
                        "  α_core RPA       {:.4} ± {:.4} a₀³",
                        pol.alpha_core_au, unc.alpha_core_au_unc
                    );
                    println!("  method           {}", pol.method);
                    println!("  est. 1σ          {}", unc.basis);
                    if let Some(ref c) = unc.caveat {
                        println!("  caveat           {c}");
                    }
                    if let Some(d) = diel {
                        let dn_unc = d.n_minus_1.abs() * unc.rel_unc;
                        println!("\nDilute vapor dielectric constant (Clausius-Mossotti)");
                        println!("  density N        {:.3e} m⁻³", d.number_density_m3);
                        println!("  ε_r              {:.12}", d.epsilon_r);
                        println!("  refractive n-1   {:.6e} ± {:.2e}", d.n_minus_1, dn_unc);
                    }
                }
                return Ok(());
            }
            let atom = AlkaliAtom::new_with_cache(data, cache.as_deref())?;
            let pol = atom.polarizability(sp.n, sp.l, sp.j, sp.f, *wavelength);
            let mut unc = polarizability_unc(sp.n, &pol);
            let diel = density.map(|n_m3| clausius_mossotti(pol.alpha_scalar_au, n_m3));

            let tweezer = if let Some(w0) = *waist_um {
                if *wavelength <= 0.0 {
                    bail!("--waist-um requires a positive optical --wavelength in nm");
                }
                if w0 <= 0.0 {
                    bail!("--waist-um must be positive");
                }
                let beam_kind = match beam.to_ascii_lowercase().as_str() {
                    "gaussian" | "tem00" => TweezerBeam::Gaussian,
                    "bottle" | "lg01" => TweezerBeam::Bottle,
                    other => {
                        bail!("unsupported --beam '{}'; expected 'gaussian' or 'bottle'", other)
                    }
                };
                unc.caveat = None;
                let mj_v = mj.unwrap_or(sp.j);
                Some(atom.ponderomotive_polarizability(
                    sp.n,
                    sp.l,
                    sp.j,
                    mj_v,
                    *wavelength,
                    w0,
                    beam_kind,
                    *power_mw,
                ))
            } else {
                None
            };
            let tweezer_unc = tweezer.as_ref().map(tweezer_pol_unc);

            if cli.json {
                #[derive(Serialize)]
                struct PolWrap<'a> {
                    #[serde(flatten)]
                    pol: &'a fugu::PolarizabilityResult,
                    #[serde(skip_serializing_if = "Option::is_none")]
                    dielectric: Option<fugu::DielectricEstimate>,
                    #[serde(skip_serializing_if = "Option::is_none")]
                    tweezer: Option<fugu::TweezerPolarizabilityResult>,
                    uncertainty: fugu::uncertainty::PolarizabilityUncertainty,
                    #[serde(skip_serializing_if = "Option::is_none")]
                    tweezer_uncertainty: Option<fugu::uncertainty::TweezerUncertainty>,
                }
                println!(
                    "{}",
                    serde_json::to_string_pretty(&with_methods(
                        PolWrap {
                            pol: &pol,
                            dielectric: diel,
                            tweezer,
                            uncertainty: unc,
                            tweezer_uncertainty: tweezer_unc,
                        },
                        &pol.methods
                    )?)?
                );
            } else {
                let wl_desc = if *wavelength > 0.0 {
                    format!("{:.3} nm", wavelength)
                } else {
                    "DC (static)".to_string()
                };
                println!("Polarizability {} {}  at {}", pol.species, sp.display_label(), wl_desc);
                println!("──────────────────────────────────────────────────────────────────────");
                if unc.rel_unc < 1.0e-6 {
                    println!(
                        "  α_scalar         {:.10} ± {:.2e} a₀³   ({:.2e})",
                        pol.alpha_scalar_au, unc.alpha_scalar_au_unc, unc.rel_unc
                    );
                } else {
                    println!(
                        "  α_scalar         {:.4} ± {:.4} a₀³   ({:.1}%)",
                        pol.alpha_scalar_au,
                        unc.alpha_scalar_au_unc,
                        100.0 * unc.rel_unc
                    );
                }
                println!("  α_vector         {:.4} a₀³", pol.alpha_vector_au);
                println!("  α_tensor         {:.4} a₀³", pol.alpha_tensor_au);
                println!(
                    "  α_core (RPA)     {:.4} ± {:.4} a₀³",
                    pol.alpha_core_au, unc.alpha_core_au_unc
                );
                println!("  method           {}", pol.method);
                println!("  est. 1σ          {}", unc.basis);
                if let Some(ref c) = unc.caveat {
                    println!("  caveat           {c}");
                }
                if let (Some(tw), Some(tu)) = (&tweezer, &tweezer_unc) {
                    let bname = match tw.beam {
                        TweezerBeam::Gaussian => "Gaussian TEM00",
                        TweezerBeam::Bottle => "Bottle LG01",
                    };
                    println!(
                        "\nFinite-waist ponderomotive trap ({bname}, w₀ = {:.3} μm, z_R = {:.3} μm)",
                        tw.waist_um, tw.rayleigh_range_um
                    );
                    println!(
                        "  η_pond           center = {:.5},  ring (w₀/√2) = {:.5}",
                        tw.eta_pond_center, tw.eta_pond_ring
                    );
                    println!(
                        "  α_eff center     {:.4} ± {:.4} a₀³",
                        tw.alpha_eff_center_au, tu.alpha_eff_center_au_unc
                    );
                    println!(
                        "  α_eff ring       {:.4} ± {:.4} a₀³   (trap: {})",
                        tw.alpha_eff_ring_au, tu.alpha_eff_ring_au_unc, tw.trap_character
                    );
                    if let (Some(p), Some(sh), Some(depth)) =
                        (tw.power_mw, tw.shift_center_mhz, tw.trap_depth_mhz)
                    {
                        println!(
                            "  trap @ {:.2} mW   center shift {:+.3} MHz,  radial depth {:+.3} MHz",
                            p, sh, depth
                        );
                    }
                    println!("  est. 1σ          {}", tu.basis);
                    if let Some(ref c) = tu.caveat {
                        println!("  caveat           {c}");
                    }
                }
                if let Some(d) = diel {
                    let dn_unc = d.n_minus_1.abs() * unc.rel_unc;
                    println!("\nDilute vapor dielectric constant (Clausius-Mossotti)");
                    println!("  density N        {:.3e} m⁻³", d.number_density_m3);
                    println!("  ε_r              {:.12}", d.epsilon_r);
                    println!("  refractive n-1   {:.6e} ± {:.2e}", d.n_minus_1, dn_unc);
                }
            }
        }
        Commands::Tuneout { species, state, ab_initio_ci, zero_shot } => {
            let data = load_species(&cli, species.as_deref())?;
            let use_ci = *ab_initio_ci
                || (!data.is_one_valence()
                    && data.atomic_number() != 38
                    && data.atomic_number() != 70);
            let f_opt = if let Some(label) = state {
                refuse_f("tuneout", data.is_one_valence() && !use_ci, &[label])?;
                let sp = StateSpec::parse_for_atom(label, &data)?;
                if sp.f.is_some() {
                    refuse_f(
                        "tuneout",
                        sp.n == data.n_base(0)
                            && sp.l == 0
                            && sp.j == 0.5
                            && data.ground_hfs_ghz.is_some()
                            && data
                                .nuclear_record()
                                .is_some_and(|n| n.spin.value > 0.0 && n.mu_n.is_some()),
                        &[label],
                    )?;
                }
                sp.f
            } else {
                None
            };
            if use_ci {
                let lvls =
                    if *zero_shot { None } else { data.mqdt.as_ref().map(|m| &m.low_n_levels_cm) };
                let ci = solve_divalent_ci_rpa_cached(data.z.value, true, lvls, cache.as_deref())?;
                let has_cal = !*zero_shot && lvls.is_some_and(|m| !m.is_empty());
                let primary_nm = if has_cal {
                    ci.magic_wavelength_calibrated_nm
                        .or(ci.magic_wavelength_zero_shot_nm)
                        .ok_or_else(|| {
                            anyhow::anyhow!(
                                "no clock magic crossing bracketed for {}",
                                data.species
                            )
                        })?
                } else {
                    ci.magic_wavelength_zero_shot_nm.ok_or_else(|| {
                        anyhow::anyhow!("no clock magic crossing bracketed for {}", data.species)
                    })?
                };
                let unc = ci_rpa_magic_unc(&ci, has_cal);
                #[derive(Serialize)]
                struct CiMagicOut {
                    species: String,
                    transition: String,
                    method: Vec<Method>,
                    magic_wavelength_nm: f64,
                    magic_wavelength_zero_shot_nm: Option<f64>,
                    magic_wavelength_calibrated_nm: Option<f64>,
                    alpha0_1s0_au: f64,
                    alpha0_3p0_au: Option<f64>,
                    alpha_core_0_au: f64,
                    e_1p1_cm: f64,
                    d_1s0_1p1_au: f64,
                    e_3p0_cm: Option<f64>,
                    gamma_lf: f64,
                    source: String,
                    provenance: fugu::provenance::CalculationProvenance,
                    uncertainty: fugu::uncertainty::TuneOutUncertainty,
                }
                let ci_prov = if has_cal {
                    let src_kind = if cli.atom_file.is_some() {
                        fugu::provenance::ElectronicDataSource::SuppliedExternal
                    } else {
                        fugu::provenance::ElectronicDataSource::EmbeddedCatalog
                    };
                    fugu::provenance::CalculationProvenance::measured_assisted(
                        src_kind,
                        format!("Z={}, species={}", data.atomic_number(), data.species),
                        Some("two-electron CI+MBPT(GW)+TDHF-RPA with measured NIST low-n energies (zero dipole tables)".to_string()),
                    )
                } else {
                    fugu::provenance::CalculationProvenance::pure_ab_initio(
                        format!("Z={}, species={}", data.atomic_number(), data.species),
                        Some("zero-shot two-electron CI+MBPT(GW)+TDHF-RPA".to_string()),
                    )
                };
                let out = CiMagicOut {
                    species: data.species.clone(),
                    transition: "1S0 - 3P0 clock".to_string(),
                    method: if has_cal && ci.magic_wavelength_calibrated_nm.is_some() {
                        vec![Method::StoredCatalog, Method::CiRpa]
                    } else {
                        vec![Method::CiRpa]
                    },
                    magic_wavelength_nm: primary_nm,
                    magic_wavelength_zero_shot_nm: ci.magic_wavelength_zero_shot_nm,
                    magic_wavelength_calibrated_nm: ci.magic_wavelength_calibrated_nm,
                    alpha0_1s0_au: ci.alpha0_1s0_au,
                    alpha0_3p0_au: ci.alpha0_3p0_au,
                    alpha_core_0_au: ci.alpha_core_0_au,
                    e_1p1_cm: ci.e_1p1_cm,
                    d_1s0_1p1_au: ci.d_1s0_1p1_au,
                    e_3p0_cm: ci.e_3p0_cm,
                    gamma_lf: ci.gamma_lf,
                    source: if has_cal {
                        "first-principles two-electron CI+MBPT(GW)+TDHF-RPA (NIST energies only; zero dipole tables)".to_string()
                    } else {
                        "zero-shot first-principles two-electron CI+MBPT(GW)+TDHF-RPA (zero empirical inputs)".to_string()
                    },
                    provenance: ci_prov,
                    uncertainty: unc,
                };
                if cli.json {
                    let mut output = serde_json::to_value(&out)?;
                    output["field_methods"] = serde_json::json!({
                        "magic_wavelength_zero_shot_nm": [Method::CiRpa],
                        "magic_wavelength_calibrated_nm": [Method::StoredCatalog, Method::CiRpa],
                        "alpha0_1s0_au": [Method::CiRpa],
                        "alpha0_3p0_au": [Method::CiRpa],
                        "alpha_core_0_au": [Method::CiRpa],
                        "e_1p1_cm": [Method::CiRpa],
                        "d_1s0_1p1_au": [Method::CiRpa],
                        "e_3p0_cm": [Method::CiRpa],
                    });
                    println!("{}", serde_json::to_string_pretty(&output)?);
                } else {
                    println!(
                        "Ab initio CI+RPA clock magic wavelength {} ({})",
                        out.species, out.transition
                    );
                    println!(
                        "──────────────────────────────────────────────────────────────────────"
                    );
                    println!(
                        "  magic λ          {:.4} ± {:.3} nm",
                        out.magic_wavelength_nm, out.uncertainty.wavelength_nm_unc
                    );
                    if let Some(zs) = out.magic_wavelength_zero_shot_nm {
                        println!("  zero-shot λ      {:.4} nm", zs);
                    }
                    if let Some(cal) = out.magic_wavelength_calibrated_nm {
                        if has_cal {
                            println!("  calibrated λ     {:.4} nm", cal);
                        }
                    }
                    println!(
                        "  α₀ (¹S₀)         {:.3} a₀³   (core RPA = {:.3} a₀³)",
                        out.alpha0_1s0_au, out.alpha_core_0_au
                    );
                    if let Some(a3p) = out.alpha0_3p0_au {
                        println!("  α₀ (³P₀)         {:.3} a₀³", a3p);
                    }
                    println!(
                        "  ¹P₁ line         {:.1} cm⁻¹   (⟨‖d‖⟩ = {:.3} e a₀)",
                        out.e_1p1_cm, out.d_1s0_1p1_au
                    );
                    println!("  model            {}", out.source);
                    println!("  est. 1σ          {}", out.uncertainty.basis);
                    if let Some(ref c) = out.uncertainty.caveat {
                        println!("  caveat           {c}");
                    }
                }
            } else if data.is_one_valence() {
                let atom = AlkaliAtom::new_with_cache(data, cache.as_deref())?;
                let res = atom.find_tune_out_nm(f_opt)?;
                let unc = alkali_tuneout_unc(&atom.data, &res);
                let to_prov = if cli.ab_initio_z.is_some() {
                    fugu::provenance::CalculationProvenance::pure_ab_initio(
                        format!("Z={}, species={}", atom.data.atomic_number(), atom.data.species),
                        Some("ab initio Sternheimer + RPA tune-out".to_string()),
                    )
                } else {
                    let src_kind = if cli.atom_file.is_some() {
                        fugu::provenance::ElectronicDataSource::SuppliedExternal
                    } else {
                        fugu::provenance::ElectronicDataSource::EmbeddedCatalog
                    };
                    fugu::provenance::CalculationProvenance::measured_assisted(
                        src_kind,
                        format!("Z={}, species={}", atom.data.atomic_number(), atom.data.species),
                        Some("energy-calibrated FE-DVR Sternheimer + RPA tune-out".to_string()),
                    )
                };
                if cli.json {
                    #[derive(Serialize)]
                    struct ToWrap {
                        #[serde(flatten)]
                        result: fugu::TuneOutResult,
                        provenance: fugu::provenance::CalculationProvenance,
                        uncertainty: fugu::uncertainty::TuneOutUncertainty,
                    }
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&ToWrap {
                            result: res,
                            provenance: to_prov,
                            uncertainty: unc,
                        })?
                    );
                } else {
                    println!("Tune-out wavelength {} {}", res.species, res.state);
                    println!(
                        "──────────────────────────────────────────────────────────────────────"
                    );
                    println!(
                        "  tune-out λ       {:.6} ± {:.4} nm",
                        res.wavelength_nm, unc.wavelength_nm_unc
                    );
                    println!("  D₁ line          {:.4} nm", res.d1_wavelength_nm);
                    println!("  D₂ line          {:.4} nm", res.d2_wavelength_nm);
                    println!("  RPA core α       {:.4} a₀³", res.alpha_core_at_tuneout_au);
                    println!("  est. 1σ          {}", unc.basis);
                }
            } else {
                let atom = DivalentAtom::new(data)?;
                let (wl, src) = atom.clock_magic_wavelength_nm()?;
                let unc = divalent_magic_unc();
                let magic_prov = atom.provenance_for_clock_magic_reference(src);
                #[derive(Serialize)]
                struct MagicOut {
                    species: String,
                    transition: String,
                    method: Vec<Method>,
                    magic_wavelength_nm: f64,
                    source: String,
                    provenance: fugu::provenance::CalculationProvenance,
                    uncertainty: fugu::uncertainty::TuneOutUncertainty,
                }
                let out = MagicOut {
                    species: atom.data.species.clone(),
                    transition: "1S0 - 3P0 clock".to_string(),
                    method: vec![Method::StoredCatalog, Method::SumOverStates],
                    magic_wavelength_nm: wl,
                    source: src.to_string(),
                    provenance: magic_prov,
                    uncertainty: unc,
                };
                if cli.json {
                    println!("{}", serde_json::to_string_pretty(&out)?);
                } else {
                    println!("Clock magic wavelength {} ({})", out.species, out.transition);
                    println!(
                        "──────────────────────────────────────────────────────────────────────"
                    );
                    println!(
                        "  magic λ          {:.4} ± {:.3} nm",
                        out.magic_wavelength_nm, out.uncertainty.wavelength_nm_unc
                    );
                    println!("  dipole model     {}", out.source);
                    println!("  est. 1σ          {}", out.uncertainty.basis);
                }
            }
        }
        Commands::Stark { species, state, e_min, e_max, steps, mj, dn, l_max } => {
            let (data, state_str) = resolve_species_and_state(&cli, species, state.as_deref())?;
            let sp = parse_field_state("stark", &state_str, &data)?;
            let res = if data.is_one_valence() {
                let mj_v = mj.unwrap_or(sp.j);
                let atom = AlkaliAtom::new_with_cache(data, cache.as_deref())?;
                compute_stark_map(
                    &atom, sp.n, sp.l, sp.j, mj_v, *e_min, *e_max, *steps, *dn, *l_max,
                )
            } else if sp.f.is_some() && data.nuclear_spin_i.value > 0.0 {
                let hf = HyperfineMqdtAtom::new(data)?;
                let lv = hf.level_resolved(&sp)?;
                let mf_v = mj.unwrap_or(lv.f);
                hf.compute_stark_map(&lv, mf_v, *e_min, *e_max, *steps, *dn)?
            } else {
                let mj_v = mj.unwrap_or(sp.j);
                let atom = DivalentAtom::new(data)?;
                atom.compute_stark_map(
                    sp.n,
                    sp.l,
                    sp.s.round() as usize,
                    sp.j,
                    mj_v,
                    *e_min,
                    *e_max,
                    *steps,
                    *dn,
                    *l_max,
                )?
            };
            let unc = stark_unc(&res);
            if cli.json {
                #[derive(Serialize)]
                struct StarkWrap {
                    #[serde(flatten)]
                    result: fugu::StarkResult,
                    uncertainty: fugu::uncertainty::StarkUncertainty,
                }
                println!(
                    "{}",
                    serde_json::to_string_pretty(&StarkWrap { result: res, uncertainty: unc })?
                );
            } else {
                println!(
                    "DC Stark map {} {}  (m_j = {:.1}, basis = {})",
                    res.species, res.state, res.mj, res.basis_size
                );
                println!("──────────────────────────────────────────────────────────────────────");
                println!(
                    "  α_DC             {:.3} ± {:.3} MHz / (V/cm)²  ({:.3e} a₀³)",
                    res.alpha_dc_mhz_per_vcm2, unc.alpha_dc_mhz_per_vcm2_unc, res.alpha_dc_au
                );
                println!("  est. 1σ          {}", unc.basis);
                if let Some(ref c) = unc.caveat {
                    println!("  caveat           {c}");
                }
                println!(
                    "\n  {:>9}  {:>13}  {:>9}  {:>12}",
                    "E [V/cm]", "shift [MHz]", "overlap", "dipole [ea₀]"
                );
                for pt in &res.points {
                    println!(
                        "  {:>9.4}  {:>13.4}  {:>9.5}  {:>12.2}",
                        pt.e_field_v_cm, pt.energy_shift_mhz, pt.overlap_sq, pt.induced_dipole_ea0
                    );
                }
            }
        }
        Commands::Zeeman { species, state, b_min, b_max, steps, mj, dn } => {
            let (data, state_str) = resolve_species_and_state(&cli, species, state.as_deref())?;
            let sp = parse_field_state("zeeman", &state_str, &data)?;
            let res = if data.is_one_valence() {
                let mj_v = mj.unwrap_or(sp.j);
                let atom = AlkaliAtom::new_with_cache(data, cache.as_deref())?;
                compute_zeeman_map(&atom, sp.n, sp.l, sp.j, mj_v, *b_min, *b_max, *steps, *dn)
            } else if sp.f.is_some() && data.nuclear_spin_i.value > 0.0 {
                let hf = HyperfineMqdtAtom::new(data)?;
                let lv = hf.level_resolved(&sp)?;
                let mf_v = mj.unwrap_or(lv.f);
                hf.compute_zeeman_map(&lv, mf_v, *b_min, *b_max, *steps)?
            } else {
                let mj_v = mj.unwrap_or(sp.j);
                let atom = DivalentAtom::new(data)?;
                atom.compute_zeeman_map(
                    sp.n,
                    sp.l,
                    sp.s.round() as usize,
                    sp.j,
                    mj_v,
                    *b_min,
                    *b_max,
                    *steps,
                    *dn,
                )?
            };
            let unc = zeeman_unc(&res);
            if cli.json {
                #[derive(Serialize)]
                struct ZeemanWrap {
                    #[serde(flatten)]
                    result: fugu::ZeemanResult,
                    uncertainty: fugu::uncertainty::ZeemanUncertainty,
                }
                println!(
                    "{}",
                    serde_json::to_string_pretty(&ZeemanWrap { result: res, uncertainty: unc })?
                );
            } else {
                println!(
                    "Magnetic map {} {}  (m_j = {:.1}, g_J = {:.5}, ⟨r²⟩ = {:.3e} a₀²)",
                    res.species, res.state, res.mj, res.lande_gj, res.r2_expectation_a02
                );
                println!("──────────────────────────────────────────────────────────────────────");
                println!(
                    "  max 1σ           ± {:.4} MHz (lin), ± {:.3} MHz (dia)",
                    unc.max_linear_mhz_unc, unc.max_diamag_mhz_unc
                );
                println!("  est. 1σ          {}", unc.basis);
                if let Some(ref c) = unc.caveat {
                    println!("  caveat           {c}");
                }
                println!(
                    "\n  {:>8}  {:>12}  {:>13}  {:>12}  {:>8}",
                    "B [G]", "linear [MHz]", "diamag [MHz]", "total [MHz]", "overlap"
                );
                for pt in &res.points {
                    println!(
                        "  {:>8.2}  {:>12.4}  {:>13.5}  {:>12.4}  {:>8.5}",
                        pt.b_field_gauss,
                        pt.linear_shift_mhz,
                        pt.diamagnetic_shift_mhz,
                        pt.total_shift_mhz,
                        pt.overlap_sq
                    );
                }
            }
        }
        Commands::Pair {
            species,
            state,
            species2,
            state2,
            r_min,
            r_max,
            steps,
            theta,
            phi,
            mj,
            mj2,
            e_field,
            e_vec,
            b_field,
            b_vec,
            multipole_order,
            omega_mhz,
            dn,
            forster,
            max_defect_mhz,
        } => {
            if *forster {
                let (data1, state_str) =
                    resolve_species_and_state(&cli, species, state.as_deref())?;
                let sp1 = parse_field_state("pair", &state_str, &data1)?;
                refuse_f("pair --forster", false, &[state2.as_deref().unwrap_or_default()])?;
                require_rydberg_pair_state(&data1, &sp1)?;
                let res = if data1.is_one_valence() {
                    let sp2 = if let Some(ref s2_str) = state2 {
                        StateSpec::parse(s2_str)?
                    } else {
                        sp1.clone()
                    };
                    let mj1_v = mj.unwrap_or(sp1.j);
                    let mj2_v = mj2.unwrap_or_else(|| {
                        if species2.is_none() && state2.is_none() {
                            mj1_v
                        } else {
                            sp2.j
                        }
                    });
                    let atom1 = AlkaliAtom::new_with_cache(data1, cache.as_deref())?;
                    let atom2_owned = if let Some(ref sp2_name) = species2 {
                        if sp2_name != &atom1.data.species {
                            let d2 = load_atom(sp2_name)?;
                            if !d2.is_one_valence() {
                                bail!(
                                    "heteronuclear Forster scan requires an alkali or ion --species2"
                                );
                            }
                            Some(AlkaliAtom::new_with_cache(d2, cache.as_deref())?)
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    let atom2 = atom2_owned.as_ref().unwrap_or(&atom1);
                    require_rydberg_pair_state(&atom2.data, &sp2)?;
                    scan_forster_resonances(
                        &atom1,
                        (sp1.n, sp1.l, sp1.j, mj1_v),
                        atom2,
                        (sp2.n, sp2.l, sp2.j, mj2_v),
                        *theta,
                        *max_defect_mhz,
                        *dn,
                        2.0,
                        15,
                    )
                } else if sp1.f.is_some() && data1.nuclear_spin_i.value > 0.0 {
                    let hf = HyperfineMqdtAtom::new(data1)?;
                    let lv = hf.level_resolved(&sp1)?;
                    let mf_v = mj.unwrap_or(lv.f);
                    hf.scan_forster_resonances(&lv, mf_v, *theta, *max_defect_mhz, *dn, 15)?
                } else {
                    let atom = DivalentAtom::new(data1)?;
                    let mj_v = mj.unwrap_or(sp1.j);
                    atom.scan_forster_resonances(
                        (sp1.n, sp1.l, sp1.s.round() as usize, sp1.j, mj_v),
                        *theta,
                        *max_defect_mhz,
                        *dn,
                        15,
                    )?
                };
                let unc = forster_scan_unc(&res);
                if cli.json {
                    #[derive(Serialize)]
                    struct ForsterWrap {
                        #[serde(flatten)]
                        result: fugu::ForsterScanResult,
                        uncertainty: fugu::uncertainty::ForsterScanUncertainty,
                    }
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&ForsterWrap {
                            result: res,
                            uncertainty: unc,
                        })?
                    );
                } else {
                    println!(
                        "Forster resonance scan |{} {}, {} {}⟩  (|Δ| ≤ {:.0} MHz, θ = {:.1}°)",
                        res.species1,
                        res.state1,
                        res.species2,
                        res.state2,
                        res.max_defect_mhz,
                        res.theta_deg
                    );
                    for c in &res.candidates {
                        println!(
                            "  {:<10} {:<10}  Δ = {:>+9.2} MHz  C₃ = {:>9.4} GHz·μm³  C₆ = {:>+10.2} GHz·μm⁶",
                            c.state_a, c.state_b, c.defect_zero_field_mhz, c.c3_ghz_um3, c.c6_contrib_ghz_um6
                        );
                    }
                }
                return Ok(());
            }
            let parse_vec3 = |raw: &Option<String>,
                              z_fallback: f64,
                              name: &str|
             -> Result<[f64; 3]> {
                if let Some(s) = raw {
                    let parts: Vec<&str> = s.split(',').collect();
                    if parts.len() != 3 {
                        bail!("{name} must have three comma-separated numbers `x,y,z`, got `{s}`");
                    }
                    let x: f64 = parts[0].trim().parse()?;
                    let y: f64 = parts[1].trim().parse()?;
                    let z: f64 = parts[2].trim().parse()?;
                    Ok([x, y, z])
                } else {
                    Ok([0.0, 0.0, z_fallback])
                }
            };
            let e_v3 = parse_vec3(e_vec, *e_field, "--e-vec")?;
            let b_v3 = parse_vec3(b_vec, *b_field, "--b-vec")?;
            let geom_3d = fugu::FieldGeometry3D {
                e_vec_v_cm: e_v3,
                b_vec_gauss: b_v3,
                theta_deg: *theta,
                phi_deg: *phi,
                quantization_axis: None,
            };
            // Under collinear fields (E || z, B || z), SO(2) cylindrical symmetry makes the pair
            // spectrum strictly invariant under arbitrary phi, so dispatching to the collinear
            // order-5 solver preserves exact azimuthal invariance (including at theta = 0, 180 deg).
            let is_non_collinear = !geom_3d.is_collinear_fields();

            let (data1, state_str) = resolve_species_and_state(&cli, species, state.as_deref())?;
            let sp1 = parse_field_state("pair", &state_str, &data1)?;
            let data2 = if let Some(ref sp2_name) = species2 {
                if sp2_name != &data1.species {
                    load_atom(sp2_name)?
                } else {
                    data1.clone()
                }
            } else {
                data1.clone()
            };
            let sp2_parsed = if let Some(ref s2_str) = state2 {
                parse_field_state("pair", s2_str, &data2)?
            } else {
                parse_field_state("pair", &state_str, &data2)?
            };
            let is_isotropic_ground_ss = data1.is_one_valence()
                && data2.is_one_valence()
                && is_ground_s_state(&data1, &sp1)
                && is_ground_s_state(&data2, &sp2_parsed)
                && geom_3d.e_mag_v_cm() < 1.0e-12
                && geom_3d.b_mag_gauss() < 1.0e-12
                && e_field.abs() < 1.0e-12
                && b_field.abs() < 1.0e-12;
            let is_hetero_species = data1.species != data2.species;
            let use_pair_3d = !is_isotropic_ground_ss
                && (is_non_collinear
                    || (is_hetero_species && (!data1.is_one_valence() || !data2.is_one_valence())));

            refuse_f(
                "pair",
                use_pair_3d || sp1.f.is_some(),
                &[state2.as_deref().unwrap_or_default()],
            )?;
            if !is_isotropic_ground_ss {
                require_rydberg_pair_state(&data1, &sp1)?;
                require_rydberg_pair_state(&data2, &sp2_parsed)?;
            }
            if use_pair_3d {
                let sp2 = sp2_parsed;
                let order = (*multipole_order).clamp(3, 5);
                let need_d2 = order >= 4 || geom_3d.b_mag_gauss() > 1.0e-12;
                let build_manifold = |data: &fugu::AtomData,
                                      sp: &StateSpec,
                                      m_opt: Option<f64>|
                 -> Result<(fugu::SingleAtomManifold, bool)> {
                    if data.is_one_valence() {
                        let atom = AlkaliAtom::new_with_cache(data.clone(), cache.as_deref())?;
                        let mv = m_opt.unwrap_or(sp.j);
                        let l_max = (sp.l + 2).max(3);
                        Ok((
                            fugu::SingleAtomManifold::from_alkali(
                                &atom,
                                (sp.n, sp.l, sp.j, mv),
                                (*dn).max(3),
                                l_max,
                                need_d2,
                            )?,
                            false,
                        ))
                    } else if sp.f.is_some() && data.nuclear_spin_i.value > 0.0 {
                        let hf = HyperfineMqdtAtom::new(data.clone())?;
                        let lv = hf.level_resolved(sp)?;
                        let mv = m_opt.unwrap_or(-lv.f);
                        let l_max = (lv.l + 2).max(3);
                        Ok((
                            fugu::SingleAtomManifold::from_hyperfine(
                                &hf,
                                &lv,
                                mv,
                                (*dn).max(3),
                                l_max,
                                need_d2,
                            )?,
                            true,
                        ))
                    } else {
                        let atom = DivalentAtom::new(data.clone())?;
                        let mv = m_opt.unwrap_or(sp.j);
                        let l_max = (sp.l + 2).max(3);
                        Ok((
                            fugu::SingleAtomManifold::from_divalent(
                                &atom,
                                (sp.n, sp.l, sp.s.round() as usize, sp.j, mv),
                                (*dn).max(3),
                                l_max,
                                need_d2,
                            )?,
                            false,
                        ))
                    }
                };
                let (m1, is_fj1) = build_manifold(&data1, &sp1, *mj)?;
                let m2_default =
                    if species2.is_none() && state2.is_none() { Some(m1.m_target) } else { *mj2 };
                let (m2, is_fj2) = build_manifold(&data2, &sp2, m2_default)?;
                let cfg3d =
                    fugu::Pair3DConfig::new(geom_3d, order, *r_min, *r_max, *steps, *omega_mhz);
                let res = fugu::compute_pair_3d(&m1, &m2, &cfg3d)?;
                let unc = if data1.is_one_valence() && data2.is_one_valence() {
                    alkali_pair_unc(sp1.l.max(sp2.l), &res)
                } else {
                    divalent_pair_ext_unc(&res, is_fj1 || is_fj2)
                };
                if cli.json {
                    #[derive(Serialize)]
                    struct PairWrap {
                        #[serde(flatten)]
                        result: fugu::PairInteractionResult,
                        uncertainty: fugu::uncertainty::PairUncertainty,
                    }
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&PairWrap { result: res, uncertainty: unc })?
                    );
                } else {
                    println!(
                        "3D/Heteronuclear Pair |{} {} (m={:+.1}), {} {} (m={:+.1})⟩  (θ = {:.1}°, φ = {:.1}°, order = R^-{}, basis = {})",
                        res.species,
                        res.state,
                        res.mj,
                        res.species2,
                        res.state2,
                        res.mj2,
                        res.theta_deg,
                        res.phi_deg.unwrap_or(0.0),
                        res.multipole_order,
                        res.basis_size
                    );
                    println!(
                        "──────────────────────────────────────────────────────────────────────"
                    );
                    if let (Some(ev), Some(bv)) = (res.e_vec_v_cm, res.b_vec_gauss) {
                        println!(
                            "  fields (3D)      E = ({:.4}, {:.4}, {:.4}) V/cm,  B = ({:.2}, {:.2}, {:.2}) G",
                            ev[0], ev[1], ev[2], bv[0], bv[1], bv[2]
                        );
                    }
                    if res.multipole_order >= 5 {
                        println!(
                            "  first-order C₅   {:+.4} ± {:.4} GHz·μm⁵",
                            res.c5_ghz_um5,
                            unc.c5_ghz_um5_unc.unwrap_or(0.0)
                        );
                    }
                    if let Some(c6_au) = res.c6_au {
                        println!(
                            "  ground-state C₆  {:.6} ± {:.6} E_h·a₀⁶   ({:.2}%)",
                            c6_au,
                            c6_au * unc.c6_rel_unc,
                            100.0 * unc.c6_rel_unc
                        );
                    }
                    println!(
                        "  asymptotic C₆    {:+.3} ± {:.3} GHz·μm⁶   ({:.1}%)",
                        res.c6_ghz_um6,
                        unc.c6_ghz_um6_unc,
                        100.0 * unc.c6_rel_unc
                    );
                    if res.multipole_order >= 4 {
                        println!(
                            "  dipole-quad C₈   {:+.3} ± {:.3} GHz·μm⁸",
                            res.c8_ghz_um8,
                            unc.c8_ghz_um8_unc.unwrap_or(0.0)
                        );
                    }
                    println!(
                        "  blockade R_b     {:.3} ± {:.3} μm  (at Ω/2π = {:.2} MHz)",
                        res.blockade_radius_um, unc.blockade_radius_um_unc, res.omega_mhz
                    );
                    println!("  Le Roy R_LR      {:.3} μm", res.le_roy_radius_um);
                    for pt in &res.curve {
                        let pv = if res.multipole_order >= 4 {
                            pt.perturbative_total_mhz
                        } else {
                            pt.perturbative_c6_mhz
                        };
                        println!(
                            "  R = {:>6.3} μm | V = {:>+11.3} MHz (pert {:>+11.3}) | ov = {:.4} | {}",
                            pt.r_um, pt.energy_shift_mhz, pv, pt.target_overlap_sq, pt.dominant_admixture
                        );
                    }
                }
            } else if data1.is_one_valence() {
                let sp2 = if let Some(ref s2_str) = state2 {
                    StateSpec::parse(s2_str)?
                } else {
                    sp1.clone()
                };
                let mj1_v = mj.unwrap_or(sp1.j);
                let mj2_v = mj2.unwrap_or_else(|| {
                    if species2.is_none() && state2.is_none() {
                        mj1_v
                    } else {
                        sp2.j
                    }
                });
                let atom1 = AlkaliAtom::new_with_cache(data1, cache.as_deref())?;
                let atom2_owned = if let Some(ref sp2_name) = species2 {
                    if sp2_name != &atom1.data.species {
                        let d2 = load_atom(sp2_name)?;
                        if !d2.is_one_valence() {
                            bail!("heteronuclear one-valence pair requires an alkali or ion --species2");
                        }
                        Some(AlkaliAtom::new_with_cache(d2, cache.as_deref())?)
                    } else {
                        None
                    }
                } else {
                    None
                };
                let atom2 = atom2_owned.as_ref().unwrap_or(&atom1);
                let res = compute_pair_interaction_ext(&PairConfig {
                    atom1: &atom1,
                    state1: (sp1.n, sp1.l, sp1.j, mj1_v),
                    atom2,
                    state2: (sp2.n, sp2.l, sp2.j, mj2_v),
                    theta_deg: *theta,
                    e_field_v_cm: *e_field,
                    b_field_gauss: *b_field,
                    multipole_order: *multipole_order,
                    r_min_um: *r_min,
                    r_max_um: *r_max,
                    steps: *steps,
                    omega_mhz: *omega_mhz,
                    dn_cut: *dn,
                });
                let unc = alkali_pair_unc(sp1.l.max(sp2.l), &res);
                if cli.json {
                    #[derive(Serialize)]
                    struct PairWrap {
                        #[serde(flatten)]
                        result: fugu::PairInteractionResult,
                        uncertainty: fugu::uncertainty::PairUncertainty,
                    }
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&PairWrap { result: res, uncertainty: unc })?
                    );
                } else {
                    let is_hetero = res.species != res.species2 || res.state != res.state2;
                    if is_hetero {
                        println!(
                            "Pair interaction |{} {}, {} {}⟩  (θ = {:.1}°, order = {}, basis = {})",
                            res.species,
                            res.state,
                            res.species2,
                            res.state2,
                            res.theta_deg,
                            res.multipole_order,
                            res.basis_size
                        );
                    } else {
                        println!(
                            "Pair interaction {} |{}, {}⟩  (m_j = {:.1}, θ = {:.1}°, basis = {})",
                            res.species,
                            res.state,
                            res.state,
                            res.mj,
                            res.theta_deg,
                            res.basis_size
                        );
                    }
                    println!(
                        "──────────────────────────────────────────────────────────────────────"
                    );
                    if is_hetero {
                        println!(
                            "  states           {} {} (m={:.1}) + {} {} (m={:.1})",
                            res.species, res.state, res.mj, res.species2, res.state2, res.mj2
                        );
                    } else {
                        println!("  state            {}", res.state);
                    }
                    if res.e_field_v_cm.abs() > 0.0 || res.b_field_gauss.abs() > 0.0 {
                        println!(
                            "  external fields  E = {:.4} V/cm,  B = {:.2} G   (asymp shift {:+.3} MHz)",
                            res.e_field_v_cm, res.b_field_gauss, res.asymptotic_field_shift_mhz
                        );
                    }
                    if res.multipole_order >= 5 {
                        println!(
                            "  first-order C₅   {:+.4} ± {:.4} GHz·μm⁵",
                            res.c5_ghz_um5,
                            unc.c5_ghz_um5_unc.unwrap_or(0.0)
                        );
                    }
                    if let Some(c6_au) = res.c6_au {
                        println!(
                            "  ground-state C₆  {:.6} ± {:.6} E_h·a₀⁶   ({:.2}%)",
                            c6_au,
                            c6_au * unc.c6_rel_unc,
                            100.0 * unc.c6_rel_unc
                        );
                    }
                    println!(
                        "  asymptotic C₆    {:+.3} ± {:.3} GHz·μm⁶   ({:.1}%)",
                        res.c6_ghz_um6,
                        unc.c6_ghz_um6_unc,
                        100.0 * unc.c6_rel_unc
                    );
                    if res.multipole_order >= 4 {
                        println!(
                            "  dipole-quad C₈   {:+.3} ± {:.3} GHz·μm⁸",
                            res.c8_ghz_um8,
                            unc.c8_ghz_um8_unc.unwrap_or(0.0)
                        );
                    }
                    println!(
                        "  blockade R_b     {:.3} ± {:.3} μm  (at Ω/2π = {:.2} MHz)",
                        res.blockade_radius_um, unc.blockade_radius_um_unc, res.omega_mhz
                    );
                    println!("  Le Roy R_LR      {:.3} μm", res.le_roy_radius_um);
                    println!("  est. 1σ          {}", unc.basis);
                    if let Some(ref c) = unc.caveat {
                        println!("  caveat           {c}");
                    }
                    println!("\nDominant Forster channels");
                    println!(
                        "  {:<10} {:<10} {:>11}  {:>10}  {:>13}",
                        "state A", "state B", "Δ [MHz]", "C₃ [GHz·μm³]", "C₆ [GHz·μm⁶]"
                    );
                    for ch in res.top_forster_channels.iter().take(5) {
                        println!(
                            "  {:<10} {:<10} {:>11.2}  {:>10.4}  {:>+13.3}",
                            ch.state_a,
                            ch.state_b,
                            ch.defect_mhz,
                            ch.c3_ghz_um3,
                            ch.c6_contrib_ghz_um6
                        );
                    }
                    println!("\nNon-perturbative pair potential V(R, θ)");
                    let pert_hdr =
                        if res.multipole_order >= 4 { "V_pert [MHz]" } else { "C₆/R⁶ [MHz]" };
                    println!(
                        "  {:>7}  {:>12}  {:>12}  {:>8}  {:<26}",
                        "R [μm]", "V_exact [MHz]", pert_hdr, "overlap", "top admixture"
                    );
                    for pt in &res.curve {
                        let pv = if res.multipole_order >= 4 {
                            pt.perturbative_total_mhz
                        } else {
                            pt.perturbative_c6_mhz
                        };
                        println!(
                            "  {:>7.3}  {:>+12.3}  {:>+12.3}  {:>8.4}  {:<26}",
                            pt.r_um,
                            pt.energy_shift_mhz,
                            pv,
                            pt.target_overlap_sq,
                            pt.dominant_admixture
                        );
                    }
                }
            } else {
                let sp2 = sp2_parsed;
                let is_fj = sp1.f.is_some() && data1.nuclear_spin_i.value > 0.0;
                let res = if is_fj {
                    let hf = HyperfineMqdtAtom::new(data1)?;
                    let lv1 = hf.level_resolved(&sp1)?;
                    let lv2 = if state2.is_some() {
                        ensure!(sp2.f.is_some(), "second hyperfine state must specify _F<val>");
                        hf.level_resolved(&sp2)?
                    } else {
                        lv1.clone()
                    };
                    let mf1_v = mj.unwrap_or(-lv1.f);
                    let mf2_v =
                        mj2.unwrap_or_else(|| if state2.is_none() { mf1_v } else { -lv2.f });
                    let mut cfg = HyperfinePairConfig::homonuclear(
                        &lv1, mf1_v, *theta, *b_field, *r_min, *r_max, *steps, *omega_mhz,
                    );
                    cfg.target_b = &lv2;
                    cfg.mf_b = mf2_v;
                    cfg.e_field_v_cm = *e_field;
                    cfg.multipole_order = *multipole_order;
                    cfg.dn = (*dn).max(3);
                    hf.compute_pair_interaction_ext(&cfg)?
                } else {
                    let atom = DivalentAtom::new(data1)?;
                    let mj1_v = mj.unwrap_or(sp1.j);
                    let mj2_v = mj2.unwrap_or_else(|| if state2.is_none() { mj1_v } else { sp2.j });
                    let s1_pair = (sp1.n, sp1.l, sp1.s.round() as usize, sp1.j, mj1_v);
                    let s2_pair = (sp2.n, sp2.l, sp2.s.round() as usize, sp2.j, mj2_v);
                    let mut cfg = DivalentPairConfig::homonuclear(
                        s1_pair, *theta, *b_field, *r_min, *r_max, *steps, *omega_mhz,
                    );
                    cfg.state_b = s2_pair;
                    cfg.e_field_v_cm = *e_field;
                    cfg.multipole_order = *multipole_order;
                    cfg.dn = (*dn).max(3);
                    atom.compute_pair_interaction_ext(&cfg)?
                };
                let unc = divalent_pair_ext_unc(&res, is_fj);
                if cli.json {
                    #[derive(Serialize)]
                    struct PairWrap {
                        #[serde(flatten)]
                        result: fugu::PairInteractionResult,
                        uncertainty: fugu::uncertainty::PairUncertainty,
                    }
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&PairWrap { result: res, uncertainty: unc })?
                    );
                } else {
                    let kind_lbl = if is_fj { "Hyperfine FJ pair" } else { "Divalent MQDT pair" };
                    println!(
                        "{kind_lbl} {} |{} (m={:+.1}), {} (m={:+.1})⟩  (θ = {:.1}°, order = R^-{}, basis = {})",
                        res.species,
                        res.state,
                        res.mj,
                        res.state2,
                        res.mj2,
                        res.theta_deg,
                        res.multipole_order,
                        res.basis_size
                    );
                    println!(
                        "──────────────────────────────────────────────────────────────────────"
                    );
                    if res.e_field_v_cm.abs() > 0.0 || res.b_field_gauss.abs() > 0.0 {
                        println!(
                            "  external fields  E = {:.4} V/cm,  B = {:.2} G   (asymp shift {:+.3} MHz)",
                            res.e_field_v_cm, res.b_field_gauss, res.asymptotic_field_shift_mhz
                        );
                    }
                    if res.multipole_order >= 5 {
                        println!(
                            "  first-order C₅   {:+.4} ± {:.4} GHz·μm⁵",
                            res.c5_ghz_um5,
                            unc.c5_ghz_um5_unc.unwrap_or(0.0)
                        );
                    }
                    if let Some(c6_au) = res.c6_au {
                        println!(
                            "  ground-state C₆  {:.6} ± {:.6} E_h·a₀⁶   ({:.2}%)",
                            c6_au,
                            c6_au * unc.c6_rel_unc,
                            100.0 * unc.c6_rel_unc
                        );
                    }
                    println!(
                        "  asymptotic C₆    {:+.3} ± {:.3} GHz·μm⁶   ({:.1}%)",
                        res.c6_ghz_um6,
                        unc.c6_ghz_um6_unc,
                        100.0 * unc.c6_rel_unc
                    );
                    if res.multipole_order >= 4 {
                        println!(
                            "  dipole-quad C₈   {:+.3} ± {:.3} GHz·μm⁸",
                            res.c8_ghz_um8,
                            unc.c8_ghz_um8_unc.unwrap_or(0.0)
                        );
                    }
                    println!(
                        "  blockade R_b     {:.3} ± {:.3} μm  (at Ω/2π = {:.2} MHz)",
                        res.blockade_radius_um, unc.blockade_radius_um_unc, res.omega_mhz
                    );
                    println!("  Le Roy R_LR      {:.3} μm", res.le_roy_radius_um);
                    println!("  est. 1σ          {}", unc.basis);
                    if let Some(ref c) = unc.caveat {
                        println!("  caveat           {c}");
                    }
                    println!("\nDominant Forster channels");
                    println!(
                        "  {:<14} {:<14} {:>11}  {:>12}  {:>13}",
                        "state A", "state B", "Δ [MHz]", "C₃ [GHz·μm³]", "C₆ [GHz·μm⁶]"
                    );
                    for ch in res.top_forster_channels.iter().take(5) {
                        println!(
                            "  {:<14} {:<14} {:>11.2}  {:>12.4}  {:>+13.3}",
                            ch.state_a,
                            ch.state_b,
                            ch.defect_mhz,
                            ch.c3_ghz_um3,
                            ch.c6_contrib_ghz_um6
                        );
                    }
                    println!("\nNon-perturbative pair potential V(R, θ)");
                    let pert_hdr =
                        if res.multipole_order >= 4 { "V_pert [MHz]" } else { "C₆/R⁶ [MHz]" };
                    println!(
                        "  {:>7}  {:>12}  {:>12}  {:>8}  {:>10}  {:<28}",
                        "R [μm]",
                        "V_exact [MHz]",
                        pert_hdr,
                        "overlap",
                        "intr [MHz]",
                        "top admixture"
                    );
                    for pt in &res.curve {
                        let pv = if res.multipole_order >= 4 {
                            pt.perturbative_total_mhz
                        } else {
                            pt.perturbative_c6_mhz
                        };
                        let intr = pt
                            .nearest_intruder_mhz
                            .map(|v| format!("{v:+.1}"))
                            .unwrap_or_else(|| "-".to_string());
                        let lr_tag = if pt.beyond_le_roy { " [<=R_LR]" } else { "" };
                        println!(
                            "  {:>7.3}  {:>+12.3}  {:>+12.3}  {:>8.4}  {:>10}  {}{}",
                            pt.r_um,
                            pt.energy_shift_mhz,
                            pv,
                            pt.target_overlap_sq,
                            intr,
                            pt.dominant_admixture,
                            lr_tag
                        );
                    }
                }
            }
        }
        Commands::Forster {
            species,
            state,
            species2,
            state2,
            mj,
            mj2,
            theta,
            max_defect_mhz,
            dn,
            max_e_field,
            top,
        } => {
            let (data1, state_str) = resolve_species_and_state(&cli, species, state.as_deref())?;
            let sp1 = parse_field_state("forster", &state_str, &data1)?;
            refuse_f("forster", false, &[state2.as_deref().unwrap_or_default()])?;
            let res = if data1.is_one_valence() {
                let sp2 = if let Some(ref s2_str) = state2 {
                    StateSpec::parse(s2_str)?
                } else {
                    sp1.clone()
                };
                let mj1_v = mj.unwrap_or(sp1.j);
                let mj2_v = mj2.unwrap_or_else(|| {
                    if species2.is_none() && state2.is_none() {
                        mj1_v
                    } else {
                        sp2.j
                    }
                });
                let atom1 = AlkaliAtom::new_with_cache(data1, cache.as_deref())?;
                let atom2_owned = if let Some(ref sp2_name) = species2 {
                    if sp2_name != &atom1.data.species {
                        let d2 = load_atom(sp2_name)?;
                        if !d2.is_one_valence() {
                            bail!(
                                "heteronuclear Forster scan requires an alkali or ion --species2"
                            );
                        }
                        Some(AlkaliAtom::new_with_cache(d2, cache.as_deref())?)
                    } else {
                        None
                    }
                } else {
                    None
                };
                let atom2 = atom2_owned.as_ref().unwrap_or(&atom1);
                scan_forster_resonances(
                    &atom1,
                    (sp1.n, sp1.l, sp1.j, mj1_v),
                    atom2,
                    (sp2.n, sp2.l, sp2.j, mj2_v),
                    *theta,
                    *max_defect_mhz,
                    *dn,
                    *max_e_field,
                    *top,
                )
            } else if sp1.f.is_some() && data1.nuclear_spin_i.value > 0.0 {
                let hf = HyperfineMqdtAtom::new(data1)?;
                let lv = hf.level_resolved(&sp1)?;
                let mf_v = mj.unwrap_or(lv.f);
                hf.scan_forster_resonances(&lv, mf_v, *theta, *max_defect_mhz, *dn, *top)?
            } else {
                let atom = DivalentAtom::new(data1)?;
                let mj_v = mj.unwrap_or(sp1.j);
                atom.scan_forster_resonances(
                    (sp1.n, sp1.l, sp1.s.round() as usize, sp1.j, mj_v),
                    *theta,
                    *max_defect_mhz,
                    *dn,
                    *top,
                )?
            };
            let unc = forster_scan_unc(&res);
            if cli.json {
                #[derive(Serialize)]
                struct ForsterWrap {
                    #[serde(flatten)]
                    result: fugu::ForsterScanResult,
                    uncertainty: fugu::uncertainty::ForsterScanUncertainty,
                }
                println!(
                    "{}",
                    serde_json::to_string_pretty(&ForsterWrap { result: res, uncertainty: unc })?
                );
            } else {
                println!(
                    "Forster resonance scan |{} {}, {} {}⟩  (|Δ| ≤ {:.0} MHz, θ = {:.1}°)",
                    res.species1,
                    res.state1,
                    res.species2,
                    res.state2,
                    res.max_defect_mhz,
                    res.theta_deg
                );
                println!(
                    "──────────────────────────────────────────────────────────────────────────────"
                );
                println!(
                    "  {:<10} {:<10} {:>11}  {:>12}  {:>12}  {:>13}",
                    "state A",
                    "state B",
                    "Δ [MHz]",
                    "C₃ [GHz·μm³]",
                    "C₆ [GHz·μm⁶]",
                    "E_res [mV/cm]"
                );
                for c in &res.candidates {
                    let e_str = match c.e_res_mv_cm {
                        Some(v) => format!("{:.2}", v),
                        None => "-".to_string(),
                    };
                    println!(
                        "  {:<10} {:<10} {:>+11.2}  {:>12.4}  {:>+12.2}  {:>13}",
                        c.state_a,
                        c.state_b,
                        c.defect_zero_field_mhz,
                        c.c3_ghz_um3,
                        c.c6_contrib_ghz_um6,
                        e_str
                    );
                }
                println!("  est. 1σ: {}", unc.basis);
            }
        }
        Commands::FitMqdt { species, series, input, cv_split, from_anchors, train_n_max } => {
            if !cv_split.eq_ignore_ascii_case("structural") {
                bail!("unsupported --cv-split '{}'; expected 'structural'", cv_split);
            }
            let mut fit_in: MqdtFitInput = if let Some(ref path) = input {
                if *from_anchors {
                    bail!("--from-anchors cannot be combined with --input");
                }
                let raw = std::fs::read_to_string(path)?;
                serde_json::from_str(&raw)?
            } else {
                let data = load_species(&cli, Some(species.as_str()))?;
                if *from_anchors {
                    build_anchor_mqdt_fit_input(&data, series)?
                } else {
                    build_builtin_mqdt_fit_input(&data, series)?
                }
            };
            let held = train_n_max.map(|n| fugu::mqdt_fit::split_train_n_max(&mut fit_in, n));
            let res = fit_mqdt_pole_safe(&fit_in);
            let unc = mqdt_fit_unc(&res);
            #[derive(Serialize)]
            struct HoldoutLevel {
                id: String,
                n: usize,
                exp_cm: f64,
                pred_cm: Option<f64>,
                resid_cm: Option<f64>,
            }
            let holdout: Option<Vec<HoldoutLevel>> = held.as_ref().map(|lvls| {
                lvls.iter()
                    .map(|lv| {
                        let pred = res.query_energies_cm.get(&lv.id).copied();
                        HoldoutLevel {
                            id: lv.id.clone(),
                            n: lv.n,
                            exp_cm: lv.energy_cm,
                            pred_cm: pred,
                            resid_cm: pred.map(|p| p - lv.energy_cm),
                        }
                    })
                    .collect()
            });
            let holdout_missing =
                holdout.as_ref().map(|h| h.iter().filter(|x| x.pred_cm.is_none()).count());
            let holdout_rms_cm = holdout.as_ref().map(|h| {
                let r: Vec<f64> = h.iter().filter_map(|x| x.resid_cm).collect();
                (!r.is_empty())
                    .then(|| (r.iter().map(|x| x * x).sum::<f64>() / r.len() as f64).sqrt())
            });
            if cli.json {
                #[derive(Serialize)]
                struct FitWrap {
                    method: [Method; 1],
                    #[serde(flatten)]
                    result: fugu::MqdtFitResult,
                    uncertainty: fugu::uncertainty::MqdtFitUncertainty,
                    #[serde(skip_serializing_if = "Option::is_none")]
                    holdout: Option<Vec<HoldoutLevel>>,
                    #[serde(skip_serializing_if = "Option::is_none")]
                    holdout_missing: Option<usize>,
                    #[serde(skip_serializing_if = "Option::is_none")]
                    holdout_rms_cm: Option<Option<f64>>,
                }
                println!(
                    "{}",
                    serde_json::to_string_pretty(&FitWrap {
                        method: [Method::MqdtFit],
                        result: res,
                        uncertainty: unc,
                        holdout,
                        holdout_missing,
                        holdout_rms_cm,
                    })?
                );
            } else {
                println!(
                    "Pole-safe MQDT fit {} {}  (cv = {}, status = {})",
                    res.species, res.series, cv_split, res.status
                );
                println!("──────────────────────────────────────────────────────────────────────");
                if res.status != "ok" {
                    if let Some(ref d) = res.diagnostic {
                        println!("  diagnostic       {d}");
                    }
                    println!(
                        "  SVD guard        cond = {:.2e},  eff_rank = {:.2}",
                        res.condition_number, res.effective_rank
                    );
                } else {
                    println!(
                        "  selected tier    {}  ({} params, {} train levels)",
                        res.tier, res.n_params, res.n_train
                    );
                    println!(
                        "  pole safety      {} in window, {} stray poles, {} branch swaps",
                        res.pole_count_in_window,
                        res.stray_poles_detected,
                        res.branch_swaps_detected
                    );
                    if !res.pole_energies_cm.is_empty() {
                        let ps: Vec<String> =
                            res.pole_energies_cm.iter().map(|p| format!("{p:.2}")).collect();
                        println!("  pole energies    [{}] cm⁻¹", ps.join(", "));
                    }
                    println!(
                        "  train residuals  RMS = {:.4} cm⁻¹,  σ_μ = {:.2e}",
                        res.train_rms_cm, res.sigma_mu_est
                    );
                    println!(
                        "  SVD Jacobian     cond = {:.2e},  eff_rank = {:.2} / {}",
                        res.condition_number, res.effective_rank, res.n_params
                    );
                    println!("  held-out queries {} predicted", res.query_energies_cm.len());
                    for (qid, e_cm) in res.query_energies_cm.iter().take(6) {
                        println!("    {:<12}   {:.4} cm⁻¹", qid, e_cm);
                    }
                }
                println!("  est. 1σ          {}", unc.basis);
                if let Some(ref c) = unc.caveat {
                    println!("  caveat           {c}");
                }
            }
        }
        Commands::Verify { all } => {
            #[derive(Serialize)]
            struct CheckItem {
                method: Vec<Method>,
                command: String,
                name: String,
                measured: String,
                reference: String,
                tolerance: String,
                pass: bool,
            }
            let mut items = Vec::new();
            let rel_err = |m: f64, r: f64| (m - r).abs() / r.abs();

            // 1. Hydrogen n=150 Seaton R-matrix
            let r0 = 35.0;
            let g_rm = FeDvr::new(FeDvr::graded_edges(r0, 10, 10, 0.005, 6.0, 1.25), 8, false);
            let seaton = SeatonInterpolator::new(r0, 1);
            let nh = g_rm.n();
            let mut h0 = g_rm.t_kin.clone();
            for i in 0..nh {
                h0[(i, i)] += -1.0 / g_rm.r[i];
            }
            let (eig_vals, eig_vecs) = FeDvr::checked_symmetric_eigen(&h0);
            let b_amp = g_rm.boundary_amp;
            let e150 = seaton.verify_exact_hydrogen(150, 0, |e_au| {
                let mut rm = 0.0;
                for (k, &ev) in eig_vals.iter().enumerate() {
                    let p = eig_vecs[(nh - 1, k)] * b_amp;
                    rm += p * p / (ev - e_au);
                }
                0.5 * rm
            });
            let h_err = (e150 + 0.5 / (150.0 * 150.0)).abs() / (0.5 / (150.0 * 150.0));
            items.push(CheckItem {
                method: vec![Method::FeDvr, Method::SeatonRMatrix, Method::HydrogenAnalytic],
                command: "seaton".into(),
                name: "exact_hydrogen_n150".into(),
                measured: format!("{h_err:.2e}"),
                reference: "exact -1/(2*150^2) Ha".into(),
                tolerance: "< 1e-9".into(),
                pass: h_err < 1.0e-9,
            });

            // 2. FE-DVR commutator TRK gauge
            let gd = FeDvr::new(FeDvr::graded_edges(40.0, 10, 10, 0.01, 6.0, 1.3), 8, true);
            let nd = gd.n();
            let mut hs = gd.t_kin.clone();
            let mut hp = gd.t_kin.clone();
            for i in 0..nd {
                let r = gd.r[i];
                hs[(i, i)] += -1.0 / r;
                hp[(i, i)] += -1.0 / r + 1.0 / (r * r);
            }
            let (ge, te) = gd.check_commutator_gauge(&hs, &hp);
            items.push(CheckItem {
                method: vec![Method::FeDvr],
                command: "fedvr".into(),
                name: "fe_dvr_commutator_trk".into(),
                measured: format!("{:.2e}", ge.max(te)),
                reference: "exact commutator TRK".into(),
                tolerance: "< 1e-11".into(),
                pass: ge.max(te) < 1.0e-11,
            });

            // 3. Core 87Rb and 88Sr fast checks (always run)
            let rb = AlkaliAtom::new_with_cache(load_atom("87Rb")?, cache.as_deref())?;
            let a_rb = rb.core.alpha_d_rpa_0;
            items.push(CheckItem {
                method: vec![Method::ZoraRpa],
                command: "pol".into(),
                name: "87Rb⁺ core RPA α_d".into(),
                measured: format!("{a_rb:.4} a₀³"),
                reference: "9.076 a₀³ (Berl 2020)".into(),
                tolerance: "± 0.25 a₀³".into(),
                pass: (a_rb - 9.076).abs() < 0.25,
            });
            let tuneout = rb.find_tune_out_nm(Some(2.0))?;
            let to_rb_f2 = tuneout.wavelength_nm;
            items.push(CheckItem {
                method: tuneout.methods,
                command: "tuneout".into(),
                name: "87Rb 5S₁/₂ F=2 tune-out".into(),
                measured: format!("{to_rb_f2:.4} nm"),
                reference: "790.0323 nm (Leonard 2015 err.)".into(),
                tolerance: "± 0.005 nm".into(),
                pass: (to_rb_f2 - 790.032326).abs() < 0.005,
            });
            let p70 = compute_pair_interaction(&rb, 70, 0, 0.5, 0.5, 0.0, 6.0, 12.0, 4, 2.0, 5);
            items.push(CheckItem {
                method: p70.field_methods["c6_ghz_um6"].clone(),
                command: "pair".into(),
                name: "87Rb 70S₁/₂ C₆".into(),
                measured: format!("{:+.1} GHz·μm⁶", p70.c6_ghz_um6),
                reference: "+862.6 GHz·μm⁶ (ARC 3.4 cross-code)".into(),
                tolerance: "< 3%".into(),
                pass: rel_err(p70.c6_ghz_um6, 862.65) < 0.03,
            });
            let sr = DivalentAtom::new(load_atom("88Sr")?)?;
            let lv16 = sr.level(16, 2, 0, 2.0)?;
            items.push(CheckItem {
                method: lv16.methods,
                command: "level".into(),
                name: "88Sr 16 ¹D₂ MQDT".into(),
                measured: format!("{:.4} cm⁻¹", lv16.energy_cm),
                reference: "45362.1413 cm⁻¹ (Vaillant 2024)".into(),
                tolerance: "± 0.02 cm⁻¹".into(),
                pass: (lv16.energy_cm - 45362.14128).abs() < 0.02,
            });

            if *all {
                let li = AlkaliAtom::new_with_cache(load_atom("7Li")?, cache.as_deref())?;
                let na = AlkaliAtom::new_with_cache(load_atom("23Na")?, cache.as_deref())?;
                let k39 = AlkaliAtom::new_with_cache(load_atom("39K")?, cache.as_deref())?;
                let cs = AlkaliAtom::new_with_cache(load_atom("133Cs")?, cache.as_deref())?;
                let yb = DivalentAtom::new(load_atom("174Yb")?)?;

                // Spectra: level & series
                let lv_rb70 = rb.level(70, 0, 0.5);
                items.push(CheckItem {
                    method: lv_rb70.methods,
                    command: "level".into(),
                    name: "87Rb 70S₁/₂ E_bind".into(),
                    measured: format!("{:.4} cm⁻¹", lv_rb70.binding_energy_cm),
                    reference: "24.5417 cm⁻¹ (Mack 2011)".into(),
                    tolerance: "± 0.002 cm⁻¹".into(),
                    pass: (lv_rb70.binding_energy_cm - 24.5417).abs() < 0.002,
                });
                let lv_cs15h = cs.level(15, 5, 5.5);
                items.push(CheckItem {
                    method: lv_cs15h.methods,
                    command: "series".into(),
                    name: "133Cs 15H₁₁/₂ zero-shot".into(),
                    measured: format!("{:.5} cm⁻¹", lv_cs15h.binding_energy_cm),
                    reference: "487.8731 cm⁻¹ (Allinson 2025)".into(),
                    tolerance: "± 0.005 cm⁻¹".into(),
                    pass: (lv_cs15h.binding_energy_cm - 487.87308).abs() < 0.005,
                });
                let lv_sr16_3 = sr.level(16, 2, 1, 2.0)?;
                items.push(CheckItem {
                    method: lv_sr16_3.methods,
                    command: "level".into(),
                    name: "88Sr 16 ³D₂ MQDT".into(),
                    measured: format!("{:.4} cm⁻¹", lv_sr16_3.energy_cm),
                    reference: "45350.5239 cm⁻¹ (Vaillant 2024)".into(),
                    tolerance: "± 0.02 cm⁻¹".into(),
                    pass: (lv_sr16_3.energy_cm - 45350.52392).abs() < 0.02,
                });
                let lv_yb26 = yb.level(26, 2, 1, 2.0)?;
                items.push(CheckItem {
                    method: lv_yb26.methods,
                    command: "level".into(),
                    name: "174Yb 26 ³D₂ MQDT".into(),
                    measured: format!("{:.4} cm⁻¹", lv_yb26.energy_cm),
                    reference: "50240.0358 cm⁻¹ (Peper 2025)".into(),
                    tolerance: "± 0.05 cm⁻¹".into(),
                    pass: (lv_yb26.energy_cm - 50240.0358).abs() < 0.05,
                });

                // Transitions: reduced E1 matrix elements (Brueckner + full nonlocal RPA)
                let d_rb_d1 = rb.reduced_e1(5, 0, 0.5, 5, 1, 0.5).abs();
                items.push(CheckItem {
                    method: vec![Method::OneElectronModelPotential],
                    command: "transition".into(),
                    name: "87Rb 5S₁/₂-5P₁/₂ |⟨‖d‖⟩|".into(),
                    measured: format!("{d_rb_d1:.4} e a₀"),
                    reference: "4.231 e a₀ (Steck/Safronova)".into(),
                    tolerance: "< 0.5%".into(),
                    pass: rel_err(d_rb_d1, 4.231) < 0.005,
                });
                let d_rb_d2 = rb.reduced_e1(5, 0, 0.5, 5, 1, 1.5).abs();
                items.push(CheckItem {
                    method: vec![Method::OneElectronModelPotential],
                    command: "transition".into(),
                    name: "87Rb 5S₁/₂-5P₃/₂ |⟨‖d‖⟩|".into(),
                    measured: format!("{d_rb_d2:.4} e a₀"),
                    reference: "5.978 e a₀ (Steck/Safronova)".into(),
                    tolerance: "< 0.5%".into(),
                    pass: rel_err(d_rb_d2, 5.978) < 0.005,
                });
                let d_rb_6p = rb.reduced_e1(5, 0, 0.5, 6, 1, 1.5).abs();
                items.push(CheckItem {
                    method: vec![Method::OneElectronModelPotential],
                    command: "transition".into(),
                    name: "87Rb 5S₁/₂-6P₃/₂ |⟨‖d‖⟩|".into(),
                    measured: format!("{d_rb_6p:.4} e a₀"),
                    reference: "0.5230 e a₀ (Herold 2012)".into(),
                    tolerance: "< 1.0%".into(),
                    pass: rel_err(d_rb_6p, 0.5230) < 0.01,
                });
                let d_k_d2 = k39.reduced_e1(4, 0, 0.5, 4, 1, 1.5).abs();
                items.push(CheckItem {
                    method: vec![Method::OneElectronModelPotential],
                    command: "transition".into(),
                    name: "39K 4S₁/₂-4P₃/₂ |⟨‖d‖⟩|".into(),
                    measured: format!("{d_k_d2:.4} e a₀"),
                    reference: "5.807 e a₀ (Safronova)".into(),
                    tolerance: "< 0.5%".into(),
                    pass: rel_err(d_k_d2, 5.807) < 0.005,
                });
                let d_cs_d2 = cs.reduced_e1(6, 0, 0.5, 6, 1, 1.5).abs();
                items.push(CheckItem {
                    method: vec![Method::OneElectronModelPotential],
                    command: "transition".into(),
                    name: "133Cs 6S₁/₂-6P₃/₂ |⟨‖d‖⟩|".into(),
                    measured: format!("{d_cs_d2:.4} e a₀"),
                    reference: "6.335 e a₀ (Steck/Safronova)".into(),
                    tolerance: "< 0.5%".into(),
                    pass: rel_err(d_cs_d2, 6.335) < 0.005,
                });

                // Polarizabilities: core RPA, ground static, 1064 nm Rydberg tweezer
                let a_cs = cs.core.alpha_d_rpa_0;
                items.push(CheckItem {
                    method: vec![Method::ZoraRpa],
                    command: "pol".into(),
                    name: "133Cs⁺ core RPA α_d".into(),
                    measured: format!("{a_cs:.3} a₀³"),
                    reference: "15.73 a₀³ (Allinson 2025)".into(),
                    tolerance: "± 0.35 a₀³".into(),
                    pass: (a_cs - 15.73).abs() < 0.35,
                });
                let pol_li_result = li.polarizability(2, 0, 0.5, None, 0.0);
                let pol_li = pol_li_result.alpha_scalar_au;
                items.push(CheckItem {
                    method: pol_li_result.methods,
                    command: "pol".into(),
                    name: "7Li 2S₁/₂ static α₀".into(),
                    measured: format!("{pol_li:.2} a₀³"),
                    reference: "164.2 a₀³ (Miffre 2006)".into(),
                    tolerance: "± 1.5 a₀³".into(),
                    pass: (pol_li - 164.2).abs() < 1.5,
                });
                let pol_na_result = na.polarizability(3, 0, 0.5, None, 0.0);
                let pol_na = pol_na_result.alpha_scalar_au;
                items.push(CheckItem {
                    method: pol_na_result.methods,
                    command: "pol".into(),
                    name: "23Na 3S₁/₂ static α₀".into(),
                    measured: format!("{pol_na:.2} a₀³"),
                    reference: "162.7 a₀³ (Ekstrom 1995)".into(),
                    tolerance: "± 1.5 a₀³".into(),
                    pass: (pol_na - 162.7).abs() < 1.5,
                });
                let pol_k_result = k39.polarizability(4, 0, 0.5, None, 0.0);
                let pol_k = pol_k_result.alpha_scalar_au;
                items.push(CheckItem {
                    method: pol_k_result.methods,
                    command: "pol".into(),
                    name: "39K 4S₁/₂ static α₀".into(),
                    measured: format!("{pol_k:.2} a₀³"),
                    reference: "290.6 a₀³ (Holmgren 2010)".into(),
                    tolerance: "± 2.5 a₀³".into(),
                    pass: (pol_k - 290.6).abs() < 2.5,
                });
                let pol_rb_result = rb.polarizability(5, 0, 0.5, None, 0.0);
                let pol_rb = pol_rb_result.alpha_scalar_au;
                items.push(CheckItem {
                    method: pol_rb_result.methods,
                    command: "pol".into(),
                    name: "87Rb 5S₁/₂ static α₀".into(),
                    measured: format!("{pol_rb:.2} a₀³"),
                    reference: "319.8 a₀³ (Gregoire 2015)".into(),
                    tolerance: "± 2.0 a₀³".into(),
                    pass: (pol_rb - 319.8).abs() < 2.0,
                });
                let pol_cs_result = cs.polarizability(6, 0, 0.5, None, 0.0);
                let pol_cs = pol_cs_result.alpha_scalar_au;
                items.push(CheckItem {
                    method: pol_cs_result.methods,
                    command: "pol".into(),
                    name: "133Cs 6S₁/₂ static α₀".into(),
                    measured: format!("{pol_cs:.2} a₀³"),
                    reference: "400.8 a₀³ (Gregoire 2015)".into(),
                    tolerance: "± 2.5 a₀³".into(),
                    pass: (pol_cs - 400.8).abs() < 2.5,
                });
                let pol_ryd_result = rb.polarizability(70, 0, 0.5, None, 1064.0);
                let pol_ryd = pol_ryd_result.alpha_scalar_au;
                items.push(CheckItem {
                    method: pol_ryd_result.methods,
                    command: "pol".into(),
                    name: "87Rb 70S₁/₂ 1064nm tweezer".into(),
                    measured: format!("{pol_ryd:.2} a₀³"),
                    reference: "-536.2 a₀³ (Patenotte 2026)".into(),
                    tolerance: "± 3.0 a₀³".into(),
                    pass: (pol_ryd - (-536.2)).abs() < 3.0,
                });

                // Tune-out and clock magic wavelengths
                let to_rb_f1_result = rb.find_tune_out_nm(Some(1.0))?;
                let to_rb_f1 = to_rb_f1_result.wavelength_nm;
                items.push(CheckItem {
                    method: to_rb_f1_result.methods,
                    command: "tuneout".into(),
                    name: "87Rb 5S₁/₂ F=1 tune-out".into(),
                    measured: format!("{to_rb_f1:.4} nm"),
                    reference: "790.0186 nm (Schmidt 2016)".into(),
                    tolerance: "± 0.005 nm".into(),
                    pass: (to_rb_f1 - 790.01858).abs() < 0.005,
                });
                let to_k_result = k39.find_tune_out_nm(None)?;
                let to_k = to_k_result.wavelength_nm;
                items.push(CheckItem {
                    method: to_k_result.methods,
                    command: "tuneout".into(),
                    name: "39K 4S₁/₂ tune-out".into(),
                    measured: format!("{to_k:.4} nm"),
                    reference: "768.9712 nm (Holmgren 2012)".into(),
                    tolerance: "± 0.005 nm".into(),
                    pass: (to_k - 768.9712).abs() < 0.005,
                });
                let (magic_sr, _) = sr.clock_magic_wavelength_nm()?;
                items.push(CheckItem {
                    method: vec![Method::StoredCatalog, Method::SumOverStates],
                    command: "tuneout".into(),
                    name: "88Sr ¹S₀-³P₀ clock magic".into(),
                    measured: format!("{magic_sr:.4} nm"),
                    reference: "813.427 nm (Safronova 2013)".into(),
                    tolerance: "± 0.02 nm".into(),
                    pass: (magic_sr - 813.427).abs() < 0.02,
                });
                let (magic_yb, _) = yb.clock_magic_wavelength_nm()?;
                items.push(CheckItem {
                    method: vec![Method::StoredCatalog, Method::SumOverStates],
                    command: "tuneout".into(),
                    name: "174Yb ¹S₀-³P₀ clock magic".into(),
                    measured: format!("{magic_yb:.4} nm"),
                    reference: "759.354 nm (Beloy 2012)".into(),
                    tolerance: "± 0.02 nm".into(),
                    pass: (magic_yb - 759.354).abs() < 0.02,
                });

                // Lifetimes: natural D2 linewidths & 300 K Rydberg BBR lifetimes
                let lf_rb5p = compute_lifetime(&rb, 5, 1, 1.5, 0.0);
                let g_rb5p = lf_rb5p.rate_radiative_s_inv / (2.0 * PI * 1.0e6);
                items.push(CheckItem {
                    method: lf_rb5p.rate_methods(true, false, false),
                    command: "lifetime".into(),
                    name: "87Rb 5P₃/₂ linewidth Γ/2π".into(),
                    measured: format!("{g_rb5p:.3} MHz"),
                    reference: "6.065 MHz (Steck)".into(),
                    tolerance: "< 1.0%".into(),
                    pass: rel_err(g_rb5p, 6.065) < 0.01,
                });
                let lf_cs6p = compute_lifetime(&cs, 6, 1, 1.5, 0.0);
                let g_cs6p = lf_cs6p.rate_radiative_s_inv / (2.0 * PI * 1.0e6);
                items.push(CheckItem {
                    method: lf_cs6p.rate_methods(true, false, false),
                    command: "lifetime".into(),
                    name: "133Cs 6P₃/₂ linewidth Γ/2π".into(),
                    measured: format!("{g_cs6p:.3} MHz"),
                    reference: "5.222 MHz (Steck)".into(),
                    tolerance: "< 1.0%".into(),
                    pass: rel_err(g_cs6p, 5.222) < 0.01,
                });
                let lf_rb50 = compute_lifetime(&rb, 50, 0, 0.5, 300.0);
                items.push(CheckItem {
                    method: lf_rb50.rate_methods(true, true, false),
                    command: "lifetime".into(),
                    name: "87Rb 50S₁/₂ τ (300 K)".into(),
                    measured: format!("{:.2} μs", lf_rb50.tau_total_us),
                    reference: "62.43 μs (ARC / Šibalić 2017)".into(),
                    tolerance: "< 1.5%".into(),
                    pass: rel_err(lf_rb50.tau_total_us, 62.432) < 0.015,
                });
                let lf_rb70 = compute_lifetime(&rb, 70, 0, 0.5, 300.0);
                items.push(CheckItem {
                    method: lf_rb70.rate_methods(true, true, false),
                    command: "lifetime".into(),
                    name: "87Rb 70S₁/₂ τ (300 K)".into(),
                    measured: format!("{:.2} μs", lf_rb70.tau_total_us),
                    reference: "146.51 μs (ARC / Šibalić 2017)".into(),
                    tolerance: "< 1.5%".into(),
                    pass: rel_err(lf_rb70.tau_total_us, 146.509) < 0.015,
                });

                // Stark, Zeeman, Rabi
                let st70 = compute_stark_map(&rb, 70, 0, 0.5, 0.5, 0.0, 0.5, 5, 2, 4);
                items.push(CheckItem {
                    method: st70.field_methods["alpha_dc_au"].clone(),
                    command: "stark".into(),
                    name: "87Rb 70S₁/₂ DC α₀".into(),
                    measured: format!("{:.2} MHz/(V/cm)²", st70.alpha_dc_mhz_per_vcm2),
                    reference: "532 MHz/(V/cm)² (O'Sullivan 1985)".into(),
                    tolerance: "< 3%".into(),
                    pass: rel_err(st70.alpha_dc_mhz_per_vcm2, 532.0) < 0.03,
                });
                let zm70 = compute_zeeman_map(&rb, 70, 0, 0.5, 0.5, 0.0, 100.0, 3, 1);
                let dia100 = zm70.points.last().map(|p| p.diamagnetic_shift_mhz).unwrap_or(0.0);
                items.push(CheckItem {
                    method: zm70.methods,
                    command: "zeeman".into(),
                    name: "87Rb 70S₁/₂ diamag (100 G)".into(),
                    measured: format!("{dia100:.3} MHz"),
                    reference: "49.596 MHz (exact ⟨r²⟩)".into(),
                    tolerance: "< 0.5%".into(),
                    pass: rel_err(dia100, 49.596) < 0.005,
                });
                let leg1 = compute_single_photon_drive(&rb, (5, 0, 0.5), (6, 1, 1.5), "e1", None);
                let leg2 = compute_single_photon_drive(&rb, (6, 1, 1.5), (70, 0, 0.5), "e1", None);
                items.push(CheckItem {
                    method: Method::combine(&leg1.energy_methods, &leg2.energy_methods),
                    command: "transition".into(),
                    name: "87Rb 5S-6P₃/₂ / 6P₃/₂-70S λ".into(),
                    measured: format!("{:.3} / {:.2} nm", leg1.wavelength_nm, leg2.wavelength_nm),
                    reference: "420.298 / 1012.79 nm (NIST)".into(),
                    tolerance: "±0.02 / ±0.05 nm".into(),
                    pass: (leg1.wavelength_nm - 420.298).abs() < 0.02
                        && (leg2.wavelength_nm - 1012.79).abs() < 0.05,
                });

                // Pair interactions: Beguin 2013 D-states, Ravets 2014 Forster C3, Sr 60 1S0
                let p53 = compute_pair_interaction(&rb, 53, 2, 1.5, 1.5, 0.0, 4.0, 8.0, 3, 2.0, 5);
                items.push(CheckItem {
                    method: p53.field_methods["c6_ghz_um6"].clone(),
                    command: "pair".into(),
                    name: "87Rb 53D₃/₂ |C₆| (θ=0°)".into(),
                    measured: format!("{:.2} GHz·μm⁶", p53.c6_ghz_um6.abs()),
                    reference: "16.9 GHz·μm⁶ th (Beguin 2013)".into(),
                    tolerance: "< 5%".into(),
                    pass: rel_err(p53.c6_ghz_um6.abs(), 16.9) < 0.05,
                });
                let p62 = compute_pair_interaction(&rb, 62, 2, 1.5, 1.5, 0.0, 5.0, 10.0, 3, 2.0, 5);
                items.push(CheckItem {
                    method: p62.field_methods["c6_ghz_um6"].clone(),
                    command: "pair".into(),
                    name: "87Rb 62D₃/₂ |C₆| (θ=0°)".into(),
                    measured: format!("{:.1} GHz·μm⁶", p62.c6_ghz_um6.abs()),
                    reference: "766 GHz·μm⁶ th (Beguin 2013)".into(),
                    tolerance: "< 3%".into(),
                    pass: rel_err(p62.c6_ghz_um6.abs(), 766.0) < 0.03,
                });
                let p82 = compute_pair_interaction(&rb, 82, 2, 1.5, 1.5, 0.0, 8.0, 14.0, 3, 2.0, 5);
                items.push(CheckItem {
                    method: p82.field_methods["c6_ghz_um6"].clone(),
                    command: "pair".into(),
                    name: "87Rb 82D₃/₂ |C₆| (θ=0°)".into(),
                    measured: format!("{:.0} GHz·μm⁶", p82.c6_ghz_um6.abs()),
                    reference: "8870 GHz·μm⁶ th (Beguin 2013)".into(),
                    tolerance: "< 3%".into(),
                    pass: rel_err(p82.c6_ghz_um6.abs(), 8870.0) < 0.03,
                });
                let c3_59d = compute_resonant_c3(
                    &rb,
                    (59, 2, 1.5, 1.5),
                    (59, 2, 1.5, 1.5),
                    (61, 1, 0.5, 0.5),
                    (57, 3, 2.5, 2.5),
                    0.0,
                );
                items.push(CheckItem {
                    method: vec![Method::RitzQuantumDefect, Method::CoulombRadial],
                    command: "pair".into(),
                    name: "87Rb 59D₃/₂ Forster C₃".into(),
                    measured: format!("{c3_59d:.3} GHz·μm³"),
                    reference: "2.54 GHz·μm³ th (Ravets 2014)".into(),
                    tolerance: "< 3%".into(),
                    pass: rel_err(c3_59d, 2.54) < 0.03,
                });
                let c6_sr60 = sr.pair_c6_1s0(60)?;
                items.push(CheckItem {
                    method: vec![
                        Method::TwoElectronMqdt,
                        Method::CoulombRadial,
                        Method::PerturbativePair,
                    ],
                    command: "pair".into(),
                    name: "88Sr 60 ¹S₀ attractive C₆".into(),
                    measured: format!("{c6_sr60:+.2} GHz·μm⁶"),
                    reference: "attractive C₆ < 0 (Vaillant 2012)".into(),
                    tolerance: "-110..-70".into(),
                    pass: c6_sr60 < -70.0 && c6_sr60 > -110.0,
                });

                // Milestone M1 benchmarks: E2, finite-waist tweezers, Forster tuning, external B, Rb+Cs, C5/C8
                let (h_e2_rad, _) = exact_hydrogen_e2_fedvr(1, 0, 0.5, 3, 2, 2.5);
                let h_e2_exact = 81.0 * 30.0_f64.sqrt() / 256.0;
                items.push(CheckItem {
                    method: vec![Method::FeDvr, Method::HydrogenAnalytic],
                    command: "transition".into(),
                    name: "1H 1S-3D exact E2 ⟨r²⟩".into(),
                    measured: format!("{:.2e}", rel_err(h_e2_rad.abs(), h_e2_exact)),
                    reference: "81√30/256 (exact)".into(),
                    tolerance: "< 1e-6".into(),
                    pass: rel_err(h_e2_rad.abs(), h_e2_exact) < 1.0e-6,
                });
                let q_rb_5s4d = rb.reduced_e2(5, 0, 0.5, 4, 2, 2.5).abs();
                items.push(CheckItem {
                    method: vec![Method::OneElectronModelPotential],
                    command: "transition".into(),
                    name: "87Rb 5S-4D₅/₂ |⟨‖Q‖⟩|".into(),
                    measured: format!("{q_rb_5s4d:.3} e a₀²"),
                    reference: "40.37 e a₀² (Safronova 2004)".into(),
                    tolerance: "< 1.5%".into(),
                    pass: rel_err(q_rb_5s4d, 40.37) < 0.015,
                });
                let tw_g = rb.ponderomotive_polarizability(
                    70,
                    0,
                    0.5,
                    0.5,
                    1064.0,
                    0.8,
                    TweezerBeam::Gaussian,
                    Some(5.0),
                );
                let tw_b = rb.ponderomotive_polarizability(
                    70,
                    0,
                    0.5,
                    0.5,
                    1064.0,
                    0.8,
                    TweezerBeam::Bottle,
                    Some(5.0),
                );
                let red_pct = 100.0
                    * (1.0 - tw_g.alpha_eff_center_au.abs() / tw_g.point_dipole_alpha_au.abs());
                items.push(CheckItem {
                    method: tw_g.methods.clone(),
                    command: "pol".into(),
                    name: "87Rb 70S w₀=0.8μm tweezer".into(),
                    measured: format!("-{red_pct:.1}% / {}", tw_b.trap_character),
                    reference: ">15% red / bottle attractive".into(),
                    tolerance: "Gauss<0, LG01>0".into(),
                    pass: red_pct > 15.0
                        && tw_g.trap_character == "repulsive"
                        && tw_b.trap_character == "attractive",
                });
                let f59 = scan_forster_resonances(
                    &rb,
                    (59, 2, 1.5, 1.5),
                    &rb,
                    (59, 2, 1.5, 1.5),
                    0.0,
                    100.0,
                    4,
                    0.2,
                    3,
                );
                let e_res_mv = f59.candidates.first().and_then(|c| c.e_res_mv_cm).unwrap_or(0.0);
                items.push(CheckItem {
                    method: f59
                        .candidates
                        .first()
                        .and_then(|c| c.field_methods.get("e_res_v_cm"))
                        .cloned()
                        .unwrap_or_default(),
                    command: "forster".into(),
                    name: "87Rb 59D₃/₂ Forster E_res".into(),
                    measured: format!("{e_res_mv:.2} mV/cm"),
                    reference: "32 ± 4 mV/cm (Ravets 2014)".into(),
                    tolerance: "± 4 mV/cm".into(),
                    pass: (e_res_mv - 32.0).abs() <= 4.0,
                });
                let p70_b = compute_pair_interaction_ext(&PairConfig {
                    atom1: &rb,
                    state1: (70, 0, 0.5, 0.5),
                    atom2: &rb,
                    state2: (70, 0, 0.5, 0.5),
                    theta_deg: 0.0,
                    e_field_v_cm: 0.0,
                    b_field_gauss: 10.0,
                    multipole_order: 3,
                    r_min_um: 10.0,
                    r_max_um: 50.0,
                    steps: 3,
                    omega_mhz: 2.0,
                    dn_cut: 5,
                });
                let zm10 = compute_zeeman_map(&rb, 70, 0, 0.5, 0.5, 0.0, 10.0, 2, 1)
                    .points
                    .last()
                    .map(|p| p.total_shift_mhz)
                    .unwrap_or(0.0);
                items.push(CheckItem {
                    method: p70_b.methods.clone(),
                    command: "pair".into(),
                    name: "87Rb 70S B=10G asymptote".into(),
                    measured: format!("{:+.3} MHz", p70_b.asymptotic_field_shift_mhz),
                    reference: format!("{:+.3} MHz (2× single Zeeman)", 2.0 * zm10),
                    tolerance: "< 0.05%".into(),
                    pass: rel_err(p70_b.asymptotic_field_shift_mhz, 2.0 * zm10) < 5.0e-4,
                });
                let p_rbcs_77 = compute_pair_interaction_ext(&PairConfig {
                    atom1: &rb,
                    state1: (77, 0, 0.5, 0.5),
                    atom2: &cs,
                    state2: (81, 0, 0.5, 0.5),
                    theta_deg: 0.0,
                    e_field_v_cm: 0.0,
                    b_field_gauss: 0.0,
                    multipole_order: 3,
                    r_min_um: 15.0,
                    r_max_um: 30.0,
                    steps: 3,
                    omega_mhz: 2.0,
                    dn_cut: 5,
                });
                items.push(CheckItem {
                    method: p_rbcs_77.field_methods["c6_ghz_um6"].clone(),
                    command: "pair".into(),
                    name: "87Rb 77S + 133Cs 81S C₆".into(),
                    measured: format!("{:+.0} GHz·μm⁶", p_rbcs_77.c6_ghz_um6),
                    reference: "+105900 GHz·μm⁶ (Beterov 2015)".into(),
                    tolerance: "< 3%".into(),
                    pass: rel_err(p_rbcs_77.c6_ghz_um6, 105_900.0) < 0.03,
                });
                let rb_18gh_mhz = (rb.level(18, 4, 3.5).binding_energy_ghz
                    - rb.level(18, 5, 4.5).binding_energy_ghz)
                    * 1.0e3;
                items.push(CheckItem {
                    method: vec![Method::OneElectronModelPotential],
                    command: "level".into(),
                    name: "87Rb 18G₇/₂–18H₉/₂".into(),
                    measured: format!("{rb_18gh_mhz:.2} MHz"),
                    reference: "2870.4 MHz (Berl 2020)".into(),
                    tolerance: "± 3.0 MHz".into(),
                    pass: (rb_18gh_mhz - 2870.4).abs() < 3.0,
                });
                let p53_m5 = compute_pair_interaction_ext(&PairConfig {
                    atom1: &rb,
                    state1: (53, 2, 1.5, 1.5),
                    atom2: &rb,
                    state2: (53, 2, 1.5, 1.5),
                    theta_deg: 0.0,
                    e_field_v_cm: 0.0,
                    b_field_gauss: 0.0,
                    multipole_order: 5,
                    r_min_um: 4.0,
                    r_max_um: 8.0,
                    steps: 3,
                    omega_mhz: 2.0,
                    dn_cut: 5,
                });
                let v4_m5 = p53_m5.curve.first().map(|p| p.energy_shift_mhz).unwrap_or(0.0);
                items.push(CheckItem {
                    method: p53_m5.methods.clone(),
                    command: "pair".into(),
                    name: "87Rb 53D₃/₂ order-5 V(4μm)".into(),
                    measured: format!("{v4_m5:+.3} MHz (C₅={:+.3})", p53_m5.c5_ghz_um5),
                    reference: "-3.476 MHz (PairInteraction v2)".into(),
                    tolerance: "< 5%".into(),
                    pass: p53_m5.c5_ghz_um5 > 0.15
                        && p53_m5.c8_ghz_um8 < -0.2
                        && rel_err(v4_m5, -3.476) < 0.05,
                });

                // Milestone M2 benchmarks: divalent parity (#5) and 171Yb / 87Sr FJ hyperfine MQDT (#6)
                let lf_sr61 = sr.compute_lifetime(61, 0, 1, 1.0, 300.0)?;
                items.push(CheckItem {
                    method: lf_sr61.rate_methods(true, true, false),
                    command: "lifetime".into(),
                    name: "88Sr 61 ³S₁ τ (300 K)".into(),
                    measured: format!("{:.2} μs", lf_sr61.tau_total_us),
                    reference: "96.5 μs (Madjarov 2020)".into(),
                    tolerance: "< 8%".into(),
                    pass: rel_err(lf_sr61.tau_total_us, 96.5) < 0.08,
                });
                let zm_sr16 = sr.compute_zeeman_map(16, 2, 0, 2.0, 2.0, 0.0, 50.0, 3, 1)?;
                items.push(CheckItem {
                    method: zm_sr16.field_methods["lande_gj"].clone(),
                    command: "zeeman".into(),
                    name: "88Sr 16 ¹D₂ perturbed g_J".into(),
                    measured: format!("{:.4}", zm_sr16.lande_gj),
                    reference: "1.05 ± 0.05 (4d6s crossing)".into(),
                    tolerance: "± 0.05".into(),
                    pass: (zm_sr16.lande_gj - 1.05).abs() <= 0.05,
                });
                let lv_sr61 = sr.level(61, 0, 1, 1.0)?;
                let lv_sr60p2 = sr.level(60, 1, 1, 2.0)?;
                let d_sr_m0 = sr.reduced_e1(&lv_sr61, &lv_sr60p2).abs() * (2.0_f64 / 15.0).sqrt();
                let p_sr61 = sr.compute_pair_interaction(
                    (61, 0, 1, 1.0, 1.0),
                    0.0,
                    0.0,
                    4.0,
                    10.0,
                    3,
                    2.0,
                    5,
                )?;
                let far61 = p_sr61.curve.last().unwrap();
                items.push(CheckItem {
                    method: p_sr61.methods.clone(),
                    command: "pair".into(),
                    name: "88Sr 61 ³S₁ dipole & C₆".into(),
                    measured: format!("{d_sr_m0:.1} e a₀ / {:+.1}", p_sr61.c6_ghz_um6),
                    reference: "1677.7 e a₀ (PairInt) / >0".into(),
                    tolerance: "< 2% dipole".into(),
                    pass: rel_err(d_sr_m0, 1677.72) < 0.02
                        && p_sr61.c6_ghz_um6 > 200.0
                        && rel_err(far61.energy_shift_mhz, far61.perturbative_c6_mhz) < 0.02,
                });
                let lv_yb30 = yb.level(30, 2, 0, 2.0)?;
                items.push(CheckItem {
                    method: lv_yb30.methods,
                    command: "zeeman".into(),
                    name: "174Yb 30 ¹D₂ perturbed g_J".into(),
                    measured: format!("{:.4}", lv_yb30.lande_gj),
                    reference: "1.0230 (Peper/PairInt MQDT)".into(),
                    tolerance: "± 0.015".into(),
                    pass: (lv_yb30.lande_gj - 1.023).abs() < 0.015,
                });
                let (_, _, u_fj) = u_ls_to_fj_matrix(2, 4.5, 4.5);
                let mut u_err = 0.0_f64;
                for i in 0..u_fj.ncols() {
                    for j in 0..u_fj.ncols() {
                        let dot: f64 = (0..u_fj.nrows()).map(|k| u_fj[(k, i)] * u_fj[(k, j)]).sum();
                        let target = if i == j { 1.0 } else { 0.0 };
                        u_err = u_err.max((dot - target).abs());
                    }
                }
                items.push(CheckItem {
                    method: vec![Method::AngularAlgebra],
                    command: "hyperfine".into(),
                    name: "LS→jj→FJ UᵀU = I".into(),
                    measured: format!("{u_err:.2e}"),
                    reference: "exact unitarity".into(),
                    tolerance: "< 1e-13".into(),
                    pass: u_err < 1.0e-13,
                });
                let yb171 = HyperfineMqdtAtom::new(load_atom("171Yb")?)?;
                let lv_yb54 = yb171.find_level(0, 0.5, Some(54.284), 54)?;
                let p_yb54 = yb171
                    .compute_pair_interaction(&lv_yb54, -0.5, 90.0, 4.88, 3.5, 10.0, 3, 2.0, 4)?;
                items.push(CheckItem {
                    method: p_yb54.field_methods["c6_ghz_um6"].clone(),
                    command: "pair".into(),
                    name: "171Yb 54.28 F=1/2 C₆ (90°)".into(),
                    measured: format!("{:+.2} GHz·μm⁶", p_yb54.c6_ghz_um6),
                    reference: "+34 GHz·μm⁶ (Peper Fig.6 MQDT)".into(),
                    tolerance: "± 4.5".into(),
                    pass: (p_yb54.c6_ghz_um6 - 34.0).abs() <= 4.5,
                });
                let lv_yb54_32 = yb171.find_level(0, 1.5, Some(54.561), 54)?;
                let f_yb54 = yb171.scan_forster_resonances(&lv_yb54_32, 1.5, 90.0, 50.0, 2, 3)?;
                let d_yb54 = f_yb54
                    .candidates
                    .first()
                    .map(|c| c.defect_zero_field_mhz.abs())
                    .unwrap_or(999.0);
                items.push(CheckItem {
                    method: lv_yb54_32.methods,
                    command: "forster".into(),
                    name: "171Yb 54.56 F=3/2 Forster".into(),
                    measured: format!("{d_yb54:.2} MHz"),
                    reference: "~3 MHz (Peper Fig.7 MQDT)".into(),
                    tolerance: "± 3.0 MHz".into(),
                    pass: (d_yb54 - 3.0).abs() <= 3.0,
                });
                let sr87 = HyperfineMqdtAtom::new(load_atom("87Sr")?)?;
                let sr87_s50 = sr87.series_nu(0, 4.5, 45.5, 47.2)?;
                let sr87_s50_11 = sr87.series_nu(0, 5.5, 45.5, 47.2)?;
                let split_50_ghz = if let (Some(lv9), Some(lv11)) =
                    (sr87_s50.iter().find(|lv| lv.triplet_fraction > 0.5), sr87_s50_11.first())
                {
                    (lv9.energy_cm - lv11.energy_cm) * CM_TO_GHZ
                } else {
                    0.0
                };
                items.push(CheckItem {
                    method: vec![Method::HyperfineMqdt],
                    command: "series".into(),
                    name: "87Sr 5s50s F=9/2-11/2 split".into(),
                    measured: format!("{split_50_ghz:+.3} GHz"),
                    reference: "+1.88 ± 0.09 GHz (Ding 2018)".into(),
                    tolerance: "± 0.09 GHz".into(),
                    pass: (split_50_ghz - 1.88).abs() <= 0.09,
                });

                // Milestone M3 benchmarks: 1H exact, Z_net=2 He+ Seaton, 40Ca+, 88Sr+, and --ab-initio-z (#1)
                let h1 = AlkaliAtom::new_with_cache(load_atom("1H")?, None)?;
                let pol_h = h1.polarizability(1, 0, 0.5, None, 0.0);
                let err_h = (pol_h.alpha_scalar_au - 4.5).abs();
                items.push(CheckItem {
                    method: pol_h.methods,
                    command: "pol".into(),
                    name: "1H 1S₁/₂ static α₀".into(),
                    measured: format!("{:.10} a₀³", pol_h.alpha_scalar_au),
                    reference: "4.5000000000 a₀³ (exact)".into(),
                    tolerance: "< 1e-8".into(),
                    pass: err_h < 1.0e-8,
                });
                let r0_he = 20.0;
                let edges_he = FeDvr::graded_edges(r0_he, 12, 12, 0.002, 5.0, 1.3);
                let grid_he = FeDvr::new(edges_he, 8, false);
                let ng_he = grid_he.n();
                let mut h_he = grid_he.t_kin.clone();
                for i in 0..ng_he {
                    h_he[(i, i)] += -2.0 / grid_he.r[i];
                }
                let (eig_vals_he, eig_vecs_he) = FeDvr::checked_symmetric_eigen(&h_he);
                let w_end_he = grid_he.w[ng_he - 1].sqrt();
                let surf_he: Vec<f64> =
                    (0..ng_he).map(|k| eig_vecs_he[(ng_he - 1, k)] / w_end_he).collect();
                let seaton_he = SeatonInterpolator::new_znet(r0_he, 1, 2.0);
                let e100_he = seaton_he.verify_exact_hydrogenic_ion(100, 0, 2.0, |e| {
                    let mut rm = 0.0;
                    for (k, &sk) in surf_he.iter().enumerate() {
                        rm += 0.5 * sk * sk / (eig_vals_he[k] - e);
                    }
                    rm
                });
                let err_he = rel_err(e100_he, -2.0 / (100.0 * 100.0));
                items.push(CheckItem {
                    method: vec![Method::FeDvr, Method::SeatonRMatrix, Method::HydrogenAnalytic],
                    command: "seaton".into(),
                    name: "He⁺ (Z_net=2) exact n=100".into(),
                    measured: format!("{err_he:.2e}"),
                    reference: "exact -2/(100²) Ha".into(),
                    tolerance: "< 1e-9".into(),
                    pass: err_he < 1.0e-9,
                });
                let ca_p = AlkaliAtom::new_with_cache(load_atom("40Ca+")?, cache.as_deref())?;
                let pol_ca = ca_p.polarizability(4, 0, 0.5, None, 0.0);
                items.push(CheckItem {
                    method: pol_ca.methods,
                    command: "pol".into(),
                    name: "40Ca⁺ 4S₁/₂ static α₀".into(),
                    measured: format!("{:.2} a₀³", pol_ca.alpha_scalar_au),
                    reference: "76.1 ± 0.5 a₀³ (Safronova)".into(),
                    tolerance: "< 1%".into(),
                    pass: rel_err(pol_ca.alpha_scalar_au, 76.1) < 0.01,
                });
                let sr_p = AlkaliAtom::new_with_cache(load_atom("88Sr+")?, cache.as_deref())?;
                let pol_sr = sr_p.polarizability(5, 0, 0.5, None, 0.0);
                items.push(CheckItem {
                    method: pol_sr.methods,
                    command: "pol".into(),
                    name: "88Sr⁺ 5S₁/₂ static α₀".into(),
                    measured: format!(
                        "{:.2} a₀³ (core {:.2})",
                        pol_sr.alpha_scalar_au, sr_p.core.alpha_d_rpa_0
                    ),
                    reference: "91.3 ± 0.9 a₀³ (Safronova)".into(),
                    tolerance: "< 1%".into(),
                    pass: rel_err(pol_sr.alpha_scalar_au, 91.3) < 0.01
                        && (sr_p.core.alpha_d_rpa_0 - 5.81).abs() < 0.35,
                });
                let z37 = AlkaliAtom::new_with_cache(
                    fugu::AtomData::ab_initio(37, 86.909180531, 0)?,
                    cache.as_deref(),
                )?;
                let lv_z37 = z37.level(15, 4, 4.5);
                let lv_rb_g = rb.level(15, 4, 4.5);
                let err_z37 = rel_err(lv_z37.binding_energy_cm, lv_rb_g.binding_energy_cm);
                items.push(CheckItem {
                    method: Method::combine(&lv_z37.methods, &lv_rb_g.methods),
                    command: "level".into(),
                    name: "--ab-initio-z 37 15G₉/₂".into(),
                    measured: format!("{err_z37:.2e}"),
                    reference: "87Rb 15G₉/₂ zero-shot".into(),
                    tolerance: "< 1e-6".into(),
                    pass: err_z37 < 1.0e-6,
                });

                // Milestone M4 benchmarks: pole-safe MQDT fitter (#8) and two-electron CI+MBPT+RPA (#7)
                let sr_fit_in = build_builtin_mqdt_fit_input(&sr.data, "1D2,3D2")?;
                let sr_fit = fit_mqdt_pole_safe(&sr_fit_in);
                let mut sr_fit_errs: Vec<f64> = sr_fit_in
                    .query_levels
                    .iter()
                    .filter_map(|q| {
                        let ep = sr_fit.query_energies_cm.get(&q.id)?;
                        let lv = sr.level(q.n, 2, q.s, 2.0).ok()?;
                        Some(
                            (ep - lv.energy_cm).abs()
                                / (sr.data.ip_cm.value - lv.energy_cm).max(1.0),
                        )
                    })
                    .collect();
                sr_fit_errs.sort_by(|a, b| a.total_cmp(b));
                let sr_fit_p95 = if sr_fit_errs.is_empty() {
                    1.0
                } else {
                    sr_fit_errs[(0.95 * (sr_fit_errs.len() - 1) as f64).round() as usize]
                };
                items.push(CheckItem {
                    method: vec![Method::TwoElectronMqdt, Method::MqdtFit],
                    command: "fit-mqdt".into(),
                    name: "88Sr ¹D₂,³D₂ pole-safe fit".into(),
                    measured: format!(
                        "{}p/{}s p95={sr_fit_p95:.2e}",
                        sr_fit.stray_poles_detected, sr_fit.branch_swaps_detected
                    ),
                    reference: "0 stray, 0 swaps (Vaillant 2024)".into(),
                    tolerance: "0p/0s, <1.5e-3".into(),
                    pass: sr_fit.status == "ok"
                        && sr_fit.stray_poles_detected == 0
                        && sr_fit.branch_swaps_detected == 0
                        && sr_fit_p95 < 1.5e-3,
                });

                let yb_fit_in = build_builtin_mqdt_fit_input(&yb.data, "1D2,3D2")?;
                let yb_fit = fit_mqdt_pole_safe(&yb_fit_in);
                let mut yb_fit_errs: Vec<f64> = yb_fit_in
                    .query_levels
                    .iter()
                    .filter_map(|q| {
                        let ep = yb_fit.query_energies_cm.get(&q.id)?;
                        let lv = yb.level(q.n, 2, q.s, 2.0).ok()?;
                        Some(
                            (ep - lv.energy_cm).abs()
                                / (yb.data.ip_cm.value - lv.energy_cm).max(1.0),
                        )
                    })
                    .collect();
                yb_fit_errs.sort_by(|a, b| a.total_cmp(b));
                let yb_fit_p95 = if yb_fit_errs.is_empty() {
                    1.0
                } else {
                    yb_fit_errs[(0.95 * (yb_fit_errs.len() - 1) as f64).round() as usize]
                };
                items.push(CheckItem {
                    method: vec![Method::TwoElectronMqdt, Method::MqdtFit],
                    command: "fit-mqdt".into(),
                    name: "174Yb ¹D₂,³D₂ pole-safe fit".into(),
                    measured: format!(
                        "{}p/{}s p95={yb_fit_p95:.2e}",
                        yb_fit.stray_poles_detected, yb_fit.branch_swaps_detected
                    ),
                    reference: "0 stray, 0 swaps (Peper 2025)".into(),
                    tolerance: "0p/0s, <2e-5".into(),
                    pass: yb_fit.status == "ok"
                        && yb_fit.stray_poles_detected == 0
                        && yb_fit.branch_swaps_detected == 0
                        && yb_fit_p95 < 2.0e-5,
                });

                let mut rank_bad_in = sr_fit_in;
                rank_bad_in.train_levels.truncate(4);
                let rank_bad = fit_mqdt_pole_safe(&rank_bad_in);
                items.push(CheckItem {
                    method: vec![Method::MqdtFit],
                    command: "fit-mqdt".into(),
                    name: "Rank-deficient SVD refusal".into(),
                    measured: format!("{} (r={:.1})", rank_bad.status, rank_bad.effective_rank),
                    reference: "refused_ill_conditioned".into(),
                    tolerance: "exact status".into(),
                    pass: rank_bad.status == "refused_ill_conditioned"
                        && rank_bad.condition_number.is_finite()
                        && rank_bad.effective_rank.is_finite(),
                });

                let he_ci = solve_divalent_ci_rpa_cached(2.0, false, None, cache.as_deref())?;
                let he_e_err = rel_err(he_ci.ground_energy_ha, -2.903724377);
                let he_a_err = rel_err(he_ci.alpha0_1s0_au, 1.383192);
                items.push(CheckItem {
                    method: vec![Method::CiRpa],
                    command: "pol".into(),
                    name: "4He exact 2e CI E₀ & α₀".into(),
                    measured: format!(
                        "{:.4} Ha / {:.4}",
                        he_ci.ground_energy_ha, he_ci.alpha0_1s0_au
                    ),
                    reference: "-2.90372 Ha / 1.38319 a₀³".into(),
                    tolerance: "<1e-4 / <1e-3".into(),
                    pass: he_e_err < 1.5e-4 && he_a_err < 1.0e-3,
                });

                let mg24_data = load_atom("24Mg")?;
                let mg_ci = solve_divalent_ci_rpa_cached(
                    12.0,
                    true,
                    mg24_data.mqdt.as_ref().map(|m| &m.low_n_levels_cm),
                    cache.as_deref(),
                )?;
                let mg_zs = mg_ci.magic_wavelength_zero_shot_nm.unwrap_or(0.0);
                let mg_cal = mg_ci.magic_wavelength_calibrated_nm.unwrap_or(0.0);
                items.push(CheckItem {
                    method: vec![Method::StoredCatalog, Method::CiRpa],
                    command: "tuneout".into(),
                    name: "24Mg ab initio CI+RPA magic".into(),
                    measured: format!("{mg_zs:.2} / {mg_cal:.2} nm"),
                    reference: "468.46 ± 0.21 nm (Kulosa 2015)".into(),
                    tolerance: "<0.5% zs / 0.3nm".into(),
                    pass: rel_err(mg_zs, 468.46) < 0.005
                        && (mg_cal - 468.46).abs() < 0.30
                        && rel_err(mg_ci.alpha0_1s0_au, 71.22) < 0.015,
                });

                let sr_ci = solve_divalent_ci_rpa_cached(
                    38.0,
                    true,
                    sr.data.mqdt.as_ref().map(|m| &m.low_n_levels_cm),
                    cache.as_deref(),
                )?;
                let sr_zs = sr_ci.magic_wavelength_zero_shot_nm.unwrap_or(0.0);
                let sr_cal = sr_ci.magic_wavelength_calibrated_nm.unwrap_or(0.0);
                items.push(CheckItem {
                    method: vec![Method::StoredCatalog, Method::CiRpa],
                    command: "tuneout".into(),
                    name: "88Sr ab initio CI+RPA magic".into(),
                    measured: format!("{sr_zs:.2} / {sr_cal:.2} nm"),
                    reference: "813.428 nm (Ye 2008 / Saf 2013)".into(),
                    tolerance: "<0.5% zs / 2nm".into(),
                    pass: rel_err(sr_zs, 813.428) < 0.005
                        && (sr_cal - 813.428).abs() < 2.0
                        && rel_err(sr_ci.alpha0_1s0_au, 197.2) < 0.02,
                });

                // Pure ab initio four-component DCB + QED + CBS-EA-CCSD(T) + 4c RPA checks on 7Li
                // (shared reference values and tolerances with crates/fugu/tests/dcb_ccsdpt_and_bloch.rs).
                let mut dcb_li_cfg = DcbConfig::standard(3, Some(7), 1);
                dcb_li_cfg.r_max = 45.0;
                dcb_li_cfg.n_spans = 32;
                dcb_li_cfg.order_k = 8;
                dcb_li_cfg.n_gauss = 9;
                dcb_li_cfg.l_max = 6;
                let df_li = DiracFockAtom::solve(dcb_li_cfg);
                let dcb_li =
                    try_run_tier1_monovalent_ccsdpt(&df_li, &Tier1CcsdptConfig::default())?;
                let li_i_s = -dcb_li.s_state.e_final_au * HA_TO_CM;
                let li_d1 = dcb_li.d1.d_ccsdpt_au.abs();
                let li_d2 = dcb_li.d2.d_ccsdpt_au.abs();
                let li_a0 = dcb_li.alpha0_ccsdpt_au;
                items.push(CheckItem {
                    method: vec![Method::CcsdPerturbativeTriples],
                    command: "dcb".into(),
                    name: "7Li 4c DCB+CCSD(T) I(2S₁/₂)".into(),
                    measured: format!("{li_i_s:.2} cm⁻¹"),
                    reference: "43487.2 cm⁻¹ (NIST expt)".into(),
                    tolerance: "< 0.2%".into(),
                    pass: dcb_li.ccsd_converged && rel_err(li_i_s, 43487.2) < 0.002,
                });
                items.push(CheckItem {
                    method: vec![Method::CcsdPerturbativeTriples],
                    command: "dcb".into(),
                    name: "7Li 4c DCB+CCSD(T) |D₁|".into(),
                    measured: format!("{li_d1:.4} e a₀"),
                    reference: "3.317 e a₀ (McAlexander expt)".into(),
                    tolerance: "< 0.2%".into(),
                    pass: dcb_li.ccsd_converged && rel_err(li_d1, 3.317) < 0.002,
                });
                items.push(CheckItem {
                    method: vec![Method::CcsdPerturbativeTriples],
                    command: "dcb".into(),
                    name: "7Li 4c DCB+CCSD(T) |D₂|".into(),
                    measured: format!("{li_d2:.4} e a₀"),
                    reference: "4.691 e a₀ (McAlexander expt)".into(),
                    tolerance: "< 0.2%".into(),
                    pass: dcb_li.ccsd_converged && rel_err(li_d2, 4.691) < 0.002,
                });
                items.push(CheckItem {
                    method: vec![Method::CcsdPerturbativeTriples],
                    command: "dcb".into(),
                    name: "7Li 4c DCB+CCSD(T)+RPA α₀".into(),
                    measured: format!("{li_a0:.2} a₀³"),
                    reference: "164.2 a₀³ (Miffre 2006 expt)".into(),
                    tolerance: "< 0.5%".into(),
                    pass: dcb_li.ccsd_converged && rel_err(li_a0, 164.2) < 0.005,
                });
            }

            #[derive(Serialize)]
            struct VerifiedCheckRow {
                method: Vec<Method>,
                command: String,
                name: String,
                measured: String,
                reference: String,
                tolerance: String,
                ref_class: fugu::ReferenceClass,
                pass: bool,
            }
            let classify_verify_reference =
                |cmd: &str, name: &str, reference: &str| -> fugu::ReferenceClass {
                    let r = reference.to_ascii_lowercase();
                    let n = name.to_ascii_lowercase();
                    if r.contains("exact")
                        || r.contains("unitarity")
                        || r.contains("refused")
                        || r.contains("invariance")
                        || r.contains("parity")
                        || r.contains("analytical")
                        || r.contains("2× single")
                        || r.contains("zero-shot")
                        || n.contains("exact")
                        || n.contains("unitarity")
                        || cmd == "seaton"
                    {
                        fugu::ReferenceClass::ExactIdentity
                    } else if r.contains("arc")
                        || r.contains(" th ")
                        || r.contains(" th(")
                        || r.contains("pairint")
                        || r.contains("safronova")
                        || r.contains("peper")
                        || r.contains("kuroda")
                        || r.contains("mqdt")
                        || r.contains("patenotte")
                        || r.contains("theory")
                        || r.contains("vaillant")
                        || r.contains("johnson")
                        || r.contains("drake")
                        || r.contains("mitroy")
                        || r.contains("beterov")
                        || r.contains("sibalic")
                        || r.contains("beloy")
                        || r.contains("derevianko")
                        || r.contains("porsev")
                        || r.contains("lehec")
                        || r.contains("ci")
                        || r.contains("rpa")
                        || r.contains("match")
                        || r.contains("bottle")
                        || n.contains("4he")
                        || n.contains("fit")
                    {
                        fugu::ReferenceClass::Theoretical
                    } else {
                        fugu::ReferenceClass::Experimental
                    }
                };
            let rows: Vec<VerifiedCheckRow> = items
                .into_iter()
                .map(|it| {
                    let ref_class = classify_verify_reference(&it.command, &it.name, &it.reference);
                    VerifiedCheckRow {
                        method: it.method,
                        command: it.command,
                        name: it.name,
                        measured: it.measured,
                        reference: it.reference,
                        tolerance: it.tolerance,
                        ref_class,
                        pass: it.pass,
                    }
                })
                .collect();

            if cli.json {
                println!("{}", serde_json::to_string_pretty(&rows)?);
            } else {
                let n_pass = rows.iter().filter(|i| i.pass).count();
                println!(
                    "Built-in physics verification ({}/{}, {})",
                    n_pass,
                    rows.len(),
                    if *all {
                        "full user-case suite"
                    } else {
                        "core suite; pass --all for full suite"
                    }
                );
                println!("────────────────────────────────────────────────────────────────────────────────────────────────────────");
                println!(
                    "  {:<10} {:<29} {:<20} {:<32} {:<14} {:<6}",
                    "command", "check", "measured", "reference", "ref_class", "status"
                );
                for it in &rows {
                    let cls_lbl = match it.ref_class {
                        fugu::ReferenceClass::Experimental => "experimental",
                        fugu::ReferenceClass::Theoretical => "theoretical",
                        fugu::ReferenceClass::ExactIdentity => "exact_identity",
                    };
                    println!(
                        "  {:<10} {:<29} {:<20} {:<32} {:<14} {:<6}",
                        it.command,
                        it.name,
                        it.measured,
                        it.reference,
                        cls_lbl,
                        if it.pass { "PASS" } else { "FAIL" }
                    );
                }
                let mut exp_p = 0usize;
                let mut exp_n = 0usize;
                let mut th_p = 0usize;
                let mut th_n = 0usize;
                let mut id_p = 0usize;
                let mut id_n = 0usize;
                for it in &rows {
                    match it.ref_class {
                        fugu::ReferenceClass::Experimental => {
                            exp_n += 1;
                            if it.pass {
                                exp_p += 1;
                            }
                        }
                        fugu::ReferenceClass::Theoretical => {
                            th_n += 1;
                            if it.pass {
                                th_p += 1;
                            }
                        }
                        fugu::ReferenceClass::ExactIdentity => {
                            id_n += 1;
                            if it.pass {
                                id_p += 1;
                            }
                        }
                    }
                }
                println!(
                    "Stratified pass rates: experimental {exp_p}/{exp_n}, theoretical {th_p}/{th_n}, exact_identity {id_p}/{id_n}"
                );
            }
            if rows.iter().any(|it| !it.pass) {
                std::process::exit(1);
            }
        }
        Commands::Dcb {
            z,
            mass_number,
            ion_charge,
            no_breit,
            gaunt_only,
            no_qed,
            qed_model,
            df_only,
            l_max,
            n_spans,
            n_virt,
            r_max,
            core_min_ha,
            divalent_clock,
            divalent_e1,
            atom,
            n_orb,
            rpa_at_transition,
            frozen_core,
            ccsdpt,
            c6,
            bloch_qdt,
            direct_cc,
            ccsdt,
            l_cc,
            bloch_mqdt,
        } => {
            ensure!(*z >= 1, "--z must be >= 1, got {z}");
            if *divalent_e1 {
                let mass = mass_number.ok_or_else(|| anyhow::anyhow!("--mass-number required"))?;
                let levels = if let Some(species) = atom {
                    let data = load_species(&cli, Some(species))?;
                    ensure!(
                        data.species == *species
                            && data.atomic_number() == *z
                            && data.mass_amu.value.round() == f64::from(mass),
                        "catalog {species} does not match Z={z}, A={mass}"
                    );
                    Some(
                        data.mqdt
                            .ok_or_else(|| anyhow::anyhow!("no MQDT catalog for {species}"))?
                            .low_n_levels_cm,
                    )
                } else {
                    None
                };
                let default = fugu::LowNE1Config::default();
                let cfg = fugu::LowNE1Config {
                    r_max: *r_max,
                    n_spans: *n_spans,
                    l_max: *l_max,
                    n_orb_per_kappa: n_orb.unwrap_or(default.n_orb_per_kappa),
                    rpa_at_transition: *rpa_at_transition,
                    ..default
                };
                let table = fugu::solve_low_n_e1(*z, mass, levels.as_ref(), &cfg)
                    .map_err(anyhow::Error::msg)?;
                #[derive(Serialize)]
                struct Output<'a> {
                    #[serde(flatten)]
                    table: &'a fugu::LowNE1Table,
                    #[serde(skip_serializing_if = "Option::is_none")]
                    rates: Option<Vec<fugu::dcb::divalent_e1::CatalogE1Rate<'a>>>,
                }
                let out =
                    Output { table: &table, rates: levels.as_ref().map(|_| table.catalog_rates()) };
                println!(
                    "{}",
                    serde_json::to_string_pretty(&with_methods(&out, &[Method::DcbCi])?)?
                );
                return Ok(());
            }
            if *bloch_qdt {
                let z_net = ion_charge
                    .checked_add(1)
                    .ok_or_else(|| anyhow::anyhow!("--ion-charge value overflowed"))?;
                validate_closed_core(*z, z_net).map_err(|e| anyhow::anyhow!(e))?;
                let kappas = [-1i32, 1, -2, 2, -3, 3, -4, 4, -5];
                let t0 = std::time::Instant::now();
                let tab = if *direct_cc {
                    let mut cfg = DirectBlochCcConfig::default();
                    if let Some(lc) = *l_cc {
                        cfg.l_cc = lc.max(3);
                        cfg.l_full = cfg.l_full.max(cfg.l_cc);
                    }
                    cfg.use_ccsdt1b = *ccsdt;
                    compute_ab_initio_ritz_table_direct_bloch_cc(
                        *z,
                        *mass_number,
                        z_net,
                        &kappas,
                        cfg,
                    )
                } else {
                    let cbs = if *ccsdpt { Some(BlochQdtCbsConfig::default()) } else { None };
                    compute_ab_initio_ritz_table_bloch_qdt(*z, *mass_number, z_net, &kappas, cbs)
                };
                let dt = t0.elapsed().as_secs_f64();
                if cli.json {
                    #[derive(Serialize)]
                    struct BlochQdtJson<'a> {
                        method: Vec<Method>,
                        #[serde(flatten)]
                        table: &'a fugu::AbInitioRitzTable,
                        ccsdpt_calibrated: bool,
                        direct_cc: bool,
                        ccsdt1b: bool,
                        wall_time_s: f64,
                    }
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&BlochQdtJson {
                            method: bloch_methods(*ccsdpt || *direct_cc, *direct_cc && *ccsdt),
                            table: &tab,
                            ccsdpt_calibrated: *ccsdpt,
                            direct_cc: *direct_cc,
                            ccsdt1b: *ccsdt,
                            wall_time_s: dt,
                        })?
                    );
                } else {
                    let cal_tag = if *direct_cc {
                        if *ccsdt {
                            "4c DKB Direct Threshold Bloch EA-CCSDT-1b + 2b-Gaunt + SMS + PP-CBS"
                        } else {
                            "4c DKB Direct Threshold Bloch EA-CCSD(T) + 2b-Gaunt + SMS + PP-CBS"
                        }
                    } else if *ccsdpt {
                        "4c DKB Dirac-Bloch QDT + CBS-EA-CCSD(T)"
                    } else {
                        "4c DKB Dirac-Bloch QDT + Sigma^(inf)"
                    };
                    println!(
                        "{cal_tag}: Z={} (A={:?}, Z_net={})  [zero empirical data]",
                        tab.z, mass_number, tab.z_net
                    );
                    println!(
                        "  4c RPA core: alpha_d = {:.4} a0^3,  alpha_q = {:.3} a0^5",
                        tab.alpha_d_core_au, tab.alpha_q_core_au
                    );
                    if let Some(&(ns0, es0)) = tab.ground_energies_au.get("S1/2") {
                        println!("  ground {ns0}S1/2: I = {:.2} cm^-1", -es0 * HA_TO_CM);
                    }
                    println!("──────────────────────────────────────────────────────────────────────────────");
                    println!(
                        "  {:8} {:>10} {:>10} {:>10} {:>10} {:>14}",
                        "Series", "delta_0", "delta_2", "delta_4", "delta(70)", "Eb(70) [cm^-1]"
                    );
                    for lbl in
                        ["S1/2", "P1/2", "P3/2", "D3/2", "D5/2", "F5/2", "F7/2", "G7/2", "G9/2"]
                    {
                        if let Some(ser) = tab.series.get(lbl) {
                            let d70 = ser.delta_at_n(70);
                            let eb70 = -ser.energy_au(70, tab.z_net as f64) * HA_TO_CM;
                            println!(
                                "  {:8} {:>10.5} {:>10.4} {:>10.3} {:>10.5} {:>14.4}",
                                lbl, ser.ritz[0], ser.ritz[1], ser.ritz[2], d70, eb70
                            );
                        }
                    }
                    println!("──────────────────────────────────────────────────────────────────────────────");
                    println!("  wall time: {:.2} s", dt);
                }
                return Ok(());
            }
            if *bloch_mqdt {
                validate_closed_core(*z, 2).map_err(|e| anyhow::anyhow!(e))?;
                let r0 = if *z <= 2 {
                    18.0
                } else if *z <= 4 {
                    20.0
                } else {
                    24.0
                };
                let ci_cfg = if *z <= 2 {
                    DivalentCiConfig {
                        l_ci: 3,
                        n_orb_per_kappa: 12,
                        n_orb_high_l: 6,
                        include_sigma1: false,
                        include_sigma2: false,
                        include_l_extrap_sigma1: false,
                        ..DivalentCiConfig::default()
                    }
                } else {
                    DivalentCiConfig::default()
                };
                let targets = DivalentBlochMqdtWorkspace::default_target_kappas(*z);
                let cbs = if *ccsdpt { Some(BlochQdtCbsConfig::default()) } else { None };
                let t0 = std::time::Instant::now();
                let ws = DivalentBlochMqdtWorkspace::build_with_cbs_targets(
                    *z,
                    *mass_number,
                    r0,
                    ci_cfg,
                    targets,
                    cbs,
                );
                let secs = ws.build_standard_sectors(targets);
                let dt = t0.elapsed().as_secs_f64();

                let e40 = -0.5 / (40.0 * 40.0);
                #[derive(Serialize)]
                struct MqdtSectorJson {
                    sector: String,
                    n_open: usize,
                    n_closed: usize,
                    eigen_mus_nu40: Vec<f64>,
                    k_asymmetry_nu40: f64,
                    sample_levels: Vec<fugu::AbInitioDivalentLevel>,
                }
                #[derive(Serialize)]
                struct BlochMqdtJson {
                    z: u32,
                    mass_number: Option<u32>,
                    r0_a0: f64,
                    ccsdpt_targets: bool,
                    alpha_d_core_au: f64,
                    alpha_d_ion_au: f64,
                    sectors: Vec<MqdtSectorJson>,
                    wall_time_s: f64,
                }
                let mut sec_rows = Vec::new();
                for &lbl in &["0+", "1+", "0-", "1-", "2-", "2+", "3+", "3-"] {
                    if let Some(sec) = secs.get(lbl) {
                        let ev = sec.eval_open_mqdt(sec.threshold0_au + e40);
                        let (mus, asym) = match ev {
                            Some(e) => (e.eigen_mus, e.k_asymmetry),
                            None => (Vec::new(), 0.0),
                        };
                        let sample_levels = if lbl == "0+" || lbl == "2+" {
                            sec.find_bound_levels(10.0, 14.0, 0.05)
                        } else {
                            Vec::new()
                        };
                        sec_rows.push(MqdtSectorJson {
                            sector: lbl.to_string(),
                            n_open: sec.n_open,
                            n_closed: sec.channels.len().saturating_sub(sec.n_open),
                            eigen_mus_nu40: mus,
                            k_asymmetry_nu40: asym,
                            sample_levels,
                        });
                    }
                }
                let out = BlochMqdtJson {
                    z: *z,
                    mass_number: *mass_number,
                    r0_a0: r0,
                    ccsdpt_targets: *ccsdpt,
                    alpha_d_core_au: ws.alpha_d_core_au,
                    alpha_d_ion_au: ws.alpha_d_ion_au,
                    sectors: sec_rows,
                    wall_time_s: dt,
                };
                if cli.json {
                    let mut methods = vec![Method::DcbCi, Method::DiracBlochQdt];
                    if *ccsdpt {
                        Method::extend(&mut methods, [Method::CcsdPerturbativeTriples]);
                    }
                    println!("{}", serde_json::to_string_pretty(&with_methods(&out, &methods)?)?);
                } else {
                    let cal_tag = if *ccsdpt {
                        "4c Divalent Dirac-Bloch MQDT + CBS-EA-CCSD(T) targets"
                    } else {
                        "4c Divalent Dirac-Bloch MQDT (CI + Sigma_1^(inf) + Sigma_2^(RPA))"
                    };
                    println!(
                        "{cal_tag}: Z={} (A={:?}, r0={:.1} a0)  [zero empirical data]",
                        out.z, out.mass_number, out.r0_a0
                    );
                    println!(
                        "  4c RPA polarizabilities: alpha_d(core) = {:.3} a0^3,  alpha_d(Ion+) = {:.2} a0^3",
                        out.alpha_d_core_au, out.alpha_d_ion_au
                    );
                    println!("──────────────────────────────────────────────────────────────────────────────");
                    println!(
                        "  {:8} {:>6} {:>8} {:>32} {:>12}",
                        "Sector", "N_open", "N_closed", "mu_rho(nu=40) [mod 1]", "K_asym"
                    );
                    for row in &out.sectors {
                        let mus_s: Vec<String> =
                            row.eigen_mus_nu40.iter().map(|v| format!("{v:+.4}")).collect();
                        println!(
                            "  {:8} {:>6} {:>8} {:>32} {:>12.2e}",
                            row.sector,
                            row.n_open,
                            row.n_closed,
                            mus_s.join(", "),
                            row.k_asymmetry_nu40
                        );
                    }
                    println!("──────────────────────────────────────────────────────────────────────────────");
                    println!("  wall time: {:.2} s", out.wall_time_s);
                }
                return Ok(());
            }
            if *divalent_clock {
                validate_closed_core(*z, 2).map_err(|e| anyhow::anyhow!(e))?;
                let qed_norm = qed_model.to_lowercase();
                let parsed_qed_model = match qed_norm.as_str() {
                    "fg2005" => QedModel::FlambaumGinges2005,
                    "gb2016" => QedModel::GingesBerengut2016,
                    other => bail!("unknown --qed-model '{other}' (expected fg2005 or gb2016)"),
                };
                let l_eff = if *l_max == 4 { 6 } else { *l_max };
                let spans_eff = if *n_spans == 32 { 36 } else { *n_spans };
                let r_eff = if (*r_max - 45.0).abs() < 1.0e-9 { 26.0 } else { *r_max };
                let mut df_cfg = DcbConfig::standard(*z, *mass_number, 2);
                df_cfg.r_max = r_eff;
                df_cfg.n_spans = spans_eff;
                df_cfg.order_k = 8;
                df_cfg.n_gauss = 9;
                df_cfg.l_max = l_eff;
                if *no_breit {
                    df_cfg.breit_mode = BreitMode::None;
                    df_cfg.breit_in_scf = false;
                } else if *gaunt_only {
                    df_cfg.breit_mode = BreitMode::GauntOnly;
                    df_cfg.breit_in_scf = true;
                }
                if *no_qed {
                    df_cfg.qed = QedConfig::none();
                    df_cfg.qed_in_scf = false;
                } else {
                    df_cfg.qed.model = parsed_qed_model;
                }
                let t0 = std::time::Instant::now();
                let df = DiracFockAtom::solve(df_cfg);
                let scfg = SigmaInfConfig {
                    l_max: l_eff,
                    n_virt_per_kappa: 30,
                    n_omega: 14,
                    core_min_energy_au: Some(-80.0),
                    kernel_rank_tol: 1.0e-10,
                    n_brueckner_orbs: 16,
                    extrapolate_l_max: true,
                    ..SigmaInfConfig::default()
                };
                let eng = SigmaInfEngine::build(&df, scfg);
                let build_s = t0.elapsed().as_secs_f64();
                let open_shells = if *frozen_core {
                    Vec::new()
                } else {
                    DivalentClock4cConfig::recommended_open_core_shells(*z)
                };
                let t1 = std::time::Instant::now();
                let mut clk_cfg = DivalentClock4cConfig {
                    open_core_shells: open_shells,
                    low_n_levels_cm: None,
                    ..DivalentClock4cConfig::default()
                };
                if *ccsdpt {
                    let lams = fugu::compute_divalent_ion_ccsdpt_lambdas(&df, &eng, 4, 18, 5);
                    if !lams.is_empty() {
                        clk_cfg.ci_cfg.sigma1_scale_by_kappa = lams;
                        clk_cfg.ci_cfg.include_l_extrap_sigma1 = false;
                    }
                }
                let res = solve_divalent_clock_4c(&df, &eng, &clk_cfg);
                let solve_s = t1.elapsed().as_secs_f64();
                if cli.json {
                    #[derive(Serialize)]
                    struct Clock4cJson<'a> {
                        method: Vec<Method>,
                        #[serde(flatten)]
                        result: &'a fugu::DivalentClock4cResult,
                        build_time_s: f64,
                        solve_time_s: f64,
                    }
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&Clock4cJson {
                            method: if clk_cfg.ci_cfg.sigma1_scale_by_kappa.is_empty() {
                                vec![Method::DcbCi]
                            } else {
                                vec![Method::CcsdPerturbativeTriples, Method::DcbCi]
                            },
                            result: &res,
                            build_time_s: build_s,
                            solve_time_s: solve_s,
                        })?
                    );
                } else {
                    let core_desc = if res.open_core_shells.is_empty() {
                        "frozen-core 2v".to_string()
                    } else {
                        let sh: Vec<String> = res
                            .open_core_shells
                            .iter()
                            .map(|&(n, l)| format!("{n}{}", l_letter(l).to_lowercase()))
                            .collect();
                        if res.n_csf_4p1h_1e > 0 {
                            format!(
                                "open-{} MR-RPA ({} 3p1h, {} 4p1h CSFs)",
                                sh.join(","),
                                res.n_csf_3p1h_1o,
                                res.n_csf_4p1h_1e
                            )
                        } else {
                            format!(
                                "open-{} 2v+3p1h ({} 3p1h CSFs)",
                                sh.join(","),
                                res.n_csf_3p1h_1o
                            )
                        }
                    };
                    println!(
                        "4c DKB Divalent Clock: Z={} (A={:?})  [{}]",
                        res.z, mass_number, core_desc
                    );
                    println!(
                        "  IP        = {:9.2} cm^-1   3P0 = {:9.2} cm^-1   3P1 = {:9.2} cm^-1",
                        res.ip_cm, res.e_3p0_cm, res.e_3p1_cm
                    );
                    println!(
                        "  1P1       = {:9.2} cm^-1   |<1S0||d||1P1>| = {:.4} e a0  (w_3p1h = {:.1}%)",
                        res.e_1p1_cm,
                        res.d_1s0_1p1_au,
                        100.0 * res.intruder_weight_in_1p1
                    );
                    if let Some(e_intr) = res.dominant_intruder_cm {
                        println!(
                            "  Intruder  = {:9.2} cm^-1   (lowest >40% 3p1h J=1^- root)",
                            e_intr
                        );
                    }
                    println!(
                        "  alpha0    : 1S0 = {:7.2} a0^3,  3P0 = {:7.2} a0^3,  Delta alpha = {:+7.2} a0^3  (alpha_core = {:.2})",
                        res.alpha0_1s0_au, res.alpha0_3p0_au, res.delta_alpha0_au, res.alpha_core_0_au
                    );
                    if let Some(lam) = res.magic_wavelength_zero_shot_nm {
                        println!("  lambda_m  = {:.3} nm (pure ab initio zero-shot)", lam);
                    }
                    println!(
                        "  timing    : build = {:.2} s,  clock+RPA = {:.2} s,  total = {:.2} s",
                        build_s,
                        solve_s,
                        build_s + solve_s
                    );
                }
                return Ok(());
            }
            let z_net = ion_charge
                .checked_add(1)
                .ok_or_else(|| anyhow::anyhow!("--ion-charge value overflowed"))?;
            validate_closed_core(*z, z_net).map_err(|e| anyhow::anyhow!(e))?;
            ensure!(*n_spans >= 4, "--n-spans must be >= 4 for DKB B-spline cavity, got {n_spans}");
            ensure!(
                r_max.is_finite() && *r_max > 0.0,
                "--r-max must be finite and positive, got {r_max}"
            );
            ensure!(
                *l_max >= 1,
                "--l-max must be >= 1 to compute ns and np1/2,3/2 states, got {l_max}"
            );
            ensure!(
                *df_only || *n_virt >= 1,
                "--n-virt must be >= 1 when running LCCSD (or pass --df-only), got {n_virt}"
            );
            ensure!(core_min_ha.is_finite(), "--core-min-ha must be finite, got {core_min_ha}");
            let qed_norm = qed_model.to_lowercase();
            let parsed_qed_model = match qed_norm.as_str() {
                "fg2005" => QedModel::FlambaumGinges2005,
                "gb2016" => QedModel::GingesBerengut2016,
                other => bail!("unknown --qed-model '{other}' (expected fg2005 or gb2016)"),
            };

            let mut df_cfg = DcbConfig::standard(*z, *mass_number, z_net);
            if *ccsdpt {
                let l_eff = if *l_max == 4 { 6 } else { *l_max };
                let spans_eff = if *n_spans == 32 { 36 } else { *n_spans };
                let r_eff = if (*r_max - 45.0).abs() < 1.0e-9 {
                    45.0 / (z_net as f64).powf(0.45)
                } else {
                    *r_max
                };
                df_cfg.r_max = r_eff;
                df_cfg.n_spans = spans_eff;
                df_cfg.order_k = 8;
                df_cfg.n_gauss = 9;
                df_cfg.l_max = l_eff;
            } else {
                df_cfg.set_command_basis(*r_max, *n_spans, *l_max);
            }
            if *no_breit {
                df_cfg.breit_mode = BreitMode::None;
                df_cfg.breit_in_scf = false;
            } else if *gaunt_only {
                df_cfg.breit_mode = BreitMode::GauntOnly;
                df_cfg.breit_in_scf = true;
            }
            if *no_qed {
                df_cfg.qed = QedConfig::none();
                df_cfg.qed_in_scf = false;
            } else {
                df_cfg.qed.model = parsed_qed_model;
            }

            let t0 = std::time::Instant::now();
            let df = DiracFockAtom::solve(df_cfg.clone());
            let df_s = t0.elapsed().as_secs_f64();

            let (r_rms_fm, nuc_desc) = match df_cfg.nuclear {
                NuclearModel::Point => (0.0, "Point".to_string()),
                NuclearModel::Fermi { r_rms_fm, .. } => {
                    (r_rms_fm, format!("Fermi(r_rms={r_rms_fm:.4} fm)"))
                }
            };
            let breit_str = match df_cfg.breit_mode {
                BreitMode::None => "none",
                BreitMode::GauntOnly => "gaunt-scf",
                BreitMode::FullStaticBreit => "full-static-scf",
            };
            let qed_str = if *no_qed { "none" } else { qed_norm.as_str() };
            let ham_tag = match df_cfg.breit_mode {
                BreitMode::None => "DC",
                BreitMode::GauntOnly => "DC+Gaunt",
                BreitMode::FullStaticBreit => "DCB",
            };
            let qed_tag = if *no_qed { String::new() } else { format!("+QED({qed_norm})") };

            if *ccsdpt {
                let mut cc_cfg = Tier1CcsdptConfig::default();
                if *n_virt != 20 {
                    cc_cfg.n_virt_cc = *n_virt;
                }
                let t1 = std::time::Instant::now();
                let (sum, rpa_conv, c6_ground_au) = if *c6 {
                    let (s, curve) = compute_dcb_ccsdpt_imag_pol_and_c6(&df, &cc_cfg, 48);
                    ensure!(
                        s.ccsd_converged && curve.all_rpa_converged,
                        "4c DCB CBS-EA-CCSD(T)+C6 failed to converge (Z={}, scf={}, ccsd={}, imag_rpa={})",
                        z,
                        s.scf_converged,
                        s.ccsd_converged,
                        curve.all_rpa_converged
                    );
                    (s, curve.all_rpa_converged, Some(curve.c6_homo_au))
                } else {
                    let rpa0 = Rpa4cSolution::solve(&df, 1, 0.0);
                    let s = try_run_tier1_monovalent_ccsdpt_with_rpa(&df, &rpa0, &cc_cfg)?;
                    (s, rpa0.converged, None)
                };
                let cc_s = t1.elapsed().as_secs_f64();
                let nuc_sens = compute_nuclear_radius_sensitivity(&df, *mass_number);
                let method_str = format!(
                    "4c-DKB-{ham_tag}{qed_tag}+CBS-EA-CCSD(T)+Brueckner+4c-RPA (zero empirical data)"
                );
                #[derive(Serialize)]
                struct DcbCcsdptJson {
                    z: u32,
                    mass_number: Option<u32>,
                    z_net: u32,
                    nucleus: String,
                    r_rms_fm: f64,
                    breit: String,
                    qed: String,
                    method: String,
                    l_max_full: usize,
                    l_cc: usize,
                    n_virt_cc: usize,
                    n_spans: usize,
                    r_max: f64,
                    scf_converged: bool,
                    rpa_converged: bool,
                    ccsd_converged: bool,
                    core_cc_iterations: usize,
                    core_cc_residual: f64,
                    i_s_df_cm: f64,
                    i_p1_df_cm: f64,
                    i_p3_df_cm: f64,
                    fs_df_cm: f64,
                    i_s_ccsdpt_cm: f64,
                    i_p1_ccsdpt_cm: f64,
                    i_p3_ccsdpt_cm: f64,
                    fs_ccsdpt_cm: f64,
                    d1_au: f64,
                    d2_au: f64,
                    d1_breakdown: fugu::CcsdptDipoleBreakdown,
                    d2_breakdown: fugu::CcsdptDipoleBreakdown,
                    lambda_bo: [f64; 3],
                    alpha_core_rpa_au: f64,
                    delta_alpha_vc_au: f64,
                    alpha_tail_au: f64,
                    alpha0_ccsdpt_au: f64,
                    #[serde(skip_serializing_if = "Option::is_none")]
                    c6_ground_au: Option<f64>,
                    nuclear_radius_sensitivity: Option<NuclearRadiusSensitivity>,
                    s_state: fugu::CbsSdptState,
                    p1_state: fugu::CbsSdptState,
                    p3_state: fugu::CbsSdptState,
                    df_time_s: f64,
                    ccsdpt_time_s: f64,
                }
                let i_s_df = -sum.s_state.e_dhf_au * HA_TO_CM;
                let i_p1_df = -sum.p1_state.e_dhf_au * HA_TO_CM;
                let i_p3_df = -sum.p3_state.e_dhf_au * HA_TO_CM;
                let i_s_cc = -sum.s_state.e_final_au * HA_TO_CM;
                let i_p1_cc = -sum.p1_state.e_final_au * HA_TO_CM;
                let i_p3_cc = -sum.p3_state.e_final_au * HA_TO_CM;
                let out = DcbCcsdptJson {
                    z: *z,
                    mass_number: *mass_number,
                    z_net,
                    nucleus: nuc_desc.clone(),
                    r_rms_fm,
                    breit: breit_str.to_string(),
                    qed: qed_str.to_string(),
                    method: method_str,
                    l_max_full: df_cfg.l_max,
                    l_cc: cc_cfg.l_cc.min(df_cfg.l_max),
                    n_virt_cc: cc_cfg.n_virt_cc,
                    n_spans: df_cfg.n_spans,
                    r_max: df_cfg.r_max,
                    scf_converged: df.scf_converged,
                    rpa_converged: rpa_conv,
                    ccsd_converged: sum.ccsd_converged,
                    core_cc_iterations: sum.core_cc_iterations,
                    core_cc_residual: sum.core_cc_residual,
                    i_s_df_cm: i_s_df,
                    i_p1_df_cm: i_p1_df,
                    i_p3_df_cm: i_p3_df,
                    fs_df_cm: i_p1_df - i_p3_df,
                    i_s_ccsdpt_cm: i_s_cc,
                    i_p1_ccsdpt_cm: i_p1_cc,
                    i_p3_ccsdpt_cm: i_p3_cc,
                    fs_ccsdpt_cm: i_p1_cc - i_p3_cc,
                    d1_au: sum.d1.d_ccsdpt_au.abs(),
                    d2_au: sum.d2.d_ccsdpt_au.abs(),
                    d1_breakdown: sum.d1.clone(),
                    d2_breakdown: sum.d2.clone(),
                    lambda_bo: [sum.lambda_bo_s, sum.lambda_bo_p1, sum.lambda_bo_p3],
                    alpha_core_rpa_au: sum.alpha_core_au,
                    delta_alpha_vc_au: sum.delta_alpha_vc_au,
                    alpha_tail_au: sum.alpha_tail_au,
                    alpha0_ccsdpt_au: sum.alpha0_ccsdpt_au,
                    c6_ground_au,
                    nuclear_radius_sensitivity: nuc_sens,
                    s_state: sum.s_state,
                    p1_state: sum.p1_state,
                    p3_state: sum.p3_state,
                    df_time_s: df_s,
                    ccsdpt_time_s: cc_s,
                };
                if cli.json {
                    let mut json = with_methods(&out, &[Method::CcsdPerturbativeTriples])?;
                    json["field_methods"] = serde_json::json!({
                        "i_s_df_cm": [Method::DiracFockRpa],
                        "i_p1_df_cm": [Method::DiracFockRpa],
                        "i_p3_df_cm": [Method::DiracFockRpa],
                        "fs_df_cm": [Method::DiracFockRpa],
                        "alpha_core_rpa_au": [Method::DiracFockRpa],
                        "delta_alpha_vc_au": [Method::DiracFockRpa],
                        "c6_ground_au": [Method::CcsdPerturbativeTriples, Method::CasimirPolder],
                    });
                    println!("{}", serde_json::to_string_pretty(&json)?);
                } else {
                    println!(
                        "4c DKB CBS-EA-CCSD(T) Ab Initio Structure: Z={} (Z_net={}, {}, Breit={}, QED={})",
                        out.z, out.z_net, out.nucleus, out.breit, out.qed
                    );
                    println!("──────────────────────────────────────────────────────────────────────────────");
                    println!("  {:18} {:>12} {:>14}", "Quantity", "DF [cm^-1]", "CCSD(T) [cm^-1]");
                    println!(
                        "  {:18} {:>12.2} {:>14.2}",
                        "I(ns1/2)", out.i_s_df_cm, out.i_s_ccsdpt_cm
                    );
                    println!(
                        "  {:18} {:>12.2} {:>14.2}",
                        "I(np1/2)", out.i_p1_df_cm, out.i_p1_ccsdpt_cm
                    );
                    println!(
                        "  {:18} {:>12.2} {:>14.2}",
                        "I(np3/2)", out.i_p3_df_cm, out.i_p3_ccsdpt_cm
                    );
                    println!(
                        "  {:18} {:>12.2} {:>14.2}",
                        "FS(np3/2 - np1/2)", out.fs_df_cm, out.fs_ccsdpt_cm
                    );
                    println!("──────────────────────────────────────────────────────────────────────────────");
                    println!(
                        "  |D1(ns-np1/2)|     {:.4} e a0  [DF={:.4}, RPA(DF)={:.4}, BO={:.4}]",
                        out.d1_au,
                        out.d1_breakdown.z_df.abs(),
                        out.d1_breakdown.z_rpa_df.abs(),
                        out.d1_breakdown.z_bo_bare.abs()
                    );
                    println!(
                        "  |D2(ns-np3/2)|     {:.4} e a0  [DF={:.4}, RPA(DF)={:.4}, BO={:.4}]",
                        out.d2_au,
                        out.d2_breakdown.z_df.abs(),
                        out.d2_breakdown.z_rpa_df.abs(),
                        out.d2_breakdown.z_bo_bare.abs()
                    );
                    println!(
                        "  alpha_core (4c)    {:.3} a0^3  (Delta_alpha_vc = {:+.3}, tail = {:.3} a0^3)",
                        out.alpha_core_rpa_au, out.delta_alpha_vc_au, out.alpha_tail_au
                    );
                    println!("  alpha_0 (CCSD(T))  {:.2} a0^3", out.alpha0_ccsdpt_au);
                    if let Some(c6_val) = out.c6_ground_au {
                        println!("  C6_ground (4c RPA) {:.2} E_h a0^6", c6_val);
                    }
                    if let Some(ref ns) = out.nuclear_radius_sensitivity {
                        println!(
                            "  nuclear r_rms 1σ   ±{:.4} fm  =>  dI(ns) = {:+.4} cm^-1,  dFS = {:+.4} cm^-1",
                            ns.r_rms_unc_fm, ns.di_s_cm, ns.dfs_p_cm
                        );
                    } else {
                        println!(
                            "  nuclear r_rms 1σ   unavailable (unlisted isotope or point nucleus)"
                        );
                    }
                    println!(
                        "  wall time          DF={:.2}s, CBS-EA-CCSD(T)+BO+RPA={:.2}s, total={:.2}s",
                        out.df_time_s,
                        out.ccsdpt_time_s,
                        out.df_time_s + out.ccsdpt_time_s
                    );
                }
                return Ok(());
            }
            let method_str = if *df_only {
                format!("4c-DKB-{ham_tag}{qed_tag}+RPA")
            } else {
                format!("4c-DKB-{ham_tag}{qed_tag}+RPA+LCCSD (zero lambda_l scaling)")
            };

            #[derive(Serialize)]
            struct DcbDipoleJson {
                z_df: f64,
                z_core_pol: f64,
                z_brueckner: f64,
                z_higher_and_sr: f64,
                norm_factor: f64,
                d_sd_au: f64,
            }
            #[derive(Serialize)]
            struct DcbOutputJson {
                z: u32,
                mass_number: Option<u32>,
                z_net: u32,
                nucleus: String,
                r_rms_fm: f64,
                breit: String,
                qed: String,
                method: String,
                l_max: usize,
                n_spans: usize,
                n_virt: usize,
                r_max: f64,
                core_min_ha: f64,
                scf_converged: bool,
                scf_iterations: usize,
                rpa_converged: bool,
                rpa_iterations: usize,
                lccsd_converged: Option<bool>,
                i_s_df_cm: f64,
                i_p1_df_cm: f64,
                i_p3_df_cm: f64,
                fs_df_cm: f64,
                i_s_sd_cm: Option<f64>,
                i_p1_sd_cm: Option<f64>,
                i_p3_sd_cm: Option<f64>,
                fs_sd_cm: Option<f64>,
                d1: Option<DcbDipoleJson>,
                d2: Option<DcbDipoleJson>,
                d1_rpa_au: f64,
                d2_rpa_au: f64,
                alpha_core_rpa_au: f64,
                delta_alpha_vc_au: f64,
                alpha0_sd_au: Option<f64>,
                df_time_s: f64,
                lccsd_time_s: f64,
            }

            let vs_df =
                df.lowest_valence(0, 0.5).ok_or_else(|| anyhow::anyhow!("missing valence s1/2"))?;
            let vp1_df =
                df.lowest_valence(1, 0.5).ok_or_else(|| anyhow::anyhow!("missing valence p1/2"))?;
            let vp3_df =
                df.lowest_valence(1, 1.5).ok_or_else(|| anyhow::anyhow!("missing valence p3/2"))?;
            let rpa0 = Rpa4cSolution::solve(&df, 1, 0.0);
            ensure!(df.scf_converged, "4c Dirac-Fock SCF failed to converge (Z={z})");
            ensure!(rpa0.converged, "4c static dipole TDHF-RPA failed to converge (Z={z})");
            let d1_rpa = rpa0.reduced_matrix_element(&df, vp1_df, vs_df).abs();
            let d2_rpa = rpa0.reduced_matrix_element(&df, vp3_df, vs_df).abs();
            let dvc_rpa = rpa0.delta_alpha_vc_au(&df, vs_df);

            let (lccsd_s, sum_opt) = if *df_only {
                (0.0, None)
            } else {
                let lcc_cfg = LccsdConfig {
                    l_max: *l_max,
                    n_virt_per_kappa: *n_virt,
                    k_max: 2 * (*l_max),
                    kernel_rank_tol: 1.0e-10,
                    max_iters: 30,
                    tol: 1.0e-6,
                    mixing: 0.65,
                    core_min_energy_au: if *core_min_ha < 0.0 { Some(*core_min_ha) } else { None },
                };
                let t1 = std::time::Instant::now();
                let s = run_tier1_monovalent_with_rpa(&df, &rpa0, &lcc_cfg);
                ensure!(
                    s.lccsd_converged,
                    "4c DCB LCCSD failed to converge (Z={z}, core_res={:.3e}, s_res={:.3e}, p1_res={:.3e}, p3_res={:.3e})",
                    s.core_residual,
                    s.s_residual,
                    s.p1_residual,
                    s.p3_residual
                );
                (t1.elapsed().as_secs_f64(), Some(s))
            };

            let i_s_df = -vs_df.energy_au * HA_TO_CM;
            let i_p1_df = -vp1_df.energy_au * HA_TO_CM;
            let i_p3_df = -vp3_df.energy_au * HA_TO_CM;
            let fs_df = i_p1_df - i_p3_df;

            let out = DcbOutputJson {
                z: *z,
                mass_number: *mass_number,
                z_net,
                nucleus: nuc_desc.clone(),
                r_rms_fm,
                breit: breit_str.to_string(),
                qed: qed_str.to_string(),
                method: method_str,
                l_max: *l_max,
                n_spans: *n_spans,
                n_virt: *n_virt,
                r_max: *r_max,
                core_min_ha: *core_min_ha,
                scf_converged: df.scf_converged,
                scf_iterations: df.scf_iterations,
                rpa_converged: rpa0.converged,
                rpa_iterations: rpa0.iterations,
                lccsd_converged: sum_opt.as_ref().map(|s| s.lccsd_converged),
                i_s_df_cm: i_s_df,
                i_p1_df_cm: i_p1_df,
                i_p3_df_cm: i_p3_df,
                fs_df_cm: fs_df,
                i_s_sd_cm: sum_opt.as_ref().map(|s| -s.e_s_sd_au * HA_TO_CM),
                i_p1_sd_cm: sum_opt.as_ref().map(|s| -s.e_p1_sd_au * HA_TO_CM),
                i_p3_sd_cm: sum_opt.as_ref().map(|s| -s.e_p3_sd_au * HA_TO_CM),
                fs_sd_cm: sum_opt.as_ref().map(|s| (s.e_p3_sd_au - s.e_p1_sd_au) * HA_TO_CM),
                d1: sum_opt.as_ref().map(|s| DcbDipoleJson {
                    z_df: s.d1.z_df,
                    z_core_pol: s.d1.z_core_pol,
                    z_brueckner: s.d1.z_brueckner,
                    z_higher_and_sr: s.d1.z_higher_and_sr,
                    norm_factor: s.d1.norm_factor,
                    d_sd_au: s.d1.d_sd_au.abs(),
                }),
                d2: sum_opt.as_ref().map(|s| DcbDipoleJson {
                    z_df: s.d2.z_df,
                    z_core_pol: s.d2.z_core_pol,
                    z_brueckner: s.d2.z_brueckner,
                    z_higher_and_sr: s.d2.z_higher_and_sr,
                    norm_factor: s.d2.norm_factor,
                    d_sd_au: s.d2.d_sd_au.abs(),
                }),
                d1_rpa_au: d1_rpa,
                d2_rpa_au: d2_rpa,
                alpha_core_rpa_au: rpa0.alpha_core_au,
                delta_alpha_vc_au: dvc_rpa,
                alpha0_sd_au: sum_opt.as_ref().map(|s| s.alpha0_sd_au),
                df_time_s: df_s,
                lccsd_time_s: lccsd_s,
            };

            if cli.json {
                let method =
                    if sum_opt.is_some() { Method::LinearisedCcsd } else { Method::DiracFockRpa };
                let mut json = with_methods(&out, &[method])?;
                json["field_methods"] = serde_json::json!({
                    "i_s_df_cm": [Method::DiracFockRpa],
                    "i_p1_df_cm": [Method::DiracFockRpa],
                    "i_p3_df_cm": [Method::DiracFockRpa],
                    "fs_df_cm": [Method::DiracFockRpa],
                    "d1_rpa_au": [Method::DiracFockRpa],
                    "d2_rpa_au": [Method::DiracFockRpa],
                    "alpha_core_rpa_au": [Method::DiracFockRpa],
                    "delta_alpha_vc_au": [Method::DiracFockRpa],
                });
                println!("{}", serde_json::to_string_pretty(&json)?);
            } else {
                println!(
                    "4c DKB Ab Initio Atomic Structure: Z={} (Z_net={}, {}, Breit={}, QED={})",
                    out.z, out.z_net, out.nucleus, out.breit, out.qed
                );
                println!("──────────────────────────────────────────────────────────────────────────────");
                println!("  {:18} {:>12} {:>12}", "Quantity", "DF [cm^-1]", "LCCSD [cm^-1]");
                println!(
                    "  {:18} {:>12.2} {:>12}",
                    "I(ns1/2)",
                    out.i_s_df_cm,
                    out.i_s_sd_cm.map(|v| format!("{v:.2}")).unwrap_or_else(|| "-".into())
                );
                println!(
                    "  {:18} {:>12.2} {:>12}",
                    "I(np1/2)",
                    out.i_p1_df_cm,
                    out.i_p1_sd_cm.map(|v| format!("{v:.2}")).unwrap_or_else(|| "-".into())
                );
                println!(
                    "  {:18} {:>12.2} {:>12}",
                    "I(np3/2)",
                    out.i_p3_df_cm,
                    out.i_p3_sd_cm.map(|v| format!("{v:.2}")).unwrap_or_else(|| "-".into())
                );
                println!(
                    "  {:18} {:>12.2} {:>12}",
                    "FS(np3/2 - np1/2)",
                    out.fs_df_cm,
                    out.fs_sd_cm.map(|v| format!("{v:.2}")).unwrap_or_else(|| "-".into())
                );
                println!("──────────────────────────────────────────────────────────────────────────────");
                if let (Some(d1), Some(d2)) = (&out.d1, &out.d2) {
                    println!(
                        "  |D1(ns-np1/2)|     {:.4} e a0  [DF={:+.4}, CP={:+.4}, BO={:+.4}, SR={:+.4}, N={:.5}]",
                        d1.d_sd_au, d1.z_df, d1.z_core_pol, d1.z_brueckner, d1.z_higher_and_sr, d1.norm_factor
                    );
                    println!(
                        "  |D2(ns-np3/2)|     {:.4} e a0  [DF={:+.4}, CP={:+.4}, BO={:+.4}, SR={:+.4}, N={:.5}]",
                        d2.d_sd_au, d2.z_df, d2.z_core_pol, d2.z_brueckner, d2.z_higher_and_sr, d2.norm_factor
                    );
                } else {
                    println!("  |D1| (4c RPA)      {:.4} e a0", out.d1_rpa_au);
                    println!("  |D2| (4c RPA)      {:.4} e a0", out.d2_rpa_au);
                }
                println!(
                    "  alpha_core (4c)    {:.3} a0^3  (Delta_alpha_vc = {:+.3} a0^3)",
                    out.alpha_core_rpa_au, out.delta_alpha_vc_au
                );
                if let Some(a0) = out.alpha0_sd_au {
                    println!("  alpha_0 (ab init)  {:.2} a0^3", a0);
                }
                println!(
                    "  wall time          DF={:.2}s, LCCSD={:.2}s, total={:.2}s",
                    out.df_time_s,
                    out.lccsd_time_s,
                    out.df_time_s + out.lccsd_time_s
                );
            }
        }
        Commands::Ritz { z, mass_number, mass, ion_charge, method, l_cc, out } => {
            let z_net = ion_charge + 1;
            let mass_amu = mass.unwrap_or_else(|| {
                mass_number.map(|a| a as f64).unwrap_or_else(|| default_mass_for_z(*z))
            });
            let mut atom = fugu::AtomData::ab_initio(*z, mass_amu, *ion_charge)?;
            let kappas = [-1i32, 1, -2, 2, -3, 3, -4, 4, -5];
            let (tab, tag) = match method.to_ascii_lowercase().as_str() {
                "bloch-qdt" => (
                    fugu::try_compute_ab_initio_ritz_table_bloch_qdt(
                        *z,
                        *mass_number,
                        z_net,
                        &kappas,
                        None,
                    )?,
                    "4c DKB DCB+QED+Bloch-QDT+Sigma^(inf) (certified zero-fit)",
                ),
                "ccsdpt" => (
                    fugu::try_compute_ab_initio_ritz_table_bloch_qdt(
                        *z,
                        *mass_number,
                        z_net,
                        &kappas,
                        Some(BlochQdtCbsConfig::default()),
                    )?,
                    "4c DKB DCB+QED+Bloch-QDT+CBS-EA-CCSD(T) (certified zero-fit)",
                ),
                "direct-cc" => {
                    let mut cfg = DirectBlochCcConfig::default();
                    if let Some(lc) = l_cc {
                        cfg.l_cc = *lc;
                    }
                    (
                        fugu::try_compute_ab_initio_ritz_table_direct_bloch_cc(
                            *z,
                            *mass_number,
                            z_net,
                            &kappas,
                            &cfg,
                        )?,
                        "4c DKB Direct Threshold Bloch EA-CCSD(T)+PP (certified zero-fit)",
                    )
                }
                other => {
                    bail!("unknown --method '{other}'; expected bloch-qdt, ccsdpt, or direct-cc")
                }
            };
            let rmu_scale = atom.r_mu_cm.value / fugu::constants::R_INF_CM;
            let ha_mu_cm = HA_TO_CM * rmu_scale;
            let suffix = if *ion_charge == 1 { "+" } else { "" };
            atom.species = format!("Z{z}{suffix}(ritz-{method})");
            atom.alpha_d_core_au = fugu::atoms::Quantity {
                value: tab.alpha_d_core_au,
                unit: "a0^3".to_string(),
                source: "4c DKB TDHF-RPA".to_string(),
                uncertainty: None,
            };
            atom.alpha_q_core_au = fugu::atoms::Quantity {
                value: tab.alpha_q_core_au,
                unit: "a0^5".to_string(),
                source: "4c DKB TDHF-RPA".to_string(),
                uncertainty: None,
            };
            let mut low_n_anchors = std::collections::BTreeMap::new();
            for (ch_lbl, &(n0, e_au)) in &tab.ground_energies_au {
                let eb_cm = -e_au * ha_mu_cm;
                if eb_cm > 0.0 && eb_cm.is_finite() {
                    low_n_anchors.insert(format!("{n0}{ch_lbl}"), (eb_cm, tag.to_string()));
                    if ch_lbl == "S1/2" {
                        atom.ip_cm = fugu::atoms::Quantity {
                            value: eb_cm,
                            unit: "cm^-1".to_string(),
                            source: tag.to_string(),
                            uncertainty: None,
                        };
                    }
                }
            }
            let mut series = std::collections::BTreeMap::new();
            let mut n_min_by_series = std::collections::BTreeMap::new();
            let mut series_meta = std::collections::BTreeMap::new();
            for (lbl, ser) in &tab.series {
                series.insert(lbl.clone(), ser.ritz.to_vec());
                n_min_by_series.insert(lbl.clone(), ser.validated_n_min);
                series_meta.insert(
                    lbl.clone(),
                    fugu::SeriesMeta {
                        source: fugu::SeriesSource::Computed,
                        convention: fugu::atoms::RitzConvention::IterativeNStar,
                        sigma_mu: Some(ser.fit_rms_mu.max(5.0e-4)),
                        n_min: Some(ser.validated_n_min),
                        n_max: None,
                        threshold_cm: Some(atom.ip_cm.value),
                        threshold_unc_cm: atom.ip_cm.uncertainty,
                        citation: Some(tag.to_string()),
                    },
                );
            }
            atom.schema_version = fugu::ATOM_SCHEMA_VERSION;
            atom.quantum_defects = Some(fugu::atoms::QuantumDefectTable {
                source: tag.to_string(),
                convention: fugu::atoms::RitzConvention::IterativeNStar,
                n_min_by_series,
                series_meta,
                series,
                low_n_anchors,
            });
            if let Some(out_path) = out {
                if let Some(parent) = out_path.parent() {
                    if !parent.as_os_str().is_empty() {
                        std::fs::create_dir_all(parent)?;
                    }
                }
                std::fs::write(out_path, format!("{}\n", serde_json::to_string_pretty(&atom)?))?;
            }
            if cli.json {
                let mut json = with_methods(&atom, &[Method::StoredCatalog])?;
                let methods = bloch_methods(!method.eq_ignore_ascii_case("bloch-qdt"), false);
                json["field_methods"] = serde_json::json!({
                    "Ip_cm": methods,
                    "quantum_defects": methods,
                    "alpha_d_core_au": [Method::DiracFockRpa],
                    "alpha_q_core_au": [Method::DiracFockRpa],
                });
                println!("{}", serde_json::to_string_pretty(&json)?);
            } else {
                println!(
                    "Certified 4c Ritz Table {}  (Z={}, Z_net={}, method={}, schema v{})",
                    atom.species, z, z_net, method, atom.schema_version
                );
                println!("──────────────────────────────────────────────────────────────────────");
                println!(
                    "  core RPA           alpha_d = {:.4} a0^3,  alpha_q = {:.4} a0^5",
                    tab.alpha_d_core_au, tab.alpha_q_core_au
                );
                println!("  Ip (S1/2)          {:.3} cm^-1", atom.ip_cm.value);
                println!(
                    "  {:<6} {:>11} {:>11} {:>11} {:>7} {:>10}",
                    "series", "delta_0", "delta_2", "delta_4", "n_min", "fit_rms"
                );
                for ser in tab.series.values() {
                    println!(
                        "  {:<6} {:>+11.6} {:>+11.5} {:>+11.4} {:>7} {:>10.2e}",
                        ser.label,
                        ser.ritz[0],
                        ser.ritz[1],
                        ser.ritz[2],
                        ser.validated_n_min,
                        ser.fit_rms_mu
                    );
                }
            }
        }
        Commands::Solve { problem, output } => {
            let raw = std::fs::read_to_string(problem).map_err(|e| {
                anyhow::anyhow!("cannot read problem file {}: {e}", problem.display())
            })?;
            let prob: fugu::SolveProblem = serde_json::from_str(&raw).map_err(|e| {
                anyhow::anyhow!("invalid SolveProblem JSON in {}: {e}", problem.display())
            })?;
            let out = fugu::execute_solve_problem(&prob)?;
            let serialized = serde_json::to_string_pretty(&out)?;
            if let Some(out_path) = output {
                if let Some(parent) = out_path.parent() {
                    if !parent.as_os_str().is_empty() {
                        std::fs::create_dir_all(parent)?;
                    }
                }
                std::fs::write(out_path, format!("{serialized}\n"))?;
            } else {
                println!("{serialized}");
            }
        }
    }
    Ok(())
}
