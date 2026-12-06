//! Command-line interface for `fugu`.

use std::f64::consts::PI;
use std::path::PathBuf;

use anyhow::{bail, ensure, Result};
use clap::{CommandFactory, Parser, Subcommand};
use rayon::prelude::*;
use serde::Serialize;

use fugu::angular::u_ls_to_fj_matrix;
use fugu::constants::{l_letter, CM_TO_GHZ, HA_TO_CM};
use fugu::core_df::default_cache_dir;
use fugu::fedvr::FeDvr;
use fugu::seaton::SeatonInterpolator;
use fugu::uncertainty::{
    alkali_e1_rel_unc, alkali_level_unc, alkali_pair_unc, alkali_tuneout_unc, ci_rpa_magic_unc,
    ci_rpa_pol_unc, divalent_level_unc, divalent_lifetime_unc, divalent_magic_unc,
    divalent_pair_ext_unc, divalent_rabi_unc, divalent_single_photon_drive_unc, forster_scan_unc,
    hyperfine_level_unc, lifetime_unc, mqdt_fit_unc, polarizability_unc, rabi_unc,
    single_photon_drive_unc, stark_unc, tweezer_pol_unc, zeeman_unc,
};
use fugu::{
    build_anchor_mqdt_fit_input, build_builtin_mqdt_fit_input, clausius_mossotti,
    compute_ab_initio_ritz_table_bloch_qdt, compute_ab_initio_ritz_table_direct_bloch_cc,
    compute_breit_rabi, compute_cooling_properties, compute_hyperfine_tweezer_coherence,
    compute_lifetime, compute_pair_interaction, compute_pair_interaction_ext, compute_raman_gate,
    compute_resonant_c3, compute_single_photon_drive, compute_stark_map, compute_two_photon_rabi,
    compute_zeeman_map, exact_hydrogen_e2_fedvr, fit_mqdt_pole_safe, list_atoms, load_atom,
    load_atom_file, run_tier1_monovalent_ccsdpt_with_rpa, run_tier1_monovalent_with_rpa,
    scan_forster_resonances, solve_divalent_ci_rpa_cached, solve_divalent_clock_4c,
    validate_closed_core, AlkaliAtom, BlochQdtCbsConfig, BreitMode, DcbConfig, DiracFockAtom,
    DirectBlochCcConfig, DivalentAtom, DivalentBlochMqdtWorkspace, DivalentCiConfig,
    DivalentClock4cConfig, DivalentPairConfig, HyperfineMqdtAtom, HyperfinePairConfig, LccsdConfig,
    MqdtFitInput, NuclearModel, PairConfig, QedConfig, QedModel, Rpa4cSolution, SigmaInfConfig,
    SigmaInfEngine, StateSpec, Tier1CcsdptConfig, TweezerBeam,
};

// Later datasheet tasks consume these items; silence dead-code until then.
#[allow(dead_code)]
mod datasheet;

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

    /// Upgrade --ab-initio-z to pure 4-component DCB+QED+Dirac-Bloch QDT (zero empirical defect tables)
    #[arg(long, global = true)]
    ab_initio_dcb: bool,

    /// Upgrade --ab-initio-z to pure 4c DCB+QED+Dirac-Bloch QDT calibrated ab initio with CBS-EA-CCSD(T)
    #[arg(long, global = true)]
    ab_initio_ccsdpt: bool,

    /// Atomic mass in u used with --ab-initio-z (defaults to standard mass estimate for Z)
    #[arg(long, global = true)]
    mass: Option<f64>,

    /// Ionic charge used with --ab-initio-z: 0 for neutral (Z_net=1), 1 for singly charged ion (Z_net=2)
    #[arg(long, global = true, default_value_t = 0)]
    charge: u32,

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
    Transition {
        /// Isotope name (or state1 when --ab-initio-z is set)
        species: String,
        /// Initial state label (or state2 when --ab-initio-z is set)
        state1: String,
        /// Final state label (e.g. 5P3/2, 4D5/2, 70P3/2, 15_1D2)
        state2: Option<String>,
        /// Multipole order: e1 (electric dipole) or e2 (electric quadrupole)
        #[arg(long, default_value = "e1")]
        multipole: String,
        /// Optional oscillating electric field amplitude in V/m for single-photon microwave/optical Rabi rate
        #[arg(long)]
        e_field_v_m: Option<f64>,
    },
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
    /// Compute alkali hyperfine clock-qubit tweezer coherence primitives (Rayleigh/Raman T1, differential light shift, Breit-Rabi Zeeman, thermal/magnetic T2*)
    Coherence {
        /// Alkali isotope name with hyperfine clock states (e.g. 87Rb, 133Cs, 39K, 23Na, 7Li)
        species: String,
        /// Optical tweezer vacuum wavelength in nm (e.g. 852 or 1064)
        #[arg(long, default_value_t = 1064.0)]
        wavelength: f64,
        /// Optical tweezer trap depth U_0 / k_B in mK
        #[arg(long, default_value_t = 1.0)]
        trap_depth_mk: f64,
        /// Optional atom temperature in uK for Kuhr thermal differential-light-shift T2*
        #[arg(long)]
        temp_uk: Option<f64>,
        /// Optional bias magnetic field in Gauss for quadratic Zeeman dephasing
        #[arg(long)]
        b_field_g: Option<f64>,
        /// Optional RMS magnetic-field noise in mG (requires --b-field-g)
        #[arg(long)]
        delta_b_mg: Option<f64>,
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
    /// Compute two-photon ground-state Raman single-qubit gate budget (Rabi rate, Ozeri scattering per pi-pulse, light shift)
    RamanGate {
        /// Alkali isotope name (e.g. 87Rb, 133Cs)
        species: String,
        /// Detuning from the D1 line in GHz (negative = red detuned)
        #[arg(long, default_value_t = -50.0, allow_hyphen_values = true)]
        detuning_ghz: f64,
        /// Optical power per Raman beam in mW
        #[arg(long, default_value_t = 5.0)]
        power_mw: f64,
        /// 1/e^2 beam waist in um
        #[arg(long, default_value_t = 20.0)]
        waist_um: f64,
    },
    /// Export a versioned static JSON bundle for the AMO Atomic Properties web catalog
    CatalogExport {
        /// Output directory where catalog.json and per-species JSON files are written
        #[arg(long, default_value = "target/catalog")]
        out_dir: PathBuf,
        /// Comma-separated list of species to export, or "all" for all 28 built-in isotopes
        #[arg(long, default_value = "all")]
        species: String,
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
    /// Compute two-photon Rydberg excitation Rabi frequency, scattering, and light shifts
    Rabi {
        /// Isotope name (optional when --ab-initio-z is set)
        species: Option<String>,
        /// Ground state (e.g. 5S1/2 or 5_1S0)
        #[arg(long)]
        ground: String,
        /// Intermediate state (e.g. 6P3/2 or 5_3P1)
        #[arg(long)]
        inter: String,
        /// Target Rydberg state (e.g. 70S1/2 or 61_3S1)
        #[arg(long)]
        rydberg: String,
        /// Intermediate-state detuning in MHz
        #[arg(long, default_value_t = 500.0, allow_hyphen_values = true)]
        detuning_mhz: f64,
        /// Lower-leg beam power in mW
        #[arg(long, default_value_t = 5.0)]
        p1_mw: f64,
        /// Lower-leg 1/e^2 beam waist in um
        #[arg(long, default_value_t = 20.0)]
        w1_um: f64,
        /// Upper-leg beam power in mW
        #[arg(long, default_value_t = 50.0)]
        p2_mw: f64,
        /// Upper-leg 1/e^2 beam waist in um
        #[arg(long, default_value_t = 20.0)]
        w2_um: f64,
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
        /// Optional distance z in um above a planar dielectric/metallic surface (enables image Green's tensor)
        #[arg(long)]
        surface_z_um: Option<f64>,
        /// Planar surface material (pec, gold, silica, sapphire, sin, or eps=<val>)
        #[arg(long, default_value = "pec")]
        surface_material: String,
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
    /// Run built-in numerical and literature physics verification checks
    Verify {
        /// Run the full 63-case user-workflow benchmark suite across all commands and species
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
        #[arg(long, default_value_t = 4)]
        l_max: usize,
        /// Number of sinh B-spline knot spans
        #[arg(long, default_value_t = 32)]
        n_spans: usize,
        /// Number of virtual orbitals per kappa kept in LCCSD active space
        #[arg(long, default_value_t = 20)]
        n_virt: usize,
        /// Cavity radius R in Bohr radii
        #[arg(long, default_value_t = 45.0)]
        r_max: f64,
        /// Minimum core orbital energy (Ha) correlated in LCCSD (0.0 correlates all core shells)
        #[arg(long, default_value_t = -50.0, allow_hyphen_values = true)]
        core_min_ha: f64,
        /// Run 4c relativistic divalent clock solver (`V^{N-2}` CI + Sigma_1^(inf) + Sigma_2^(RPA) + 4c RPA + open-core 3p1h)
        #[arg(long)]
        divalent_clock: bool,
        /// Keep shallow core shells frozen in `--divalent-clock` mode (ablation against open-core `2v + 3p1h`)
        #[arg(long)]
        frozen_core: bool,
        /// Use focal nonlinear `CBS-EA-CCSD(T)` triples (with all-order Brueckner + full-core 4c RPA dipoles, or as ab initio calibration for `--bloch-qdt`/`--bloch-mqdt`)
        #[arg(long, conflicts_with = "df_only")]
        ccsdpt: bool,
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
    /// Compute sub-Le-Roy (R <= R_LR) Fermi-Omont s/p-wave Rydberg-molecule & trilobite PECs and vibrational states
    Molecule {
        /// Rydberg atom isotope name (e.g. 87Rb, 133Cs, 88Sr, 174Yb)
        species: String,
        /// Target Rydberg state (e.g. 35S1/2, 36S1/2, 30_1S0, 35_1S0)
        state: String,
        /// Optional ground-state perturber species (defaults to <species>)
        #[arg(long)]
        perturber: Option<String>,
        /// Optional override for zero-energy s-wave scattering length a_s(0) in a0
        #[arg(long, allow_hyphen_values = true)]
        a_s0: Option<f64>,
        /// Disable Omont p-wave gradient term (s-wave only ablation)
        #[arg(long)]
        no_p_wave: bool,
        /// Minimum internuclear distance in a0 (auto-selected from 0.35 nu^2 if omitted)
        #[arg(long)]
        r_min_a0: Option<f64>,
        /// Maximum internuclear distance in a0 (auto-selected from 2.45 nu^2 if omitted)
        #[arg(long)]
        r_max_a0: Option<f64>,
        /// Number of uniform internuclear grid points
        #[arg(long, default_value_t = 180)]
        steps: usize,
        /// Principal quantum number window +-dn for low-L states
        #[arg(long, default_value_t = 1)]
        dn: usize,
        /// Disable exact regularized Coulomb Green's-function root solver (finite-basis ablation)
        #[arg(long)]
        no_greens_function: bool,
    },
    /// Compute planar atom-surface retarded QED Casimir-Polder potential U_CP(z) and C3/C4 coefficients
    Surface {
        /// Isotope name (e.g. 87Rb, 133Cs, 88Sr, 174Yb)
        species: String,
        /// Substrate material (pec, gold, silica, sapphire, sin, or eps=<val>)
        #[arg(long, default_value = "silica")]
        material: String,
        /// Optional divalent clock state ("1S0" or "3P0"; defaults to ground state)
        #[arg(long, default_value = "ground")]
        state: String,
        /// Minimum atom-surface distance in um
        #[arg(long, default_value_t = 0.05)]
        z_min: f64,
        /// Maximum atom-surface distance in um
        #[arg(long, default_value_t = 10.0)]
        z_max: f64,
        /// Number of logarithmically spaced distance points
        #[arg(long, default_value_t = 25)]
        steps: usize,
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
        if cli.ab_initio_dcb || cli.ab_initio_ccsdpt {
            let a_est = Some(m.round().max(1.0) as u32);
            fugu::AtomData::ab_initio_dcb(z, a_est, m, cli.charge, cli.ab_initio_ccsdpt)
        } else {
            fugu::AtomData::ab_initio(z, m, cli.charge)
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

fn resolve_species_and_two_states(
    cli: &Cli,
    species: &str,
    state1: &str,
    state2: Option<&str>,
) -> Result<(fugu::AtomData, String, String)> {
    if cli.ab_initio_z.is_some() && state2.is_none() {
        let data = load_species(cli, None)?;
        Ok((data, species.to_string(), state1.to_string()))
    } else if let Some(st2) = state2 {
        let data = load_species(cli, Some(species))?;
        Ok((data, state1.to_string(), st2.to_string()))
    } else {
        bail!("missing <STATE2> argument for species '{species}'")
    }
}

fn cache_dir_for(cli: &Cli) -> Option<PathBuf> {
    if cli.no_cache {
        None
    } else {
        default_cache_dir()
    }
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let cache = cache_dir_for(&cli);

    match &cli.command {
        Commands::Reference => {
            println!("{}", serde_json::to_string_pretty(&build_reference())?);
        }
        Commands::Atom { action } => {
            match action {
                AtomAction::List => {
                    let all = list_atoms()?;
                    if cli.json {
                        println!("{}", serde_json::to_string_pretty(&all)?);
                    } else {
                        println!("Built-in isotopes ({} total)", all.len());
                        println!("──────────────────────────────────────────────────────────────────────");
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
                        println!("{}", serde_json::to_string_pretty(&a)?);
                    } else {
                        println!("Isotope {}", a.species);
                        println!("──────────────────────────────────────────────────────────────────────");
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
            }
        }
        Commands::Level { species, state, ab_initio } => {
            let (data, state_str) = resolve_species_and_state(&cli, species, state.as_deref())?;
            let sp = StateSpec::parse(&state_str)?;
            if data.is_one_valence() {
                // `--ab-initio` uses the unscaled solver: the calibrated one fits its low-n
                // eigenvalues to the measured anchors and would just echo them.
                let atom = AlkaliAtom::new_with_options(data, cache.as_deref(), !*ab_initio)?;
                let lv = if *ab_initio {
                    atom.level_ab_initio_dfcp(sp.n, sp.l, sp.j)
                } else {
                    atom.level(sp.n, sp.l, sp.j)
                };
                let unc = alkali_level_unc(&atom.data, &lv);
                if cli.json {
                    #[derive(Serialize)]
                    struct LevelWrap {
                        #[serde(flatten)]
                        level: fugu::AlkaliLevel,
                        uncertainty: fugu::uncertainty::LevelUncertainty,
                    }
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&LevelWrap { level: lv, uncertainty: unc })?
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
                    println!("  method           {}", lv.method);
                    println!("  est. 1σ          {}", unc.basis);
                    if let Some(ref c) = unc.caveat {
                        println!("  caveat           {c}");
                    }
                }
            } else if sp.f.is_some() && data.nuclear_spin_i.value > 0.0 {
                let hf = HyperfineMqdtAtom::new(data)?;
                let lv = hf.find_level(sp.l, sp.f.unwrap(), sp.nu_target, sp.n)?;
                let unc = hyperfine_level_unc(&lv);
                if cli.json {
                    #[derive(Serialize)]
                    struct HfLevelWrap {
                        #[serde(flatten)]
                        level: fugu::HyperfineMqdtLevel,
                        uncertainty: fugu::uncertainty::LevelUncertainty,
                    }
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&HfLevelWrap { level: lv, uncertainty: unc })?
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
                    let rows: Vec<_> =
                        levels.iter().map(|(lv, u)| Row { level: lv, uncertainty: u }).collect();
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
        Commands::Transition { species, state1, state2, multipole, e_field_v_m } => {
            let (data, st1, st2) =
                resolve_species_and_two_states(&cli, species, state1, state2.as_deref())?;
            let s1 = StateSpec::parse(&st1)?;
            let s2 = StateSpec::parse(&st2)?;
            if data.is_one_valence() {
                let is_e2 = multipole.eq_ignore_ascii_case("e2");
                if !is_e2 && !multipole.eq_ignore_ascii_case("e1") {
                    bail!("unsupported --multipole '{}'; expected 'e1' or 'e2'", multipole);
                }
                let atom = AlkaliAtom::new_with_cache(data, cache.as_deref())?;
                let drv = compute_single_photon_drive(
                    &atom,
                    (s1.n, s1.l, s1.j),
                    (s2.n, s2.l, s2.j),
                    multipole,
                    *e_field_v_m,
                );
                let unc =
                    single_photon_drive_unc(&atom, (s1.n, s1.l, s1.j), (s2.n, s2.l, s2.j), &drv);
                #[derive(Serialize)]
                struct TransOut {
                    species: String,
                    state1: String,
                    state2: String,
                    multipole: String,
                    frequency_ghz: f64,
                    wavelength_nm: f64,
                    #[serde(skip_serializing_if = "Option::is_none")]
                    reduced_e1_ea0: Option<f64>,
                    #[serde(skip_serializing_if = "Option::is_none")]
                    reduced_e2_ea02: Option<f64>,
                    max_m_coupling_au: f64,
                    einstein_a_s_inv: f64,
                    #[serde(skip_serializing_if = "Option::is_none")]
                    e_field_v_m: Option<f64>,
                    #[serde(skip_serializing_if = "Option::is_none")]
                    intensity_mw_cm2: Option<f64>,
                    #[serde(skip_serializing_if = "Option::is_none")]
                    omega_rabi_mhz: Option<f64>,
                    #[serde(skip_serializing_if = "Option::is_none")]
                    pi_pulse_us: Option<f64>,
                    uncertainty: fugu::uncertainty::TransitionUncertainty,
                }
                let out = TransOut {
                    species: drv.species,
                    state1: s1.display_label(),
                    state2: s2.display_label(),
                    multipole: drv.multipole,
                    frequency_ghz: drv.frequency_ghz,
                    wavelength_nm: drv.wavelength_nm,
                    reduced_e1_ea0: if is_e2 { None } else { Some(drv.reduced_me_au) },
                    reduced_e2_ea02: if is_e2 { Some(drv.reduced_me_au) } else { None },
                    max_m_coupling_au: drv.max_m_coupling_au,
                    einstein_a_s_inv: drv.einstein_a_s_inv,
                    e_field_v_m: drv.e_field_v_m,
                    intensity_mw_cm2: drv.intensity_mw_cm2,
                    omega_rabi_mhz: drv.omega_rabi_mhz,
                    pi_pulse_us: drv.pi_pulse_us,
                    uncertainty: unc,
                };
                if cli.json {
                    println!("{}", serde_json::to_string_pretty(&out)?);
                } else {
                    println!(
                        "Transition {}  {} ↔ {}  ({})",
                        out.species, out.state1, out.state2, out.multipole
                    );
                    println!(
                        "──────────────────────────────────────────────────────────────────────"
                    );
                    println!(
                        "  frequency        {:.6} ± {:.6} GHz",
                        out.frequency_ghz, out.uncertainty.frequency_ghz_unc
                    );
                    println!(
                        "  wavelength       {:.6} ± {:.6} nm",
                        out.wavelength_nm, out.uncertainty.wavelength_nm_unc
                    );
                    if is_e2 {
                        println!(
                            "  reduced ⟨‖Q‖⟩    {:.6} ± {:.6} e a₀²",
                            out.reduced_e2_ea02.unwrap_or(0.0),
                            out.uncertainty.reduced_e2_ea02_unc.unwrap_or(0.0)
                        );
                    } else {
                        println!(
                            "  reduced ⟨‖d‖⟩    {:.6} ± {:.6} e a₀",
                            out.reduced_e1_ea0.unwrap_or(0.0),
                            out.uncertainty.reduced_e1_ea0_unc.unwrap_or(0.0)
                        );
                    }
                    println!(
                        "  max |m⟩ coupling {:.6} {}   (Einstein A = {:.3e} s⁻¹)",
                        out.max_m_coupling_au,
                        if is_e2 { "e a₀²" } else { "e a₀" },
                        out.einstein_a_s_inv
                    );
                    if let (Some(ef), Some(int), Some(rabi), Some(tpi)) =
                        (out.e_field_v_m, out.intensity_mw_cm2, out.omega_rabi_mhz, out.pi_pulse_us)
                    {
                        println!("  drive field E₀   {:.4} V/m   (I = {:.4e} mW/cm²)", ef, int);
                        println!(
                            "  Rabi Ω/2π        {:.6} ± {:.6} MHz   (π-pulse = {:.4} μs)",
                            rabi,
                            out.uncertainty.omega_rabi_mhz_unc.unwrap_or(0.0),
                            tpi
                        );
                    }
                    println!("  est. 1σ          {}", out.uncertainty.basis);
                }
            } else {
                let is_e2 = multipole.eq_ignore_ascii_case("e2");
                if !is_e2 && !multipole.eq_ignore_ascii_case("e1") {
                    bail!("unsupported --multipole '{}'; expected 'e1' or 'e2'", multipole);
                }
                let atom = DivalentAtom::new(data)?;
                let lv1 = atom.level(s1.n, s1.l, s1.s.round() as usize, s1.j)?;
                let lv2 = atom.level(s2.n, s2.l, s2.s.round() as usize, s2.j)?;
                let drv = atom.compute_single_photon_drive(&lv1, &lv2, multipole, *e_field_v_m);
                let unc = divalent_single_photon_drive_unc(&atom.data, &lv1, &lv2, &drv);
                #[derive(Serialize)]
                struct DivTransOut {
                    species: String,
                    state1: String,
                    state2: String,
                    multipole: String,
                    frequency_ghz: f64,
                    wavelength_nm: f64,
                    #[serde(skip_serializing_if = "Option::is_none")]
                    reduced_e1_ea0: Option<f64>,
                    #[serde(skip_serializing_if = "Option::is_none")]
                    reduced_e2_ea02: Option<f64>,
                    max_m_coupling_au: f64,
                    einstein_a_s_inv: f64,
                    #[serde(skip_serializing_if = "Option::is_none")]
                    e_field_v_m: Option<f64>,
                    #[serde(skip_serializing_if = "Option::is_none")]
                    intensity_mw_cm2: Option<f64>,
                    #[serde(skip_serializing_if = "Option::is_none")]
                    omega_rabi_mhz: Option<f64>,
                    #[serde(skip_serializing_if = "Option::is_none")]
                    pi_pulse_us: Option<f64>,
                    uncertainty: fugu::uncertainty::TransitionUncertainty,
                }
                let out = DivTransOut {
                    species: drv.species,
                    state1: drv.state1,
                    state2: drv.state2,
                    multipole: drv.multipole,
                    frequency_ghz: drv.frequency_ghz,
                    wavelength_nm: drv.wavelength_nm,
                    reduced_e1_ea0: if is_e2 { None } else { Some(drv.reduced_me_au) },
                    reduced_e2_ea02: if is_e2 { Some(drv.reduced_me_au) } else { None },
                    max_m_coupling_au: drv.max_m_coupling_au,
                    einstein_a_s_inv: drv.einstein_a_s_inv,
                    e_field_v_m: drv.e_field_v_m,
                    intensity_mw_cm2: drv.intensity_mw_cm2,
                    omega_rabi_mhz: drv.omega_rabi_mhz,
                    pi_pulse_us: drv.pi_pulse_us,
                    uncertainty: unc,
                };
                if cli.json {
                    println!("{}", serde_json::to_string_pretty(&out)?);
                } else {
                    println!(
                        "Divalent transition {}  {} ↔ {}  ({})",
                        out.species, out.state1, out.state2, out.multipole
                    );
                    println!(
                        "──────────────────────────────────────────────────────────────────────"
                    );
                    println!(
                        "  frequency        {:.6} ± {:.4} GHz",
                        out.frequency_ghz, out.uncertainty.frequency_ghz_unc
                    );
                    println!(
                        "  wavelength       {:.6} ± {:.6} nm",
                        out.wavelength_nm, out.uncertainty.wavelength_nm_unc
                    );
                    if is_e2 {
                        println!(
                            "  reduced ⟨‖Q‖⟩    {:.6} ± {:.6} e a₀²",
                            out.reduced_e2_ea02.unwrap_or(0.0),
                            out.uncertainty.reduced_e2_ea02_unc.unwrap_or(0.0)
                        );
                    } else {
                        println!(
                            "  reduced ⟨‖d‖⟩    {:.6} ± {:.6} e a₀",
                            out.reduced_e1_ea0.unwrap_or(0.0),
                            out.uncertainty.reduced_e1_ea0_unc.unwrap_or(0.0)
                        );
                    }
                    println!(
                        "  max |m⟩ coupling {:.6} {}   (Einstein A = {:.3e} s⁻¹)",
                        out.max_m_coupling_au,
                        if is_e2 { "e a₀²" } else { "e a₀" },
                        out.einstein_a_s_inv
                    );
                    if let (Some(ef), Some(int), Some(rabi), Some(tpi)) =
                        (out.e_field_v_m, out.intensity_mw_cm2, out.omega_rabi_mhz, out.pi_pulse_us)
                    {
                        println!("  drive field E₀   {:.4} V/m   (I = {:.4e} mW/cm²)", ef, int);
                        println!(
                            "  Rabi Ω/2π        {:.6} ± {:.6} MHz   (π-pulse = {:.4} μs)",
                            rabi,
                            out.uncertainty.omega_rabi_mhz_unc.unwrap_or(0.0),
                            tpi
                        );
                    }
                    println!("  est. 1σ          {}", out.uncertainty.basis);
                    if let Some(ref c) = out.uncertainty.caveat {
                        println!("  caveat           {c}");
                    }
                }
            }
        }
        Commands::Lifetime { species, state, temp } => {
            let (data, state_str) = resolve_species_and_state(&cli, species, state.as_deref())?;
            let sp = StateSpec::parse(&state_str)?;
            let (res, unc) = if data.is_one_valence() {
                let atom = AlkaliAtom::new_with_cache(data, cache.as_deref())?;
                let res = compute_lifetime(&atom, sp.n, sp.l, sp.j, *temp);
                let unc = lifetime_unc(&atom, sp.n, sp.l, &res);
                (res, unc)
            } else {
                let atom = DivalentAtom::new(data)?;
                let res = atom.compute_lifetime(sp.n, sp.l, sp.s.round() as usize, sp.j, *temp)?;
                let unc = divalent_lifetime_unc(&res);
                (res, unc)
            };
            if cli.json {
                #[derive(Serialize)]
                struct LifeWrap {
                    #[serde(flatten)]
                    result: fugu::LifetimeResult,
                    uncertainty: fugu::uncertainty::LifetimeUncertainty,
                }
                println!(
                    "{}",
                    serde_json::to_string_pretty(&LifeWrap { result: res, uncertainty: unc })?
                );
            } else {
                println!(
                    "Lifetime {} {}  (T = {:.1} K)",
                    res.species, res.state, res.temperature_k
                );
                println!("──────────────────────────────────────────────────────────────────────");
                println!(
                    "  radiative τ₀     {:.2} ± {:.2} μs   (rate = {:.1} s⁻¹)",
                    res.tau_radiative_us, unc.tau_radiative_us_unc, res.rate_radiative_s_inv
                );
                if let Some(u_bbr) = unc.tau_bbr_us_unc {
                    println!(
                        "  BBR τ_BBR        {:.2} ± {:.2} μs   (rate = {:.1} s⁻¹)",
                        res.tau_bbr_us, u_bbr, res.rate_bbr_s_inv
                    );
                } else {
                    println!(
                        "  BBR τ_BBR        {:.2} μs   (rate = {:.1} s⁻¹)",
                        res.tau_bbr_us, res.rate_bbr_s_inv
                    );
                }
                println!(
                    "  total lifetime   {:.2} ± {:.2} μs   ({:.1}%)",
                    res.tau_total_us,
                    unc.tau_total_us_unc,
                    100.0 * unc.rel_unc
                );
                println!("  est. 1σ          {}", unc.basis);
                println!("\nDominant channels");
                println!(
                    "  {:<10} {:>12}  {:>12}  {:<14}",
                    "final", "freq [GHz]", "rate [s⁻¹]", "process"
                );
                for ch in &res.top_channels {
                    println!(
                        "  {:<10} {:>12.3}  {:>12.1}  {:<14}",
                        ch.final_state, ch.frequency_ghz, ch.rate_s_inv, ch.kind
                    );
                }
            }
        }
        Commands::Coherence {
            species,
            wavelength,
            trap_depth_mk,
            temp_uk,
            b_field_g,
            delta_b_mg,
        } => {
            let data = load_species(&cli, Some(species.as_str()))?;
            if !data.is_one_valence() {
                let atom = DivalentAtom::new(data)?;
                let res = atom.compute_clock_tweezer_coherence(
                    *wavelength,
                    *trap_depth_mk,
                    Some(1.0),
                    *b_field_g,
                )?;
                if cli.json {
                    println!("{}", serde_json::to_string_pretty(&res)?);
                } else {
                    println!(
                        "Clock / Nuclear Tweezer Coherence {} ({}-{})  (λ = {:.2} nm, U₀ = {:.2} mK)",
                        res.species, res.ground_state, res.clock_state, res.wavelength_nm, res.trap_depth_mk
                    );
                    println!(
                        "──────────────────────────────────────────────────────────────────────"
                    );
                    println!(
                        "  polarizabilities   α(1S0) = {:.2} a₀³,  α(3P0) = {:.2} a₀³",
                        res.alpha_1s0_au, res.alpha_3p0_au
                    );
                    println!(
                        "  magic wavelength   {:.3} nm  (slope = {:+.2} Hz/(mK·pm))",
                        res.magic_wavelength_nm, res.magic_slope_hz_per_mk_pm
                    );
                    println!(
                        "  diff clock shift   η = {:+.3e}  (δν = {:+.1} Hz at trap center)",
                        res.eta_clock_diff_shift, res.diff_clock_shift_hz
                    );
                    println!(
                        "  Rayleigh Γ (1S0/3P0) {:.3} / {:.3} s⁻¹",
                        res.gamma_rayleigh_1s0_s_inv, res.gamma_rayleigh_3p0_s_inv
                    );
                    println!(
                        "  3P0 Raman Γ / T1   {:.3} s⁻¹  (T1_3P0 = {:.3} s)",
                        res.gamma_raman_3p0_s_inv, res.t1_clock_3p0_raman_s
                    );
                    println!(
                        "  Zeeman (nuc / clk) {:+.1} Hz/G  |  linear {:+.1} Hz/G  |  quad {:+.3} Hz/G²",
                        res.nuclear_zeeman_hz_per_g,
                        res.clock_linear_zeeman_hz_per_g,
                        res.clock_quad_zeeman_hz_per_g2
                    );
                }
                return Ok(());
            }
            let atom = AlkaliAtom::new_with_cache(data, cache.as_deref())?;
            let res = compute_hyperfine_tweezer_coherence(
                &atom,
                *wavelength,
                *trap_depth_mk,
                *temp_uk,
                *b_field_g,
                *delta_b_mg,
            )?;
            if cli.json {
                println!("{}", serde_json::to_string_pretty(&res)?);
            } else {
                println!(
                    "Tweezer Coherence {} {}  (λ = {:.1} nm, U₀ = {:.2} mK)",
                    res.species, res.ground_state, res.wavelength_nm, res.trap_depth_mk
                );
                println!("──────────────────────────────────────────────────────────────────────");
                println!(
                    "  nuclear spin I     {:.1}  (Δν_HFS = {:.6} GHz)",
                    res.nuclear_spin_i, res.hfs_ghz
                );
                println!("  scalar α₀(ω)       {:.2} a₀³", res.alpha_scalar_au);
                println!(
                    "  diff shift η       {:+.3e}  (δν_diff = {:+.1} Hz at trap center)",
                    res.eta_diff_light_shift, res.diff_light_shift_hz
                );
                println!("  Rayleigh Γ_Ray     {:.4} s⁻¹", res.gamma_rayleigh_s_inv);
                println!(
                    "  Raman Γ_Ram (tot)  {:.4e} s⁻¹  (T1_spin = {:.2} s)",
                    res.gamma_raman_total_s_inv, res.t1_raman_total_s
                );
                println!(
                    "  Raman Γ_Ram (ΔF≠0) {:.4e} s⁻¹  (T1_hfs  = {:.2} s, branch = {:.3})",
                    res.gamma_raman_hyperfine_s_inv,
                    res.t1_raman_hyperfine_s,
                    res.raman_hyperfine_branching
                );
                println!("  quad Zeeman β_Z    {:.2} Hz / G²", res.beta_zeeman_hz_per_g2);
                if let (Some(t_uk), Some(t2_ms)) = (res.atom_temp_uk, res.t2_star_thermal_ms) {
                    println!(
                        "  thermal T2*        {:.2} ms  (at T_atom = {:.1} μK, Kuhr formula)",
                        t2_ms, t_uk
                    );
                }
                if let (Some(b_g), Some(db_mg), Some(t2_b)) =
                    (res.b_field_gauss, res.delta_b_mg, res.t2_star_zeeman_ms)
                {
                    println!(
                        "  Zeeman T2*         {:.2} ms  (at B = {:.2} G, δB = {:.2} mG)",
                        t2_b, b_g, db_mg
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
        Commands::RamanGate { species, detuning_ghz, power_mw, waist_um } => {
            let data = load_species(&cli, Some(species.as_str()))?;
            if !data.is_one_valence() {
                bail!(
                    "`fugu raman-gate` currently supports alkali hyperfine clock qubits (got {})",
                    data.species
                );
            }
            let atom = AlkaliAtom::new_with_cache(data, cache.as_deref())?;
            let res = compute_raman_gate(&atom, *detuning_ghz, *power_mw, *waist_um)?;
            if cli.json {
                println!("{}", serde_json::to_string_pretty(&res)?);
            } else {
                println!(
                    "Raman Gate {} {}  (Δ_D1 = {:+.1} GHz, λ = {:.3} nm, P = {:.2} mW/beam, w₀ = {:.1} μm)",
                    res.species, res.ground_state, res.detuning_from_d1_ghz, res.wavelength_nm, res.power_per_beam_mw, res.waist_um
                );
                println!("──────────────────────────────────────────────────────────────────────");
                println!(
                    "  Rabi Ω_R / 2π      {:.2} kHz  (t_π = {:.2} μs)",
                    res.omega_rabi_khz, res.pi_pulse_us
                );
                println!(
                    "  scatter / π-pulse  {:.3e}  (Raman-only = {:.3e})",
                    res.scatter_error_per_pi, res.raman_error_per_pi
                );
                println!("  diff light shift   {:+.3} kHz", res.diff_light_shift_khz);
            }
        }
        Commands::CatalogExport { out_dir, species } => {
            std::fs::create_dir_all(out_dir)?;
            let cores_dir = out_dir.join("cores");
            std::fs::create_dir_all(&cores_dir)?;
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
            let entries: Vec<serde_json::Value> = sp_list
                .par_iter()
                .map(|sp_name| -> Result<serde_json::Value> {
                let data = load_atom(sp_name)?;
                let mut record = serde_json::Map::new();
                record.insert("species".into(), serde_json::json!(data.species));
                record.insert("class".into(), serde_json::json!(data.atom_class));
                record.insert("atomic_number".into(), serde_json::json!(data.atomic_number()));
                record.insert("mass_amu".into(), serde_json::json!(data.mass_amu.value));
                record
                    .insert("nuclear_spin_i".into(), serde_json::json!(data.nuclear_spin_i.value));
                record.insert("z_net".into(), serde_json::json!(data.z_net));
                record.insert(
                    "ground_hfs_ghz".into(),
                    serde_json::json!(data.ground_hfs_ghz.as_ref().map(|v| v.value)),
                );

                if data.is_one_valence() {
                    let atom = AlkaliAtom::new_with_cache(data.clone(), cache.as_deref())?;
                    let z_net = atom.data.z_net.max(1);
                    let core_fname = if z_net == 1 {
                        format!(
                            "core_v2_z{}_n{}_r{:.0}.json",
                            atom.data.atomic_number(),
                            atom.grid.n(),
                            atom.grid.r_max
                        )
                    } else {
                        format!(
                            "core_v2_z{}_zn{}_n{}_r{:.0}.json",
                            atom.data.atomic_number(),
                            z_net,
                            atom.grid.n(),
                            atom.grid.r_max
                        )
                    };
                    let core_out = cores_dir.join(&core_fname);
                    if !core_out.exists() {
                        let compact = serde_json::to_string(&atom.core)?;
                        let tmp_path = cores_dir.join(format!("{core_fname}.{}.tmp", sp_name.replace('+', "p")));
                        std::fs::write(&tmp_path, compact)?;
                        let _ = std::fs::rename(&tmp_path, &core_out);
                    }
                    record.insert("core_file".into(), serde_json::json!(format!("cores/{core_fname}")));
                    let n_s = atom.data.n_base(0);
                    let n_p = atom.data.n_base(1);
                    let ground_label = format!("{n_s}S1/2");
                    record.insert("ground_state".into(), serde_json::json!(ground_label));
                    let cooling = compute_cooling_properties(&atom);
                    let (d_rel_unc, d_basis) = alkali_e1_rel_unc(&atom, n_s, 0, n_p, 1);
                    let lv_g = atom.level(n_s, 0, 0.5);
                    let lv_p = atom.level(n_p, 1, 1.5);
                    let ug = alkali_level_unc(&atom.data, &lv_g);
                    let up = alkali_level_unc(&atom.data, &lv_p);
                    let d2_freq_unc_ghz =
                        ug.binding_energy_ghz_unc.hypot(up.binding_energy_ghz_unc);
                    let d2_wl_nm =
                        cooling.transitions.first().map(|t| t.wavelength_vac_nm).unwrap_or(780.0);
                    let d2_freq_ghz = 299_792_458.0 / d2_wl_nm;
                    let d2_wl_unc_nm = d2_wl_nm * (d2_freq_unc_ghz / d2_freq_ghz);
                    record.insert("cooling".into(), serde_json::to_value(&cooling)?);
                    record.insert(
                        "cooling_uncertainty".into(),
                        serde_json::json!({
                            "wavelength_nm_unc": d2_wl_unc_nm,
                            "gamma_rel_unc": 2.0 * d_rel_unc,
                            "i_sat_rel_unc": 2.0 * d_rel_unc,
                            "t_doppler_rel_unc": 2.0 * d_rel_unc,
                            "basis": format!("NIST/Steck calibrated line wavelengths + 2x E1 propagation from {d_basis}"),
                        }),
                    );
                    let pol_static = atom.polarizability(n_s, 0, 0.5, None, 0.0);
                    record
                        .insert("static_polarizability".into(), serde_json::to_value(&pol_static)?);
                    record.insert(
                        "static_polarizability_uncertainty".into(),
                        serde_json::to_value(polarizability_unc(n_s, &pol_static))?,
                    );
                    if let Ok(to) = atom.find_tune_out_nm(None) {
                        record.insert("tune_out".into(), serde_json::to_value(&to)?);
                        record.insert(
                            "tune_out_uncertainty".into(),
                            serde_json::to_value(alkali_tuneout_unc(&atom.data, &to))?,
                        );
                    }
                    let mut pol_curve = Vec::new();
                    for wl in (500..=1600).step_by(100) {
                        let p = atom.polarizability(n_s, 0, 0.5, None, wl as f64);
                        if p.alpha_scalar_au.is_finite() && p.alpha_scalar_au.abs() < 2.0e4 {
                            pol_curve.push(serde_json::json!({
                                "wavelength_nm": wl,
                                "alpha_scalar_au": p.alpha_scalar_au,
                            }));
                        }
                    }
                    record.insert("pol_curve".into(), serde_json::Value::Array(pol_curve));

                    if atom.data.nuclear_spin_i.value > 0.0
                        && atom.data.ground_hfs_ghz.as_ref().map(|v| v.value).unwrap_or(0.0) > 0.0
                    {
                        if let Ok(c852) = compute_hyperfine_tweezer_coherence(
                            &atom,
                            852.0,
                            1.0,
                            Some(20.0),
                            Some(3.0),
                            Some(1.0),
                        ) {
                            record.insert("coherence_852nm".into(), serde_json::to_value(&c852)?);
                        }
                        if let Ok(c1064) = compute_hyperfine_tweezer_coherence(
                            &atom,
                            1064.0,
                            1.0,
                            Some(20.0),
                            Some(3.0),
                            Some(1.0),
                        ) {
                            record.insert("coherence_1064nm".into(), serde_json::to_value(&c1064)?);
                        }
                        record.insert(
                            "coherence_uncertainty".into(),
                            serde_json::json!({
                                "t1_raman_rel_unc": 4.0 * d_rel_unc,
                                "eta_rel_unc": 0.015,
                                "beta_zeeman_rel_unc": 0.001,
                                "basis": format!("Kramers-Heisenberg 4x E1 propagation from {d_basis}, 1.5% D1/D2 differential shift balance, exact Breit-Rabi beta_Z (0.1%)"),
                            }),
                        );
                        if let Ok(br) = compute_breit_rabi(&atom, 0.0, 100.0, 11) {
                            record.insert("breit_rabi".into(), serde_json::to_value(&br)?);
                            record.insert(
                                "breit_rabi_uncertainty".into(),
                                serde_json::json!({
                                    "clock_shift_rel_unc": 0.001,
                                    "basis": "exact analytic Breit-Rabi eigenvalue formula with NIST/Steck g_J, g_I, and ground HFS (< 0.1%)",
                                }),
                            );
                        }
                        if let Ok(rg) = compute_raman_gate(&atom, -50.0, 5.0, 20.0) {
                            record.insert("raman_gate".into(), serde_json::to_value(&rg)?);
                            record.insert(
                                "raman_gate_uncertainty".into(),
                                serde_json::json!({
                                    "omega_rabi_rel_unc": 2.0 * d_rel_unc,
                                    "scatter_rel_unc": 4.0 * d_rel_unc,
                                    "basis": format!("2x E1 propagation on Omega_R and 4x E1 propagation on Kramers-Heisenberg Raman scatter from {d_basis}"),
                                }),
                            );
                        }
                    }
                    if atom.data.z_net <= 1 {
                        let lv70 = atom.level(70, 0, 0.5);
                        let lf300 = compute_lifetime(&atom, 70, 0, 0.5, 300.0);
                        let lf4 = compute_lifetime(&atom, 70, 0, 0.5, 4.0);
                        let pair = compute_pair_interaction(
                            &atom, 70, 0, 0.5, 0.5, 0.0, 3.5, 11.5, 13, 2.0, 5,
                        );
                        let n_p_inter = n_p + 1;
                        let rabi = compute_two_photon_rabi(
                            &atom,
                            (n_s, 0, 0.5),
                            (n_p_inter, 1, 1.5),
                            (70, 0, 0.5),
                            500.0,
                            5.0,
                            20.0,
                            50.0,
                            20.0,
                        );
                        let forster = scan_forster_resonances(
                            &atom,
                            (59, 2, 1.5, 1.5),
                            &atom,
                            (59, 2, 1.5, 1.5),
                            0.0,
                            200.0,
                            3,
                            2.0,
                            5,
                        );
                        let lv70_unc = alkali_level_unc(&atom.data, &lv70);
                        let lf300_unc = lifetime_unc(&atom, 70, 0, &lf300);
                        let lf4_unc = lifetime_unc(&atom, 70, 0, &lf4);
                        let pair_unc = alkali_pair_unc(0, &pair);
                        let rabi_u = rabi_unc(&atom, (n_s, 0), (n_p_inter, 1), (70, 0), &rabi);
                        let forster_u = forster_scan_unc(&forster);
                        let mut series_rows = Vec::new();
                        for n_ser in [30usize, 40, 50, 60, 70, 80, 90] {
                            let lv_s = atom.level(n_ser, 0, 0.5);
                            let lf_s = compute_lifetime(&atom, n_ser, 0, 0.5, 300.0);
                            let p_s = compute_pair_interaction(
                                &atom, n_ser, 0, 0.5, 0.5, 0.0, 8.0, 8.0, 1, 2.0, 3,
                            );
                            series_rows.push(serde_json::json!({
                                "n": n_ser,
                                "state": format!("{n_ser}S1/2"),
                                "binding_energy_cm": lv_s.binding_energy_cm,
                                "nu": lv_s.nu,
                                "tau_300k_us": lf_s.tau_total_us,
                                "c6_ghz_um6": p_s.c6_ghz_um6,
                                "rb_um_2mhz": p_s.blockade_radius_um,
                            }));
                        }
                        record.insert(
                            "rydberg_70s".into(),
                            serde_json::json!({
                                "level": lv70,
                                "level_uncertainty": lv70_unc,
                                "lifetime_300k": lf300,
                                "lifetime_300k_uncertainty": lf300_unc,
                                "lifetime_4k": lf4,
                                "lifetime_4k_uncertainty": lf4_unc,
                                "c6_ghz_um6": pair.c6_ghz_um6,
                                "blockade_radius_um_at_2mhz": pair.blockade_radius_um,
                                "pair_uncertainty": pair_unc,
                                "top_forster_channels": pair.top_forster_channels,
                                "pair_curve": pair.curve,
                                "two_photon_rabi": rabi,
                                "two_photon_rabi_uncertainty": rabi_u,
                                "forster_resonances_59d": forster,
                                "forster_uncertainty": forster_u,
                                "rydberg_series": series_rows,
                            }),
                        );
                    }
                } else {
                    let atom = DivalentAtom::new(data.clone())?;
                    let ng = atom.ground_n();
                    record.insert("ground_state".into(), serde_json::json!(format!("{ng}_1S0")));
                    if let Ok(cool) = atom.compute_cooling_properties() {
                        record.insert("cooling".into(), serde_json::to_value(&cool)?);
                        record.insert(
                            "cooling_uncertainty".into(),
                            serde_json::json!({
                                "wavelength_nm_unc": 0.001,
                                "gamma_rel_unc": 0.04,
                                "i_sat_rel_unc": 0.04,
                                "t_doppler_rel_unc": 0.04,
                                "basis": "NIST ASD transition energies + tabulated CI+all-order resonance E1 dipoles (2% dipole -> 4% linewidth/I_sat)",
                            }),
                        );
                    }
                    if let Ok((a1_0, a3_0)) = atom.dynamic_polarizability_clock_au(0.0) {
                        record.insert(
                            "static_polarizability".into(),
                            serde_json::json!({
                                "alpha_scalar_au": a1_0,
                                "alpha_3p0_au": a3_0,
                                "method": "tabulated_ci_all_order",
                            }),
                        );
                        record.insert(
                            "static_polarizability_uncertainty".into(),
                            serde_json::json!({
                                "alpha_scalar_au_unc": a1_0.abs() * 0.015,
                                "rel_unc": 0.015,
                                "basis": "Safronova 2013 / Beloy 2012 tabulated CI+all-order dipole sums (1.5%)",
                            }),
                        );
                        let mut pol_curve = Vec::new();
                        for wl in (500..=1600).step_by(50) {
                            if let Ok((a1, a3)) = atom.dynamic_polarizability_clock_au(wl as f64) {
                                if a1.is_finite() && a1.abs() < 2.0e4 {
                                    pol_curve.push(serde_json::json!({
                                        "wavelength_nm": wl,
                                        "alpha_scalar_au": a1,
                                        "alpha_3p0_au": if a3.is_finite() && a3.abs() < 2.0e4 { Some(a3) } else { None },
                                    }));
                                }
                            }
                        }
                        record.insert("pol_curve".into(), serde_json::Value::Array(pol_curve));
                    }
                    if let Ok((wl, note)) = atom.clock_magic_wavelength_nm() {
                        record.insert(
                            "clock_magic".into(),
                            serde_json::json!({
                                "wavelength_nm": wl,
                                "method": note,
                                "uncertainty": divalent_magic_unc(),
                            }),
                        );
                        if let Ok(cmag) =
                            atom.compute_clock_tweezer_coherence(wl, 1.0, Some(1.0), Some(1.0))
                        {
                            record.insert(
                                "clock_coherence_magic".into(),
                                serde_json::to_value(&cmag)?,
                            );
                        }
                        if let Ok(c1064) =
                            atom.compute_clock_tweezer_coherence(1064.0, 1.0, Some(1.0), Some(1.0))
                        {
                            record.insert(
                                "clock_coherence_1064nm".into(),
                                serde_json::to_value(&c1064)?,
                            );
                        }
                        record.insert(
                            "clock_coherence_uncertainty".into(),
                            serde_json::json!({
                                "magic_slope_rel_unc": 0.04,
                                "t1_raman_rel_unc": 0.08,
                                "zeeman_rel_unc": 0.01,
                                "basis": "Safronova 2013 / Beloy 2012 dipole sums (4% magic slope, 8% 3P0 Kramers-Heisenberg Raman T1) + Boyd 2007 / Lemke 2009 Zeeman (1%)",
                            }),
                        );
                    }
                    if let Ok(lf300) = atom.compute_lifetime(60, 0, 1, 1.0, 300.0) {
                        record.insert(
                            "rydberg_60_3s1_lifetime_300k".into(),
                            serde_json::to_value(&lf300)?,
                        );
                        record.insert(
                            "rydberg_60_3s1_lifetime_300k_uncertainty".into(),
                            serde_json::to_value(divalent_lifetime_unc(&lf300))?,
                        );
                    }
                    if let Ok(lf4) = atom.compute_lifetime(60, 0, 1, 1.0, 4.0) {
                        record.insert(
                            "rydberg_60_3s1_lifetime_4k".into(),
                            serde_json::to_value(&lf4)?,
                        );
                    }
                    if let Ok(lv60) = atom.level(60, 0, 0, 0.0) {
                        record.insert("rydberg_60_1s0_level".into(), serde_json::to_value(&lv60)?);
                        record.insert(
                            "rydberg_60_1s0_level_uncertainty".into(),
                            serde_json::to_value(divalent_level_unc(&atom.data, &lv60))?,
                        );
                    }
                    if let Ok(dpair) = atom.compute_pair_interaction(
                        (60, 0, 0, 0.0, 0.0),
                        0.0,
                        0.0,
                        3.5,
                        11.5,
                        11,
                        2.0,
                        4,
                    ) {
                        let dpair_unc = divalent_pair_ext_unc(&dpair, false);
                        record.insert(
                            "rydberg_60_pair".into(),
                            serde_json::json!({
                                "c6_ghz_um6": dpair.c6_ghz_um6,
                                "blockade_radius_um_at_2mhz": dpair.blockade_radius_um,
                                "top_forster_channels": dpair.top_forster_channels,
                                "pair_curve": dpair.curve,
                                "pair_uncertainty": dpair_unc,
                            }),
                        );
                    }
                    if let Ok(drabi) = atom.compute_two_photon_rabi(
                        (ng, 0, 0, 0.0),
                        (ng, 1, 1, 1.0),
                        (60, 0, 1, 1.0),
                        50.0,
                        5.0,
                        20.0,
                        50.0,
                        20.0,
                    ) {
                        let drabi_unc = divalent_rabi_unc(&drabi);
                        record.insert("rydberg_two_photon".into(), serde_json::to_value(&drabi)?);
                        record.insert(
                            "rydberg_two_photon_uncertainty".into(),
                            serde_json::to_value(&drabi_unc)?,
                        );
                    }
                    let mut d_series = Vec::new();
                    for n_ser in [30usize, 40, 50, 60, 70, 80] {
                        if let Ok(lv_s) = atom.level(n_ser, 0, 0, 0.0) {
                            let lf_t = atom
                                .compute_lifetime(n_ser, 0, 1, 1.0, 300.0)
                                .ok()
                                .map(|l| l.tau_total_us);
                            let d2_admix = atom
                                .level(n_ser, 2, 0, 2.0)
                                .ok()
                                .map(|d| (1.0 - d.open_channel_fraction).clamp(0.0, 1.0));
                            d_series.push(serde_json::json!({
                                "n": n_ser,
                                "state": format!("{n_ser}_1S0"),
                                "binding_energy_cm": lv_s.binding_energy_cm,
                                "nu": lv_s.nu,
                                "open_channel_fraction": lv_s.open_channel_fraction,
                                "d2_perturber_admixture": d2_admix,
                                "tau_300k_us": lf_t,
                            }));
                        }
                    }
                    if !d_series.is_empty() {
                        record
                            .insert("rydberg_series".into(), serde_json::Value::Array(d_series));
                    }
                }

                let file_name = format!("{}.json", sp_name.replace('+', "p"));
                let sp_path = out_dir.join(&file_name);
                let val = serde_json::Value::Object(record);
                std::fs::write(&sp_path, serde_json::to_string_pretty(&val)?)?;
                Ok(val)
                })
                .collect::<Result<Vec<_>>>()?;
            let bundle = serde_json::json!({
                "fugu_version": CONTRACT_VERSION,
                "species_count": entries.len(),
                "species": entries,
            });
            let index_path = out_dir.join("catalog.json");
            std::fs::write(&index_path, serde_json::to_string_pretty(&bundle)?)?;
            if cli.json {
                println!(
                    "{}",
                    serde_json::json!({
                        "out_dir": out_dir,
                        "catalog_json": index_path,
                        "species_count": bundle["species_count"],
                    })
                );
            } else {
                println!(
                    "Exported {} species to {}",
                    bundle["species_count"],
                    index_path.display()
                );
            }
        }
        Commands::Pol { species, state, wavelength, density, waist_um, beam, mj, power_mw } => {
            let (data, state_str) = resolve_species_and_state(&cli, species, state.as_deref())?;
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
                    method: "ab_initio_two_electron_ci_mbpt_rpa".to_string(),
                };
                let unc = ci_rpa_pol_unc(&ci, alpha_scalar, is_3p0);
                let diel = density.map(|n_m3| clausius_mossotti(pol.alpha_scalar_au, n_m3));
                if cli.json {
                    #[derive(Serialize)]
                    struct DivPolWrap {
                        #[serde(flatten)]
                        pol: fugu::PolarizabilityResult,
                        #[serde(skip_serializing_if = "Option::is_none")]
                        dielectric: Option<fugu::DielectricEstimate>,
                        uncertainty: fugu::uncertainty::PolarizabilityUncertainty,
                    }
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&DivPolWrap {
                            pol,
                            dielectric: diel,
                            uncertainty: unc,
                        })?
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
                struct PolWrap {
                    #[serde(flatten)]
                    pol: fugu::PolarizabilityResult,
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
                    serde_json::to_string_pretty(&PolWrap {
                        pol,
                        dielectric: diel,
                        tweezer,
                        uncertainty: unc,
                        tweezer_uncertainty: tweezer_unc,
                    })?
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
                    uncertainty: fugu::uncertainty::TuneOutUncertainty,
                }
                let out = CiMagicOut {
                    species: data.species.clone(),
                    transition: "1S0 - 3P0 clock".to_string(),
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
                    uncertainty: unc,
                };
                if cli.json {
                    println!("{}", serde_json::to_string_pretty(&out)?);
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
                let f_opt = if let Some(ref s) = state { StateSpec::parse(s)?.f } else { None };
                let atom = AlkaliAtom::new_with_cache(data, cache.as_deref())?;
                let res = atom.find_tune_out_nm(f_opt)?;
                let unc = alkali_tuneout_unc(&atom.data, &res);
                if cli.json {
                    #[derive(Serialize)]
                    struct ToWrap {
                        #[serde(flatten)]
                        result: fugu::TuneOutResult,
                        uncertainty: fugu::uncertainty::TuneOutUncertainty,
                    }
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&ToWrap { result: res, uncertainty: unc })?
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
                #[derive(Serialize)]
                struct MagicOut {
                    species: String,
                    transition: String,
                    magic_wavelength_nm: f64,
                    source: String,
                    uncertainty: fugu::uncertainty::TuneOutUncertainty,
                }
                let out = MagicOut {
                    species: atom.data.species.clone(),
                    transition: "1S0 - 3P0 clock".to_string(),
                    magic_wavelength_nm: wl,
                    source: src.to_string(),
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
            let sp = StateSpec::parse(&state_str)?;
            let res = if data.is_one_valence() {
                let mj_v = mj.unwrap_or(sp.j);
                let atom = AlkaliAtom::new_with_cache(data, cache.as_deref())?;
                compute_stark_map(
                    &atom, sp.n, sp.l, sp.j, mj_v, *e_min, *e_max, *steps, *dn, *l_max,
                )
            } else if sp.f.is_some() && data.nuclear_spin_i.value > 0.0 {
                let hf = HyperfineMqdtAtom::new(data)?;
                let lv = hf.find_level(sp.l, sp.f.unwrap(), sp.nu_target, sp.n)?;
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
            let sp = StateSpec::parse(&state_str)?;
            let res = if data.is_one_valence() {
                let mj_v = mj.unwrap_or(sp.j);
                let atom = AlkaliAtom::new_with_cache(data, cache.as_deref())?;
                compute_zeeman_map(&atom, sp.n, sp.l, sp.j, mj_v, *b_min, *b_max, *steps, *dn)
            } else if sp.f.is_some() && data.nuclear_spin_i.value > 0.0 {
                let hf = HyperfineMqdtAtom::new(data)?;
                let lv = hf.find_level(sp.l, sp.f.unwrap(), sp.nu_target, sp.n)?;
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
        Commands::Rabi {
            species,
            ground,
            inter,
            rydberg,
            detuning_mhz,
            p1_mw,
            w1_um,
            p2_mw,
            w2_um,
        } => {
            let data = load_species(&cli, species.as_deref())?;
            let sg = StateSpec::parse(ground)?;
            let se = StateSpec::parse(inter)?;
            let sr = StateSpec::parse(rydberg)?;
            let (res, unc) = if data.is_one_valence() {
                let atom = AlkaliAtom::new_with_cache(data, cache.as_deref())?;
                let res = compute_two_photon_rabi(
                    &atom,
                    (sg.n, sg.l, sg.j),
                    (se.n, se.l, se.j),
                    (sr.n, sr.l, sr.j),
                    *detuning_mhz,
                    *p1_mw,
                    *w1_um,
                    *p2_mw,
                    *w2_um,
                );
                let unc = rabi_unc(&atom, (sg.n, sg.l), (se.n, se.l), (sr.n, sr.l), &res);
                (res, unc)
            } else {
                let atom = DivalentAtom::new(data)?;
                let res = atom.compute_two_photon_rabi(
                    (sg.n, sg.l, sg.s.round() as usize, sg.j),
                    (se.n, se.l, se.s.round() as usize, se.j),
                    (sr.n, sr.l, sr.s.round() as usize, sr.j),
                    *detuning_mhz,
                    *p1_mw,
                    *w1_um,
                    *p2_mw,
                    *w2_um,
                )?;
                let unc = divalent_rabi_unc(&res);
                (res, unc)
            };
            if cli.json {
                #[derive(Serialize)]
                struct RabiWrap {
                    #[serde(flatten)]
                    result: fugu::TwoPhotonResult,
                    uncertainty: fugu::uncertainty::RabiUncertainty,
                }
                println!(
                    "{}",
                    serde_json::to_string_pretty(&RabiWrap { result: res, uncertainty: unc })?
                );
            } else {
                println!(
                    "Two-photon excitation {}  {} → {} → {}",
                    res.species, res.ground_state, res.intermediate_state, res.rydberg_state
                );
                println!("──────────────────────────────────────────────────────────────────────");
                println!(
                    "  leg 1            {:.4} nm   ⟨‖d‖⟩ = {:.4} e a₀   Ω₁/2π = {:.3} ± {:.3} MHz",
                    res.wavelength1_nm, res.d1_reduced_ea0, res.omega1_mhz, unc.omega1_mhz_unc
                );
                println!(
                    "  leg 2            {:.4} nm   ⟨‖d‖⟩ = {:.5} e a₀   Ω₂/2π = {:.3} ± {:.3} MHz",
                    res.wavelength2_nm, res.d2_reduced_ea0, res.omega2_mhz, unc.omega2_mhz_unc
                );
                println!(
                    "  detuning Δ       {:.1} MHz  (inter Γ/2π = {:.3} MHz)",
                    res.detuning_mhz, res.inter_gamma_mhz
                );
                println!(
                    "  effective Ω      {:.4} ± {:.4} MHz  (π-pulse = {:.4} ± {:.4} μs)",
                    res.omega_eff_mhz, unc.omega_eff_mhz_unc, res.pi_pulse_us, unc.pi_pulse_us_unc
                );
                println!(
                    "  scatter / π      {:.3e} ± {:.2e}",
                    res.scatter_prob_per_pi, unc.scatter_prob_unc
                );
                println!(
                    "  light shifts     ground {:+.4} MHz, Rydberg {:+.4} MHz",
                    res.light_shift_ground_mhz, res.light_shift_rydberg_mhz
                );
                println!("  est. 1σ          {}", unc.basis);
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
            surface_z_um,
            surface_material,
        } => {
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
            let surf_geom = if let Some(z_um) = surface_z_um {
                let mat = fugu::SurfaceMaterial::parse(surface_material)?;
                Some(fugu::PlanarSurfaceGeometry::horizontal(*z_um, mat.beta_static()))
            } else {
                None
            };
            let geom_3d = fugu::FieldGeometry3D {
                e_vec_v_cm: e_v3,
                b_vec_gauss: b_v3,
                theta_deg: *theta,
                phi_deg: *phi,
                quantization_axis: None,
                surface: surf_geom,
            };
            let is_non_collinear =
                !geom_3d.is_collinear_fields() || phi.abs() > 1.0e-12 || surf_geom.is_some();

            let (data1, state_str) = resolve_species_and_state(&cli, species, state.as_deref())?;
            let sp1 = StateSpec::parse(&state_str)?;
            let data2 = if let Some(ref sp2_name) = species2 {
                if sp2_name != &data1.species {
                    load_atom(sp2_name)?
                } else {
                    data1.clone()
                }
            } else {
                data1.clone()
            };
            let is_hetero_species = data1.species != data2.species;
            let use_pair_3d = is_non_collinear
                || (is_hetero_species && (!data1.is_one_valence() || !data2.is_one_valence()));

            if use_pair_3d {
                let sp2 = if let Some(ref s2_str) = state2 {
                    StateSpec::parse(s2_str)?
                } else {
                    sp1.clone()
                };
                let order = (*multipole_order).clamp(3, 5);
                let need_d2 = order >= 4 || geom_3d.b_mag_gauss() > 1.0e-12 || surf_geom.is_some();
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
                        let lv = hf.find_level(sp.l, sp.f.unwrap(), sp.nu_target, sp.n)?;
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
                let sp2 = if let Some(ref s2_str) = state2 {
                    StateSpec::parse(s2_str)?
                } else {
                    sp1.clone()
                };
                let is_fj = sp1.f.is_some() && data1.nuclear_spin_i.value > 0.0;
                let res = if is_fj {
                    let hf = HyperfineMqdtAtom::new(data1)?;
                    let lv1 = hf.find_level(sp1.l, sp1.f.unwrap(), sp1.nu_target, sp1.n)?;
                    let lv2 = if state2.is_some() {
                        let f2 = sp2.f.ok_or_else(|| {
                            anyhow::anyhow!("second hyperfine state must specify _F<val>")
                        })?;
                        hf.find_level(sp2.l, f2, sp2.nu_target, sp2.n)?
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
            let sp1 = StateSpec::parse(&state_str)?;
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
                let lv = hf.find_level(sp1.l, sp1.f.unwrap(), sp1.nu_target, sp1.n)?;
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
                command: "pol".into(),
                name: "87Rb⁺ core RPA α_d".into(),
                measured: format!("{a_rb:.4} a₀³"),
                reference: "9.076 a₀³ (Berl 2020)".into(),
                tolerance: "± 0.25 a₀³".into(),
                pass: (a_rb - 9.076).abs() < 0.25,
            });
            let to_rb_f2 = rb.find_tune_out_nm(Some(2.0))?.wavelength_nm;
            items.push(CheckItem {
                command: "tuneout".into(),
                name: "87Rb 5S₁/₂ F=2 tune-out".into(),
                measured: format!("{to_rb_f2:.4} nm"),
                reference: "790.0324 nm (Leonard 2015)".into(),
                tolerance: "± 0.005 nm".into(),
                pass: (to_rb_f2 - 790.032388).abs() < 0.005,
            });
            let p70 = compute_pair_interaction(&rb, 70, 0, 0.5, 0.5, 0.0, 6.0, 12.0, 4, 2.0, 5);
            items.push(CheckItem {
                command: "pair".into(),
                name: "87Rb 70S₁/₂ C₆".into(),
                measured: format!("{:+.1} GHz·μm⁶", p70.c6_ghz_um6),
                reference: "+858 GHz·μm⁶ (Beguin/ARC)".into(),
                tolerance: "< 3%".into(),
                pass: rel_err(p70.c6_ghz_um6, 858.0) < 0.03,
            });
            let sr = DivalentAtom::new(load_atom("88Sr")?)?;
            let lv16 = sr.level(16, 2, 0, 2.0)?;
            items.push(CheckItem {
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
                    command: "level".into(),
                    name: "87Rb 70S₁/₂ E_bind".into(),
                    measured: format!("{:.4} cm⁻¹", lv_rb70.binding_energy_cm),
                    reference: "24.5417 cm⁻¹ (Mack 2011)".into(),
                    tolerance: "± 0.002 cm⁻¹".into(),
                    pass: (lv_rb70.binding_energy_cm - 24.5417).abs() < 0.002,
                });
                let lv_cs15g = cs.level(15, 4, 4.5);
                items.push(CheckItem {
                    command: "series".into(),
                    name: "133Cs 15G₉/₂ zero-shot".into(),
                    measured: format!("{:.3} cm⁻¹", lv_cs15g.binding_energy_cm),
                    reference: "488.157 cm⁻¹ (Allinson 2025)".into(),
                    tolerance: "± 0.05 cm⁻¹".into(),
                    pass: (lv_cs15g.binding_energy_cm - 488.157).abs() < 0.05,
                });
                let lv_sr16_3 = sr.level(16, 2, 1, 2.0)?;
                items.push(CheckItem {
                    command: "level".into(),
                    name: "88Sr 16 ³D₂ MQDT".into(),
                    measured: format!("{:.4} cm⁻¹", lv_sr16_3.energy_cm),
                    reference: "45350.5239 cm⁻¹ (Vaillant 2024)".into(),
                    tolerance: "± 0.02 cm⁻¹".into(),
                    pass: (lv_sr16_3.energy_cm - 45350.52392).abs() < 0.02,
                });
                let lv_yb26 = yb.level(26, 2, 1, 2.0)?;
                items.push(CheckItem {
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
                    command: "transition".into(),
                    name: "87Rb 5S₁/₂-5P₁/₂ |⟨‖d‖⟩|".into(),
                    measured: format!("{d_rb_d1:.4} e a₀"),
                    reference: "4.231 e a₀ (Steck/Safronova)".into(),
                    tolerance: "< 0.5%".into(),
                    pass: rel_err(d_rb_d1, 4.231) < 0.005,
                });
                let d_rb_d2 = rb.reduced_e1(5, 0, 0.5, 5, 1, 1.5).abs();
                items.push(CheckItem {
                    command: "transition".into(),
                    name: "87Rb 5S₁/₂-5P₃/₂ |⟨‖d‖⟩|".into(),
                    measured: format!("{d_rb_d2:.4} e a₀"),
                    reference: "5.978 e a₀ (Steck/Safronova)".into(),
                    tolerance: "< 0.5%".into(),
                    pass: rel_err(d_rb_d2, 5.978) < 0.005,
                });
                let d_rb_6p = rb.reduced_e1(5, 0, 0.5, 6, 1, 1.5).abs();
                items.push(CheckItem {
                    command: "transition".into(),
                    name: "87Rb 5S₁/₂-6P₃/₂ |⟨‖d‖⟩|".into(),
                    measured: format!("{d_rb_6p:.4} e a₀"),
                    reference: "0.5230 e a₀ (Herold 2012)".into(),
                    tolerance: "< 1.0%".into(),
                    pass: rel_err(d_rb_6p, 0.5230) < 0.01,
                });
                let d_k_d2 = k39.reduced_e1(4, 0, 0.5, 4, 1, 1.5).abs();
                items.push(CheckItem {
                    command: "transition".into(),
                    name: "39K 4S₁/₂-4P₃/₂ |⟨‖d‖⟩|".into(),
                    measured: format!("{d_k_d2:.4} e a₀"),
                    reference: "5.807 e a₀ (Safronova)".into(),
                    tolerance: "< 0.5%".into(),
                    pass: rel_err(d_k_d2, 5.807) < 0.005,
                });
                let d_cs_d2 = cs.reduced_e1(6, 0, 0.5, 6, 1, 1.5).abs();
                items.push(CheckItem {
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
                    command: "pol".into(),
                    name: "133Cs⁺ core RPA α_d".into(),
                    measured: format!("{a_cs:.3} a₀³"),
                    reference: "15.73 a₀³ (Allinson 2025)".into(),
                    tolerance: "± 0.35 a₀³".into(),
                    pass: (a_cs - 15.73).abs() < 0.35,
                });
                let pol_li = li.polarizability(2, 0, 0.5, None, 0.0).alpha_scalar_au;
                items.push(CheckItem {
                    command: "pol".into(),
                    name: "7Li 2S₁/₂ static α₀".into(),
                    measured: format!("{pol_li:.2} a₀³"),
                    reference: "164.2 a₀³ (Miffre 2006)".into(),
                    tolerance: "± 1.5 a₀³".into(),
                    pass: (pol_li - 164.2).abs() < 1.5,
                });
                let pol_na = na.polarizability(3, 0, 0.5, None, 0.0).alpha_scalar_au;
                items.push(CheckItem {
                    command: "pol".into(),
                    name: "23Na 3S₁/₂ static α₀".into(),
                    measured: format!("{pol_na:.2} a₀³"),
                    reference: "162.7 a₀³ (Ekstrom 1995)".into(),
                    tolerance: "± 1.5 a₀³".into(),
                    pass: (pol_na - 162.7).abs() < 1.5,
                });
                let pol_k = k39.polarizability(4, 0, 0.5, None, 0.0).alpha_scalar_au;
                items.push(CheckItem {
                    command: "pol".into(),
                    name: "39K 4S₁/₂ static α₀".into(),
                    measured: format!("{pol_k:.2} a₀³"),
                    reference: "290.6 a₀³ (Holmgren 2010)".into(),
                    tolerance: "± 2.5 a₀³".into(),
                    pass: (pol_k - 290.6).abs() < 2.5,
                });
                let pol_rb = rb.polarizability(5, 0, 0.5, None, 0.0).alpha_scalar_au;
                items.push(CheckItem {
                    command: "pol".into(),
                    name: "87Rb 5S₁/₂ static α₀".into(),
                    measured: format!("{pol_rb:.2} a₀³"),
                    reference: "319.8 a₀³ (Gregoire 2015)".into(),
                    tolerance: "± 2.0 a₀³".into(),
                    pass: (pol_rb - 319.8).abs() < 2.0,
                });
                let pol_cs = cs.polarizability(6, 0, 0.5, None, 0.0).alpha_scalar_au;
                items.push(CheckItem {
                    command: "pol".into(),
                    name: "133Cs 6S₁/₂ static α₀".into(),
                    measured: format!("{pol_cs:.2} a₀³"),
                    reference: "400.8 a₀³ (Gregoire 2015)".into(),
                    tolerance: "± 2.5 a₀³".into(),
                    pass: (pol_cs - 400.8).abs() < 2.5,
                });
                let pol_ryd = rb.polarizability(70, 0, 0.5, None, 1064.0).alpha_scalar_au;
                items.push(CheckItem {
                    command: "pol".into(),
                    name: "87Rb 70S₁/₂ 1064nm tweezer".into(),
                    measured: format!("{pol_ryd:.2} a₀³"),
                    reference: "-536.2 a₀³ (Patenotte 2026)".into(),
                    tolerance: "± 3.0 a₀³".into(),
                    pass: (pol_ryd - (-536.2)).abs() < 3.0,
                });

                // Tune-out and clock magic wavelengths
                let to_rb_f1 = rb.find_tune_out_nm(Some(1.0))?.wavelength_nm;
                items.push(CheckItem {
                    command: "tuneout".into(),
                    name: "87Rb 5S₁/₂ F=1 tune-out".into(),
                    measured: format!("{to_rb_f1:.4} nm"),
                    reference: "790.0186 nm (Schmidt 2016)".into(),
                    tolerance: "± 0.005 nm".into(),
                    pass: (to_rb_f1 - 790.01858).abs() < 0.005,
                });
                let to_k = k39.find_tune_out_nm(None)?.wavelength_nm;
                items.push(CheckItem {
                    command: "tuneout".into(),
                    name: "39K 4S₁/₂ tune-out".into(),
                    measured: format!("{to_k:.4} nm"),
                    reference: "768.971 nm (Holmgren 2012)".into(),
                    tolerance: "± 0.005 nm".into(),
                    pass: (to_k - 768.971).abs() < 0.005,
                });
                let (magic_sr, _) = sr.clock_magic_wavelength_nm()?;
                items.push(CheckItem {
                    command: "tuneout".into(),
                    name: "88Sr ¹S₀-³P₀ clock magic".into(),
                    measured: format!("{magic_sr:.4} nm"),
                    reference: "813.427 nm (Safronova 2013)".into(),
                    tolerance: "± 0.02 nm".into(),
                    pass: (magic_sr - 813.427).abs() < 0.02,
                });
                let (magic_yb, _) = yb.clock_magic_wavelength_nm()?;
                items.push(CheckItem {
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
                    command: "lifetime".into(),
                    name: "133Cs 6P₃/₂ linewidth Γ/2π".into(),
                    measured: format!("{g_cs6p:.3} MHz"),
                    reference: "5.222 MHz (Steck)".into(),
                    tolerance: "< 1.0%".into(),
                    pass: rel_err(g_cs6p, 5.222) < 0.01,
                });
                let lf_rb50 = compute_lifetime(&rb, 50, 0, 0.5, 300.0);
                items.push(CheckItem {
                    command: "lifetime".into(),
                    name: "87Rb 50S₁/₂ τ (300 K)".into(),
                    measured: format!("{:.2} μs", lf_rb50.tau_total_us),
                    reference: "62.43 μs (ARC / Šibalić 2017)".into(),
                    tolerance: "< 1.5%".into(),
                    pass: rel_err(lf_rb50.tau_total_us, 62.432) < 0.015,
                });
                let lf_rb70 = compute_lifetime(&rb, 70, 0, 0.5, 300.0);
                items.push(CheckItem {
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
                    command: "zeeman".into(),
                    name: "87Rb 70S₁/₂ diamag (100 G)".into(),
                    measured: format!("{dia100:.3} MHz"),
                    reference: "49.596 MHz (exact ⟨r²⟩)".into(),
                    tolerance: "< 0.5%".into(),
                    pass: rel_err(dia100, 49.596) < 0.005,
                });
                let tp_blue = compute_two_photon_rabi(
                    &rb,
                    (5, 0, 0.5),
                    (6, 1, 1.5),
                    (70, 0, 0.5),
                    500.0,
                    5.0,
                    20.0,
                    50.0,
                    20.0,
                );
                items.push(CheckItem {
                    command: "rabi".into(),
                    name: "87Rb 5S-6P₃/₂-70S ladder".into(),
                    measured: format!(
                        "{:.3} / {:.2} nm",
                        tp_blue.wavelength1_nm, tp_blue.wavelength2_nm
                    ),
                    reference: "420.298 / 1012.79 nm (NIST)".into(),
                    tolerance: "± 0.05 nm".into(),
                    pass: (tp_blue.wavelength1_nm - 420.298).abs() < 0.02
                        && (tp_blue.wavelength2_nm - 1012.79).abs() < 0.05,
                });

                // Pair interactions: Beguin 2013 D-states, Ravets 2014 Forster C3, Sr 60 1S0
                let p53 = compute_pair_interaction(&rb, 53, 2, 1.5, 1.5, 0.0, 4.0, 8.0, 3, 2.0, 5);
                items.push(CheckItem {
                    command: "pair".into(),
                    name: "87Rb 53D₃/₂ |C₆| (θ=0°)".into(),
                    measured: format!("{:.2} GHz·μm⁶", p53.c6_ghz_um6.abs()),
                    reference: "16.9 GHz·μm⁶ th (Beguin 2013)".into(),
                    tolerance: "< 5%".into(),
                    pass: rel_err(p53.c6_ghz_um6.abs(), 16.9) < 0.05,
                });
                let p62 = compute_pair_interaction(&rb, 62, 2, 1.5, 1.5, 0.0, 5.0, 10.0, 3, 2.0, 5);
                items.push(CheckItem {
                    command: "pair".into(),
                    name: "87Rb 62D₃/₂ |C₆| (θ=0°)".into(),
                    measured: format!("{:.1} GHz·μm⁶", p62.c6_ghz_um6.abs()),
                    reference: "766 GHz·μm⁶ th (Beguin 2013)".into(),
                    tolerance: "< 3%".into(),
                    pass: rel_err(p62.c6_ghz_um6.abs(), 766.0) < 0.03,
                });
                let p82 = compute_pair_interaction(&rb, 82, 2, 1.5, 1.5, 0.0, 8.0, 14.0, 3, 2.0, 5);
                items.push(CheckItem {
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
                    command: "pair".into(),
                    name: "87Rb 59D₃/₂ Forster C₃".into(),
                    measured: format!("{c3_59d:.3} GHz·μm³"),
                    reference: "2.54 GHz·μm³ th (Ravets 2014)".into(),
                    tolerance: "< 3%".into(),
                    pass: rel_err(c3_59d, 2.54) < 0.03,
                });
                let c6_sr60 = sr.pair_c6_1s0(60)?;
                items.push(CheckItem {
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
                    command: "transition".into(),
                    name: "1H 1S-3D exact E2 ⟨r²⟩".into(),
                    measured: format!("{:.2e}", rel_err(h_e2_rad.abs(), h_e2_exact)),
                    reference: "81√30/256 (exact)".into(),
                    tolerance: "< 1e-6".into(),
                    pass: rel_err(h_e2_rad.abs(), h_e2_exact) < 1.0e-6,
                });
                let q_rb_5s4d = rb.reduced_e2(5, 0, 0.5, 4, 2, 2.5).abs();
                items.push(CheckItem {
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
                    command: "pair".into(),
                    name: "87Rb 70S B=10G asymptote".into(),
                    measured: format!("{:+.3} MHz", p70_b.asymptotic_field_shift_mhz),
                    reference: format!("{:+.3} MHz (2× single Zeeman)", 2.0 * zm10),
                    tolerance: "< 0.05%".into(),
                    pass: rel_err(p70_b.asymptotic_field_shift_mhz, 2.0 * zm10) < 5.0e-4,
                });
                let p_rbcs_70 = compute_pair_interaction_ext(&PairConfig {
                    atom1: &rb,
                    state1: (70, 0, 0.5, 0.5),
                    atom2: &cs,
                    state2: (70, 0, 0.5, 0.5),
                    theta_deg: 0.0,
                    e_field_v_cm: 0.0,
                    b_field_gauss: 0.0,
                    multipole_order: 3,
                    r_min_um: 6.0,
                    r_max_um: 12.0,
                    steps: 3,
                    omega_mhz: 2.0,
                    dn_cut: 5,
                });
                items.push(CheckItem {
                    command: "pair".into(),
                    name: "87Rb 70S + 133Cs 70S C₆".into(),
                    measured: format!("{:+.1} GHz·μm⁶", p_rbcs_70.c6_ghz_um6),
                    reference: "+1127.3 GHz·μm⁶ (Beterov/ARC)".into(),
                    tolerance: "< 3%".into(),
                    pass: rel_err(p_rbcs_70.c6_ghz_um6, 1127.3) < 0.03,
                });
                let p_rbcs_68 = compute_pair_interaction_ext(&PairConfig {
                    atom1: &rb,
                    state1: (68, 0, 0.5, 0.5),
                    atom2: &cs,
                    state2: (71, 0, 0.5, 0.5),
                    theta_deg: 0.0,
                    e_field_v_cm: 0.0,
                    b_field_gauss: 0.0,
                    multipole_order: 3,
                    r_min_um: 6.0,
                    r_max_um: 12.0,
                    steps: 3,
                    omega_mhz: 2.0,
                    dn_cut: 5,
                });
                items.push(CheckItem {
                    command: "pair".into(),
                    name: "87Rb 68S + 133Cs 71S C₆".into(),
                    measured: format!("{:+.1} GHz·μm⁶", p_rbcs_68.c6_ghz_um6),
                    reference: "-1788.4 GHz·μm⁶ (Beterov/ARC)".into(),
                    tolerance: "< 3%".into(),
                    pass: rel_err(p_rbcs_68.c6_ghz_um6, -1788.4) < 0.03,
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
                    command: "pair".into(),
                    name: "87Rb 53D₃/₂ order-5 V(4μm)".into(),
                    measured: format!("{v4_m5:+.3} MHz (C₅={:+.3})", p53_m5.c5_ghz_um5),
                    reference: "-3.476 MHz (PairInteraction v2)".into(),
                    tolerance: "< 5%".into(),
                    pass: p53_m5.c5_ghz_um5 > 0.15
                        && p53_m5.c8_ghz_um8 < -2.0
                        && rel_err(v4_m5, -3.476) < 0.05,
                });

                // Milestone M2 benchmarks: divalent parity (#5) and 171Yb / 87Sr FJ hyperfine MQDT (#6)
                let lf_sr61 = sr.compute_lifetime(61, 0, 1, 1.0, 300.0)?;
                items.push(CheckItem {
                    command: "lifetime".into(),
                    name: "88Sr 61 ³S₁ τ (300 K)".into(),
                    measured: format!("{:.2} μs", lf_sr61.tau_total_us),
                    reference: "96.5 μs (Madjarov 2020)".into(),
                    tolerance: "< 8%".into(),
                    pass: rel_err(lf_sr61.tau_total_us, 96.5) < 0.08,
                });
                let zm_sr16 = sr.compute_zeeman_map(16, 2, 0, 2.0, 2.0, 0.0, 50.0, 3, 1)?;
                items.push(CheckItem {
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
                    command: "zeeman".into(),
                    name: "174Yb 30 ¹D₂ perturbed g_J".into(),
                    measured: format!("{:.4}", lv_yb30.lande_gj),
                    reference: "1.0230 (Peper/PairInt v2)".into(),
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
                    command: "pair".into(),
                    name: "171Yb 54.28 F=1/2 C₆ (90°)".into(),
                    measured: format!("{:+.2} GHz·μm⁶", p_yb54.c6_ghz_um6),
                    reference: "+34.0 ± 3.0 (Peper 2025 Fig.6)".into(),
                    tolerance: "≤ 1.5σ".into(),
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
                    command: "forster".into(),
                    name: "171Yb 54.56 F=3/2 Forster".into(),
                    measured: format!("{d_yb54:.2} MHz"),
                    reference: "3.0 ± 2.0 MHz (Peper Fig.7)".into(),
                    tolerance: "≤ 1.5σ".into(),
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
                    command: "series".into(),
                    name: "87Sr 5s50s F=9/2-11/2 split".into(),
                    measured: format!("{split_50_ghz:+.3} GHz"),
                    reference: "+1.89 GHz (Ding 2018 MQDT)".into(),
                    tolerance: "± 0.05 GHz".into(),
                    pass: (split_50_ghz - 1.891).abs() < 0.05,
                });

                // Milestone M3 benchmarks: 1H exact, Z_net=2 He+ Seaton, 40Ca+, 88Sr+, and --ab-initio-z (#1)
                let h1 = AlkaliAtom::new_with_cache(load_atom("1H")?, None)?;
                let pol_h = h1.polarizability(1, 0, 0.5, None, 0.0);
                let err_h = (pol_h.alpha_scalar_au - 4.5).abs();
                items.push(CheckItem {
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
                    command: "tuneout".into(),
                    name: "88Sr ab initio CI+RPA magic".into(),
                    measured: format!("{sr_zs:.2} / {sr_cal:.2} nm"),
                    reference: "813.428 nm (Ye 2008 / Saf 2013)".into(),
                    tolerance: "<0.5% zs / 2nm".into(),
                    pass: rel_err(sr_zs, 813.428) < 0.005
                        && (sr_cal - 813.428).abs() < 2.0
                        && rel_err(sr_ci.alpha0_1s0_au, 197.2) < 0.02,
                });
            }

            if cli.json {
                println!("{}", serde_json::to_string_pretty(&items)?);
            } else {
                let n_pass = items.iter().filter(|i| i.pass).count();
                println!(
                    "Built-in physics verification ({}/{}, {})",
                    n_pass,
                    items.len(),
                    if *all {
                        "full user-case suite"
                    } else {
                        "core suite; pass --all for full suite"
                    }
                );
                println!("────────────────────────────────────────────────────────────────────────────────────────────");
                println!(
                    "  {:<10} {:<29} {:<20} {:<32} {:<6}",
                    "command", "check", "measured", "reference", "status"
                );
                for it in &items {
                    println!(
                        "  {:<10} {:<29} {:<20} {:<32} {:<6}",
                        it.command,
                        it.name,
                        it.measured,
                        it.reference,
                        if it.pass { "PASS" } else { "FAIL" }
                    );
                }
            }
            if items.iter().any(|it| !it.pass) {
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
            frozen_core,
            ccsdpt,
            bloch_qdt,
            direct_cc,
            ccsdt,
            l_cc,
            bloch_mqdt,
        } => {
            ensure!(*z >= 1, "--z must be >= 1, got {z}");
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
                    println!("{}", serde_json::to_string_pretty(&out)?);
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
                        #[serde(flatten)]
                        result: &'a fugu::DivalentClock4cResult,
                        build_time_s: f64,
                        solve_time_s: f64,
                    }
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&Clock4cJson {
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
                df_cfg.r_max = *r_max;
                df_cfg.n_spans = *n_spans;
                df_cfg.order_k = (*l_max + 3).max(7);
                df_cfg.n_gauss = df_cfg.order_k + 2;
                df_cfg.l_max = *l_max;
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
                let rpa0 = Rpa4cSolution::solve(&df, 1, 0.0);
                let mut cc_cfg = Tier1CcsdptConfig::default();
                if *n_virt != 20 {
                    cc_cfg.n_virt_cc = *n_virt;
                }
                let t1 = std::time::Instant::now();
                let sum = run_tier1_monovalent_ccsdpt_with_rpa(&df, &rpa0, &cc_cfg);
                let cc_s = t1.elapsed().as_secs_f64();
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
                    rpa_converged: rpa0.converged,
                    ccsd_converged: sum.ccsd_converged,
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
                    s_state: sum.s_state,
                    p1_state: sum.p1_state,
                    p3_state: sum.p3_state,
                    df_time_s: df_s,
                    ccsdpt_time_s: cc_s,
                };
                if cli.json {
                    println!("{}", serde_json::to_string_pretty(&out)?);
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
                println!("{}", serde_json::to_string_pretty(&out)?);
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
        Commands::Molecule {
            species,
            state,
            perturber,
            a_s0,
            no_p_wave,
            r_min_a0,
            r_max_a0,
            steps,
            dn,
            no_greens_function,
        } => {
            let data = load_atom(species)?;
            let pert_name = perturber.as_deref().unwrap_or(&data.species);
            let pert_data = load_atom(pert_name)?;
            let mut scatt = fugu::ScatteringParams::for_species(pert_name)?;
            if let Some(a0) = a_s0 {
                scatt.a_s0_au = *a0;
            }
            let mut cfg = fugu::MoleculeConfig::new(scatt);
            cfg.include_p_wave = !*no_p_wave;
            cfg.r_min_a0 = *r_min_a0;
            cfg.r_max_a0 = *r_max_a0;
            cfg.steps = *steps;
            cfg.dn = *dn;
            cfg.use_greens_function = !*no_greens_function;

            let sp = StateSpec::parse(state)?;
            let res = if data.is_one_valence() {
                let atom = AlkaliAtom::new_with_cache(data, cache.as_deref())?;
                fugu::compute_alkali_rydberg_molecule(
                    &atom,
                    (sp.n, sp.l, sp.j),
                    pert_data.mass_amu.value,
                    &cfg,
                )?
            } else {
                let atom = DivalentAtom::new(data)?;
                fugu::compute_divalent_rydberg_molecule(
                    &atom,
                    (sp.n, sp.l, sp.s.round() as usize, sp.j),
                    pert_data.mass_amu.value,
                    &cfg,
                )?
            };
            if cli.json {
                println!("{}", serde_json::to_string_pretty(&res)?);
            } else {
                println!(
                    "Sub-Le-Roy Fermi-Omont Rydberg Molecule {}({}) + {}(ground)",
                    res.rydberg_species, res.state, res.perturber_species
                );
                println!("──────────────────────────────────────────────────────────────────────");
                println!(
                    "  nu_eff             {:.4}   (outer turning point {:.0} a0 = {:.3} um; R_LR = {:.3} um)",
                    res.nu_eff, res.outer_turning_point_a0, res.outer_turning_point_um, res.le_roy_radius_um
                );
                println!(
                    "  scattering         a_s(0) = {:.2} a0, alpha_0 = {:.1} a0^3, p-wave = {}",
                    res.scattering.a_s0_au, res.scattering.alpha_pert_au, res.include_p_wave
                );
                println!(
                    "  target well        {:+.3} MHz at R = {:.1} a0   (basis = {})",
                    res.target_well_depth_mhz, res.target_well_r_a0, res.basis_size
                );
                println!(
                    "  trilobite well     {:+.3} GHz   (max permanent dipole = {:.1} Debye)",
                    res.trilobite_well_depth_ghz, res.trilobite_max_dipole_debye
                );
                if !res.vibrational_states.is_empty() {
                    println!("\nBound vibrational states");
                    println!(
                        "  {:>4}  {:>14}  {:>12}  {:>12}",
                        "v", "E_v [MHz]", "<R> [a0]", "rms [a0]"
                    );
                    for vb in &res.vibrational_states {
                        println!(
                            "  {:>4}  {:>+14.3}  {:>12.1}  {:>12.1}",
                            vb.v, vb.binding_energy_mhz, vb.mean_r_a0, vb.rms_width_a0
                        );
                    }
                }
            }
        }
        Commands::Surface { species, material, state, z_min, z_max, steps } => {
            let data = load_atom(species)?;
            let mat = fugu::SurfaceMaterial::parse(material)?;
            let res = if data.is_one_valence() {
                let atom = AlkaliAtom::new_with_cache(data, cache.as_deref())?;
                fugu::compute_alkali_ground_surface_cp(&atom, mat, *z_min, *z_max, *steps)?
            } else {
                let atom = DivalentAtom::new(data)?;
                let is_3p0 =
                    state.eq_ignore_ascii_case("3p0") || state.eq_ignore_ascii_case("clock");
                fugu::compute_divalent_clock_surface_cp(&atom, is_3p0, mat, *z_min, *z_max, *steps)?
            };
            if cli.json {
                println!("{}", serde_json::to_string_pretty(&res)?);
            } else {
                println!(
                    "Planar Casimir-Polder Potential {}({}) above {}",
                    res.species, res.state, res.material
                );
                println!("──────────────────────────────────────────────────────────────────────");
                println!(
                    "  static alpha_0     {:.2} a0^3   (crossover z = C4/C3 = {:.3} um)",
                    res.alpha0_au, res.crossover_um
                );
                println!(
                    "  non-retarded C3    {:.4} kHz um^3   ({:.4} E_h a0^3)",
                    res.c3_khz_um3, res.c3_au
                );
                println!(
                    "  retarded C4        {:.5} kHz um^4   ({:.2} E_h a0^4)",
                    res.c4_khz_um4, res.c4_au
                );
                println!(
                    "\n  {:>9}  {:>14}  {:>14}  {:>14}  {:>7}",
                    "z [um]", "U_CP [kHz]", "-C3/z^3 [kHz]", "-C4/z^4 [kHz]", "p_eff"
                );
                for pt in &res.curve {
                    println!(
                        "  {:>9.4}  {:>+14.4}  {:>+14.4}  {:>+14.4}  {:>7.2}",
                        pt.z_um, pt.u_cp_khz, pt.u_vdw_khz, pt.u_ret_khz, pt.eff_exponent
                    );
                }
            }
        }
    }
    Ok(())
}
