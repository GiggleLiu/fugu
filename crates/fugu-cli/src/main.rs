//! Command-line interface for `fugu`.

use std::path::PathBuf;

use anyhow::{bail, ensure, Result};
use clap::{CommandFactory, Parser, Subcommand, ValueEnum};
use serde::Serialize;

use fugu::core_df::default_cache_dir;
use fugu::{load_atom, load_atom_file, DcbConfig, Method, StateSpec};
use fugu_cli::datasheet;

mod commands;
mod isotope_fit;
mod transition;

#[derive(ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AbInitioMode {
    Zora,
    Dcb,
    Ccsdpt,
}

impl Cli {
    fn resolve_inputs(&mut self) -> Result<()> {
        ensure!(
            self.atom_file.is_none() || self.ab_initio_z.is_none(),
            "--atom-file and --ab-initio-z select different atom sources"
        );
        if matches!(self.command, Commands::Solve { .. }) {
            ensure!(
                self.atom_file.is_none() && self.ab_initio_z.is_none(),
                "solve reads species from --problem, omit --atom-file and --ab-initio-z"
            );
        }
        if matches!(self.command, Commands::Lab { .. }) {
            ensure!(
                self.atom_file.is_none() && self.ab_initio_z.is_none(),
                "lab reads its system from --problem, omit --atom-file and --ab-initio-z"
            );
        }
        if matches!(self.command, Commands::Dcb { .. } | Commands::Ritz { .. }) {
            ensure!(
                self.ab_initio_z.is_none(),
                "use --z instead of --ab-initio-z for dcb and ritz"
            );
            ensure!(
                self.atom_file.is_none()
                    || matches!(self.command, Commands::Dcb { atom: Some(_), .. }),
                "--atom-file requires dcb --divalent-e1 --atom for catalog matching"
            );
        }
        for (selected, mode) in
            [(self.ab_initio_dcb, AbInitioMode::Dcb), (self.ab_initio_ccsdpt, AbInitioMode::Ccsdpt)]
        {
            if selected {
                ensure!(
                    self.ab_initio_mode.is_none_or(|explicit| explicit == mode),
                    "conflicting ab initio methods, select one of zora, dcb or ccsdpt"
                );
                self.ab_initio_mode = Some(mode);
            }
        }
        ensure!(
            self.ab_initio_mode.is_none() || self.ab_initio_z.is_some(),
            "ab initio method selection requires --ab-initio-z"
        );
        Ok(())
    }
}

const CONTRACT_VERSION: &str = "0.6.0";

#[derive(Parser, Debug)]
#[command(
    name = "fugu",
    version,
    about = "Relativistic atomic structure and Rydberg-array calculator for neutral atoms and trapped ions"
)]
pub(crate) struct Cli {
    /// Emit machine-readable JSON instead of formatted terminal tables
    #[arg(long, global = true)]
    pub(crate) json: bool,

    /// Disable disk caching of converged relativistic atomic cores
    #[arg(long, global = true)]
    pub(crate) no_cache: bool,

    /// Load species parameters from an external atom JSON file instead of the built-in catalog
    #[arg(long, global = true)]
    pub(crate) atom_file: Option<PathBuf>,

    /// Run zero-catalog ab initio ZORA DFCP + j-subshell RPA solver for arbitrary atomic number Z
    #[arg(long, global = true)]
    pub(crate) ab_initio_z: Option<u32>,

    /// Ab initio solver method for --ab-initio-z: `zora` (default), `dcb` (4c Bloch-QDT), or `ccsdpt` (4c CBS-EA-CCSD(T))
    #[arg(long, global = true, value_enum)]
    pub(crate) ab_initio_mode: Option<AbInitioMode>,

    /// Alias for `--ab-initio-mode dcb` (4-component DCB+QED+Dirac-Bloch QDT)
    #[arg(long, global = true)]
    pub(crate) ab_initio_dcb: bool,

    /// Alias for `--ab-initio-mode ccsdpt` (4c DCB+QED+Dirac-Bloch QDT calibrated ab initio with CBS-EA-CCSD(T))
    #[arg(long, global = true)]
    pub(crate) ab_initio_ccsdpt: bool,

    /// Atomic mass in u used with --ab-initio-z (defaults to standard mass estimate for Z)
    #[arg(long, global = true)]
    pub(crate) mass: Option<f64>,

    /// Ionic charge used with --ab-initio-z: 0 for neutral (Z_net=1), 1 for singly charged ion (Z_net=2)
    #[arg(long, global = true, default_value_t = 0)]
    pub(crate) charge: u32,

    /// Comma-delimited isotope-shift row IDs. Withhold their full measurement groups.
    #[arg(long, global = true, value_delimiter = ',')]
    holdout: Vec<String>,

    #[command(subcommand)]
    pub(crate) command: Commands,
}

#[derive(Subcommand, Debug)]
pub(crate) enum Commands {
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
        /// Add leading point-nucleus recoil and one-loop bound-state QED for light one-electron levels
        #[arg(long)]
        bound_qed: bool,
    },
    /// Compute magnetic-dipole and electric-quadrupole hyperfine constants for a one-valence state
    Hyperfine {
        /// Isotope and optional ionic charge (e.g. 87Rb or 43Ca+)
        species: String,
        /// Fine-structure state (e.g. 5S1/2)
        state: String,
        /// Automatically resolve the built-in anchor and Ritz series when outside the radial box
        #[arg(long)]
        auto_qdt: bool,
        /// Localized ab initio anchor state in the same (l, j) channel for explicit QDT scaling (e.g. 7S1/2)
        #[arg(long)]
        qdt_anchor: Option<String>,
        /// Comma-separated explicit Ritz quantum-defect coefficients δ₀,δ₂,δ₄,... used with --qdt-anchor
        #[arg(long, allow_hyphen_values = true)]
        ritz_mu: Option<String>,
        /// Ritz series denominator convention used with --ritz-mu: `iterative` (default, n-δ(n)) or `fixed` (n-δ₀)
        #[arg(long)]
        ritz_convention: Option<String>,
        /// Explicit effective quantum number ν₀ of --qdt-anchor (alternative to --ritz-mu)
        #[arg(long)]
        anchor_nu: Option<f64>,
        /// Explicit effective quantum number ν of <state> (alternative to --ritz-mu)
        #[arg(long)]
        target_nu: Option<f64>,
        /// Explicit normalization derivative (dν/dn)₀ of --qdt-anchor (defaults to 1.0 with --anchor-nu/--target-nu)
        #[arg(long)]
        anchor_dnu_dn: Option<f64>,
        /// Explicit normalization derivative dν/dn of <state> (defaults to 1.0 with --anchor-nu/--target-nu)
        #[arg(long)]
        target_dnu_dn: Option<f64>,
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
        /// Export only deduplicated one-valence relativistic core JSON files for browser WASM
        #[arg(long)]
        cores_only: bool,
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
        /// Maximum orbital angular momentum included in Stark manifold (defaults to max(4, l + 1))
        #[arg(long)]
        l_max: Option<usize>,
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
        /// Disable the static Breit interaction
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
        /// Run nonlinear CCSD atomic properties with automatic EA/EE sector selection
        #[arg(long, conflicts_with_all = ["df_only", "ccsdpt", "divalent_clock", "frozen_core", "bloch_qdt", "bloch_mqdt"])]
        cc: bool,
        /// Disable finite-nuclear-mass recoil in the coupled-cluster Hamiltonian
        #[arg(long, requires = "cc")]
        no_recoil: bool,
        /// Use double-electron-attachment DEA-EOM-CCSD (2p + 3p1h on X^2+ core) for divalent atoms (triples are unsupported)
        #[arg(long, requires = "cc", conflicts_with_all = ["c6", "triples"])]
        dea: bool,
        /// Nuclear spin I for the signed magnetic hyperfine constant
        #[arg(long, requires_all = ["cc", "nuclear_mu"])]
        nuclear_spin: Option<f64>,
        /// Magnetic moment in nuclear magnetons
        #[arg(long, requires_all = ["cc", "nuclear_spin"], allow_negative_numbers = true)]
        nuclear_mu: Option<f64>,
        /// Electric quadrupole moment in barns
        #[arg(long, requires = "cc", allow_negative_numbers = true)]
        nuclear_q: Option<f64>,
        /// Include connected triples in CC mode (`EA-EOM-CCSDT` for EA, perturbative for EE)
        #[arg(long, requires = "cc")]
        triples: bool,
        /// Number of outermost complete `(n, l)` closed core shells correlated with `EA-EOM-CCSDT` triples (positive values capped at 14 electrons, always keeping the outermost shell; `0` = all active core shells; effective shells are reported in `CcReport`)
        #[arg(long, default_value_t = 3, requires = "triples")]
        triples_core_nl: usize,
        /// Active-space l_max override for composite focal-point EA CCSD(big) + ΔCCSDT(act)
        #[arg(long, requires = "triples")]
        triples_l_max: Option<usize>,
        /// Active-space n_virt override for composite focal-point EA CCSD(big) + ΔCCSDT(act)
        #[arg(long, requires = "triples")]
        triples_n_virt: Option<usize>,
        /// Active-space core energy cutoff (Ha) override for composite focal-point EA CCSD(big) + ΔCCSDT(act)
        #[arg(long, allow_hyphen_values = true, requires = "triples")]
        triples_core_min_ha: Option<f64>,
        /// Per-kappa active virtual orbital cap for projected EA-EOM-CCSDT triples (retains full SD virtual space)
        #[arg(long, requires = "triples")]
        triples_virt_per_kappa: Option<usize>,
        /// Angular-momentum ceiling l <= triples_virt_l_max for projected EA-EOM-CCSDT triples (0 = s-wave only)
        #[arg(long, requires = "triples")]
        triples_virt_l_max: Option<usize>,
        /// Extrapolate correlated CC energies to the CBS limit via two-point (l + 1/2)^{-3} from (l_max - 1, l_max)
        #[arg(long, requires = "cc", conflicts_with_all = ["c6"])]
        cbs: bool,
        /// Skip static polarizability calculations in CC mode
        #[arg(long, requires = "cc")]
        no_pol: bool,
        /// Use fixed core amplitudes for one-valence EA-EOM-CCSD moments and transition rates
        #[arg(long, requires = "cc")]
        no_relaxed: bool,
        /// Maximum orbital angular momentum l_max for DKB basis and LCCSD (2 for --cc --c6, 3 for --cc, 4 for --cc --dea)
        #[arg(long, default_value_t = DcbConfig::COMMAND_L_MAX,
            default_value_if("ccsdpt", "true", "4"),
            default_value_if("c6", "true", "2"),
            default_value_if("dea", "true", "4"),
            default_value_if("cc", "true", "3"),
            default_value_if("divalent_e1", "true", "4"))]
        l_max: usize,
        /// Number of sinh B-spline knot spans
        #[arg(long, default_value_t = DcbConfig::COMMAND_N_SPANS, default_value_if("divalent_e1", "true", "32"))]
        n_spans: usize,
        /// Number of virtual orbitals per kappa in the active space (12 for --cc --c6)
        #[arg(long, default_value_t = DcbConfig::COMMAND_N_VIRT,
            default_value_if("ccsdpt", "true", "20"),
            default_value_if("c6", "true", "12"),
            default_value_if("cc", "true", "4"))]
        n_virt: usize,
        /// Cavity radius in Bohr (45 by default, or 40 for EA CC and 30 for EE CC)
        #[arg(
            long,
            default_value = "45.0",
            default_value_if("cc", "true", None),
            default_value_if("divalent_e1", "true", "40"),
            allow_negative_numbers = true
        )]
        r_max: Option<f64>,
        /// Minimum correlated core orbital energy in Ha (0.0 correlates all core shells)
        #[arg(long, default_value_t = DcbConfig::COMMAND_CORE_MIN_HA, default_value_if("cc", "true", "-5.0"), allow_hyphen_values = true)]
        core_min_ha: f64,
        /// Run 4c relativistic divalent clock solver (`V^{N-2}` CI + Sigma_1^(inf) + Sigma_2^(RPA) + 4c RPA + open-core 3p1h)
        #[arg(long)]
        divalent_clock: bool,
        /// Compute the four-component low-lying two-valence E1 table
        #[arg(long, requires = "mass_number", conflicts_with_all = ["cc", "divalent_clock", "ccsdpt", "bloch_qdt", "bloch_mqdt", "df_only", "frozen_core", "no_qed", "no_breit", "gaunt_only", "ion_charge", "qed_model", "core_min_ha", "n_virt"])]
        divalent_e1: bool,
        /// Match DEA-EOM-CCSD roots to this isotope's catalog and include measured-frequency E1 rates
        #[arg(long, requires = "divalent_e1")]
        atom: Option<String>,
        /// Maximum retained virtual natural orbitals per kappa (l <= 2) in the low-lying E1 table
        #[arg(long, requires = "divalent_e1")]
        n_orb: Option<usize>,
        /// Keep shallow core shells frozen in `--divalent-clock` mode (ablation against open-core `2v + 3p1h`)
        #[arg(long)]
        frozen_core: bool,
        /// Use focal nonlinear `CBS-EA-CCSD(T)` triples (with all-order Brueckner + full-core 4c RPA dipoles, or as ab initio calibration for `--bloch-qdt`/`--bloch-mqdt`)
        #[arg(long, conflicts_with = "df_only")]
        ccsdpt: bool,
        /// Homonuclear ground C6 in atomic units. Use --cc for experimental closed-shell CCSD response, or --ccsdpt for TDHF-RPA.
        #[arg(long, conflicts_with_all = ["divalent_clock", "bloch_qdt", "bloch_mqdt", "no_pol", "triples", "nuclear_spin", "nuclear_q", "no_relaxed"])]
        c6: bool,
        /// Lower the --cc --c6 wall-clock limit (default 300000 ms, including setup)
        #[arg(long, requires_all = ["cc", "c6"], value_parser = clap::value_parser!(u64).range(1..=300000))]
        c6_timeout_ms: Option<u64>,
        /// Lower the --cc --c6 estimated workspace budget (default 512 MiB)
        #[arg(long, requires_all = ["cc", "c6"], value_parser = clap::value_parser!(u64).range(1..=512))]
        c6_memory_mib: Option<u64>,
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
    /// Simulate a resolved clock transition under laser pulses, fields, noise and loss
    Lab {
        /// Path to the JSON LabProblem file
        #[arg(long)]
        problem: PathBuf,
    },
    /// Time-domain 1-2 atom Schrödinger or Lindblad laser pulse dynamics simulator
    Pulse {
        /// Isotope name (e.g. 87Rb, 87Sr); omitted when using --pulse-json
        species: Option<String>,
        /// Lower single-atom state (e.g. 5S1/2, 5_1S0)
        lower: Option<String>,
        /// Upper single-atom state (e.g. 5P3/2, 70S1/2, 5_3P0)
        upper: Option<String>,
        /// Number of atoms (1 or 2)
        #[arg(long, default_value_t = 1)]
        atoms: usize,
        /// Interatomic separation R in um for 2-atom Rydberg interaction V(R)
        #[arg(long)]
        r: Option<f64>,
        /// Explicit two-atom interaction shift V_rr/h in MHz (overrides pair solver)
        #[arg(long, allow_hyphen_values = true)]
        v_rr: Option<f64>,
        /// Peak Rabi frequency Omega / (2 pi) in MHz
        #[arg(long)]
        omega: Option<f64>,
        /// Laser intensity in W/cm^2 (alternative to --omega)
        #[arg(long)]
        intensity: Option<f64>,
        /// Static upper-state detuning Delta / (2 pi) in MHz
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
        detuning: f64,
        /// Linear frequency chirp in MHz / us
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
        chirp: f64,
        /// Initial optical phase in radians
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
        phase: f64,
        /// Relative phase of the second Ramsey pulse in radians
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
        phase2: f64,
        /// Pulse envelope: square, gaussian, blackman, or sin2
        #[arg(long, default_value = "square")]
        envelope: String,
        /// Pulse duration in us (per pulse for Ramsey; ignored for CZ)
        #[arg(long, default_value_t = 1.0)]
        duration: f64,
        /// Sequence preset: single, ramsey, or cz
        #[arg(long, default_value = "single")]
        sequence: String,
        /// Free-evolution wait time in us for --sequence ramsey
        #[arg(long)]
        wait: Option<f64>,
        /// Include spontaneous and BBR decay from compute_lifetime
        #[arg(long)]
        decay: bool,
        /// Blackbody temperature in K when --decay is enabled
        #[arg(long, default_value_t = 300.0)]
        temp: f64,
        /// Pure dephasing rate gamma_phi in us^-1 (T2* = 1 / gamma_phi)
        #[arg(long, default_value_t = 0.0)]
        dephasing: f64,
        /// Explicit upper-state leakage rate in us^-1 (overrides lifetime lookup)
        #[arg(long)]
        gamma_decay: Option<f64>,
        /// Number of output time samples (>= 2)
        #[arg(long, default_value_t = 101)]
        samples: usize,
        /// Propagator mode: auto, schrodinger, or lindblad
        #[arg(long, default_value = "auto")]
        mode: String,
        /// Path to a custom PulseProblem JSON schedule
        #[arg(long)]
        pulse_json: Option<PathBuf>,
    },
    /// Emit machine-readable CLI contract metadata for manual generation
    Reference,
}

#[derive(Subcommand, Debug)]
pub(crate) enum AtomAction {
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

pub(crate) fn default_mass_for_z(z: u32) -> f64 {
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

pub(crate) fn load_species(cli: &Cli, species: Option<&str>) -> Result<fugu::AtomData> {
    if let Some(z) = cli.ab_initio_z {
        let m = cli.mass.unwrap_or_else(|| default_mass_for_z(z));
        let a_est = Some(m.round().max(1.0) as u32);
        match cli.ab_initio_mode.unwrap_or(AbInitioMode::Zora) {
            AbInitioMode::Dcb => fugu::AtomData::ab_initio_dcb(z, a_est, m, cli.charge, false),
            AbInitioMode::Ccsdpt => fugu::AtomData::ab_initio_dcb(z, a_est, m, cli.charge, true),
            AbInitioMode::Zora => fugu::AtomData::ab_initio(z, m, cli.charge),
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

pub(crate) fn resolve_species_and_state(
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

fn main() -> Result<()> {
    let mut cli = Cli::parse();
    cli.resolve_inputs()?;
    let cache = cache_dir_for(&cli);

    match &cli.command {
        Commands::Reference => {
            println!("{}", serde_json::to_string_pretty(&build_reference())?);
            Ok(())
        }
        Commands::Atom { .. }
        | Commands::Level { .. }
        | Commands::Series { .. }
        | Commands::Transition(_)
        | Commands::Hyperfine { .. }
        | Commands::FitIsotopeShifts { .. }
        | Commands::Lifetime { .. }
        | Commands::Cooling { .. }
        | Commands::BreitRabi { .. }
        | Commands::CatalogExport { .. }
        | Commands::FitMqdt { .. } => commands::spectroscopy::run(&cli, cache),
        Commands::Pol { .. }
        | Commands::Tuneout { .. }
        | Commands::Stark { .. }
        | Commands::Zeeman { .. } => commands::fields::run(&cli, cache),
        Commands::Pair { .. } | Commands::Forster { .. } => commands::pair::run(&cli, cache),
        Commands::Lab { problem } => commands::lab::run(problem, cli.json),
        Commands::Pulse { .. } => commands::pulse::run(&cli, cache),
        Commands::Dcb { .. } | Commands::Ritz { .. } | Commands::Solve { .. } => {
            commands::dcb::run(&cli)
        }
        Commands::Verify { .. } => commands::verify::run(&cli, cache),
    }
}

#[cfg(test)]
#[path = "unit_tests/main.rs"]
mod tests;
