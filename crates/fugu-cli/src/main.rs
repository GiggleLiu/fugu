//! Command-line interface for `fugu`.

use std::path::PathBuf;

use anyhow::{bail, Result};
use clap::{CommandFactory, Parser, Subcommand};
use serde::Serialize;

use fugu::constants::{l_letter, omega_au_to_wavelength_nm, CM_TO_GHZ, HA_TO_GHZ};
use fugu::core_df::default_cache_dir;
use fugu::fedvr::FeDvr;
use fugu::seaton::SeatonInterpolator;
use fugu::{
    clausius_mossotti, compute_lifetime, compute_pair_interaction, compute_stark_map,
    compute_two_photon_rabi, compute_zeeman_map, list_atoms, load_atom, load_atom_file, AlkaliAtom,
    DivalentAtom, StateSpec,
};

const CONTRACT_VERSION: &str = "0.1.0";

#[derive(Parser, Debug)]
#[command(
    name = "fugu",
    version,
    about = "Relativistic atomic structure and Rydberg-array calculator for alkali and alkaline-earth atoms"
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
        /// Isotope name (e.g. 87Rb, 133Cs, 39K, 88Sr, 174Yb)
        species: String,
        /// State label (e.g. 70S1/2, 53D3/2, 15_1D2, 60_1S0)
        state: String,
        /// Use pure ab initio ZORA DFCP eigenvalues for low-n alkali states instead of calibrated anchors
        #[arg(long)]
        ab_initio: bool,
    },
    /// Tabulate a Rydberg series over principal quantum numbers n_min..=n_max
    Series {
        /// Isotope name
        species: String,
        /// Orbital angular momentum l (0=S, 1=P, 2=D, 3=F, 4=G)
        #[arg(long)]
        l: usize,
        /// Total electronic angular momentum J (e.g. 0.5, 1.5, 2.0)
        #[arg(long)]
        j: f64,
        /// Spin S (0 or 1 for divalent atoms; ignored for alkalis)
        #[arg(long, default_value_t = 0)]
        s: usize,
        /// Starting principal quantum number n
        #[arg(long, default_value_t = 10)]
        n_min: usize,
        /// Ending principal quantum number n
        #[arg(long, default_value_t = 30)]
        n_max: usize,
    },
    /// Compute transition frequency, vacuum wavelength, and reduced E1 matrix element
    Transition {
        /// Isotope name
        species: String,
        /// Initial state label (e.g. 5S1/2, 6P3/2, 14_1D2)
        state1: String,
        /// Final state label (e.g. 5P3/2, 70S1/2, 15_1D2)
        state2: String,
    },
    /// Compute radiative (T=0) and blackbody-radiation (T>0) lifetime and dominant decay channels
    Lifetime {
        /// Alkali isotope name
        species: String,
        /// State label (e.g. 70S1/2, 53D3/2)
        state: String,
        /// Blackbody radiation temperature in Kelvin (0 for radiative only)
        #[arg(long, default_value_t = 300.0)]
        temp: f64,
    },
    /// Compute dynamic polarizability, AC Stark shift, and optional dilute-vapor dielectric constant
    Pol {
        /// Alkali isotope name
        species: String,
        /// State label (e.g. 5S1/2, 5S1/2_F1, 70S1/2)
        state: String,
        /// Vacuum laser wavelength in nm (0 for static DC polarizability)
        #[arg(long, default_value_t = 0.0)]
        wavelength: f64,
        /// Optional atomic vapor number density in m^-3 for Clausius-Mossotti dielectric constant
        #[arg(long)]
        density: Option<f64>,
    },
    /// Find ground-state tune-out wavelength (alkali) or clock magic wavelength (Sr/Yb)
    Tuneout {
        /// Isotope name (e.g. 87Rb, 39K, 133Cs, 88Sr, 174Yb)
        species: String,
        /// Optional hyperfine state suffix for alkalis (e.g. 5S1/2_F1)
        #[arg(long)]
        state: Option<String>,
    },
    /// Compute a non-perturbative DC Stark map and scalar polarizability for an alkali Rydberg state
    Stark {
        /// Alkali isotope name
        species: String,
        /// Target state label (e.g. 70S1/2)
        state: String,
        /// Minimum DC electric field in V/cm
        #[arg(long, default_value_t = 0.0)]
        e_min: f64,
        /// Maximum DC electric field in V/cm
        #[arg(long, default_value_t = 0.6)]
        e_max: f64,
        /// Number of field grid points
        #[arg(long, default_value_t = 13)]
        steps: usize,
        /// Magnetic projection m_j (defaults to +J)
        #[arg(long)]
        mj: Option<f64>,
        /// Principal quantum number basis window +/-dn
        #[arg(long, default_value_t = 2)]
        dn: usize,
        /// Maximum orbital angular momentum included in Stark manifold
        #[arg(long, default_value_t = 4)]
        l_max: usize,
    },
    /// Compute linear Zeeman and diamagnetic shifts in an external magnetic field
    Zeeman {
        /// Alkali isotope name
        species: String,
        /// Target state label (e.g. 70S1/2)
        state: String,
        /// Minimum magnetic field in Gauss
        #[arg(long, default_value_t = 0.0)]
        b_min: f64,
        /// Maximum magnetic field in Gauss
        #[arg(long, default_value_t = 100.0)]
        b_max: f64,
        /// Number of magnetic field grid points
        #[arg(long, default_value_t = 11)]
        steps: usize,
        /// Magnetic projection m_j (defaults to +J)
        #[arg(long)]
        mj: Option<f64>,
        /// Principal quantum number basis window +/-dn
        #[arg(long, default_value_t = 1)]
        dn: usize,
    },
    /// Compute two-photon Rydberg excitation Rabi frequency, scattering, and light shifts
    Rabi {
        /// Alkali isotope name
        species: String,
        /// Ground state (e.g. 5S1/2)
        #[arg(long)]
        ground: String,
        /// Intermediate state (e.g. 6P3/2)
        #[arg(long)]
        inter: String,
        /// Target Rydberg state (e.g. 70S1/2)
        #[arg(long)]
        rydberg: String,
        /// Intermediate-state detuning in MHz
        #[arg(long, default_value_t = 500.0)]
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
    /// Compute asymptotic C6, blockade radius, Forster channels, and non-perturbative pair potential V(R, theta)
    Pair {
        /// Isotope name (alkali for full V(R, theta); divalent 1S0 for asymptotic C6)
        species: String,
        /// Single-atom target state (e.g. 70S1/2, 53D3/2, 60_1S0)
        state: String,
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
        /// Magnetic projection m_j (defaults to +J)
        #[arg(long)]
        mj: Option<f64>,
        /// Reference laser Rabi frequency in MHz for blockade radius R_b = (|C6|/Omega)^(1/6)
        #[arg(long, default_value_t = 2.0)]
        omega_mhz: f64,
        /// Principal quantum number basis window +/-dn
        #[arg(long, default_value_t = 5)]
        dn: usize,
    },
    /// Run built-in numerical and literature physics verification checks
    Verify,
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

fn load_species(cli: &Cli, species: &str) -> Result<fugu::AtomData> {
    if let Some(ref path) = cli.atom_file {
        load_atom_file(path)
    } else {
        load_atom(species)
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
                            "species", "Z", "class", "core", "Ip [cm^-1]", "I", "alpha_d"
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
                    let a = load_species(&cli, species)?;
                    if cli.json {
                        println!("{}", serde_json::to_string_pretty(&a)?);
                    } else {
                        println!("Isotope {}", a.species);
                        println!("──────────────────────────────────────────────────────────────────────");
                        println!("  class            {}", a.atom_class);
                        println!("  Z                {} ({})", a.atomic_number(), a.z.source);
                        println!("  core             {}", a.core);
                        println!(
                            "  mass             {:.9} {} ({})",
                            a.mass_amu.value, a.mass_amu.unit, a.mass_amu.source
                        );
                        println!("  nuclear spin I   {:.1}", a.nuclear_spin_i.value);
                        println!(
                            "  Ip               {:.6} {} ({})",
                            a.ip_cm.value, a.ip_cm.unit, a.ip_cm.source
                        );
                        println!("  R_mu             {:.6} {}", a.r_mu_cm.value, a.r_mu_cm.unit);
                        println!(
                            "  alpha_d (core)   {:.4} {} ({})",
                            a.alpha_d_core_au.value,
                            a.alpha_d_core_au.unit,
                            a.alpha_d_core_au.source
                        );
                        if let Some(ref hfs) = a.ground_hfs_ghz {
                            println!(
                                "  ground HFS       {:.9} {} ({})",
                                hfs.value, hfs.unit, hfs.source
                            );
                        }
                        if !a.excited_core_thresholds_cm.is_empty() {
                            println!("\nExcited ionic-core thresholds [cm^-1]");
                            for (k, v) in &a.excited_core_thresholds_cm {
                                println!("  {:<16} {:>12.4}", k, v);
                            }
                        }
                    }
                }
            }
        }
        Commands::Level { species, state, ab_initio } => {
            let data = load_species(&cli, species)?;
            let sp = StateSpec::parse(state)?;
            if data.is_alkali() {
                let atom = AlkaliAtom::new_with_cache(data, cache.as_deref())?;
                let lv = if *ab_initio {
                    atom.level_ab_initio_dfcp(sp.n, sp.l, sp.j)
                } else {
                    atom.level(sp.n, sp.l, sp.j)
                };
                if cli.json {
                    println!("{}", serde_json::to_string_pretty(&lv)?);
                } else {
                    println!("Level {} {}", lv.species, sp.display_label());
                    println!(
                        "──────────────────────────────────────────────────────────────────────"
                    );
                    println!(
                        "  binding energy   {:.6} cm^-1   ({:.6} GHz)",
                        lv.binding_energy_cm, lv.binding_energy_ghz
                    );
                    println!("  energy (a.u.)    {:.10} Ha", lv.energy_au);
                    println!("  effective n*     {:.7}", lv.nu);
                    println!("  quantum defect   {:.7}", lv.quantum_defect);
                    println!("  RPA core alpha_d {:.4} a0^3", atom.core.alpha_d_rpa_0);
                    println!("  method           {}", lv.method);
                }
            } else {
                let atom = DivalentAtom::new(data)?;
                let lv = atom.level(sp.n, sp.l, sp.s.round() as usize, sp.j)?;
                if cli.json {
                    println!("{}", serde_json::to_string_pretty(&lv)?);
                } else {
                    println!("Divalent MQDT level {} {}", atom.data.species, sp.display_label());
                    println!(
                        "──────────────────────────────────────────────────────────────────────"
                    );
                    println!("  total energy     {:.6} cm^-1", lv.energy_cm);
                    println!(
                        "  binding energy   {:.6} cm^-1   ({:.6} GHz)",
                        lv.binding_energy_cm,
                        lv.binding_energy_cm * CM_TO_GHZ
                    );
                    println!("  effective n*     {:.7}", lv.nu);
                    println!("  quantum defect   {:.7}", lv.quantum_defect);
                    println!("  open fraction    {:.4}  (|Z_open|^2)", lv.open_channel_fraction);
                    println!(
                        "  closed admixture {:.4}  (1 - |Z_open|^2)",
                        1.0 - lv.open_channel_fraction
                    );
                }
            }
        }
        Commands::Series { species, l, j, s, n_min, n_max } => {
            let data = load_species(&cli, species)?;
            if data.is_alkali() {
                let atom = AlkaliAtom::new_with_cache(data, cache.as_deref())?;
                let levels: Vec<_> = (*n_min..=*n_max).map(|n| atom.level(n, *l, *j)).collect();
                if cli.json {
                    println!("{}", serde_json::to_string_pretty(&levels)?);
                } else {
                    println!(
                        "Series {} {}{}/2  (n = {}..{})",
                        atom.data.species,
                        l_letter(*l),
                        (2.0 * j).round() as i32,
                        n_min,
                        n_max
                    );
                    println!(
                        "──────────────────────────────────────────────────────────────────────"
                    );
                    println!(
                        "  {:>4}  {:>14}  {:>14}  {:>11}  {:>10}",
                        "n", "E_bind [cm^-1]", "E_bind [GHz]", "n*", "defect"
                    );
                    for lv in &levels {
                        println!(
                            "  {:>4}  {:>14.6}  {:>14.6}  {:>11.6}  {:>10.6}",
                            lv.n,
                            lv.binding_energy_cm,
                            lv.binding_energy_ghz,
                            lv.nu,
                            lv.quantum_defect
                        );
                    }
                }
            } else {
                let atom = DivalentAtom::new(data)?;
                let levels = atom.series(*l, *s, *j, *n_min, *n_max);
                if cli.json {
                    println!("{}", serde_json::to_string_pretty(&levels)?);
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
                        "──────────────────────────────────────────────────────────────────────"
                    );
                    println!(
                        "  {:>4}  {:>13}  {:>13}  {:>10}  {:>9}  {:>8}",
                        "n", "E [cm^-1]", "E_bind [cm^-1]", "n*", "defect", "|Z_o|^2"
                    );
                    for lv in &levels {
                        println!(
                            "  {:>4}  {:>13.4}  {:>13.4}  {:>10.5}  {:>9.5}  {:>8.4}",
                            lv.n,
                            lv.energy_cm,
                            lv.binding_energy_cm,
                            lv.nu,
                            lv.quantum_defect,
                            lv.open_channel_fraction
                        );
                    }
                }
            }
        }
        Commands::Transition { species, state1, state2 } => {
            let data = load_species(&cli, species)?;
            let s1 = StateSpec::parse(state1)?;
            let s2 = StateSpec::parse(state2)?;
            if data.is_alkali() {
                let atom = AlkaliAtom::new_with_cache(data, cache.as_deref())?;
                let e1 = atom.energy_au(s1.n, s1.l, s1.j);
                let e2 = atom.energy_au(s2.n, s2.l, s2.j);
                let omega_au = (e2 - e1).abs();
                let freq_ghz = omega_au * HA_TO_GHZ;
                let wl_nm = omega_au_to_wavelength_nm(omega_au);
                let d_red = atom.reduced_e1(s1.n, s1.l, s1.j, s2.n, s2.l, s2.j);
                #[derive(Serialize)]
                struct TransOut {
                    species: String,
                    state1: String,
                    state2: String,
                    frequency_ghz: f64,
                    wavelength_nm: f64,
                    reduced_e1_ea0: f64,
                }
                let out = TransOut {
                    species: atom.data.species.clone(),
                    state1: s1.display_label(),
                    state2: s2.display_label(),
                    frequency_ghz: freq_ghz,
                    wavelength_nm: wl_nm,
                    reduced_e1_ea0: d_red,
                };
                if cli.json {
                    println!("{}", serde_json::to_string_pretty(&out)?);
                } else {
                    println!("Transition {}  {} <-> {}", out.species, out.state1, out.state2);
                    println!(
                        "──────────────────────────────────────────────────────────────────────"
                    );
                    println!("  frequency        {:.6} GHz", out.frequency_ghz);
                    println!("  wavelength       {:.6} nm", out.wavelength_nm);
                    println!("  reduced <||d||>  {:.6} e a0", out.reduced_e1_ea0);
                }
            } else {
                let atom = DivalentAtom::new(data)?;
                let lv1 = atom.level(s1.n, s1.l, s1.s.round() as usize, s1.j)?;
                let lv2 = atom.level(s2.n, s2.l, s2.s.round() as usize, s2.j)?;
                let freq_ghz = atom.transition_ghz(&lv1, &lv2);
                let wl_nm = if freq_ghz > 0.0 { 299_792.458 / freq_ghz } else { f64::INFINITY };
                #[derive(Serialize)]
                struct DivTransOut {
                    species: String,
                    state1: String,
                    state2: String,
                    frequency_ghz: f64,
                    wavelength_nm: f64,
                }
                let out = DivTransOut {
                    species: atom.data.species.clone(),
                    state1: s1.display_label(),
                    state2: s2.display_label(),
                    frequency_ghz: freq_ghz,
                    wavelength_nm: wl_nm,
                };
                if cli.json {
                    println!("{}", serde_json::to_string_pretty(&out)?);
                } else {
                    println!(
                        "Divalent transition {}  {} <-> {}",
                        out.species, out.state1, out.state2
                    );
                    println!(
                        "──────────────────────────────────────────────────────────────────────"
                    );
                    println!("  frequency        {:.6} GHz", out.frequency_ghz);
                    println!("  wavelength       {:.6} nm", out.wavelength_nm);
                }
            }
        }
        Commands::Lifetime { species, state, temp } => {
            let data = load_species(&cli, species)?;
            if !data.is_alkali() {
                bail!("lifetime calculator currently supports alkali atoms; divalent MQDT radiative rates require channel-weighted CI dipoles (see technical note)");
            }
            let sp = StateSpec::parse(state)?;
            let atom = AlkaliAtom::new_with_cache(data, cache.as_deref())?;
            let res = compute_lifetime(&atom, sp.n, sp.l, sp.j, *temp);
            if cli.json {
                println!("{}", serde_json::to_string_pretty(&res)?);
            } else {
                println!(
                    "Lifetime {} {}  (T = {:.1} K)",
                    res.species, res.state, res.temperature_k
                );
                println!("──────────────────────────────────────────────────────────────────────");
                println!(
                    "  radiative tau_0  {:.2} us   (rate = {:.1} s^-1)",
                    res.tau_radiative_us, res.rate_radiative_s_inv
                );
                println!(
                    "  BBR tau_BBR      {:.2} us   (rate = {:.1} s^-1)",
                    res.tau_bbr_us, res.rate_bbr_s_inv
                );
                println!("  total lifetime   {:.2} us", res.tau_total_us);
                println!("\nDominant channels");
                println!(
                    "  {:<10} {:>12}  {:>12}  {:<14}",
                    "final", "freq [GHz]", "rate [s^-1]", "process"
                );
                for ch in &res.top_channels {
                    println!(
                        "  {:<10} {:>12.3}  {:>12.1}  {:<14}",
                        ch.final_state, ch.frequency_ghz, ch.rate_s_inv, ch.kind
                    );
                }
            }
        }
        Commands::Pol { species, state, wavelength, density } => {
            let data = load_species(&cli, species)?;
            if !data.is_alkali() {
                bail!("generic dynamic polarizability currently supports alkali atoms; use `fugu tuneout {}` for Sr/Yb clock magic wavelength", data.species);
            }
            let sp = StateSpec::parse(state)?;
            let atom = AlkaliAtom::new_with_cache(data, cache.as_deref())?;
            let pol = atom.polarizability(sp.n, sp.l, sp.j, sp.f, *wavelength);
            let diel = density.map(|n_m3| clausius_mossotti(pol.alpha_scalar_au, n_m3));
            if cli.json {
                #[derive(Serialize)]
                struct PolWrap {
                    #[serde(flatten)]
                    pol: fugu::PolarizabilityResult,
                    #[serde(skip_serializing_if = "Option::is_none")]
                    dielectric: Option<fugu::DielectricEstimate>,
                }
                println!("{}", serde_json::to_string_pretty(&PolWrap { pol, dielectric: diel })?);
            } else {
                let wl_desc = if *wavelength > 0.0 {
                    format!("{:.3} nm", wavelength)
                } else {
                    "DC (static)".to_string()
                };
                println!("Polarizability {} {}  at {}", pol.species, sp.display_label(), wl_desc);
                println!("──────────────────────────────────────────────────────────────────────");
                println!("  alpha_scalar     {:.4} a0^3", pol.alpha_scalar_au);
                println!("  alpha_vector     {:.4} a0^3", pol.alpha_vector_au);
                println!("  alpha_tensor     {:.4} a0^3", pol.alpha_tensor_au);
                println!("  alpha_core (RPA) {:.4} a0^3", pol.alpha_core_au);
                println!("  method           {}", pol.method);
                if let Some(d) = diel {
                    println!("\nDilute vapor dielectric constant (Clausius-Mossotti)");
                    println!("  density N        {:.3e} m^-3", d.number_density_m3);
                    println!("  epsilon_r        {:.12}", d.epsilon_r);
                    println!("  refractive n-1   {:.6e}", d.n_minus_1);
                }
            }
        }
        Commands::Tuneout { species, state } => {
            let data = load_species(&cli, species)?;
            if data.is_alkali() {
                let f_opt = if let Some(ref s) = state { StateSpec::parse(s)?.f } else { None };
                let atom = AlkaliAtom::new_with_cache(data, cache.as_deref())?;
                let res = atom.find_tune_out_nm(f_opt)?;
                if cli.json {
                    println!("{}", serde_json::to_string_pretty(&res)?);
                } else {
                    println!("Tune-out wavelength {} {}", res.species, res.state);
                    println!(
                        "──────────────────────────────────────────────────────────────────────"
                    );
                    println!("  tune-out lambda  {:.6} nm", res.wavelength_nm);
                    println!("  D1 line          {:.4} nm", res.d1_wavelength_nm);
                    println!("  D2 line          {:.4} nm", res.d2_wavelength_nm);
                    println!("  RPA core alpha   {:.4} a0^3", res.alpha_core_at_tuneout_au);
                }
            } else {
                let atom = DivalentAtom::new(data)?;
                let (wl, src) = atom.clock_magic_wavelength_nm()?;
                #[derive(Serialize)]
                struct MagicOut {
                    species: String,
                    transition: String,
                    magic_wavelength_nm: f64,
                    source: String,
                }
                let out = MagicOut {
                    species: atom.data.species.clone(),
                    transition: "1S0 - 3P0 clock".to_string(),
                    magic_wavelength_nm: wl,
                    source: src.to_string(),
                };
                if cli.json {
                    println!("{}", serde_json::to_string_pretty(&out)?);
                } else {
                    println!("Clock magic wavelength {} ({})", out.species, out.transition);
                    println!(
                        "──────────────────────────────────────────────────────────────────────"
                    );
                    println!("  magic lambda     {:.4} nm", out.magic_wavelength_nm);
                    println!("  dipole model     {}", out.source);
                }
            }
        }
        Commands::Stark { species, state, e_min, e_max, steps, mj, dn, l_max } => {
            let data = load_species(&cli, species)?;
            if !data.is_alkali() {
                bail!("DC Stark diagonalizer currently supports alkali atoms");
            }
            let sp = StateSpec::parse(state)?;
            let mj_v = mj.unwrap_or(sp.j);
            let atom = AlkaliAtom::new_with_cache(data, cache.as_deref())?;
            let res = compute_stark_map(
                &atom, sp.n, sp.l, sp.j, mj_v, *e_min, *e_max, *steps, *dn, *l_max,
            );
            if cli.json {
                println!("{}", serde_json::to_string_pretty(&res)?);
            } else {
                println!(
                    "DC Stark map {} {}  (m_j = {:.1}, basis = {})",
                    res.species, res.state, res.mj, res.basis_size
                );
                println!("──────────────────────────────────────────────────────────────────────");
                println!(
                    "  alpha_DC         {:.3} MHz / (V/cm)^2  ({:.3e} a0^3)",
                    res.alpha_dc_mhz_per_vcm2, res.alpha_dc_au
                );
                println!(
                    "\n  {:>9}  {:>13}  {:>9}  {:>12}",
                    "E [V/cm]", "shift [MHz]", "overlap", "dipole [ea0]"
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
            let data = load_species(&cli, species)?;
            if !data.is_alkali() {
                bail!("Zeeman + diamagnetic diagonalizer currently supports alkali atoms");
            }
            let sp = StateSpec::parse(state)?;
            let mj_v = mj.unwrap_or(sp.j);
            let atom = AlkaliAtom::new_with_cache(data, cache.as_deref())?;
            let res =
                compute_zeeman_map(&atom, sp.n, sp.l, sp.j, mj_v, *b_min, *b_max, *steps, *dn);
            if cli.json {
                println!("{}", serde_json::to_string_pretty(&res)?);
            } else {
                println!(
                    "Magnetic map {} {}  (m_j = {:.1}, g_J = {:.5}, <r^2> = {:.3e} a0^2)",
                    res.species, res.state, res.mj, res.lande_gj, res.r2_expectation_a02
                );
                println!("──────────────────────────────────────────────────────────────────────");
                println!(
                    "  {:>8}  {:>12}  {:>13}  {:>12}  {:>8}",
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
            let data = load_species(&cli, species)?;
            if !data.is_alkali() {
                bail!("two-photon Rabi calculator currently supports alkali atoms");
            }
            let sg = StateSpec::parse(ground)?;
            let se = StateSpec::parse(inter)?;
            let sr = StateSpec::parse(rydberg)?;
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
            if cli.json {
                println!("{}", serde_json::to_string_pretty(&res)?);
            } else {
                println!(
                    "Two-photon excitation {}  {} -> {} -> {}",
                    res.species, res.ground_state, res.intermediate_state, res.rydberg_state
                );
                println!("──────────────────────────────────────────────────────────────────────");
                println!(
                    "  leg 1            {:.4} nm   <||d||> = {:.4} e a0   Omega_1/2pi = {:.3} MHz",
                    res.wavelength1_nm, res.d1_reduced_ea0, res.omega1_mhz
                );
                println!(
                    "  leg 2            {:.4} nm   <||d||> = {:.5} e a0   Omega_2/2pi = {:.3} MHz",
                    res.wavelength2_nm, res.d2_reduced_ea0, res.omega2_mhz
                );
                println!(
                    "  detuning Delta   {:.1} MHz  (inter Gamma/2pi = {:.3} MHz)",
                    res.detuning_mhz, res.inter_gamma_mhz
                );
                println!(
                    "  effective Omega  {:.4} MHz  (pi-pulse time = {:.4} us)",
                    res.omega_eff_mhz, res.pi_pulse_us
                );
                println!("  scatter / pi     {:.3e}", res.scatter_prob_per_pi);
                println!(
                    "  light shifts     ground {:+.4} MHz, Rydberg {:+.4} MHz",
                    res.light_shift_ground_mhz, res.light_shift_rydberg_mhz
                );
            }
        }
        Commands::Pair { species, state, r_min, r_max, steps, theta, mj, omega_mhz, dn } => {
            let data = load_species(&cli, species)?;
            let sp = StateSpec::parse(state)?;
            if data.is_alkali() {
                let mj_v = mj.unwrap_or(sp.j);
                let atom = AlkaliAtom::new_with_cache(data, cache.as_deref())?;
                let res = compute_pair_interaction(
                    &atom, sp.n, sp.l, sp.j, mj_v, *theta, *r_min, *r_max, *steps, *omega_mhz, *dn,
                );
                if cli.json {
                    println!("{}", serde_json::to_string_pretty(&res)?);
                } else {
                    println!(
                        "Pair interaction {} |{0}, {0}>  (m_j = {:.1}, theta = {:.1} deg, basis = {})",
                        res.species, res.mj, res.theta_deg, res.basis_size
                    );
                    println!(
                        "──────────────────────────────────────────────────────────────────────"
                    );
                    println!("  state            {}", res.state);
                    println!("  asymptotic C6    {:+.3} GHz um^6", res.c6_ghz_um6);
                    println!(
                        "  blockade R_b     {:.3} um  (at Omega/2pi = {:.2} MHz)",
                        res.blockade_radius_um, res.omega_mhz
                    );
                    println!("\nDominant Forster channels");
                    println!(
                        "  {:<10} {:<10} {:>11}  {:>10}  {:>13}",
                        "state A", "state B", "Delta [MHz]", "C3 [GHz um3]", "C6 [GHz um6]"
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
                    println!("\nNon-perturbative pair potential V(R, theta)");
                    println!(
                        "  {:>7}  {:>12}  {:>12}  {:>8}  {:<26}",
                        "R [um]", "V_exact [MHz]", "C6/R^6 [MHz]", "overlap", "top admixture"
                    );
                    for pt in &res.curve {
                        println!(
                            "  {:>7.3}  {:>+12.3}  {:>+12.3}  {:>8.4}  {:<26}",
                            pt.r_um,
                            pt.energy_shift_mhz,
                            pt.perturbative_c6_mhz,
                            pt.target_overlap_sq,
                            pt.dominant_admixture
                        );
                    }
                }
            } else {
                let atom = DivalentAtom::new(data)?;
                let c6 = atom.pair_c6_1s0(sp.n)?;
                let rb = if *omega_mhz > 0.0 && c6.abs() > 0.0 {
                    (c6.abs() * 1.0e3 / omega_mhz).powf(1.0 / 6.0)
                } else {
                    0.0
                };
                #[derive(Serialize)]
                struct DivPairOut {
                    species: String,
                    state: String,
                    c6_ghz_um6: f64,
                    blockade_radius_um: f64,
                    omega_mhz: f64,
                }
                let out = DivPairOut {
                    species: atom.data.species.clone(),
                    state: sp.display_label(),
                    c6_ghz_um6: c6,
                    blockade_radius_um: rb,
                    omega_mhz: *omega_mhz,
                };
                if cli.json {
                    println!("{}", serde_json::to_string_pretty(&out)?);
                } else {
                    println!(
                        "Divalent 1S0 pair interaction {} |{}, {}>",
                        out.species, out.state, out.state
                    );
                    println!(
                        "──────────────────────────────────────────────────────────────────────"
                    );
                    println!("  asymptotic C6    {:+.3} GHz um^6", out.c6_ghz_um6);
                    println!(
                        "  blockade R_b     {:.3} um  (at Omega/2pi = {:.2} MHz)",
                        out.blockade_radius_um, out.omega_mhz
                    );
                }
            }
        }
        Commands::Verify => {
            #[derive(Serialize)]
            struct CheckItem {
                name: String,
                measured: String,
                reference: String,
                pass: bool,
            }
            let mut items = Vec::new();

            // 1. Hydrogen n=150 Seaton R-matrix
            let r0 = 35.0;
            let g_rm = FeDvr::new(FeDvr::graded_edges(r0, 10, 10, 0.005, 6.0, 1.25), 8, false);
            let seaton = SeatonInterpolator::new(r0, 1);
            let nh = g_rm.n();
            let mut h0 = g_rm.t_kin.clone();
            for i in 0..nh {
                h0[(i, i)] += -1.0 / g_rm.r[i];
            }
            let eig = h0.symmetric_eigen();
            let b_amp = g_rm.boundary_amp;
            let e150 = seaton.verify_exact_hydrogen(150, 0, |e_au| {
                let mut rm = 0.0;
                for k in 0..nh {
                    let p = eig.eigenvectors[(nh - 1, k)] * b_amp;
                    rm += p * p / (eig.eigenvalues[k] - e_au);
                }
                0.5 * rm
            });
            let h_err = (e150 + 0.5 / (150.0 * 150.0)).abs() / (0.5 / (150.0 * 150.0));
            items.push(CheckItem {
                name: "exact_hydrogen_n150".into(),
                measured: format!("{h_err:.2e}"),
                reference: "< 1.0e-9".into(),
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
                name: "fe_dvr_commutator_trk".into(),
                measured: format!("{:.2e}", ge.max(te)),
                reference: "< 1.0e-11".into(),
                pass: ge.max(te) < 1.0e-11,
            });

            // 3. 87Rb RPA core, tune-out, and 70S C6
            let rb = AlkaliAtom::new_with_cache(load_atom("87Rb")?, cache.as_deref())?;
            let a_rb = rb.core.alpha_d_rpa_0;
            items.push(CheckItem {
                name: "87Rb_core_rpa_alpha_d".into(),
                measured: format!("{a_rb:.4} a0^3"),
                reference: "9.076 a0^3 (Berl 2020)".into(),
                pass: (a_rb - 9.076).abs() < 0.25,
            });
            let to_rb = rb.find_tune_out_nm(Some(1.0))?.wavelength_nm;
            items.push(CheckItem {
                name: "87Rb_5S_F1_tuneout".into(),
                measured: format!("{to_rb:.4} nm"),
                reference: "790.032 nm (Leonard 2015)".into(),
                pass: (to_rb - 790.032).abs() < 0.05,
            });
            let c6_70s = compute_pair_interaction(&rb, 70, 0, 0.5, 0.5, 0.0, 6.0, 10.0, 3, 2.0, 5)
                .c6_ghz_um6;
            items.push(CheckItem {
                name: "87Rb_70S1/2_C6".into(),
                measured: format!("{c6_70s:.1} GHz um^6"),
                reference: "~858 GHz um^6 (Beguin/ARC)".into(),
                pass: c6_70s > 750.0 && c6_70s < 960.0,
            });

            // 4. 88Sr MQDT avoided crossing 16 1D2 (inverted above 16 3D2 across 4d6s)
            let sr = DivalentAtom::new(load_atom("88Sr")?)?;
            let lv16 = sr.level(16, 2, 0, 2.0)?;
            items.push(CheckItem {
                name: "88Sr_16_1D2_MQDT".into(),
                measured: format!(
                    "{:.4} cm^-1 (|Zo|^2={:.3})",
                    lv16.energy_cm, lv16.open_channel_fraction
                ),
                reference: "45362.1413 cm^-1 (Vaillant 2024)".into(),
                pass: (lv16.energy_cm - 45362.14128).abs() < 0.02,
            });

            if cli.json {
                println!("{}", serde_json::to_string_pretty(&items)?);
            } else {
                println!("Built-in physics verification");
                println!("────────────────────────────────────────────────────────────────────────────────");
                println!(
                    "  {:<24} {:<30} {:<32} {:<6}",
                    "check", "measured", "reference", "status"
                );
                for it in &items {
                    println!(
                        "  {:<24} {:<30} {:<32} {:<6}",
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
    }
    Ok(())
}
