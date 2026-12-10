use std::path::PathBuf;

use anyhow::{bail, Result};
use serde::Serialize;

use fugu::constants::{l_letter, CM_TO_GHZ};
use fugu::uncertainty::{
    alkali_level_unc, divalent_level_unc, divalent_lifetime_unc, divalent_single_photon_drive_unc,
    hyperfine_level_unc, lifetime_unc, mqdt_fit_unc, single_photon_drive_unc,
};
use fugu::{
    build_anchor_mqdt_fit_input, build_builtin_mqdt_fit_input, compute_breit_rabi,
    compute_cooling_properties, compute_lifetime, compute_single_photon_drive, fit_mqdt_pole_safe,
    list_atoms, AlkaliAtom, DivalentAtom, HyperfineMqdtAtom, MqdtFitInput, StateSpec,
};

use crate::{
    datasheet, load_species, resolve_species_and_state, resolve_species_and_two_states, AtomAction,
    Cli, Commands,
};

pub(crate) fn run(cli: &Cli, cache: Option<PathBuf>) -> Result<()> {
    match &cli.command {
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
                    let a = load_species(cli, Some(species))?;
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
            let (data, state_str) = resolve_species_and_state(cli, species, state.as_deref())?;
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
            let data = load_species(cli, species.as_deref())?;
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
                resolve_species_and_two_states(cli, species, state1, state2.as_deref())?;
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
            let (data, state_str) = resolve_species_and_state(cli, species, state.as_deref())?;
            let sp = StateSpec::parse(&state_str)?;
            let (res, unc) = if data.is_one_valence() {
                let atom = AlkaliAtom::new_with_cache(data, cache.as_deref())?;
                let res = compute_lifetime(&atom, sp.n, sp.l, sp.j, *temp);
                let unc = lifetime_unc(&atom, sp.n, sp.l, &res);
                (res, unc)
            } else if sp.f.is_some() && data.nuclear_spin_i.value > 0.0 {
                let hf = HyperfineMqdtAtom::new(data)?;
                let lv = hf.find_level(sp.l, sp.f.unwrap(), sp.nu_target, sp.n)?;
                let res = hf.compute_lifetime(&lv, *temp)?;
                let unc = divalent_lifetime_unc(&res);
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
                    "  total lifetime   {:.2} ± {:.2} μs   ({:.1}%, bound-bound; excludes BBR PI)",
                    res.tau_total_us,
                    unc.tau_total_us_unc,
                    100.0 * unc.rel_unc
                );
                if res.rate_bbr_pi_s_inv > 0.0 {
                    println!(
                        "  incl. BBR PI     {:.2} μs   (Γ_PI = {:.1} s⁻¹)",
                        res.tau_total_with_pi_us, res.rate_bbr_pi_s_inv
                    );
                }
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
        Commands::Cooling { species } => {
            let data = load_species(cli, Some(species.as_str()))?;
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
            let data = load_species(cli, Some(species.as_str()))?;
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
                let data = load_species(cli, Some(species.as_str()))?;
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
        _ => unreachable!("run called with unrelated command"),
    }
    Ok(())
}
