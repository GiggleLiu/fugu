use std::path::PathBuf;

use anyhow::{bail, ensure, Result};
use serde::Serialize;

use fugu::constants::HA_TO_CM;
use fugu::uncertainty::{
    alkali_tuneout_unc, ci_rpa_magic_unc, ci_rpa_pol_unc, divalent_magic_unc, polarizability_unc,
    stark_unc, tweezer_pol_unc, zeeman_unc,
};
use fugu::{
    clausius_mossotti, clausius_mossotti_dn_unc, compute_stark_map, compute_zeeman_map,
    solve_divalent_ci_rpa_cached, AlkaliAtom, DivalentAtom, HyperfineMqdtAtom, Method, StateSpec,
    TweezerBeam,
};

use super::validate_magnetic_projection;
use crate::{
    load_species, parse_field_state, refuse_f, resolve_species_and_state, with_methods, Cli,
    Commands,
};

pub(crate) fn run(cli: &Cli, cache: Option<PathBuf>) -> Result<()> {
    match &cli.command {
        Commands::Pol { species, state, wavelength, density, waist_um, beam, mj, power_mw } => {
            let (data, state_str) = resolve_species_and_state(cli, species, state.as_deref())?;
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
                    cancellation_scale_au: alpha_scalar.abs(),
                    min_pole_detuning_au: None,
                    pole_sensitivity_au_per_ha: None,
                    calibration_energy_unc_au: None,
                    model_pole_unc_au: None,
                    calibration_energy_caveat: None,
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
                        let dn_unc = clausius_mossotti_dn_unc(
                            pol.alpha_scalar_au,
                            unc.alpha_scalar_au_unc,
                            d.number_density_m3,
                        );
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
            pol.check_finite()?;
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
                let small_mag = pol.alpha_scalar_au.abs() < 1.0e-2
                    || (unc.alpha_scalar_au_unc > 0.0 && unc.alpha_scalar_au_unc < 1.0e-2);
                if unc.rel_unc < 1.0e-6 {
                    println!(
                        "  α_scalar         {:.10} ± {:.2e} a₀³   ({:.2e})",
                        pol.alpha_scalar_au, unc.alpha_scalar_au_unc, unc.rel_unc
                    );
                } else if small_mag {
                    if unc.rel_unc.is_finite() {
                        println!(
                            "  α_scalar         {:.6e} ± {:.2e} a₀³   ({:.2e} rel.)",
                            pol.alpha_scalar_au, unc.alpha_scalar_au_unc, unc.rel_unc
                        );
                    } else {
                        println!(
                            "  α_scalar         {:.6e} ± {:.2e} a₀³   (zero crossing)",
                            pol.alpha_scalar_au, unc.alpha_scalar_au_unc
                        );
                    }
                } else if unc.rel_unc.is_finite() {
                    println!(
                        "  α_scalar         {:.4} ± {:.4} a₀³   ({:.1}%)",
                        pol.alpha_scalar_au,
                        unc.alpha_scalar_au_unc,
                        100.0 * unc.rel_unc
                    );
                } else {
                    println!(
                        "  α_scalar         {:.4} ± {:.4} a₀³   (zero crossing)",
                        pol.alpha_scalar_au, unc.alpha_scalar_au_unc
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
                    let dn_unc = clausius_mossotti_dn_unc(
                        pol.alpha_scalar_au,
                        unc.alpha_scalar_au_unc,
                        d.number_density_m3,
                    );
                    println!("\nDilute vapor dielectric constant (Clausius-Mossotti)");
                    println!("  density N        {:.3e} m⁻³", d.number_density_m3);
                    println!("  ε_r              {:.12}", d.epsilon_r);
                    println!("  refractive n-1   {:.6e} ± {:.2e}", d.n_minus_1, dn_unc);
                }
            }
        }
        Commands::Tuneout { species, state, ab_initio_ci, zero_shot } => {
            let data = load_species(cli, species.as_deref())?;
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
                let atom = DivalentAtom::new(data)?.with_cache_dir(cache);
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
            let (data, state_str) = resolve_species_and_state(cli, species, state.as_deref())?;
            let sp = parse_field_state("stark", &state_str, &data)?;
            let resolve_l_max = || -> Result<usize> {
                if let Some(explicit) = *l_max {
                    ensure!(
                        explicit >= sp.l,
                        "--l-max={explicit} excludes target state {state_str} (l={})",
                        sp.l
                    );
                    Ok(explicit)
                } else {
                    Ok(4usize.max(sp.l.saturating_add(1)))
                }
            };
            let res = if data.is_one_valence() {
                let effective_l_max = resolve_l_max()?;
                let n_min = data.n_base(sp.l);
                ensure!(
                    sp.n >= n_min,
                    "state {state_str} is below the lowest valence shell (n_base({}) = {n_min}) for {}",
                    sp.l,
                    data.species
                );
                let mj_v = mj.unwrap_or(sp.j);
                validate_magnetic_projection("--mj", mj_v, sp.j)?;
                let atom = AlkaliAtom::new_with_cache(data, cache.as_deref())?;
                let map = compute_stark_map(
                    &atom,
                    sp.n,
                    sp.l,
                    sp.j,
                    mj_v,
                    *e_min,
                    *e_max,
                    *steps,
                    *dn,
                    effective_l_max,
                );
                ensure!(
                    map.basis_size > 0,
                    "target state {state_str} (mj={mj_v}) is outside the valid valence basis of {}",
                    map.species
                );
                map
            } else if sp.f.is_some() && data.nuclear_spin_i.value > 0.0 {
                ensure!(
                    l_max.is_none(),
                    "--l-max is not supported for F-resolved divalent MQDT Stark maps"
                );
                let hf = HyperfineMqdtAtom::new(data)?;
                let lv = hf.level_resolved(&sp)?;
                let mf_v = mj.unwrap_or(lv.f);
                validate_magnetic_projection("--mj", mf_v, lv.f)?;
                hf.compute_stark_map(&lv, mf_v, *e_min, *e_max, *steps, *dn)?
            } else {
                let effective_l_max = resolve_l_max()?;
                let mj_v = mj.unwrap_or(sp.j);
                validate_magnetic_projection("--mj", mj_v, sp.j)?;
                let atom = DivalentAtom::new(data)?.with_cache_dir(cache);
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
                    effective_l_max,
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
            let (data, state_str) = resolve_species_and_state(cli, species, state.as_deref())?;
            let sp = parse_field_state("zeeman", &state_str, &data)?;
            let res = if data.is_one_valence() {
                let n_min = data.n_base(sp.l);
                ensure!(
                    sp.n >= n_min,
                    "state {state_str} is below the lowest valence shell (n_base({}) = {n_min}) for {}",
                    sp.l,
                    data.species
                );
                let mj_v = mj.unwrap_or(sp.j);
                validate_magnetic_projection("--mj", mj_v, sp.j)?;
                let atom = AlkaliAtom::new_with_cache(data, cache.as_deref())?;
                let map =
                    compute_zeeman_map(&atom, sp.n, sp.l, sp.j, mj_v, *b_min, *b_max, *steps, *dn);
                ensure!(
                    map.basis_size > 0,
                    "target state {state_str} (mj={mj_v}) is outside the valid valence basis of {}",
                    map.species
                );
                map
            } else if sp.f.is_some() && data.nuclear_spin_i.value > 0.0 {
                let hf = HyperfineMqdtAtom::new(data)?;
                let lv = hf.level_resolved(&sp)?;
                let mf_v = mj.unwrap_or(lv.f);
                validate_magnetic_projection("--mj", mf_v, lv.f)?;
                hf.compute_zeeman_map(&lv, mf_v, *b_min, *b_max, *steps)?
            } else {
                let mj_v = mj.unwrap_or(sp.j);
                validate_magnetic_projection("--mj", mj_v, sp.j)?;
                let atom = DivalentAtom::new(data)?.with_cache_dir(cache);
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
                let lin_unc = match unc.max_linear_mhz_unc {
                    Some(u) => format!("± {u:.4} MHz (lin)"),
                    None => "σ n/a (lin)".to_string(),
                };
                println!("  max 1σ           {lin_unc}, ± {:.3} MHz (dia)", unc.max_diamag_mhz_unc);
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
        _ => unreachable!("run called with unrelated command"),
    }
    Ok(())
}
