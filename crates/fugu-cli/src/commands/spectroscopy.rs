use std::path::PathBuf;

use anyhow::{bail, ensure, Context, Result};
use serde::Serialize;

use fugu::constants::{l_letter, CM_TO_GHZ};
use fugu::uncertainty::{
    alkali_level_unc, divalent_e1_lifetime_unc, divalent_level_unc, divalent_lifetime_unc,
    hyperfine_level_unc, lifetime_unc, mqdt_fit_unc, E1_UNCERTAINTY_UNAVAILABLE,
};
use fugu::{
    build_anchor_mqdt_fit_input, build_builtin_mqdt_fit_input, compute_breit_rabi,
    compute_cooling_properties, compute_lifetime, fit_mqdt_pole_safe, list_atoms, AlkaliAtom,
    DivalentAtom, E1Source, HyperfineMqdtAtom, Method, MqdtFitInput, StateSpec,
};

use crate::{
    datasheet, load_species, parse_field_state, resolve_species_and_state, with_methods,
    AtomAction, Cli, Commands,
};

pub(crate) fn run(cli: &Cli, cache: Option<PathBuf>) -> Result<()> {
    match &cli.command {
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
                let a = load_species(cli, Some(species))?;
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
        Commands::Level { species, state, ab_initio, bound_qed } => {
            let (data, state_str) = resolve_species_and_state(cli, species, state.as_deref())?;
            let sp = StateSpec::parse_for_atom(&state_str, &data)?;
            if *bound_qed {
                let model = fugu::alkali::HydrogenSpectrum::BoundQed;
                if *ab_initio && sp.f.is_some() {
                    model.binding_cm(&data, &sp)?;
                }
                let lv = model.level(&data, &sp, cache.as_deref())?;
                let note = model.limits();
                if cli.json {
                    #[derive(Serialize)]
                    struct HydrogenLevelWrap<'a> {
                        #[serde(flatten)]
                        level: &'a fugu::AlkaliLevel,
                        uncertainty: Option<fugu::uncertainty::LevelUncertainty>,
                        uncertainty_note: &'static str,
                    }
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&with_methods(
                            HydrogenLevelWrap {
                                level: &lv,
                                uncertainty: None,
                                uncertainty_note: note,
                            },
                            &lv.methods
                        )?)?
                    );
                } else {
                    println!("Level {} {}", lv.species, sp.display_label());
                    println!(
                        "  binding energy   {:.9} cm⁻¹   ({:.9} GHz)",
                        lv.binding_energy_cm, lv.binding_energy_ghz
                    );
                    println!("  energy (a.u.)    {:.12} Ha", lv.energy_au);
                    println!("  effective n*     {:.9}", lv.nu);
                    println!("  quantum defect   {:.9}", lv.quantum_defect);
                    if let Some(hf) = &lv.hyperfine {
                        println!(
                            "  hyperfine A      {:.8} MHz ({}, {})",
                            hf.a_mhz, hf.kind, hf.source
                        );
                        if let Some(b) = hf.b_mhz {
                            println!("  hyperfine B      {b:.8} MHz");
                        }
                        println!("  hyperfine shift  {:+.8} MHz", hf.shift_mhz);
                    }
                    println!("  method           {}", lv.method);
                    println!("  caveat           {note}");
                }
                return Ok(());
            }
            if data.is_one_valence() {
                let is_hydrogenic = data.atomic_number() == data.z_net;
                let (lv, unc, core_alpha_d) = if is_hydrogenic {
                    let lv = fugu::alkali::HydrogenSpectrum::PointDirac.level(
                        &data,
                        &sp,
                        cache.as_deref(),
                    )?;
                    let unc = alkali_level_unc(&data, &lv);
                    (lv, unc, 0.0)
                } else {
                    // `--ab-initio` uses the unscaled solver: the calibrated one fits its low-n
                    // eigenvalues to the measured anchors and would just echo them.
                    let atom = AlkaliAtom::new_with_options(data, cache.as_deref(), !*ab_initio)?;
                    let lv = atom.level_resolved(&sp, *ab_initio)?;
                    let unc = alkali_level_unc(&atom.data, &lv);
                    (lv, unc, atom.core.alpha_d_rpa_0)
                };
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
                    println!("  RPA core α_d     {:.4} a₀³", core_alpha_d);
                    if let Some(hf) = &lv.hyperfine {
                        println!(
                            "  hyperfine A      {:.8} MHz ({}, {})",
                            hf.a_mhz, hf.kind, hf.source
                        );
                        if let Some(b) = hf.b_mhz {
                            println!("  hyperfine B      {b:.8} MHz");
                        }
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
                let atom = DivalentAtom::new(data)?.with_cache_dir(cache);
                let mut lv = atom.level(sp.n, sp.l, sp.s.round() as usize, sp.j)?;
                atom.resolve_correlated_gj(&mut lv)?;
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
        Commands::Hyperfine {
            species,
            state,
            auto_qdt,
            qdt_anchor,
            ritz_mu,
            ritz_convention,
            anchor_nu,
            target_nu,
            anchor_dnu_dn,
            target_dnu_dn,
        } => {
            let any_qdt_input = ritz_mu.is_some()
                || ritz_convention.is_some()
                || anchor_nu.is_some()
                || target_nu.is_some()
                || anchor_dnu_dn.is_some()
                || target_dnu_dn.is_some();
            let hfs = if *auto_qdt {
                ensure!(
                    !any_qdt_input,
                    "--auto-qdt cannot be combined with --ritz-mu, --ritz-convention, --anchor-nu, --target-nu, --anchor-dnu-dn, or --target-dnu-dn"
                );
                fugu::hyperfine_a_auto_qdt(species, state, qdt_anchor.as_deref(), cache.as_deref())
                    .map_err(anyhow::Error::msg)?
            } else if let Some(anchor) = qdt_anchor.as_deref() {
                let any_explicit_nu = anchor_nu.is_some()
                    || target_nu.is_some()
                    || anchor_dnu_dn.is_some()
                    || target_dnu_dn.is_some();
                let (anchor_qdt, target_qdt, ritz_coefs, ritz_conv, ritz_src) = if let Some(
                    raw_mu,
                ) =
                    ritz_mu.as_deref()
                {
                    ensure!(
                            !any_explicit_nu,
                            "--ritz-mu cannot be combined with --anchor-nu, --target-nu, --anchor-dnu-dn, or --target-dnu-dn"
                        );
                    let coefs: Vec<f64> = raw_mu
                        .split(',')
                        .map(|tok| {
                            tok.trim().parse::<f64>().with_context(|| {
                                format!("invalid Ritz coefficient {tok:?} in --ritz-mu")
                            })
                        })
                        .collect::<Result<Vec<_>>>()?;
                    let conv = match ritz_convention.as_deref().unwrap_or("iterative") {
                            "iterative" | "iterative_n_star" => {
                                fugu::RitzConvention::IterativeNStar
                            }
                            "fixed" | "fixed_n_minus_delta0" => {
                                fugu::RitzConvention::FixedNMinusDelta0
                            }
                            other => bail!(
                                "unsupported --ritz-convention {other:?}; expected 'iterative' or 'fixed'"
                            ),
                        };
                    let anchor_spec = StateSpec::parse(anchor)?;
                    let target_spec = StateSpec::parse(state)?;
                    let anchor_qdt = fugu::ritz_qdt_state(anchor_spec.n, &coefs, conv)
                        .map_err(anyhow::Error::msg)?;
                    let target_qdt = fugu::ritz_qdt_state(target_spec.n, &coefs, conv)
                        .map_err(anyhow::Error::msg)?;
                    (anchor_qdt, target_qdt, Some(coefs), Some(conv), Some("explicit".into()))
                } else {
                    ensure!(ritz_convention.is_none(), "--ritz-convention requires --ritz-mu");
                    let (Some(a_nu), Some(t_nu)) = (*anchor_nu, *target_nu) else {
                        bail!(
                                "--qdt-anchor requires either --ritz-mu <δ₀,δ₂,...> or both --anchor-nu and --target-nu"
                            );
                    };
                    (
                        fugu::QdtState { nu: a_nu, dnu_dn: anchor_dnu_dn.unwrap_or(1.0) },
                        fugu::QdtState { nu: t_nu, dnu_dn: target_dnu_dn.unwrap_or(1.0) },
                        None,
                        None,
                        None,
                    )
                };
                fugu::hyperfine_a_qdt_scaled_with_ritz(
                    species,
                    state,
                    anchor,
                    anchor_qdt,
                    target_qdt,
                    Method::RitzQuantumDefect,
                    cache.as_deref(),
                    ritz_coefs,
                    ritz_conv,
                    ritz_src,
                )
                .map_err(anyhow::Error::msg)?
            } else {
                ensure!(
                    !any_qdt_input,
                    "--ritz-mu, --ritz-convention, --anchor-nu, --target-nu, --anchor-dnu-dn, and --target-dnu-dn require --qdt-anchor"
                );
                fugu::hyperfine_a_with_cache(species, state, cache.as_deref())
                    .map_err(anyhow::Error::msg)?
            };
            let method = hfs.methods[0];
            let method_label =
                hfs.methods.iter().map(|m| m.display_name()).collect::<Vec<_>>().join(" + ");
            if cli.json {
                let mut theory = serde_json::Map::new();
                if let Some(a_df) = hfs.a_df_mhz {
                    theory.insert("a_df_mhz".into(), serde_json::json!(a_df));
                }
                if let Some(a_ci) = hfs.a_2p_ci_mhz {
                    theory.insert("a_2p_ci_mhz".into(), serde_json::json!(a_ci));
                }
                let direct_bound_qed =
                    hfs.qdt_scaling.is_none() && hfs.methods.contains(&Method::BoundStateQed);
                if method == Method::EaEomCcsdt {
                    theory.insert("a_ccsdt_mhz".into(), serde_json::json!(hfs.a_mhz));
                } else if matches!(method, Method::EaEomCcsd | Method::DeaEomCcsd) {
                    theory.insert("a_ccsd_mhz".into(), serde_json::json!(hfs.a_mhz));
                } else if direct_bound_qed {
                    theory.insert("a_bound_qed_mhz".into(), serde_json::json!(hfs.a_mhz));
                }
                if let Some(b) = hfs.b_mhz {
                    if let Some(b_df) = hfs.b_df_mhz {
                        theory.insert("b_df_mhz".into(), serde_json::json!(b_df));
                    }
                    if let Some(b_ci) = hfs.b_2p_ci_mhz {
                        theory.insert("b_2p_ci_mhz".into(), serde_json::json!(b_ci));
                    }
                    if method == Method::EaEomCcsdt {
                        theory.insert("b_ccsdt_mhz".into(), serde_json::json!(b));
                    } else if matches!(method, Method::EaEomCcsd | Method::DeaEomCcsd) {
                        theory.insert("b_ccsd_mhz".into(), serde_json::json!(b));
                    } else if direct_bound_qed {
                        theory.insert("b_hydrogen_analytic_mhz".into(), serde_json::json!(b));
                    }
                }
                if let Some(df_bw) = hfs.df_bohr_weisskopf_rel_shift {
                    theory.insert("df_bohr_weisskopf_rel_shift".into(), serde_json::json!(df_bw));
                }
                if let Some(df_edge) = hfs.df_box_edge_weight {
                    theory.insert("df_box_edge_weight".into(), serde_json::json!(df_edge));
                }
                if let Some(df_model) = hfs.df_magnetization_model {
                    theory.insert("df_magnetization_model".into(), serde_json::to_value(df_model)?);
                }
                let theory = serde_json::Value::Object(theory);
                let mut output = serde_json::json!({
                    "species": hfs.species,
                    "state": hfs.state,
                    "a_mhz": hfs.a_mhz,
                    "b_mhz": hfs.b_mhz,
                    "method": hfs.methods,
                    "levels_of_theory": theory,
                    "bohr_weisskopf_rel_shift": hfs.bohr_weisskopf_rel_shift,
                    "box_edge_weight": hfs.box_edge_weight,
                    "ccsd_converged": hfs.ccsd_converged,
                    "nuclear": hfs.nuclear,
                });
                if let Some(scaling) = hfs.qdt_scaling {
                    output["qdt_scaling"] = serde_json::to_value(scaling)?;
                }
                if let Some(warning) = hfs.box_warning {
                    output["box_warning"] = serde_json::json!(warning);
                }
                if let Some(reason) = hfs.b_reason {
                    output["b_reason"] = serde_json::json!(reason);
                }
                if let Some(stored) = hfs.stored_measurement {
                    output["stored"] = serde_json::to_value(stored)?;
                }
                println!("{}", serde_json::to_string_pretty(&output)?);
            } else {
                println!("Hyperfine {} {}", hfs.species, hfs.state);
                println!("  A = {:.8} MHz ({method_label})", hfs.a_mhz);
                if let Some(b) = hfs.b_mhz {
                    let b_label = if hfs.methods.contains(&Method::BoundStateQed) {
                        hfs.methods
                            .iter()
                            .copied()
                            .filter(|&m| m != Method::BoundStateQed)
                            .map(|m| m.display_name())
                            .collect::<Vec<_>>()
                            .join(" + ")
                    } else {
                        method_label.clone()
                    };
                    println!("  B = {b:.8} MHz ({b_label})");
                } else if let Some(reason) = hfs.b_reason {
                    println!("  B unavailable ({reason})");
                }
                if let Some(scaling) = hfs.qdt_scaling {
                    println!(
                        "  QDT scaling   anchor {} (ν₀={:.6}, dν/dn={:.6}) → ν={:.6}, dν/dn={:.6} (×{:.6e})",
                        scaling.anchor_state,
                        scaling.anchor_qdt.nu,
                        scaling.anchor_qdt.dnu_dn,
                        scaling.target_qdt.nu,
                        scaling.target_qdt.dnu_dn,
                        scaling.scale_factor
                    );
                    if let Some(coefs) = scaling.ritz_coefficients {
                        let list =
                            coefs.iter().map(|c| format!("{c}")).collect::<Vec<_>>().join(", ");
                        println!("  Ritz coeffs   [{list}]");
                    }
                }
                if matches!(method, Method::EaEomCcsd | Method::EaEomCcsdt)
                    || hfs.methods.contains(&Method::BoundStateQed)
                {
                    let df_note = match hfs.df_box_edge_weight {
                        Some(w) if w > 1e-4 => {
                            format!(" (DF cavity wall-compressed, outer-10% weight {w:.2e})")
                        }
                        _ => String::new(),
                    };
                    if let Some(a_df) = hfs.a_df_mhz {
                        println!("  Dirac-Fock A = {a_df:.8} MHz{df_note}");
                    }
                    if let Some(b_df) = hfs.b_df_mhz {
                        println!("  Dirac-Fock B = {b_df:.8} MHz{df_note}");
                    }
                } else if method == Method::DeaEomCcsd {
                    if let Some(a_ci) = hfs.a_2p_ci_mhz {
                        println!("  2p CI A = {a_ci:.8} MHz");
                    }
                    if let Some(b_ci) = hfs.b_2p_ci_mhz {
                        println!("  2p CI B = {b_ci:.8} MHz");
                    }
                }
                let shift_label = match hfs.nuclear.magnetization_model {
                    fugu::HyperfineMagnetizationModel::DipoleZemach { .. }
                    | fugu::HyperfineMagnetizationModel::EvaluatedZemach { .. } => {
                        "Zemach finite-size shift"
                    }
                    _ => "Bohr-Weisskopf shift",
                };
                println!("  {shift_label}  {:+.6}%", 100.0 * hfs.bohr_weisskopf_rel_shift);
                println!(
                    "  nuclear spin I = {}, μ = {} μ_N ({})",
                    hfs.nuclear.spin, hfs.nuclear.mu_n, hfs.nuclear.source
                );
                if let (Some(q), Some(source)) = (hfs.nuclear.q_barn, hfs.nuclear.q_source) {
                    println!("  nuclear quadrupole moment Q = {q} b ({source})");
                }
                if let Some(stored) = hfs.stored_measurement {
                    println!("  stored measurement  {:.8} MHz ({})", stored.a_mhz, stored.source);
                }
            }
        }
        Commands::Series { species, l, j, s, f, n_min, n_max } => {
            let data = load_species(cli, species.as_deref())?;
            if data.is_one_valence() {
                let j_val = if *j == 0.0 { *l as f64 + 0.5 } else { *j };
                let species_name = data.species.clone();
                let levels: Vec<_> = if data.atomic_number() == data.z_net {
                    (*n_min..=*n_max)
                        .map(|n| -> Result<_> {
                            let sp = StateSpec {
                                n,
                                l: *l,
                                s: 0.5,
                                j: j_val,
                                f: None,
                                nu_target: None,
                                odd_parity: false,
                            };
                            let lv = fugu::alkali::HydrogenSpectrum::PointDirac.level(
                                &data,
                                &sp,
                                cache.as_deref(),
                            )?;
                            let unc = alkali_level_unc(&data, &lv);
                            Ok((lv, unc))
                        })
                        .collect::<Result<Vec<_>>>()?
                } else {
                    let atom = AlkaliAtom::new_with_cache(data, cache.as_deref())?;
                    (*n_min..=*n_max)
                        .map(|n| {
                            let lv = atom.level(n, *l, j_val);
                            let unc = alkali_level_unc(&atom.data, &lv);
                            (lv, unc)
                        })
                        .collect()
                };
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
                        species_name,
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
                if *n_min > *n_max {
                    bail!("invalid range: --n-min ({n_min}) must be <= --n-max ({n_max})");
                }
                let atom = DivalentAtom::new(data)?.with_cache_dir(cache);
                let entries: Vec<_> = atom
                    .series_results(*l, *s, *j, *n_min, *n_max)
                    .into_iter()
                    .map(|(n, res)| {
                        (
                            n,
                            res.and_then(|mut lv| {
                                atom.resolve_correlated_gj(&mut lv)?;
                                let u = divalent_level_unc(&atom.data, &lv);
                                Ok((lv, u))
                            }),
                        )
                    })
                    .collect();
                if cli.json {
                    #[derive(Serialize)]
                    #[serde(untagged)]
                    enum Row<'a> {
                        Resolved {
                            #[serde(flatten)]
                            level: &'a fugu::DivalentLevel,
                            uncertainty: &'a fugu::uncertainty::LevelUncertainty,
                        },
                        Unavailable {
                            n: usize,
                            status: &'static str,
                            reason: String,
                        },
                    }
                    let rows: Vec<_> = entries
                        .iter()
                        .map(|(n, entry)| match entry {
                            Ok((lv, u)) => Row::Resolved { level: lv, uncertainty: u },
                            Err(err) => Row::Unavailable {
                                n: *n,
                                status: "unavailable",
                                reason: err.to_string(),
                            },
                        })
                        .collect();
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
                    for (n, entry) in &entries {
                        match entry {
                            Ok((lv, u)) => {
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
                            Err(err) => {
                                println!("  {:>4}  unavailable ({err})", n);
                            }
                        }
                    }
                    if let Some((_, u)) =
                        entries.iter().rev().find_map(|(_, entry)| entry.as_ref().ok())
                    {
                        println!("  est. 1σ: {}", u.basis);
                        if let Some(ref c) = u.caveat {
                            println!("  caveat: {c}");
                        }
                    }
                }
            }
        }
        Commands::Transition(args) => crate::transition::run(cli, args)?,
        Commands::FitIsotopeShifts { rows } => crate::isotope_fit::run(rows, &cli.holdout)?,
        Commands::Lifetime { species, state, temp } => {
            let (data, state_str) = match resolve_species_and_state(cli, species, state.as_deref())
            {
                Ok(pair) => pair,
                Err(err)
                    if cli.ab_initio_z.is_none() && cli.atom_file.is_none() && state.is_some() =>
                {
                    let derived = fugu::isotope_fit::IsotopeShiftData::for_species(species)
                        .and_then(|ds| ds.derive_atom(species).ok());
                    match derived {
                        Some((atom, _)) => (atom, state.clone().unwrap()),
                        None => return Err(err),
                    }
                }
                Err(err) => return Err(err),
            };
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
            const PI_UNAVAILABLE: &str =
                "Direct BBR photoionization is not modeled for divalent or hyperfine MQDT states.";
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
                    fields.push("tau_total_us");
                    if res.tau_total_with_pi_us.is_some() {
                        fields.push("tau_total_with_pi_us");
                    }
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
                });
                if res.rate_bbr_pi_s_inv.is_none() {
                    output["bbr_pi_reason"] = serde_json::json!(PI_UNAVAILABLE);
                } else {
                    output["field_methods"]["rate_bbr_pi_s_inv"] =
                        serde_json::to_value(res.rate_methods(false, false, true))?;
                    output["field_methods"]["tau_total_with_pi_us"] =
                        serde_json::to_value(res.rate_methods(true, true, true))?;
                }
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
                match res.rate_bbr_pi_s_inv.zip(res.tau_total_with_pi_us) {
                    Some((rate, tau)) if rate > 0.0 => {
                        println!("  incl. BBR PI     {tau:.2} μs   (Γ_PI = {rate:.1} s⁻¹)");
                    }
                    Some((rate, _)) => println!("  BBR PI rate      {rate} s⁻¹"),
                    None => println!("  BBR PI unavailable. {PI_UNAVAILABLE}"),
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
            let data = load_species(cli, Some(species.as_str()))?;
            let res = if data.is_one_valence() {
                let atom = AlkaliAtom::new_with_cache(data, cache.as_deref())?;
                compute_cooling_properties(&atom)
            } else {
                let atom = DivalentAtom::new(data)?.with_cache_dir(cache);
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
        Commands::CatalogExport { out_dir, species, n_step, cores_only } => {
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
            if *cores_only {
                let (cores_dir, count) =
                    datasheet::export::export_cores_only(out_dir, &sp_list, cache.as_deref())?;
                if cli.json {
                    println!(
                        "{}",
                        serde_json::json!({
                            "out_dir": out_dir,
                            "cores_dir": cores_dir,
                            "core_count": count,
                        })
                    );
                } else {
                    println!("Exported {} relativistic cores to {}", count, cores_dir.display());
                }
            } else {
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
        _ => unreachable!("run called with unrelated command"),
    }
    Ok(())
}
