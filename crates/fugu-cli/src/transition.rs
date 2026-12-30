//! Transition properties and fitted centroid isotope shifts.

use anyhow::{bail, ensure, Context, Result};
use clap::Args as ClapArgs;
use serde::Serialize;

use fugu::constants::{omega_au_to_wavelength_nm, CM_TO_GHZ, HA_TO_GHZ};
use fugu::isotope_fit::IsotopeShiftData;
use fugu::uncertainty::{
    alkali_level_unc, alkali_transition_freq_unc_ghz, divalent_level_unc,
    divalent_single_photon_drive_unc, divalent_transition_freq_unc_ghz, hyperfine_level_unc,
    single_photon_drive_unc, TransitionUncertainty, E1_UNCERTAINTY_UNAVAILABLE,
    ONE_VALENCE_HFS_UNCERTAINTY_UNAVAILABLE,
};
use fugu::{
    compute_single_photon_drive, AlkaliAtom, AtomData, DivalentAtom, E1Source, HyperfineMqdtAtom,
    Method, SinglePhotonDriveResult, StateSpec,
};

use crate::{load_species, Cli};

#[derive(ClapArgs, Debug)]
pub(super) struct Args {
    /// Isotope name (or state1 when --ab-initio-z is set)
    species: String,
    /// Initial state label (or state2 when --ab-initio-z is set)
    state1: String,
    /// Final state label (e.g. 5P3/2, 4D5/2, 70P3/2, 15_1D2)
    state2: Option<String>,
    /// Multipole order: e1 (electric dipole) or e2 (electric quadrupole)
    #[arg(long, default_value = "e1")]
    multipole: String,
    /// Optional oscillating electric field amplitude in V/m for a single-photon Rabi rate
    #[arg(long)]
    e_field_v_m: Option<f64>,
    /// Report the isotope shift relative to this mass number instead of the catalog reference
    #[arg(long)]
    isotope_reference: Option<u32>,
    /// Evaluate the shift fit alone, including fitted labels outside the electronic model
    #[arg(long)]
    isotope_shift_only: bool,
    /// Diagnose only the linear Dirac–Fock field shift against --isotope-reference (no mass shift or fit)
    #[arg(
        long,
        requires = "isotope_reference",
        conflicts_with_all = ["isotope_shift_only", "e_field_v_m", "multipole"]
    )]
    field_shift_only: bool,
    /// Compute signed one-valence Dirac–Fock mass and field shifts without the King fit
    #[arg(long, requires = "isotope_reference", conflicts_with_all = ["isotope_shift_only", "field_shift_only", "normal_mass_shift_only", "cc_isotope_shift", "e_field_v_m", "multipole"])]
    df_isotope_shift: bool,
    /// Compute signed one-valence correlated EA-CCSD mass and field shifts without the King fit
    #[arg(long, requires = "isotope_reference", conflicts_with_all = ["isotope_shift_only", "field_shift_only", "normal_mass_shift_only", "df_isotope_shift", "e_field_v_m", "multipole"])]
    cc_isotope_shift: bool,
    /// Maximum partial wave l_max for --cc-isotope-shift (defaults to 3)
    #[arg(long, requires = "cc_isotope_shift")]
    cc_l_max: Option<usize>,
    /// Virtual orbitals per kappa for --cc-isotope-shift (defaults to 14)
    #[arg(long, requires = "cc_isotope_shift")]
    cc_n_virt: Option<usize>,
    /// Radial B-spline spans for --cc-isotope-shift (defaults to 32)
    #[arg(long, requires = "cc_isotope_shift")]
    cc_n_spans: Option<usize>,
    /// Minimum active core orbital energy in Ha for --cc-isotope-shift (defaults to -5.0; always activates at least the outermost core shell; 0.0 correlates all core shells)
    #[arg(long, requires = "cc_isotope_shift", allow_hyphen_values = true)]
    cc_core_min_ha: Option<f64>,
    /// Add leading point-nucleus recoil and one-loop bound-state QED for light one-electron transitions
    #[arg(
        long,
        conflicts_with_all = ["isotope_shift_only", "field_shift_only", "df_isotope_shift", "cc_isotope_shift", "normal_mass_shift_only", "isotope_reference"]
    )]
    bound_qed: bool,
    /// Report only the signed leading normal mass shift from the electronic transition frequency
    #[arg(
        long, requires = "isotope_reference",
        conflicts_with_all = ["isotope_shift_only", "field_shift_only", "cc_isotope_shift", "e_field_v_m", "multipole"]
    )]
    normal_mass_shift_only: bool,
}

#[derive(Serialize)]
#[serde(untagged)]
enum Shift {
    Available {
        isotope_shift_mhz: f64,
        isotope_shift_reference: String,
        isotope_shift_sigma_mhz: f64,
        isotope_shift_rows: Vec<String>,
        isotope_shift_degrees_of_freedom: usize,
        isotope_shift_sigma_scale: f64,
        #[serde(skip_serializing_if = "Option::is_none")]
        isotope_shift_sigma_scale_basis: Option<&'static str>,
        isotope_shift_information_only: bool,
    },
    Unavailable {
        isotope_shift_reason: String,
    },
}

impl Shift {
    fn print(&self) {
        match self {
            Self::Available {
                isotope_shift_mhz,
                isotope_shift_sigma_mhz,
                isotope_shift_reference,
                isotope_shift_sigma_scale,
                isotope_shift_information_only,
                ..
            } => {
                println!("  isotope shift    {isotope_shift_mhz:+.6} ± {isotope_shift_sigma_mhz:.6} MHz relative to {isotope_shift_reference}");
                if *isotope_shift_sigma_scale > 1.0 {
                    println!("  shift uncertainty multiplied by the species Birge ratio {isotope_shift_sigma_scale:.6}");
                }
                if *isotope_shift_information_only {
                    println!(
                        "  one isotope pair in the fit, so it can only reconstruct retained groups"
                    );
                }
            }
            Self::Unavailable { isotope_shift_reason } => {
                println!("  isotope shift    {isotope_shift_reason}")
            }
        }
    }
}

#[derive(Serialize)]
struct IsotopeOutput<'a> {
    species: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    isotope_model: Option<&'a str>,
    #[serde(flatten)]
    shift: Shift,
}

#[derive(Serialize)]
struct Output<'a> {
    #[serde(flatten)]
    isotope: IsotopeOutput<'a>,
    state1: &'a str,
    state2: &'a str,
    multipole: &'a str,
    frequency_ghz: f64,
    wavelength_nm: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    unshifted_frequency_ghz: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    frequency_reference: Option<&'a str>,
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
    #[serde(skip_serializing_if = "Option::is_none")]
    e1_source: Option<E1Source>,
    #[serde(skip_serializing_if = "Option::is_none")]
    e1_note: Option<String>,
    stored_literature: bool,
    stored_literature_fields: Vec<&'static str>,
    uncertainty: Option<TransitionUncertainty>,
    #[serde(skip_serializing_if = "Option::is_none")]
    uncertainty_note: Option<&'static str>,
}

#[derive(Clone)]
struct Correction {
    atom: AtomData,
    mhz: f64,
    sigma_mhz: f64,
}

struct OneValenceCentroid {
    signed_freq_ghz: f64,
    sigma_ghz: f64,
    applied_correction: Option<Correction>,
    electronic_methods: Vec<Method>,
    electronic_spectrum: Option<String>,
}

fn choose_one_valence_centroid(
    direct_data: &AtomData,
    d_lv1: &fugu::AlkaliLevel,
    d_lv2: &fugu::AlkaliLevel,
    isotope_model: Option<&str>,
    candidate: Option<(&AtomData, &fugu::AlkaliLevel, &fugu::AlkaliLevel, Correction)>,
) -> OneValenceCentroid {
    if (d_lv1.n, d_lv1.l, d_lv1.j) == (d_lv2.n, d_lv2.l, d_lv2.j) {
        return OneValenceCentroid {
            signed_freq_ghz: 0.0,
            sigma_ghz: 0.0,
            applied_correction: None,
            electronic_methods: d_lv1.methods.clone(),
            electronic_spectrum: Some(d_lv1.method.clone()),
        };
    }
    let direct_sigma = alkali_transition_freq_unc_ghz(direct_data, d_lv1, d_lv2);
    if let Some((ref_data, r_lv1, r_lv2, corr)) = candidate {
        let ref_sigma = alkali_transition_freq_unc_ghz(ref_data, r_lv1, r_lv2);
        let shifted_sigma = ref_sigma.hypot(corr.sigma_mhz * 1.0e-3);
        if isotope_model.is_some() || shifted_sigma < direct_sigma {
            let mut electronic_methods = Method::combine(&r_lv1.methods, &r_lv2.methods);
            Method::extend(&mut electronic_methods, [Method::IsotopeFit]);
            let electronic_spectrum = (r_lv1.method == r_lv2.method).then(|| r_lv1.method.clone());
            return OneValenceCentroid {
                signed_freq_ghz: (r_lv1.binding_energy_ghz - r_lv2.binding_energy_ghz)
                    + corr.mhz * 1.0e-3,
                sigma_ghz: shifted_sigma,
                applied_correction: Some(corr),
                electronic_methods,
                electronic_spectrum,
            };
        }
    }
    let electronic_methods = Method::combine(&d_lv1.methods, &d_lv2.methods);
    let electronic_spectrum = (d_lv1.method == d_lv2.method).then(|| d_lv1.method.clone());
    OneValenceCentroid {
        signed_freq_ghz: d_lv1.binding_energy_ghz - d_lv2.binding_energy_ghz,
        sigma_ghz: direct_sigma,
        applied_correction: None,
        electronic_methods,
        electronic_spectrum,
    }
}

fn select_one_valence_centroid(
    data: &AtomData,
    isotope_model: Option<&str>,
    s1: &StateSpec,
    s2: &StateSpec,
    correction: Option<Correction>,
    cache: Option<&std::path::Path>,
) -> Result<OneValenceCentroid> {
    let direct_atom = AlkaliAtom::new_with_cache(data.clone(), cache)?;
    let d_lv1 = direct_atom.level(s1.n, s1.l, s1.j);
    let d_lv2 = direct_atom.level(s2.n, s2.l, s2.j);
    if (s1.n, s1.l, s1.j) == (s2.n, s2.l, s2.j) {
        return Ok(choose_one_valence_centroid(
            &direct_atom.data,
            &d_lv1,
            &d_lv2,
            isotope_model,
            None,
        ));
    }
    if let Some(corr) = correction {
        let ref_atom = AlkaliAtom::new_with_cache(corr.atom.clone(), cache)?;
        let r_lv1 = ref_atom.level(s1.n, s1.l, s1.j);
        let r_lv2 = ref_atom.level(s2.n, s2.l, s2.j);
        return Ok(choose_one_valence_centroid(
            &direct_atom.data,
            &d_lv1,
            &d_lv2,
            isotope_model,
            Some((&ref_atom.data, &r_lv1, &r_lv2, corr)),
        ));
    }
    Ok(choose_one_valence_centroid(&direct_atom.data, &d_lv1, &d_lv2, isotope_model, None))
}

fn has_unquantified_one_valence_hfs(lv: &fugu::AlkaliLevel) -> bool {
    lv.hyperfine.as_ref().is_some_and(|h| {
        !h.methods.iter().all(|m| matches!(m, Method::StoredCatalog | Method::AngularAlgebra))
    })
}

fn one_valence_resolved_sigma_ghz(
    data: &AtomData,
    centroid_sigma_ghz: f64,
    lv1: &fugu::AlkaliLevel,
    lv2: &fugu::AlkaliLevel,
) -> (Option<f64>, Option<&'static str>) {
    if has_unquantified_one_valence_hfs(lv1) || has_unquantified_one_valence_hfs(lv2) {
        return (None, Some(ONE_VALENCE_HFS_UNCERTAINTY_UNAVAILABLE));
    }
    let hfs_sigma_ghz = match data.ground_hfs_ghz.as_ref() {
        Some(g) if g.value.abs() > 0.0 => {
            let h1_mhz = lv1.hyperfine.as_ref().map_or(0.0, |h| h.shift_mhz);
            let h2_mhz = lv2.hyperfine.as_ref().map_or(0.0, |h| h.shift_mhz);
            let dh_ghz = (h2_mhz - h1_mhz) * 1.0e-3;
            (dh_ghz.abs() / g.value.abs()) * g.uncertainty.unwrap_or(0.0)
        }
        _ => 0.0,
    };
    (Some(centroid_sigma_ghz.hypot(hfs_sigma_ghz)), None)
}

fn prediction(
    data: &AtomData,
    dataset: &IsotopeShiftData,
    labels: (&str, &str),
    comparison: Option<u32>,
    holdout: &[String],
) -> Result<(Shift, Option<Correction>), String> {
    let requested = data
        .nuclear_record()
        .ok_or_else(|| format!("no evaluated nuclear data for {}", data.species))?;
    let reference = dataset.reference_atom().map_err(|err| err.to_string())?;
    let base = reference.nuclear_record().expect("catalog reference has nuclear data").a;
    let fit = dataset.fit(holdout)?;
    let (lower, upper) = labels;
    let a = comparison.unwrap_or(base);
    let scale = dataset.prediction_sigma_scale();
    let compared = fit.shift_mhz(&dataset.species, lower, upper, a, requested.a);
    let absolute = if base == requested.a || lower == upper {
        None
    } else if a == base {
        compared.as_ref().ok().copied()
    } else {
        fit.shift_mhz(&dataset.species, lower, upper, base, requested.a).ok()
    };
    let correction =
        absolute.map(|(mhz, sigma)| Correction { atom: reference, mhz, sigma_mhz: sigma * scale });
    let shift = match compared {
        Ok((shift, sigma)) => Shift::Available {
            isotope_shift_mhz: shift,
            isotope_shift_reference: format!("{a}{}", dataset.species),
            isotope_shift_sigma_mhz: sigma * scale,
            isotope_shift_rows: fit.rows_used,
            isotope_shift_degrees_of_freedom: fit.dof,
            isotope_shift_sigma_scale: scale,
            isotope_shift_sigma_scale_basis: (scale > 1.0).then_some("species Birge ratio"),
            isotope_shift_information_only: fit.information_only,
        },
        Err(reason) => Shift::Unavailable { isotope_shift_reason: reason },
    };
    Ok((shift, correction))
}

const CCSD_ISOTOPE_LIMITS: &str = "Correlated Dirac–Coulomb EA-CCSD finite-field mass and field shifts with relaxed core and relativistic Shabaev recoil (NMS + SMS). Omits triples, QED/Breit recoil, and King fit. Method uncertainty unavailable.";

const CCSD_ISOTOPE_METHODS: [Method; 5] = [
    Method::DiracFock,
    Method::Ccsd,
    Method::EaEomCcsd,
    Method::NormalMassShift,
    Method::SpecificMassShift,
];

fn print_ccsd_isotope_shift(
    cli: &Cli,
    data: &AtomData,
    isotope_model: Option<&str>,
    labels: (&str, &str),
    reference: u32,
    shift: &fugu::dcb::isotope_shift::CcsdIsotopeShift,
    fallback: Option<(&str, String)>,
) -> Result<()> {
    let (label1, label2) = labels;
    if cli.json {
        let mut out = serde_json::json!({
            "species": data.species,
            "state1": label1,
            "state2": label2,
            "isotope_shift_mhz": shift.isotope_shift_mhz,
            "components": shift,
            "limitations": CCSD_ISOTOPE_LIMITS,
            "uncertainty_status": "unavailable",
        });
        if let Some(model) = isotope_model {
            out["isotope_model"] = serde_json::json!(model);
        }
        if let Some((reason, ref_label)) = &fallback {
            out["isotope_shift_reference"] = serde_json::json!(ref_label);
            out["isotope_shift_fallback"] = serde_json::json!("ccsd_isotope_shift");
            out["isotope_shift_fallback_reason"] = serde_json::json!(reason);
        }
        println!(
            "{}",
            serde_json::to_string_pretty(&crate::with_methods(out, &CCSD_ISOTOPE_METHODS)?)?
        );
    } else {
        let tag = if fallback.is_some() { "EA-CCSD holdout fallback" } else { "EA-CCSD" };
        println!("{} {label1} → {label2}, requested minus A={reference} ({tag})", data.species);
        if let Some((reason, _)) = &fallback {
            println!("  Fit unavailable: {reason}");
        }
        println!("  Normal mass    {:+.8} MHz", shift.normal.normal_mass_shift_mhz);
        println!("  Specific mass  {:+.8} MHz", shift.specific_mass_shift_mhz);
        println!("  Field          {:+.8} MHz", shift.field_shift_mhz);
        println!("  Total          {:+.8} MHz", shift.isotope_shift_mhz);
        if shift.rydberg_extrapolated.iter().any(|&r| r) {
            println!(
                "  Rydberg anchor extrapolation: state1={}, state2={}",
                shift.rydberg_extrapolated[0], shift.rydberg_extrapolated[1]
            );
        }
        println!("{CCSD_ISOTOPE_LIMITS}");
    }
    Ok(())
}

fn is_underdetermined_isotope_reason(reason: &str, has_holdout: bool) -> bool {
    reason.starts_with("retained rows do not determine the shift of ")
        || reason == "no isotope-shift fit for this electronic model"
        || (has_holdout && reason.ends_with(" by retained transitions"))
}

fn try_ccsd_isotope_shift_fallback(
    cli: &Cli,
    args: &Args,
    data: &AtomData,
    isotope_model: Option<&str>,
    dataset: Option<&IsotopeShiftData>,
    labels: (&str, &str),
    reason: &str,
) -> Result<bool> {
    if !is_underdetermined_isotope_reason(reason, !cli.holdout.is_empty())
        || cli.ab_initio_z.is_some()
        || !data.is_one_valence()
        || data.z_net == 0
        || data.atomic_number() == data.z_net
    {
        return Ok(false);
    }
    let (Ok(s1), Ok(s2)) = (StateSpec::parse(labels.0), StateSpec::parse(labels.1)) else {
        return Ok(false);
    };
    let basis = fugu::dcb::isotope_shift::CcsdIsotopeConfig::default();
    let eligible_state = |s: &StateSpec| {
        let valid_j = if s.l == 0 {
            s.j == 0.5
        } else {
            s.j == (s.l as f64 - 0.5) || s.j == (s.l as f64 + 0.5)
        };
        s.s == 0.5 && valid_j && s.f.is_none() && s.l <= basis.l_max && s.n >= data.n_base(s.l)
    };
    if (s1.n == s2.n && s1.l == s2.l && s1.j == s2.j)
        || !eligible_state(&s1)
        || !eligible_state(&s2)
    {
        return Ok(false);
    }
    let Some(reference) = args.isotope_reference.or_else(|| {
        dataset
            .and_then(|ds| ds.reference_atom().ok())
            .and_then(|atom| atom.nuclear_record().map(|n| n.a))
    }) else {
        return Ok(false);
    };
    let cache = crate::cache_dir_for(cli);
    let shift = fugu::dcb::isotope_shift::ccsd_isotope_shift_cached(
        data,
        reference,
        [&s1, &s2],
        basis,
        cache.as_deref(),
    )?;
    let ref_species = dataset
        .map(|d| d.species.as_str())
        .unwrap_or_else(|| data.species.trim_start_matches(|c: char| c.is_ascii_digit()));
    let (l1, l2) = (s1.display_label(), s2.display_label());
    print_ccsd_isotope_shift(
        cli,
        data,
        isotope_model,
        (&l1, &l2),
        reference,
        &shift,
        Some((reason, format!("{reference}{ref_species}"))),
    )?;
    Ok(true)
}

pub(super) fn run(cli: &Cli, args: &Args) -> Result<()> {
    if args.field_shift_only
        || args.normal_mass_shift_only
        || args.df_isotope_shift
        || args.cc_isotope_shift
    {
        let flag = if args.field_shift_only {
            "--field-shift-only"
        } else if args.df_isotope_shift {
            "--df-isotope-shift"
        } else if args.cc_isotope_shift {
            "--cc-isotope-shift"
        } else {
            "--normal-mass-shift-only"
        };
        // Check global flags before load_species can start an ab initio calculation.
        ensure!(
            cli.ab_initio_z.is_none(),
            "{flag} requires a named isotope and cannot be used with --ab-initio-z"
        );
        ensure!(cli.holdout.is_empty(), "{flag} cannot be used with --holdout");
    }
    let (requested, label1, label2) = match args.state2.as_deref() {
        Some(state2) => (Some(args.species.as_str()), args.state1.as_str(), state2),
        None if cli.ab_initio_z.is_some() => (None, args.species.as_str(), args.state1.as_str()),
        None => bail!("missing <STATE2> argument for species '{}'", args.species),
    };
    let dataset = requested
        .filter(|_| cli.atom_file.is_none() && cli.ab_initio_z.is_none())
        .and_then(IsotopeShiftData::for_species);
    let (data, isotope_model) = match load_species(cli, requested) {
        Ok(data) => (data, None),
        Err(err) => {
            let Some((dataset, isotope)) = dataset.zip(requested) else { return Err(err) };
            let (data, model) = dataset.derive_atom(isotope)?;
            (data, Some(model))
        }
    };

    if args.normal_mass_shift_only {
        return print_normal_mass_shift(
            cli,
            data,
            isotope_model.as_deref(),
            label1,
            label2,
            args.isotope_reference.ok_or_else(|| anyhow::anyhow!("missing --isotope-reference"))?,
        );
    }

    if args.cc_isotope_shift {
        let reference =
            args.isotope_reference.ok_or_else(|| anyhow::anyhow!("missing --isotope-reference"))?;
        let mut basis = fugu::dcb::isotope_shift::CcsdIsotopeConfig::default();
        if let Some(l_max) = args.cc_l_max {
            basis.l_max = l_max;
        }
        if let Some(n_virt) = args.cc_n_virt {
            basis.n_virt_per_kappa = n_virt;
        }
        if let Some(n_spans) = args.cc_n_spans {
            basis.n_spans = n_spans;
        }
        if let Some(core_min) = args.cc_core_min_ha {
            anyhow::ensure!(
                core_min.is_finite() && core_min <= 0.0,
                "--cc-core-min-ha must be finite and <= 0.0 (got {core_min})"
            );
            basis.core_min_energy_au = (core_min < 0.0).then_some(core_min);
        }
        let cache = crate::cache_dir_for(cli);
        let shift = fugu::dcb::isotope_shift::ccsd_isotope_shift_cached(
            &data,
            reference,
            [&StateSpec::parse(label1)?, &StateSpec::parse(label2)?],
            basis,
            cache.as_deref(),
        )?;
        return print_ccsd_isotope_shift(
            cli,
            &data,
            isotope_model.as_deref(),
            (label1, label2),
            reference,
            &shift,
            None,
        );
    }
    if args.df_isotope_shift {
        let reference =
            args.isotope_reference.ok_or_else(|| anyhow::anyhow!("missing --isotope-reference"))?;
        let shift = fugu::dcb::isotope_shift::df_isotope_shift(
            &data,
            reference,
            [&StateSpec::parse(label1)?, &StateSpec::parse(label2)?],
        )?;
        let limits = "Dirac–Coulomb mean field with relaxed core and nonrelativistic specific mass shift. No correlation, higher recoil or King fit. Method uncertainty unavailable.";
        if cli.json {
            let out = serde_json::json!({
                "species": data.species, "state1": label1, "state2": label2,
                "isotope_shift_mhz": shift.isotope_shift_mhz,
                "components": shift, "limitations": limits, "uncertainty_status": "unavailable"
            });
            println!(
                "{}",
                serde_json::to_string_pretty(&crate::with_methods(
                    out,
                    &[Method::DiracFock, Method::NormalMassShift, Method::SpecificMassShift]
                )?)?
            );
        } else {
            println!("{} {label1} → {label2}, requested minus A={reference}", data.species);
            println!("  Normal mass    {:+.8} MHz", shift.normal.normal_mass_shift_mhz);
            println!("  Specific mass  {:+.8} MHz", shift.specific_mass_shift_mhz);
            println!("  Field          {:+.8} MHz", shift.field.field_shift_mhz);
            println!("  Total          {:+.8} MHz", shift.isotope_shift_mhz);
            println!("{limits}");
        }
        return Ok(());
    }
    if args.field_shift_only {
        let reference =
            args.isotope_reference.ok_or_else(|| anyhow::anyhow!("missing --isotope-reference"))?;
        let field = fugu::dcb::isotope_shift::field_shift(
            &data,
            reference,
            [&StateSpec::parse(label1)?, &StateSpec::parse(label2)?],
        )?;
        let limits = "Linear Dirac–Coulomb field component only (state2 − state1, requested − reference). No mass shift, correlation or King fit. Method uncertainty unavailable.";
        if cli.json {
            let out = serde_json::json!({
                "species": data.species, "state1": label1, "state2": label2,
                "field_shift": field, "limitations": limits, "uncertainty_status": "unavailable"
            });
            println!(
                "{}",
                serde_json::to_string_pretty(&crate::with_methods(out, &[Method::DiracFock])?)?
            );
        } else {
            println!("{} {label1} → {label2} relative to A={reference}", data.species);
            println!(
                "Dirac–Fock field shift {:+.6} MHz, Δ⟨r²⟩ {:+.6} fm²",
                field.field_shift_mhz, field.delta_r2_fm2
            );
            println!(
                "F {:+.6} MHz/fm² (step spread {:.3e}, basis spread {:.3e} MHz/fm²)",
                field.field_factor_mhz_per_fm2,
                field.step_spread_mhz_per_fm2,
                field.basis_spread_mhz_per_fm2
            );
            println!("{limits}");
        }
        return Ok(());
    }

    let is_hyperfine = [label1, label2].iter().any(|label| label.contains("_F"));
    if is_hyperfine {
        crate::refuse_f(
            "transition",
            isotope_model.is_none()
                && !args.isotope_shift_only
                && args.isotope_reference.is_none()
                && args.e_field_v_m.is_none(),
            &[label1, label2],
        )?;
        return resolved_frequency(cli, data, dataset, label1, label2, args.bound_qed);
    }

    let parsed = if args.isotope_shift_only {
        None
    } else {
        Some((StateSpec::parse(label1)?, StateSpec::parse(label2)?))
    };
    let normal_label =
        |raw: &str| StateSpec::parse(raw).map_or_else(|_| raw.to_owned(), |s| s.display_label());
    let first = normal_label(label1);
    let second = normal_label(label2);
    let (shift, correction) = if args.bound_qed {
        (
            Shift::Unavailable {
                isotope_shift_reason: "bound-state QED already includes exact isotope reduced mass"
                    .to_owned(),
            },
            None,
        )
    } else {
        let result = dataset
            .ok_or_else(|| "no isotope-shift fit for this electronic model".to_owned())
            .and_then(|dataset| {
                prediction(&data, dataset, (&first, &second), args.isotope_reference, &cli.holdout)
            });
        match result {
            Ok(result) => result,
            Err(reason) => (Shift::Unavailable { isotope_shift_reason: reason }, None),
        }
    };
    let out =
        IsotopeOutput { species: &data.species, isotope_model: isotope_model.as_deref(), shift };
    let Some((s1, s2)) = parsed else {
        if let Shift::Unavailable { isotope_shift_reason } = &out.shift {
            if try_ccsd_isotope_shift_fallback(
                cli,
                args,
                &data,
                isotope_model.as_deref(),
                dataset,
                (label1, label2),
                isotope_shift_reason,
            )? {
                return Ok(());
            }
            bail!("{isotope_shift_reason}");
        }
        if cli.json {
            println!(
                "{}",
                serde_json::to_string_pretty(&crate::with_methods(&out, &[Method::IsotopeFit])?)?
            );
        } else {
            out.shift.print();
        }
        return Ok(());
    };

    let is_e2 = args.multipole.eq_ignore_ascii_case("e2");
    ensure!(
        is_e2 || args.multipole.eq_ignore_ascii_case("e1"),
        "unsupported --multipole '{}'; expected 'e1' or 'e2'",
        args.multipole
    );
    let cache = crate::cache_dir_for(cli);
    let correction =
        if !args.bound_qed && data.is_one_valence() && data.atomic_number() != data.z_net {
            let centroid = select_one_valence_centroid(
                &data,
                isotope_model.as_deref(),
                &s1,
                &s2,
                correction,
                cache.as_deref(),
            )?;
            centroid.applied_correction
        } else {
            correction
        };
    let electronic = correction.as_ref().map_or_else(|| data.clone(), |c| c.atom.clone());
    let is_one_valence = electronic.is_one_valence();
    let (mut drive, mut uncertainty, orientation, e1) = if args.bound_qed {
        ensure!(correction.is_none(), "one-electron spectroscopy already includes reduced mass");
        ensure!(
            is_one_valence && electronic.atomic_number() == electronic.z_net,
            "--bound-qed requires a light one-electron atom or ion"
        );
        let atom = AlkaliAtom::new_with_cache(electronic, cache.as_deref())?;
        let drive = fugu::fields::hydrogen_drive(
            &atom,
            &s1,
            &s2,
            &args.multipole,
            args.e_field_v_m,
            fugu::alkali::HydrogenSpectrum::BoundQed,
        )?;
        (drive, None, None, None)
    } else if is_one_valence && electronic.atomic_number() == electronic.z_net {
        let atom = AlkaliAtom::new_with_cache(electronic, cache.as_deref())?;
        let lower = (s1.n, s1.l, s1.j);
        let upper = (s2.n, s2.l, s2.j);
        let drive =
            fugu::fields::point_dirac_drive(&atom, &s1, &s2, &args.multipole, args.e_field_v_m)?;
        let mut uncertainty = single_photon_drive_unc(&atom, lower, upper, &drive);
        uncertainty.caveat = Some(fugu::alkali::POINT_DIRAC_LIMITS.to_string());
        let orientation = correction.as_ref().map(|_| {
            (fugu::alkali::point_dirac_binding_cm(&atom.data, &s1).unwrap_or(0.0)
                - fugu::alkali::point_dirac_binding_cm(&atom.data, &s2).unwrap_or(0.0))
            .signum()
        });
        (drive, Some(uncertainty), orientation, None)
    } else if is_one_valence {
        let atom = AlkaliAtom::new_with_cache(electronic, cache.as_deref())?;
        let lower = (s1.n, s1.l, s1.j);
        let upper = (s2.n, s2.l, s2.j);
        let drive =
            compute_single_photon_drive(&atom, lower, upper, &args.multipole, args.e_field_v_m);
        let uncertainty = single_photon_drive_unc(&atom, lower, upper, &drive);
        let orientation = correction.as_ref().map(|_| {
            (atom.energy_au(s2.n, s2.l, s2.j) - atom.energy_au(s1.n, s1.l, s1.j)).signum()
        });
        (drive, Some(uncertainty), orientation, None)
    } else {
        let atom = DivalentAtom::new(electronic)?.with_cache_dir(crate::cache_dir_for(cli));
        let lower = atom.level(s1.n, s1.l, s1.s.round() as usize, s1.j)?;
        let upper = atom.level(s2.n, s2.l, s2.s.round() as usize, s2.j)?;
        let drive =
            atom.compute_single_photon_drive(&lower, &upper, &args.multipole, args.e_field_v_m);
        let mut uncertainty = divalent_single_photon_drive_unc(&atom.data, &lower, &upper, &drive);
        let e1 = (!is_e2).then(|| {
            let source = atom.e1_source(&lower, &upper);
            let mut note = atom.provenance_for_e1(&lower, &upper).notes.unwrap_or_default();
            if let Some(reason) = atom.e1_table_error() {
                note.push_str(&format!(". CI table unavailable ({reason})"));
            }
            (source, note)
        });
        if let Some((source, _)) = &e1 {
            uncertainty = uncertainty.with_divalent_e1_source(*source);
        }
        let orientation =
            correction.as_ref().map(|_| (upper.energy_au() - lower.energy_au()).signum());
        (drive, Some(uncertainty), orientation, e1)
    };
    let unshifted = correction.as_ref().map(|_| drive.frequency_ghz);
    let unshifted_methods = drive.energy_methods.clone();
    if correction.is_some() {
        Method::extend(&mut drive.energy_methods, [Method::IsotopeFit]);
    }
    if let Some((correction, orientation)) = correction.as_ref().zip(orientation) {
        let frequency = (orientation * drive.frequency_ghz + correction.mhz / 1000.0).abs();
        apply_frequency(
            &mut drive,
            uncertainty.as_mut().context("isotope correction requires a level uncertainty")?,
            frequency,
            correction.sigma_mhz / 1000.0,
            is_e2,
        );
    }

    let states = if is_one_valence { (&first, &second) } else { (&drive.state1, &drive.state2) };
    let (e1_source, e1_note) = e1.unzip();
    let stored_literature = e1_source == Some(E1Source::StoredLiterature);
    let mut stored_literature_fields = Vec::new();
    if stored_literature {
        stored_literature_fields.extend([
            "reduced_e1_ea0",
            "max_m_coupling_au",
            "einstein_a_s_inv",
        ]);
        if drive.omega_rabi_mhz.is_some() {
            stored_literature_fields.push("omega_rabi_mhz");
        }
        if drive.pi_pulse_us.is_some() {
            stored_literature_fields.push("pi_pulse_us");
        }
    }
    let out = Output {
        isotope: out,
        state1: states.0,
        state2: states.1,
        multipole: &drive.multipole,
        frequency_ghz: drive.frequency_ghz,
        wavelength_nm: drive.wavelength_nm,
        unshifted_frequency_ghz: unshifted,
        frequency_reference: correction.as_ref().map(|c| c.atom.species.as_str()),
        reduced_e1_ea0: (!is_e2).then_some(drive.reduced_me_au),
        reduced_e2_ea02: is_e2.then_some(drive.reduced_me_au),
        max_m_coupling_au: drive.max_m_coupling_au,
        einstein_a_s_inv: drive.einstein_a_s_inv,
        e_field_v_m: drive.e_field_v_m,
        intensity_mw_cm2: drive.intensity_mw_cm2,
        omega_rabi_mhz: drive.omega_rabi_mhz,
        pi_pulse_us: drive.pi_pulse_us,
        e1_source,
        e1_note,
        stored_literature,
        stored_literature_fields,
        uncertainty,
        uncertainty_note: if args.bound_qed {
            Some(fugu::alkali::HydrogenSpectrum::BoundQed.limits())
        } else {
            e1_source
                .filter(|&source| source != E1Source::Coulomb)
                .map(|_| E1_UNCERTAINTY_UNAVAILABLE)
        },
    };
    if cli.json {
        let rate_methods = Method::combine(&drive.energy_methods, &drive.matrix_methods);
        let mut json = crate::with_methods(&out, &rate_methods)?;
        let drive_methods = if is_e2 { &rate_methods } else { &drive.matrix_methods };
        json["field_methods"] = serde_json::json!({
            "frequency_ghz": drive.energy_methods,
            "wavelength_nm": drive.energy_methods,
            "unshifted_frequency_ghz": unshifted_methods,
            "isotope_shift_mhz": [Method::IsotopeFit],
            "isotope_shift_sigma_mhz": [Method::IsotopeFit],
            "reduced_e1_ea0": drive.matrix_methods,
            "reduced_e2_ea02": drive.matrix_methods,
            "max_m_coupling_au": drive.matrix_methods,
            "omega_rabi_mhz": drive_methods,
            "pi_pulse_us": drive_methods,
        });
        println!("{}", serde_json::to_string_pretty(&json)?);
    } else {
        print_output(&out, is_one_valence, is_e2);
    }
    Ok(())
}

/// Evaluate just the two electronic levels. A fitted transition can already
/// include recoil and the reported drive frequency has lost its sign.
fn print_normal_mass_shift(
    cli: &Cli,
    data: AtomData,
    model: Option<&str>,
    first: &str,
    second: &str,
    reference: u32,
) -> Result<()> {
    let a = StateSpec::parse(first)?;
    let b = StateSpec::parse(second)?;
    for state in [&a, &b] {
        let l = state.l as f64;
        let spin_ok =
            if data.is_one_valence() { state.s == 0.5 } else { matches!(state.s, 0.0 | 1.0) };
        ensure!(
            state.f.is_none()
                && spin_ok
                && state.n > state.l
                && state.j >= (l - state.s).abs()
                && state.j <= l + state.s
                && (state.j - (l - state.s).abs()).fract() == 0.0,
            "expected an electronic fine-structure state for {}",
            data.species
        );
        if data.is_one_valence() {
            ensure!(state.n >= data.n_base(state.l), "state is occupied in the closed-shell core");
        }
    }
    ensure!((a.n, a.l, a.s, a.j) != (b.n, b.l, b.s, b.j), "expected distinct electronic states");
    let (delta_cm, mut methods) = if data.is_one_valence() {
        let atom = AlkaliAtom::new_with_cache(data.clone(), crate::cache_dir_for(cli).as_deref())?;
        let one = atom.level(a.n, a.l, a.j);
        let two = atom.level(b.n, b.l, b.j);
        (one.binding_energy_cm - two.binding_energy_cm, Method::combine(&one.methods, &two.methods))
    } else {
        let atom = DivalentAtom::new(data.clone())?;
        let one = atom.level(a.n, a.l, a.s as usize, a.j)?;
        let two = atom.level(b.n, b.l, b.s as usize, b.j)?;
        (two.energy_cm - one.energy_cm, Method::combine(&one.methods, &two.methods))
    };
    let nms = fugu::dcb::isotope_shift::normal_mass_shift(
        &data,
        reference,
        delta_cm * CM_TO_GHZ * 1000.0,
    )?;
    Method::extend(&mut methods, [Method::NormalMassShift]);
    let limits = "Leading normal mass component only. Specific mass shift, field shift and King fit excluded. Do not add to an isotope shift that already includes recoil.";
    if cli.json {
        let out = serde_json::json!({
            "species": data.species, "state1": first, "state2": second,
            "isotope_model": model, "normal_mass_shift": nms,
            "limitations": limits, "uncertainty_status": "unavailable"
        });
        println!("{}", serde_json::to_string_pretty(&crate::with_methods(out, &methods)?)?);
    } else {
        println!("{}  {second} − {first}  (reference A={reference})", data.species);
        if let Some(model) = model {
            println!("Electronic model {model}");
        }
        println!("Signed frequency {:+.6} MHz", nms.frequency_mhz);
        println!("K_NMS {:+.6} MHz u", nms.k_nms_mhz_u);
        println!("Normal mass shift {:+.6} MHz (requested − reference)", nms.normal_mass_shift_mhz);
        println!("{limits} Method uncertainty unavailable.");
    }
    Ok(())
}

fn resolved_frequency(
    cli: &Cli,
    data: AtomData,
    dataset: Option<&IsotopeShiftData>,
    label1: &str,
    label2: &str,
    bound_qed: bool,
) -> Result<()> {
    let s1 = StateSpec::parse_for_atom(label1, &data)?;
    let s2 = StateSpec::parse_for_atom(label2, &data)?;
    let mut extra_uncertainty_note: Option<&'static str> = None;
    let (
        frequency,
        sigma,
        methods,
        electronic_spectrum,
        electronic_methods,
        hyperfine_methods,
        hyperfine_qdt_scaling,
    ) = if bound_qed {
        ensure!(
            data.is_one_valence() && data.atomic_number() == data.z_net,
            "--bound-qed requires a light one-electron atom or ion"
        );
        let model = fugu::alkali::HydrogenSpectrum::BoundQed;
        let cache = crate::cache_dir_for(cli);
        let lv1 = model.level(&data, &s1, cache.as_deref())?;
        let lv2 = model.level(&data, &s2, cache.as_deref())?;
        let hfs_methods = Method::combine(
            lv1.hyperfine.as_ref().map_or(&[], |h| &h.methods),
            lv2.hyperfine.as_ref().map_or(&[], |h| &h.methods),
        );
        let qdt_map = endpoint_hyperfine_qdt_scaling(&lv1, &lv2);
        (
            lv1.transition_frequency_ghz(&lv2),
            None,
            Method::combine(&lv1.methods, &lv2.methods),
            Some(lv1.method.clone()),
            Some(model.methods()),
            (!hfs_methods.is_empty()).then_some(hfs_methods),
            qdt_map,
        )
    } else if data.is_one_valence() && data.atomic_number() == data.z_net {
        let model = fugu::alkali::HydrogenSpectrum::PointDirac;
        let cache = crate::cache_dir_for(cli);
        let lv1 = model.level(&data, &s1, cache.as_deref())?;
        let lv2 = model.level(&data, &s2, cache.as_deref())?;
        let u1 = alkali_level_unc(&data, &lv1);
        let u2 = alkali_level_unc(&data, &lv2);
        let hfs_methods = Method::combine(
            lv1.hyperfine.as_ref().map_or(&[], |h| &h.methods),
            lv2.hyperfine.as_ref().map_or(&[], |h| &h.methods),
        );
        let qdt_map = endpoint_hyperfine_qdt_scaling(&lv1, &lv2);
        (
            lv1.transition_frequency_ghz(&lv2),
            Some(u1.binding_energy_ghz_unc.hypot(u2.binding_energy_ghz_unc)),
            Method::combine(&lv1.methods, &lv2.methods),
            Some(lv1.method.clone()),
            Some(model.methods()),
            (!hfs_methods.is_empty()).then_some(hfs_methods),
            qdt_map,
        )
    } else if data.is_one_valence() {
        let cache = crate::cache_dir_for(cli);
        let atom = AlkaliAtom::new_with_cache(data.clone(), cache.as_deref())?;
        let lv1 = atom.level_resolved(&s1, false)?;
        let lv2 = atom.level_resolved(&s2, false)?;
        let hfs_methods = Method::combine(
            lv1.hyperfine.as_ref().map_or(&[], |h| &h.methods),
            lv2.hyperfine.as_ref().map_or(&[], |h| &h.methods),
        );
        let qdt_map = endpoint_hyperfine_qdt_scaling(&lv1, &lv2);
        let same_electronic = (s1.n, s1.l, s1.j) == (s2.n, s2.l, s2.j);
        let correction = if !same_electronic && s1.nu_target.is_none() && s2.nu_target.is_none() {
            let e1_lbl = StateSpec { f: None, ..s1.clone() }.display_label();
            let e2_lbl = StateSpec { f: None, ..s2.clone() }.display_label();
            dataset.and_then(|ds| {
                prediction(&data, ds, (&e1_lbl, &e2_lbl), None, &cli.holdout)
                    .ok()
                    .and_then(|(_, corr)| corr)
            })
        } else {
            None
        };
        let centroid =
            select_one_valence_centroid(&data, None, &s1, &s2, correction, cache.as_deref())?;
        let hfs_ghz =
            |lv: &fugu::AlkaliLevel| lv.hyperfine.as_ref().map_or(0.0, |h| h.shift_mhz * 1.0e-3);
        let freq = (centroid.signed_freq_ghz + hfs_ghz(&lv2) - hfs_ghz(&lv1)).abs();
        let (sigma, hfs_note) =
            one_valence_resolved_sigma_ghz(&atom.data, centroid.sigma_ghz, &lv1, &lv2);
        extra_uncertainty_note = hfs_note;
        let methods = Method::combine(&centroid.electronic_methods, &hfs_methods);
        (
            freq,
            sigma,
            methods,
            centroid.electronic_spectrum,
            Some(centroid.electronic_methods),
            (!hfs_methods.is_empty()).then_some(hfs_methods),
            qdt_map,
        )
    } else {
        let cache = crate::cache_dir_for(cli);
        let div = DivalentAtom::new(data.clone())?.with_cache_dir(cache.clone());
        let is_low_n = |st: &StateSpec| {
            st.nu_target.is_none()
                && div.has_low_n_catalog_level(&fugu::DivalentLevel {
                    methods: Vec::new(),
                    n: st.n,
                    l: st.l,
                    s: st.s.round() as usize,
                    j: st.j,
                    energy_cm: 0.0,
                    binding_energy_cm: 0.0,
                    nu: 0.0,
                    quantum_defect: 0.0,
                    open_channel_fraction: 1.0,
                    closed_channel_fractions: Vec::new(),
                    closed_channel_amps: Vec::new(),
                    ls_singlet_amp: 0.0,
                    ls_triplet_amp: 0.0,
                    lande_gj: 0.0,
                    field_methods: Default::default(),
                })
        };
        if is_low_n(&s1) && is_low_n(&s2) {
            let i_nuc = data.nuclear_spin_i.value;
            let validate_f = |st: &StateSpec| -> Result<()> {
                if let Some(f) = st.f {
                    ensure!(
                        i_nuc > 0.0,
                        "hyperfine state {} requires nonzero nuclear spin for {}",
                        st.display_label(),
                        data.species
                    );
                    ensure!(
                        f >= (i_nuc - st.j).abs() - 1.0e-9
                            && f <= i_nuc + st.j + 1.0e-9
                            && ((i_nuc + st.j - f) - (i_nuc + st.j - f).round()).abs() < 1.0e-6,
                        "invalid hyperfine angular momentum F={f} for J={} and I={i_nuc}",
                        st.j
                    );
                }
                Ok(())
            };
            validate_f(&s1)?;
            validate_f(&s2)?;
            let elec_label = |st: &StateSpec| {
                format!(
                    "{}_{}{}{}",
                    st.n,
                    (2.0 * st.s).round() as usize + 1,
                    fugu::constants::l_letter(st.l),
                    st.j.round() as i32
                )
            };
            let (e1_lbl, e2_lbl) = (elec_label(&s1), elec_label(&s2));
            let same_electronic = e1_lbl == e2_lbl;
            let correction = (!same_electronic).then_some(dataset).flatten().and_then(|ds| {
                prediction(&data, ds, (&e1_lbl, &e2_lbl), None, &cli.holdout)
                    .ok()
                    .and_then(|(_, corr)| corr)
            });
            let base_div = match &correction {
                Some(corr) => DivalentAtom::new(corr.atom.clone())?.with_cache_dir(cache.clone()),
                None => div,
            };
            let lv1 = base_div.level(s1.n, s1.l, s1.s.round() as usize, s1.j)?;
            let lv2 = base_div.level(s2.n, s2.l, s2.s.round() as usize, s2.j)?;
            let mut methods = Method::combine(&lv1.methods, &lv2.methods);
            let (mut signed_freq_ghz, mut centroid_sigma_ghz) = if same_electronic {
                (0.0, 0.0)
            } else {
                let s = divalent_transition_freq_unc_ghz(&base_div.data, &lv1, &lv2);
                ((lv2.energy_cm - lv1.energy_cm) * CM_TO_GHZ, s)
            };
            if let Some(corr) = &correction {
                signed_freq_ghz += corr.mhz * 1.0e-3;
                centroid_sigma_ghz = centroid_sigma_ghz.hypot(corr.sigma_mhz * 1.0e-3);
                Method::extend(&mut methods, [Method::IsotopeFit]);
            }
            let mut hfs_shift_mhz = |st: &StateSpec, label: &str| -> Result<f64> {
                let Some(f) = st.f else { return Ok(0.0) };
                if st.j <= 0.0 {
                    return Ok(0.0);
                }
                ensure!(
                    cli.atom_file.is_none() && cli.ab_initio_z.is_none(),
                    "low-n divalent hyperfine A/B shifts do not support --atom-file or --ab-initio-z"
                );
                let hfs = fugu::hyperfine_a::hyperfine_a_with_cache(
                    &data.species,
                    label,
                    cache.as_deref(),
                )
                .map_err(anyhow::Error::msg)?;
                Method::extend(&mut methods, hfs.methods);
                let k = f * (f + 1.0) - i_nuc * (i_nuc + 1.0) - st.j * (st.j + 1.0);
                let mut shift = 0.5 * hfs.a_mhz * k;
                if let Some(b_mhz) = hfs.b_mhz {
                    if st.j >= 1.0 && i_nuc >= 1.0 {
                        shift += b_mhz
                            * (1.5 * k * (k + 1.0)
                                - 2.0 * i_nuc * (i_nuc + 1.0) * st.j * (st.j + 1.0))
                            / (2.0 * i_nuc * (2.0 * i_nuc - 1.0) * 2.0 * st.j * (2.0 * st.j - 1.0));
                    }
                }
                Ok(shift)
            };
            let sh1 = hfs_shift_mhz(&s1, &e1_lbl)?;
            let sh2 = hfs_shift_mhz(&s2, &e2_lbl)?;
            signed_freq_ghz += (sh2 - sh1) * 1.0e-3;
            let has_hfs_shift = (s1.f.is_some() && s1.j > 0.0) || (s2.f.is_some() && s2.j > 0.0);
            let sigma = if has_hfs_shift {
                extra_uncertainty_note =
                    Some("DEA-EOM-CCSD hyperfine A/B uncertainty is unquantified");
                None
            } else {
                Some(centroid_sigma_ghz)
            };
            (signed_freq_ghz.abs(), sigma, methods, None, None, None, None)
        } else {
            let hf = HyperfineMqdtAtom::new(data.clone())?;
            let level = |state: &StateSpec| -> Result<(f64, f64, Vec<Method>)> {
                if state.f.is_some() {
                    let lv = hf.level_resolved(state)?;
                    Ok((lv.energy_cm, hyperfine_level_unc(&lv).binding_energy_ghz_unc, lv.methods))
                } else {
                    let lv = div.level(state.n, state.l, state.s.round() as usize, state.j)?;
                    Ok((
                        lv.energy_cm,
                        divalent_level_unc(&div.data, &lv).binding_energy_ghz_unc,
                        lv.methods,
                    ))
                }
            };
            let (energy1, sigma1, method1) = level(&s1)?;
            let (energy2, sigma2, method2) = level(&s2)?;
            (
                (energy2 - energy1).abs() * CM_TO_GHZ,
                Some(sigma1.hypot(sigma2)),
                Method::combine(&method1, &method2),
                None,
                None,
                None,
                None,
            )
        }
    };
    let wavelength = (frequency > 0.0).then(|| omega_au_to_wavelength_nm(frequency / HA_TO_GHZ));
    let uncertainty_note = bound_qed
        .then_some(fugu::alkali::HydrogenSpectrum::BoundQed.limits())
        .or(extra_uncertainty_note);
    if cli.json {
        let mut out = serde_json::json!({
            "species": data.species,
            "state1": s1.display_label(),
            "state2": s2.display_label(),
            "frequency_ghz": frequency,
            "method": methods,
            "wavelength_nm": wavelength,
            "uncertainty": sigma.map(|sigma| serde_json::json!({
                "frequency_ghz_unc": sigma,
                "wavelength_nm_unc": wavelength.map(|nm| nm * sigma / frequency),
            })),
        });
        if let Some(spec) = electronic_spectrum {
            out["electronic_spectrum"] = serde_json::json!(spec);
        }
        if let Some(elec) = electronic_methods {
            out["electronic_method"] = serde_json::json!(elec);
        }
        if let Some(hfs) = hyperfine_methods {
            out["hyperfine_method"] = serde_json::json!(hfs);
        }
        if let Some(qdt) = hyperfine_qdt_scaling {
            out["hyperfine_qdt_scaling"] = serde_json::to_value(qdt)?;
        }
        if let Some(note) = uncertainty_note {
            out["uncertainty_note"] = serde_json::json!(note);
        }
        println!("{}", serde_json::to_string_pretty(&out)?);
    } else {
        println!(
            "Hyperfine transition {}  {} ↔ {}",
            data.species,
            s1.display_label(),
            s2.display_label()
        );
        if let Some(spec) = electronic_spectrum {
            println!("  spectrum         {spec}");
        }
        if let Some(qdt) = hyperfine_qdt_scaling {
            for (end, scaling) in qdt {
                println!(
                    "  hyperfine QDT    {end} scaled from {} anchor (×{:.6e})",
                    scaling.anchor_state, scaling.scale_factor
                );
            }
        }
        if let Some(sigma) = sigma {
            println!("  frequency        {frequency:.9} ± {sigma:.9} GHz");
        } else {
            println!("  frequency        {frequency:.9} GHz");
        }
        if let Some(wavelength) = wavelength {
            println!("  wavelength       {wavelength:.9} nm");
        }
        if let Some(note) = uncertainty_note {
            println!("  caveat           {note}");
        }
    }
    Ok(())
}

fn endpoint_hyperfine_qdt_scaling(
    lv1: &fugu::AlkaliLevel,
    lv2: &fugu::AlkaliLevel,
) -> Option<std::collections::BTreeMap<&'static str, fugu::QdtHyperfineScaling>> {
    let mut map = std::collections::BTreeMap::new();
    if let Some(qdt) = lv1.hyperfine.as_ref().and_then(|h| h.qdt_scaling.clone()) {
        map.insert("state1", qdt);
    }
    if let Some(qdt) = lv2.hyperfine.as_ref().and_then(|h| h.qdt_scaling.clone()) {
        map.insert("state2", qdt);
    }
    (!map.is_empty()).then_some(map)
}

fn apply_frequency(
    drive: &mut SinglePhotonDriveResult,
    uncertainty: &mut TransitionUncertainty,
    frequency: f64,
    sigma_ghz: f64,
    is_e2: bool,
) {
    let ratio = frequency / drive.frequency_ghz;
    drive.frequency_ghz = frequency;
    drive.wavelength_nm = omega_au_to_wavelength_nm(frequency / HA_TO_GHZ);
    drive.einstein_a_s_inv *= ratio.powi(if is_e2 { 5 } else { 3 });
    uncertainty.frequency_ghz_unc = uncertainty.frequency_ghz_unc.hypot(sigma_ghz);
    uncertainty.wavelength_nm_unc = drive.wavelength_nm * uncertainty.frequency_ghz_unc / frequency;
    if is_e2 {
        drive.omega_rabi_mhz = drive.omega_rabi_mhz.map(|rabi| rabi * ratio);
        drive.pi_pulse_us = drive.pi_pulse_us.map(|pulse| pulse / ratio);
        uncertainty.omega_rabi_mhz_unc = uncertainty.omega_rabi_mhz_unc.map(|sigma| sigma * ratio);
    }
}

fn print_output(out: &Output<'_>, one_valence: bool, is_e2: bool) {
    let kind = if one_valence { "Transition" } else { "Divalent transition" };
    println!(
        "{kind} {}  {} ↔ {}  ({})",
        out.isotope.species, out.state1, out.state2, out.multipole
    );
    println!("──────────────────────────────────────────────────────────────────────");
    let unc = out.uncertainty.as_ref();
    if let Some(u) = unc {
        println!("  frequency        {:.6} ± {:.6} GHz", out.frequency_ghz, u.frequency_ghz_unc);
        println!("  wavelength       {:.6} ± {:.6} nm", out.wavelength_nm, u.wavelength_nm_unc);
    } else {
        println!("  frequency        {:.6} GHz", out.frequency_ghz);
        println!("  wavelength       {:.6} nm", out.wavelength_nm);
    }
    if let Some((frequency, reference)) = out.unshifted_frequency_ghz.zip(out.frequency_reference) {
        println!("  before shift     {frequency:.6} GHz ({reference})");
    }
    if let Some(model) = out.isotope.isotope_model {
        println!("  isotope model    {model}");
    }
    out.isotope.shift.print();
    if is_e2 {
        let q = out.reduced_e2_ea02.unwrap_or(0.0);
        if let Some(sigma) = unc.and_then(|u| u.reduced_e2_ea02_unc) {
            println!("  reduced ⟨‖Q‖⟩    {q:.6} ± {sigma:.6} e a₀²");
        } else {
            println!("  reduced ⟨‖Q‖⟩    {q:.6} e a₀²");
        }
    } else if let Some(uncertainty) = unc.and_then(|u| u.reduced_e1_ea0_unc) {
        println!(
            "  reduced ⟨‖d‖⟩    {:.6} ± {:.6} e a₀",
            out.reduced_e1_ea0.unwrap_or(0.0),
            uncertainty,
        );
    } else {
        println!("  reduced ⟨‖d‖⟩    {:.6} e a₀", out.reduced_e1_ea0.unwrap_or(0.0));
    }
    if let Some(source) = out.e1_source {
        println!(
            "  E1 source        {} ({})",
            source.as_str(),
            out.e1_note.as_deref().unwrap_or("")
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
        if let Some(uncertainty) = unc.and_then(|u| u.omega_rabi_mhz_unc) {
            println!(
                "  Rabi Ω/2π        {rabi:.6} ± {uncertainty:.6} MHz   (π-pulse = {tpi:.4} μs)"
            );
        } else {
            println!("  Rabi Ω/2π        {rabi:.6} MHz   (π-pulse = {tpi:.4} μs)");
        }
    }
    if let Some(u) = unc {
        println!("  est. 1σ          {}", u.basis);
    }
    if let Some(note) = out.uncertainty_note {
        println!("  {note}");
    }
    if !one_valence {
        if let Some(caveat) = unc.and_then(|u| u.caveat.as_ref()) {
            println!("  caveat           {caveat}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_anchor_level(
        data: &AtomData,
        n: usize,
        l: usize,
        j: f64,
        label: &str,
    ) -> fugu::AlkaliLevel {
        let eb_cm = data
            .quantum_defects
            .as_ref()
            .and_then(|qd| qd.low_n_anchors.get(label))
            .expect("anchor present")
            .0;
        fugu::AlkaliLevel {
            methods: vec![Method::StoredCatalog],
            species: data.species.clone(),
            n,
            l,
            j,
            energy_au: -eb_cm / fugu::constants::HA_TO_CM,
            binding_energy_cm: eb_cm,
            binding_energy_ghz: eb_cm * CM_TO_GHZ,
            nu: 1.0,
            quantum_defect: 0.0,
            hyperfine: None,
            method: "calibrated_anchor".to_string(),
        }
    }

    fn mk_correction(species: &str, mhz: f64, sigma_mhz: f64) -> Correction {
        Correction { atom: fugu::load_atom(species).unwrap(), mhz, sigma_mhz }
    }

    #[test]
    fn test_select_one_valence_centroid_policies_and_reversal() {
        let rb85 = fugu::load_atom("85Rb").unwrap();
        let rb87 = fugu::load_atom("87Rb").unwrap();
        let rb85_s = mk_anchor_level(&rb85, 5, 0, 0.5, "5S1/2");
        let rb85_p = mk_anchor_level(&rb85, 5, 1, 0.5, "5P1/2");
        let rb87_s = mk_anchor_level(&rb87, 5, 0, 0.5, "5S1/2");
        let rb87_p = mk_anchor_level(&rb87, 5, 1, 0.5, "5P1/2");
        // shifted_sigma < direct_sigma: applies isotope_fit and is symmetric under reversal.
        let fwd = choose_one_valence_centroid(
            &rb85,
            &rb85_s,
            &rb85_p,
            None,
            Some((&rb87, &rb87_s, &rb87_p, mk_correction("87Rb", -77.583, 0.025))),
        );
        let rev = choose_one_valence_centroid(
            &rb85,
            &rb85_p,
            &rb85_s,
            None,
            Some((&rb87, &rb87_p, &rb87_s, mk_correction("87Rb", 77.583, 0.025))),
        );
        assert!(fwd.applied_correction.is_some());
        assert!(fwd.electronic_methods.contains(&Method::IsotopeFit));
        assert!((fwd.signed_freq_ghz + rev.signed_freq_ghz).abs() < 1.0e-12);
        assert_eq!(fwd.sigma_ghz, rev.sigma_ghz);
        assert_eq!(fwd.electronic_methods, rev.electronic_methods);

        // Equal uncertainty: strict `<` keeps direct.
        let d_sigma = alkali_transition_freq_unc_ghz(&rb85, &rb85_s, &rb85_p);
        let r_sigma = alkali_transition_freq_unc_ghz(&rb87, &rb87_s, &rb87_p);
        let eq_fit_mhz = (d_sigma * d_sigma - r_sigma * r_sigma).max(0.0).sqrt() * 1.0e3;
        let tie = choose_one_valence_centroid(
            &rb85,
            &rb85_s,
            &rb85_p,
            None,
            Some((&rb87, &rb87_s, &rb87_p, mk_correction("87Rb", -77.583, eq_fit_mhz))),
        );
        assert!(tie.applied_correction.is_none());
        assert!(!tie.electronic_methods.contains(&Method::IsotopeFit));

        // Derived isotope always applies shift regardless of sigma comparison.
        let derived = choose_one_valence_centroid(
            &rb85,
            &rb85_s,
            &rb85_p,
            Some("derived from 87Rb"),
            Some((&rb87, &rb87_s, &rb87_p, mk_correction("87Rb", -77.583, 1000.0))),
        );
        assert!(derived.applied_correction.is_some());
        assert!(derived.electronic_methods.contains(&Method::IsotopeFit));

        // 41K D1 and 6Li D1 have tighter covariance-propagated direct anchors -> keep direct.
        let k41 = fugu::load_atom("41K").unwrap();
        let k39 = fugu::load_atom("39K").unwrap();
        let k_res = choose_one_valence_centroid(
            &k41,
            &mk_anchor_level(&k41, 4, 0, 0.5, "4S1/2"),
            &mk_anchor_level(&k41, 4, 1, 0.5, "4P1/2"),
            None,
            Some((
                &k39,
                &mk_anchor_level(&k39, 4, 0, 0.5, "4S1/2"),
                &mk_anchor_level(&k39, 4, 1, 0.5, "4P1/2"),
                mk_correction("39K", -235.27, 0.54),
            )),
        );
        assert!(k_res.applied_correction.is_none());
        assert!(k_res.sigma_ghz < 1.0e-4);

        let li6 = fugu::load_atom("6Li").unwrap();
        let li7 = fugu::load_atom("7Li").unwrap();
        let li_res = choose_one_valence_centroid(
            &li6,
            &mk_anchor_level(&li6, 2, 0, 0.5, "2S1/2"),
            &mk_anchor_level(&li6, 2, 1, 0.5, "2P1/2"),
            None,
            Some((
                &li7,
                &mk_anchor_level(&li7, 2, 0, 0.5, "2S1/2"),
                &mk_anchor_level(&li7, 2, 1, 0.5, "2P1/2"),
                mk_correction("7Li", -10533.9, 7.6),
            )),
        );
        assert!(li_res.applied_correction.is_none());
        assert!(li_res.sigma_ghz < 1.0e-5);

        // Same electronic state cancels electronic uncertainty and never applies isotope_fit.
        let same = choose_one_valence_centroid(
            &rb85,
            &rb85_s,
            &rb85_s,
            None,
            Some((&rb87, &rb87_s, &rb87_s, mk_correction("87Rb", -77.583, 0.025))),
        );
        assert_eq!(same.signed_freq_ghz, 0.0);
        assert_eq!(same.sigma_ghz, 0.0);
        assert!(same.applied_correction.is_none());
    }

    #[test]
    fn test_one_valence_resolved_sigma_handles_stored_and_calculated_hfs() {
        let rb85 = fugu::load_atom("85Rb").unwrap();
        let split_ghz = rb85.ground_hfs_ghz.as_ref().unwrap().value;
        let expected_unc = rb85.ground_hfs_ghz.as_ref().unwrap().uncertainty.unwrap_or(0.0);
        let mk_hfs = |f: f64, shift_mhz: f64, methods: Vec<Method>| {
            let mut lv = mk_anchor_level(&rb85, 5, 0, 0.5, "5S1/2");
            lv.hyperfine = Some(fugu::alkali::AlkaliHyperfineShift {
                methods,
                f,
                a_mhz: 0.0,
                b_mhz: None,
                shift_mhz,
                kind: "stored".to_string(),
                source: "test".to_string(),
                qdt_scaling: None,
            });
            lv
        };
        let f2 = mk_hfs(
            2.0,
            -0.5 * split_ghz * 1.0e3,
            vec![Method::StoredCatalog, Method::AngularAlgebra],
        );
        let f3 = mk_hfs(
            3.0,
            0.5 * split_ghz * 1.0e3,
            vec![Method::StoredCatalog, Method::AngularAlgebra],
        );
        let (same_sig, same_note) = one_valence_resolved_sigma_ghz(&rb85, 0.0, &f2, &f3);
        assert_eq!(same_note, None);
        assert!((same_sig.unwrap() - expected_unc).abs() < 1.0e-18);

        let calc_lv =
            mk_hfs(3.0, 0.5 * split_ghz * 1.0e3, vec![Method::EaEomCcsd, Method::AngularAlgebra]);
        let (calc_sig, calc_note) = one_valence_resolved_sigma_ghz(&rb85, 0.003, &f2, &calc_lv);
        assert_eq!(calc_sig, None);
        assert_eq!(calc_note, Some(ONE_VALENCE_HFS_UNCERTAINTY_UNAVAILABLE));
    }

    #[test]
    fn test_is_underdetermined_isotope_reason_gates_disconnected_on_holdout() {
        let disc = "Ca+ level 3D5/2 is not connected to ground 4S1/2 by retained transitions";
        assert!(!is_underdetermined_isotope_reason(disc, false));
        assert!(is_underdetermined_isotope_reason(disc, true));
        assert!(is_underdetermined_isotope_reason(
            "retained rows do not determine the shift of 4S1/2 to 3D5/2 for isotopes 40 and 43",
            false
        ));
        assert!(is_underdetermined_isotope_reason(
            "no isotope-shift fit for this electronic model",
            false
        ));
    }
}
